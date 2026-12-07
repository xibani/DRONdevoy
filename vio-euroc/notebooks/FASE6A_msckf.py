# Generated from: FASE6A_msckf.ipynb
# Converted at: 2026-08-26
#
# # Fase 6A - Camino del filtro: MSCKF
#
# Entradas:  `fase1_sync.npz`, `fase2_calib.npz`, `fase4_vo.npz`
# Salidas:   `results/MH_01_easy/fase6a_msckf.npz`
#
# **Objetivo:** entender el MSCKF a nivel de poder implementarlo. Aquí se
# implementa, no se ejecuta el de otro.
#
# **Criterio de éxito:** ATE-RMSE SE(3) por debajo del de la Fase 5 sobre la misma
# ventana, filtro consistente (`d²` en el rango de su χ²), y ser capaz de explicar
# sin mirar por qué se proyecta al espacio nulo de `H_f`.
#
# ---
#
# ## 6A.0 - Dos decisiones de partida
#
# **(1) Se implementa, no se lee.** El guion propone como criterio de éxito
# ejecutar `Edwinem/msckf_tutorial` y saber explicar el espacio nulo. Ejecutar el
# repo está bien como contraste y en §6A.14 dejo la tabla de traducción para
# hacerlo, pero el entregable de esta fase pide de todos modos implementar la
# triangulación, la proyección al espacio nulo y los jacobianos verificados
# numéricamente. Una vez tienes esas tres piezas, lo que falta para un MSCKF
# completo es la propagación (Fase 3 y 5, ya validada), el cloning (Fase 5, ya
# validado) y el update de Joseph con gating (Fase 5, ya validado). O sea: el
# MSCKF entero son 200 líneas sobre lo que ya tienes, y montarlo enseña
# muchísimo más que leerlo.
#
# **(2) Convenio Hamilton, no JPL.** El guion §6A.2 usa el estado de Mourikis:
# `x_I = [q_IG, b_g, v, b_a, p]` con cuaternión JPL y `q_IG` representando
# `R_IG` (mundo → IMU), o sea la **transpuesta** de nuestro `R_ws`. Cambiar de
# convenio a mitad de curso es literalmente la primera fila de la tabla de trampas
# de §6A.7 ("mezclar JPL y Hamilton: el filtro converge en traslación pero la
# actitud se va"). Aquí se mantiene el convenio del anexo A: **Hamilton, `R_ws`
# body → mundo, perturbación derecha `R = R̄·Exp(δθ)`**, y el orden de estado de la
# Fase 5, `δx_I = [δp, δv, δθ, δb_g, δb_a]`.
#
# La consecuencia es que **los jacobianos de §6A.5 del guion no valen tal cual** y
# hay que rederivarlos. Se hace en §6A.3 y se verifican en §6A.7. La tabla de
# traducción a Mourikis está en §6A.14 para cuando leas el repo o el paper.
#
# Una tercera diferencia, menor pero que simplifica: aquí se **clonan poses del
# body**, no de la cámara. El guion clona la cámara, y eso obliga a meter la
# extrínseca en el jacobiano de aumento `J` (§6A.2: `R_CI`, `−R_IGᵀ[p_IC]×`).
# Clonando el body, `J` es trivial —dos identidades, exactamente el `clone()` de la
# Fase 5— y la extrínseca aparece en **un solo sitio**, el jacobiano de la medida.
# Es lo que hace OpenVINS y es un error potencial menos.


import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import chi2 as chi2_dist

def encontrar_raiz(marcador="data"):
    actual = Path.cwd().resolve()
    for candidato in [actual, *actual.parents]:
        if (candidato / marcador).is_dir():
            return candidato
    raise FileNotFoundError(f"No encuentro '{marcador}/' hacia arriba desde {actual}")

RAIZ = encontrar_raiz()
RES_DIR = RAIZ / "results" / "MH_01_easy"
ENTRADA_F1 = RES_DIR / "fase1_sync.npz"
ENTRADA_F2 = RES_DIR / "fase2_calib.npz"
ENTRADA_F4 = RES_DIR / "fase4_vo.npz"
ENTRADA_F5 = RES_DIR / "fase5_eskf.npz"
SALIDA = RES_DIR / "fase6a_msckf.npz"

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from anexo_utils import Exp, Log, skew, G_W, make_T, ate_rmse          # noqa: E402

np.set_printoptions(precision=6, suppress=True)
print(f"raíz = {RAIZ}   OpenCV {cv2.__version__}")

d1 = np.load(ENTRADA_F1, allow_pickle=True)
d2 = np.load(ENTRADA_F2, allow_pickle=True)

t_imu, gyro, accel = d1["t_imu"], d1["gyro"], d1["accel"]
t_gt = d1["t_gt"]
gt_p, gt_q_wxyz, gt_v = d1["gt_p"], d1["gt_q_wxyz"], d1["gt_v"]
gt_bw, gt_ba = d1["gt_bw"], d1["gt_ba"]
SIGMA_G = float(d1["ruido_gyroscope_noise_density"])
SIGMA_A = float(d1["ruido_accelerometer_noise_density"])
SIGMA_BG = float(d1["ruido_gyroscope_random_walk"])
SIGMA_BA = float(d1["ruido_accelerometer_random_walk"])
T_ARRANQUE = float(d1["t_arranque"])
BIAS_GIRO_F1 = d1["bias_giro_est"]
T0_NS = int(d1["T0_ns"])
mask_gt = d1["mask_gt"]
rutas = d1["rutas_img"][mask_gt]

K, dist = d2["K"], d2["dist"]
T_imu_cam = d2["T_imu_cam"]
R_BC = T_imu_cam[:3, :3]
P_BC = T_imu_cam[:3, 3]
t_cam_gt = d2["t_cam_gt"]
T_world_cam = d2["T_world_cam"]
desp_rel = d2["desp_rel"]

FU, FV, CU, CV = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
F_MEDIA = 0.5 * (FU + FV)
SIGMA_PX = 1.0 / F_MEDIA          # 1 píxel, en unidades normalizadas

print(f"{len(rutas)} frames con GT   focal media {F_MEDIA:.1f} px   "
      f"1 px = {SIGMA_PX:.3e} en normalizadas")


_slerp_gt = Slerp(t_gt, Rotation.from_quat(gt_q_wxyz[:, [1, 2, 3, 0]]))


def gt_en(t):
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    t = np.clip(t, t_gt[0], t_gt[-1])

    def interp(M):
        return np.column_stack([np.interp(t, t_gt, M[:, j]) for j in range(3)])

    return interp(gt_p), _slerp_gt(t).as_matrix(), interp(gt_v), interp(gt_bw), interp(gt_ba)


_IMU = np.column_stack([t_imu, gyro, accel])


def imu_entre(ta, tb):
    i0, i1 = np.searchsorted(t_imu, [ta, tb], side="left")

    def en(t):
        j = int(np.clip(np.searchsorted(t_imu, t), 1, len(t_imu) - 1))
        t0, t1 = t_imu[j - 1], t_imu[j]
        w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        fila = (1 - w) * _IMU[j - 1] + w * _IMU[j]
        fila[0] = t
        return fila

    filas = [en(ta)]
    filas.extend(f for f in _IMU[i0:i1] if ta < f[0] < tb)
    filas.append(en(tb))
    return np.array(filas)

# ## 6A.1 - La idea, y por qué el espacio nulo
#
# Un EKF-SLAM mete los puntos 3D en el estado: 500 features son 1500 dimensiones y
# una covarianza de 1500², con coste O(n³) por actualización. El MSCKF hace lo
# contrario: **nunca mete las features en el estado**. Mantiene el estado del IMU
# más una ventana de **clones de poses pasadas**, y cuando una feature deja de
# verse la triangula con todas las poses que la vieron, construye el residuo de
# reproyección y **elimina algebraicamente** su posición 3D.
#
# La ecuación apilada sobre las `M` observaciones de la feature `j` es
#
# ```
# r_j = H_x,j · δX + H_f,j · p̃_f + n_j        con H_f,j ∈ R^(2M × 3)
# ```
#
# `p̃_f` es un parámetro que no está en el estado y que no quieres estimar. Si `A`
# es una base ortonormal del **espacio nulo izquierdo** de `H_f,j` (dimensión
# `2M − 3`), multiplicar por `Aᵀ` da
#
# ```
# r_o = Aᵀ r_j = Aᵀ H_x,j δX + Aᵀ n_j
# ```
#
# porque `Aᵀ H_f,j = 0`. La feature ha desaparecido de la ecuación.
#
# La lectura geométrica es la que hay que saber decir sin mirar: de las `2M`
# medidas, **3 se gastan en determinar dónde está el punto** y las `2M − 3`
# restantes son información sobre el movimiento. Es exactamente la restricción
# epipolar generalizada a M vistas: con M = 2 quedan `2·2 − 3 = 1` restricciones,
# que es justo el `x₁ᵀ E x₀ = 0` de la Fase 4, una ecuación escalar por
# correspondencia.
#
# Y el motivo de que esto sea *mejor* que la Fase 5, no solo más barato: el
# residuo se construye sobre **medidas de píxel**, no sobre una pose relativa
# precocinada. La Fase 5 tiraba información (comprimía cientos de correspondencias
# en 6 números) y, peor, modelaba mal las correlaciones: la misma feature aparecía
# en medidas consecutivas tratadas como independientes. Aquí cada feature entra
# **una vez**, con todas sus vistas a la vez y su covarianza correcta.


IP, IV, IT, IBG, IBA = 0, 3, 6, 9, 12       # bloque IMU del estado de error
NI = 15                                      # dimensión del bloque IMU
# cada clon aporta 6: [δp_c (3), δθ_c (3)]

# ## 6A.2 - Los jacobianos, derivados en nuestro convenio
#
# Punto `p_f` en el mundo. El clon `i` guarda la pose del **body**: `(p_i, R_i)`
# con `R_i = R_ws`. La cámara de ese clon es
#
# ```
# R_wc,i = R_i · R_bc          p_wc,i = p_i + R_i · p_bc
# ```
#
# y el punto en coordenadas de esa cámara:
#
# ```
# d   = R_iᵀ (p_f − p_i)                 (vector al punto, en frame body)
# p_C = R_bcᵀ (d − p_bc)                 (en frame cámara)
# z   = [X/Z, Y/Z]ᵀ
# ```
#
# El jacobiano de la proyección, que es el de siempre:
#
# ```
# ∂z/∂p_C = (1/Z) [ 1  0  −X/Z ]
#                 [ 0  1  −Y/Z ]
# ```
#
# Ahora las tres derivadas que cambian respecto del guion. Con `R_i = R̄_i·Exp(δθ_i)`
# y `p_i = p̄_i + δp_i`, usando `Exp(−δθ)ᵀ...`, o directamente
# `R_iᵀ ≈ (I − [δθ_i]×) R̄_iᵀ`:
#
# ```
# d ≈ d̄ − R̄_iᵀ δp_i + [d̄]× δθ_i
# ```
#
# de donde
#
# ```
# ∂p_C/∂δp_i = −R_bcᵀ R̄_iᵀ
# ∂p_C/∂δθ_i = +R_bcᵀ [d̄]×          <- NO es [p_C]×: eso es el convenio JPL con clon de cámara
# ∂p_C/∂p̃_f  = +R_bcᵀ R̄_iᵀ = R_cw,i
# ```
#
# y por tanto, con la misma regla de signos que fijamos en la Fase 5.2
# (`r = z − h(x̄)` ⟹ `H = +∂h/∂δx`):
#
# ```
# H_x,i = ∂z/∂p_C · [ −R_bcᵀR̄_iᵀ ,  R_bcᵀ[d̄]× ]     (columnas δp_i, δθ_i)
# H_f,i = ∂z/∂p_C · R_bcᵀ R̄_iᵀ
# ```
#
# Fíjate en que `H_f,i = −` (el bloque de `δp_i` de `H_x,i`). No es casualidad:
# mover el punto un milímetro hacia la derecha o mover la cámara un milímetro hacia
# la izquierda producen la misma imagen. Esa degeneración local es justo lo que la
# proyección al espacio nulo aprovecha, y es también la razón de que las 3
# dimensiones que se "gastan" sean exactamente 3.


def jacobianos_feature(p_f, clones, obs, idx_clones, n_estado):
    """
    Residuo y jacobianos de una feature vista en varios clones.

    p_f         : (3,) posición triangulada en el mundo
    clones      : lista [(p_i, R_i)] de poses de BODY
    obs         : (M,2) observaciones en normalizadas ideales
    idx_clones  : (M,) índice de cada observación en la ventana de clones

    Devuelve (r, H_x, H_f) con formas (2M,), (2M, n_estado), (2M, 3).
    """
    M = len(obs)
    r = np.zeros(2 * M)
    H_x = np.zeros((2 * M, n_estado))
    H_f = np.zeros((2 * M, 3))
    for m, (io, z) in enumerate(zip(idx_clones, obs)):
        p_i, R_i = clones[io]
        d = R_i.T @ (p_f - p_i)
        p_C = R_BC.T @ (d - P_BC)
        X, Y, Z = p_C
        dz = np.array([[1.0, 0.0, -X / Z], [0.0, 1.0, -Y / Z]]) / Z
        r[2 * m:2 * m + 2] = z - np.array([X / Z, Y / Z])
        b = NI + 6 * io
        H_x[2 * m:2 * m + 2, b:b + 3] = dz @ (-R_BC.T @ R_i.T)
        H_x[2 * m:2 * m + 2, b + 3:b + 6] = dz @ (R_BC.T @ skew(d))
        H_f[2 * m:2 * m + 2] = dz @ (R_BC.T @ R_i.T)
    return r, H_x, H_f

# ## 6A.3 - La proyección al espacio nulo
#
# Con SVD de `H_f = U S Vᵀ`, las columnas de `U` a partir de la tercera generan el
# espacio nulo **izquierdo**. La trampa de §6A.7 del guion es usar el derecho: `V`
# es de 3×3, ni siquiera tiene las dimensiones para multiplicar a un residuo de
# `2M` filas, así que el error salta como un `ValueError` — pero solo si escribes
# `A.T @ r`; si escribes `r @ A` con M = 3 el producto *sí* cuadra y obtienes basura
# silenciosa.
#
# En producción se usan rotaciones de Givens en vez de SVD: la SVD de una matriz
# `2M × 3` cuesta `O(M)` pero con constante grande, y Givens deja `A` implícita.
# Para 600 frames en Python la SVD es irrelevante; lo menciono porque es la primera
# diferencia que verás en `msckf_tutorial` y en OpenVINS.


def proyectar_espacio_nulo(r, H_x, H_f):
    """Devuelve (r_o, H_o, A) con A base ortonormal del nulo IZQUIERDO de H_f."""
    U = np.linalg.svd(H_f, full_matrices=True)[0]
    A = U[:, 3:]                      # (2M, 2M-3)
    return A.T @ r, A.T @ H_x, A

# ## 6A.4 - Triangulación por profundidad inversa
#
# Parametrización de Mourikis, anclada en la **primera** vista de la feature:
#
# ```
# p_C0 = (1/ρ) · [α, β, 1]ᵀ
# ```
#
# La razón de no usar XYZ directo: `ρ → 0` representa un punto en el infinito **sin
# singularidad**, mientras que en XYZ una feature lejana produce un Hessiano casi
# singular y una triangulación que se va a kilómetros. En MH_01, con base entre
# frames de pocos centímetros, buena parte de la escena está efectivamente en el
# infinito, así que esto no es un caso de borde: es el caso normal.
#
# El truco de implementación que hace el problema bien condicionado: el modelo
#
# ```
# h_i(α,β,ρ) = R_ci_c0 · [α,β,1]ᵀ + ρ · t_ci_c0
# ```
#
# es **homogéneo**, así que `z = h[:2]/h[2]` no depende de la escala global y `ρ`
# entra linealmente. Las tres columnas del jacobiano son entonces
# `∂h/∂α = R[:,0]`, `∂h/∂β = R[:,1]`, `∂h/∂ρ = t`, y no hay ninguna división por
# la profundidad en el jacobiano.
#
# Se usa Levenberg-Marquardt en vez de Gauss-Newton puro: con paralaje pequeño el
# Hessiano es casi singular en la dirección de `ρ` y GN da pasos que mandan el
# punto detrás de la cámara. El amortiguamiento cuesta cuatro líneas.


def triangular_lineal(obs, R_cw, p_wc):
    """DLT: mínimos cuadrados del punto más cercano a todos los rayos."""
    A, b = [], []
    for z, Rc, pc in zip(obs, R_cw, p_wc):
        d = Rc.T @ np.array([z[0], z[1], 1.0])
        d /= np.linalg.norm(d)
        Pd = np.eye(3) - np.outer(d, d)          # proyector ortogonal al rayo
        A.append(Pd); b.append(Pd @ pc)
    p_f, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
    return p_f


def triangular_prof_inversa(obs, R_cw, p_wc, iters=15, lam0=1e-3):
    """
    LM sobre (alpha, beta, rho) anclado en la primera vista.
    R_cw (M,3,3) lleva del mundo a cada cámara; p_wc (M,3) posición de cada cámara.
    Devuelve (p_f_mundo, rho, rms_reproy, ok).
    """
    M = len(obs)
    R0, p0 = R_cw[0], p_wc[0]
    R_rel = np.einsum("kij,jl->kil", R_cw, R0.T)          # R_ci_c0
    t_rel = np.einsum("kij,kj->ki", R_cw, p0 - p_wc)      # t_ci_c0

    p_c0 = R0 @ (triangular_lineal(obs, R_cw, p_wc) - p0)
    if p_c0[2] < 1e-3:
        x = np.array([obs[0, 0], obs[0, 1], 0.2])
    else:
        x = np.array([p_c0[0] / p_c0[2], p_c0[1] / p_c0[2], 1.0 / p_c0[2]])

    lam = lam0
    for _ in range(iters):
        v = np.array([x[0], x[1], 1.0])
        h = np.einsum("kij,j->ki", R_rel, v) + x[2] * t_rel
        r = (obs - h[:, :2] / h[:, 2:3]).ravel()
        coste = float(r @ r)

        J = np.zeros((2 * M, 3))
        for i in range(M):
            hi = h[i]
            dz = np.array([[1.0, 0.0, -hi[0] / hi[2]],
                           [0.0, 1.0, -hi[1] / hi[2]]]) / hi[2]
            J[2 * i:2 * i + 2] = -dz @ np.column_stack(
                [R_rel[i][:, 0], R_rel[i][:, 1], t_rel[i]])
        Hn = J.T @ J
        try:
            dx = np.linalg.solve(Hn + lam * np.diag(np.diag(Hn) + 1e-12), -J.T @ r)
        except np.linalg.LinAlgError:
            break
        x_new = x + dx
        v = np.array([x_new[0], x_new[1], 1.0])
        h2 = np.einsum("kij,j->ki", R_rel, v) + x_new[2] * t_rel
        if np.any(h2[:, 2] <= 0):
            lam *= 10.0
            continue
        r2 = (obs - h2[:, :2] / h2[:, 2:3]).ravel()
        if r2 @ r2 < coste:
            x, lam = x_new, max(lam * 0.3, 1e-9)
        else:
            lam *= 10.0

    a, b, rho = x
    if rho <= 1e-6:
        return None, rho, np.inf, False        # punto detrás o en el infinito
    h = np.einsum("kij,j->ki", R_rel, np.array([a, b, 1.0])) + rho * t_rel
    if np.any(h[:, 2] <= 0):
        return None, rho, np.inf, False        # detrás de alguna cámara
    rms = float(np.sqrt(np.mean((obs - h[:, :2] / h[:, 2:3]) ** 2)))
    return R0.T @ (np.array([a, b, 1.0]) / rho) + p0, rho, rms, True

# ### Por qué la profundidad inversa y no XYZ
#
# El experimento que el guion resume en una fila de tabla ("features a 10⁶ m").
# Mismo par de datos, mismo ruido, tres distancias.


print("triangulación con 6 vistas, base de 60 cm, ruido de 1 px:")
print(f"{'distancia':>12s}  {'LM prof.inv':>14s}  {'rms LM':>8s}  "
      f"{'DLT lineal':>14s}  {'rms DLT':>8s}")
_rng = np.random.default_rng(4)
for _dist in (4.0, 20.0, 60.0, 2000.0):
    _u = np.array([0.3, -0.2, 1.0]); _u /= np.linalg.norm(_u)
    _pf = _u * _dist
    _Rcw, _pwc, _zs = [], [], []
    for _j in range(6):
        _pc = np.array([0.12 * _j, 0.02 * _j, 0.0])
        _Rc = Exp(np.array([0.0, 0.0, 0.004 * _j]))
        _Rcw.append(_Rc); _pwc.append(_pc)
        _v = _Rc @ (_pf - _pc)
        _zs.append(_v[:2] / _v[2] + _rng.normal(size=2) * SIGMA_PX)
    _Rcw = np.array(_Rcw); _pwc = np.array(_pwc); _zs = np.array(_zs)
    _p, _rho, _rms, _ok = triangular_prof_inversa(_zs, _Rcw, _pwc)
    _pl = triangular_lineal(_zs, _Rcw, _pwc)
    _e = np.linalg.norm(_p - _pf) if _ok else np.inf
    _v = np.einsum("kij,kj->ki", _Rcw, _pl - _pwc)
    _rms_l = float(np.sqrt(np.mean((_zs - _v[:, :2] / _v[:, 2:3]) ** 2)))
    print(f"{_dist:10.0f} m  {_e:12.2f} m  {_rms/SIGMA_PX:6.2f} px  "
          f"{np.linalg.norm(_pl - _pf):12.2f} m  {_rms_l/SIGMA_PX:6.2f} px")

# Dos lecturas:
#
# - A 2 km el error absoluto es enorme **y da igual**: el `rms` de reproyección
#   sigue siendo de ~1 píxel. La feature está mal localizada en profundidad y
#   **bien localizada en dirección**, que es lo único que su restricción aporta.
# - Compara las dos columnas de `rms`, no las de error: es lo único que verás en
#   datos reales, donde la distancia verdadera no existe. El criterio de rechazo
#   del filtro tiene que ser el residuo, no la profundidad.
# - Dónde se separan de verdad los dos métodos: mira la columna de error a 20-60 m,
#   la banda de distancias que domina MH_01. Ahí el DLT es 2-3x peor con el mismo
#   residuo, porque minimiza distancia a los rayos (una métrica sin sentido
#   estadístico) en vez del error de reproyección. Y en el régimen lejano, el DLT
#   ni siquiera está garantizado a devolver un punto delante de las cámaras: el
#   `ok=False` de la profundidad inversa es un rechazo explícito, no un accidente.


# ## 6A.5 - La clase MSCKF
#
# Cuatro operaciones. Tres de ellas ya las tienes de la Fase 5, generalizadas de
# 1 clon a N:
#
# 1. **Propagación**: idéntica. `P_II ← Φ P_II Φᵀ + Q_d`, `P_IC ← Φ P_IC`, `P_CC`
#    intacta. Los clones son poses del pasado: congeladas.
# 2. **Aumento**: `J` es dos identidades porque clonamos el body (§6A.0).
# 3. **Actualización por features**: la parte nueva.
# 4. **Marginalización**: borrar filas y columnas de `P`. Exacto, igual que el
#    `drop_clone` de la Fase 5.


class MSCKF:
    def __init__(self, p0, v0, R0, bg0, ba0, P0,
                 sigmas=(SIGMA_G, SIGMA_A, SIGMA_BG, SIGMA_BA),
                 factor_q=4.0, sigma_px=SIGMA_PX, n_clones_max=12,
                 chi2_nivel=0.95, joseph=True, usar_qr=True,
                 rms_max_px=4.0, min_vistas=3, min_paralaje_px=3.0):
        self.p, self.v, self.R = (np.array(x, dtype=float) for x in (p0, v0, R0))
        self.bg, self.ba = np.array(bg0, float), np.array(ba0, float)
        self.P = P0.copy()
        sg, sa, sbg, sba = sigmas
        f = float(factor_q)
        self.Qc = np.diag(np.concatenate([
            (f * sg) ** 2 * np.ones(3), (f * sa) ** 2 * np.ones(3),
            (f * sbg) ** 2 * np.ones(3), (f * sba) ** 2 * np.ones(3)]))
        self.sigma_px = sigma_px
        self.n_clones_max = n_clones_max
        self.chi2_nivel = chi2_nivel
        self.joseph, self.usar_qr = joseph, usar_qr
        self.rms_max = rms_max_px * sigma_px
        self.min_vistas = min_vistas
        self.min_paralaje = min_paralaje_px * sigma_px
        self.clones = []          # [(p_i, R_i)] poses de BODY
        self.clave = []           # índice de frame de cada clon
        self._chi2 = {}

    @property
    def n_estado(self):
        return NI + 6 * len(self.clones)

    def umbral_chi2(self, dof):
        if dof not in self._chi2:
            self._chi2[dof] = float(chi2_dist.ppf(self.chi2_nivel, dof))
        return self._chi2[dof]

    # ---------------- 1. propagación --------------------------------------
    def predict(self, tramo):
        for k in range(len(tramo) - 1):
            dt = tramo[k + 1, 0] - tramo[k, 0]
            if dt <= 0:
                continue
            w0 = tramo[k, 1:4] - self.bg
            w1 = tramo[k + 1, 1:4] - self.bg
            self._paso(0.5 * (w0 + w1), tramo[k, 4:7] - self.ba,
                       tramo[k + 1, 4:7] - self.ba, dt)

    def _paso(self, w, a0, a1, dt):
        R_old = self.R
        R_new = R_old @ Exp(w * dt)
        a_w = 0.5 * (R_old @ a0 + R_new @ a1) + G_W
        self.p = self.p + self.v * dt + 0.5 * a_w * dt ** 2
        self.v = self.v + a_w * dt
        self.R = R_new

        F = np.zeros((NI, NI))
        F[IP:IP + 3, IV:IV + 3] = np.eye(3)
        F[IV:IV + 3, IT:IT + 3] = -R_old @ skew(a0)
        F[IV:IV + 3, IBA:IBA + 3] = -R_old
        F[IT:IT + 3, IT:IT + 3] = -skew(w)
        F[IT:IT + 3, IBG:IBG + 3] = -np.eye(3)
        G = np.zeros((NI, 12))
        G[IV:IV + 3, 3:6] = -R_old
        G[IT:IT + 3, 0:3] = -np.eye(3)
        G[IBG:IBG + 3, 6:9] = np.eye(3)
        G[IBA:IBA + 3, 9:12] = np.eye(3)
        Phi = np.eye(NI) + F * dt + 0.5 * (F @ F) * dt ** 2
        GQG = G @ self.Qc @ G.T
        Qd = 0.5 * dt * (Phi @ GQG @ Phi.T + GQG)

        P = self.P
        P[:NI, :NI] = Phi @ P[:NI, :NI] @ Phi.T + Qd
        if P.shape[0] > NI:
            P[:NI, NI:] = Phi @ P[:NI, NI:]      # los clones no cambian
            P[NI:, :NI] = P[:NI, NI:].T
        self.P = 0.5 * (P + P.T)

    # ---------------- 2. aumento ------------------------------------------
    def augment(self, clave):
        n = self.n_estado
        J = np.zeros((6, n))
        J[0:3, IP:IP + 3] = np.eye(3)      # el clon de p es exactamente p
        J[3:6, IT:IT + 3] = np.eye(3)      # el clon de θ es exactamente θ
        A = np.vstack([np.eye(n), J])
        self.P = 0.5 * (A @ self.P @ A.T + (A @ self.P @ A.T).T)
        self.clones.append((self.p.copy(), self.R.copy()))
        self.clave.append(clave)

    # ---------------- 4. marginalización ----------------------------------
    def marginalizar(self, idx_fuera):
        fuera = set(idx_fuera)
        keep = [i for i in range(len(self.clones)) if i not in fuera]
        cols = list(range(NI))
        for i in keep:
            cols += list(range(NI + 6 * i, NI + 6 * i + 6))
        self.P = self.P[np.ix_(cols, cols)].copy()
        borradas = [self.clave[i] for i in sorted(fuera)]
        self.clones = [self.clones[i] for i in keep]
        self.clave = [self.clave[i] for i in keep]
        return borradas

    def indices_a_marginalizar(self):
        """Alternos entre los más antiguos: conserva paralaje (§6A.7)."""
        if len(self.clones) <= self.n_clones_max:
            return []
        return [0, 2, 4]

    # ---------------- 3. restricción de una feature -----------------------
    def restriccion(self, obs, idx_clones):
        """Triangula, construye r/H_x/H_f y proyecta. None si no es utilizable."""
        if len(obs) < self.min_vistas:
            return None
        R_cw, p_wc = [], []
        for io in idx_clones:
            p_i, R_i = self.clones[io]
            R_cw.append(R_BC.T @ R_i.T)
            p_wc.append(p_i + R_i @ P_BC)
        R_cw, p_wc = np.array(R_cw), np.array(p_wc)

        # paralaje derotado, mismo criterio que la Fase 4: una rotación pura
        # produce mucho flujo y cero información de estructura.
        d0 = np.array([obs[0, 0], obs[0, 1], 1.0])
        par = 0.0
        for i in range(1, len(obs)):
            v = R_cw[i] @ R_cw[0].T @ d0
            par = max(par, float(np.linalg.norm(obs[i] - v[:2] / v[2])))
        if par < self.min_paralaje:
            return None

        p_f, rho, rms, ok = triangular_prof_inversa(np.asarray(obs), R_cw, p_wc)
        if not ok or rms > self.rms_max:
            return None
        r, H_x, H_f = jacobianos_feature(p_f, self.clones, obs, idx_clones,
                                         self.n_estado)
        r_o, H_o, _ = proyectar_espacio_nulo(r, H_x, H_f)
        return dict(r=r_o, H=H_o, p_f=p_f, rms=rms, rho=rho, M=len(obs), par=par)

    # ---------------- 3bis. update ----------------------------------------
    def update(self, restricciones):
        r_all, H_all, d2s = [], [], []
        n_ok = n_tot = 0
        for c in restricciones:
            n_tot += 1
            if c is None:
                continue
            r_o, H_o = c["r"], c["H"]
            dof = len(r_o)
            S = H_o @ self.P @ H_o.T + self.sigma_px ** 2 * np.eye(dof)
            d2 = float(r_o @ np.linalg.solve(S, r_o))
            d2s.append(d2 / dof)                 # normalizado, comparable entre M
            if d2 > self.umbral_chi2(dof):
                continue
            r_all.append(r_o); H_all.append(H_o); n_ok += 1
        if not r_all:
            return n_ok, n_tot, d2s, 0

        r = np.concatenate(r_all)
        H = np.vstack(H_all)
        filas_antes = H.shape[0]
        n = self.n_estado

        # --- compresión QR: H_o puede tener miles de filas para n ~ 90 columnas
        if self.usar_qr and H.shape[0] > n:
            Q, Rq = np.linalg.qr(H, mode="reduced")
            H, r = Rq, Q.T @ r

        Rm = self.sigma_px ** 2 * np.eye(len(r))
        S = H @ self.P @ H.T + Rm
        Kg = self.P @ H.T @ np.linalg.solve(S, np.eye(len(r)))
        self._inyectar(Kg @ r)
        if self.joseph:
            I_KH = np.eye(n) - Kg @ H
            self.P = I_KH @ self.P @ I_KH.T + Kg @ Rm @ Kg.T
        else:
            self.P = (np.eye(n) - Kg @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return n_ok, n_tot, d2s, filas_antes

    def _inyectar(self, dx):
        self.p = self.p + dx[IP:IP + 3]
        self.v = self.v + dx[IV:IV + 3]
        self.R = self.R @ Exp(dx[IT:IT + 3])
        self.bg = self.bg + dx[IBG:IBG + 3]
        self.ba = self.ba + dx[IBA:IBA + 3]
        for i in range(len(self.clones)):
            b = NI + 6 * i
            p_i, R_i = self.clones[i]
            self.clones[i] = (p_i + dx[b:b + 3], R_i @ Exp(dx[b + 3:b + 6]))

    @property
    def T_ws(self):
        return make_T(self.R, self.p)

    def traza(self):
        d = np.diag(self.P)
        return (d[IP:IP + 3].sum(), d[IV:IV + 3].sum(), d[IT:IT + 3].sum(),
                d[IBG:IBG + 3].sum(), d[IBA:IBA + 3].sum())

# ## 6A.6 - Verificación numérica de los jacobianos
#
# El guion lo dice y hay que hacerle caso: *comparar jacobianos analíticos con
# numéricos es la técnica de depuración más rentable de todo el curso*. Criterio:
# `‖J_ana − J_num‖ / ‖J_num‖ < 1e-4`. El error absoluto no sirve como umbral porque
# `H_x` tiene entradas de órdenes muy distintos (las de `δθ` van escaladas por la
# distancia al punto).


_rng = np.random.default_rng(0)
_clones = [(_rng.normal(size=3) * 0.5, Exp(_rng.normal(size=3) * 0.3)) for _ in range(4)]
_p_f = np.array([1.0, 0.5, 4.0]) + _rng.normal(size=3) * 0.3
_idx = [0, 1, 2, 3]
_n_est = NI + 6 * len(_clones)


def _proyectar(p_f_, clones_):
    z = []
    for io in _idx:
        p_i, R_i = clones_[io]
        pC = R_BC.T @ (R_i.T @ (p_f_ - p_i) - P_BC)
        z.append(pC[:2] / pC[2])
    return np.array(z)


_obs = _proyectar(_p_f, _clones) + _rng.normal(size=(4, 2)) * SIGMA_PX
_r0, _Hx, _Hf = jacobianos_feature(_p_f, _clones, _obs, _idx, _n_est)


def _residuo(dx, dpf):
    cl = []
    for i, (p_i, R_i) in enumerate(_clones):
        b = NI + 6 * i
        cl.append((p_i + dx[b:b + 3], R_i @ Exp(dx[b + 3:b + 6])))
    return (_obs - _proyectar(_p_f + dpf, cl)).ravel()


_eps = 1e-6
_Hx_n = np.zeros_like(_Hx)
for _i in range(_n_est):
    _d = np.zeros(_n_est); _d[_i] = _eps
    _Hx_n[:, _i] = -(_residuo(_d, np.zeros(3)) - _residuo(-_d, np.zeros(3))) / (2 * _eps)
_Hf_n = np.zeros_like(_Hf)
for _i in range(3):
    _d = np.zeros(3); _d[_i] = _eps
    _Hf_n[:, _i] = -(_residuo(np.zeros(_n_est), _d)
                     - _residuo(np.zeros(_n_est), -_d)) / (2 * _eps)

_rel_x = np.linalg.norm(_Hx - _Hx_n) / np.linalg.norm(_Hx_n)
_rel_f = np.linalg.norm(_Hf - _Hf_n) / np.linalg.norm(_Hf_n)
print(f"error relativo de H_x = {_rel_x:.3e}   (criterio < 1e-4)")
print(f"error relativo de H_f = {_rel_f:.3e}")
assert _rel_x < 1e-5 and _rel_f < 1e-5, "jacobianos incorrectos: no sigas"

# Y la propiedad que hace funcionar todo el invento:
_r_o, _H_o, _A = proyectar_espacio_nulo(_r0, _Hx, _Hf)
print(f"\ndim(r) = {len(_r0)} = 2M   ->   dim(r_o) = {len(_r_o)} = 2M-3")
print(f"|Aᵀ H_f|_max  = {np.abs(_A.T @ _Hf).max():.3e}   <- la feature ha desaparecido")
print(f"|AᵀA - I|_max = {np.abs(_A.T @ _A - np.eye(_A.shape[1])).max():.3e}   "
      "<- A ortonormal, así que R_o = σ²·I y no hace falta transformarla")
assert np.abs(_A.T @ _Hf).max() < 1e-9

# Ese `AᵀA = I` es lo que permite escribir `R_o = σ²I` directamente en vez de
# `Aᵀ R A`. Si construyeras `A` sin ortonormalizar (por ejemplo con Gram-Schmidt
# mal hecho, o quedándote con filas de una QR sin normalizar), la covarianza de
# medida saldría mal escalada y el gating dejaría de significar nada: es la quinta
# fila de la tabla de trampas.


# ## 6A.7 - El filtro completo sobre una escena sintética
#
# Antes de MH_01: nube de puntos conocida, trayectoria analítica, observaciones
# generadas desde la pose verdadera con ruido de 1 px. Aquí el error de posición
# **sí** debe tender a algo pequeño y quedarse ahí, a diferencia de la Fase 5:
# una feature vista desde M poses ata esas M poses **entre sí**, y con features
# solapándose en el tiempo la cadena se propaga. Sigue habiendo deriva (la posición
# global es no observable) pero es órdenes de magnitud menor.


def escena_sintetica(T=40.0, semilla=2, n_puntos=500):
    rr = np.random.default_rng(semilla)
    dt = 1 / 200.0
    t = np.arange(0.0, T, dt)
    p = np.column_stack([1.5 * np.sin(0.7 * t), 1.0 * np.sin(0.4 * t + 0.3),
                         0.6 * np.sin(0.9 * t)])
    v = np.column_stack([1.05 * np.cos(0.7 * t), 0.40 * np.cos(0.4 * t + 0.3),
                         0.54 * np.cos(0.9 * t)])
    a = np.column_stack([-0.735 * np.sin(0.7 * t), -0.160 * np.sin(0.4 * t + 0.3),
                         -0.486 * np.sin(0.9 * t)])

    def rv(s):
        return np.column_stack([0.3 * np.sin(0.5 * s), 0.2 * np.sin(0.8 * s + 1.0),
                                0.6 * np.sin(0.3 * s)])

    R = Rotation.from_rotvec(rv(t)).as_matrix()
    h = 1e-6
    Rd = (Rotation.from_rotvec(rv(t + h)).as_matrix()
          - Rotation.from_rotvec(rv(t - h)).as_matrix()) / (2 * h)
    S = np.einsum("kij,kjl->kil", np.transpose(R, (0, 2, 1)), Rd)
    w = np.column_stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]])
    am = np.einsum("kij,kj->ki", np.transpose(R, (0, 2, 1)), a - G_W)
    L = np.column_stack([rr.uniform(-9, 9, n_puntos), rr.uniform(-9, 9, n_puntos),
                         rr.uniform(-4, 6, n_puntos)])
    return t, p, v, R, w, am, L[np.linalg.norm(L, axis=1) > 2.5], rr


def msckf_sintetico(T=40.0, n_clones=10, semilla=2, usar_qr=True,
                    marg_alternos=True, joseph=True, chi2_nivel=0.95):
    t, p_t, v_t, R_t, w_t, a_t, L, rr = escena_sintetica(T, semilla)
    dt = 1 / 200.0
    bg_t = np.array([0.010, -0.020, 0.005])
    ba_t = np.array([0.050, -0.080, 0.030])
    tramo = np.column_stack([t,
                             w_t + bg_t + rr.normal(size=w_t.shape) * SIGMA_G / np.sqrt(dt),
                             a_t + ba_t + rr.normal(size=a_t.shape) * SIGMA_A / np.sqrt(dt)])
    P0 = np.diag(np.concatenate([1e-6 * np.ones(3), 1e-4 * np.ones(3),
                                 np.deg2rad(0.5) ** 2 * np.ones(3),
                                 1e-4 * np.ones(3), 1e-2 * np.ones(3)]))
    f = MSCKF(p_t[0], v_t[0], R_t[0], np.zeros(3), np.zeros(3), P0,
              factor_q=1.0, n_clones_max=n_clones, usar_qr=usar_qr, joseph=joseph,
              chi2_nivel=chi2_nivel, min_paralaje_px=1.0)

    paso = 10
    pistas, vistos_prev = {}, set()
    err, d2s, acc, tot = [], [], 0, 0
    for i in range(0, len(t), paso):
        if i > 0:
            f.predict(tramo[i - paso:i + 1])
        f.augment(clave=i)
        local = {c: j for j, c in enumerate(f.clave)}

        Rcw = R_BC.T @ R_t[i].T
        pwc = p_t[i] + R_t[i] @ P_BC
        v = (L - pwc) @ Rcw.T
        ok = v[:, 2] > 0.5
        z = np.zeros((len(L), 2))
        z[ok] = v[ok, :2] / v[ok, 2:3]
        ok &= (np.abs(z[:, 0]) < 0.75) & (np.abs(z[:, 1]) < 0.5)
        z = z + rr.normal(size=z.shape) * SIGMA_PX
        vistos = set(np.where(ok)[0])
        for j in vistos:
            pistas.setdefault(j, []).append((i, z[j].copy()))

        perdidas = vistos_prev - vistos
        vistos_prev = vistos
        fuera = [0, 2, 4] if (len(f.clones) > n_clones and marg_alternos) else \
                ([0, 1, 2] if len(f.clones) > n_clones else [])
        claves_fuera = {f.clave[j] for j in fuera}

        cands, usadas = [], []
        for j in list(pistas.keys()):
            hist = [(local[c], zz) for c, zz in pistas[j] if c in local]
            if (j in perdidas) or any(c in claves_fuera for c, _ in pistas[j]):
                if len(hist) >= 3:
                    cands.append(f.restriccion(np.array([b for _, b in hist]),
                                               [a for a, _ in hist]))
                    usadas.append(j)
                if j in perdidas:
                    pistas.pop(j, None)
        if cands:
            a_, t_, d_, _ = f.update(cands)
            acc += a_; tot += t_; d2s.extend(d_)
        for j in usadas:
            if j in pistas:
                pistas[j] = []                  # no reutilizar información ya usada
        if fuera:
            borradas = set(f.marginalizar(fuera))
            for j in list(pistas.keys()):
                pistas[j] = [(c, zz) for c, zz in pistas[j] if c not in borradas]
        err.append(np.linalg.norm(f.p - p_t[i]))
    return np.array(err), np.array(d2s), f, bg_t, ba_t, acc, tot


_t0 = time.time()
_err, _d2, _f, _bg_t, _ba_t, _acc, _tot = msckf_sintetico()
print(f"MSCKF sintético, 40 s en {time.time()-_t0:.1f} s de CPU")
print(f"  error de posición : final {_err[-1]:.4f} m   max {_err.max():.4f} m")
print(f"  |b_g - real|      : {np.linalg.norm(_bg_t):.5f} -> "
      f"{np.linalg.norm(_f.bg - _bg_t):.6f} rad/s")
print(f"  |b_a - real|      : {np.linalg.norm(_ba_t):.5f} -> "
      f"{np.linalg.norm(_f.ba - _ba_t):.6f} m/s²")
print(f"  features aceptadas: {_acc}/{_tot} ({100*_acc/max(_tot,1):.1f} %)")
print(f"  d²/dof mediano    : {np.median(_d2):.2f}   (1.0 = consistente)")
_ev = np.linalg.eigvalsh(0.5 * (_f.P + _f.P.T))
print(f"  autovalores de P  : min {_ev.min():.2e}   max {_ev.max():.2e}")
assert _err[-1] < 0.5 and np.linalg.norm(_f.bg - _bg_t) < 1e-3, \
    "el MSCKF no converge en el caso sintético: no pases a datos reales"

# El `d²/dof` mediano es el test de consistencia. A diferencia de la Fase 5, aquí
# cada feature tiene un número de grados de libertad distinto (`2M − 3` depende de
# cuántas vistas tenga), así que comparar `d²` crudo entre features no dice nada:
# hay que normalizar. Un valor cerca de 1 significa que `H_o`, `P` y `σ_px` son
# coherentes; muy por encima, ruido de medida subestimado o triangulaciones malas
# colándose por el filtro de `rms`.


# ## 6A.8 - El front-end: las pistas de la Fase 4
#
# La Fase 4.9 guardó la tabla `(id, frame, u, v)` precisamente para esto. Si su
# ventana cubre la que queremos, se carga; si no, se vuelve a rastrear. Rastrear
# 1400 frames son ~40 s y no merece la pena repetirlo en cada experimento.
#
# Un detalle que importa: el MSCKF consume **normalizadas ideales**, no píxeles.
# La conversión se hace una vez sobre la tabla entera, no dentro del bucle.


K0 = int(np.searchsorted(t_cam_gt, T_ARRANQUE))
N_FRAMES = 1400
K1 = min(K0 + N_FRAMES, len(rutas) - 1)
print(f"ventana: frames [{K0}, {K1}) = [{t_cam_gt[K0]:.1f}, {t_cam_gt[K1-1]:.1f}] s "
      f"({t_cam_gt[K1-1]-t_cam_gt[K0]:.0f} s, {desp_rel[K0:K1-1].sum():.1f} m)")


def pixeles_a_normalizadas(uv, max_iter=100, tol=1e-14):
    """(N,2) píxeles distorsionados -> (N,2) normalizadas ideales. Idéntica a Fase 4.1."""
    k1, k2, p1, p2 = dist
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    xd = (uv[:, 0] - CU) / FU
    yd = (uv[:, 1] - CV) / FV
    x, y = xd.copy(), yd.copy()
    for _ in range(max_iter):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        dx_tan = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_tan = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        xn, yn = (xd - dx_tan) / radial, (yd - dy_tan) / radial
        fin = np.max(np.abs(xn - x) + np.abs(yn - y)) < tol
        x, y = xn, yn
        if fin:
            break
    return np.column_stack([x, y])


class RastreadorKLT:
    """Idéntico al de la Fase 4.2. Solo se usa si hay que reconstruir las pistas."""

    def __init__(self, max_feats=250, min_feats=150, calidad=0.01, dist_min=18,
                 ventana=(21, 21), niveles=3, umbral_fb=1.0):
        self.max_feats, self.min_feats = max_feats, min_feats
        self.calidad, self.dist_min, self.umbral_fb = calidad, dist_min, umbral_fb
        self.lk = dict(winSize=ventana, maxLevel=niveles,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.img_prev = None
        self.pts = np.zeros((0, 2), np.float32)
        self.ids = np.zeros((0,), np.int64)
        self._sig_id = 0
        self.tracks = defaultdict(list)

    def _detectar(self, img):
        n = self.max_feats - len(self.pts)
        if n <= 0:
            return
        m = np.full(img.shape, 255, np.uint8)
        for p in self.pts:
            cv2.circle(m, (int(round(float(p[0]))), int(round(float(p[1])))),
                       self.dist_min, 0, -1)
        nuevas = cv2.goodFeaturesToTrack(img, n, self.calidad, self.dist_min,
                                         mask=m, blockSize=7)
        if nuevas is None:
            return
        nuevas = nuevas.reshape(-1, 2).astype(np.float32)
        self.ids = np.concatenate([self.ids, np.arange(
            self._sig_id, self._sig_id + len(nuevas), dtype=np.int64)])
        self._sig_id += len(nuevas)
        self.pts = np.vstack([self.pts, nuevas]).astype(np.float32)

    def _anotar(self, k):
        for i, p in zip(self.ids, self.pts):
            self.tracks[int(i)].append((k, float(p[0]), float(p[1])))

    def rastrear(self, img, k):
        if self.img_prev is None or len(self.pts) == 0:
            self.img_prev = img
            self._detectar(img); self._anotar(k)
            return self.ids.copy(), None, self.pts.copy()
        pp = self.pts.reshape(-1, 1, 2)
        cur, st, _ = cv2.calcOpticalFlowPyrLK(self.img_prev, img, pp, None, **self.lk)
        atras, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.img_prev, cur, None, **self.lk)
        fb = np.linalg.norm(pp - atras, axis=2).ravel()
        h, w = img.shape
        c = cur.reshape(-1, 2)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.umbral_fb)
        ok &= (c[:, 0] > 3) & (c[:, 0] < w - 4) & (c[:, 1] > 3) & (c[:, 1] < h - 4)
        self.pts, self.ids = c[ok].astype(np.float32), self.ids[ok]
        self.img_prev = img
        if len(self.pts) < self.min_feats:
            self._detectar(img)
        self._anotar(k)
        return self.ids.copy(), None, self.pts.copy()


def cargar_pistas(k0, k1):
    """Devuelve (obs_por_frame, hist) con observaciones en NORMALIZADAS."""
    tabla = None
    if ENTRADA_F4.exists():
        d4 = np.load(ENTRADA_F4, allow_pickle=True)
        if {"tr_id", "tr_k", "tr_u", "tr_v"} <= set(d4.files):
            kk = d4["tr_k"]
            if kk.min() <= k0 and kk.max() >= k1 - 1:
                tabla = (d4["tr_id"], kk, d4["tr_u"], d4["tr_v"])
                print("pistas cargadas de fase4_vo.npz")
            else:
                print(f"fase4_vo.npz cubre frames [{kk.min()}, {kk.max()}], "
                      f"insuficiente para [{k0}, {k1}): se vuelve a rastrear")
    if tabla is None:
        t0 = time.time()
        tr = RastreadorKLT()
        for k in range(k0, k1):
            img = cv2.imread(str(rutas[k]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(rutas[k])
            tr.rastrear(img, k)
        ids, ks, us, vs = [], [], [], []
        for i, hist in tr.tracks.items():
            for (kk_, u, v) in hist:
                ids.append(i); ks.append(kk_); us.append(u); vs.append(v)
        tabla = (np.array(ids, np.int64), np.array(ks, np.int32),
                 np.array(us, np.float32), np.array(vs, np.float32))
        print(f"pistas reconstruidas en {time.time()-t0:.1f} s")

    tid, tk, tu, tv = tabla
    m = (tk >= k0) & (tk < k1)
    tid, tk, tu, tv = tid[m], tk[m], tu[m], tv[m]
    n = pixeles_a_normalizadas(np.column_stack([tu, tv]))

    obs_por_frame = defaultdict(list)
    hist = defaultdict(list)
    orden = np.argsort(tk, kind="stable")
    for j in orden:
        obs_por_frame[int(tk[j])].append((int(tid[j]), n[j]))
        hist[int(tid[j])].append(int(tk[j]))
    largos = np.array([len(v) for v in hist.values()])
    print(f"  {len(hist)} pistas, {len(tid)} observaciones   "
          f"longitud: mediana {np.median(largos):.0f}  p90 {np.percentile(largos,90):.0f}  "
          f"max {largos.max()}")
    print(f"  features por frame: mediana "
          f"{np.median([len(v) for v in obs_por_frame.values()]):.0f}")
    return obs_por_frame, hist


OBS, HIST = cargar_pistas(K0, K1)

# La longitud mediana de las pistas es el parámetro más importante de esta fase y
# no lo controlas desde aquí: viene del KLT. Con mediana 8-20 frames y una ventana
# de 12 clones, la mayoría de las features aportan `2M − 3` con `M` entre 3 y 12,
# o sea entre 3 y 21 restricciones cada una. Si la mediana te sale en 2-3, el
# MSCKF no tiene de dónde sacar información multi-vista y vas a obtener algo
# parecido a la Fase 5 con más código.


# ## 6A.9 - El bucle sobre MH_01
#
# Una decisión que el guion no menciona y que importa: **una feature se usa una
# sola vez**. Cuando se dispara su restricción (porque se perdió o porque uno de
# sus clones va a marginalizarse), sus observaciones se descartan y la pista
# empieza de cero. Si no lo haces, las mismas observaciones entran en varias
# actualizaciones y el filtro cuenta la misma información dos veces: se vuelve
# sobreconfiado exactamente igual que con `Qc` demasiado pequeño, pero por una vía
# que no aparece en ningún barrido de sintonización.
#
# La alternativa que usa OpenVINS es promover esas features a estado (SLAM
# features) en vez de descartarlas. Es mejor y es más código; queda para la Fase 8.


def estado_inicial(k0, bias_gt=False):
    p0, R0, v0, bg_gt, ba_gt = (x[0] for x in gt_en(t_cam_gt[k0]))
    if bias_gt:
        return p0, v0, R0, bg_gt, ba_gt
    return p0, v0, R0, BIAS_GIRO_F1.copy(), np.zeros(3)


def hacer_P0(sp=0.02, sv=0.05, sth_deg=0.5, sbg=2e-3, sba=0.15):
    return np.diag(np.concatenate([
        sp ** 2 * np.ones(3), sv ** 2 * np.ones(3),
        np.deg2rad(sth_deg) ** 2 * np.ones(3),
        sbg ** 2 * np.ones(3), sba ** 2 * np.ones(3)]))


def ejecutar_msckf(obs_por_frame, k0, k1, n_clones=12, factor_q=4.0,
                   sigma_px_mult=1.5, chi2_nivel=0.95, usar_qr=True,
                   joseph=True, marg_alternos=True, bias_gt=False,
                   min_vistas=3, min_paralaje_px=3.0, rms_max_px=4.0,
                   reusar_features=False, verbose=False):
    p0, v0, R0, bg0, ba0 = estado_inicial(k0, bias_gt)
    f = MSCKF(p0, v0, R0, bg0, ba0, hacer_P0(), factor_q=factor_q,
              sigma_px=sigma_px_mult * SIGMA_PX, n_clones_max=n_clones,
              chi2_nivel=chi2_nivel, usar_qr=usar_qr, joseph=joseph,
              min_vistas=min_vistas, min_paralaje_px=min_paralaje_px,
              rms_max_px=rms_max_px)

    pistas = defaultdict(list)          # id -> [(frame, z)]
    vistos_prev = set()
    reg = defaultdict(list)
    n_acc = n_tot = 0
    t_ini = time.time()

    for k in range(k0, k1):
        if k > k0:
            f.predict(imu_entre(t_cam_gt[k - 1], t_cam_gt[k]))
        f.augment(clave=k)
        local = {c: j for j, c in enumerate(f.clave)}

        vistos = set()
        for (i, z) in obs_por_frame.get(k, []):
            pistas[i].append((k, z))
            vistos.add(i)
        perdidas = vistos_prev - vistos
        vistos_prev = vistos

        fuera = f.indices_a_marginalizar() if marg_alternos else \
            ([0, 1, 2] if len(f.clones) > n_clones else [])
        claves_fuera = {f.clave[j] for j in fuera}

        cands, usadas = [], []
        for i in list(pistas.keys()):
            disp = pistas[i]
            dispara = (i in perdidas) or any(c in claves_fuera for c, _ in disp)
            if not dispara:
                continue
            vis = [(local[c], z) for c, z in disp if c in local]
            if len(vis) >= min_vistas:
                cands.append(f.restriccion(np.array([b for _, b in vis]),
                                           [a for a, _ in vis]))
                usadas.append(i)
            if i in perdidas:
                pistas.pop(i, None)

        n_filas = 0
        if cands:
            a_, t_, d_, n_filas = f.update(cands)
            n_acc += a_; n_tot += t_
            reg["d2"].extend(d_)
            reg["d2_t"].extend([t_cam_gt[k]] * len(d_))

        if not reusar_features:
            for i in usadas:
                if i in pistas:
                    pistas[i] = []
        if fuera:
            borradas = set(f.marginalizar(fuera))
            for i in list(pistas.keys()):
                pistas[i] = [(c, z) for c, z in pistas[i] if c not in borradas]

        reg["t"].append(t_cam_gt[k])
        reg["pose"].append(f.T_ws)
        reg["bg"].append(f.bg.copy()); reg["ba"].append(f.ba.copy())
        reg["trP"].append(f.traza())
        reg["n_clones"].append(len(f.clones))
        reg["n_filas"].append(n_filas)

    out = {kk: np.array(vv) for kk, vv in reg.items()}
    out["n_aceptadas"], out["n_features"] = n_acc, n_tot
    out["filtro"], out["cpu"] = f, time.time() - t_ini
    return out


def evaluar(res, etiqueta=""):
    p_est = res["pose"][:, :3, 3]
    p_ref, R_ref = gt_en(res["t"])[0], gt_en(res["t"])[1]
    ate = ate_rmse(p_ref, p_est, with_scale=False)
    bruto = float(np.sqrt(((p_ref - p_est) ** 2).sum(1).mean()))
    ang = np.array([np.degrees(np.linalg.norm(Log(Rg.T @ Re)))
                    for Rg, Re in zip(R_ref, res["pose"][:, :3, :3])])
    tasa = res["n_aceptadas"] / max(res["n_features"], 1)
    d2 = np.median(res["d2"]) if len(res.get("d2", [])) else np.nan
    # consistencia: error real dividido por la sigma que P se cree. >1 sostenido
    # significa filtro sobreconfiado, que es un fallo distinto de tener mal ATE.
    sig = np.sqrt(np.maximum(res["trP"][:, 0], 1e-18))
    ratio = float(np.median(np.linalg.norm(p_est - p_ref, axis=1)[len(sig)//4:]
                            / sig[len(sig)//4:]))
    if etiqueta:
        print(f"{etiqueta:32s} ATE SE(3) {ate:6.3f} m   bruto {bruto:6.3f} m   "
              f"act {np.median(ang):5.2f}°   acept {100*tasa:5.1f} %   "
              f"d²/dof {d2:5.2f}   err/σ {ratio:5.2f}   {res['cpu']:5.1f} s")
    return dict(ate=ate, bruto=bruto, err_ang=ang, tasa=tasa, d2=d2, ratio=ratio)


RES = ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0)
EV = evaluar(RES, "MSCKF, N=12 clones")

_bg_gt_fin = gt_en(RES["t"][-1])[3][0]
_ba_gt_fin = gt_en(RES["t"][-1])[4][0]
print(f"\nfeatures usadas    : {RES['n_features']} "
      f"({RES['n_features']/(K1-K0):.1f} por frame)")
print(f"filas de H antes de la QR: mediana {np.median(RES['n_filas']):.0f}   "
      f"max {RES['n_filas'].max()}   (columnas del estado: {15+6*12})")
print(f"|b_g - GT| final   : {np.linalg.norm(RES['bg'][-1]-_bg_gt_fin):.3e} rad/s")
print(f"|b_a - GT| final   : {np.linalg.norm(RES['ba'][-1]-_ba_gt_fin):.3e} m/s²   "
      f"(inicial {np.linalg.norm(_ba_gt_fin):.3e})")

# ## 6A.10 - Diagnóstico


def graficas(res, ev, titulo=""):
    t = res["t"]
    fig, ax = plt.subplots(3, 2, figsize=(14, 10))

    if len(res.get("d2", [])):
        ax[0, 0].plot(res["d2_t"], res["d2"], ".", ms=1.5, alpha=0.4)
        ax[0, 0].axhline(1.0, c="g", ls=":", lw=1.0, label="consistente (d²/dof = 1)")
        ax[0, 0].set_ylim(0, 6); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("d²/dof por feature")

    for j, nom in enumerate(["pos", "vel", "actitud", "bias giro", "bias accel"]):
        ax[0, 1].semilogy(t, np.maximum(res["trP"][:, j], 1e-14), lw=1.0, label=nom)
    ax[0, 1].legend(fontsize=8, ncol=2); ax[0, 1].set_title("traza de P por bloque")

    bg_gt, ba_gt = gt_en(t)[3], gt_en(t)[4]
    ax[1, 0].plot(t, res["bg"], lw=1.1); ax[1, 0].set_prop_cycle(None)
    ax[1, 0].plot(t, bg_gt, lw=0.9, ls="--", alpha=0.7)
    ax[1, 0].set_title("bias de giro: estimado (—) vs GT (- -)"); ax[1, 0].set_ylabel("rad/s")
    ax[1, 1].plot(t, res["ba"], lw=1.1); ax[1, 1].set_prop_cycle(None)
    ax[1, 1].plot(t, ba_gt, lw=0.9, ls="--", alpha=0.7)
    ax[1, 1].set_title("bias de acelerómetro"); ax[1, 1].set_ylabel("m/s²")

    ax[2, 0].plot(t, res["n_filas"], lw=0.8, label="filas de H")
    ax[2, 0].axhline(15 + 6 * int(np.median(res["n_clones"])), c="r", ls="--", lw=0.9,
                     label="columnas (tope tras QR)")
    ax[2, 0].legend(fontsize=8); ax[2, 0].set_title("tamaño del sistema por update")

    p_est, p_ref = res["pose"][:, :3, 3], gt_en(t)[0]
    ax[2, 1].plot(t, np.linalg.norm(p_est - p_ref, axis=1), lw=1.1)
    ax[2, 1].set_title(f"error de posición sin alinear (ATE SE(3) = {ev['ate']:.3f} m)")
    ax[2, 1].set_ylabel("m")

    for a in ax.ravel():
        a.grid(alpha=0.3); a.set_xlabel("t [s]")
    plt.suptitle(titulo or "Diagnóstico del MSCKF", y=1.00)
    plt.tight_layout(); plt.show()


graficas(RES, EV, "MSCKF sobre MH_01")

_p_est = RES["pose"][:, :3, 3]
_p_ref = gt_en(RES["t"])[0]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ax[0].plot(_p_ref[:, 0], _p_ref[:, 1], lw=1.6, label="GT")
ax[0].plot(_p_est[:, 0], _p_est[:, 1], lw=1.2, ls="--", label="MSCKF")
ax[0].axis("equal"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]"); ax[0].set_title("planta, sin alinear")
for j, nom in enumerate("xyz"):
    ax[1].plot(RES["t"], _p_est[:, j] - _p_ref[:, j], lw=1.0, label=f"e{nom}")
ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_xlabel("t [s]")
ax[1].set_ylabel("error [m]"); ax[1].set_title("error por eje")
plt.tight_layout(); plt.show()

# ## 6A.11 - Experimento: tamaño de la ventana de clones
#
# El entregable 5 del guion. La predicción teórica: con `N` pequeño las features
# se usan con pocas vistas, `2M − 3` es pequeño y se pierde información multi-vista;
# con `N` grande el coste crece como `N³` en el update y como `N²` en memoria, y a
# partir de cierto punto las vistas adicionales aportan poco porque las poses
# lejanas están correlacionadas con las cercanas.


print("--- barrido del tamaño de ventana ---")
BARRIDO_N = []
for _n in [5, 8, 12, 20]:
    _r = ejecutar_msckf(OBS, K0, K1, n_clones=_n, factor_q=4.0)
    _e = evaluar(_r, f"N = {_n:2d} clones")
    BARRIDO_N.append((_n, _e["ate"], _e["tasa"], _r["cpu"],
                      float(np.median(_r["n_filas"]))))
BARRIDO_N = np.array(BARRIDO_N)

print("\n--- barrido del ruido de medida (píxeles) ---")
BARRIDO_PX = []
for _s in [0.5, 1.0, 1.5, 3.0, 6.0]:
    _r = ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, sigma_px_mult=_s)
    _e = evaluar(_r, f"sigma_px = {_s:4.1f} px")
    BARRIDO_PX.append((_s, _e["ate"], _e["tasa"], _e["d2"]))
BARRIDO_PX = np.array(BARRIDO_PX)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(BARRIDO_N[:, 0], BARRIDO_N[:, 1], "o-", lw=1.3)
ax[0].set_xlabel("clones en la ventana"); ax[0].set_ylabel("ATE SE(3) [m]")
a2 = ax[0].twinx()
a2.plot(BARRIDO_N[:, 0], BARRIDO_N[:, 3], "s--", c="C1", lw=1.0)
a2.set_ylabel("CPU [s]", color="C1")
ax[1].semilogx(BARRIDO_PX[:, 0], BARRIDO_PX[:, 1], "o-", lw=1.3)
ax[1].set_xlabel("sigma_px [px]"); ax[1].set_ylabel("ATE SE(3) [m]")
a3 = ax[1].twinx()
a3.semilogx(BARRIDO_PX[:, 0], BARRIDO_PX[:, 3], "s--", c="C1", lw=1.0)
a3.axhline(1.0, c="g", ls=":", lw=0.9)
a3.set_ylabel("d²/dof mediano", color="C1")
for a in ax:
    a.grid(alpha=0.3, which="both")
plt.suptitle("Ventana de clones y ruido de medida", y=1.02)
plt.tight_layout(); plt.show()

# La curva de la derecha es la que hay que saber leer: el `sigma_px` que hace
# `d²/dof ≈ 1` es el **estadísticamente correcto**, y casi nunca coincide con el
# que minimiza el ATE. Si el óptimo de ATE está a la derecha del punto de
# consistencia, tu filtro necesita ruido de medida inflado para compensar errores
# que no son de medida: linealización, extrínseca imperfecta, sincronización.
# Eso es un diagnóstico, no una sintonización.


# ## 6A.12 - Compresión QR: equivalencia y coste
#
# La QR no es una aproximación. `H = QR` con `Q` ortonormal, y como el ruido es
# `σ²I`, `QᵀσI Q = σ²I`: el sistema comprimido es **exactamente** el mismo problema
# de mínimos cuadrados. Lo que cambia es que resuelves un sistema de `n × n` en vez
# de uno de `filas × filas`. Se comprueba, no se cree.


_r_qr = ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, usar_qr=True)
_r_no = ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, usar_qr=False)
_e_qr, _e_no = evaluar(_r_qr, "con compresión QR"), evaluar(_r_no, "sin compresión QR")
_dif = np.abs(_r_qr["pose"][:, :3, 3] - _r_no["pose"][:, :3, 3]).max()
print(f"\nmáxima diferencia de trayectoria: {_dif:.3e} m   "
      f"(debe ser ruido numérico, no una diferencia de resultado)")
print(f"CPU: con QR {_r_qr['cpu']:.1f} s   sin QR {_r_no['cpu']:.1f} s   "
      f"({_r_no['cpu']/max(_r_qr['cpu'],1e-9):.2f}x)")

# ## 6A.13 - Trampas y tests negativos
#
# | Trampa | Síntoma |
# |---|---|
# | Mezclar JPL y Hamilton | Converge en traslación pero la actitud se va |
# | Triangular con XYZ / DLT en vez de profundidad inversa | Features a 10⁶ m; §6A.4 lo mide |
# | No filtrar por paralaje antes de triangular | Features degeneradas contaminan el update |
# | Espacio nulo derecho en vez de izquierdo | `AᵀH_f ≠ 0`; residuos que no cierran |
# | `R_o` sin transformar | Con `A` ortonormal no hace falta; con `A` no ortonormal, sí |
# | Sin gating χ² | Un outlier tumba el filtro |
# | Marginalizar los clones más antiguos consecutivos | Se pierde paralaje |
# | Ventana demasiado corta (N < 8) | Poca información multi-vista |
# | **Reutilizar las observaciones de una feature ya usada** | Sobreconfianza silenciosa (no está en el guion) |
#
# Las cuatro últimas tienen flag en `ejecutar_msckf`. Dos avisos para leer la
# tabla sin sacar conclusiones de más:
#
# **El gating, el filtro de paralaje y el de reproyección pueden no cambiar nada.**
# No cazan outliers si no los hay. Si las tres filas salen idénticas a la
# referencia, eso dice que el front-end de *esa ventana* no está produciendo
# basura, no que las tres protecciones sobren. La forma de comprobar que sirven es
# corromper deliberadamente un porcentaje de las observaciones, como se hizo en la
# Fase 5.12, no mirar el ATE del caso limpio.
#
# **La marginalización alterna y la reutilización de observaciones dependen del
# front-end.** El argumento del guion para descartar clones alternos es conservar
# paralaje; si tus pistas son largas, la ventana ya tiene paralaje de sobra y
# descartar consecutivos puede salir igual o mejor. La reutilización tiene un
# argumento teórico sólido —contar dos veces la misma observación infla la
# confianza— pero también aporta observaciones nuevas en cada pasada, y cuál de los
# dos efectos domina es una cuestión empírica que depende de la longitud de las
# pistas. Por eso la línea de abajo imprime **ATE y `err/σ` juntos**: la conclusión
# que buscas es si el ATE baja *a costa de* que `err/σ` suba. Si bajan los dos, la
# información extra era real. Si el ATE baja y `err/σ` sube, has comprado precisión
# con sobreconfianza, y la sobreconfianza es lo que hace que el filtro deje de
# escuchar a la visión más adelante, cuando de verdad la necesita.
#
# Mi recomendación por defecto sigue siendo no reutilizar, porque el modo de fallo
# es silencioso y la alternativa correcta (promover esas features a estado, como
# hace OpenVINS) es la de la Fase 8. Pero es una recomendación, no un resultado:
# mide tus dos números antes de decidir.


print("--- tests negativos ---")
evaluar(RES, "referencia (N=12)")
evaluar(ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, marg_alternos=False),
        "marginalizar consecutivos")
evaluar(ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, chi2_nivel=1 - 1e-12),
        "sin gating χ² efectivo")
evaluar(ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, min_paralaje_px=0.0),
        "sin filtro de paralaje")
evaluar(ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, rms_max_px=1e6),
        "sin filtro de reproyección")
_r_reuso = ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, reusar_features=True)
_e_reuso = evaluar(_r_reuso, "reutilizando observaciones")
print(f"  -> err/σ: {_e_reuso['ratio']:.2f} al reutilizar vs {EV['ratio']:.2f} de referencia")
print(f"     ATE  : {_e_reuso['ate']:.3f} m vs {EV['ate']:.3f} m")
evaluar(ejecutar_msckf(OBS, K0, K1, n_clones=12, factor_q=4.0, bias_gt=True),
        "con los bias del GT (cota)")

_P = RES["filtro"].P
_ev = np.linalg.eigvalsh(0.5 * (_P + _P.T))
print(f"\nautovalores de P al final: min {_ev.min():+.3e}   max {_ev.max():.3e}")
print(f"asimetría |P - Pᵀ|_max   : {np.abs(_P - _P.T).max():.3e}")
assert _ev.min() > -1e-10 * _ev.max(), "P ha dejado de ser definida positiva"

# ## 6A.14 - Observabilidad: por qué el ATE no baja de cierto punto
#
# Un VIO tiene **4 direcciones no observables**: las 3 traslaciones globales y el
# **yaw** alrededor de la gravedad. Roll y pitch sí son observables, porque la
# gravedad da una referencia absoluta.
#
# El problema es que el sistema **linealizado** del EKF no lo sabe. Los jacobianos
# se evalúan en estimaciones distintas en instantes distintos, así que el espacio
# nulo del sistema linealizado tiene dimensión 3 en vez de 4: el filtro **gana
# información espuria en yaw**. Consecuencia: se vuelve sobreconfiado y acaba
# derivando más de lo que su covarianza dice. Se ve en las gráficas como una traza
# de `P` en actitud que baja y baja mientras el error real no baja.
#
# Dos remedios, los dos en OpenVINS:
#
# - **FEJ** (First-Estimates Jacobians): evalúa siempre los jacobianos en la
#   *primera* estimación de cada estado. Barato: guardas `p̄_i`, `R̄_i` del momento
#   del clonado y los usas en `jacobianos_feature` en vez de los actuales.
# - **OC-EKF**: proyecta los jacobianos para forzar la dimensión correcta del
#   espacio nulo.
#
# No los implemento aquí, pero el diagnóstico sí conviene tenerlo: compara la
# desviación típica que `P` predice para la posición con el error real. Si `P` dice
# 5 cm y el error es de 40 cm, el filtro es inconsistente y **subir `Qc` no lo
# arregla**, porque el problema no es el ruido de proceso sino la linealización.


_sigma_pred = np.sqrt(RES["trP"][:, 0])
_err_real = np.linalg.norm(RES["pose"][:, :3, 3] - gt_en(RES["t"])[0], axis=1)
print("consistencia de la covarianza de posición:")
print(f"  sigma predicha por P (final) = {_sigma_pred[-1]:.3f} m")
print(f"  error real (final)           = {_err_real[-1]:.3f} m")
print(f"  ratio error/sigma            = {_err_real[-1]/max(_sigma_pred[-1],1e-9):.1f}"
      "   (>3 sostenido = filtro sobreconfiado)")

plt.figure(figsize=(11, 4))
plt.plot(RES["t"], _err_real, lw=1.2, label="error real")
plt.plot(RES["t"], 3 * _sigma_pred, lw=1.0, ls="--", label="3σ que predice P")
plt.xlabel("t [s]"); plt.ylabel("m"); plt.grid(alpha=0.3); plt.legend()
plt.title("Consistencia: el error real debería quedar dentro de 3σ el 99 % del tiempo")
plt.tight_layout(); plt.show()

# ### Si quieres contrastar con `Edwinem/msckf_tutorial`
#
# La tabla de traducción entre su convenio (Mourikis/JPL) y el nuestro:
#
# | Concepto | Mourikis / repo | Aquí |
# |---|---|---|
# | Rotación en el estado | `q_IG` (JPL), representa `R_IG` = mundo → IMU | `R_ws` = body → mundo, **transpuesta** |
# | Orden del error state | `[δθ, δb_g, δv, δb_a, δp]` | `[δp, δv, δθ, δb_g, δb_a]` |
# | Perturbación | `δq ≈ [½δθ, 1]` (JPL, local) | `R = R̄·Exp(δθ)` (derecha/local) |
# | Producto de cuaterniones | JPL: `q_a ⊗ q_b` invierte el orden respecto de Hamilton | Hamilton (scipy) |
# | Clon | pose de **cámara** | pose de **body**; extrínseca solo en la medida |
# | `∂p_C/∂δθ` | `[p_C]×` | `R_bcᵀ[d̄]×` |
# | Espacio nulo | Givens | SVD |
#
# La comprobación que zanja el convenio en dos líneas, y que conviene hacer antes
# de comparar nada: multiplica dos cuaterniones con su función y con la tuya. Si
# el resultado difiere en el signo de la parte vectorial, es JPL contra Hamilton.


# ## 6A.15 - Contra las fases anteriores


print("comparación sobre la MISMA ventana:")
_ts_dr = t_imu[(t_imu >= t_cam_gt[K0]) & (t_imu <= t_cam_gt[K1 - 1])]
_f_dr = MSCKF(*estado_inicial(K0), hacer_P0(), factor_q=4.0)
_p_dr = np.zeros((len(_ts_dr), 3)); _p_dr[0] = _f_dr.p
for _i in range(1, len(_ts_dr)):
    _f_dr.predict(imu_entre(_ts_dr[_i - 1], _ts_dr[_i]))
    _p_dr[_i] = _f_dr.p
_ate_dr = ate_rmse(gt_en(_ts_dr)[0], _p_dr, with_scale=False)
print(f"  IMU sola (Fase 3)              : ATE SE(3) = {_ate_dr:8.2f} m")

_ate_f5 = None
if ENTRADA_F5.exists():
    _d5 = np.load(ENTRADA_F5, allow_pickle=True)
    _ate_f5 = float(_d5["ate_se3"])
    print(f"  ESKF loosely-coupled (Fase 5)  : ATE SE(3) = {_ate_f5:8.3f} m "
          f"(modo '{_d5['modo']}')")
print(f"  MSCKF tightly-coupled (Fase 6A): ATE SE(3) = {EV['ate']:8.3f} m")
if _ate_f5:
    print(f"  -> mejora sobre la Fase 5: {_ate_f5/max(EV['ate'],1e-9):.2f}x")

# La comparación es limpia porque las dos fases arrancan del mismo estado, usan la
# misma IMU, el mismo front-end y la misma ventana. Lo único que cambia es **qué se
# hace con las correspondencias**: comprimirlas en una pose relativa (Fase 5) o
# usarlas en crudo con su estructura marginalizada (Fase 6A). Si la mejora es
# pequeña, mira la longitud mediana de las pistas antes que la sintonización: con
# tracks de 3-4 frames el MSCKF tiene poco que marginalizar.


# ## 6A.16 - Guardar


_q = Rotation.from_matrix(RES["pose"][:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
SALIDA.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    SALIDA,
    k0=K0, k1=K1, t=RES["t"],
    p_est=RES["pose"][:, :3, 3], q_est_wxyz=_q,
    bg=RES["bg"], ba=RES["ba"], trP=RES["trP"],
    n_clones=RES["n_clones"], n_filas=RES["n_filas"],
    d2=np.array(RES["d2"]), d2_t=np.array(RES["d2_t"]),
    ate_se3=EV["ate"], err_ang=EV["err_ang"], tasa_aceptacion=EV["tasa"],
    ate_dead_reckoning=_ate_dr,
    ate_fase5=(_ate_f5 if _ate_f5 is not None else np.nan),
    barrido_n_clones=BARRIDO_N, barrido_sigma_px=BARRIDO_PX,
    P_final=RES["filtro"].P,
    K=K, dist=dist, T_imu_cam=T_imu_cam, T0_ns=np.int64(T0_NS),
)
print(f"Guardado en {SALIDA} ({SALIDA.stat().st_size / 1e6:.2f} MB)")

print("\nRESUMEN DE LA FASE 6A")
print(f"  ventana                      : [{t_cam_gt[K0]:.1f}, {t_cam_gt[K1-1]:.1f}] s "
      f"({desp_rel[K0:K1-1].sum():.1f} m)")
print(f"  clones                       : {int(np.median(RES['n_clones']))} "
      f"(estado de {15+6*int(np.median(RES['n_clones']))} dimensiones)")
print(f"  features procesadas          : {RES['n_features']}   "
      f"aceptadas {100*EV['tasa']:.1f} %")
print(f"  d²/dof mediano               : {EV['d2']:.2f}   (1.0 = consistente)")
print(f"  ATE SE(3)                    : {EV['ate']:.3f} m")
print(f"  error de actitud (mediana)   : {np.median(EV['err_ang']):.2f}°")
print(f"  |b_g - GT| final             : {np.linalg.norm(RES['bg'][-1]-_bg_gt_fin):.3e} rad/s")
print(f"  |b_a - GT| final             : {np.linalg.norm(RES['ba'][-1]-_ba_gt_fin):.3e} m/s²")
print(f"  CPU                          : {RES['cpu']:.1f} s para "
      f"{t_cam_gt[K1-1]-t_cam_gt[K0]:.0f} s de datos "
      f"({(t_cam_gt[K1-1]-t_cam_gt[K0])/max(RES['cpu'],1e-9):.2f}x tiempo real)")

# ## Test de aceptación de la Fase 6A
#
# **1.** Sin mirar: explica por qué se proyecta al espacio nulo de `H_f` y por qué
# la dimensión que queda es exactamente `2M − 3`. Comprueba tu explicación con el
# caso `M = 2` y la restricción epipolar de la Fase 4.
#
# **2.** En §6A.2 se observa que `H_f,i = −H_x,i[bloque δp_i]`. Explica qué
# degeneración física expresa esa igualdad y por qué implica que el rango de `H_f`
# es 3 y no menos (¿cuándo sería menos?).
#
# **3.** A 2 km la triangulación por profundidad inversa da 250 m de error y aun
# así su restricción es útil. Argumenta qué componente de la información aporta esa
# feature y cuál no, y por qué el criterio de rechazo tiene que ser el residuo de
# reproyección y no la profundidad estimada.
#
# **4.** El guion §6A.2 clona **poses de cámara** y aquí se clonan **poses de
# body**. Escribe el jacobiano de aumento `J` para el caso del guion y comprueba
# que aparece el término `−R_wsᵀ[p_bc]×`. ¿En qué situación práctica compensa
# clonar la cámara (pista: extrínseca online)?
#
# **5.** En el test negativo de reutilización de observaciones, el ATE apenas
# cambia pero el `d²/dof` sí. Explica por qué la consistencia detecta el problema
# antes que el error, y relaciónalo con el mismo argumento de la tasa de aceptación
# de la Fase 5.11.
#
# **6.** Con `N` clones y `F` features por update, escribe el coste del update con
# y sin compresión QR. ¿A partir de qué número de filas compensa? Contrasta con los
# tiempos medidos en §6A.12.
#
# **7.** La covarianza de posición que predice `P` es sistemáticamente menor que el
# error real. Explica el mecanismo (§6A.14) y por qué subir `Qc` enmascara el
# síntoma sin arreglar la causa.
