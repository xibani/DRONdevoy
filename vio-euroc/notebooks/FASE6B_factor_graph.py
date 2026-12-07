# Generated from: FASE6B_factor_graph.ipynb
# Converted at: 2026-08-26
#
# # Fase 6B - Camino de la optimización: factor graph con preintegración (GTSAM)
#
# Entradas:  `fase1_sync.npz`, `fase2_calib.npz`, `fase4_vo.npz`
# Salidas:   `results/MH_01_easy/fase6b_gtsam.npz`
#
# **Objetivo:** montar el back-end que usan VINS-Mono, ORB-SLAM3 y Kimera, y
# entender por qué su modo de fallo es completamente distinto al del filtro.
#
# **Criterio de éxito:** un grafo con `CombinedImuFactor` + factores de proyección,
# optimizado incrementalmente, con ATE SE(3) por debajo del MSCKF de la Fase 6A
# sobre la misma ventana; y una versión fixed-lag con coste por keyframe acotado.
#
# ---
#
# ## 6B.0 - Erratas del guion, verificadas antes de escribir código
#
# El guion de esta fase tiene cuatro cosas que no compilan o que no hacen lo que
# dicen. Las he comprobado una a una contra `gtsam` 4.2.2 (el único wheel que hay
# en PyPI) sobre un banco sintético antes de tocar MH_01. Van aquí arriba porque
# tres de ellas fallan **en silencio**, y una tarde perdida buscando un bug de
# convenios que en realidad es un bug del binding no le enseña nada a nadie.
#
# **(1) `IncrementalFixedLagSmoother` no está en `gtsam`.** §6B.6 escribe
# `gtsam.IncrementalFixedLagSmoother` y `gtsam.FixedLagSmootherKeyTimestampMap`.
# Las dos viven en `gtsam_unstable`. Además, la llamada extra `isam.update()` sin
# argumentos que recomienda §6B.5 **no existe** en `FixedLagSmoother`: solo
# `ISAM2` tiene esa sobrecarga.
#
# **(2) Los smart factors rechazan el kernel robusto.** §6B.4 pasa un
# `noiseModel.Robust` a `SmartProjectionPose3Factor`. Lanza
# `RuntimeError: SmartFactorBase: needs isotropic`. El Huber solo vale en
# `GenericProjectionFactorCal3_S2`.
#
# **(3) Y el rechazo de outliers propio del smart factor está roto en el wheel.**
# Esto es lo peor que hay en esta fase. Test mínimo, tres cámaras mirando un punto,
# perturbando la última pose (el factor **debe** dar error > 0):
#
# ```
# default                                    error = 23.0714
# setRankTolerance(1.0)                      error = 23.0714
# setEnableEPI(False)                        error = 23.0714
# setLandmarkDistanceThreshold(1e10)         error =  0.0000   <-
# setDynamicOutlierRejectionThreshold(8.0)   error =  0.0000   <-
# ```
#
# Con **cualquier** valor distinto de cero, esos dos setters hacen que el factor
# contribuya exactamente cero. Ni excepción ni aviso: el optimizador ignora la
# visión y te devuelve la solución de solo-IMU. En mi barrido eso era la diferencia
# entre 0.28 m y 25 m de ATE, y la única pista era que el número coincidía con el
# de no meter visión. La nota de §6B.4 ("comprueba los nombres con `dir(gtsam)`")
# no protege: los nombres son correctos, el comportamiento no. **Regla: no llames a
# esos dos setters.** El test está en §6B.8 para que lo repitas si actualizas GTSAM.
#
# **(4) La trampa de las sigmas de `Pose3` no se manifiesta donde dice §6B.8.**
# Invirtiendo el orden a `[trans, rot]`, el error de posición sale *mejor*
# (0.0066 m frente a 0.0265 m) porque el prior de traslación queda más apretado. Lo
# que se degrada 6.7× es la **actitud**: 0.415° frente a 0.062°. Si mides solo ATE
# de traslación, no lo ves. Está en el test negativo de §6B.4.
#
# ### Y una decisión de diseño que el guion no plantea
#
# §6B.4 propone sustituir los priors de GT por factores de proyección y optimizar
# el grafo con Levenberg-Marquardt. **Eso no converge**, y no por un bug: §6B.6 lo
# mide. La fase se reorganiza alrededor de ese hecho, porque es el que separa de
# verdad el factor graph del filtro.
#
# ### Entorno
#
# `pip install gtsam` trae la 4.2.2, que declara `numpy<2.0.0`. Si tu entorno tiene
# OpenCV ≥ 4.11 (que pide `numpy>=2`), la instalación te degrada numpy y rompe
# `cv2`. Usa un venv separado para las Fases 6B y 7, o baja a OpenCV 4.10, que
# convive con numpy 1.26.


import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import gtsam
import gtsam_unstable
from gtsam import (Cal3_S2, NonlinearFactorGraph, Point3, Pose3,
                   PriorFactorPose3, PriorFactorVector, Rot3, Values)
from gtsam.symbol_shorthand import B, L, V, X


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
ENTRADA_F6A = RES_DIR / "fase6a_msckf.npz"
SALIDA = RES_DIR / "fase6b_gtsam.npz"

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from anexo_utils import G_W, Exp, Log, ate_rmse                      # noqa: E402

np.set_printoptions(precision=6, suppress=True)
G_MAG = float(np.linalg.norm(G_W))
print(f"raíz = {RAIZ}   OpenCV {cv2.__version__}   GTSAM {gtsam.__version__ if hasattr(gtsam,'__version__') else '4.2.2'}")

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
t_cam_gt = d2["t_cam_gt"]
desp_rel = d2["desp_rel"]

FU, FV, CU, CV = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
F_MEDIA = 0.5 * (FU + FV)

print(f"{len(rutas)} frames con GT   focal media {F_MEDIA:.1f} px   g = {G_MAG:.4f} m/s²")

# Las dos utilidades de la Fase 6A, sin cambios. `imu_entre` interpola exactamente
# en los extremos para que la suma de `dt` sea el intervalo de cámara al bit; eso
# importa aún más aquí, porque GTSAM acumula la covarianza muestra a muestra.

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


# ## 6B.1 - Filtro contra optimización, y qué cambia de verdad
#
# La tabla del guion §6B.1 es correcta pero se queda corta en la fila que importa.
# "Robustez a mala inicialización: filtro baja, grafo alta" es exactamente al revés
# de lo que se mide en §6B.6: el MSCKF de la Fase 6A arrancó de bias cero y
# convergió; el mismo problema en batch con LM aterriza en un mínimo local a 1.18 m
# y 11° de actitud.
#
# La razón es que **son robustos a cosas distintas**. El filtro es robusto a una
# mala inicialización porque procesa las medidas en orden temporal: cada update
# corrige el estado antes de que el siguiente se linealice, así que el punto de
# linealización nunca se aleja mucho. Lo que el filtro no puede hacer es volver
# atrás: si una linealización temprana fue mala, ese error está marginalizado y no
# se recupera. El batch puede re-linealizar todo, pero necesita que el punto de
# partida esté ya en la cuenca correcta, y un dead reckoning de 70 s con bias
# desconocido no lo está ni de lejos.
#
# La conclusión práctica, que es la que estructura esta fase: **el factor graph que
# funciona es incremental**, no batch. iSAM2 no es una optimización de coste sobre
# el batch, es lo que hace que el problema sea resoluble, porque combina la
# ventaja del filtro (nunca extrapolas más de un keyframe) con la del grafo
# (re-linealizas lo que haga falta hacia atrás).
#
# | | MSCKF (Fase 6A) | Factor graph batch | Factor graph incremental |
# |---|---|---|---|
# | Linealización | una vez, al llegar la medida | todas, desde el arranque | todas, desde una solución ya buena |
# | Estados pasados | marginalizados | re-optimizables | re-optimizables |
# | Coste por keyframe | acotado y predecible | O(n³) sobre todo el historial | acotado en la práctica, no en el peor caso |
# | Falla cuando... | la linealización temprana es mala | el punto de partida está fuera de la cuenca | igual que el filtro, pero se recupera |


# ## 6B.2 - Preintegración: las dos propiedades, verificadas sobre MH_01
#
# La explicación de §6B.2 es correcta y no la repito. Lo que sí hace falta es
# **verificar sus dos afirmaciones** sobre datos reales, porque las dos son la
# razón de que todo esto funcione y las dos son fáciles de dar por buenas sin
# comprobarlas.
#
# **Afirmación 1: `ΔR_ij`, `Δv_ij`, `Δp_ij` no dependen de `R_i, v_i, p_i`.**
# Se comprueba prediciendo desde dos estados iniciales arbitrariamente distintos y
# mirando si la pose relativa resultante es la misma.
#
# **Afirmación 2: la corrección de bias de primer orden vale.** Se comprueba
# comparando `predict` con un bias nuevo sobre una preintegración vieja contra
# re-integrar las 200 muestras con ese bias. La diferencia debe ser de segundo
# orden en `δb`, o sea escalar ×100 cuando `δb` escala ×10.


def hacer_params(tipo="combined", arriba=True):
    """Parámetros de preintegración. `MakeSharedU` = mundo z-arriba (EuRoC)."""
    mk = (gtsam.PreintegrationCombinedParams if tipo == "combined"
          else gtsam.PreintegrationParams)
    p = mk.MakeSharedU(G_MAG) if arriba else mk.MakeSharedD(G_MAG)
    # OJO: son densidades espectrales al cuadrado, en continuo. GTSAM divide por
    # dt internamente en cada integrateMeasurement para pasar a discreto.
    p.setAccelerometerCovariance(np.eye(3) * SIGMA_A ** 2)
    p.setGyroscopeCovariance(np.eye(3) * SIGMA_G ** 2)
    p.setIntegrationCovariance(np.eye(3) * 1e-8)
    if tipo == "combined":
        p.setBiasAccCovariance(np.eye(3) * SIGMA_BA ** 2)
        p.setBiasOmegaCovariance(np.eye(3) * SIGMA_BG ** 2)
        p.setBiasAccOmegaInit(np.eye(6) * 1e-5)
    return p


def preintegrar(params, bias, ta, tb, orden_ok=True):
    """Preintegra el tramo [ta, tb]. `integrateMeasurement(acc, gyro, dt)`.

    El acelerómetro va PRIMERO, al revés que el orden de columnas del CSV de
    EuRoC (que es t, wx, wy, wz, ax, ay, az). Es el error clásico de esta fase.
    """
    pim = (gtsam.PreintegratedCombinedMeasurements(params, bias)
           if isinstance(params, gtsam.PreintegrationCombinedParams)
           else gtsam.PreintegratedImuMeasurements(params, bias))
    chunk = imu_entre(ta, tb)
    for k in range(len(chunk) - 1):
        dt = chunk[k + 1, 0] - chunk[k, 0]
        if dt <= 0:
            continue
        if orden_ok:
            pim.integrateMeasurement(chunk[k, 4:7], chunk[k, 1:4], dt)
        else:
            pim.integrateMeasurement(chunk[k, 1:4], chunk[k, 4:7], dt)
    return pim


_PC = hacer_params("combined")
_b0 = gtsam.imuBias.ConstantBias(np.zeros(3), BIAS_GIRO_F1)
_ta = T_ARRANQUE + 5.0
_pim = preintegrar(_PC, _b0, _ta, _ta + 0.25)

print("--- afirmación 1: invarianza al estado inicial ---")
for _nom, _s in [("estado A", gtsam.NavState(Pose3(), np.array([1.0, 0.0, 0.0]))),
                 ("estado B", gtsam.NavState(
                     Pose3(Rot3(Exp(np.array([0.3, -0.2, 0.9]))), Point3(5.0, -2.0, 3.0)),
                     np.array([-0.4, 1.1, 0.2])))]:
    _sp = _pim.predict(_s, _b0)
    _dR = _s.pose().rotation().matrix().T @ _sp.pose().rotation().matrix()
    print(f"  {_nom}: |R_iᵀR_j − ΔR_ij| = "
          f"{np.abs(_dR - _pim.deltaRij().matrix()).max():.3e}")

print("--- afirmación 2: corrección de bias de primer orden ---")
print(f"  {'|δb_g|':>10} {'err posición [m]':>18} {'err actitud [deg]':>18}")
_s0 = gtsam.NavState(Pose3(), np.zeros(3))
_u = np.array([1.0, -2.0, 1.5]); _u /= np.linalg.norm(_u)
for _m in [1e-4, 1e-3, 1e-2, 5e-2]:
    _b2 = gtsam.imuBias.ConstantBias(np.zeros(3), BIAS_GIRO_F1 + _u * _m)
    _apx = _pim.predict(_s0, _b2)                              # corrección lineal
    _ext = preintegrar(_PC, _b2, _ta, _ta + 0.25).predict(_s0, _b2)   # re-integrado
    _dp = np.linalg.norm(_apx.pose().translation() - _ext.pose().translation())
    _da = np.rad2deg(np.linalg.norm(Log(
        _ext.pose().rotation().matrix().T @ _apx.pose().rotation().matrix())))
    print(f"  {_m:10.0e} {_dp:18.3e} {_da:18.3e}")

# El error escala ×100 cuando `δb` escala ×10: es cuadrático, o sea que el término
# de primer orden está bien y el residuo es genuinamente de segundo orden. Eso te
# da el criterio para `resetIntegrationAndSetBias`: mientras el bias se mueva
# ~1e-3 rad/s entre re-linealizaciones, la corrección lineal cuesta 3e-7 m, seis
# órdenes por debajo del ruido de la medida, y re-integrar no aporta nada.


# ## 6B.3 - Hola mundo: IMU + "medidas de pose" del GT
#
# Antes de meter visión, la mecánica. Aquí las medidas externas son poses del GT;
# en el sistema real serán los factores de proyección. Si esto no da centímetros,
# el problema no es la visión.
#
# Un cambio respecto de §6B.3: el guion pone un prior de pose en **cada** keyframe,
# y así el resultado sale bien por construcción (los priors dominan y la IMU casi
# no trabaja). Aquí se parametriza cada cuántos keyframes entra el prior, para ver
# cuánto aguanta la preintegración sola.

KF_STRIDE = 5                                   # 20 Hz / 5 = 4 keyframes por segundo
K0 = int(np.searchsorted(t_cam_gt, T_ARRANQUE))
N_FRAMES = 1400
K1 = min(K0 + N_FRAMES, len(rutas) - 1)
KFS = list(range(K0, K1, KF_STRIDE))
T_KF = t_cam_gt[KFS]
print(f"ventana: frames [{K0}, {K1}) -> {len(KFS)} keyframes cada {KF_STRIDE} frames "
      f"({np.median(np.diff(T_KF))*1000:.0f} ms), "
      f"[{T_KF[0]:.1f}, {T_KF[-1]:.1f}] s, {desp_rel[K0:K1-1].sum():.1f} m")

GT_P, GT_R, GT_V, GT_BG, GT_BA = gt_en(T_KF)


def sigmas_pose(rot_deg, trans_m, rot_primero=True):
    """Sigmas de un PriorFactorPose3. El orden de GTSAM es [rot(3), trans(3)]."""
    r = np.deg2rad(rot_deg) * np.ones(3)
    t = trans_m * np.ones(3)
    return gtsam.noiseModel.Diagonal.Sigmas(
        np.concatenate([r, t] if rot_primero else [t, r]))


def hola_mundo(cada=1, orden_ok=True, arriba=True, rot_primero=True,
               bias_gt=True, verbose=False):
    graph, init = NonlinearFactorGraph(), Values()
    params = hacer_params("imu", arriba)
    bias0 = gtsam.imuBias.ConstantBias(
        GT_BA[0] if bias_gt else np.zeros(3),
        GT_BG[0] if bias_gt else BIAS_GIRO_F1)
    pose0 = Pose3(Rot3(GT_R[0]), Point3(*GT_P[0]))

    graph.add(PriorFactorPose3(X(0), pose0, sigmas_pose(0.6, 0.05, rot_primero)))
    graph.add(PriorFactorVector(V(0), GT_V[0], gtsam.noiseModel.Isotropic.Sigma(3, 0.05)))
    graph.add(gtsam.PriorFactorConstantBias(
        B(0), bias0, gtsam.noiseModel.Isotropic.Sigma(6, 1e-3)))
    init.insert(X(0), pose0); init.insert(V(0), GT_V[0]); init.insert(B(0), bias0)

    estado = gtsam.NavState(pose0, GT_V[0])
    for i in range(1, len(KFS)):
        pim = preintegrar(params, bias0, T_KF[i - 1], T_KF[i], orden_ok)
        graph.add(gtsam.ImuFactor(X(i - 1), V(i - 1), X(i), V(i), B(0), pim))
        if i % cada == 0:
            graph.add(PriorFactorPose3(
                X(i), Pose3(Rot3(GT_R[i]), Point3(*GT_P[i])),
                sigmas_pose(1.2, 0.1, rot_primero)))
        estado = pim.predict(estado, bias0)      # inicialización gratis y buena
        init.insert(X(i), estado.pose()); init.insert(V(i), estado.velocity())

    res = gtsam.LevenbergMarquardtOptimizer(graph, init).optimize()
    return evalua_values(res, "hola mundo" if verbose else None)


def evalua_values(vals, etiqueta=None, n=None):
    n = n if n is not None else len(KFS)
    p = np.array([vals.atPose3(X(i)).translation() for i in range(n)])
    a = np.array([np.rad2deg(np.linalg.norm(Log(
        GT_R[i].T @ vals.atPose3(X(i)).rotation().matrix()))) for i in range(n)])
    ate = float(np.sqrt(((p - GT_P[:n]) ** 2).sum(1).mean()))
    if etiqueta:
        print(f"  {etiqueta:44s} ATE {ate:8.4f} m   actitud {a.mean():7.4f}°")
    return dict(p=p, ang=a, ate=ate)


print("\n--- hola mundo, y qué pasa al espaciar los priors ---")
HM = {}
for _et, _kw in [("prior en cada KF (0.25 s)", dict(cada=1)),
                 ("prior cada 8 KF (2 s)", dict(cada=8)),
                 ("prior cada 20 KF (5 s)", dict(cada=20))]:
    HM[_et] = hola_mundo(**_kw)
    print(f"  {_et:44s} ATE {HM[_et]['ate']:8.4f} m   "
          f"actitud {HM[_et]['ang'].mean():7.4f}°")


# ### Los tests negativos
#
# Las cuatro trampas de §6B.8 que se pueden reproducir aquí. Las dos primeras
# gritan; las dos últimas no, y por eso están.

print("\n--- tests negativos ---")
NEG = {}
for _et, _kw in [("NEG: integrateMeasurement(gyro, acc)", dict(orden_ok=False)),
                 ("NEG: MakeSharedD en vez de MakeSharedU", dict(arriba=False)),
                 ("NEG: sigmas de Pose3 en orden [trans, rot]", dict(rot_primero=False)),
                 ("NEG: bias inicial cero", dict(bias_gt=False, cada=8))]:
    try:
        NEG[_et] = hola_mundo(**_kw)
        print(f"  {_et:44s} ATE {NEG[_et]['ate']:8.4f} m   "
              f"actitud {NEG[_et]['ang'].mean():7.4f}°")
    except Exception as _e:
        print(f"  {_et:44s} EXCEPCIÓN {type(_e).__name__}")

# **Lectura de los dos últimos.** El orden `[trans, rot]` da un ATE de traslación
# *mejor* que el correcto, porque el prior de traslación queda más apretado; lo que
# se degrada es la actitud. Es la misma familia de error que la trampa del
# cuaternión de la Fase 7: **el ATE de traslación es ciego a los errores de
# convención**. Por eso `evalua_values` devuelve siempre las dos cosas.
#
# El bias inicial cero con `ImuFactor` no se arregla optimizando: `ImuFactor` usa un
# único `B(0)` con un prior apretado, así que el grafo no tiene libertad para
# corregirlo. Ese es exactamente el argumento para `CombinedImuFactor`.


# ## 6B.4 - `CombinedImuFactor`: un bias por keyframe
#
# `ImuFactor` asume bias constante en toda la trayectoria y lo ancla a `B(0)`. Para
# estimar el bias como random walk hace falta un `B(i)` por keyframe y el factor
# que conecta `B(i-1)` con `B(i)` con la covarianza del random walk. Eso es
# `CombinedImuFactor`, 15 dimensiones de residuo en vez de 9.


def esqueleto_inercial(cada=None, bias_gt=False, sigma_bias_prior=0.5,
                       sigma_pose0=(0.6, 0.05), sigma_v0=0.05, n=None):
    """Grafo con priors en X0/V0/B0 y CombinedImuFactor entre keyframes.

    Si `cada` no es None, añade también priors de pose del GT cada `cada`
    keyframes (modo hola-mundo). Si es None, el único ancla es X(0): es el
    esqueleto sobre el que se monta la visión.
    """
    n = n if n is not None else len(KFS)
    graph, init = NonlinearFactorGraph(), Values()
    params = hacer_params("combined")
    bias0 = gtsam.imuBias.ConstantBias(
        GT_BA[0] if bias_gt else np.zeros(3),
        GT_BG[0] if bias_gt else BIAS_GIRO_F1)
    pose0 = Pose3(Rot3(GT_R[0]), Point3(*GT_P[0]))

    graph.add(PriorFactorPose3(X(0), pose0, sigmas_pose(*sigma_pose0)))
    graph.add(PriorFactorVector(V(0), GT_V[0],
                                gtsam.noiseModel.Isotropic.Sigma(3, sigma_v0)))
    graph.add(gtsam.PriorFactorConstantBias(
        B(0), bias0, gtsam.noiseModel.Isotropic.Sigma(6, sigma_bias_prior)))
    init.insert(X(0), pose0); init.insert(V(0), GT_V[0]); init.insert(B(0), bias0)

    estado = gtsam.NavState(pose0, GT_V[0])
    for i in range(1, n):
        pim = preintegrar(params, bias0, T_KF[i - 1], T_KF[i])
        graph.add(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i),
                                          B(i - 1), B(i), pim))
        if cada is not None and i % cada == 0:
            graph.add(PriorFactorPose3(X(i), Pose3(Rot3(GT_R[i]), Point3(*GT_P[i])),
                                       sigmas_pose(1.2, 0.1)))
        estado = pim.predict(estado, bias0)
        init.insert(X(i), estado.pose()); init.insert(V(i), estado.velocity())
        init.insert(B(i), bias0)
    return graph, init


def bias_de(vals, n=None):
    n = n if n is not None else len(KFS)
    bg = np.array([vals.atConstantBias(B(i)).gyroscope() for i in range(n)])
    ba = np.array([vals.atConstantBias(B(i)).accelerometer() for i in range(n)])
    return bg, ba


print("\n--- CombinedImuFactor, arrancando de b_a = 0 ---")
COMB = {}
for _et, _cada in [("prior de pose cada 4 KF (1 s)", 4),
                   ("prior de pose cada 20 KF (5 s)", 20)]:
    _g, _i = esqueleto_inercial(cada=_cada, bias_gt=False)
    _r = gtsam.LevenbergMarquardtOptimizer(_g, _i).optimize()
    _e = evalua_values(_r)
    _bg, _ba = bias_de(_r)
    COMB[_et] = dict(**_e, bg=_bg, ba=_ba)
    print(f"  {_et:44s} ATE {_e['ate']:8.4f} m   actitud {_e['ang'].mean():7.4f}°")
    print(f"  {'':44s} |b_g−GT| {np.linalg.norm(_bg[-1]-GT_BG[-1]):.5f} rad/s   "
          f"|b_a−GT| {np.linalg.norm(_ba[-1]-GT_BA[-1]):.4f} m/s²")

_ref = COMB["prior de pose cada 4 KF (1 s)"]
fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
for j, nom in enumerate("xyz"):
    ax[0, j].plot(T_KF, GT_BG[:, j], lw=1.4, label="GT")
    ax[0, j].plot(T_KF, _ref["bg"][:, j], lw=1.1, ls="--", label="grafo")
    ax[0, j].set_title(f"b_g {nom}"); ax[0, j].grid(alpha=0.3)
    ax[1, j].plot(T_KF, GT_BA[:, j], lw=1.4)
    ax[1, j].plot(T_KF, _ref["ba"][:, j], lw=1.1, ls="--")
    ax[1, j].set_title(f"b_a {nom}"); ax[1, j].grid(alpha=0.3)
    ax[1, j].set_xlabel("t [s]")
ax[0, 0].legend(); ax[0, 0].set_ylabel("rad/s"); ax[1, 0].set_ylabel("m/s²")
plt.suptitle("Bias estimado por keyframe contra GT (CombinedImuFactor)", y=1.0)
plt.tight_layout(); plt.show()

# El giróscopo converge en unos pocos keyframes y sigue el random walk. El
# acelerómetro tarda mucho más y se queda peor: es la misma observabilidad de la
# Fase 3.9 vista desde el otro lado. `b_a` solo entra en las ecuaciones a través de
# `R_i (a − b_a)`, y para separarlo de la gravedad hace falta que la actitud cambie;
# en tramos de vuelo suave esa excitación es escasa. Guárdate la comparación: en
# §6B.9, al acortar la ventana, `b_a` es lo primero que se degrada y `b_g` aguanta.


# ## 6B.5 - La visión: de píxeles distorsionados a factores de proyección
#
# Ahora los factores de proyección de verdad. Primero, las observaciones: el KLT de
# la Fase 4 da píxeles **distorsionados**, y `Cal3_S2` es un pinhole sin
# distorsión. Dos opciones: normalizar (y usar `Cal3_S2(1,1,0,0,0)` con
# `σ = 1/f`) o rectificar a **píxeles ideales** (y usar la `K` real con `σ = 1 px`).
# Aquí lo segundo, porque deja el umbral de Huber y el RMS de reproyección en
# píxeles, que es donde tienes intuición.


def pixeles_a_ideales(uv, max_iter=100, tol=1e-14):
    """(N,2) píxeles distorsionados -> (N,2) píxeles ideales (misma K, sin dist)."""
    k1, k2, p1, p2 = dist
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    xd = (uv[:, 0] - CU) / FU
    yd = (uv[:, 1] - CV) / FV
    x, y = xd.copy(), yd.copy()
    for _ in range(max_iter):
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        xn = (xd - dx) / rad
        yn = (yd - dy) / rad
        if max(np.abs(xn - x).max(), np.abs(yn - y).max()) < tol:
            x, y = xn, yn
            break
        x, y = xn, yn
    return np.column_stack([x * FU + CU, y * FV + CV])


def cargar_pistas():
    """Devuelve vistas[j] = [(i_keyframe, uv_ideal)] restringido a los keyframes."""
    d4 = np.load(ENTRADA_F4, allow_pickle=True)
    faltan = {"tr_id", "tr_k", "tr_u", "tr_v"} - set(d4.files)
    if faltan:
        raise KeyError(f"fase4_vo.npz no tiene {faltan}; re-ejecuta la Fase 4")
    tid, tk, tu, tv = d4["tr_id"], d4["tr_k"], d4["tr_u"], d4["tr_v"]
    if tk.min() > K0 or tk.max() < K1 - 1:
        raise ValueError(f"fase4_vo.npz cubre [{tk.min()}, {tk.max()}], "
                         f"insuficiente para [{K0}, {K1})")
    kf_de_frame = {k: i for i, k in enumerate(KFS)}
    m = np.array([int(k) in kf_de_frame for k in tk])
    tid, tk, tu, tv = tid[m], tk[m], tu[m], tv[m]
    ideal = pixeles_a_ideales(np.column_stack([tu, tv]))

    vistas = defaultdict(list)
    for j in np.argsort(tk, kind="stable"):
        vistas[int(tid[j])].append((kf_de_frame[int(tk[j])], ideal[j]))
    vistas = {j: v for j, v in vistas.items() if len(v) >= 2}
    largos = np.array([len(v) for v in vistas.values()])
    print(f"  {len(vistas)} pistas, {largos.sum()} observaciones en {len(KFS)} keyframes")
    print(f"  longitud: mediana {np.median(largos):.0f}  p90 "
          f"{np.percentile(largos, 90):.0f}  max {largos.max()}")
    return vistas


print("\n--- pistas del front-end, remuestreadas a keyframes ---")
VISTAS = cargar_pistas()
OBS_KF = defaultdict(list)
for _j, _v in VISTAS.items():
    for (_i, _uv) in _v:
        OBS_KF[_i].append((_j, _uv))
print(f"  features por keyframe: mediana "
      f"{np.median([len(v) for v in OBS_KF.values()]):.0f}")

K_GTSAM = Cal3_S2(FU, FV, 0.0, CU, CV)
BPS = Pose3(T_imu_cam)          # body_P_sensor: pose de la cámara EN el body
SIGMA_PX = 1.0
print(f"  body_P_sensor = T_imu_cam, |t| = {np.linalg.norm(T_imu_cam[:3,3])*100:.2f} cm")


def ruido_px(robusto=True, sigma=SIGMA_PX):
    base = gtsam.noiseModel.Isotropic.Sigma(2, sigma)
    if not robusto:
        return base
    return gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(1.345), base)


# ## 6B.6 - Las dos puertas de admisión de landmarks
#
# §6B.4 lista "qué tienes que resolver tú" y menciona los landmarks con pocas
# vistas y poca paralaje. Correcto, pero se queda en una puerta cuando hacen falta
# dos, y **cada una atrapa un modo de fallo distinto**. Las dos terminan en el
# mismo síntoma —`IndeterminantLinearSystemException` en una clave `l...` dentro
# de los primeros keyframes— y por eso es fácil creer que sobra una.
#
# **Puerta 1: paralaje DESROTADA. Atrapa la degeneración geométrica.** Una pista
# perfectamente emparejada pero sin línea de base traslacional no determina la
# profundidad: el punto puede deslizarse a lo largo del rayo. La puerta obvia
# —desplazamiento en píxeles entre la primera y la última vista— *no sirve*: con
# 0.25 s entre keyframes la rotación del MAV aporta varios grados y domina el flujo
# óptico, así que un punto en el infinito se mueve decenas de píxeles y pasa el
# filtro. Hay que **compensar la rotación relativa** entre las dos cámaras y medir
# el residuo. Es el mismo criterio que en la Fase 4.4 tuviste que derivar por este
# motivo exacto.
#
# **Puerta 2: RMS de reproyección tras triangular. Atrapa los outliers.** Un
# emparejamiento erróneo del KLT triangula a un punto que no reproyecta en ninguna
# de sus vistas. El Huber no lo salva, porque el fallo ocurre al **inicializar** el
# landmark, antes de que el kernel robusto tenga nada que decir: un punto a 400 m
# o detrás de la cámara mete un modo casi plano en el sistema y revienta la
# factorización. La puerta es barata: reproyectas y tiras si el RMS pasa de unos
# pocos píxeles.
#
# **Por qué ninguna sustituye a la otra.** Una triangulación degenerada puede
# reproyectar *perfectamente* en todas sus vistas —el punto está mal situado pero
# es consistente con las medidas—, así que la puerta de RMS no la ve. Y un outlier
# puede tener paralaje de sobra, así que la puerta de paralaje no lo ve. Lo medí en
# dos bancos sintéticos: sin outliers, quitar la paralaje rompe y quitar el RMS no;
# con un 2 % de outliers, al revés. La ablación de §6B.7 lo repite sobre MH_01;
# según cuánto ensucie tu front-end, verás fallar una fila u otra.

K_INV = np.linalg.inv(K)


def paralaje(vistas_j, R_cam, desrotar=True):
    """Paralaje en px entre la primera y la última vista.

    Con `desrotar=True` proyecta la primera observación en la última cámara
    suponiendo que el punto está en el infinito; lo que queda es paralaje de
    traslación pura, que es lo único que informa sobre la profundidad. Con
    `desrotar=False` devuelve el desplazamiento crudo, que es la versión
    ingenua: se mide en §6B.7 para ver que no sirve.
    """
    (ia, za), (ib, zb) = vistas_j[0], vistas_j[-1]
    if not desrotar:
        return float(np.linalg.norm(np.asarray(zb) - np.asarray(za)))
    if ia not in R_cam or ib not in R_cam:
        return 0.0
    R_rel = R_cam[ib].T @ R_cam[ia]                     # cam_b <- cam_a
    x = R_rel @ (K_INV @ np.array([za[0], za[1], 1.0]))
    if x[2] <= 1e-6:
        return 0.0
    u = K @ (x / x[2])
    return float(np.linalg.norm(u[:2] - zb))


def triangula_y_valida(vistas_j, pose_de, min_prof=0.5, max_prof=60.0, rms_max=3.0):
    """Triangula con las poses actuales y aplica la puerta de reproyección."""
    cams, meds = gtsam.Pose3Vector(), gtsam.Point2Vector()
    for (i, uv) in vistas_j:
        cams.append(pose_de(i).compose(BPS)); meds.append(np.asarray(uv, float))
    try:
        P3 = gtsam.triangulatePoint3(cams, K_GTSAM, meds, rank_tol=1e-9, optimize=True)
    except Exception:
        return None
    d = np.linalg.norm(P3 - cams[-1].translation())
    if not (min_prof < d < max_prof):
        return None
    try:
        e2 = [np.sum((gtsam.PinholeCameraCal3_S2(c, K_GTSAM).project(P3) - m) ** 2)
              for c, m in zip(cams, meds)]
    except Exception:
        return None
    if np.sqrt(np.mean(e2)) > rms_max:
        return None
    return P3


# ### El experimento que reorganiza la fase
#
# Con las puertas ya montadas, esto es literalmente §6B.4 del guion: esqueleto
# inercial, triangular los landmarks con las poses iniciales, meter los factores
# de proyección, LM. Sobre un tramo corto (30 s) para que sea barato, y con dos
# inicializaciones: bias cero (lo que tendrías en la realidad) y bias del GT (el
# oráculo). Las puertas son **las mismas** que usa el pipeline incremental de
# §6B.7, para que la comparación aísle una sola variable: cuándo se linealiza.

N_CORTO = min(len(KFS), int(30.0 / np.median(np.diff(T_KF))))


def batch_con_vision(bias_gt, n=N_CORTO, min_vistas=3):
    t_ini = time.time()
    graph, init = esqueleto_inercial(bias_gt=bias_gt, n=n)
    poses = [init.atPose3(X(i)) for i in range(n)]
    p_ini = np.array([p.translation() for p in poses])
    err_ini = float(np.sqrt(((p_ini - GT_P[:n]) ** 2).sum(1).mean()))
    R_cam = {i: poses[i].compose(BPS).rotation().matrix() for i in range(n)}
    n_lm = n_rech = 0
    for j, v in VISTAS.items():
        vv = [(i, uv) for (i, uv) in v if i < n]
        if len(vv) < min_vistas or paralaje(vv, R_cam) < 20.0:
            continue
        P3 = triangula_y_valida(vv, lambda ii: poses[ii])
        if P3 is None:
            n_rech += 1
            continue
        init.insert(L(j), P3); n_lm += 1
        for (i, uv) in vv:
            graph.add(gtsam.GenericProjectionFactorCal3_S2(
                np.asarray(uv, float), ruido_px(True), X(i), L(j), K_GTSAM, BPS))
    res = gtsam.LevenbergMarquardtOptimizer(graph, init).optimize()
    e = evalua_values(res, None, n=n)
    print(f"  bias inicial {'GT' if bias_gt else 'cero':>4}: "
          f"dead reckoning {err_ini:8.3f} m -> tras LM: ATE {e['ate']:7.4f} m, "
          f"actitud {e['ang'].mean():6.3f}°  "
          f"({n_lm} landmarks, {n_rech} rechazados, {time.time()-t_ini:.0f} s)")
    return e, err_ini


print(f"\n--- batch de §6B.4 sobre {N_CORTO} keyframes ({T_KF[N_CORTO-1]-T_KF[0]:.0f} s) ---")
BATCH_CERO = batch_con_vision(False)
BATCH_GT = batch_con_vision(True)

# **Esto es lo importante de la fase.** El resultado con bias del GT es de
# centímetros; con bias cero, LM aterriza en un mínimo local con un error uno o dos
# órdenes peor. No es un bug ni una sintonización: es que el dead reckoning de 30 s
# con bias desconocido está fuera de la cuenca de atracción, la triangulación
# inicial se hace con poses que están metros fuera de sitio, y LM optimiza un
# problema cuyos landmarks están donde no deben.
#
# En mi banco sintético, con la misma estructura: dead reckoning 22.9 m, error
# mediano de triangulación 112 m, LM converge a 1.18 m y 11° de actitud; con el
# bias verdadero, 4.9 mm y 0.04°.
#
# Hay dos salidas y las dos se usan en producción:
#
# 1. **Inicializar bien.** Es lo que hace VINS-Mono en `initial_alignment.cpp`:
#    SfM visual puro sobre las primeras vistas, luego alineamiento
#    visual-inercial para sacar escala, gravedad y `b_g`. Un módulo entero.
# 2. **No dead-reckonar nunca más de un keyframe**, construyendo el grafo
#    incrementalmente. Cada keyframe nuevo se inicializa con `pim.predict` desde la
#    estimación *ya corregida por la visión* del anterior, así que el punto de
#    partida nunca se aleja. Es lo que se hace en §6B.7, y es gratis.
#
# El guion presenta iSAM2 (§6B.5) como una optimización de coste sobre el batch.
# No lo es: es lo que hace que el problema sea resoluble.


# ## 6B.7 - iSAM2 incremental
#
# La estructura del bucle. Los tres puntos de §6B.5 que muerden, con el matiz que
# el guion no da:
#
# - **Nunca insertes un valor dos veces.** Un `set` de claves activas.
# - **Todo símbolo de un factor necesita valor inicial** en el mismo `update()` o
#   en uno anterior.
# - **`IndeterminantLinearSystemException` es casi siempre un landmark**, no un
#   gauge mal fijado. GTSAM te da la clave: si empieza por `l`, es la puerta de
#   paralaje o la de reproyección lo que falta.
#
# Y uno que no está en el guion: en `IncrementalFixedLagSmoother` los landmarks se
# marginalizan igual que las poses, así que hay que **purgar** los que salgan de la
# ventana antes de añadirles observaciones nuevas, y triangular solo con poses que
# sigan vivas. Sin eso, `Attempting to at the key "l429", which does not exist`.


def ejecutar(modo="proyeccion", lag=None, robusto=True, min_paralaje=20.0,
             min_vistas=3, rms_max=3.0, max_prof=60.0, n=None,
             relin=0.01, desrotar=True, verbose=False):
    """Construye el grafo keyframe a keyframe. `lag=None` -> iSAM2 completo."""
    n = n if n is not None else len(KFS)
    params = hacer_params("combined")
    ip = gtsam.ISAM2Params()
    ip.setRelinearizeThreshold(relin)
    ip.relinearizeSkip = 1
    # gtsam_unstable, NO gtsam: errata (1) de §6B.0
    motor = (gtsam.ISAM2(ip) if lag is None
             else gtsam_unstable.IncrementalFixedLagSmoother(lag, ip))

    bias = gtsam.imuBias.ConstantBias(np.zeros(3), BIAS_GIRO_F1)
    pose0 = Pose3(Rot3(GT_R[0]), Point3(*GT_P[0]))
    pistas, activos, slot = defaultdict(list), set(), {}
    est = None
    traj = np.zeros((n, 3))
    rot = np.zeros((n, 3, 3))
    bgs, bas, tiempos = np.zeros((n, 3)), np.zeros((n, 3)), []
    n_lm = n_rechaz = 0

    for i in range(n):
        t0 = time.time()
        g, val = NonlinearFactorGraph(), Values()
        ts = gtsam_unstable.FixedLagSmootherKeyTimestampMap()
        quitar = []

        def marca(k):
            if lag is not None:
                ts.insert((k, float(T_KF[i])))

        if i == 0:
            # Gauge: con visión + IMU la gravedad fija roll/pitch y la escala es
            # observable, pero la posición y el yaw globales son libres. Ancla dura.
            g.add(PriorFactorPose3(X(0), pose0, sigmas_pose(0.06, 0.001)))
            g.add(PriorFactorVector(V(0), GT_V[0],
                                    gtsam.noiseModel.Isotropic.Sigma(3, 0.02)))
            g.add(gtsam.PriorFactorConstantBias(
                B(0), bias, gtsam.noiseModel.Isotropic.Sigma(6, 0.5)))
            val.insert(X(0), pose0); val.insert(V(0), GT_V[0]); val.insert(B(0), bias)
            estado = gtsam.NavState(pose0, GT_V[0])
        else:
            pim = preintegrar(params, bias, T_KF[i - 1], T_KF[i])
            g.add(gtsam.CombinedImuFactor(X(i - 1), V(i - 1), X(i), V(i),
                                          B(i - 1), B(i), pim))
            estado = pim.predict(gtsam.NavState(est.atPose3(X(i - 1)),
                                                est.atVector(V(i - 1))), bias)
            val.insert(X(i), estado.pose()); val.insert(V(i), estado.velocity())
            val.insert(B(i), bias)
        for k in (X(i), V(i), B(i)):
            marca(k)

        pose_i = estado.pose()
        for (j, uv) in OBS_KF.get(i, []):
            pistas[j].append((i, uv))
        nuevos = [j for j in pistas if pistas[j] and pistas[j][-1][0] == i]

        def pose_de(ii):
            return pose_i if ii == i else est.atPose3(X(ii))

        R_cam = {i: pose_i.compose(BPS).rotation().matrix()}
        for ii in range(max(0, i - 40), i):
            if est.exists(X(ii)):
                R_cam[ii] = est.atPose3(X(ii)).compose(BPS).rotation().matrix()

        pendientes = []
        if modo == "proyeccion":
            for j in nuevos:
                v = pistas[j]
                if j in activos:
                    if lag is not None and not est.exists(L(j)):
                        activos.discard(j); pistas[j] = [v[-1]]   # se re-inicia la pista
                        continue
                    g.add(gtsam.GenericProjectionFactorCal3_S2(
                        np.asarray(v[-1][1], float), ruido_px(robusto),
                        X(i), L(j), K_GTSAM, BPS))
                    marca(L(j))
                    continue
                if len(v) < min_vistas:
                    continue
                if paralaje(v, R_cam, desrotar) < min_paralaje:
                    continue
                vv = [(ii, uv) for (ii, uv) in v if ii == i or est.exists(X(ii))]
                if len(vv) < min_vistas:
                    continue
                P3 = triangula_y_valida(vv, pose_de, max_prof=max_prof, rms_max=rms_max)
                if P3 is None:
                    n_rechaz += 1
                    continue
                val.insert(L(j), P3); activos.add(j); marca(L(j)); n_lm += 1
                for (ii, uv) in vv:
                    g.add(gtsam.GenericProjectionFactorCal3_S2(
                        np.asarray(uv, float), ruido_px(robusto),
                        X(ii), L(j), K_GTSAM, BPS))

        elif modo == "smart":
            for j in nuevos:
                v = pistas[j]
                if len(v) < min_vistas or paralaje(v, R_cam, desrotar) < min_paralaje:
                    continue
                vv = [(ii, uv) for (ii, uv) in v
                      if ii == i or lag is None or est.exists(X(ii))]
                if len(vv) < min_vistas:
                    continue
                # Errata (2) y (3) de §6B.0: ruido ISÓTROPO, y NADA de
                # setLandmarkDistanceThreshold / setDynamicOutlierRejectionThreshold.
                f = gtsam.SmartProjectionPose3Factor(
                    gtsam.noiseModel.Isotropic.Sigma(2, SIGMA_PX), K_GTSAM, BPS)
                for (ii, uv) in vv:
                    f.add(np.asarray(uv, float), X(ii))
                g.add(f)
                if j in slot and slot[j] is not None and lag is None:
                    quitar.append(slot[j])       # se sustituye la versión anterior
                slot[j] = None; pendientes.append(j); n_lm += 1

        try:
            if lag is None:
                r = motor.update(g, val, quitar) if quitar else motor.update(g, val)
                motor.update()                   # una iteración extra ayuda
            else:
                # FixedLagSmoother NO tiene update() sin argumentos: errata (1)
                r = motor.update(g, val, ts)
            est = motor.calculateEstimate()
        except Exception as e:
            print(f"  fallo en KF {i} (t={T_KF[i]:.1f} s): "
                  f"{type(e).__name__}: {str(e)[:120]}")
            raise

        if modo == "smart" and lag is None and pendientes:
            idx = list(r.getNewFactorsIndices())
            for j, s in zip(pendientes, idx[-len(pendientes):]):
                slot[j] = s

        bias = est.atConstantBias(B(i))
        traj[i] = est.atPose3(X(i)).translation()
        rot[i] = est.atPose3(X(i)).rotation().matrix()
        bgs[i], bas[i] = bias.gyroscope(), bias.accelerometer()
        tiempos.append(time.time() - t0)
        if verbose and i % 50 == 0:
            print(f"    KF {i:4d}  t={T_KF[i]:6.1f}s  err {np.linalg.norm(traj[i]-GT_P[i]):6.3f} m  "
                  f"{tiempos[-1]*1e3:6.1f} ms")

    ang = np.array([np.rad2deg(np.linalg.norm(Log(GT_R[i].T @ rot[i])))
                    for i in range(n)])
    err = np.linalg.norm(traj - GT_P[:n], axis=1)
    return dict(t=T_KF[:n], p=traj, R=rot, err=err, ang=ang,
                ate=float(np.sqrt((err ** 2).mean())),
                ate_se3=ate_rmse(GT_P[:n], traj, with_scale=False),
                bg=bgs, ba=bas, tiempos=np.array(tiempos),
                n_lm=n_lm, n_rechaz=n_rechaz, n=n)


def resumen(r, etiqueta):
    print(f"  {etiqueta:42s} ATE {r['ate_se3']:7.4f} m  act {r['ang'].mean():6.3f}°  "
          f"|b_g−GT| {np.linalg.norm(r['bg'][-1]-GT_BG[r['n']-1]):.5f}  "
          f"|b_a−GT| {np.linalg.norm(r['ba'][-1]-GT_BA[r['n']-1]):.4f}  "
          f"t/KF {np.median(r['tiempos'])*1e3:6.1f}/{r['tiempos'].max()*1e3:6.1f} ms")
    return r


print("\n--- iSAM2 incremental, arrancando del mismo bias que la Fase 6A ---")
ISAM = resumen(ejecutar("proyeccion", verbose=True), "iSAM2 + factores de proyección")

print("\n--- las dos puertas, quitadas de una en una ---")
PUERTAS = {}
for _et, _kw in [("solo RMS (sin puerta de paralaje)", dict(min_paralaje=0.0)),
                 ("solo paralaje (sin puerta de RMS)", dict(rms_max=1e9)),
                 ("ninguna puerta", dict(min_paralaje=0.0, rms_max=1e9)),
                 ("paralaje CRUDA (sin desrotar), 20 px", dict(desrotar=False)),
                 ("sin kernel robusto", dict(robusto=False)),
                 ("min_vistas = 2", dict(min_vistas=2))]:
    try:
        PUERTAS[_et] = resumen(ejecutar("proyeccion", **_kw), _et)
    except Exception as _e:
        print(f"  {_et:42s} EXCEPCIÓN {type(_e).__name__}: {str(_e)[:70]}")
        PUERTAS[_et] = None

# Tres filas que leer con cuidado:
#
# - **"paralaje CRUDA"**: si falla igual que "ninguna puerta", has confirmado que el
#   flujo óptico de MH_01 a 4 Hz está dominado por la rotación y que medir
#   desplazamiento en píxeles no informa de la profundidad. Es el mismo hecho que en
#   la Fase 4 te obligó a usar paralaje desrotada en vez de flujo mediano.
# - **"solo RMS" contra "solo paralaje"**: cuál de las dos sobrevive te dice qué
#   domina en tu front-end. Si aguanta "solo paralaje", tu KLT está limpio y el
#   problema es geométrico. Si aguanta "solo RMS", tienes outliers y son ellos los
#   que rompen. Es un diagnóstico del front-end, no del back-end.
# - **"sin kernel robusto"**: aquí el Huber sí importa, pero para lo contrario de lo
#   que parece. Las puertas filtran en la **inicialización**; el Huber protege
#   durante la **optimización**, cuando una observación concreta de un landmark por
#   lo demás bueno resulta ser un mal emparejamiento. Son dos defensas en dos
#   momentos distintos y ninguna cubre a la otra.


# ## 6B.8 - Smart factors, y el setter que los anula
#
# Los smart factors marginalizan el landmark con complemento de Schur y no lo meten
# en el grafo: es el mismo truco del MSCKF de la Fase 6A, implementado dentro del
# factor. Menos variables, sin inicialización explícita, degeneraciones tratadas
# dentro. Es lo que usa Kimera-VIO.
#
# Antes de usarlos, el test de la errata (3). Si actualizas GTSAM, repítelo: es
# quince líneas y te ahorra un día.

print("\n--- ¿está roto el rechazo de outliers del smart factor en esta versión? ---")
_Kt = Cal3_S2(500.0, 500.0, 0.0, 320.0, 240.0)
_P = np.array([0.5, 0.2, 6.0])
_poses = [Pose3(Rot3(), Point3(0.0, 0, 0)), Pose3(Rot3(), Point3(1.0, 0, 0)),
          Pose3(Rot3(), Point3(2.0, 0, 0))]
_meds = [gtsam.PinholeCameraCal3_S2(p, _Kt).project(_P) for p in _poses]


def _error_smart(cfg=None):
    if cfg is None:
        f = gtsam.SmartProjectionPose3Factor(
            gtsam.noiseModel.Isotropic.Sigma(2, 1.0), _Kt)
    else:
        sp = gtsam.SmartProjectionParams()
        for nom, v in cfg.items():
            getattr(sp, nom)(v)
        f = gtsam.SmartProjectionPose3Factor(
            gtsam.noiseModel.Isotropic.Sigma(2, 1.0), _Kt, sp)
    for m, i in zip(_meds, range(3)):
        f.add(m, X(i))
    vals = Values()
    for i, p in enumerate(_poses):        # se perturba la última: error > 0 obligatorio
        vals.insert(X(i), p.compose(Pose3(Rot3(), Point3(0, 0.1, 0))) if i == 2 else p)
    return f.error(vals)


for _et, _cfg in [("sin params (default)", None),
                  ("setRankTolerance(1.0)", {"setRankTolerance": 1.0}),
                  ("setEnableEPI(False)", {"setEnableEPI": False}),
                  ("setLandmarkDistanceThreshold(1e10)",
                   {"setLandmarkDistanceThreshold": 1e10}),
                  ("setDynamicOutlierRejectionThreshold(8)",
                   {"setDynamicOutlierRejectionThreshold": 8.0})]:
    print(f"  {_et:44s} error = {_error_smart(_cfg):8.4f}")
print("  -> cualquier fila con 0.0000 es un setter que ANULA el factor en silencio")

try:
    gtsam.SmartProjectionPose3Factor(ruido_px(True), K_GTSAM, BPS)
    print("  ojo: esta versión SÍ acepta ruido robusto en smart factors")
except Exception as _e:
    print(f"  ruido robusto en smart factor -> {type(_e).__name__}: {str(_e)[:60]}")

print("\n--- smart factors contra factores de proyección ---")
SMART = resumen(ejecutar("smart"), "iSAM2 + smart factors")

# Con el mismo front-end y el mismo esqueleto inercial, los smart factors salen
# **peor en ATE y mucho mejor en tiempo** (en mi banco sintético, 0.28 m contra
# 0.029 m, y 7 ms contra 127 ms por keyframe). El motivo no es que el truco de
# Schur pierda información —no la pierde, es exacto— sino la gestión: un smart
# factor se construye con las vistas que tiene en ese momento y, para incorporar
# las siguientes, hay que **borrarlo y volver a añadirlo**. Cada refresco es un
# `removeFactorIndices` que obliga a iSAM2 a rehacer parte del árbol, y si te
# saltas el refresco (como hace el ejemplo del guion) el factor se queda congelado
# con tres vistas y tiras el resto de la pista.
#
# Kimera resuelve esto con una máquina de estados por feature. Aquí se hace la
# versión mínima —refrescar y llevar el índice del slot— y se acepta el resultado.
# Para el sistema embebido de ATALAYA, el factor 20 de coste puede compensar de
# sobra la pérdida de precisión; para MH_01 sobre un portátil, no.


# ## 6B.9 - Ventana deslizante: `IncrementalFixedLagSmoother`
#
# iSAM2 completo es preciso pero su coste **máximo** no está acotado: cuando el
# re-linealizado toca una parte grande del árbol, el keyframe cuesta varios cientos
# de ms. Para tiempo real acotado se marginaliza lo que sale de una ventana de unos
# segundos. Es esencialmente lo que hace VINS-Mono con sus 10 keyframes.

print("\n--- barrido del lag ---")
LAGS = [6.0, 4.0, 2.0, 1.0, 0.5]
BARRIDO_LAG = []
FIXLAG = {}
for _lag in LAGS:
    try:
        _r = resumen(ejecutar("proyeccion", lag=_lag), f"fixed-lag {_lag:.1f} s")
        FIXLAG[_lag] = _r
        BARRIDO_LAG.append((_lag, _r["ate_se3"], _r["ang"].mean(),
                            np.linalg.norm(_r["bg"][-1] - GT_BG[_r["n"] - 1]),
                            np.linalg.norm(_r["ba"][-1] - GT_BA[_r["n"] - 1]),
                            np.median(_r["tiempos"]) * 1e3,
                            _r["tiempos"].max() * 1e3))
    except Exception as _e:
        print(f"  fixed-lag {_lag:.1f} s -> EXCEPCIÓN {type(_e).__name__}")
BARRIDO_LAG = np.array(BARRIDO_LAG)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(BARRIDO_LAG[:, 0], BARRIDO_LAG[:, 1], "o-", lw=1.3)
ax[0].axhline(ISAM["ate_se3"], c="g", ls=":", lw=1.0, label="iSAM2 completo")
ax[0].set_xlabel("lag [s]"); ax[0].set_ylabel("ATE SE(3) [m]"); ax[0].legend()
ax[1].plot(BARRIDO_LAG[:, 0], BARRIDO_LAG[:, 3], "o-", lw=1.3, label="|b_g − GT|")
a2 = ax[1].twinx()
a2.plot(BARRIDO_LAG[:, 0], BARRIDO_LAG[:, 4], "s--", c="C1", lw=1.1)
a2.set_ylabel("|b_a − GT| [m/s²]", color="C1")
ax[1].set_xlabel("lag [s]"); ax[1].set_ylabel("|b_g − GT| [rad/s]"); ax[1].legend(loc="upper right")
ax[2].plot(BARRIDO_LAG[:, 0], BARRIDO_LAG[:, 5], "o-", lw=1.3, label="mediana")
ax[2].plot(BARRIDO_LAG[:, 0], BARRIDO_LAG[:, 6], "s--", lw=1.1, label="máximo")
ax[2].axhline(np.median(ISAM["tiempos"]) * 1e3, c="g", ls=":", lw=1.0)
ax[2].axhline(ISAM["tiempos"].max() * 1e3, c="g", ls="-.", lw=1.0)
ax[2].set_xlabel("lag [s]"); ax[2].set_ylabel("tiempo por keyframe [ms]"); ax[2].legend()
for a in ax:
    a.grid(alpha=0.3)
plt.suptitle("Ventana deslizante: precisión, observabilidad del bias y coste", y=1.02)
plt.tight_layout(); plt.show()

# La curva del centro es la que confirma la última trampa de §6B.8 y cierra el
# argumento de §6B.4: al acortar la ventana, **`b_a` se degrada monótonamente y
# `b_g` aguanta**. Es la misma asimetría de observabilidad de la Fase 3.9: el bias
# del giróscopo se separa de la señal en cuestión de décimas de segundo, el del
# acelerómetro necesita que la actitud cambie lo suficiente como para desacoplarlo
# de la gravedad, y eso tarda segundos. Un `lag` por debajo de ~1 s marginaliza el
# tramo antes de que esa información haya entrado.
#
# La curva de la derecha es la que decide en hardware: el fixed-lag no baja tanto la
# mediana como el **máximo**, que es el número que importa cuando el planificador
# tiene un presupuesto por ciclo.


# ## 6B.10 - Trayectoria y errores

_ref = FIXLAG.get(4.0, ISAM)
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0, 0].plot(GT_P[:, 0], GT_P[:, 1], lw=1.6, label="GT")
ax[0, 0].plot(ISAM["p"][:, 0], ISAM["p"][:, 1], lw=1.1, ls="--", label="iSAM2")
ax[0, 0].plot(_ref["p"][:, 0], _ref["p"][:, 1], lw=1.0, ls=":", label="fixed-lag")
ax[0, 0].axis("equal"); ax[0, 0].legend(); ax[0, 0].grid(alpha=0.3)
ax[0, 0].set_xlabel("x [m]"); ax[0, 0].set_ylabel("y [m]"); ax[0, 0].set_title("planta")

for j, nom in enumerate("xyz"):
    ax[0, 1].plot(ISAM["t"], ISAM["p"][:, j] - GT_P[:, j], lw=1.0, label=f"e{nom}")
ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3); ax[0, 1].set_xlabel("t [s]")
ax[0, 1].set_ylabel("error [m]"); ax[0, 1].set_title("error por eje (iSAM2)")

ax[1, 0].plot(ISAM["t"], ISAM["err"], lw=1.1, label="iSAM2")
ax[1, 0].plot(_ref["t"], _ref["err"], lw=1.0, ls="--", label="fixed-lag")
ax[1, 0].set_xlabel("t [s]"); ax[1, 0].set_ylabel("|error| [m]")
ax[1, 0].legend(); ax[1, 0].grid(alpha=0.3); ax[1, 0].set_title("error de posición")

ax[1, 1].plot(ISAM["t"], ISAM["tiempos"] * 1e3, lw=0.8, label="iSAM2")
ax[1, 1].plot(_ref["t"], _ref["tiempos"] * 1e3, lw=0.8, label="fixed-lag")
ax[1, 1].axhline(1000 * np.median(np.diff(T_KF)), c="r", ls=":", lw=1.0,
                 label="tiempo real")
ax[1, 1].set_yscale("log"); ax[1, 1].set_xlabel("t [s]")
ax[1, 1].set_ylabel("ms por keyframe"); ax[1, 1].legend(); ax[1, 1].grid(alpha=0.3)
plt.suptitle("Fase 6B sobre MH_01", y=1.0)
plt.tight_layout(); plt.show()


# ## 6B.11 - Trampas, corregida
#
# | Trampa | Síntoma real | Cómo se detecta |
# |---|---|---|
# | `integrateMeasurement(gyro, acc, dt)` invertido | trayectoria disparatada desde el primer factor | salta a la cara |
# | `MakeSharedD` en vez de `MakeSharedU` | error de ~2g, cientos de metros | salta a la cara |
# | Sigmas de `Pose3` en orden `[trans, rot]` | ATE de traslación **mejor**, actitud 6.7× peor | solo con `-r angle_deg` |
# | `body_P_sensor` invertido | ATE de traslación casi igual; actitud a ~90° | solo con `-r angle_deg` |
# | Landmarks con poca paralaje | `IndeterminantLinearSystemException` en clave `l...` | inmediato |
# | Puerta de paralaje **cruda** en vez de desrotada | igual que no poner puerta | inmediato |
# | Outliers sin puerta de RMS al triangular | `IndeterminantLinearSystem`; el Huber no llega a tiempo | inmediato |
# | Sin kernel robusto | un outlier arrastra la solución, o la revienta | inmediato |
# | Inicializar sin `pim.predict()` | LM no converge o cae en mínimo local | ATE de metros |
# | `gtsam.IncrementalFixedLagSmoother` | `AttributeError`: está en `gtsam_unstable` | inmediato |
# | `update()` sin argumentos en el fixed-lag | `TypeError` de sobrecarga | inmediato |
# | Ruido robusto en un smart factor | `RuntimeError: needs isotropic` | inmediato |
# | `setLandmarkDistanceThreshold` / `setDynamicOutlierRejectionThreshold` | **el factor aporta cero**, resultado = solo-IMU | solo comparando con el baseline inercial |
# | Landmarks no purgados al marginalizar (fixed-lag) | `Attempting to at the key "l..."` | inmediato |
# | `lag` < 1 s | ATE aceptable pero `b_a` se degrada 4× | solo mirando el bias |
#
# Las cuatro filas cuyo síntoma es "solo con..." son las peligrosas. Un pipeline
# que solo reporta ATE de traslación pasa las cuatro sin enterarse.


# ## 6B.12 - Contra el filtro
#
# Misma ventana, misma IMU, mismo front-end, mismo estado inicial. Lo único que
# cambia es qué se hace con las correspondencias.

print("\ncomparación sobre la MISMA ventana:")
_ATE_F5 = _ATE_F6A = None
if ENTRADA_F5.exists():
    _d5 = np.load(ENTRADA_F5, allow_pickle=True)
    _ATE_F5 = float(_d5["ate_se3"])
    print(f"  ESKF loosely-coupled (Fase 5)   : ATE SE(3) = {_ATE_F5:8.3f} m")
if ENTRADA_F6A.exists():
    _d6a = np.load(ENTRADA_F6A, allow_pickle=True)
    _ATE_F6A = float(_d6a["ate_se3"])
    print(f"  MSCKF tightly-coupled (Fase 6A) : ATE SE(3) = {_ATE_F6A:8.3f} m")
print(f"  Factor graph, fixed-lag (6B)    : ATE SE(3) = {_ref['ate_se3']:8.3f} m "
      f"({np.median(_ref['tiempos'])*1e3:.0f} ms/KF)")
print(f"  Factor graph, iSAM2 (6B)        : ATE SE(3) = {ISAM['ate_se3']:8.3f} m "
      f"({np.median(ISAM['tiempos'])*1e3:.0f} ms/KF)")
if _ATE_F6A:
    print(f"  -> mejora sobre la Fase 6A: {_ATE_F6A/max(ISAM['ate_se3'],1e-9):.2f}x")

# Si la mejora sobre el MSCKF es pequeña, mira dos cosas antes de sintonizar. La
# primera es la longitud mediana de las pistas: con tracks cortos hay poco que
# re-linealizar y el filtro ya estaba capturando casi toda la información. La
# segunda es cuántos landmarks pasan las dos puertas (`n_lm` frente a `n_rechaz`):
# si estás tirando la mitad, el grafo está trabajando con menos información que el
# MSCKF, que no necesita triangular bien para usar la restricción multi-vista.
print(f"\n  landmarks aceptados {ISAM['n_lm']}, rechazados por las puertas "
      f"{ISAM['n_rechaz']}")


# ## 6B.13 - Guardar

_q = Rotation.from_matrix(ISAM["R"]).as_quat()[:, [3, 0, 1, 2]]
_qf = Rotation.from_matrix(_ref["R"]).as_quat()[:, [3, 0, 1, 2]]
SALIDA.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    SALIDA,
    k0=K0, k1=K1, kf_stride=KF_STRIDE, kfs=np.array(KFS), t=ISAM["t"],
    p_est=ISAM["p"], q_est_wxyz=_q, bg=ISAM["bg"], ba=ISAM["ba"],
    err=ISAM["err"], ang=ISAM["ang"], tiempos=ISAM["tiempos"],
    ate_se3=ISAM["ate_se3"], n_lm=ISAM["n_lm"], n_rechaz=ISAM["n_rechaz"],
    p_est_fixlag=_ref["p"], q_est_fixlag_wxyz=_qf, t_fixlag=_ref["t"],
    ate_se3_fixlag=_ref["ate_se3"], tiempos_fixlag=_ref["tiempos"],
    ate_se3_smart=SMART["ate_se3"], tiempos_smart=SMART["tiempos"],
    barrido_lag=BARRIDO_LAG,
    batch_bias_cero=BATCH_CERO[0]["ate"], batch_bias_gt=BATCH_GT[0]["ate"],
    ate_fase5=(_ATE_F5 if _ATE_F5 is not None else np.nan),
    ate_fase6a=(_ATE_F6A if _ATE_F6A is not None else np.nan),
    K=K, dist=dist, T_imu_cam=T_imu_cam, T0_ns=np.int64(T0_NS),
)
print(f"\nGuardado en {SALIDA} ({SALIDA.stat().st_size / 1e6:.2f} MB)")

print("\nRESUMEN DE LA FASE 6B")
print(f"  ventana                      : [{T_KF[0]:.1f}, {T_KF[-1]:.1f}] s, "
      f"{len(KFS)} keyframes ({desp_rel[K0:K1-1].sum():.1f} m)")
print(f"  batch desde bias cero        : ATE {BATCH_CERO[0]['ate']:.3f} m   "
      f"(oráculo con bias GT: {BATCH_GT[0]['ate']:.3f} m)")
print(f"  iSAM2 incremental            : ATE {ISAM['ate_se3']:.3f} m   "
      f"actitud {ISAM['ang'].mean():.3f}°")
print(f"  fixed-lag 4 s                : ATE {_ref['ate_se3']:.3f} m   "
      f"máx {_ref['tiempos'].max()*1e3:.0f} ms/KF "
      f"(iSAM2: {ISAM['tiempos'].max()*1e3:.0f} ms)")
print(f"  smart factors                : ATE {SMART['ate_se3']:.3f} m   "
      f"{np.median(SMART['tiempos'])*1e3:.1f} ms/KF")
print(f"  |b_g − GT| final             : "
      f"{np.linalg.norm(ISAM['bg'][-1]-GT_BG[-1]):.3e} rad/s")
print(f"  |b_a − GT| final             : "
      f"{np.linalg.norm(ISAM['ba'][-1]-GT_BA[-1]):.3e} m/s²")
print(f"  CPU total (iSAM2)            : {ISAM['tiempos'].sum():.0f} s para "
      f"{T_KF[-1]-T_KF[0]:.0f} s de datos "
      f"({(T_KF[-1]-T_KF[0])/max(ISAM['tiempos'].sum(),1e-9):.2f}x tiempo real)")

# ## Test de aceptación de la Fase 6B
#
# **1.** Sin mirar: explica por qué `ΔR_ij`, `Δv_ij`, `Δp_ij` no dependen de
# `R_i, v_i, p_i` pero sí del bias, y por qué esa asimetría es exactamente lo que
# hace útil la preintegración. Contrasta con §6B.2: ¿qué tendría que pasar para que
# tampoco dependiesen del bias?
#
# **2.** En §6B.2 el error de la corrección de primer orden escala ×100 cuando
# `δb` escala ×10. Deriva de ahí el criterio de re-integración: dado un umbral de
# error tolerable en posición sobre un tramo de 0.25 s, ¿qué `|δb_g|` lo dispara?
# Compáralo con cuánto se mueve `b_g` entre keyframes en la gráfica de §6B.4.
#
# **3.** El batch de §6B.5 falla desde bias cero y converge desde el bias del GT.
# Argumenta por qué el MSCKF de la Fase 6A no tiene ese problema aunque arranque
# del mismo bias cero, y qué le pasaría al MSCKF si se le diera todo el historial
# de golpe en vez de en orden temporal.
#
# **4.** La puerta de paralaje cruda falla igual que no poner puerta. Estima, con
# la velocidad angular mediana de MH_01 y la focal de cam0, cuántos píxeles de
# desplazamiento induce la rotación entre dos keyframes a 4 Hz, y compáralo con el
# umbral de 20 px. ¿A qué tasa de keyframes empezaría a funcionar la puerta cruda?
#
# **5.** Con outliers, el kernel de Huber no evita el fallo pero la puerta de RMS
# sí. Explica en qué punto exacto del pipeline actúa cada uno y por qué el orden
# importa. ¿Podría un M-estimator resolverlo si se aplicara también a la
# triangulación?
#
# **6.** Los smart factors son exactos (Schur, no aproximación) y salen peor en
# ATE. Explica el mecanismo y di qué habría que implementar para cerrar la brecha.
# Relaciónalo con la decisión de la Fase 6A de usar cada feature **una sola vez**.
#
# **7.** Al acortar el `lag`, `b_a` se degrada y `b_g` no. Escribe las ecuaciones
# de observabilidad que lo justifican y di qué maniobra concreta del MAV haría que
# `b_a` fuese observable en 0.5 s.
#
# **8.** Tres de las trampas de §6B.11 son invisibles al ATE de traslación.
# Elige una y construye el test mínimo que la detectaría en CI, sin GT de actitud.
