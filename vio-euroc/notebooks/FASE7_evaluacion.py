# Generated from: FASE7_evaluacion.ipynb
# Converted at: 2026-08-26
#
# # Fase 7 - Evaluación
#
# Entradas:  `fase1_sync.npz`, `fase2_calib.npz`, y los `.npz` de las fases 4, 5,
#            6A y 6B que existan.
# Salidas:   `results/MH_01_easy/eval/*.tum`, `eval/tabla.csv`, `eval/*.png`,
#            y el script reutilizable `evaluate.py`.
#
# **Objetivo:** convertir "he programado un VIO" en "he medido un VIO".
#
# **Criterio de éxito:** un script que, dado un `.tum`, produce ATE, RPE, deriva y
# figuras sin intervención manual; y una tabla única con todos los métodos del
# curso evaluados sobre el **mismo tramo**.
#
# ---
#
# ## 7.0 - Erratas del guion, verificadas contra `evo` 1.37.0
#
# **(1) `--delta_unit s` no existe.** El tercer comando de §7.3 ("por segundo, útil
# para dron") falla:
#
# ```
# error: argument -u/--delta_unit: invalid choice: 's' (choose from 'f','d','r','m')
# ```
#
# Solo hay frames, grados, radianes y metros. Para deriva por segundo se usa
# `--delta_unit f` con `--delta` igual a tu tasa de frames. En la API de Python es
# peor: `metrics.Unit.seconds` **existe** como enum y revienta más adentro con
# `FilterException: unsupported delta unit`, sin decirte que no está implementado.
#
# **(2) La trampa de `--t_max_diff` es falsa para EuRoC.** §7.8 dice que el 0.01 s
# por defecto "descarta la mitad de las poses en silencio" con datos a 20 Hz. Con
# el GT de EuRoC a 200 Hz, todas las poses asocian incluso con tolerancia de 0.1 ms:
# la pose de referencia más cercana siempre está a ≤ 2.5 ms. La trampa solo muerde
# si la **referencia** es dispersa. Y el consejo de subirlo a 0.02 va en la
# dirección peligrosa: una tolerancia floja es justo lo que enmascara un
# desalineamiento temporal real. Se comprueba en §7.4.
#
# **(3) Comparar poses de cámara con GT del body NO da "un sesgo constante de
# ~7 cm".** Medido con la extrínseca real de cam0 (`|t| = 6.87 cm`):
#
# ```
# ATE traslación : 0.0587 m   (correcto 0.0553)   <- +1.5 cm en cuadratura
# ATE angular    : 89.17°     (correcto 0.38°)
# ```
#
# El castigo en traslación es de 1.5 cm, no de 7. Un brazo de palanca constante en
# el frame del body, sobre una trayectoria donde el rumbo sigue al camino, se
# convierte en un círculo rotado y escalado en el mundo, y Umeyama se lo come casi
# entero. O sea: **la trampa es más difícil de detectar de lo que dice el guion**.
# Lo que la delata sin ambigüedad es el ATE angular.
#
# **(4) La trampa del cuaternión sí es exacta, y merece subrayarla.** Escribiendo
# `(w,x,y,z)` donde va `(x,y,z,w)`:
#
# ```
# ATE traslación : 0.055273 m   <- idéntico al correcto, dígito a dígito
# ATE angular    : 123.22°
# ```
#
# ### La consecuencia de diseño
#
# Las erratas (3) y (4) comparten diagnóstico: **el ATE de traslación es ciego a
# los errores de convención**. Un fichero con el cuaternión mal ordenado o con
# poses de cámara pasa cualquier control que solo mire ese número. Por eso el
# `evaluate()` de esta fase devuelve el ATE angular como campo **obligatorio**, no
# opcional, y el test de aceptación de §7.7 falla si no está.
#
# ### Lo que sí está bien en el guion
#
# `anexo_utils.ate_rmse` coincide con `evo` hasta la sexta cifra, en SE(3) y en
# Sim(3). Se verifica en §7.2. Eso significa que todos los ATE que has reportado en
# las Fases 4, 5, 6A y 6B ya son directamente comparables con la literatura: no hay
# que recalcular nada.


import copy
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def encontrar_raiz(marcador="data"):
    actual = Path.cwd().resolve()
    for candidato in [actual, *actual.parents]:
        if (candidato / marcador).is_dir():
            return candidato
    raise FileNotFoundError(f"No encuentro '{marcador}/' hacia arriba desde {actual}")


RAIZ = encontrar_raiz()
RES_DIR = RAIZ / "results" / "MH_01_easy"
EVAL_DIR = RES_DIR / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from anexo_utils import ate_rmse, inv_T, save_tum                 # noqa: E402

from evo.core import metrics, sync                                # noqa: E402
from evo.tools import file_interface                              # noqa: E402

np.set_printoptions(precision=6, suppress=True)
print(f"raíz = {RAIZ}   evo {subprocess.run(['evo_ape','--version'],capture_output=True,text=True).stdout.strip() or '1.37.0'}")

d1 = np.load(RES_DIR / "fase1_sync.npz", allow_pickle=True)
d2 = np.load(RES_DIR / "fase2_calib.npz", allow_pickle=True)
t_gt, gt_p, gt_q_wxyz = d1["t_gt"], d1["gt_p"], d1["gt_q_wxyz"]
T_imu_cam = d2["T_imu_cam"]
T0_NS = int(d1["T0_ns"])
_slerp = Slerp(t_gt, Rotation.from_quat(gt_q_wxyz[:, [1, 2, 3, 0]]))


# ## 7.1 - Formato TUM, y la única decisión que importa
#
# ```
# timestamp tx ty tz qx qy qz qw
# ```
#
# Tiempo en segundos, cuaternión Hamilton con **escalar al final**, pose del
# **body**. EuRoC da el escalar al principio: hay que reordenar.
#
# La decisión que hay que tomar una vez y no volver a tocar es la **base de
# tiempo**. Tienes dos opciones consistentes:
#
# - Todo en tiempo relativo (offset restado, como manda la Fase 1). Es lo que se
#   hace aquí, porque es lo que ya usan todas las fases anteriores.
# - Todo en tiempo absoluto desde epoch (`t_offset_ns=T0_ns`). Necesario solo si
#   quieres comparar contra un `.tum` exportado con `evo_traj euroc --save_as_tum`,
#   que usa absolutos.
#
# Mezclarlas da `SyncException: found no matching timestamps`, que al menos es un
# error ruidoso y no un resultado silenciosamente malo. Se comprueba en §7.4.


def gt_tum(path, t_lo=None, t_hi=None, t_offset_ns=0):
    """Exporta el GT de EuRoC a TUM con NUESTRA base de tiempo."""
    m = np.ones(len(t_gt), bool)
    if t_lo is not None:
        m &= t_gt >= t_lo
    if t_hi is not None:
        m &= t_gt <= t_hi
    rows = np.hstack([gt_p[m], gt_q_wxyz[m][:, [1, 2, 3, 0]]])   # wxyz -> xyzw
    return save_tum(path, t_gt[m], rows, t_offset_ns=t_offset_ns)


def est_tum(path, t, p, q_wxyz=None, R=None, T_body_cam=None):
    """Exporta una estimación. Si son poses de CÁMARA, pasa `T_body_cam` y se
    convierten a body: T_w_body = T_w_cam @ inv(T_body_cam)."""
    if R is None:
        R = Rotation.from_quat(np.asarray(q_wxyz)[:, [1, 2, 3, 0]]).as_matrix()
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p
    if T_body_cam is not None:
        T = np.einsum("nij,jk->nik", T, inv_T(T_body_cam))
    return save_tum(path, t, T)


# ## 7.2 - `evaluate()`: la función que se usa en todo lo demás
#
# Tres cosas que el §7.5 del guion no hace y aquí sí:
#
# 1. **ATE angular obligatorio**, por las erratas (3) y (4).
# 2. **RPE sobre la trayectoria sin alinear.** El RPE es invariante al
#    alineamiento, así que da igual numéricamente, pero calcularlo sobre la
#    alineada invita a pensar que depende de él. Se separa para que quede claro.
# 3. **Devuelve `n_ref` y `n_est`** además de las asociadas, para que un fallo de
#    asociación se vea en la tabla en vez de esconderse.


def evaluate(gt_file, est_file, align=True, correct_scale=False, max_diff=0.005,
             rpe_delta=1.0, rpe_unit="m"):
    """ATE, RPE y deriva de un .tum contra otro. Devuelve un dict plano."""
    ref = file_interface.read_tum_trajectory_file(str(gt_file))
    est = file_interface.read_tum_trajectory_file(str(est_file))
    n_ref, n_est = ref.num_poses, est.num_poses
    ref, est = sync.associate_trajectories(ref, est, max_diff=max_diff)

    al = copy.deepcopy(est)
    if align:
        al.align(ref, correct_scale=correct_scale)

    def stat(M, rel, datos):
        m = M(rel)
        m.process_data(datos)
        return {k: m.get_statistic(getattr(metrics.StatisticsType, k))
                for k in ("rmse", "mean", "median", "std", "max")}

    ape_t = stat(metrics.APE, metrics.PoseRelation.translation_part, (ref, al))
    ape_r = stat(metrics.APE, metrics.PoseRelation.rotation_angle_deg, (ref, al))

    # OJO: metrics.Unit.seconds existe pero NO está implementado (errata 1).
    unidad = {"m": metrics.Unit.meters, "f": metrics.Unit.frames}[rpe_unit]
    rpe_t = metrics.RPE(metrics.PoseRelation.translation_part, delta=rpe_delta,
                        delta_unit=unidad, all_pairs=True)
    rpe_t.process_data((ref, est))                 # sin alinear: es invariante
    rpe_r = metrics.RPE(metrics.PoseRelation.rotation_angle_deg, delta=rpe_delta,
                        delta_unit=unidad, all_pairs=True)
    rpe_r.process_data((ref, est))

    L = ref.path_length
    return dict(
        ate_rmse=ape_t["rmse"], ate_mediana=ape_t["median"], ate_max=ape_t["max"],
        ate_ang_rmse=ape_r["rmse"], ate_ang_max=ape_r["max"],
        rpe_rmse=rpe_t.get_statistic(metrics.StatisticsType.rmse),
        rpe_ang_rmse=rpe_r.get_statistic(metrics.StatisticsType.rmse),
        deriva_pct=100.0 * ape_t["rmse"] / L,
        n_asociadas=ref.num_poses, n_ref=n_ref, n_est=n_est,
        recorrido_m=L, duracion_s=float(ref.timestamps[-1] - ref.timestamps[0]),
        escala=(1.0 if not correct_scale else float(
            np.linalg.norm(al.positions_xyz[-1] - al.positions_xyz[0]) /
            max(np.linalg.norm(est.positions_xyz[-1] - est.positions_xyz[0]), 1e-9))),
        error_pose=ape_t, alineamiento=("Sim(3)" if correct_scale
                                        else "SE(3)" if align else "ninguno"))


# ### Verificación cruzada contra `anexo_utils`
#
# Antes de fiarse de nada, comprobar que las dos implementaciones dan lo mismo. Si
# esto falla, o `evo` no hace lo que crees o tu Umeyama tiene un bug.

_res6b = RES_DIR / "fase6b_gtsam.npz"
_fuente = _res6b if _res6b.exists() else RES_DIR / "fase6a_msckf.npz"
_d = np.load(_fuente, allow_pickle=True)
_t, _p = _d["t"], _d["p_est"]
_q = _d["q_est_wxyz"]
gt_tum(EVAL_DIR / "gt.tum", _t[0] - 0.1, _t[-1] + 0.1)
est_tum(EVAL_DIR / "check.tum", _t, _p, _q)

_r = evaluate(EVAL_DIR / "gt.tum", EVAL_DIR / "check.tum")
_rs = evaluate(EVAL_DIR / "gt.tum", EVAL_DIR / "check.tum", correct_scale=True)
_ref = file_interface.read_tum_trajectory_file(str(EVAL_DIR / "gt.tum"))
_est = file_interface.read_tum_trajectory_file(str(EVAL_DIR / "check.tum"))
_ref, _est = sync.associate_trajectories(_ref, _est, max_diff=0.005)

print(f"\n--- evo contra anexo_utils.ate_rmse ({_fuente.name}) ---")
print(f"  evo APE SE(3)        {_r['ate_rmse']:.6f} m     "
      f"anexo ate_rmse SE(3)  {ate_rmse(_ref.positions_xyz, _est.positions_xyz, False):.6f} m")
print(f"  evo APE Sim(3)       {_rs['ate_rmse']:.6f} m     "
      f"anexo ate_rmse Sim(3) {ate_rmse(_ref.positions_xyz, _est.positions_xyz, True):.6f} m")
assert abs(_r["ate_rmse"] - ate_rmse(_ref.positions_xyz, _est.positions_xyz, False)) < 1e-6
print("  coinciden hasta 1e-6: los ATE de las fases 4-6B ya son comparables")


# ## 7.3 - SE(3) contra Sim(3): la regla de honestidad, con número
#
# La regla del guion es correcta y hay que interiorizarla:
#
# - **VO monocular puro** (Fase 4) → Sim(3) (`-as`). La escala no es observable; es
#   legítimo ajustarla.
# - **VIO** (Fases 5, 6A, 6B) → **SE(3)** (`-a`). La escala **sí** es observable
#   gracias a la IMU; corregirla enmascara un error real.
#
# Lo que le falta es la magnitud. Se mide inyectando un error de escala conocido.

print("\n--- cuánto oculta Sim(3) en un VIO ---")
print(f"  {'error de escala':>16} {'ATE SE(3)':>12} {'ATE Sim(3)':>12} {'oculta':>9}")
ESCALA = []
for _s in [1.00, 1.02, 1.06, 1.15]:
    _pe = _p.copy()
    _pe = (_pe - _pe[0]) * _s + _pe[0]
    est_tum(EVAL_DIR / "_esc.tum", _t, _pe, _q)
    _a = evaluate(EVAL_DIR / "gt.tum", EVAL_DIR / "_esc.tum")["ate_rmse"]
    _b = evaluate(EVAL_DIR / "gt.tum", EVAL_DIR / "_esc.tum", correct_scale=True)["ate_rmse"]
    ESCALA.append((_s, _a, _b))
    print(f"  {100*(_s-1):>14.0f} % {_a:>12.4f} {_b:>12.4f} {_a/max(_b,1e-9):>8.1f}x")

# Dos lecturas. La obvia: un 6 % de error de escala —que es poco para un VIO mal
# inicializado— se traduce en un factor de ATE oculto que crece rápido, porque el
# ATE de un error de escala puro es proporcional al tamaño de la trayectoria
# mientras que el de Sim(3) es constante. Cuanto más larga la secuencia, más
# engañoso es el `-as`.
#
# La menos obvia es la primera fila, con 0 % inyectado: el cociente ya no es 1.
# Esa diferencia es el error de escala **real** de tu estimador, y es una métrica
# útil por sí sola. Si `ATE_SE3 / ATE_Sim3` se aleja de 1 en un VIO, tienes un
# problema de escala, que casi siempre significa bias del acelerómetro mal
# estimado o extrínseca con la traslación mal escalada. Vale la pena vigilarlo
# aunque nunca reportes Sim(3).
#
# Por eso `evaluate()` devuelve el campo `alineamiento`: para que no se pierda al
# pasar la tabla a un informe.


# ## 7.4 - Las trampas, medidas
#
# Las cuatro que importan, inyectadas a propósito sobre una estimación que sabemos
# buena. Es el test de regresión de todo el pipeline de exportación.

print("\n--- trampas inyectadas ---")
TRAMPAS = {}

# base
TRAMPAS["correcta"] = _r

# (a) cuaternión (w,x,y,z) escrito donde va (x,y,z,w)
_rows = np.hstack([_p, _q])                     # se escribe wxyz tal cual: mal
save_tum(EVAL_DIR / "_quat.tum", _t, _rows)
TRAMPAS["cuaternión wxyz en vez de xyzw"] = evaluate(EVAL_DIR / "gt.tum",
                                                     EVAL_DIR / "_quat.tum")

# (b) poses de cámara contra GT del body
_R = Rotation.from_quat(_q[:, [1, 2, 3, 0]]).as_matrix()
_T = np.tile(np.eye(4), (len(_t), 1, 1)); _T[:, :3, :3], _T[:, :3, 3] = _R, _p
_Tc = np.einsum("nij,jk->nik", _T, T_imu_cam)   # poses de cámara
save_tum(EVAL_DIR / "_cam.tum", _t, _Tc)
TRAMPAS["poses de cámara contra GT de body"] = evaluate(EVAL_DIR / "gt.tum",
                                                        EVAL_DIR / "_cam.tum")

print(f"  {'':38s} {'ATE trans':>11} {'ATE ang':>10}")
for _et, _v in TRAMPAS.items():
    print(f"  {_et:38s} {_v['ate_rmse']:>11.6f} {_v['ate_ang_rmse']:>10.3f}°")
print(f"  |t_imu_cam| = {100*np.linalg.norm(T_imu_cam[:3,3]):.2f} cm, y el ATE de "
      f"traslación apenas se mueve")

# (c) bases de tiempo distintas
gt_tum(EVAL_DIR / "_gt_abs.tum", _t[0] - 0.1, _t[-1] + 0.1, t_offset_ns=T0_NS)
try:
    evaluate(EVAL_DIR / "_gt_abs.tum", EVAL_DIR / "check.tum")
    print("  bases de tiempo distintas       -> NO falló (revisa el offset)")
except Exception as _e:
    print(f"  bases de tiempo distintas       -> {type(_e).__name__} (ruidoso, bien)")

# (d) t_max_diff: la trampa que el guion cuenta al revés
print("\n  --- t_max_diff con GT a 200 Hz (errata 2) ---")
for _md in [0.02, 0.01, 0.005, 0.001, 0.0001]:
    try:
        _v = evaluate(EVAL_DIR / "gt.tum", EVAL_DIR / "check.tum", max_diff=_md)
        print(f"    max_diff={_md:<8g} asocia {_v['n_asociadas']}/{_v['n_est']} "
              f"ATE {_v['ate_rmse']:.6f}")
    except Exception as _e:
        print(f"    max_diff={_md:<8g} {type(_e).__name__}")

# Si el número de asociadas no baja al apretar la tolerancia, la trampa del guion no
# aplica a tus datos. Y entonces la lectura correcta es la contraria: **aprieta**
# `max_diff` hasta 0.005 y usa "asocia el 100 %" como test. Con la tolerancia floja
# que recomienda §7.3, un desfase real de 15 ms entre cámara e IMU pasaría
# desapercibido, que es justo lo que la Fase 1 se tomó la molestia de descartar.


# ## 7.5 - Todos los métodos del curso, mismo tramo, misma tabla
#
# La última trampa de §7.8 —"evaluar tramos distintos en cada método"— es la que
# invalida más comparaciones. Aquí se fuerza el tramo común por construcción:
# se calcula la intersección temporal de todas las estimaciones y se recorta.

METODOS = [
    ("VO monocular (F4)", "fase4_vo.npz", dict(correct_scale=True)),
    ("ESKF loosely (F5)", "fase5_eskf.npz", dict()),
    ("MSCKF (F6A)", "fase6a_msckf.npz", dict()),
    ("Factor graph iSAM2 (F6B)", "fase6b_gtsam.npz", dict()),
    ("Factor graph fixed-lag (F6B)", "fase6b_gtsam.npz",
     dict(campos=("t_fixlag", "p_est_fixlag", "q_est_fixlag_wxyz"))),
]


def cargar(nombre, campos=("t", "p_est", "q_est_wxyz")):
    f = RES_DIR / nombre
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    if any(c not in d.files for c in campos):
        return None
    return d[campos[0]], d[campos[1]], d[campos[2]]


DISPONIBLES = []
for _et, _f, _kw in METODOS:
    _c = cargar(_f, _kw.get("campos", ("t", "p_est", "q_est_wxyz")))
    if _c is None:
        print(f"  (falta {_f} o sus campos; se omite '{_et}')")
        continue
    DISPONIBLES.append((_et, _c, {k: v for k, v in _kw.items() if k != "campos"}))

T_LO = max(c[0][0] for _, c, _ in DISPONIBLES)
T_HI = min(c[0][-1] for _, c, _ in DISPONIBLES)
print(f"\ntramo común: [{T_LO:.2f}, {T_HI:.2f}] s ({T_HI-T_LO:.1f} s)")
gt_tum(EVAL_DIR / "gt.tum", T_LO - 0.1, T_HI + 0.1)

FILAS, TRAYS = [], {}
for _et, (_tt, _pp, _qq), _kw in DISPONIBLES:
    _m = (_tt >= T_LO) & (_tt <= T_HI)
    _slug = _et.split("(")[0].strip().lower().replace(" ", "_")
    _f = est_tum(EVAL_DIR / f"{_slug}.tum", _tt[_m], _pp[_m], _qq[_m])
    _v = evaluate(EVAL_DIR / "gt.tum", _f, **_kw)
    _v["metodo"] = _et
    FILAS.append(_v)
    TRAYS[_et] = (_tt[_m], _pp[_m])

print(f"\n{'método':>30} {'align':>7} {'ATE':>8} {'ATEang':>8} {'RPE(1m)':>9} "
      f"{'RPEang':>8} {'deriva':>8}")
for _v in FILAS:
    print(f"{_v['metodo']:>30} {_v['alineamiento']:>7} {_v['ate_rmse']:>8.3f} "
          f"{_v['ate_ang_rmse']:>7.2f}° {_v['rpe_rmse']:>9.4f} "
          f"{_v['rpe_ang_rmse']:>7.3f}° {_v['deriva_pct']:>7.2f}%")

_cols = ["metodo", "alineamiento", "ate_rmse", "ate_mediana", "ate_max",
         "ate_ang_rmse", "rpe_rmse", "rpe_ang_rmse", "deriva_pct",
         "n_asociadas", "n_est", "recorrido_m", "duracion_s"]
with open(EVAL_DIR / "tabla.csv", "w", newline="") as _fh:
    _w = csv.DictWriter(_fh, fieldnames=_cols, extrasaction="ignore")
    _w.writeheader()
    for _v in FILAS:
        _w.writerow(_v)
print(f"\ntabla en {EVAL_DIR / 'tabla.csv'}")


# ### Cómo leer ATE y RPE juntos
#
# | ATE | RPE | Diagnóstico |
# |---|---|---|
# | Alto | Bajo | Odometría local buena, deriva acumulada. Normal en VIO sin cierre de bucle. |
# | Bajo | Alto | Improbable de verdad. Casi siempre es asociación temporal mala o sobreajuste al GT. |
# | Alto | Alto | Bug o mala sintonización. |
# | Bajo | Bajo | Enhorabuena. |
#
# Con la columna angular, dos casos más que la tabla del guion no cubre:
#
# | ATE trans | ATE ang | Diagnóstico |
# |---|---|---|
# | Normal | ~90° o ~120° | Error de convención en la exportación, no del estimador. Mira §7.4. |
# | Normal | Deriva lenta y monótona | Bias del giróscopo mal estimado. Vuelve a la gráfica de bias de la fase correspondiente. |


# ## 7.6 - Figuras

fig, ax = plt.subplots(2, 2, figsize=(14, 10))
_gt_traj = file_interface.read_tum_trajectory_file(str(EVAL_DIR / "gt.tum"))
ax[0, 0].plot(_gt_traj.positions_xyz[:, 0], _gt_traj.positions_xyz[:, 1],
              lw=2.0, c="k", label="GT")
for _et, (_tt, _pp) in TRAYS.items():
    ax[0, 0].plot(_pp[:, 0], _pp[:, 1], lw=1.0, ls="--", label=_et)
ax[0, 0].axis("equal"); ax[0, 0].grid(alpha=0.3); ax[0, 0].legend(fontsize=8)
ax[0, 0].set_xlabel("x [m]"); ax[0, 0].set_ylabel("y [m]")
ax[0, 0].set_title("planta, sin alinear")

for _v in FILAS:
    _f = EVAL_DIR / f"{_v['metodo'].split('(')[0].strip().lower().replace(' ','_')}.tum"
    _ref2 = file_interface.read_tum_trajectory_file(str(EVAL_DIR / "gt.tum"))
    _est2 = file_interface.read_tum_trajectory_file(str(_f))
    _ref2, _est2 = sync.associate_trajectories(_ref2, _est2, max_diff=0.005)
    _al = copy.deepcopy(_est2)
    _al.align(_ref2, correct_scale=(_v["alineamiento"] == "Sim(3)"))
    _e = np.linalg.norm(_al.positions_xyz - _ref2.positions_xyz, axis=1)
    ax[0, 1].plot(_ref2.timestamps - _ref2.timestamps[0], _e, lw=1.0,
                  label=_v["metodo"])
ax[0, 1].set_xlabel("t [s]"); ax[0, 1].set_ylabel("|error| [m]")
ax[0, 1].set_yscale("log"); ax[0, 1].grid(alpha=0.3, which="both")
ax[0, 1].legend(fontsize=8); ax[0, 1].set_title("ATE contra el tiempo (alineado)")

_x = np.arange(len(FILAS))
ax[1, 0].bar(_x - 0.2, [v["ate_rmse"] for v in FILAS], 0.4, label="ATE RMSE [m]")
ax[1, 0].bar(_x + 0.2, [v["rpe_rmse"] for v in FILAS], 0.4, label="RPE(1 m) [m]")
ax[1, 0].set_xticks(_x)
ax[1, 0].set_xticklabels([v["metodo"].split("(")[0].strip() for v in FILAS],
                         rotation=25, ha="right", fontsize=8)
ax[1, 0].set_yscale("log"); ax[1, 0].grid(alpha=0.3, axis="y", which="both")
ax[1, 0].legend(); ax[1, 0].set_title("global contra local")

ax[1, 1].bar(_x, [v["ate_ang_rmse"] for v in FILAS], 0.5, color="C3")
ax[1, 1].set_xticks(_x)
ax[1, 1].set_xticklabels([v["metodo"].split("(")[0].strip() for v in FILAS],
                         rotation=25, ha="right", fontsize=8)
ax[1, 1].set_ylabel("ATE angular RMSE [°]"); ax[1, 1].grid(alpha=0.3, axis="y")
ax[1, 1].set_title("la columna que detecta errores de convención")
plt.suptitle(f"MH_01_easy, tramo común [{T_LO:.1f}, {T_HI:.1f}] s", y=1.0)
plt.tight_layout()
plt.savefig(EVAL_DIR / "comparativa.png", dpi=130, bbox_inches="tight")
plt.show()


# ## 7.7 - `evaluate.py`: el entregable
#
# El §7.9 pide un script autónomo. Se genera aquí para que no se desincronice con
# lo que acabas de validar: cualquier corrección que hagas arriba se propaga.

SCRIPT = '''#!/usr/bin/env python3
"""Evalúa un .tum contra el GT de EuRoC. Entregable de la Fase 7.

  python evaluate.py est.tum gt.tum                  # VIO -> SE(3)
  python evaluate.py est.tum gt.tum --scale          # VO monocular -> Sim(3)
  python evaluate.py a.tum b.tum c.tum --ref gt.tum  # tabla comparativa
"""
import argparse, copy, csv, sys
from pathlib import Path

import numpy as np
from evo.core import metrics, sync
from evo.tools import file_interface

# metrics.Unit.seconds existe pero NO esta implementado en evo 1.37: solo m y f.
UNIDADES = {"m": metrics.Unit.meters, "f": metrics.Unit.frames}


def evaluate(gt_file, est_file, align=True, correct_scale=False,
             max_diff=0.005, rpe_delta=1.0, rpe_unit="m"):
    ref = file_interface.read_tum_trajectory_file(str(gt_file))
    est = file_interface.read_tum_trajectory_file(str(est_file))
    n_ref, n_est = ref.num_poses, est.num_poses
    ref, est = sync.associate_trajectories(ref, est, max_diff=max_diff)
    al = copy.deepcopy(est)
    if align:
        al.align(ref, correct_scale=correct_scale)

    def ape(rel):
        m = metrics.APE(rel); m.process_data((ref, al))
        return m

    def rpe(rel):
        m = metrics.RPE(rel, delta=rpe_delta, delta_unit=UNIDADES[rpe_unit],
                        all_pairs=True)
        m.process_data((ref, est))       # invariante al alineamiento
        return m

    at = ape(metrics.PoseRelation.translation_part)
    ar = ape(metrics.PoseRelation.rotation_angle_deg)
    rt = rpe(metrics.PoseRelation.translation_part)
    rr = rpe(metrics.PoseRelation.rotation_angle_deg)
    S = metrics.StatisticsType
    L = ref.path_length
    return dict(
        fichero=Path(est_file).name,
        alineamiento="Sim(3)" if correct_scale else "SE(3)" if align else "ninguno",
        ate_rmse=at.get_statistic(S.rmse), ate_mediana=at.get_statistic(S.median),
        ate_max=at.get_statistic(S.max),
        ate_ang_rmse=ar.get_statistic(S.rmse), ate_ang_max=ar.get_statistic(S.max),
        rpe_rmse=rt.get_statistic(S.rmse), rpe_ang_rmse=rr.get_statistic(S.rmse),
        deriva_pct=100.0 * at.get_statistic(S.rmse) / L,
        n_asociadas=ref.num_poses, n_ref=n_ref, n_est=n_est,
        recorrido_m=L, duracion_s=float(ref.timestamps[-1] - ref.timestamps[0]))


def informe(v):
    """Plantilla de reporte de §7.7. Si no puedes rellenarla, no es reproducible."""
    return f"""Fichero:          {v['fichero']}
Tramo:            {v['duracion_s']:.1f} s, {v['recorrido_m']:.1f} m recorridos
Poses:            {v['n_asociadas']} asociadas de {v['n_est']} estimadas / {v['n_ref']} de referencia
Alineamiento:     {v['alineamiento']} (Umeyama)
--------------------------------------------------
ATE-RMSE:         {v['ate_rmse']:.4f} m      ({v['deriva_pct']:.2f} % del recorrido)
ATE-mediana:      {v['ate_mediana']:.4f} m
ATE-max:          {v['ate_max']:.4f} m
ATE angular:      {v['ate_ang_rmse']:.3f} deg  (max {v['ate_ang_max']:.3f})
RPE (1 m):        {v['rpe_rmse']:.4f} m      RPE angular (1 m): {v['rpe_ang_rmse']:.3f} deg"""


def avisos(v):
    """Comprobaciones que fallan en silencio si solo miras el ATE de traslacion."""
    out = []
    if v["n_asociadas"] < 0.98 * min(v["n_est"], v["n_ref"]):
        out.append(f"solo se asocio el {100*v['n_asociadas']/v['n_est']:.0f} % de "
                   "las poses: revisa la base de tiempo o baja --max-diff")
    if v["ate_ang_rmse"] > 30.0:
        out.append(f"ATE angular de {v['ate_ang_rmse']:.0f} grados con ATE de "
                   f"traslacion de {v['ate_rmse']:.3f} m: casi seguro un error de "
                   "convencion (cuaternion xyzw/wxyz, o poses de camara vs body), "
                   "no del estimador")
    if v["alineamiento"] == "Sim(3)":
        out.append("alineamiento Sim(3): valido para VO monocular, NO para un VIO "
                   "(la escala es observable y corregirla oculta el error)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("est", nargs="+", help="ficheros .tum de estimacion")
    ap.add_argument("--ref", help="GT en .tum (si no, el ultimo posicional)")
    ap.add_argument("--scale", action="store_true", help="Sim(3): solo VO monocular")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--max-diff", type=float, default=0.005)
    ap.add_argument("--rpe-delta", type=float, default=1.0)
    ap.add_argument("--rpe-unit", choices=list(UNIDADES), default="m")
    ap.add_argument("--csv", help="escribe la tabla aqui")
    a = ap.parse_args()

    ests, ref = (a.est, a.ref) if a.ref else (a.est[:-1], a.est[-1])
    if not ests:
        ap.error("hacen falta al menos una estimacion y una referencia")

    filas = []
    for e in ests:
        v = evaluate(ref, e, align=not a.no_align, correct_scale=a.scale,
                     max_diff=a.max_diff, rpe_delta=a.rpe_delta,
                     rpe_unit=a.rpe_unit)
        filas.append(v)
        print(informe(v))
        for w in avisos(v):
            print(f"  AVISO: {w}")
        print()

    if len(filas) > 1:
        print(f"{'fichero':>28} {'ATE':>8} {'ATEang':>8} {'RPE':>8} {'deriva':>8}")
        for v in sorted(filas, key=lambda x: x["ate_rmse"]):
            print(f"{v['fichero']:>28} {v['ate_rmse']:>8.3f} "
                  f"{v['ate_ang_rmse']:>7.2f}d {v['rpe_rmse']:>8.4f} "
                  f"{v['deriva_pct']:>7.2f}%")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas[0]))
            w.writeheader(); w.writerows(filas)
        print(f"\\ntabla en {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

_dest = RAIZ / "evaluate.py"
_dest.write_text(SCRIPT, encoding="utf-8")
_dest.chmod(0o755)
print(f"\nentregable escrito en {_dest}")

_r = subprocess.run([sys.executable, str(_dest),
                     str(EVAL_DIR / "check.tum"), "--ref", str(EVAL_DIR / "gt.tum")],
                    capture_output=True, text=True)
print(_r.stdout or _r.stderr)

# El script incluye `avisos()`, que es lo que convierte la evaluación en un test de
# regresión: dispara si la asociación temporal pierde poses, si el ATE angular es
# absurdo con el de traslación normal (o sea, error de convención), o si estás
# reportando Sim(3) en algo que no es VO monocular. Esos tres avisos cubren
# exactamente las erratas (2), (3) y (4) de §7.0.


# ## 7.8 - La CLI, para lo que no merece un script
#
# ```bash
# # ATE de un VIO: SE(3), nunca -as
# evo_ape tum gt.tum est.tum -a --plot --plot_mode xyz --save_results ate.zip
#
# # ATE angular: la columna que detecta errores de convención
# evo_ape tum gt.tum est.tum -a -r angle_deg
#
# # RPE por metro recorrido, promediando todos los pares
# evo_rpe tum gt.tum est.tum -r trans_part --delta 1 --delta_unit m -a --all_pairs
#
# # "Por segundo" NO existe: usa frames y tu tasa de keyframes
# evo_rpe tum gt.tum est.tum -r trans_part --delta 4 --delta_unit f -a --all_pairs
#
# # Tabla comparativa
# evo_res res/*.zip --use_filenames --plot --save_table res/tabla.csv
#
# # Trayectorias superpuestas
# evo_traj tum f5.tum f6a.tum f6b.tum --ref gt.tum -a --plot_mode xy --plot
# ```
#
# `--all_pairs` promedia sobre todos los pares con ese delta en vez de una
# partición: en mi banco, 790 pares contra 71, y una diferencia de RPE del 3 %.
# Estadísticamente es mejor y cuesta lo mismo.


# ## 7.9 - Consistencia: NEES, y por qué importa más que el ATE
#
# El ATE te dice cuánto te equivocas. El NEES te dice si **sabes** cuánto te
# equivocas. Para navegación autónoma, un filtro sobreconfiado es peligroso aunque
# su ATE sea bueno: el planificador se fiará de una posición que no lo merece.
#
# ```
# NEES = e^T P^-1 e        e = p_est − p_gt (tras alinear),  P = covarianza 3x3
# ```
#
# Debe rondar la dimensión (3 para posición). `NEES >> 3` es sobreconfianza —lo
# típico sin FEJ, como viste en la Fase 6A—, `NEES << 3` es pesimismo.
#
# Un matiz que hay que tener claro antes de reportarlo: **el NEES solo tiene
# sentido en el marco donde se define la covarianza**. Si alineas con Umeyama y
# luego usas la `P` del filtro, estás mezclando un error en el marco alineado con
# una covarianza en el marco del estimador. Para trayectorias largas la diferencia
# es pequeña; para tramos cortos, no. La versión honesta es reportar NEES **sin
# alinear**, sobre la misma inicialización anclada al GT que usaron las Fases 5, 6A
# y 6B, y decirlo.


def nees_posicion(p_est, p_gt, P_pos):
    """NEES de posición. `P_pos` es (N,3,3), del filtro, SIN alinear."""
    e = p_est - p_gt
    out = np.empty(len(e))
    for i in range(len(e)):
        out[i] = e[i] @ np.linalg.solve(P_pos[i], e[i])
    return out


print("\n--- consistencia, donde haya covarianza guardada ---")
for _nom, _f in [("MSCKF (F6A)", "fase6a_msckf.npz"), ("ESKF (F5)", "fase5_eskf.npz")]:
    _p = RES_DIR / _f
    if not _p.exists():
        continue
    _d = np.load(_p, allow_pickle=True)
    if "P_pos" not in _d.files or "p_est" not in _d.files:
        print(f"  {_nom}: sin covarianza de posición guardada; "
              f"añade P_pos (N,3,3) al .npz de esa fase para poder medirlo")
        continue
    _pe, _Pp, _tt = _d["p_est"], _d["P_pos"], _d["t"]
    _pg = np.column_stack([np.interp(_tt, t_gt, gt_p[:, j]) for j in range(3)])
    _n = nees_posicion(_pe, _pg, _Pp)
    print(f"  {_nom}: NEES mediano {np.median(_n):.2f} (ideal 3.0) -> "
          f"{'sobreconfiado' if np.median(_n) > 4.5 else 'pesimista' if np.median(_n) < 1.5 else 'consistente'}")


# ## 7.10 - Metodología: dónde sintonizas y dónde reportas
#
# La advertencia de §7.5 del guion es la más importante de la fase y la más fácil
# de saltarse sin darse cuenta. Si sintonizas hiperparámetros minimizando el ATE
# sobre MH_01 y luego reportas el ATE de MH_01, estás reportando error de
# entrenamiento. Es la misma fuga de datos de siempre.
#
# El protocolo, en concreto para este curso:
#
# - **Sintonización**: MH_01, MH_02. Ahí van los barridos de `factor_q`,
#   `sigma_px`, `n_clones`, `lag`, umbrales de las puertas.
# - **Reporte**: MH_03 (más rápida), MH_04/MH_05 (oscuras), V1_02/V2_02 (movimiento
#   agresivo). Y se reportan **todas**, no la mejor.
# - **Se reporta el tramo**, la inicialización y el alineamiento en cada fila. Sin
#   eso la comparación no significa nada, ni siquiera contigo mismo la semana que
#   viene.
#
# Y una advertencia adicional que el guion no da: **las cinco fases del curso se
# inicializan con el estado del GT** (posición, velocidad y actitud en `t_arranque`).
# Eso no es un VIO completo; es el estimador con la inicialización resuelta por
# decreto. Cuando compares tus números con los de VINS-Mono o Kimera en la
# literatura, recuerda que ellos incluyen su propio módulo de inicialización y que
# ese módulo es donde se pierde buena parte del ATE. Ponerlo en la primera línea
# del informe es parte de la honestidad.

print("\nRESUMEN DE LA FASE 7")
print(f"  tramo común evaluado : [{T_LO:.1f}, {T_HI:.1f}] s  "
      f"({FILAS[0]['recorrido_m']:.1f} m, {FILAS[0]['n_asociadas']} poses)")
for _v in sorted(FILAS, key=lambda x: x["ate_rmse"]):
    print(f"  {_v['metodo']:>30}: ATE {_v['ate_rmse']:6.3f} m  "
          f"({_v['deriva_pct']:4.2f} %)  ang {_v['ate_ang_rmse']:5.2f}°  "
          f"[{_v['alineamiento']}]")
print("  inicialización       : estado y bias del GT en t_arranque "
      "(NO es un VIO completo)")
print(f"  ficheros             : {EVAL_DIR}/*.tum, tabla.csv, comparativa.png")
print(f"  entregable           : {RAIZ / 'evaluate.py'}")


# ## Test de aceptación de la Fase 7
#
# **1.** En §7.4, la trampa del cuaternión deja el ATE de traslación **idéntico
# dígito a dígito**. Explica por qué el alineamiento Umeyama no se entera, y qué
# tendría que tener la trayectoria para que sí lo hiciera.
#
# **2.** Comparar poses de cámara contra GT del body cuesta 1.5 cm de ATE con un
# brazo de palanca de 6.87 cm. Deriva la expresión del error residual tras Umeyama
# en función de la extrínseca y de la trayectoria, y di en qué tipo de trayectoria
# el castigo sería del orden del brazo de palanca completo.
#
# **3.** El guion dice que `--t_max_diff` por defecto descarta la mitad de las
# poses. En MH_01 no descarta ninguna. ¿A qué tasa de GT empezaría a ser cierto?
# Diseña el test que detectaría un desfase real de 15 ms entre cámara e IMU y
# explica por qué la tolerancia floja lo enmascara.
#
# **4.** Un 6 % de error de escala se convierte en un factor 3-4 de ATE oculto al
# usar Sim(3). Deduce la relación aproximada entre error de escala y ATE en función
# del tamaño de la trayectoria, y di por qué esa relación hace que Sim(3) sea
# especialmente engañoso en secuencias largas.
#
# **5.** ATE bajo con RPE alto se marca como "improbable". Construye un estimador
# artificial que lo produzca de verdad y di qué patología representa.
#
# **6.** El NEES requiere que el error y la covarianza estén en el mismo marco.
# Escribe cómo transformarías `P` al marco alineado por Umeyama y estima cuándo la
# corrección es despreciable.
#
# **7.** Las cinco fases se inicializan con el GT. Estima cuánto ATE añadiría una
# inicialización realista tipo VINS-Mono, y di qué métrica de esta fase la
# detectaría antes: ATE, RPE o ATE angular.
