"""Tests de la lógica pura, sin cámara ni pantalla.

Cada bloque corresponde a una mejora concreta sobre la implementación original,
y varios comparan directamente contra una reimplementación del método ingenuo
para cuantificar la diferencia.
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np

# pyautogui necesita display; se sustituye antes de importar el emisor.
if "pyautogui" not in sys.modules:
    stub = types.ModuleType("pyautogui")
    stub.FAILSAFE = False
    stub.scroll = lambda n: None
    sys.modules["pyautogui"] = stub

from hhcontrol.calibrate import Calibration, CalibrationSession  # noqa: E402
from hhcontrol.controller import ScrollController, State  # noqa: E402
from hhcontrol.emitter import ScrollEmitter  # noqa: E402
from hhcontrol.signals import EYE_A, GazeSignals, _euler_from_matrix, _iris_offset  # noqa: E402

PASSED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise AssertionError(f"{name} FALLÓ. {detail}")
    PASSED.append(name)


def cfg_base(**overrides) -> dict:
    cfg = {
        "zone_down": 0.34, "zone_up": 0.46, "away_limit": 1.9,
        "speed_min": 6.0, "speed_max": 190.0, "speed_gamma": 1.7,
        "activation_ms": 170, "ramp_ms": 220, "glide_ms": 260,
        "ema_alpha": 1.0, "ema_alpha_brake": 1.0,  # sin suavizado: test determinista
        "blink_threshold": 0.5, "blink_recovery_ms": 120,
        "face_lost_ms": 350, "head_pitch_guard_deg": 14.0, "head_yaw_guard_deg": 20.0,
        "invert": False, "emit_hz": 120, "max_clicks_per_emit": 6,
    }
    cfg.update(overrides)
    return cfg


# ── 1. geometría del iris: invariancia a roll y escala ──────────────────────

def make_eye(iris_drop: float, angle_deg: float = 0.0, scale: float = 1.0,
             iris_side: float = 0.0, centre=(0.45, 0.5)) -> np.ndarray:
    """Ojo sintético: comisuras separadas `0.1*scale`, iris desplazado.

    `iris_drop` = componente vertical (mirar abajo), `iris_side` = componente
    horizontal (mirar de lado), ambos en el sistema de referencia del ojo.
    `angle_deg` inclina el ojo entero (roll de cabeza).
    """
    pts = np.zeros((478, 2))
    half = 0.05 * scale
    local = {
        EYE_A["corners"][0]: (-half, 0.0),
        EYE_A["corners"][1]: (+half, 0.0),
    }
    for idx in EYE_A["iris"]:
        local[idx] = (iris_side * scale, iris_drop * scale)
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    for idx, (lx, ly) in local.items():
        pts[idx] = (centre[0] + lx * cos_t - ly * sin_t,
                    centre[1] + lx * sin_t + ly * cos_t)
    return pts


def naive_offset(pts: np.ndarray) -> float:
    """El método del original: offset en Y crudo / anchura en X."""
    a, b = EYE_A["corners"]
    corner_y = (pts[a][1] + pts[b][1]) * 0.5
    width = abs(pts[a][0] - pts[b][0])
    iris_y = pts[list(EYE_A["iris"])].mean(axis=0)[1]
    return (iris_y - corner_y) / width


def test_roll_invariance() -> None:
    base = _iris_offset(make_eye(0.02), EYE_A)
    check("iris: signo correcto (abajo = positivo)", base > 0, f"{base}")

    scales = [_iris_offset(make_eye(0.02, scale=s), EYE_A) for s in (0.6, 1.0, 1.8)]
    check("iris: invariante a la distancia a la cámara",
          max(scales) - min(scales) < 1e-9, f"{scales}")

    # Caso realista leyendo: la mirada tiene componente horizontal (recorres el
    # panel de lado a lado) Y la cabeza está algo ladeada. Con el iris
    # perfectamente centrado los cosenos se cancelan y el método ingenuo también
    # parece invariante; es la combinación de las dos cosas la que lo rompe.
    ours, theirs = [], []
    for angle in (-20, -10, 0, 10, 20):
        pts = make_eye(0.02, angle_deg=angle, iris_side=0.02)
        ours.append(_iris_offset(pts, EYE_A))
        theirs.append(naive_offset(pts))
    spread_ours = max(ours) - min(ours)
    spread_theirs = max(theirs) - min(theirs)
    check("iris: invariante a roll incluso con mirada lateral",
          spread_ours < 1e-9, f"dispersión={spread_ours:.2e}")
    check("iris: el método ingenuo se rompe (roll + mirada lateral)",
          spread_theirs > 0.05,
          f"ingenuo={spread_theirs:.4f} vs nuestro={spread_ours:.2e}")

    # cuantifica el error del método ingenuo en unidades de zona muerta
    zone = 0.34 * 0.10  # zona_down x rango típico del iris
    check("iris: el error del método ingenuo basta para disparar scroll falso",
          spread_theirs / 2 > zone,
          f"error={spread_theirs/2:.4f} vs umbral={zone:.4f}")


def test_euler_recovery() -> None:
    pitch_in = 12.0
    theta = math.radians(pitch_in)
    rot = np.array([
        [math.cos(theta), 0.0, math.sin(theta)],
        [0.0, 1.0, 0.0],
        [-math.sin(theta), 0.0, math.cos(theta)],
    ])
    mat = np.eye(4)
    mat[:3, :3] = rot * 2.7  # MediaPipe incluye escala en la matriz
    pitch, yaw, roll = _euler_from_matrix(mat)
    check("pose: ángulo recuperado pese a la escala de la matriz",
          abs(pitch - pitch_in) < 0.01, f"pitch={pitch:.4f} esperado={pitch_in}")
    check("pose: matriz inválida no revienta",
          _euler_from_matrix(None) == (0.0, 0.0, 0.0))


# ── 2. controlador: rechazo de sacadas, activación, asimetría ───────────────

def test_saccade_rejected() -> None:
    ctrl = ScrollController(cfg_base())
    t = 0.0
    emitted = 0.0
    for _ in range(4):  # ~66 ms mirando abajo: sacada
        emitted += abs(ctrl.update(0.9, 0.0, now=t))
        t += 1 / 60
    for _ in range(4):
        emitted += abs(ctrl.update(0.0, 0.0, now=t))
        t += 1 / 60
    check("controlador: una sacada rápida NO produce scroll", emitted == 0.0,
          f"velocidad acumulada={emitted}")


def test_fixation_activates_with_ramp() -> None:
    ctrl = ScrollController(cfg_base())
    t, velocities = 0.0, []
    for _ in range(60):  # 1 s mirando abajo
        velocities.append(ctrl.update(0.9, 0.0, now=t))
        t += 1 / 60
    check("controlador: una fijación sostenida activa el scroll",
          max(velocities) > 0, f"max={max(velocities)}")
    check("controlador: estado ACTIVE tras la activación",
          ctrl.state is State.ACTIVE, ctrl.state)
    active = [v for v in velocities if v > 0]
    check("controlador: la rampa arranca suave (no salto de golpe)",
          active[0] < active[-1] * 0.6, f"primero={active[0]:.1f} último={active[-1]:.1f}")
    check("controlador: velocidad final positiva = scroll hacia abajo",
          velocities[-1] > 0)


def test_asymmetric_zones() -> None:
    dev = 0.40  # entre zone_down (0.34) y zone_up (0.46)
    down = ScrollController(cfg_base())
    up = ScrollController(cfg_base())
    t = 0.0
    for _ in range(40):
        down.update(dev, 0.0, now=t)
        up.update(-dev, 0.0, now=t)
        t += 1 / 60
    check("controlador: zonas asimétricas (baja sí, sube no)",
          down.velocity > 0 and up.velocity == 0.0,
          f"abajo={down.velocity:.1f} arriba={up.velocity:.1f}")


def test_gamma_curve() -> None:
    cfg = cfg_base(activation_ms=0, ramp_ms=0)
    speeds = {}
    for dev in (0.45, 0.7, 1.0):
        ctrl = ScrollController(cfg)
        t = 0.0
        for _ in range(5):
            v = ctrl.update(dev, 0.0, now=t)
            t += 1 / 60
        speeds[dev] = v
    check("controlador: la velocidad crece con la desviación",
          speeds[0.45] < speeds[0.7] < speeds[1.0], speeds)
    # con gamma>1 el crecimiento es convexo: el tramo inicial es más plano
    low = speeds[0.7] - speeds[0.45]
    high = speeds[1.0] - speeds[0.7]
    check("controlador: curva gamma da control fino cerca del umbral",
          high > low, f"tramo bajo={low:.1f} tramo alto={high:.1f}")


# ── 3. controlador: guardas ─────────────────────────────────────────────────

def test_blink_guard() -> None:
    ctrl = ScrollController(cfg_base())
    t = 0.0
    for _ in range(40):
        ctrl.update(0.9, 0.0, now=t)
        t += 1 / 60
    check("guarda: había scroll antes del parpadeo", ctrl.velocity > 0)
    v = ctrl.update(0.9, 0.95, now=t)  # parpadeo
    check("guarda: el parpadeo detiene el scroll", v == 0.0, f"v={v}")
    check("guarda: motivo reportado", ctrl.hold_reason == "parpadeo", ctrl.hold_reason)
    t += 1 / 60
    v = ctrl.update(0.9, 0.0, now=t)  # ojo abierto, aún en lockout
    check("guarda: hay bloqueo posterior al parpadeo (el iris salta)", v == 0.0)


def test_head_guard() -> None:
    ctrl = ScrollController(cfg_base())
    v = ctrl.update(0.9, 0.0, head_dev=(20.0, 0.0), now=0.0)
    check("guarda: cabeza fuera de calibración suspende", v == 0.0)
    check("guarda: motivo de cabeza reportado",
          ctrl.hold_reason == "cabeza fuera de calibración", ctrl.hold_reason)


def test_away_limit() -> None:
    ctrl = ScrollController(cfg_base())
    t = 0.0
    for _ in range(40):
        ctrl.update(3.0, 0.0, now=t)  # mirando al móvil/teclado
        t += 1 / 60
    check("guarda: mirar fuera de la pantalla no scrollea a tope",
          ctrl.velocity == 0.0, f"v={ctrl.velocity}")


def test_face_lost_grace_then_stop() -> None:
    ctrl = ScrollController(cfg_base())
    t = 0.0
    for _ in range(40):
        ctrl.update(0.9, 0.0, now=t)
        t += 1 / 60
    running = ctrl.velocity
    v_short = ctrl.update(None, 0.0, now=t + 0.05)   # dropout de 1 frame
    check("guarda: un dropout breve de cara no corta el scroll",
          abs(v_short - running) < 1e-9, f"{v_short} vs {running}")
    v_long = ctrl.update(None, 0.0, now=t + 1.0)     # pérdida real
    check("guarda: pérdida prolongada de cara detiene", v_long == 0.0)
    check("guarda: motivo sin cara", ctrl.hold_reason == "sin cara", ctrl.hold_reason)


def test_glide_decays() -> None:
    ctrl = ScrollController(cfg_base())
    t = 0.0
    for _ in range(40):
        ctrl.update(0.9, 0.0, now=t)
        t += 1 / 60
    peak = ctrl.velocity
    ctrl.update(0.0, 0.0, now=t)
    check("planeo: entra en GLIDING al volver al centro",
          ctrl.state is State.GLIDING, ctrl.state)
    check("planeo: arranca desde la velocidad que llevaba",
          0 < ctrl.velocity <= peak, f"{ctrl.velocity} vs {peak}")
    seq = []
    for i in range(1, 25):
        seq.append(ctrl.update(0.0, 0.0, now=t + i * 0.015))
    check("planeo: decae monótonamente", all(b <= a + 1e-9 for a, b in zip(seq, seq[1:])), seq[:5])
    check("planeo: termina en cero", seq[-1] == 0.0 and ctrl.state is State.IDLE)


def test_pause() -> None:
    ctrl = ScrollController(cfg_base())
    ctrl.toggle_pause()
    t = 0.0
    for _ in range(40):
        v = ctrl.update(0.9, 0.0, now=t)
        t += 1 / 60
    check("pausa: no emite velocidad", v == 0.0)


# ── 4. emisor: independencia de los FPS (el bug de fondo del original) ──────

def test_emitter_framerate_independence() -> None:
    cfg = cfg_base()
    results = {}
    for hz in (15, 30, 60, 240):
        emitter = ScrollEmitter(cfg, injector=lambda n: None)
        acc = 0.0
        dt = 1.0 / hz
        for _ in range(hz):  # exactamente 1 segundo simulado
            acc = emitter.step(60.0, dt, acc, emitter._injector)
        results[hz] = emitter.clicks_emitted
    spread = max(results.values()) - min(results.values())
    check("emisor: los clicks/segundo NO dependen de los FPS de la cámara",
          spread <= 1, f"{results}")
    check("emisor: la velocidad pedida se respeta (60 cps → ~60 clicks/s)",
          all(abs(v - 60) <= 1 for v in results.values()), f"{results}")


def test_emitter_direction_and_cap() -> None:
    cfg = cfg_base()
    seen: list[int] = []
    emitter = ScrollEmitter(cfg, injector=seen.append)
    emitter.step(60.0, 0.5, 0.0, emitter._injector)
    check("emisor: velocidad positiva = rueda hacia abajo (signo invertido)",
          seen and seen[0] < 0, seen)

    seen.clear()
    emitter = ScrollEmitter(cfg, injector=seen.append)
    emitter.step(1000.0, 1.0, 0.0, emitter._injector)  # hilo hambriento de CPU
    check("emisor: tope anti-salto respetado",
          seen and abs(seen[0]) <= cfg["max_clicks_per_emit"], seen)

    emitter = ScrollEmitter(cfg, injector=seen.append)
    leftover = emitter.step(0.0, 0.5, 0.4, emitter._injector)
    check("emisor: sin velocidad no arrastra fracciones antiguas", leftover == 0.0)


# ── 5. calibración: rangos personales y normalización ──────────────────────

def sig(iris: float, bs: float, pitch: float = 0.0) -> GazeSignals:
    return GazeSignals(face_found=True, iris_raw=iris, bs_raw=bs, pitch=pitch)


def run_session(session: CalibrationSession, values, phase_s: float) -> None:
    """Alimenta la sesión con `values` = [(iris, bs)] por fase."""
    t = 0.0
    for iris, bs in values:
        end = t + phase_s + 0.02
        while t < end:
            session.feed(sig(iris, bs), blinking=False, now=t)
            t += 0.02
            if session.done:
                return


def test_full_calibration_and_normalization() -> None:
    session = CalibrationSession(mode="full", phase_ms=400)
    # centro, borde inferior, borde superior
    run_session(session, [(0.00, 0.00), (0.08, 0.50), (-0.05, -0.30)], 0.4)
    cal = session.result
    check("calibración: sesión completa termina con resultado", cal is not None,
          session.failed_reason or "")
    check("calibración: rango hacia abajo medido", abs(cal.range_down_iris - 0.08) < 1e-6,
          cal.range_down_iris)
    check("calibración: rango hacia arriba medido por separado",
          abs(cal.range_up_iris - 0.05) < 1e-6, cal.range_up_iris)
    check("calibración: rangos independientes por señal",
          abs(cal.range_down_bs - 0.50) < 1e-6, cal.range_down_bs)

    w_i, w_b = 0.6, 0.4
    at_edge = cal.normalize(sig(0.08, 0.50), w_i, w_b)
    at_centre = cal.normalize(sig(0.00, 0.00), w_i, w_b)
    at_top = cal.normalize(sig(-0.05, -0.30), w_i, w_b)
    check("normalización: el borde inferior calibrado da ~+1.0",
          abs(at_edge - 1.0) < 1e-6, at_edge)
    check("normalización: el centro da ~0.0", abs(at_centre) < 1e-6, at_centre)
    check("normalización: el borde superior da ~-1.0", abs(at_top + 1.0) < 1e-6, at_top)

    half = cal.normalize(sig(0.04, 0.25), w_i, w_b)
    check("normalización: escala lineal dentro del rango", abs(half - 0.5) < 1e-6, half)


def test_calibration_rejects_no_movement() -> None:
    session = CalibrationSession(mode="full", phase_ms=400)
    run_session(session, [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)], 0.4)
    check("calibración: rechaza si no mueves los ojos",
          session.result is None and session.failed_reason is not None,
          session.failed_reason)


def test_quick_recentre_keeps_ranges() -> None:
    full = CalibrationSession(mode="full", phase_ms=400)
    run_session(full, [(0.00, 0.00), (0.08, 0.50), (-0.05, -0.30)], 0.4)
    base = full.result

    quick = CalibrationSession(mode="quick", previous=base, phase_ms=400)
    run_session(quick, [(0.03, 0.10)], 0.4)  # nueva postura
    new = quick.result
    check("recalibración rápida: produce resultado", new is not None)
    check("recalibración rápida: conserva los rangos medidos",
          abs(new.range_down_iris - base.range_down_iris) < 1e-9
          and abs(new.range_up_bs - base.range_up_bs) < 1e-9)
    check("recalibración rápida: mueve el centro a la nueva postura",
          abs(new.center_iris - 0.03) < 1e-6, new.center_iris)
    check("recalibración rápida: el nuevo centro normaliza a 0",
          abs(new.normalize(sig(0.03, 0.10), 0.6, 0.4)) < 1e-6)


def test_normalization_degrades_gracefully() -> None:
    cal = Calibration(range_down_iris=0.08, range_up_iris=0.08,
                      range_down_bs=0.5, range_up_bs=0.5, bs_ok=False)
    only_iris = cal.normalize(sig(0.08, 999.0), 0.6, 0.4)
    check("normalización: ignora una señal marcada como no fiable",
          abs(only_iris - 1.0) < 1e-6, only_iris)
    none_available = cal.normalize(GazeSignals(face_found=True), 0.6, 0.4)
    check("normalización: sin señales devuelve None", none_available is None)


def test_blink_samples_excluded_from_calibration() -> None:
    session = CalibrationSession(mode="quick", previous=Calibration(), phase_ms=300)
    t = 0.0
    while not session.done:
        blinking = t > 0.15  # a mitad de fase el usuario parpadea
        value = 0.02 if not blinking else 5.0  # valor basura durante el parpadeo
        session.feed(sig(value, value), blinking=blinking, now=t)
        t += 0.02
    check("calibración: descarta muestras con parpadeo",
          session.result is not None and abs(session.result.center_iris - 0.02) < 1e-6,
          session.result.center_iris if session.result else None)


# ── ejecución ───────────────────────────────────────────────────────────────

def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
    print(f"{len(PASSED)} comprobaciones OK\n")
    for name in PASSED:
        print(f"  ✓ {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
