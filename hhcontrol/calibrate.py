"""Calibración de 3 fases y normalización de señales.

El original solo medía un escalar: la mirada en reposo (`calibrated_center`), y
usaba un rango fijo codificado (`gaze_range = 0.10`) igual para todo el mundo.
Eso obliga a tunear a mano y no se adapta al tamaño de pantalla, la distancia,
ni la anatomía de cada persona.

Aquí se miden tres puntos —centro, borde inferior, borde superior— lo que da:
  - el centro de reposo, y
  - el RANGO PERSONAL hacia abajo y hacia arriba, por separado y para cada
    señal (iris y blendshapes).

Con eso, la desviación se expresa normalizada: 1.0 = "mirando al borde de mi
pantalla". Las zonas y velocidades del config pasan a ser independientes del
hardware, y las dos señales (cuyas escalas crudas no tienen nada que ver) se
pueden fusionar de forma coherente.

Dos modos:
  - `full`  (~5 s): mide centro y ambos rangos.
  - `quick` (~1,5 s): solo re-centra, reutilizando los rangos ya medidos. Es lo
    que quieres cuando te recolocas en la silla.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np

from .signals import GazeSignals

# Rangos de emergencia si la calibración sale inutilizable.
FALLBACK_RANGE_IRIS = 0.10
FALLBACK_RANGE_BS = 0.45
# Por debajo de esto el rango medido no es creíble (no movió los ojos).
MIN_RANGE_IRIS = 0.020
MIN_RANGE_BS = 0.060


@dataclass
class Calibration:
    center_iris: float = 0.0
    center_bs: float = 0.0
    range_down_iris: float = FALLBACK_RANGE_IRIS
    range_up_iris: float = FALLBACK_RANGE_IRIS
    range_down_bs: float = FALLBACK_RANGE_BS
    range_up_bs: float = FALLBACK_RANGE_BS
    center_pitch: float = 0.0
    center_yaw: float = 0.0
    iris_ok: bool = True
    bs_ok: bool = True
    created: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Calibration | None":
        if not isinstance(data, dict):
            return None
        known = {f: data[f] for f in cls.__dataclass_fields__ if f in data}
        try:
            return cls(**known)
        except TypeError:
            return None

    # -- normalización -------------------------------------------------------
    def normalize(self, sig: GazeSignals, w_iris: float, w_bs: float) -> float | None:
        """Fusiona las señales disponibles en una desviación normalizada.

        Devuelve `None` si ninguna señal es utilizable. Positivo = abajo.
        """
        parts: list[tuple[float, float]] = []

        if self.iris_ok and sig.iris_raw is not None and w_iris > 0:
            d = sig.iris_raw - self.center_iris
            rng = self.range_down_iris if d >= 0 else self.range_up_iris
            if rng > MIN_RANGE_IRIS:
                parts.append((w_iris, d / rng))

        if self.bs_ok and sig.bs_raw is not None and w_bs > 0:
            d = sig.bs_raw - self.center_bs
            rng = self.range_down_bs if d >= 0 else self.range_up_bs
            if rng > MIN_RANGE_BS:
                parts.append((w_bs, d / rng))

        if not parts:
            return None
        total = sum(w for w, _ in parts)
        return sum(w * v for w, v in parts) / total

    def head_deviation(self, sig: GazeSignals) -> tuple[float, float]:
        """(|Δpitch|, |Δyaw|) en grados respecto a la pose de calibración."""
        return abs(sig.pitch - self.center_pitch), abs(sig.yaw - self.center_yaw)


# --- asistente de calibración -----------------------------------------------

_PROMPTS = {
    "center": "Mira al CENTRO de la pantalla",
    "down": "Ahora mira al BORDE INFERIOR",
    "up": "Ahora mira al BORDE SUPERIOR",
}


class CalibrationSession:
    """Máquina de estados; se alimenta frame a frame desde el hilo del tracker.

    No bloquea ni abre ventanas: solo emite mensajes para que la app los muestre
    como notificación.
    """

    def __init__(self, mode: str = "full", previous: Calibration | None = None,
                 phase_ms: int = 1400):
        self.mode = "quick" if mode == "quick" and previous is not None else "full"
        self.previous = previous
        self.phase_ms = max(400, int(phase_ms))
        self._steps = ["center"] if self.mode == "quick" else ["center", "down", "up"]
        self._index = 0
        self._samples: dict[str, list[tuple[float | None, float | None]]] = {
            k: [] for k in self._steps
        }
        self._pose: list[tuple[float, float]] = []
        self._deadline: float | None = None
        self.done = False
        self.result: Calibration | None = None
        self.failed_reason: str | None = None

    @property
    def current_step(self) -> str | None:
        return self._steps[self._index] if self._index < len(self._steps) else None

    def feed(self, sig: GazeSignals, blinking: bool, now: float | None = None) -> str | None:
        """Consume un frame. Devuelve un mensaje si hay que avisar al usuario."""
        if self.done:
            return None
        now = time.monotonic() if now is None else now
        step = self.current_step
        if step is None:
            self._finish()
            return None

        message = None
        if self._deadline is None:  # entrando en una fase nueva
            self._deadline = now + self.phase_ms / 1000.0
            message = _PROMPTS[step]

        if sig.face_found and not blinking:
            self._samples[step].append((sig.iris_raw, sig.bs_raw))
            self._pose.append((sig.pitch, sig.yaw))

        if now >= self._deadline:
            self._index += 1
            self._deadline = None
            if self._index >= len(self._steps):
                self._finish()
        return message

    # -- interno -------------------------------------------------------------
    @staticmethod
    def _median(samples, idx) -> float | None:
        vals = [s[idx] for s in samples if s[idx] is not None]
        return float(np.median(vals)) if len(vals) >= 3 else None

    def _finish(self) -> None:
        self.done = True
        centre = self._samples.get("center", [])
        c_iris = self._median(centre, 0)
        c_bs = self._median(centre, 1)

        if c_iris is None and c_bs is None:
            self.failed_reason = "no se detectó la cara"
            self.result = None
            return

        cal = Calibration()
        base = self.previous if (self.mode == "quick" and self.previous) else None
        if base is not None:
            cal = Calibration(**base.to_dict())

        cal.center_iris = c_iris if c_iris is not None else cal.center_iris
        cal.center_bs = c_bs if c_bs is not None else cal.center_bs
        if self._pose:
            pose = np.array(self._pose)
            cal.center_pitch = float(np.median(pose[:, 0]))
            cal.center_yaw = float(np.median(pose[:, 1]))

        if self.mode == "full":
            d_iris = self._median(self._samples.get("down", []), 0)
            u_iris = self._median(self._samples.get("up", []), 0)
            d_bs = self._median(self._samples.get("down", []), 1)
            u_bs = self._median(self._samples.get("up", []), 1)

            # rango = distancia del centro al borde, en la dirección medida
            cal.range_down_iris = self._span(d_iris, cal.center_iris, FALLBACK_RANGE_IRIS)
            cal.range_up_iris = self._span(u_iris, cal.center_iris, FALLBACK_RANGE_IRIS)
            cal.range_down_bs = self._span(d_bs, cal.center_bs, FALLBACK_RANGE_BS)
            cal.range_up_bs = self._span(u_bs, cal.center_bs, FALLBACK_RANGE_BS)

            cal.iris_ok = (cal.range_down_iris > MIN_RANGE_IRIS
                           and cal.range_up_iris > MIN_RANGE_IRIS)
            cal.bs_ok = (cal.range_down_bs > MIN_RANGE_BS
                         and cal.range_up_bs > MIN_RANGE_BS)
            if not cal.iris_ok and not cal.bs_ok:
                self.failed_reason = "no se detectó movimiento vertical de los ojos"
                self.result = None
                return

        cal.created = time.time()
        self.result = cal

    @staticmethod
    def _span(edge: float | None, center: float, fallback: float) -> float:
        """Distancia del centro al borde medido.

        Si la señal no se pudo medir en absoluto (`edge is None`) se usa el rango
        de emergencia. Si SÍ se midió pero sale ~0, se devuelve tal cual: eso
        significa que esa señal no responde y las banderas `*_ok` la descartarán.
        Devolver el fallback aquí enmascararía una calibración inservible.
        """
        if edge is None:
            return fallback
        return abs(edge - center)
