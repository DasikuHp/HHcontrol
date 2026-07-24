"""Suavizado de la señal de mirada.

`AsymmetricEMA` es la que se usa en producción: acelerar suave, frenar rápido.
La idea (tomada del original) es que al volver la vista al centro quieres que el
scroll pare YA, mientras que al alejarte prefieres una rampa suave. Un filtro
simétrico obliga a elegir entre overshoot o latencia.

Se añade sobre el original:
  - `freeze()`, para congelar el estado durante un parpadeo en vez de dejar que
    el salto del iris entre en el filtro y lo contamine.
  - `OneEuro`, disponible para quien quiera un punto de mirada 2D suavizado
    (control de cursor, no scroll).
"""
from __future__ import annotations

import math
import time


class AsymmetricEMA:
    """EMA con dos constantes: una al alejarse de cero, otra al acercarse."""

    def __init__(self, alpha_out: float = 0.55, alpha_back: float = 0.92):
        self.alpha_out = alpha_out
        self.alpha_back = alpha_back
        self.value: float | None = None

    def reset(self) -> None:
        self.value = None

    def freeze(self) -> float | None:
        """Devuelve el valor actual sin incorporar muestra nueva."""
        return self.value

    def update(self, sample: float, alpha_out: float | None = None,
               alpha_back: float | None = None) -> float:
        a_out = self.alpha_out if alpha_out is None else alpha_out
        a_back = self.alpha_back if alpha_back is None else alpha_back
        if self.value is None:
            self.value = sample
            return sample
        returning = abs(sample) < abs(self.value)
        alpha = a_back if returning else a_out
        self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value


class _LowPass:
    def __init__(self):
        self.y: float | None = None

    def apply(self, x: float, alpha: float) -> float:
        self.y = x if self.y is None else alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuro:
    """Filtro One-Euro (Casiez et al. 2012): poco lag al moverse, suave al fijar."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_t: float | None = None
        self._last_x: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float | None = None) -> float:
        t = time.monotonic() if t is None else t
        if self._last_t is None:
            self._last_t, self._last_x = t, x
            self._x.apply(x, 1.0)
            self._dx.apply(0.0, 1.0)
            return x
        dt = max(t - self._last_t, 1e-6)
        dx = (x - self._last_x) / dt
        dx_hat = self._dx.apply(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        out = self._x.apply(x, self._alpha(cutoff, dt))
        self._last_t, self._last_x = t, x
        return out


class OneEuro2D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.fx = OneEuro(min_cutoff, beta, d_cutoff)
        self.fy = OneEuro(min_cutoff, beta, d_cutoff)

    def __call__(self, x: float, y: float, t: float | None = None) -> tuple[float, float]:
        t = time.monotonic() if t is None else t
        return self.fx(x, t), self.fy(y, t)
