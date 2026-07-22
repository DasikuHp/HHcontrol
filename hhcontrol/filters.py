"""Filtro One-Euro (Casiez et al. 2012) para suavizar el punto de mirada.

Mejor que un lowpass fijo: poco lag en movimientos rápidos, mucho suavizado
en fijaciones. Es el estándar de facto en gaze/pointing.
"""
import math
import time


class LowPass:
    def __init__(self):
        self.y = None

    def apply(self, x, alpha):
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_filt = LowPass()
        self.dx_filt = LowPass()
        self.last_t = None
        self.last_x = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t=None):
        t = time.monotonic() if t is None else t
        if self.last_t is None:
            self.last_t, self.last_x = t, x
            self.x_filt.apply(x, 1.0)
            self.dx_filt.apply(0.0, 1.0)
            return x
        dt = max(t - self.last_t, 1e-6)
        dx = (x - self.last_x) / dt
        dx_hat = self.dx_filt.apply(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        x_hat = self.x_filt.apply(x, self._alpha(cutoff, dt))
        self.last_t, self.last_x = t, x
        return x_hat


class OneEuro2D:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.fx = OneEuro(min_cutoff, beta, d_cutoff)
        self.fy = OneEuro(min_cutoff, beta, d_cutoff)

    def __call__(self, x, y, t=None):
        t = time.monotonic() if t is None else t
        return self.fx(x, t), self.fy(y, t)
