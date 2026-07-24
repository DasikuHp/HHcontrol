"""Hilo emisor de scroll: integra una velocidad en clicks discretos de rueda.

Resuelve dos problemas del original:

1. **Dependencia de los FPS.** Allí se emitía un `scroll(step)` por cada frame
   de cámara, así que la velocidad efectiva era `step × fps`. Cambiar de webcam
   o que la cámara bajase a 15 fps con poca luz alteraba la sensibilidad.
   Aquí se acumula `velocidad × Δt` real y se emiten clicks enteros cuando toca,
   así que la velocidad en pantalla es la pedida, en clicks/segundo.

2. **Bloqueo del bucle de visión.** `pyautogui.scroll()` es una llamada de
   sistema que puede tardar milisegundos (más en Windows con valores grandes).
   Hacerla dentro del bucle de la cámara le robaba frames al tracker, lo que
   empeoraba justo la señal que alimenta el scroll. Ahora vive en su propio
   hilo a frecuencia fija.

El inyector es sustituible, lo que permite testear la integración temporal sin
tocar el ratón del sistema.
"""
from __future__ import annotations

import threading
import time
from typing import Callable


def _default_injector() -> Callable[[int], None]:
    import pyautogui

    pyautogui.FAILSAFE = False

    def scroll(clicks: int) -> None:
        try:
            pyautogui.scroll(clicks)
        except Exception:
            pass  # sesión sin GUI, Wayland, permisos: no romper el hilo

    return scroll


class ScrollEmitter(threading.Thread):
    """Integra la velocidad objetivo y emite clicks de rueda.

    Convención: velocidad positiva = scroll hacia abajo del contenido. La rueda
    del sistema usa el signo contrario, así que se invierte al emitir.
    """

    def __init__(self, cfg, injector: Callable[[int], None] | None = None):
        super().__init__(daemon=True, name="hhcontrol-emitter")
        self.cfg = cfg
        self._injector = injector
        self._velocity = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.clicks_emitted = 0

    # -- API -----------------------------------------------------------------
    def set_velocity(self, velocity: float) -> None:
        with self._lock:
            self._velocity = float(velocity)

    def stop(self) -> None:
        self._stop.set()

    # -- bucle ---------------------------------------------------------------
    def run(self) -> None:
        inject = self._injector or _default_injector()
        accumulator = 0.0
        last = time.monotonic()
        while not self._stop.is_set():
            hz = max(10, int(self.cfg.get("emit_hz", 120)))
            period = 1.0 / hz
            now = time.monotonic()
            dt = now - last
            last = now

            with self._lock:
                velocity = self._velocity

            accumulator = self.step(velocity, dt, accumulator, inject)

            remaining = period - (time.monotonic() - now)
            if remaining > 0:
                time.sleep(remaining)

    # -- lógica pura (testeable) --------------------------------------------
    def step(self, velocity: float, dt: float, accumulator: float,
             inject: Callable[[int], None]) -> float:
        """Integra un tick. Devuelve el acumulador restante."""
        if velocity == 0.0:
            return 0.0  # sin velocidad no arrastramos fracciones antiguas

        accumulator += velocity * dt
        clicks = int(accumulator)  # trunca hacia cero: correcto en ambos signos
        if clicks == 0:
            return accumulator
        accumulator -= clicks

        cap = max(1, int(self.cfg.get("max_clicks_per_emit", 6)))
        if abs(clicks) > cap:
            # el hilo se ha quedado sin CPU: emite el tope y descarta el resto
            # en vez de dar un salto enorme de página
            clicks = cap if clicks > 0 else -cap
            accumulator = 0.0

        self.clicks_emitted += abs(clicks)
        inject(-clicks)  # signo de la rueda del sistema
        return accumulator
