"""Controlador de scroll: desviación normalizada → velocidad en clicks/segundo.

Diferencias de fondo con la implementación original, y por qué importan:

1. **Velocidad, no pasos por frame.** El original hacía `pyautogui.scroll(step)`
   una vez por frame de cámara, así que la velocidad real de scroll dependía de
   los FPS de la webcam: la misma configuración scrollea el doble de rápido en
   una cámara de 60 fps que en una de 30. Aquí se emite una VELOCIDAD y el
   emisor la integra con el tiempo real transcurrido (`emitter.py`).

2. **Retardo de activación.** Una sacada rápida hacia abajo (mirar el reloj, la
   barra de tareas) cruzaba la zona y disparaba scroll de inmediato. Ahora hay
   que mantener la mirada fuera de la zona `activation_ms` para que se active.
   Es corto (~170 ms) para no notarse como latencia, pero descarta sacadas, que
   duran decenas de milisegundos.

3. **Rampa y planeo (glide).** Arranque suave, y al volver al centro la
   velocidad decae en vez de cortarse en seco: leer no requiere mantener la
   mirada abajo todo el rato, basta un empujón.

4. **Curva gamma.** La relación desviación→velocidad no es lineal: con
   `speed_gamma > 1` tienes control fino junto al umbral y velocidad alta solo
   al mirar bien abajo.

5. **Zonas asimétricas.** Subir exige más desviación que bajar, porque leyendo
   vas hacia abajo y el scroll hacia arriba accidental es el más molesto.

6. **Guardas reales.** Parpadeo (congela el filtro; el iris salta al cerrar el
   párpado), pérdida de cara con periodo de gracia, pose de cabeza fuera de
   calibración, y "mirando fuera de la pantalla".
"""
from __future__ import annotations

import time
from enum import Enum

from .filters import AsymmetricEMA


class State(Enum):
    IDLE = "reposo"          # dentro de la zona de lectura
    ARMING = "armando"       # fuera de la zona, esperando activación
    ACTIVE = "scroll"        # scrolleando
    GLIDING = "planeando"    # inercia al volver al centro
    HELD = "suspendido"      # guarda activa (parpadeo, cabeza, sin cara)


class ScrollController:
    """Convierte desviación normalizada en velocidad firmada (clicks/s).

    Positivo en la salida = scroll hacia abajo del contenido.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.state = State.IDLE
        self.velocity = 0.0
        self.deviation = 0.0
        self.paused = False
        self.hold_reason: str | None = None

        self._ema = AsymmetricEMA()
        self._since: float | None = None       # entrada en ARMING
        self._active_since: float | None = None
        self._glide_from = 0.0
        self._glide_start: float | None = None
        self._blink_until = 0.0
        self._last_face_seen: float | None = None

    # -- control externo -----------------------------------------------------
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        if self.paused:
            self._reset(State.IDLE)
        return self.paused

    def reset(self) -> None:
        self._reset(State.IDLE)
        self._ema.reset()

    def _reset(self, state: State) -> None:
        self.state = state
        self.velocity = 0.0
        self._since = None
        self._active_since = None
        self._glide_start = None

    # -- bucle principal -----------------------------------------------------
    def update(self, deviation: float | None, blink: float,
               head_dev: tuple[float, float] = (0.0, 0.0),
               now: float | None = None) -> float:
        """Consume un frame y devuelve la velocidad objetivo en clicks/segundo."""
        now = time.monotonic() if now is None else now
        cfg = self.cfg

        if self.paused:
            self.velocity = 0.0
            return 0.0

        # --- guarda: parpadeo ------------------------------------------------
        if blink >= cfg.get("blink_threshold", 0.5):
            self._blink_until = now + cfg.get("blink_recovery_ms", 120) / 1000.0
            self._ema.freeze()
            return self._hold("parpadeo")
        if now < self._blink_until:
            return self._hold("parpadeo")

        # --- guarda: sin cara (con periodo de gracia) ------------------------
        if deviation is None:
            grace = cfg.get("face_lost_ms", 350) / 1000.0
            if self._last_face_seen is not None and now - self._last_face_seen <= grace:
                return self.velocity  # dropout breve: mantener lo que hubiera
            self._ema.reset()
            return self._hold("sin cara")
        self._last_face_seen = now

        # --- guarda: pose de cabeza -----------------------------------------
        d_pitch, d_yaw = head_dev
        if (d_pitch > cfg.get("head_pitch_guard_deg", 14.0)
                or d_yaw > cfg.get("head_yaw_guard_deg", 20.0)):
            return self._hold("cabeza fuera de calibración")

        # --- suavizado -------------------------------------------------------
        dev = self._ema.update(
            deviation,
            alpha_out=cfg.get("ema_alpha", 0.55),
            alpha_back=cfg.get("ema_alpha_brake", 0.92),
        )
        if cfg.get("invert", False):
            dev = -dev
        self.deviation = dev
        self.hold_reason = None

        # --- guarda: mirando fuera de la pantalla ---------------------------
        if abs(dev) > cfg.get("away_limit", 1.9):
            self._reset(State.IDLE)
            return 0.0

        zone = cfg.get("zone_down", 0.34) if dev >= 0 else cfg.get("zone_up", 0.46)
        outside = abs(dev) > zone

        # --- máquina de estados ---------------------------------------------
        if not outside:
            if self.state in (State.ACTIVE, State.ARMING):
                self._begin_glide(now)
            elif self.state == State.HELD:
                self._reset(State.IDLE)
            return self._advance_glide(now)

        if self.state in (State.IDLE, State.GLIDING, State.HELD):
            self.state = State.ARMING
            self._since = now

        if self.state == State.ARMING:
            # ojo: comparar con `is None`, no por veracidad. Con `self._since or now`
            # un instante de arranque igual a 0.0 se toma por "sin fijar" y el
            # controlador se queda armando para siempre.
            since = self._since if self._since is not None else now
            if now - since < cfg.get("activation_ms", 170) / 1000.0:
                self.velocity = 0.0
                return 0.0
            self.state = State.ACTIVE
            self._active_since = now

        # --- ACTIVE: magnitud, curva y rampa --------------------------------
        span = max(1e-3, 1.0 - zone)
        magnitude = min(1.0, max(0.0, (abs(dev) - zone) / span))
        magnitude = magnitude ** max(0.1, cfg.get("speed_gamma", 1.7))

        v_min = cfg.get("speed_min", 6.0)
        v_max = cfg.get("speed_max", 190.0)
        target = v_min + magnitude * (v_max - v_min)

        ramp_ms = cfg.get("ramp_ms", 220)
        if ramp_ms > 0 and self._active_since is not None:
            ramp = min(1.0, (now - self._active_since) / (ramp_ms / 1000.0))
            target *= ramp

        self.velocity = target if dev >= 0 else -target
        return self.velocity

    # -- helpers -------------------------------------------------------------
    def _hold(self, reason: str) -> float:
        self.hold_reason = reason
        self._reset(State.HELD)
        return 0.0

    def _begin_glide(self, now: float) -> None:
        glide_ms = self.cfg.get("glide_ms", 260)
        if glide_ms <= 0 or abs(self.velocity) < 1e-6:
            self._reset(State.IDLE)
            return
        self.state = State.GLIDING
        self._glide_from = self.velocity
        self._glide_start = now
        self._since = None
        self._active_since = None

    def _advance_glide(self, now: float) -> float:
        if self.state != State.GLIDING or self._glide_start is None:
            self.velocity = 0.0
            return 0.0
        glide_ms = max(1, self.cfg.get("glide_ms", 260))
        t = (now - self._glide_start) / (glide_ms / 1000.0)
        if t >= 1.0:
            self._reset(State.IDLE)
            return 0.0
        # decaimiento exponencial: fuerte al principio, cola corta
        self.velocity = self._glide_from * (1.0 - t) ** 2
        return self.velocity
