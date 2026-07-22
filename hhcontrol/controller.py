"""Lógica de zonas con dwell + histéresis → acciones de scroll.

Diseño clave (por qué tu versión anterior fallaba):
- No usamos el punto exacto de mirada: solo la Y en 3 zonas gordas.
- Dwell: hay que FIJAR la vista en la zona (>DWELL_S) antes de actuar.
  Sin esto, cada sacada al pasar por la zona dispara scrolls fantasma.
- Histéresis: el umbral de salida es distinto al de entrada, así el ruido
  alrededor del borde no hace parpadear el estado.
"""
import time
from enum import Enum

import pyautogui

from . import config

pyautogui.FAILSAFE = False  # el ratón no lo movemos; scroll solamente


class Zone(Enum):
    NEUTRAL = 0
    DOWN = 1
    UP = 2


class ScrollController:
    def __init__(self):
        self.zone = Zone.NEUTRAL
        self.zone_since = None
        self.last_scroll = 0.0
        self.paused = False

    def toggle_pause(self):
        self.paused = not self.paused
        return self.paused

    def update(self, gaze_y, now=None):
        """gaze_y normalizada [0,1]. Devuelve string de acción o None (para UI/log)."""
        if self.paused:
            return None
        now = time.monotonic() if now is None else now

        new_zone = self._resolve_zone(gaze_y)
        if new_zone != self.zone:
            self.zone = new_zone
            self.zone_since = now
            return None

        if self.zone == Zone.NEUTRAL or self.zone_since is None:
            return None

        # En zona activa: exigir dwell, luego ticks periódicos
        if now - self.zone_since < config.DWELL_S:
            return None
        if now - self.last_scroll < config.SCROLL_INTERVAL_S:
            return None

        self.last_scroll = now
        if self.zone == Zone.DOWN:
            pyautogui.scroll(-config.SCROLL_AMOUNT)
            return "scroll_down"
        else:
            pyautogui.scroll(config.SCROLL_AMOUNT)
            return "scroll_up"

    def _resolve_zone(self, y):
        if self.zone == Zone.DOWN:
            return Zone.DOWN if y > config.ZONE_DOWN_EXIT else self._enter(y)
        if self.zone == Zone.UP:
            return Zone.UP if y < config.ZONE_UP_EXIT else self._enter(y)
        return self._enter(y)

    @staticmethod
    def _enter(y):
        if y > config.ZONE_DOWN_ENTER:
            return Zone.DOWN
        if y < config.ZONE_UP_ENTER:
            return Zone.UP
        return Zone.NEUTRAL
