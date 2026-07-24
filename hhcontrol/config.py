"""Configuración persistente por usuario, con recarga en caliente.

Todos los valores son ajustables desde el JSON sin reiniciar la app:
  Windows: %APPDATA%\\HHcontrol\\config.json
  macOS:   ~/Library/Application Support/HHcontrol/config.json
  Linux:   ~/.config/HHcontrol/config.json
"""
from __future__ import annotations

import json
import os
import sys
import threading

APP_NAME = "HHcontrol"
MODEL_NAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

DEFAULTS = {
    # --- cámara ---
    "camera_index": 0,
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps_cap": 30,        # limita CPU; 30 sobra para scroll de lectura

    # --- fusión de señales ---
    # La desviación normalizada se calcula por separado con la geometría del iris
    # y con los blendshapes de mirada, y se fusionan. 1.0 = borde de pantalla.
    "weight_iris": 0.6,
    "weight_blendshape": 0.4,

    # --- zonas (en unidades normalizadas: 1.0 = borde de pantalla calibrado) ---
    "zone_down": 0.34,           # banda muerta hacia abajo
    "zone_up": 0.46,             # asimétrica: subir cuesta más (menos falsos)
    "away_limit": 1.9,           # más allá de esto = mirando fuera de la pantalla

    # --- velocidad (clicks de rueda por segundo, independiente de los FPS) ---
    "speed_min": 6.0,
    "speed_max": 190.0,
    "speed_gamma": 1.7,          # >1 = control fino cerca del umbral

    # --- dinámica ---
    "activation_ms": 170,        # fijación mínima: descarta sacadas
    "ramp_ms": 220,              # arranque suave hasta la velocidad objetivo
    "glide_ms": 260,             # inercia al volver al centro (0 = desactivado)
    "ema_alpha": 0.55,           # suavizado al alejarse del centro
    "ema_alpha_brake": 0.92,     # suavizado al volver: frena rápido

    # --- guardas ---
    "blink_threshold": 0.5,      # score de blendshape de parpadeo
    "blink_recovery_ms": 120,    # bloqueo tras un parpadeo (el iris "salta")
    "face_lost_ms": 350,         # sin cara durante esto = parar
    "head_pitch_guard_deg": 14.0,  # cabeza fuera de la pose de calibración
    "head_yaw_guard_deg": 20.0,

    # --- calibración (rellenada por el asistente) ---
    "calib_phase_ms": 1400,
    "calib": None,

    # --- varios ---
    "invert": False,
    "emit_hz": 120,              # frecuencia del hilo emisor de scroll
    "max_clicks_per_emit": 6,    # tope anti-salto
}


class Config:
    """Dict-like con recarga automática si el fichero cambia en disco."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data = dict(DEFAULTS)
        self._mtime = 0.0
        self.load()

    # -- rutas ---------------------------------------------------------------
    @staticmethod
    def data_dir() -> str:
        if sys.platform.startswith("win"):
            base = os.environ.get("APPDATA", os.path.expanduser("~"))
        elif sys.platform == "darwin":
            base = os.path.expanduser("~/Library/Application Support")
        else:
            base = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
        path = os.path.join(base, APP_NAME)
        os.makedirs(path, exist_ok=True)
        return path

    @classmethod
    def path(cls) -> str:
        return os.path.join(cls.data_dir(), "config.json")

    # -- acceso --------------------------------------------------------------
    def __getitem__(self, key):
        with self._lock:
            return self._data[key]

    def __setitem__(self, key, value):
        with self._lock:
            self._data[key] = value

    def get(self, key, default=None):
        with self._lock:
            return self._data.get(key, default)

    def as_dict(self) -> dict:
        with self._lock:
            return dict(self._data)

    # -- persistencia --------------------------------------------------------
    def load(self) -> None:
        try:
            with open(self.path(), "r", encoding="utf-8") as fh:
                disk = json.load(fh)
            if isinstance(disk, dict):
                with self._lock:
                    merged = dict(DEFAULTS)
                    merged.update(disk)
                    self._data = merged
            self._mtime = os.path.getmtime(self.path())
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass

    def save(self) -> None:
        try:
            with open(self.path(), "w", encoding="utf-8") as fh:
                json.dump(self.as_dict(), fh, indent=2, ensure_ascii=False)
            self._mtime = os.path.getmtime(self.path())
        except OSError:
            pass

    def reload_if_changed(self) -> bool:
        """Recarga si el JSON cambió en disco. Permite tunear en caliente."""
        try:
            mtime = os.path.getmtime(self.path())
        except OSError:
            return False
        if mtime > self._mtime:
            calib = self.get("calib")
            self.load()
            if self.get("calib") is None and calib is not None:
                self["calib"] = calib  # no perder la calibración por un edit manual
            return True
        return False
