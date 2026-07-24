"""Extracción de señales de mirada desde MediaPipe Face Landmarker (Tasks API).

Por qué Tasks API y no `mp.solutions`: a partir de mediapipe 0.10.33 el módulo
`mp.solutions` ha desaparecido del paquete. Solo quedan `Image`, `ImageFormat`
y `tasks`. Cualquier código basado en `mp.solutions.face_mesh` está roto con
versiones actuales.

Tres señales independientes, fusionadas más arriba:

1. **Geometría del iris** — desplazamiento del centro del iris respecto a la
   línea que une las comisuras del ojo. Mejoras sobre la implementación
   ingenua (offset en Y crudo / anchura en X):
     - se proyecta sobre la NORMAL al eje de las comisuras → invariante a la
       inclinación de cabeza (roll). Con la cabeza ladeada, el offset en Y
       crudo mezcla componentes horizontales y da señal falsa.
     - se normaliza por la distancia euclídea entre comisuras, no por su
       diferencia en X, que se acorta con el giro de cabeza (yaw) e infla
       artificialmente la señal.
     - el centro del iris se promedia con su anillo (5 puntos) en vez de usar
       un único landmark, reduciendo ruido.

2. **Blendshapes de mirada** — `eyeLookDown*` menos `eyeLookUp*`. El modelo ya
   normaliza la pose de cabeza, así que es la señal robusta cuando te mueves.

3. **Pose de cabeza** — de `facial_transformation_matrixes`, usada solo como
   guarda (si te has movido mucho respecto a la calibración, la fusión ya no
   es fiable y se suspende el scroll en vez de scrollear mal).

El parpadeo se detecta con los blendshapes `eyeBlink*`, con vuelta atrás a EAR
geométrico si los blendshapes no están disponibles.
"""
from __future__ import annotations

import math
import os
import sys
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .config import MODEL_NAME, MODEL_URL, Config

# --- índices del face mesh de 478 puntos (refine_landmarks / Tasks API) ------
# Cada iris se empareja con las comisuras de SU ojo.
EYE_A = {  # un ojo
    "iris": (468, 469, 470, 471, 472),
    "corners": (33, 133),
    "lids": (159, 145),
}
EYE_B = {  # el otro
    "iris": (473, 474, 475, 476, 477),
    "corners": (362, 263),
    "lids": (386, 374),
}

BS_LOOK_DOWN = ("eyeLookDownLeft", "eyeLookDownRight")
BS_LOOK_UP = ("eyeLookUpLeft", "eyeLookUpRight")
BS_BLINK = ("eyeBlinkLeft", "eyeBlinkRight")


@dataclass
class GazeSignals:
    """Señales crudas de un frame. `None` = no disponible."""

    face_found: bool = False
    iris_raw: float | None = None      # + = mirando abajo
    bs_raw: float | None = None        # + = mirando abajo
    blink: float = 0.0                 # 0..1
    is_blinking: bool = False
    pitch: float = 0.0                 # grados, relativos (ver docstring)
    yaw: float = 0.0
    roll: float = 0.0
    landmarks: np.ndarray | None = field(default=None, repr=False)


# --- geometría ---------------------------------------------------------------

def _iris_offset(pts: np.ndarray, eye: dict) -> float | None:
    """Offset del iris sobre la normal al eje de comisuras, normalizado.

    Invariante a roll y a escala. Positivo = iris por debajo de la línea de
    comisuras = mirando hacia abajo.
    """
    c0 = pts[eye["corners"][0]]
    c1 = pts[eye["corners"][1]]
    axis = c1 - c0
    span = float(np.linalg.norm(axis))
    if span < 1e-6:
        return None
    unit = axis / span
    # normal 2D; se orienta hacia "abajo" en coordenadas de imagen (y crece)
    normal = np.array([-unit[1], unit[0]])
    if normal[1] < 0:
        normal = -normal
    iris = pts[list(eye["iris"])].mean(axis=0)
    mid = (c0 + c1) * 0.5
    return float(np.dot(iris - mid, normal) / span)


def _ear(pts: np.ndarray, eye: dict) -> float | None:
    """Eye aspect ratio geométrico (fallback de parpadeo)."""
    c0, c1 = pts[eye["corners"][0]], pts[eye["corners"][1]]
    span = float(np.linalg.norm(c1 - c0))
    if span < 1e-6:
        return None
    lid = float(np.linalg.norm(pts[eye["lids"][0]] - pts[eye["lids"][1]]))
    return lid / span


def _euler_from_matrix(mat: np.ndarray) -> tuple[float, float, float]:
    """Ángulos (pitch, yaw, roll) en grados desde la matriz 4x4 de MediaPipe.

    La matriz incluye escala, así que se normalizan las columnas antes de
    extraer los ángulos. Se usan como medidas RELATIVAS (desviación respecto a
    la pose de calibración), por lo que la convención exacta no es crítica.
    """
    if mat is None or np.asarray(mat).shape != (4, 4):
        return 0.0, 0.0, 0.0
    rot = np.asarray(mat, dtype=np.float64)[:3, :3].copy()
    for col in range(3):
        norm = np.linalg.norm(rot[:, col])
        if norm > 1e-9:
            rot[:, col] /= norm
    sy = math.hypot(rot[0, 0], rot[1, 0])
    if sy > 1e-6:
        roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
        pitch = math.degrees(math.atan2(-rot[2, 0], sy))
        yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    else:
        roll = math.degrees(math.atan2(-rot[1, 2], rot[1, 1]))
        pitch = math.degrees(math.atan2(-rot[2, 0], sy))
        yaw = 0.0
    return pitch, yaw, roll


# --- modelo ------------------------------------------------------------------

def _resource_path(rel: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


def ensure_model() -> str:
    """Devuelve la ruta al modelo: empaquetado → cacheado → descargado."""
    bundled = _resource_path(MODEL_NAME)
    if os.path.exists(bundled):
        return bundled
    cached = os.path.join(Config.data_dir(), MODEL_NAME)
    if os.path.exists(cached):
        return cached
    try:
        urllib.request.urlretrieve(MODEL_URL, cached)
    except Exception as exc:  # red caída, proxy, etc.
        raise RuntimeError(
            f"No se pudo descargar el modelo de MediaPipe ({exc}). "
            f"Descarga {MODEL_URL} manualmente y guárdalo en {cached}"
        ) from exc
    return cached


# --- tracker -----------------------------------------------------------------

class FaceTracker:
    """Envoltorio fino sobre FaceLandmarker en modo VIDEO."""

    def __init__(self, use_blendshapes: bool = True):
        import mediapipe as mp  # import perezoso: arranque más rápido

        self._mp = mp
        self.use_blendshapes = use_blendshapes
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=use_blendshapes,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._bs_warned = False

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def process(self, rgb: np.ndarray, timestamp_ms: int) -> GazeSignals:
        mp = self._mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        if not result.face_landmarks:
            return GazeSignals(face_found=False)

        lm = result.face_landmarks[0]
        pts = np.array([[p.x, p.y] for p in lm], dtype=np.float64)
        sig = GazeSignals(face_found=True, landmarks=pts)

        # 1. geometría del iris (media de los dos ojos)
        offsets = [_iris_offset(pts, eye) for eye in (EYE_A, EYE_B)]
        valid = [o for o in offsets if o is not None]
        sig.iris_raw = float(np.mean(valid)) if valid else None

        # 3. pose de cabeza
        if result.facial_transformation_matrixes:
            sig.pitch, sig.yaw, sig.roll = _euler_from_matrix(
                result.facial_transformation_matrixes[0]
            )

        # 2. blendshapes: mirada vertical + parpadeo
        scores = {}
        if result.face_blendshapes:
            scores = {c.category_name: c.score for c in result.face_blendshapes[0]}

        if scores:
            down = [scores[k] for k in BS_LOOK_DOWN if k in scores]
            up = [scores[k] for k in BS_LOOK_UP if k in scores]
            if down and up:
                sig.bs_raw = float(np.mean(down) - np.mean(up))
            blinks = [scores[k] for k in BS_BLINK if k in scores]
            if blinks:
                sig.blink = float(np.mean(blinks))
        elif self.use_blendshapes and not self._bs_warned:
            self._bs_warned = True  # el modelo no trae blendshapes: solo iris

        if not scores or sig.blink == 0.0:
            # fallback geométrico de parpadeo
            ears = [_ear(pts, eye) for eye in (EYE_A, EYE_B)]
            ears = [e for e in ears if e is not None]
            if ears:
                ear = float(np.mean(ears))
                # EAR ~0.30 abierto, ~0.10 cerrado → a escala 0..1 de "parpadeo"
                sig.blink = float(np.clip((0.26 - ear) / 0.16, 0.0, 1.0))

        return sig
