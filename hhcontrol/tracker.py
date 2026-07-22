"""Extracción de features de mirada con MediaPipe Face Mesh (refine_landmarks).

Salida por frame: vector de features que separa cabeza (solvePnP) de ojos
(offset del iris relativo a la caja del ojo). El iris NO es la mirada:
la regresión calibrada por usuario (calibration.py) hace el mapeo a pantalla.
"""
import math

import cv2
import numpy as np
import mediapipe as mp

from . import config

# Landmarks (índices del face mesh de 478 puntos con refine_landmarks=True)
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_EYE_CORNERS = (33, 133)    # exterior, interior
LEFT_EYE_CORNERS = (362, 263)    # interior, exterior
RIGHT_EYE_VERT = (159, 145)      # párpado sup, inf
LEFT_EYE_VERT = (386, 374)

# Puntos 3D canónicos aproximados (mm) para solvePnP
PNP_IDS = [1, 152, 33, 263, 61, 291]  # nariz, mentón, ojo dcho ext, ojo izq ext, boca dcha, boca izq
PNP_3D = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -63.6, -12.5],
    [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0],
    [-28.9, -28.9, -24.1],
    [28.9, -28.9, -24.1],
], dtype=np.float64)


class GazeTracker:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self):
        self.mesh.close()

    # ------------------------------------------------------------------
    def process(self, frame_bgr):
        """Devuelve dict con features o None si no hay cara."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float64)

        yaw, pitch, roll = self._head_pose(pts, w, h)
        r_dx, r_dy = self._iris_offset(pts, RIGHT_IRIS, RIGHT_EYE_CORNERS)
        l_dx, l_dy = self._iris_offset(pts, LEFT_IRIS, LEFT_EYE_CORNERS)
        ear = self._ear(pts)

        # Posición/escala de la cara en el frame (proxy de traslación y distancia)
        face_cx = float(np.mean(pts[:, 0])) / w
        face_cy = float(np.mean(pts[:, 1])) / h
        face_scale = float(
            np.linalg.norm(pts[RIGHT_EYE_CORNERS[0]] - pts[LEFT_EYE_CORNERS[1]])
        ) / w

        features = np.array([
            yaw, pitch, roll,
            r_dx, r_dy, l_dx, l_dy,
            face_cx, face_cy, face_scale,
        ], dtype=np.float64)

        return {
            "features": features,
            "ear": ear,
            "head_pose": (yaw, pitch, roll),
            "landmarks": pts,
        }

    # ------------------------------------------------------------------
    def _head_pose(self, pts, w, h):
        img_pts = np.array([pts[i] for i in PNP_IDS], dtype=np.float64)
        focal = w
        cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1))
        ok, rvec, _ = cv2.solvePnP(PNP_3D, img_pts, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return 0.0, 0.0, 0.0
        rot, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
        pitch = math.degrees(math.atan2(-rot[2, 0], sy))
        yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
        return yaw, pitch, roll

    @staticmethod
    def _iris_offset(pts, iris_ids, corner_ids):
        """Centro del iris normalizado dentro de la caja del ojo → (dx, dy) en [-1,1] aprox."""
        iris = pts[iris_ids].mean(axis=0)
        c0, c1 = pts[corner_ids[0]], pts[corner_ids[1]]
        eye_center = (c0 + c1) / 2.0
        eye_width = np.linalg.norm(c1 - c0)
        if eye_width < 1e-6:
            return 0.0, 0.0
        dx = (iris[0] - eye_center[0]) / eye_width
        dy = (iris[1] - eye_center[1]) / eye_width
        return float(dx), float(dy)

    @staticmethod
    def _ear(pts):
        """Eye aspect ratio medio (simplificado). Bajo = ojos cerrados."""
        def one(vert, corners):
            v = np.linalg.norm(pts[vert[0]] - pts[vert[1]])
            hlen = np.linalg.norm(pts[corners[0]] - pts[corners[1]])
            return v / hlen if hlen > 1e-6 else 0.0
        return (one(RIGHT_EYE_VERT, RIGHT_EYE_CORNERS) + one(LEFT_EYE_VERT, LEFT_EYE_CORNERS)) / 2.0
