"""Calibración 9 puntos a pantalla completa + regresión Ridge polinómica.

Guarda: pipeline sklearn + head pose medio de la calibración (para invalidar
la predicción si mueves demasiado la cabeza en runtime).
"""
import time

import cv2
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import config
from .tracker import GazeTracker

WIN = "HHcontrol - Calibracion"


def _grid_points():
    gx, gy = config.GRID
    m = config.MARGIN
    xs = np.linspace(m, 1 - m, gx)
    ys = np.linspace(m, 1 - m, gy)
    return [(x, y) for y in ys for x in xs]


def run_calibration(cam_index=None):
    cam_index = config.CAM_INDEX if cam_index is None else cam_index
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {cam_index}")

    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    # Resolución de pantalla real vía el tamaño del canvas fullscreen
    _, _, sw, sh = cv2.getWindowImageRect(WIN)
    if sw <= 0 or sh <= 0:
        sw, sh = 1920, 1080

    tracker = GazeTracker()
    X, Y = [], []
    head_poses = []

    try:
        for i, (tx, ty) in enumerate(_grid_points()):
            px, py = int(tx * sw), int(ty * sh)

            # Fase settle: muestra el punto, no captura
            t0 = time.monotonic()
            while time.monotonic() - t0 < config.SETTLE_S:
                _draw_target(sw, sh, px, py, f"Punto {i+1}/9 - mira el circulo", pulse=True)
                if cv2.waitKey(1) & 0xFF == 27:
                    raise KeyboardInterrupt

            # Fase captura
            captured = 0
            while captured < config.CAPTURE_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                data = tracker.process(frame)
                _draw_target(sw, sh, px, py, f"Capturando... {captured}/{config.CAPTURE_FRAMES}")
                if cv2.waitKey(1) & 0xFF == 27:
                    raise KeyboardInterrupt
                if data is None or data["ear"] < config.EAR_BLINK_THRESHOLD:
                    continue  # sin cara o parpadeo: descartar
                X.append(data["features"])
                Y.append([tx, ty])
                head_poses.append(data["head_pose"])
                captured += 1
    except KeyboardInterrupt:
        print("Calibración cancelada.")
        return False
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    X = np.array(X)
    Y = np.array(Y)
    model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=config.POLY_DEGREE, include_bias=False),
        Ridge(alpha=config.RIDGE_ALPHA),
    )
    model.fit(X, Y)

    # Error de entrenamiento (orientativo; el real será peor)
    pred = model.predict(X)
    err = np.linalg.norm(pred - Y, axis=1).mean()
    print(f"Calibrado con {len(X)} muestras. Error medio (train): {err:.3f} pantalla-norm")

    joblib.dump({
        "model": model,
        "head_pose_mean": np.array(head_poses).mean(axis=0),
    }, config.MODEL_PATH)
    print(f"Modelo guardado en {config.MODEL_PATH}")
    return True


def _draw_target(sw, sh, px, py, text, pulse=False):
    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    r = 18 + (int(time.monotonic() * 20) % 8 if pulse else 0)
    cv2.circle(canvas, (px, py), r, (0, 200, 255), 2)
    cv2.circle(canvas, (px, py), 4, (0, 200, 255), -1)
    cv2.putText(canvas, text, (30, sh - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
    cv2.imshow(WIN, canvas)


def load_model():
    data = joblib.load(config.MODEL_PATH)
    return data["model"], data["head_pose_mean"]
