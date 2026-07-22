"""HHcontrol — lee manhwa (o lo que sea) scrolleando con la mirada.

Uso:
    python -m hhcontrol.main calibrate          # primero, siempre
    python -m hhcontrol.main run                # runtime sin ventana
    python -m hhcontrol.main run --preview      # runtime con debug visual

Teclas en runtime (con --preview): p = pausa, ESC = salir.
Sin preview: Ctrl+C para salir.
"""
import argparse
import sys
import time

import cv2
import numpy as np

from . import config
from .calibration import run_calibration, load_model
from .controller import ScrollController
from .filters import OneEuro2D
from .tracker import GazeTracker


def run(preview=False):
    try:
        model, head_ref = load_model()
    except FileNotFoundError:
        print("No hay calibración. Ejecuta primero: python -m hhcontrol.main calibrate")
        sys.exit(1)

    cap = cv2.VideoCapture(config.CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {config.CAM_INDEX}")
        sys.exit(1)

    tracker = GazeTracker()
    smooth = OneEuro2D(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA, config.ONE_EURO_D_CUTOFF)
    ctrl = ScrollController()

    last_face = time.monotonic()
    gaze = (0.5, 0.5)
    status = "ok"

    print("HHcontrol activo. Mira al tercio inferior para bajar, superior para subir.")
    print("Ctrl+C para salir." + (" p=pausa, ESC=salir en la ventana." if preview else ""))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            data = tracker.process(frame)
            now = time.monotonic()

            if data is None:
                status = "sin cara"
                if now - last_face > config.LOST_FACE_TIMEOUT_S:
                    pass  # simplemente no actuamos
            else:
                last_face = now
                if data["ear"] < config.EAR_BLINK_THRESHOLD:
                    status = "parpadeo"  # congela: no actualizamos gaze ni actuamos
                else:
                    dev = np.abs(np.array(data["head_pose"]) - head_ref)
                    if dev.max() > config.HEAD_POSE_MAX_DEV_DEG:
                        status = "cabeza fuera de calibracion"
                    else:
                        status = "ok"
                        raw = model.predict(data["features"].reshape(1, -1))[0]
                        gx, gy = smooth(float(raw[0]), float(raw[1]), now)
                        gaze = (min(max(gx, 0.0), 1.0), min(max(gy, 0.0), 1.0))
                        action = ctrl.update(gaze[1], now)
                        if action:
                            print(f"[{action}] gaze_y={gaze[1]:.2f}")

            if preview:
                _draw_preview(frame, gaze, status, ctrl)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == ord("p"):
                    print("PAUSA" if ctrl.toggle_pause() else "REANUDADO")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        print("HHcontrol detenido.")


def _draw_preview(frame, gaze, status, ctrl):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (int(w * config.PREVIEW_SCALE), int(h * config.PREVIEW_SCALE)))
    sh, sw = small.shape[:2]
    # Zonas
    cv2.line(small, (0, int(config.ZONE_UP_ENTER * sh)), (sw, int(config.ZONE_UP_ENTER * sh)), (80, 80, 255), 1)
    cv2.line(small, (0, int(config.ZONE_DOWN_ENTER * sh)), (sw, int(config.ZONE_DOWN_ENTER * sh)), (80, 255, 80), 1)
    # Punto de mirada (proyectado en el preview)
    cv2.circle(small, (int(gaze[0] * sw), int(gaze[1] * sh)), 8, (0, 200, 255), -1)
    label = f"{status} | zona: {ctrl.zone.name}" + (" | PAUSA" if ctrl.paused else "")
    cv2.putText(small, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("HHcontrol preview", small)


def main():
    ap = argparse.ArgumentParser(description="HHcontrol - scroll con la mirada")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate", help="Calibración de 9 puntos (obligatoria antes de run)")
    runp = sub.add_parser("run", help="Ejecutar el control por mirada")
    runp.add_argument("--preview", action="store_true", help="Ventana de debug")
    args = ap.parse_args()

    if args.cmd == "calibrate":
        run_calibration()
    else:
        run(preview=args.preview)


if __name__ == "__main__":
    main()
