"""Aplicación: hilo de visión + bandeja del sistema.

Reparte el trabajo en tres hilos con responsabilidades limpias:
  - visión (aquí): cámara → señales → desviación → velocidad objetivo
  - emisión (`emitter.py`): velocidad → clicks de rueda, a ritmo fijo
  - interfaz (`pystray`, hilo principal): menú, notificaciones

El scroll va a la ventana que esté BAJO EL PUNTERO del ratón, igual que la rueda
física. Es lo que permite funcionar en cualquier app (navegador, visor de PDF,
lector de manhwa) sin escribir una extensión por plataforma.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time

import cv2
import numpy as np

from .calibrate import Calibration, CalibrationSession
from .config import DEFAULTS, Config
from .controller import ScrollController, State
from .emitter import ScrollEmitter
from .signals import FaceTracker

APP_TITLE = "HHcontrol"


class TrackerThread(threading.Thread):
    def __init__(self, cfg: Config, emitter: ScrollEmitter, notify, preview=False):
        super().__init__(daemon=True, name="hhcontrol-vision")
        self.cfg = cfg
        self.emitter = emitter
        self.notify = notify
        self.controller = ScrollController(cfg)
        self.calibration = Calibration.from_dict(cfg.get("calib"))
        self.show_preview = preview

        self._stop = threading.Event()
        self._session: CalibrationSession | None = None
        self._pending_calib: str | None = None
        self._t0 = time.perf_counter()
        self._last_ts = -1
        self._last_hold: str | None = None
        self._last_reload_check = 0.0
        self.fps = 0.0

    # -- API pública ---------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    def request_calibration(self, mode: str = "full") -> None:
        self._pending_calib = mode

    @property
    def is_paused(self) -> bool:
        return self.controller.paused

    def toggle_pause(self) -> bool:
        paused = self.controller.toggle_pause()
        if paused:
            self.emitter.set_velocity(0.0)
        return paused

    def status(self) -> str:
        if self.controller.paused:
            return "en pausa"
        if self._session is not None:
            return "calibrando"
        if self.controller.hold_reason:
            return self.controller.hold_reason
        return self.controller.state.value

    # -- interno -------------------------------------------------------------
    def _next_ts(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def _open_camera(self):
        idx = int(self.cfg.get("camera_index", 0))
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, 0] if sys.platform.startswith("win") else [0]
        for backend in backends:
            cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.get("camera_width", 640)))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.get("camera_height", 480)))
                return cap
            cap.release()
        return None

    def run(self) -> None:
        try:
            tracker = FaceTracker(use_blendshapes=True)
        except RuntimeError as exc:
            self.notify(str(exc))
            return

        cap = None
        if self.calibration is None:
            self._pending_calib = "full"  # primer arranque

        try:
            while not self._stop.is_set():
                self._maybe_reload_config()

                if self.controller.paused:
                    if cap is not None:
                        cap.release()
                        cap = None
                        self._close_preview()
                    self.emitter.set_velocity(0.0)
                    time.sleep(0.1)
                    continue

                if cap is None:
                    cap = self._open_camera()
                    if cap is None:
                        self.notify("No se pudo abrir la webcam. ¿La usa otra app?")
                        self.controller.paused = True
                        continue

                frame_start = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sig = tracker.process(rgb, self._next_ts())

                blinking = sig.blink >= self.cfg.get("blink_threshold", 0.5)

                if self._pending_calib is not None:
                    self._start_session(self._pending_calib)
                    self._pending_calib = None

                if self._session is not None:
                    self._run_calibration_frame(sig, blinking)
                else:
                    self._run_scroll_frame(sig)

                self._draw_preview(frame, sig)
                self._throttle(frame_start)
        finally:
            if cap is not None:
                cap.release()
            tracker.close()
            self._close_preview()
            self.emitter.set_velocity(0.0)

    def _maybe_reload_config(self) -> None:
        now = time.monotonic()
        if now - self._last_reload_check < 1.0:
            return
        self._last_reload_check = now
        if self.cfg.reload_if_changed():
            self.calibration = Calibration.from_dict(self.cfg.get("calib")) or self.calibration
            self.notify("Configuración recargada")

    def _throttle(self, frame_start: float) -> None:
        cap_fps = int(self.cfg.get("camera_fps_cap", 30))
        elapsed = time.monotonic() - frame_start
        if elapsed > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / elapsed) if self.fps else 1.0 / elapsed
        if cap_fps > 0:
            remaining = (1.0 / cap_fps) - elapsed
            if remaining > 0:
                time.sleep(remaining)

    # -- calibración ---------------------------------------------------------
    def _start_session(self, mode: str) -> None:
        self.emitter.set_velocity(0.0)
        self.controller.reset()
        self._session = CalibrationSession(
            mode=mode,
            previous=self.calibration,
            phase_ms=int(self.cfg.get("calib_phase_ms", 1400)),
        )

    def _run_calibration_frame(self, sig, blinking: bool) -> None:
        session = self._session
        assert session is not None
        message = session.feed(sig, blinking)
        if message:
            self.notify(message)
        if not session.done:
            return

        self._session = None
        if session.result is None:
            self.notify(f"Calibración fallida: {session.failed_reason}")
            return
        self.calibration = session.result
        self.cfg["calib"] = session.result.to_dict()
        self.cfg.save()
        detail = []
        if not session.result.iris_ok:
            detail.append("iris descartado")
        if not session.result.bs_ok:
            detail.append("blendshapes descartados")
        suffix = f" ({', '.join(detail)})" if detail else ""
        self.notify(f"Calibración lista{suffix}. Ya puedes leer.")

    # -- scroll --------------------------------------------------------------
    def _run_scroll_frame(self, sig) -> None:
        cal = self.calibration
        if cal is None:
            return
        deviation = cal.normalize(
            sig,
            w_iris=float(self.cfg.get("weight_iris", 0.6)),
            w_bs=float(self.cfg.get("weight_blendshape", 0.4)),
        ) if sig.face_found else None

        head_dev = cal.head_deviation(sig) if sig.face_found else (0.0, 0.0)
        velocity = self.controller.update(deviation, sig.blink, head_dev)
        self.emitter.set_velocity(velocity)

        reason = self.controller.hold_reason
        if reason and reason != self._last_hold and reason == "cabeza fuera de calibración":
            self.notify("Te has movido: recalibra rápido desde el icono de la bandeja")
        self._last_hold = reason

    # -- preview -------------------------------------------------------------
    def _draw_preview(self, frame, sig) -> None:
        if not self.show_preview:
            return
        try:
            h, w = frame.shape[:2]
            dev = self.controller.deviation
            zone_d = float(self.cfg.get("zone_down", 0.34))
            zone_u = float(self.cfg.get("zone_up", 0.46))

            # barra vertical: desviación normalizada, con zonas marcadas
            bar_x, top, bottom = w - 40, 40, h - 40
            mid = (top + bottom) // 2
            half = (bottom - top) // 2
            cv2.line(frame, (bar_x, top), (bar_x, bottom), (90, 90, 90), 2)
            cv2.line(frame, (bar_x - 12, mid + int(zone_d * half)),
                     (bar_x + 12, mid + int(zone_d * half)), (80, 220, 80), 2)
            cv2.line(frame, (bar_x - 12, mid - int(zone_u * half)),
                     (bar_x + 12, mid - int(zone_u * half)), (80, 160, 240), 2)
            y = mid + int(np.clip(dev, -1.5, 1.5) * half)
            cv2.circle(frame, (bar_x, int(y)), 7, (0, 200, 255), -1)

            if sig.landmarks is not None:
                for idx in (468, 473):
                    px = int(sig.landmarks[idx][0] * w), int(sig.landmarks[idx][1] * h)
                    cv2.circle(frame, px, 3, (0, 255, 255), -1)

            lines = [
                f"estado: {self.status()}",
                f"dev={dev:+.2f}  vel={self.controller.velocity:+.0f} cps",
                f"blink={sig.blink:.2f}  fps={self.fps:.0f}",
            ]
            for i, text in enumerate(lines):
                cv2.putText(frame, text, (12, 26 + i * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

            cv2.imshow("HHcontrol - preview", frame)
            cv2.waitKey(1)
        except cv2.error:
            self.show_preview = False  # sin GUI disponible en este hilo/plataforma

    def _close_preview(self) -> None:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


# --- bandeja del sistema -----------------------------------------------------

def _make_icon(active: bool):
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = (0, 200, 120, 255) if active else (130, 130, 130, 255)
    draw.ellipse([5, 17, 59, 47], outline=color, width=4)
    draw.ellipse([26, 25, 39, 38], fill=color)
    return img


def run_tray(cfg: Config, preview: bool) -> None:
    import pystray

    icon = pystray.Icon(APP_TITLE, _make_icon(True), APP_TITLE)

    def notify(message: str) -> None:
        try:
            icon.notify(message, APP_TITLE)
        except Exception:
            print(f"[{APP_TITLE}] {message}")

    emitter = ScrollEmitter(cfg)
    vision = TrackerThread(cfg, emitter, notify, preview=preview)

    def refresh(*_):
        active = not vision.is_paused
        icon.icon = _make_icon(active)
        icon.title = f"{APP_TITLE} — {vision.status()}"

    icon.menu = pystray.Menu(
        pystray.MenuItem(
            lambda _: "Reanudar" if vision.is_paused else "Pausar",
            lambda *_: (vision.toggle_pause(), refresh()),
        ),
        pystray.MenuItem("Recalibrar rápido (1,5 s)",
                         lambda *_: vision.request_calibration("quick")),
        pystray.MenuItem("Calibración completa (5 s)",
                         lambda *_: vision.request_calibration("full")),
        pystray.MenuItem("Ver cámara",
                         lambda *_: setattr(vision, "show_preview", not vision.show_preview),
                         checked=lambda _: vision.show_preview),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Salir", lambda *_: (vision.stop(), emitter.stop(), icon.stop())),
    )

    emitter.start()
    vision.start()
    icon.run()


def run_headless(cfg: Config, preview: bool) -> None:
    """Sin bandeja: útil para depurar, para Linux mínimo o por SSH con X11."""
    def notify(message: str) -> None:
        print(f"[{APP_TITLE}] {message}")

    emitter = ScrollEmitter(cfg)
    vision = TrackerThread(cfg, emitter, notify, preview=preview)
    emitter.start()
    vision.start()
    print(f"{APP_TITLE} activo. Ctrl+C para salir.")
    try:
        while vision.is_alive():
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        vision.stop()
        emitter.stop()
        vision.join(timeout=2)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="hhcontrol", description="Scroll con la mirada usando solo la webcam")
    parser.add_argument("--no-tray", action="store_true",
                        help="ejecutar sin icono de bandeja (modo consola)")
    parser.add_argument("--preview", action="store_true",
                        help="abrir la ventana de cámara al arrancar")
    parser.add_argument("--calibrate", action="store_true",
                        help="forzar calibración completa al arrancar")
    parser.add_argument("--reset-config", action="store_true",
                        help="borrar la configuración y la calibración guardadas")
    args = parser.parse_args(argv)

    cfg = Config()
    if args.reset_config:
        cfg["calib"] = None
        for key, value in DEFAULTS.items():
            cfg[key] = value
        cfg.save()
        print(f"Configuración reiniciada: {Config.path()}")
        return 0
    if args.calibrate:
        cfg["calib"] = None

    if args.no_tray:
        run_headless(cfg, args.preview)
    else:
        try:
            run_tray(cfg, args.preview)
        except ImportError:
            print("pystray no disponible; arrancando en modo consola.")
            run_headless(cfg, args.preview)
    return 0
