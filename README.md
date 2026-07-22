# HHcontrol

Scroll con la mirada para leer manhwa/webtoons sin manos. Webcam normal, todo local, cero coste.

## Por qué esta arquitectura

El gaze tracking con webcam tiene 2-4° de error real (~150-300px). Perseguir el punto exacto de mirada es un error de diseño: aquí el problema se reduce a **clasificar 3 zonas verticales** con fijación (dwell) e histéresis, que sí es robusto.

Pipeline: MediaPipe Face Mesh (`refine_landmarks`) → head pose (solvePnP) separado del offset del iris → **calibración 9 puntos por usuario** → Ridge polinómica → filtro **One-Euro** → zonas con dwell 450ms.

Guardas: parpadeo (EAR) congela la estimación; si la cabeza se desvía >12° de la posición de calibración, se pausa (la regresión ya no es válida y hay que recalibrar).

## Instalación

```bash
pip install -r requirements.txt
```

Linux: `pyautogui` necesita `scrot`/`python3-xlib` según distro. Windows: funciona directo.

## Uso

```bash
python -m hhcontrol.main calibrate      # 9 puntos, ~30 segundos. Cabeza quieta.
python -m hhcontrol.main run --preview  # primera vez, para ver qué detecta
python -m hhcontrol.main run            # modo normal, sin ventana
```

Mira al **tercio inferior** de la pantalla y mantén la vista → baja. Tercio superior → sube. Centro → lectura, no pasa nada.

Con `--preview`: `p` pausa, `ESC` sale.

## Tuning (`hhcontrol/config.py`)

- Scrollea solo / fantasma → sube `DWELL_S` (0.6) o `ZONE_DOWN_ENTER` (0.80)
- Tarda mucho en reaccionar → baja `DWELL_S` (0.35)
- Scroll a trompicones → ajusta `SCROLL_AMOUNT` / `SCROLL_INTERVAL_S`
- Punto de mirada tembloroso → baja `ONE_EURO_MIN_CUTOFF` (0.5)
- Se pausa por cabeza a cada rato → sube `HEAD_POSE_MAX_DEV_DEG` (18) o recalibra en tu postura real de lectura

**Clave**: calibra en la MISMA postura en la que lees. Misma silla, misma distancia, misma luz.

## Roadmap

- [ ] Scroll suave proporcional (cuanto más abajo miras, más rápido) en vez de ticks
- [ ] Recalibración implícita multi-postura (estilo NeuGaze: head box como feature)
- [ ] L2CS-Net como estimador de ángulos (más robusto a movimiento de cabeza, GPU)
- [ ] Gesto de guiño largo = pasar capítulo
- [ ] Modo lectura horizontal (manga tradicional, zonas izquierda/derecha)
