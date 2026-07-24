# HHcontrol

**Scroll con la mirada, solo con la webcam.** Vive en la bandeja del sistema y
funciona en cualquier app que se pueda scrollear: navegador, visor de PDF, lector
de manhwa, VS Code. Todo el procesado es local; la imagen de la cámara no sale de
tu máquina.

Adaptación y reescritura de [Eye Scroll](https://github.com/1Kyryll/Eye-Tracking-Page-Scrolling)
(MIT, © 2026 Kyrylo Pavlenko). Los cambios están detallados en
[docs/MEJORAS.md](docs/MEJORAS.md) y la atribución en [NOTICE](NOTICE).

## Instalación

```bash
pip install -r requirements.txt
python -m hhcontrol
```

En el primer arranque descarga el modelo de MediaPipe (~3 MB) y lanza la
calibración.

## Uso

1. **Pon el puntero del ratón** sobre lo que quieras scrollear. El scroll va a la
   ventana bajo el puntero, igual que la rueda física — no hace falta hacer clic.
2. **Mira abajo** para bajar, **arriba** para subir, **al centro** para leer
   tranquilo.

Clic derecho en el icono de la bandeja: pausar, recalibrar rápido, calibración
completa, ver cámara, salir.

```bash
python -m hhcontrol --preview        # con ventana de diagnóstico
python -m hhcontrol --no-tray        # modo consola (Linux mínimo, depuración)
python -m hhcontrol --calibrate      # forzar calibración completa
python -m hhcontrol --reset-config   # empezar de cero
```

## Calibración

- **Completa (~5 s)**: mira al centro, al borde inferior y al borde superior. Mide
  tu rango real de mirada, así que las zonas y velocidades no dependen del tamaño
  de pantalla ni de la distancia.
- **Rápida (~1,5 s)**: solo re-centra y reutiliza los rangos. Es la que quieres
  cuando te recolocas en la silla.

Calibra en la postura en la que vas a leer. Si te mueves mucho, el scroll se
suspende y te avisa en vez de scrollear mal.

## Cómo funciona

```
webcam → MediaPipe Face Landmarker (Tasks API)
           ├─ geometría del iris   ┐
           ├─ blendshapes de mirada├→ desviación normalizada → velocidad → clicks
           ├─ blendshapes de blink ┘        (fusión)          (controlador) (emisor)
           └─ matriz de pose de cabeza → guarda
```

No se estima *dónde* miras en la pantalla, solo *cuánto te has desviado* de tu
posición de reposo en vertical. Un grado de libertad en vez de dos: eso elimina la
deriva de calibración, que es el punto débil del eye tracking por webcam.

Dos señales independientes se fusionan (la geometría del iris es fina, los
blendshapes son robustos al movimiento de cabeza), cada una normalizada por su
rango calibrado. Si una falla, sigue la otra.

## Ajustes

`config.json`, con recarga en caliente (no hace falta reiniciar):

| Windows | macOS | Linux |
|---|---|---|
| `%APPDATA%\HHcontrol\` | `~/Library/Application Support/HHcontrol/` | `~/.config/HHcontrol/` |

| Síntoma | Qué tocar |
|---|---|
| Scrollea cuando no quiero | subir `zone_down`, o `activation_ms` a 250 |
| Tarda en reaccionar | bajar `activation_ms` a 120, `ramp_ms` a 120 |
| Demasiado rápido | bajar `speed_max` |
| Cuesta arrancar el scroll suave | bajar `speed_gamma` a 1.3 |
| Sigue scrolleando al volver al centro | bajar `glide_ms` a 0 |
| Se suspende por la cabeza a cada rato | subir `head_pitch_guard_deg`, o recalibrar |
| Sube cuando quiero bajar | `invert: true` |

Las zonas están en unidades normalizadas: `1.0` = borde de tu pantalla.

## Tests

```bash
PYTHONPATH=. python3 tests/test_logic.py
```

51 comprobaciones de la lógica pura, sin cámara ni pantalla: independencia de los
FPS, rechazo de sacadas, guardas de parpadeo y pose, invariancia del cálculo del
iris a la inclinación de cabeza, y normalización de la calibración.

## Permisos por sistema

- **Windows**: el `.exe` sin firmar dispara SmartScreen la primera vez.
- **macOS**: hay que conceder **Cámara** y **Accesibilidad** en Ajustes →
  Privacidad y seguridad (Accesibilidad es obligatoria para enviar eventos de
  scroll).
- **Linux**: requiere sesión **X11** (`pyautogui` no funciona en Wayland), más
  `libGL`, `scrot` y `python3-tk`.

## Estado

v0.2. La lógica está testeada, pero **no se ha validado con una webcam real**:
espera ajustar `activation_ms` y las zonas en la primera sesión. Arranca con
`--preview` y comprueba que el punto de la barra vertical se mueve con tu mirada
antes de tunear nada.

El tag `v0.1` conserva el prototipo anterior (calibración de 9 puntos + regresión
Ridge a coordenadas absolutas), abandonado por lo que se explica en
[docs/MEJORAS.md](docs/MEJORAS.md) y en [docs/INVESTIGACION.md](docs/INVESTIGACION.md).

## Licencia

MIT. Ver [LICENSE](LICENSE) y [NOTICE](NOTICE).
