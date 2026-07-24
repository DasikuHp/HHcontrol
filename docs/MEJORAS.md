# Qué cambia respecto a Eye Scroll (obra original)

Adaptación de [1Kyryll/Eye-Tracking-Page-Scrolling](https://github.com/1Kyryll/Eye-Tracking-Page-Scrolling)
(MIT). El original son 354 líneas en un fichero y sus decisiones de arquitectura
son acertadas — la elección de medir *desviación* en vez de punto absoluto es
correcta y es la razón por la que funciona sin una calibración larga.

Lo que sigue son los problemas concretos que encontré al leerlo, y qué se ha
hecho con cada uno. Cada mejora marcada con ✅ tiene un test que la comprueba en
`tests/test_logic.py` (51 comprobaciones, sin cámara ni pantalla).

---

## 1. La velocidad de scroll dependía de los FPS de la webcam ✅

**El problema.** `_step_scroll()` se llamaba una vez por frame y hacía
`pyautogui.scroll(step)` directamente. La velocidad real en pantalla era
`step × fps`. Consecuencias: la misma configuración scrollea el doble de rápido
en una cámara de 60 fps que en una de 30; y con poca luz, cuando la webcam baja
sola a 15 fps, la sensibilidad se reduce a la mitad a media sesión.

**La solución.** El controlador emite una **velocidad en clicks/segundo** y un
hilo aparte (`emitter.py`) la integra con el Δt real:

```
acumulador += velocidad × Δt
clicks = int(acumulador);  acumulador -= clicks
```

El test simula 1 segundo a 15, 30, 60 y 240 Hz y comprueba que los clicks
emitidos son los mismos (±1) en los cuatro casos.

## 2. `pyautogui.scroll()` bloqueaba el bucle de visión ✅

**El problema.** Es una llamada al sistema que tarda milisegundos, más aún con
valores grandes en Windows. Ejecutarla dentro del bucle de la cámara le robaba
frames al tracker, degradando justo la señal que alimenta el scroll. Con
`scroll_max_step: 95` por frame el efecto es notable.

**La solución.** Tres hilos con responsabilidades separadas: visión, emisión a
frecuencia fija (120 Hz por defecto), e interfaz. El inyector de scroll es
sustituible, lo que además permite testear la integración temporal sin tocar el
ratón.

## 3. No había ninguna gestión del parpadeo ✅

**El problema.** Al cerrar el párpado los landmarks del iris quedan ocluidos y
MediaPipe sigue reportando una posición, pero salta. El original la metía
directamente en el filtro y en el scroll. Es la causa más probable de scroll
espurio en uso real: parpadeas ~15 veces por minuto leyendo.

**La solución.** Detección de parpadeo con los blendshapes `eyeBlink*`, con
vuelta atrás a EAR geométrico. Al detectarlo: se **congela** el filtro (no se
incorpora la muestra contaminada), se pone la velocidad a cero, y hay un bloqueo
de `blink_recovery_ms` tras reabrir el ojo, porque el iris tarda un par de
frames en reasentarse.

## 4. Una sacada rápida disparaba scroll ✅

**El problema.** No había requisito temporal: en el momento en que la mirada
cruzaba la zona, scroll. Mirar el reloj, la barra de tareas o una notificación
son sacadas de decenas de milisegundos que atraviesan la zona inferior.

**La solución.** `activation_ms` (170 ms por defecto): hay que mantener la mirada
fuera de la zona para que se active. Es la mitigación estándar del *problema de
Midas Touch* (Jacob 1991) y es corta como para no percibirse como latencia,
porque una fijación de lectura dura 200–250 ms mientras una sacada dura ~30–80 ms.

## 5. El rango de mirada estaba codificado a fuego ✅

**El problema.** `gaze_range: 0.10` fijo para todo el mundo, y la calibración
medía un único escalar (la mirada en reposo). Ese 0.10 no se adapta al tamaño de
pantalla, a la distancia de la silla ni a la anatomía de cada persona. El README
del original te dice que lo tunees a mano, y es la primera cosa que cualquiera
tiene que tocar.

**La solución.** Calibración de tres fases (~5 s): centro, borde inferior, borde
superior. De ahí se obtienen el centro **y el rango personal hacia arriba y hacia
abajo por separado**. La desviación pasa a estar normalizada: `1.0` significa
"mirando al borde de mi pantalla". Las zonas y velocidades del config dejan de
depender del hardware.

Añadido: **recalibración rápida** de 1,5 s que solo re-centra y reutiliza los
rangos ya medidos. Es lo que quieres cuando te recolocas en la silla, y el
original no lo distinguía (siempre re-centraba, nunca aprendía el rango).

Se usan medianas en lugar de medias, y se descartan las muestras tomadas durante
un parpadeo. Si no detecta movimiento vertical de los ojos, la calibración
**falla explícitamente** en vez de guardar valores inservibles.

## 6. Una sola señal, y frágil a la inclinación de cabeza ✅

**El problema.** El original calcula `(iris.y − y_medio_comisuras) / |Δx_comisuras|`.
Dos debilidades:

- **Offset en Y crudo.** Con la cabeza ladeada, la componente horizontal de la
  mirada se filtra en el eje vertical. Con el iris perfectamente centrado los
  cosenos se cancelan y no se nota, pero leyendo recorres el panel de lado a
  lado; con mirada lateral y cabeza inclinada 20° el error medido en el test es
  **suficiente para cruzar la zona muerta y disparar scroll falso**.
- **Anchura en X.** `|Δx|` se acorta al girar la cabeza (yaw) e infla la señal.

**La solución.** Tres cosas:

1. El offset se **proyecta sobre la normal al eje de las comisuras** y se
   normaliza por su distancia euclídea. Invariante a roll y a escala (verificado:
   dispersión < 1e-9 frente a > 0.05 del método ingenuo).
2. El centro del iris se promedia con su anillo de 5 puntos, no un solo landmark.
3. Se añade una **segunda señal independiente**: los blendshapes
   `eyeLookDown*` − `eyeLookUp*`, que el modelo ya entrega normalizados respecto
   a la pose de cabeza. Las dos señales se fusionan con pesos configurables, cada
   una normalizada por su propio rango calibrado. Si una se marca como no fiable
   durante la calibración, el sistema sigue funcionando con la otra.

## 7. Ninguna guarda de pose de cabeza ✅

**El problema.** La calibración asume una pose fija. Si inclinas la cabeza para
mirar el teclado, la señal del iris cambia sin que tu mirada relativa a la
pantalla haya cambiado, y el sistema scrollea.

**La solución.** Se piden a MediaPipe las
`facial_transformation_matrixes` (el original no las pedía) y se extraen los
ángulos, normalizando la escala que la matriz incluye. Si te desvías más de
`head_pitch_guard_deg` / `head_yaw_guard_deg` de la pose de calibración, el
scroll se **suspende y se avisa** para que recalibres, en vez de scrollear mal.

## 8. Mirar fuera de la pantalla scrolleaba a máxima velocidad ✅

Si mirabas el móvil sobre la mesa, la desviación se salía de rango, se saturaba a
1.0 y el scroll iba a tope indefinidamente. Ahora `away_limit` detecta que estás
mirando fuera de la pantalla y para.

## 9. Zonas simétricas ✅

Leyendo avanzas hacia abajo, así que el scroll hacia arriba accidental es el más
molesto. `zone_up` (0.46) exige más desviación que `zone_down` (0.34).

## 10. Arranque y parada bruscos ✅

- **Rampa** (`ramp_ms`): la velocidad crece progresivamente al activarse.
- **Planeo** (`glide_ms`): al volver la vista al centro la velocidad decae en
  vez de cortarse. Leer no exige mantener la mirada abajo todo el rato, basta un
  empujón. Verificado que decae monótonamente y termina exactamente en cero.
- **Curva gamma** (`speed_gamma: 1.7`): la relación desviación→velocidad es
  convexa, así que hay control fino junto al umbral y velocidad alta solo al
  mirar bien abajo. El original era lineal.

## 11. Pérdida momentánea de cara cortaba el scroll ✅

Un frame sin detección dejaba de scrollear. Ahora hay un periodo de gracia
(`face_lost_ms`): un dropout breve mantiene la velocidad, una pérdida real para.

## 12. Otros

- **Recarga en caliente del config**: tunear ya no requiere reiniciar la app.
- **Tope anti-salto** (`max_clicks_per_emit`): si el hilo se queda sin CPU y el
  acumulador se dispara, se emite el tope y se descarta el resto, en vez de dar
  un salto de varias páginas.
- **Preview útil**: barra vertical con la desviación normalizada, marcas de las
  dos zonas, estado, velocidad en clicks/s, nivel de parpadeo y FPS. El original
  mostraba solo `dev=`.
- **Fallback de backend de cámara** en Windows: DSHOW → MSMF → por defecto.
- **Límite de FPS** configurable, para no quemar CPU sin motivo.
- **Modo consola** (`--no-tray`) para depurar y para Linux mínimo.
- **Error claro** si no se puede descargar el modelo, con la ruta donde ponerlo a
  mano.

---

## Sobre MediaPipe: aviso importante de compatibilidad

Durante este trabajo se comprobó que **mediapipe 0.10.33 ha eliminado
`mp.solutions` por completo**: el paquete solo expone `Image`, `ImageFormat` y
`tasks`.

```
>>> import mediapipe as mp; mp.__version__
'0.10.33'
>>> hasattr(mp, 'solutions')
False
```

Cualquier código basado en `mp.solutions.face_mesh` (incluida la versión v0.1 de
este repositorio, conservada en el tag `v0.1`) está roto con versiones actuales.
El original hizo bien en usar la Tasks API desde el principio; aquí se mantiene
esa elección y se aprovechan además dos salidas que estaban sin usar:
`output_face_blendshapes` y `output_facial_transformation_matrixes`.

## Bugs encontrados en el propio desarrollo

Merece la pena registrarlos porque los encontraron los tests, no el uso:

- **Cero falsy.** `now - (self._since or now)` con `_since = 0.0` toma el cero por
  "sin fijar" y el controlador se queda armando para siempre. Hay que comparar
  con `is None`.
- **Fallback que enmascara el fallo.** La función de rango devolvía el valor por
  defecto cuando el desplazamiento medido era ~0, lo que hacía que una
  calibración en la que el usuario no movía los ojos pareciese válida. Ahora se
  distingue "no se pudo medir" (usa fallback) de "medido y no responde" (marca la
  señal como no fiable).

## Lo que sigue pendiente

- Detección de intención de lectura (lectura vs escaneo) para modular la
  velocidad — ver `docs/INVESTIGACION.md`, sección 4.
- Ajuste específico a webtoon vertical: acelerar en las canaletas entre paneles.
- Empaquetado con PyInstaller y modelo incrustado (el original ya lo tiene
  resuelto y su `.spec` es una buena referencia).
- Validación con webcam real: nada de esto se ha probado con una cámara todavía.
