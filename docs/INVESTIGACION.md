# HHcontrol: Investigación técnica exhaustiva para control del ordenador con la mirada usando webcam (2024–2026)

## TL;DR
- **La geometría iris+solvePnP de HHcontrol v0.1 es la elección correcta para el goal 1 (scroll de manhwa por zonas verticales) y no necesita reemplazarse por un modelo appearance-based todavía**: el gaze absoluto por webcam tiene un error real de ~1–4 cm en pantalla incluso en el estado del arte, más que suficiente para 3 zonas verticales pero insuficiente para control fino de cursor. La prioridad no es más precisión de gaze sino mejor *detección de intención de lectura* y mejor calibración.
- **El roadmap ganador es un cascade "gaze grueso + head fino"**: usar la mirada para decidir la zona (scroll up/neutral/down) y el head pose para el control fino a largo plazo (goal 2), replicando el patrón validado por Talon, Precision Gaze Mouse y Project GameFace. El head tracking con MediaPipe es notablemente más preciso y estable que el gaze puro por webcam.
- **Existe literatura directamente aplicable al auto-scroll de lectura** (Sharmin/Räihä 2013–2014, Turner/Iqbal/Dumais 2015, y el reciente "Mouse-Guided Gaze" 2025) con parámetros concretos —zonas de disparo, dwell de 250 ms, velocidad adaptativa— que puedes portar casi literalmente, más proyectos reutilizables (EyeGestures, WebGazer, Project GameFace) cuyas licencias y estado documentamos abajo.

## Hallazgos clave

1. **Precisión real del gaze por webcam**: el estado del arte en error *angular* de datasets es engañosamente bueno (L2CS-Net 3.92° en MPIIGaze; ETH-XGaze <2° con modelos recientes), pero el error *cross-person* real y traducido a pantalla es de ~1–4 cm / 4–5°+. Esto basta para una rejilla gruesa (3×1 o 3×3) pero no para apuntar botones pequeños.
2. **Geometric vs appearance-based**: los métodos geométricos (iris + solvePnP) son ligeros, interpretables y funcionan en CPU, pero degradan con poses de cabeza extremas e iluminación. Los appearance-based (CNN) generalizan mejor "in the wild" pero son cajas negras y más costosos. Para HHcontrol, un enfoque híbrido (geométrico + calibración por regresión, opcionalmente un modelo pequeño ONNX en GPU) es lo óptimo.
3. **Detección de lectura**: la investigación distingue "reading" vs "scanning" a partir de patrones de fijaciones/sacadas; el paper más reciente y relevante ("Mouse-Guided Gaze", Heo & Manduchi, UC Santa Cruz, NeurIPS 2025 workshop, arXiv:2509.19574) alcanza F1 global de 80–86% distinguiendo lectura de escaneo, usando movimientos/velocidad de ratón como supervisión débil, con hasta +7.5% de F1 por el pre-entrenamiento semi-supervisado en escenarios difíciles.
4. **Proyectos reutilizables**: EyeGestures (Python, GPL3/comercial), WebGazer.js (JS, permisiva), Project GameFace (Apache-2.0, head+blendshapes), Precision Gaze Mouse (open source, cascade gaze+head), OptiKey (dwell/scroll UI). Beam Eye Tracker (Eyeware) es freemium y no reutilizable como código, pero es la referencia de calidad webcam.
5. **Calibración**: la calibración de 9 puntos (RMS ~1.388° en 23 s según el estudio de PLOS One 2019) puede mejorarse con smooth pursuit (RMS ~0.838° en 27 s) y con calibración implícita continua usando clicks/scroll como ground truth (COMETIC, CHI 2025, reporta ~27.2% de mejora de error).
6. **Stack**: MediaPipe Tasks API vs legacy tiene trade-offs de latencia reportados por la comunidad; ONNX Runtime con CUDA/TensorRT permite correr un modelo de gaze pequeño en pocos ms; 30 fps basta para scroll de lectura pero 60 fps mejora la respuesta.

## Detalles

### 1. Estado del arte en gaze estimation con webcam (2024–2026)

**Métricas de datasets (error angular medio, menor es mejor):**

| Modelo / método | Dataset y error angular | Notas | Licencia / pesos |
|---|---|---|---|
| L2CS-Net (2022, Abdelrahman et al., arXiv:2203.03339) | MPIIGaze **3.92°**, Gaze360 (front 180°) **10.41°** | ResNet-50, regresión separada por ángulo (yaw/pitch), muy usado como baseline real-time | Código MIT en GitHub (Ahmednull/L2CS-Net); pesos descargables |
| Modelos ETH-XGaze SOTA (2020–2025) | ETH-XGaze hasta **~1.44°**; MPIIFaceGaze ~2.49° (transformer + MoE, 2025) | El dataset ETH-XGaze en entorno controlado; SOTA reciente con transformers | Varía; el benchmark oficial ETH-XGaze tiene código |
| MPIIGaze / MPIIFaceGaze (GazeNet) | cross-person leave-one-out **~5.5°** | Referencia de que el error real cross-person es mucho peor que el "headline" | Dataset público |
| Landmark-based (iris + MLP/XGBoost) | Peor in-domain que appearance, pero ligero | Estudios 2024–2025 confirman que los geométricos son buena alternativa ligera pero limitada | — |
| yakhyo/gaze-estimation | ResNet18/34/50, MobileNetv2, MobileOne, entrenados en Gaze360 | **Incluye export ONNX y ONNX Runtime inference** — directamente útil para GPU | Código en GitHub, pesos incluidos |

**Traducción a la realidad:** WebGazer reporta ~100–130 px de error (visual angle ~4.17°) con regresión ridge + clicks. Estudios recientes de webcam gaze para pantalla reportan, con calibración cuidadosa y compensación de cabeza, **1.13°–1.37°** en condiciones buenas, pero el consenso es que los trackers IR comerciales (Tobii) siguen siendo mucho más precisos que appearance-based por webcam. Precision Gaze Mouse resume el límite práctico: el gaze es rápido pero "solo preciso dentro de 1–4 cm", por eso combinan con head para el ajuste fino.

**Conclusión práctica:** Para 3 zonas verticales (goal 1), el pipeline geométrico actual es suficiente; no se gana fiabilidad relevante metiendo un CNN de gaze. Un modelo appearance-based (L2CS-Net o yakhyo/gaze-estimation en ONNX/GPU) solo se justifica para robustez ante poses de cabeza e iluminación variables, o como *feature* adicional para un clasificador de zona.

### 2. Proyectos open-source y reutilizables

| Proyecto | Qué hace | Lenguaje | Licencia | Mantenido | Aprovechable para HHcontrol |
|---|---|---|---|---|---|
| **EyeGestures** (NativeSensors) | Gaze tracking webcam, engine v2/v3 ML, v4 en Rust; API `step()` que devuelve punto, fixation y saccades | Python + JS | **GPL3** (o comercial) | Sí, activo | Muy alto conceptualmente; **cuidado con GPL3** si quieres licencia permisiva. Su API de fixation/saccade y calibración custom es exactamente este caso |
| **WebGazer.js** | Eye tracking en navegador, auto-calibración por interacción; usa MediaPipe FaceMesh + regresión ridge | JS | Permisiva (repo Brown/jspsych) | Fork jsPsych activo | Alto si vas por extensión de navegador: corre 100% local en el browser |
| **Project GameFace** (Google) | Cursor por head movement + 52 blendshapes (cejas, boca) para clicks; usa MediaPipe Face Landmarker | Python (desktop) + Android | **Apache-2.0** | Sí | **Altísimo** para goal 2: código de referencia para head-cursor + gestos faciales con licencia permisiva |
| **Precision Gaze Mouse** | Cascade gaze (salto) + head (ajuste fino), warping de cursor | C# (Windows) | Open source | Comunidad | Alto: valida el patrón "gaze grueso + head fino" |
| **OptiKey** | Teclado en pantalla + control de ratón por dwell/scroll para AAC | C# | Open source (GPL) | Sí | Medio: patrones de dwell selection, scroll "by N clicks", magnifier |
| **GazeTracking** (antoinelame) | Pupila/iris + dirección básica, blink | Python (dlib) | **MIT** | Semi | Medio: código simple de pupila/blink |
| **Talon Voice** | Voz + eye tracking (Tobii) + noise; cascade eye→head | — | Freeware (no OSS) | Sí, muy activo | Referencia de diseño: eye para salto, head para corrección, "pop/hiss" para click |
| **Beam Eye Tracker** (Eyeware) | Gaze+head 6DoF por webcam, 60+ fps | — | Freemium/comercial (SDK disponible) | Sí | No reutilizable (cerrado); referencia de calidad y SDK |
| **pyEyeTrack / PyGaze / OpenGaze** | Librerías de captura/experimentos | Python | MIT / GPL | Variable | Bajo-medio para caso interactivo |

**Recomendación de reutilización:** para el goal 2, **Project GameFace (Apache-2.0)** es la mejor base de código para head-cursor + gestos faciales por su licencia. Para el goal 1 mantener el backend Python propio; estudiar EyeGestures como referencia de arquitectura (pero evitar copiar código GPL3 para mantener licencia permisiva — GPL3 obliga a que todo el proyecto distribuido sea GPL3).

### 3. Calibración avanzada

- **9 puntos (método actual)**: baseline sólido. El estudio de PLOS One 2019 ("Improving eye-tracking calibration accuracy using symbolic regression") mide que la calibración de 9 puntos da RMS **1.388°** (SD .963, 23 s), mientras que **smooth pursuit** (seguir un punto en movimiento) baja a **0.838°** (SD .278, 27 s) y es menos tediosa. La calibración por smooth pursuit tiene la ventaja de *detectar atención* (correlación entre trayectoria del ojo y del target, según Pfeuffer et al. "Pursuit calibration"), así solo muestrea cuando el usuario realmente sigue el punto.
- **Calibración implícita/continua con clicks y scroll como ground truth**: el mayor upgrade para uso "local-first" sin fricción. COMETIC (CHI 2025, "Enhancing Smartphone Eye Tracking with Cursor-Based Interactive Implicit Calibration") usa coordenadas de cursor como proxy del gaze y fine-tunea el modelo online, reportando un error medio de **278.3 px (1.60 cm, 2.29°)** y **~27.2% de mejora** frente a no fine-tunear; encontró que filtrar puntos de cursor cuya distancia real al gaze es **150 px (0.86 cm)** da el mejor resultado. Online-EYE (CHI 2025) y MAC-Gaze (2025, calibración continua motion-aware) confirman la línea.
- **Regresión vs red neuronal pequeña**: la Ridge polinómica es adecuada; symbolic regression mejoró la precisión de calibración >30% en el estudio de PLOS One. Para el mapping zona-vertical no se necesita red neuronal; para mapping x,y fino, una MLP pequeña sobre landmarks es defendible pero añade complejidad.
- **Robustez a movimiento de cabeza**: el mayor problema del gaze por webcam. La literatura muestra que el error crece mucho cuando la cabeza se mueve (incluso en rango 3×3 cm). Mitigación: incluir head pose como feature de la calibración (calibración multi-postura).

### 4. Detección de intención de lectura (lo más específico del caso de uso)

Núcleo diferenciador de HHcontrol, con literatura muy concreta:

- **Modelo de fijaciones/sacadas en lectura**: la lectura alterna fijaciones (~200–250 ms) y sacadas cortas progresivas, con más sacadas regresivas que el free-viewing; el escaneo/skimming tiene sacadas más largas y erráticas. Velocidad de lectura de referencia ~250 wpm; skimming ~650 wpm (Rayner 1998).
- **Sistemas gaze-contingent de auto-scroll (parámetros portables):**
  - **Sharmin, Špakov & Räihä 2013** ("Reading on-screen text with gaze-based auto-scrolling", ETSA '13, DOI 10.1145/2509315.2509319): scroll suave que se dispara cuando la mirada cruza el límite inferior de la "región de lectura preferida" del usuario, y **acelera cuando la mirada está a 1 desviación estándar por debajo** de ese límite. Clasifican lectura mirando orden, distancia y ángulo de sacada entre fijaciones consecutivas. Con 24 participantes no hubo diferencia significativa entre scroll manual y automático; los usuarios encontraron el auto-scroll cómodo. **Directamente aplicable a manhwa**: disparar scroll cuando la mirada baja del límite de lectura y acelerar cuanto más abajo mira.
  - **Räihä & Sharmin 2014** ("Gaze-Contingent Scrolling and Reading Patterns", NordiCHI '14, DOI 10.1145/2639189.2639242): "el scroll se dispara cuando la mirada sale de la zona de lectura preferida"; el scroll continuo produce lectura fluida. Los "sweeps" ascendentes de texto medían 250–300 px; efecto significativo del tamaño de fuente en el número de sweeps (F2,47=5.628, p<.01).
  - **Turner, Iqbal & Dumais 2015** ("Understanding Gaze and Scrolling Strategies in Text Consumption Tasks", PETMEI/UbiComp '15, DOI 10.1145/2800835.2804331): sistema solo-gaze con **dwell de 250 ms** en "zonas de disparo invisibles"; región de lectura superior = 50% superior del viewport, inferior = 50% inferior; el scroll se dispara al llegar a la zona de disparo al fondo de la región y deja 1 línea (36 px) de contexto. Hallazgo clave (contrario a Sharmin): los usuarios NO scrollean de forma continua suave sino varias líneas de golpe, típicamente en fronteras de párrafo/sección. Velocidad de lectura medida 246 wpm (SD 60); ~3.12 scrolls/min leyendo vs 6.93 skimming; distancia media de scroll leyendo 182 px. Equipo: Tobii TX300 a 300 Hz.
- **"Mouse-Guided Gaze" (Heo & Manduchi, UC Santa Cruz, NeurIPS 2025 workshop, arXiv:2509.19574)**: framework semi-supervisado que aprende representaciones "intention-aware" usando trayectorias de ratón como supervisión débil (pre-entrena prediciendo velocidad de ratón desde gaze, luego fine-tunea a clasificar lectura vs escaneo). Ventanas de 0.2 s (24 pasos a 120 Hz), CNN 1D + cross-attention + Transformer. F1 global 80.02 solo-gaze (lectura 91.27, escaneo 68.78); el pre-entrenamiento mejora hasta **+7.5% F1** en escenarios difíciles (webpages, 62.49→70.01; texto 80.02→85.97). **En inferencia solo usa gaze**. El controlador de scroll en tiempo real con histéresis es trabajo futuro; el dataset es de usuarios de baja visión con magnificación (Tobii Spectrum 120 Hz), no webcam.
- **Velocidad de scroll adaptativa**: la Collaborative Newspaper y Käki et al. muestran ajustar la velocidad para que el gaze quede dentro de una banda; Käki añadió feedback vibrotáctil al entrar en zona de scroll activo como guarda contra activación no intencionada.

### 5. Alternativas y complementos de input

- **Head tracking puro** (más preciso que gaze por webcam): Project GameFace usa el landmark de la frente (no el iris, porque el iris se mueve al parpadear y desplaza el cursor de forma no intencionada) para mover el cursor, con "gesture size" ajustable. Precision Gaze Mouse y Talon usan head para el ajuste fino tras el salto de gaze. **Para control de cursor fino (goal 2), el head es la vía principal, no el gaze.**
- **Gestos faciales como comandos discretos (MediaPipe blendshapes, 52 valores)**: cejas arriba = click/drag, boca abierta = mover, guiño largo. Project GameFace ya mapea esto.
- **Cascade "gaze + head"**: patrón validado (Talon eye→head, Pinpointing AR head+eye, Precision Gaze Mouse). Gaze da la zona gruesa (~1° de rotación de cabeza ≈ ~1 mm de cursor en sistemas de refinamiento), head afina.
- **El problema de Midas Touch (crítico para el diseño):** definido por Jacob 1991 (ACM TOIS 9(2):152–169): "everywhere you look, another command is activated". Mitigaciones documentadas (taxonomía de EyeTAP, arXiv:2002.08455): (1) dwell-time tuning (200–1000 ms); (2) fijaciones focales / umbrales adaptativos (Velichkovsky ~325 ms); (3) modos / zonas de activación dedicadas (Snap Clutch, Istance et al. 2008, ETRA); (4) confirmación por parpadeo voluntario (frágil); (5) multimodal. **Las zonas verticales de disparo + dwell + histéresis + EAR de v0.1 son precisamente el enfoque recomendado (1)+(3).**

### 6. Implementación práctica para el goal de manhwa

- **Extensión de navegador vs app de escritorio**: para scroll de manhwa en web, la **extensión de navegador es superior** porque (a) el scroll programático suave es trivial (`window.scrollBy` con `behavior:'smooth'` o `requestAnimationFrame`), (b) puede leer la geometría del viewport y de las imágenes largas verticales, (c) 100% local.
- **Puente Python↔extensión**: dos opciones:
  - **WebSocket local** (Python corre `ws://localhost`, el content script se conecta): más simple de desarrollar y depurar, cross-browser. **Recomendado para empezar.**
  - **Native Messaging** (Chrome/Firefox lanzan el host Python vía stdin/stdout JSON): sin puerto abierto, pero más frágil (rutas absolutas, manifest distinto por navegador, Chrome reinicia el host).
- **Alternativa app de escritorio**: `pyautogui`/`pynput` para scroll global funciona en cualquier lector (incluso apps nativas), pero pierde el conocimiento de la estructura de la página. Fallback universal.
- **Sitios de manhwa/webtoon**: páginas largas verticales de imágenes; el scroll continuo suave a velocidad adaptativa (patrón Sharmin) encaja mejor que el "varias líneas de golpe" de texto (Turner), porque no hay líneas de texto discretas. Ajustar la velocidad a la posición vertical de la mirada dentro de la banda inferior.

### 7. Rendimiento y stack

- **MediaPipe Tasks API vs legacy solutions**: la comunidad reporta que el nuevo Face Landmarker (Tasks API) puede ser *menos responsivo* que la solución legacy Face Mesh en algunos setups JS (issue #5699 de google-ai-edge/mediapipe); en Python ambos funcionan. El Face Landmarker da 478 landmarks 3D + 52 blendshapes + matrices de transformación, ideal para head pose y futuros gestos.
- **ONNX Runtime en GPU NVIDIA**: exportar el modelo de gaze a ONNX y usar `TensorrtExecutionProvider` (FP16) → `CUDAExecutionProvider` → `CPUExecutionProvider` en ese orden explícito para evitar fallbacks silenciosos. Modelos ligeros (MobileOne/ResNet18) corren en pocos ms; ojo con el caveat de que ORT mal configurado puede ir 5× más lento que PyTorch en GPU (issue #10303 de microsoft/onnxruntime).
- **Latencia end-to-end objetivo**: para scroll de lectura, <100 ms de gaze-a-acción es imperceptible; el dwell de 450 ms domina la latencia percibida. Para cursor fino (goal 2) apuntar a <50 ms.
- **Frecuencia de cámara**: 30 fps basta para el goal 1 (scroll). 60 fps mejora la suavidad del cursor y la detección de sacadas; Beam recomienda priorizar 60 fps a baja resolución sobre 30 fps a alta, y cámaras con FOV 50–80° (evitar gran angular).

## Recomendaciones (roadmap v0.1 → v1.0)

### Fase 0 → v0.2 (endurecer el goal 1, 1–2 semanas)
1. **Mantener el pipeline geométrico actual**; no meter CNN de gaze todavía.
2. **Reimplementar el disparo de scroll según Sharmin/Turner**: definir una "región de lectura preferida" y disparar scroll cuando la mirada cruza su límite inferior, con **velocidad proporcional a cuánto baja** la mirada dentro de la banda inferior (scroll suave continuo, apropiado para imágenes de webtoon). Conservar dwell + histéresis + EAR como guardas anti-Midas.
3. **Feedback visual sutil** al entrar en zona de scroll (indicador de borde) para dar controlabilidad (equivalente al vibrotáctil de Käki).
4. **Benchmark**: medir fiabilidad de zona (% de scrolls correctos) y falsos positivos. *Umbral de decisión*: si los falsos positivos >5% con dwell 450 ms, subir el dwell o estrechar la banda antes de tocar el modelo.

### Fase 1 → v0.5 (calibración sin fricción)
5. **Calibración por smooth pursuit** (seguir un punto que recorre el borde ~20–30 s) como alternativa a los 9 puntos: menos tediosa y RMS ~0.838° vs ~1.388°.
6. **Calibración implícita continua**: usar scroll manual y clicks del usuario como ground truth para auto-recalibrar online (estilo COMETIC), filtrando muestras cuya distancia gaze-cursor sea razonable (~150 px según su estudio). Ataca directamente la deriva por movimiento de cabeza.

### Fase 2 → v0.8 (arquitectura extensión + robustez)
7. **Migrar el goal 1 a extensión de navegador + WebSocket local** con backend Python. Scroll suave programático nativo, conocimiento del viewport.
8. **Opcional GPU**: si en poses/iluminación difíciles el geométrico falla, añadir yakhyo/gaze-estimation (MobileOne) en **ONNX Runtime + TensorRT FP16** como feature extra para el clasificador de zona.

### Fase 3 → v1.0 (goal 2: control más completo)
9. **Cascade "gaze grueso + head fino"** tomando Project GameFace (Apache-2.0) como referencia: gaze salta el cursor a la zona, head afina. Usar el landmark de frente (no iris) para el head-cursor.
10. **Gestos faciales discretos con blendshapes** (cejas=click, boca=modo, guiño largo=acción) con "gesture size" ajustable.
11. **Detección de lectura ML** (opcional, ambicioso): reproducir "Mouse-Guided Gaze" usando los scrolls/clicks del usuario como supervisión débil para un clasificador lectura/escaneo que module la velocidad de scroll.

### Decisiones de licencia
- Mantener HHcontrol permisivo (MIT/Apache) reutilizando **Project GameFace (Apache-2.0)** y **WebGazer (permisiva)**; **NO copiar código de EyeGestures (GPL3)** salvo aceptar relicenciar todo el proyecto distribuido a GPL3.

## Caveats
- **Números de datasets ≠ rendimiento real**: los 3.92°/1.44° son de datasets; el error cross-person real traducido a pantalla es ~1–4 cm. No prometer precisión de cursor con gaze puro.
- **El movimiento de cabeza degrada el gaze**: punto débil estructural del gaze por webcam; por eso el head-cascade y la recalibración continua son clave.
- **"Mouse-Guided Gaze" es un paper de workshop (no archival) y su controlador de scroll es trabajo futuro**, no un sistema probado; sus F1 (80–86%) son sobre un dataset de lectura con magnificación en usuarios de baja visión (Tobii 120 Hz), no webcam — inspiración de método, no resultado transferible directo.
- **Atribución de parámetros**: el "dwell 250 ms + zonas invisibles" es de Turner/Iqbal/Dumais 2015, no de Sharmin/Räihä (que usaron trigger por cruce de región sin dwell fijo). Los estudios clásicos usaron eye-trackers IR de laboratorio, no webcams; los umbrales exactos habrá que recalibrarlos.
- **MediaPipe Tasks vs legacy**: quejas de latencia/responsividad del Tasks API en JS; probar ambos y medir antes de comprometerse.
- **Parpadeo e iris**: el iris se desplaza al parpadear (por eso GameFace usa la frente para head-cursor); mantener las guardas de EAR.

## Referencias principales
- L2CS-Net: arXiv:2203.03339 · github.com/Ahmednull/L2CS-Net
- yakhyo/gaze-estimation: github.com/yakhyo/gaze-estimation
- ETH-XGaze: ait.ethz.ch/xgaze
- Sharmin, Špakov & Räihä 2013: DOI 10.1145/2509315.2509319
- Räihä & Sharmin 2014: DOI 10.1145/2639189.2639242
- Turner, Iqbal & Dumais 2015: DOI 10.1145/2800835.2804331
- Mouse-Guided Gaze (2025): arXiv:2509.19574
- EyeTAP / Midas Touch taxonomy: arXiv:2002.08455
- Jacob 1991 (Midas Touch): ACM TOIS 9(2):152–169
- Project GameFace: github.com/google/project-gameface
- WebGazer.js: webgazer.cs.brown.edu · github.com/jspsych/WebGazer
- EyeGestures: github.com/NativeSensors/EyeGestures
- Precision Gaze Mouse: precisiongazemouse.org
- OptiKey: github.com/OptiKey/OptiKey
- COMETIC (CHI 2025): calibración implícita por cursor
- PLOS One 2019: symbolic regression para calibración (9-point vs smooth pursuit)
