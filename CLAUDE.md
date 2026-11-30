# AnalogSEG OFX — handoff

Plugin **OpenFX** de **transiciones** para DaVinci Resolve que imita las mesas de vídeo analógicas y los DVE "horteras" de los 80-90 (Grass Valley, Sony, Panasonic MX50, Videonics, Fairlight CVI, Video Toaster, Ampex ADO, Quantel Mirage).

Existe ya un prototipo funcional en **DCTL** (`reference/AnalogSEG.dctl`). Este proyecto lo convierte en un plugin OFX completo, que añade lo que DCTL no permite: **acceso temporal** (Strobe, Trail, feedback), **logos cargados desde archivo** y un **UI organizado**.

## Usuario y entorno

- Nico: technical artist y pipeline (Houdini, Nuke, Resolve). Habla castellano, es directo y técnico, y prefiere avanzar rápido con pasos claros.
- **Solo Linux y macOS. Nada de Windows.**
  - Linux x86_64 con NVIDIA (RTX 4090): backend **CUDA**.
  - macOS Apple Silicon: backend **Metal**.
  - **CPU** multihilo como referencia y fallback en las dos plataformas.
- DaVinci Resolve Studio (confirmar la versión instalada con `resolve.GetVersionString()`).

## Material de referencia (`reference/`)

| Archivo | Qué es |
|---|---|
| `AnalogSEG.dctl` | **Fuente de verdad de la matemática.** Todas las fórmulas de wipes, bordes, normalización y FX están aquí y validadas visualmente. Portar 1:1. |
| `seg_pattern.py` | Conversor PNG → SDF/gradiente incrustado en el DCTL. Su algoritmo de SDF (EDT a 4× y downsample) se porta a C++ para cargar logos directamente. |
| `dctl_harness/` | Compila el DCTL como C en el host (`conv.py` → `gen.c`, `stub.h`, `main.c`) y genera hojas de contacto (`sheet.py rowsN.txt out.png`). **Sirve para generar frames dorados** con los que comparar el OFX. |
| `preview_v1.png`, `preview_v2.png` | Aspecto esperado de cada modo a 0/20/40/50/60/80/100 %. |

Uso del harness (ver `main.c`, que acepta argumentos `clave=valor`):
```
python3 conv.py ../AnalogSEG.dctl gen.c && gcc -O2 -o t main.c -lm
./t mode=0 pattern=14 borderW=0.02 p=0.4 > star_040.ppm
```

## Convenciones de la matemática (heredadas del DCTL; respetarlas)

- **Unidades de cuadro:** altura = 1, ancho = aspecto del cuadro. `X = (px+0.5)/H`, `Y = (py+0.5)/H`. La Y va hacia abajo (en el DCTL `p_Y = 0` arriba; verificar la orientación real de los buffers OFX en Resolve y compensar).
- `p` = progreso de la transición en [0,1], con curva opcional (Linear / S Curve).
- **Wipe:** cada patrón da un valor `w ∈ [0,1]` (lo pequeño se revela antes). Luego:
  `t = p·(1+soft+border)`, `kO = sat((t−w)/soft)`, `kB = sat((t−border−w)/soft)`, `out = lerp(lerp(A, BorderCol, kO), B, kB)`. Esto garantiza A puro en p=0 y B puro en p=1.
- **Normalización:** `w = (f−fmin)/(fmax−fmin)`, con fmax y fmin muestreados en 16 puntos del perímetro del cuadro (fmin = 0 en patrones radiales). Así cualquier posición, rotación o aspecto empieza y acaba limpio.
- **Logo Grow:** el primer 35 % del recorrido dibuja el interior del logo (de SDF min a 0) y el 65 % restante expande el contorno hasta el borde.
- **Logo Zoom:** escala `logoScale·12·p²` más una dilatación final (`smooth(0.55,1,p)·(aspect+2.5)`) para tapar el cuadro.
- Se mezcla sobre los **valores del timeline (con gamma), no en lineal**, como hacían las mesas reales. Añadir un checkbox "Linear light mix" opcional, desactivado por defecto.
- Modulación: `w += amp·sin(2π(freq·tangente + drift·p))` y luego se renormaliza.
- SD Raster: la máscara se calcula en una rejilla de 720×576/480 y el segundo campo se retrasa `fieldOffset`.

## Alcance funcional

### Mezclas
Mix · Additive Mix (las dos fuentes al 100 % en el punto medio) · NAM (comparador de luma por píxel) · Mix through Matte.

### Patrones de wipe (SEG)
Horizontal, Vertical, Barn Door H/V, Diagonal, Corner Box, Box, Diamond, Circle Iris, Cross, Clock, Blinds H/V, Matrix, Star, Heart, **Logo Grow**, **Logo Zoom**, **Gradient Map**.
Controles: Reverse, Position X/Y, Aspect, Rotation, Repeats, Logo Size, Softness, Border Width/Color, Modulation (amount, freq, drift), SD Raster, SD Standard, Field Offset.

### FX de un solo fotograma (ya en el DCTL)
Mosaic (por saltos) · Paint (posterize) · Nega Flash · Psychedelic (colorizado por bandas, estilo CVI) · Kaleidoscope · Multi (1/4, 1/9, 1/16… con rejilla) · Spin Zoom con borde · Card Flip con perspectiva · Page Turn (curl cilíndrico con dorso de papel y sombra) · Ripple.

### NUEVO: FX temporales (el motivo de pasar a OFX)
- **Strobe** (MX50): congela A y B cada N fotogramas. Se obtiene pidiendo la fuente en `floor(t/N)·N`. Parámetro: intervalo en fotogramas. Puede combinarse con cualquier modo, como opción global "Strobe Sources".
- **Trail / After Image** (MX50): estela con decaimiento. No es posible hacerlo recursivo de verdad, así que se aproxima: se renderiza el resultado del modo actual en los K fotogramas anteriores (cada uno con su propio progreso) y se suma con un peso que decae `decay^k`. Parámetros: longitud K (≤16) y decay. Ojo con el coste: K renders por fotograma (cachear frames de entrada).
- **Video Feedback** (estela tipo cámara apuntando al monitor): igual que Trail, pero aplicando a cada eco k la transformación de feedback elevada a k (zoom, rotación y desplazamiento acumulados) y un desplazamiento de tono opcional por eco (`hue += k·shift`) para el arcoíris psicodélico.
- **Echo/Multi strobe**: variante de Multi en la que cada tile muestra un instante distinto (t − k·N), como el "Strobe Multi" de las cámaras Panasonic.

### NUEVO: logos y mapas desde archivo
- Parámetros de tipo String/FilePath: **Logo File** y **Gradient File** (PNG/JPG/TIFF/EXR si es fácil; como mínimo PNG 8/16 bit). Usar `stb_image` (dominio público) y tinyexr si se quiere EXR.
- Logo: máscara a partir del alfa, o de la luma si no hay alfa; opciones Threshold e Invert. Calcular el **SDF en CPU** (EDT de Felzenszwalb, a 4× y luego downsample, igual que `seg_pattern.py`), **cacheado por ruta+mtime+opciones** y subido como textura float a la GPU. Sin resolución límite práctico (usar 512–1024 de lado mayor).
- Gradient: la luma normalizada al rango completo; opción Invert.
- Si no hay archivo, Logo cae a Star y Gradient cae a Horizontal (como en el DCTL).

### UI
Agrupar los parámetros en grupos o páginas: **Mode** · **Pattern** · **Edge (Soft/Border)** · **Modulation** · **FX** · **Temporal** · **Custom Files** · **Analog (SD raster, field, curve)**. Ocultar o atenuar lo que no aplica al modo elegido, si Resolve respeta `kOfxParamPropEnabled`/`Secret` dinámicos (verificarlo).

## Arquitectura propuesta

```
analogseg/
  CMakeLists.txt            # targets: plugin (bundle), core tests, golden compare
  external/openfx/          # OFX SDK (git submodule: AcademySoftwareFoundation/openfx)
  external/stb/             # stb_image.h
  src/core/                 # matemática portable: un solo header con funciones __host__ __device__-friendly
    seg_math.h              #   patrones, gauges (star/heart), sdf sample, FX por píxel
    params.h                #   struct POD con todos los parámetros (se pasa tal cual a CPU/CUDA/Metal)
    sdf.cpp                 #   EDT + cache de logos
  src/cpu/render_cpu.cpp    # referencia multihilo
  src/cuda/render.cu        # Linux
  src/metal/render.metal    # macOS (+ wrapper .mm)
  src/ofx/plugin.cpp        # descriptor, contexto Transition, clips, params, render dispatch, temporal fetch
  tests/golden/             # frames de referencia generados con el harness DCTL
  tests/test_core.cpp       # render core vs golden (PSNR/umbral)
  tools/install.sh          # copia el bundle a la ruta OFX y avisa de reiniciar Resolve
```

- **Contexto OFX:** `kOfxImageEffectContextTransition`, con clips `SourceFrom`, `SourceTo` y `Output`, y el parámetro estándar `Transition` (double 0..1) como progreso. Comprobar en la spike cómo lo expone Resolve.
- **GPU en Resolve:** Resolve tiene extensiones OFX para render en CUDA, OpenCL y Metal. Partir de los **samples OFX que vienen con Resolve** (Help → Documentation → Developer → carpeta OpenFX, p. ej. el plugin de ejemplo de Gain). Verificar los nombres exactos de las propiedades en esos headers en vez de suponerlos.
- **Matemática compartida:** escribir `seg_math.h` en un subconjunto de C que compile como C++ y CUDA, y mantener la versión Metal sincronizada (o generarla con macros). El DCTL ya usa ese estilo (funciones `__DEVICE__` y vectores float2/float4), así que el port es casi mecánico.
- **Muestreo:** bilineal con clamp (como `tap()` del DCTL). Para Spin, Flip y Page considerar supersampling 2×2 opcional ("DVE quality").
- **Rutas de instalación:** Linux `/usr/OFX/Plugins/AnalogSEG.ofx.bundle/Contents/Linux-x86-64/AnalogSEG.ofx`; macOS `/Library/OFX/Plugins/AnalogSEG.ofx.bundle/Contents/MacOS/AnalogSEG.ofx` (universal o arm64).

## Plan por fases

**Fase 0: spikes (bloqueantes, hacerlas primero e informar a Nico)**
1. Plugin OFX de transición mínimo (crossfade CPU) que compila en Linux y **aparece en Resolve** en Edit → Effects → OpenFX → Transitions.
2. **Acceso temporal dentro de una transición:** ¿Resolve devuelve frames de `SourceFrom`/`SourceTo` en tiempos distintos del actual, y antes o después del rango de la transición? Probar con `fetchImage(t−k)`. De esto depende el diseño de Strobe, Trail y Feedback; si hay limitaciones, documentarlas y proponer una alternativa.
3. Orientación Y de los buffers, formato de píxel (float RGBA) y rowBytes en Resolve.
4. Montar el **bucle de pruebas con el MCP de Resolve** (ver abajo).

**Fase 1: core CPU + tests dorados.** Portar todo el DCTL a `seg_math.h` y al render CPU. Generar los golden con `reference/dctl_harness` (mismos parámetros y progresos que `rows1-3.txt` y los de v1) y comparar.

**Fase 2: GPU.** CUDA en Linux y luego Metal en macOS. Debe dar los mismos resultados que el CPU (tolerancia pequeña).

**Fase 3: FX temporales.** Strobe, Trail, Video Feedback y Echo Multi.

**Fase 4: archivos custom.** Logo/Gradient desde ruta, SDF con caché y textura GPU.

**Fase 5: UI y pulido.** Grupos, visibilidad por modo, presets (p. ej. "GVG 100 Star Wipe", "MX50 Mosaic", "Toaster Spin", "CVI Psychedelic"), `install.sh` y un README en castellano.

## Bucle de pruebas en Resolve

- MCP recomendado: `samuelgursky/davinci-resolve-mcp` (API oficial de scripting; Resolve abierto con Preferences → System → General → *External scripting using* = **Local**).
- No está claro que la API de scripting pueda **insertar transiciones OFX ni cambiar sus parámetros**. Estrategia segura: un proyecto de prueba `AnalogSEG_Test` con dos clips (barras + algo con detalle) y la transición ya colocada a mano por Nico. El MCP se encarga de cargar el proyecto, ajustar el render a una secuencia PNG del rango de la transición, renderizar e inspeccionar los frames.
- Tras recompilar, Resolve suele necesitar **reiniciarse** para recargar el plugin. Automatizarlo si es posible y, si no, pedírselo a Nico.
- La iteración rápida se hace **sin Resolve**, con `tests/` contra los golden. Resolve solo se usa para la integración.

## Reglas de trabajo

- Avanzar por fases y confirmar las spikes de la Fase 0 antes de construir encima.
- Cuando una API de Resolve/OFX no esté clara, mirar los headers y samples que trae Resolve; no inventar nombres de propiedades.
- Comentarios de código en inglés; comunicación con Nico en castellano.
- Commit al cerrar cada fase.
