# AnalogSEG

Plugin **OpenFX de transiciones** para DaVinci Resolve que imita las mesas de mezclas analógicas y los DVE horteras de los 80-90: Grass Valley, Sony, Panasonic MX50, Videonics, Fairlight CVI, Video Toaster, Ampex ADO y Quantel.

Es el port del prototipo DCTL (`reference/AnalogSEG.dctl`), con lo que el DCTL no podía hacer: **efectos temporales** (strobe, estelas, feedback), **logos y mapas desde archivo** y una interfaz organizada.

![Hoja de contactos: patrones y FX de AnalogSEG a lo largo de la transición](reference/preview_v2.png)

- **Plataformas:** Linux x86_64 con render **CUDA**, macOS Apple Silicon con render **Metal** (macOS 13 o superior), y CPU multihilo como referencia y fallback en ambas.
- **Probado con:** DaVinci Resolve Studio 21.2 en Linux (CUDA). El backend Metal pasa los tests de sintaxis pero aún no se ha probado en un Mac.

---

## Compilar e instalar

Requisitos: CMake ≥ 3.18, un compilador C++17 y, para GPU, el CUDA Toolkit 12.x (se busca primero `/usr/local/cuda-12.9`).

```bash
cmake -S . -B build
cmake --build build -j
./tools/install.sh          # copia el bundle a /usr/OFX/Plugins (Linux) o /Library/OFX/Plugins (macOS)
```

En **macOS** hacen falta las Command Line Tools de Xcode (`xcode-select --install`) y CMake (`brew install cmake`). El build es el mismo y genera un bundle arm64 con el render Metal. Antes de abrir Resolve, comprueba Metal con:

```bash
cd build && ctest --output-on-failure      # incluye metal_vs_cpu: Metal contra CPU, render y motor temporal
```

La primera vez, la carpeta de destino necesita permisos (en macOS es `/Library/OFX/Plugins`):

```bash
sudo mkdir -p /usr/OFX/Plugins/AnalogSEG.ofx.bundle
sudo chown -R $USER /usr/OFX/Plugins/AnalogSEG.ofx.bundle
```

Después de instalar hay que **reiniciar Resolve**. El binario se reemplaza por renombrado, así que se puede instalar con Resolve abierto.

> **Si el plugin no aparece:** Resolve guarda en caché los plugins que fallaron al escanearse y no los vuelve a mirar. Cierra Resolve y borra el bloque `<bundle>` de AnalogSEG en `~/.local/share/DaVinciResolve/configs/OFXPluginCacheV2.xml`.

La transición aparece en **Effects → OpenFX → Transitions → AnalogSEG**.

---

## Parámetros

El panel **oculta lo que no aplica** al modo, patrón o efecto temporal elegido.

### Mode
| Parámetro | Qué hace |
|---|---|
| **Preset** | Carga un look clásico (ver abajo). Resetea los parámetros de look; respeta Custom Files, Exact Endpoints y Linear Light. |
| **Mode** | Wipe, Mix, Additive Mix, NAM, Mix through Matte, y el banco de FX: Mosaic, Paint, Nega Flash, Psychedelic, Kaleidoscope, Multi, Spin Zoom, Card Flip, Page Turn, Ripple. |
| **Fader Curve** | Linear o S Curve. |
| **Exact Endpoints** | Fuerza que el primer frame sea A puro y el último B puro. Resolve muestrea el progreso en el centro del frame y, sin esta opción, nunca llega a 0 ni a 1. |
| **Linear Light Mix** / **Timeline Gamma** | Mezcla en luz lineal en vez de sobre los valores del timeline. Las mesas reales mezclaban vídeo con gamma, por eso viene apagado. |

### Pattern (Wipe)
Horizontal, Vertical, Barn Door H/V, Diagonal, Corner Box, Box, Diamond, Circle Iris, Cross, Clock, Blinds H/V, Matrix, Star, Heart, **Logo Grow**, **Logo Zoom** y **Gradient Map**.

Controles: Reverse, Position X/Y, Aspect, Rotation, Repeats (Blinds y Matrix) y Logo Size.

### Custom Files
| Parámetro | Qué hace |
|---|---|
| **Logo File** + **Browse Logo...** | Imagen para Logo Grow y Logo Zoom. La máscara sale del alfa o, si no hay alfa, de la luma (logo oscuro sobre fondo claro). |
| **Logo Threshold** / **Logo Invert** | Nivel de corte de la máscara. Invert sirve para logos claros sobre fondo oscuro. |
| **Gradient File** + **Browse Gradient...** | Mapa en grises para Gradient Map: lo oscuro se revela antes. Usa 16 bit o EXR para rampas suaves. |
| **Gradient Invert** | Invierte el orden de revelado. |
| **Map Resolution** | Lado mayor del SDF o del mapa (512 por defecto). |

- **Formatos:** PNG (8/16 bit), JPG, TGA, PSD, HDR y EXR.
- **Rutas:** el campo admite `~/…`, `$HOME/…`, rutas entre comillas y `file://` (al arrastrar desde el explorador).
- **Botones Browse:** abren el selector del sistema (zenity en Linux).
- **Sin archivo:** Logo cae a Star y Gradient cae a Horizontal.
- **Caché:** el SDF se calcula una vez (EDT a 4× y downsample, igual que `seg_pattern.py`) y se cachea por ruta + fecha de modificación + opciones. Si guardas el archivo encima, se recarga solo.

Hay ejemplos en `samples/`: `logo_SEG.png`, `grad_clouds16.png` y `grad_burst16.png`.

### Edge
Softness, Border Width y Border Color para Wipe, Multi y Spin. Matte Color para Mix through Matte y el fondo de Card Flip.

### Modulation
Ondula el borde del wipe: Amount, Frequency y Drift (cuánto se desplaza la onda con el progreso).

### FX
- **FX Amount:** intensidad del efecto.
- **FX Cycles:** según el modo, número de bandas, segmentos, vueltas o tiles.

### Analog
- **SD Raster Stepping:** los bordes de wipes, Spin, Flip, Page y Multi escalonan en una rejilla 720×576 (PAL) o 720×480 (NTSC). La imagen se sigue muestreando a resolución completa.
- **Field Offset:** el segundo campo se retrasa, en todos los modos. En movimiento salen peines de entrelazado en bordes y contenido.

### Temporal
| Parámetro | Qué hace |
|---|---|
| **Source Time** | *Strobe* (congela las fuentes cada N frames, como el MX50), *Stutter* (los bloques impares repiten el anterior) y *Rewind* (avanza hasta la mitad y retrocede). |
| **Temporal FX** | *Trail / After Image*, *Video Feedback* (zoom, rotación, desplazamiento y tono acumulados por eco), *Echo Multi* (cada tile de Multi es un instante distinto), *Luma Key Trail* (solo deja estela lo claro), *Time Displacement* (el patrón de wipe decide el retraso de cada píxel) y *Chroma Delay* (el color llega tarde y desplazado, como un VHS). |
| **Echoes / Echo Step / Decay / Echo Blend** | Número de ecos, separación en frames, caída por eco y modo de suma (Lighten, Add, Average). Frame Blend = Trail + Average + Decay 1. |
| **Clean Ends** | Apaga el efecto temporal hacia el final para que el último frame sea B puro. |
| **Clear Frame Cache** | Olvida los frames guardados, por ejemplo después de cambiar los clips de debajo. |

> **Cómo funcionan los efectos temporales:** Resolve no deja que una transición pida frames de otros instantes; `fetchImage(t±k)` devuelve el frame actual. Por eso el plugin **guarda los frames que va viendo** (en memoria de GPU con CUDA y Metal, en RAM con CPU; hasta 4 GB) y construye los ecos con ellos.
>
> En la práctica: **reproduce la transición una vez** antes de juzgar el resultado. Un frame suelto al que saltas en frío tiene menos ecos. La reproducción y el Deliver renderizan en orden, así que dan el resultado completo.

---

## Presets

| Preset | Look |
|---|---|
| GVG 100 Star Wipe | Estrella con borde dorado |
| GVG Soft Circle Iris | Iris circular muy suave |
| Sony Heart Wipe | Corazón con borde rosa |
| Clock Wipe | Barrido de reloj |
| Videonics Blinds | Persianas horizontales |
| Wavy Box | Caja con borde ondulado y borde cian |
| SD Interlaced Diamond | Rombo con raster SD y campos |
| MX50 Mosaic | Mosaico por saltos |
| MX50 Strobe Mix | Mezcla con fuentes estroboscópicas |
| MX50 After Image Wipe | Wipe vertical con estela |
| MX50 Multi Strobe | Multi con cada tile en otro instante |
| Toaster Spin Zoom | Squeeze girando con borde |
| Toaster Spin Trail | El mismo con estela |
| ADO Card Flip | Volteo de tarjeta en perspectiva |
| Quantel Page Turn | Paso de página |
| CVI Psychedelic | Colorizado por bandas con feedback arcoíris |
| CVI Kaleidoscope | Caleidoscopio de 6 segmentos |
| Video Feedback Tunnel | Túnel de feedback girando |
| Luma Key Trail Mix | Estela de las altas luces |
| Time Displacement Iris | Anillos temporales |
| VHS Chroma Delay Dip | Fundido a negro con color retrasado |
| Rewind Mix | Mezcla que rebobina |
| Nega Flash Cut | Corte escondido con un flash en negativo |
| Ripple Dissolve | Disolvencia con ondas |
| Logo Grow (needs Logo File) | Crecimiento del logo cargado |

---

## Depuración

Si existe `/tmp/AnalogSEG.log`, el plugin escribe ahí lo que hace: ruta CUDA o CPU, ecos usados y perdidos, mapas custom cargados, presets... Para activarlo, `touch /tmp/AnalogSEG.log`. También se puede elegir otra ruta con la variable `ANALOGSEG_LOG`.

## Tests (sin Resolve)

```bash
cmake --build build --target golden   # una vez: frames dorados del DCTL (usa .venv con numpy/scipy/pillow)
cd build && ctest
```

| Test | Comprueba |
|---|---|
| `core_vs_golden` | El core C++ contra el DCTL compilado en el host: 423 frames, todos por encima de 95 dB. |
| `temporal` | Todos los modos temporales, con resultados exactos. |
| `custom_map_vs_python` | El SDF y el gradiente en C++ contra `seg_pattern.py`. |
| `cuda_vs_cpu` | Todo el render en GPU contra CPU: modos, patrones, raster SD, linear light y mapas custom. |
| `temporal_cuda_vs_cpu` | El motor temporal en VRAM contra el de RAM, incluidos el desalojo y el cambio de stream. |
| `metal_vs_cpu` (macOS) | Render Metal, mapas custom y motor temporal Metal contra CPU. |
| `metal_source_syntax` (Linux) | Comprueba que el código Metal generado se puede compilar. No hay compilador Metal en Linux, así que lo pasa por C++. |

## Estructura

```
src/core/      matemática portable (C subset: C++ / CUDA / Metal): seg_math.h, temporal_math.h, seg_params.h
src/cpu/       render CPU, motor temporal + backend CPU, carga de mapas custom (stb_image, tinyexr)
src/cuda/      kernels CUDA y backend temporal en VRAM
src/metal/     kernels Metal (MSL compilado en runtime) y backend temporal Metal
src/ofx/       plugin OFX (parámetros, presets, visibilidad, dispatch)
tests/         golden, tests y herramientas
reference/     DCTL original, seg_pattern.py, harness
external/      OFX SDK de Resolve, stb_image, tinyexr
```

## Licencia

AnalogSEG se distribuye bajo licencia **MIT** (ver `LICENSE`).

Código de terceros incluido en `external/`, cada uno con su licencia:

| Librería | Licencia |
|---|---|
| OpenFX SDK (copia del de DaVinci Resolve) | BSD-3-Clause, `external/openfx-resolve/Support/LICENSE` |
| stb_image (Sean Barrett) | Dominio público / MIT |
| tinyexr v1.0.10 (Syoyo Fujita) | BSD-3-Clause, cabecera de `tinyexr.h` |
| miniz (Rich Geldreich) | MIT, cabecera de `miniz.h` |
