# Fase 0 — resultados (Resolve 21.2.0.6, Linux, 2026-11-30)

| Spike | Resultado |
|---|---|
| Plugin mínimo | Aparece en Effects → OpenFX → Transitions → AnalogSEG. Host `DaVinciResolve`, `temporalClipAccess=1`, `sequentialRender=0`. |
| From/To | `SourceFrom` = clip saliente, `SourceTo` = entrante (el swap del sample de BMD no hace falta). |
| Tiempo | Local a la transición: `t ∈ [0, N-1]`. Rangos de clip `[0, N-1]`. `Transition = (t+0.5)/N` → nunca 0 ni 1 exactos. |
| Acceso temporal | **No hay.** `fetchImage(t±k)` devuelve "ok" pero con el contenido del frame actual (verificado por medias de color). `getFramesNeeded` nunca se llama. |
| Buffers | float RGBA, `rowBytes = width*16`, bounds desde (0,0). **Filas de abajo arriba** (fila 0 = abajo; verificado con still exportado). El DCTL usa Y hacia abajo → `Y_dctl = H-1-y`. |
| GPU | No probado aún (la spike no declara CUDA). Fase 2. |
| Bucle de pruebas | `AddRenderJob` vía script devolvió vacío; `ExportCurrentFrameAsStill` desde la página Color sí funciona → `tools/resolve_still.py`. |

## Consecuencias de diseño
- Mapear progreso: `p = sat((Transition*N - 0.5)/(N-1))` para tener A puro en el primer frame y B puro en el último (opcional, checkbox "Exact endpoints").
- FX temporales: caché de frames dentro del plugin (por instancia), dependiente del orden de render. Pendiente de validar en Deliver.
