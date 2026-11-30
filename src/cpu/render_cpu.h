// AnalogSEG — multithreaded CPU reference renderer.
#pragma once
#include "seg_params.h"

// Renders memory rows [y0, y1) and columns [x0, x1) of `out` (interleaved RGBA float,
// outStride floats per row). Rows are interpreted bottom-up when P.flipY is set.
// A/B/out share P.width x P.height. `cust` may be null when P.custKind == CUST_NONE.
void segRenderCPU(const SegParams& P, const float* A, const float* B, const float* cust,
                  float* out, int outStride, int x0, int y0, int x1, int y1, int nThreads = 0);
