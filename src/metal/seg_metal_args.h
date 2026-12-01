// AnalogSEG — kernel argument blocks shared by the Metal host code and the MSL kernels.
// Plain C, 4-byte members only, so host and shader layouts match.
#pragma once

struct SegMWin {         // seg_pixel over a memory-row window
    int x0, y0, x1, y1;
    int outStride;       // floats
};

struct SegMFrame {       // full-frame combine stages / copies
    int W, H, flipY;
    int outStride;       // floats
    int srcStride;       // floats (copy)
    int feedback, blend;
    float a, b, c, d, e, f;   // stage-specific scalars (see the kernels)
};
