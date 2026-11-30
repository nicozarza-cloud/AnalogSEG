// AnalogSEG — per-pixel helpers for the temporal FX (trail / video feedback).
// Same portable C subset as seg_math.h (CPU / CUDA / Metal).
#pragma once

#include "seg_math.h"


// Rotate hue by `turns` (1 = full circle) in YIQ space — cheap, no HSV branching.
SEG_FN struct SegF4 seg_hue_rotate(struct SegF4 c, float turns)
{
    float y = 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
    float i = 0.596f * c.x - 0.274f * c.y - 0.322f * c.z;
    float q = 0.211f * c.x - 0.523f * c.y + 0.312f * c.z;
    float a = turns * SEG_TWO_PI;
    float ca = seg_cos(a), sa = seg_sin(a);
    float i2 = i * ca - q * sa;
    float q2 = i * sa + q * ca;
    return f4(y + 0.956f * i2 + 0.621f * q2,
              y - 0.272f * i2 - 0.647f * q2,
              y - 1.106f * i2 + 1.703f * q2, c.w);
}

// Video-feedback echo k: sample `img` through the feedback transform raised to k
// (zoom^k, k*rotation, k*offset about the frame centre). Returns w = 0 outside the frame.
// zoom > 1 makes older echoes larger (camera zoomed into the monitor).
SEG_FN struct SegF4 seg_feedback_tap(SEG_GLOBAL const float* img, int stride, int W, int H, int flipY,
                                     int px, int py, float k, float zoom, float rotDeg, float offX, float offY,
                                     float hueTurns)
{
    const float Hf = (float)H;
    const float fa = (float)W / Hf;
    const float X = ((float)px + 0.5f) / Hf - 0.5f * fa - k * offX;
    const float Y = ((float)py + 0.5f) / Hf - 0.5f + k * offY;    // +offY moves echoes up
    const float a = k * rotDeg * (SEG_TWO_PI / 360.0f);
    const float ca = seg_cos(a), sa = seg_sin(a);
    float zk = 1.0f;
    for (int i = 0; i < 64 && (float)i < k; i++) zk *= zoom;
    // inverse rotation (positive angle = counter-clockwise on screen, y is down)
    const float sx = (X * ca - Y * sa) / zk + 0.5f * fa;
    const float sy = (X * sa + Y * ca) / zk + 0.5f;
    if (sx < 0.0f || sx > fa || sy < 0.0f || sy > 1.0f) return f4(0.0f, 0.0f, 0.0f, 0.0f);
    struct SegF4 c = seg_tap(img, stride, W, H, flipY, sx * Hf - 0.5f, sy * Hf - 0.5f);
    if (hueTurns != 0.0f) c = seg_hue_rotate(c, k * hueTurns);
    c.w = 1.0f;   // marks "inside" for the caller; colour alpha is carried in x..z blend
    return c;
}

// Accumulate one weighted echo into acc. For TB_AVERAGE the caller divides by the weight sum.
SEG_FN struct SegF4 seg_trail_accum(struct SegF4 acc, struct SegF4 e, float w, int blend)
{
    if (blend == TB_LIGHTEN)
        return f4(seg_fmax(acc.x, e.x * w), seg_fmax(acc.y, e.y * w), seg_fmax(acc.z, e.z * w), seg_fmax(acc.w, e.w * w));
    return f4(acc.x + e.x * w, acc.y + e.y * w, acc.z + e.z * w, acc.w + e.w * w);
}

// Tile count of the Multi FX at progress P.progress (same formula as seg_pixel).
SEG_FN float seg_multi_n(struct SegParams P)
{
    float p = seg_sat(P.progress);
    if (P.curve == C_S) p = p * p * (3.0f - 2.0f * p);
    float maxN = seg_clamp(seg_floor(P.fxCycles + 0.5f), 2.0f, 8.0f);
    return 1.0f + seg_floor(tri(p) * (maxN - 1.0f) + 0.5f);
}
