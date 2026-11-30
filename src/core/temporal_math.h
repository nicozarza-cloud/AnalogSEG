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

// ================================================================ combine stages
// One pixel of each temporal combine stage, shared by the CPU and CUDA backends.
// Images are packed W x H RGBA (stride W*4 floats) in the frame's memory orientation;
// (x, ym) is the memory position, py the top-down row.

#define SEG_MAX_ECHOES 32

struct SegEchoes {
    SEG_GLOBAL const float* img[SEG_MAX_ECHOES];
    float k[SEG_MAX_ECHOES];   // echo age (frames / step)
    float w[SEG_MAX_ECHOES];   // weight
    int n;
};

SEG_FN struct SegF4 seg_px(SEG_GLOBAL const float* img, int W, int x, int ym)
{
    SEG_GLOBAL const float* q = img + ((long)ym * W + x) * 4;
    return f4(q[0], q[1], q[2], q[3]);
}

SEG_FN struct SegF4 seg_yiq(struct SegF4 c)
{
    return f4(0.299f * c.x + 0.587f * c.y + 0.114f * c.z, 0.596f * c.x - 0.274f * c.y - 0.322f * c.z,
              0.211f * c.x - 0.523f * c.y + 0.312f * c.z, c.w);
}
SEG_FN struct SegF4 seg_rgb_from_yiq(struct SegF4 v)
{
    return f4(v.x + 0.956f * v.y + 0.621f * v.z, v.x - 0.272f * v.y - 0.647f * v.z, v.x - 1.106f * v.y + 1.703f * v.z, v.w);
}

// Time Displacement: level j = round(map * levels), lv.img[j] = base of t - j*step.
SEG_FN struct SegF4 seg_td_pixel(struct SegParams Pm, SEG_GLOBAL const float* cust, struct SegEchoes lv, float levels,
                                 int W, int x, int ym, int py)
{
    const float w = seg_pattern_map(Pm, cust, x, py);
    float jf = seg_floor(w * levels + 0.5f);
    int j = (int)jf;
    if (j < 0) j = 0;
    if (j > lv.n - 1) j = lv.n - 1;
    return seg_px(lv.img[j], W, x, ym);
}

// Chroma Delay: add the YIQ chroma difference of the delayed frame (shifted by shiftPx).
SEG_FN struct SegF4 seg_chroma_delay_pixel(SEG_GLOBAL const float* cur, SEG_GLOBAL const float* dl, int W, int H,
                                           int flipY, float shiftPx, float env, int x, int ym, int py)
{
    const struct SegF4 cc = seg_px(cur, W, x, ym);
    const struct SegF4 dd = seg_tap(dl, W * 4, W, H, flipY, (float)x - shiftPx, (float)py);
    const struct SegF4 a = seg_yiq(cc);
    const struct SegF4 b = seg_yiq(dd);
    const struct SegF4 dc = seg_rgb_from_yiq(f4(0.0f, (b.y - a.y) * env, (b.z - a.z) * env, 0.0f));
    return f4(cc.x + dc.x, cc.y + dc.y, cc.z + dc.z, cc.w);
}

// Luma Key Trail: bright parts of each echo keyed over the frame, oldest first;
// the current frame's own bright parts on top.
SEG_FN struct SegF4 seg_luma_trail_pixel(SEG_GLOBAL const float* cur, struct SegEchoes e, float k0, float k1, int W,
                                         int x, int ym)
{
    const struct SegF4 cc = seg_px(cur, W, x, ym);
    struct SegF4 acc = cc;
    for (int i = e.n - 1; i >= 0; --i) {
        const struct SegF4 v = seg_px(e.img[i], W, x, ym);
        acc = lerp4(acc, v, e.w[i] * smooth01(k0, k1, luma709(v)));
    }
    return lerp4(acc, cc, smooth01(k0, k1, luma709(cc)));
}

// Trail / Video Feedback accumulation.
SEG_FN struct SegF4 seg_trail_pixel(SEG_GLOBAL const float* cur, struct SegEchoes e, int feedback, int blend, float fbZoom,
                                    float fbRotate, float fbOffX, float fbOffY, float fbHue, int W, int H, int flipY,
                                    int x, int ym, int py)
{
    struct SegF4 acc = seg_px(cur, W, x, ym);
    float wsum = 1.0f;
    for (int i = 0; i < e.n; ++i) {
        struct SegF4 v;
        if (feedback) {
            v = seg_feedback_tap(e.img[i], W * 4, W, H, flipY, x, py, e.k[i], fbZoom, fbRotate, fbOffX, fbOffY, fbHue);
            if (v.w == 0.0f) continue;
        } else {
            v = seg_px(e.img[i], W, x, ym);
        }
        acc = seg_trail_accum(acc, v, e.w[i], blend);
        wsum += e.w[i];
    }
    if (blend == TB_AVERAGE) acc = scale4(acc, 1.0f / wsum);
    return acc;
}
