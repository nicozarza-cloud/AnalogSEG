// AnalogSEG — per-pixel transition math, ported 1:1 from reference/AnalogSEG.dctl.
//
// Written in a C subset that compiles as C++ (CPU), CUDA and (via the macros
// below) Metal. No references, templates or std:: — pointers + POD only.
//
// Coordinates follow the DCTL: pixel (x, y) with y = 0 at the TOP of the frame.
// Buffers are interleaved RGBA float; P.flipY handles bottom-up (OFX) memory.
#pragma once

#include "seg_params.h"

#if defined(__METAL_VERSION__)
  #define SEG_FN      inline
  #define SEG_GLOBAL  device
  #define seg_sin     sin
  #define seg_cos     cos
  #define seg_atan2   atan2
  #define seg_sqrt    sqrt
  #define seg_floor   floor
  #define seg_fabs    fabs
  #define seg_fmax    fmax
  #define seg_fmin    fmin
  #define seg_pow     pow
#else
  #if defined(__CUDACC__)
    #define SEG_FN    static __host__ __device__ __forceinline__
  #else
    #include <math.h>
    #define SEG_FN    static inline
  #endif
  #define SEG_GLOBAL
  #define seg_sin     sinf
  #define seg_cos     cosf
  #define seg_atan2   atan2f
  #define seg_sqrt    sqrtf
  #define seg_floor   floorf
  #define seg_fabs    fabsf
  #define seg_fmax    fmaxf
  #define seg_fmin    fminf
  #define seg_pow     powf
#endif

#define SEG_TWO_PI 6.28318530718f
#define SEG_PI     3.14159265359f

struct SegF2 { float x, y; };
struct SegF4 { float x, y, z, w; };

SEG_FN struct SegF2 f2(float x, float y) { struct SegF2 r; r.x = x; r.y = y; return r; }
SEG_FN struct SegF4 f4(float x, float y, float z, float w) { struct SegF4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }

// ================================================================ helpers
SEG_FN float seg_sat(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
SEG_FN float seg_clamp(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
SEG_FN float fractf_(float x) { return x - seg_floor(x); }
SEG_FN float tri(float p) { return 1.0f - seg_fabs(2.0f * p - 1.0f); }
SEG_FN float smooth01(float e0, float e1, float x)
{
    float t = seg_sat((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
SEG_FN float hash2(float x, float y) { return fractf_(seg_sin(x * 127.1f + y * 311.7f) * 43758.5453f); }

SEG_FN struct SegF4 lerp4(struct SegF4 a, struct SegF4 b, float t)
{
    return f4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}
SEG_FN struct SegF4 scale4(struct SegF4 a, float s) { return f4(a.x * s, a.y * s, a.z * s, a.w * s); }
SEG_FN struct SegF4 shade4(struct SegF4 a, float s) { return f4(a.x * s, a.y * s, a.z * s, a.w); }
SEG_FN float luma709(struct SegF4 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
SEG_FN float poster(float c, float n) { return seg_floor(seg_sat(c) * n * 0.9999f) / (n - 1.0f); }

// ================================================================ image access
// Integer fetch; (x, y) in top-down pixel coords, already in range.
SEG_FN struct SegF4 seg_fetch(SEG_GLOBAL const float* img, int stride, int H, int flipY, int x, int y)
{
    int row = flipY ? (H - 1 - y) : y;
    SEG_GLOBAL const float* p = img + (long)row * stride + x * 4;
    return f4(p[0], p[1], p[2], p[3]);
}

// Bilinear fetch in pixel coordinates (pixel centre = integer), clamped — DCTL tap()
SEG_FN struct SegF4 seg_tap(SEG_GLOBAL const float* img, int stride, int W, int H, int flipY, float x, float y)
{
    x = seg_clamp(x, 0.0f, (float)(W - 1));
    y = seg_clamp(y, 0.0f, (float)(H - 1));
    int x0 = (int)seg_floor(x);
    int y0 = (int)seg_floor(y);
    int x1 = (x0 + 1 < W) ? x0 + 1 : W - 1;
    int y1 = (y0 + 1 < H) ? y0 + 1 : H - 1;
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    struct SegF4 c00 = seg_fetch(img, stride, H, flipY, x0, y0);
    struct SegF4 c10 = seg_fetch(img, stride, H, flipY, x1, y0);
    struct SegF4 c01 = seg_fetch(img, stride, H, flipY, x0, y1);
    struct SegF4 c11 = seg_fetch(img, stride, H, flipY, x1, y1);
    return lerp4(lerp4(c00, c10, fx), lerp4(c01, c11, fx), fy);
}

// ================================================================ custom map
// cust: custW*custH floats in [0,1], row 0 = top.
SEG_FN float custFetch(SEG_GLOBAL const float* cust, int cw, int ch, int x, int y)
{
    x = (x < 0) ? 0 : ((x > cw - 1) ? cw - 1 : x);
    y = (y < 0) ? 0 : ((y > ch - 1) ? ch - 1 : y);
    return cust[y * cw + x];
}

SEG_FN float custSample(SEG_GLOBAL const float* cust, int cw, int ch, float tx, float ty)
{
    float x0 = seg_floor(tx);
    float y0 = seg_floor(ty);
    float fx = tx - x0;
    float fy = ty - y0;
    int ix = (int)x0;
    int iy = (int)y0;
    float a = custFetch(cust, cw, ch, ix, iy);
    float b = custFetch(cust, cw, ch, ix + 1, iy);
    float c = custFetch(cust, cw, ch, ix, iy + 1);
    float d = custFetch(cust, cw, ch, ix + 1, iy + 1);
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

// Signed distance to the logo, in logo units (logo texture height = 1)
SEG_FN float logoSdf(SEG_GLOBAL const float* cust, int cw, int ch, float range, struct SegF2 q)
{
    float halfW = 0.5f * (float)cw / (float)ch;
    float cxq = seg_clamp(q.x, -halfW, halfW);
    float cyq = seg_clamp(q.y, -0.5f, 0.5f);
    float tx = (cxq / (2.0f * halfW) + 0.5f) * (float)cw - 0.5f;
    float ty = (cyq + 0.5f) * (float)ch - 0.5f;
    float s = (custSample(cust, cw, ch, tx, ty) * 2.0f - 1.0f) * range;
    float ex = q.x - cxq;
    float ey = q.y - cyq;
    return s + seg_sqrt(ex * ex + ey * ey);   // continue the field outside the texture
}

// ================================================================ pattern geometry
SEG_FN struct SegF2 patXform(float X, float Y, float cx, float cy, float cr, float sr, float asp)
{
    float dx = X - cx;
    float dy = Y - cy;
    float rx = dx * cr + dy * sr;
    float ry = -dx * sr + dy * cr;
    return f2(rx / asp, ry);
}

// Star: gauge function (scale at which a 5-point star passes through d)
SEG_FN float starGauge(struct SegF2 d)
{
    float r = seg_sqrt(d.x * d.x + d.y * d.y);
    if (r < 1e-6f) return 0.0f;
    float a = seg_atan2(-d.y, d.x) - 0.5f * SEG_PI;   // a point straight up
    float seg = SEG_TWO_PI / 5.0f;
    float th = fractf_(a / seg) * seg;
    if (th > 0.5f * seg) th = seg - th;               // 0 = outer tip, pi/5 = inner notch
    const float ri = 0.382f;
    float e1x = ri * seg_cos(SEG_PI / 5.0f) - 1.0f;
    float e1y = ri * seg_sin(SEG_PI / 5.0f);
    float ux = seg_cos(th);
    float uy = seg_sin(th);
    float t = e1y / (ux * e1y - uy * e1x);
    return r / t;
}

// Heart: gauge via bisection on the implicit (x^2+y^2-1)^3 - x^2 y^3 = 0
SEG_FN float heartGauge(struct SegF2 d)
{
    float r = seg_sqrt(d.x * d.x + d.y * d.y);
    if (r < 1e-6f) return 0.0f;
    float ux = d.x / r;
    float uy = -d.y / r;                              // y up
    float lo = 0.0f;
    float hi = 2.0f;
    for (int i = 0; i < 18; i++) {
        float t = 0.5f * (lo + hi);
        float q = t * t - 1.0f;
        float F = q * q * q - t * t * t * t * t * ux * ux * uy * uy * uy;
        if (F < 0.0f) lo = t; else hi = t;
    }
    return r / (0.5f * (lo + hi));
}

SEG_FN int patKind(int pat)   // 0 linear, 1 radial (min = 0), 2 logo sdf
{
    if (pat == P_H || pat == P_V || pat == P_DIAG || pat == P_CORNER ||
        pat == P_BLINDS_H || pat == P_BLINDS_V) return 0;
    if (pat == P_LOGO_GROW) return 2;
    return 1;
}

// Raw pattern value. Small values are revealed first.
SEG_FN float shapeF(int pat, struct SegF2 d, float ls, SEG_GLOBAL const float* cust, int cw, int ch, float range)
{
    float ax = seg_fabs(d.x);
    float ay = seg_fabs(d.y);
    if (pat == P_H || pat == P_BLINDS_V) return d.x;
    if (pat == P_V || pat == P_BLINDS_H) return d.y;
    if (pat == P_DIAG)    return d.x + d.y;
    if (pat == P_CORNER)  return seg_fmax(d.x, d.y);
    if (pat == P_BARN_H)  return ax;
    if (pat == P_BARN_V)  return ay;
    if (pat == P_BOX)     return seg_fmax(ax, ay);
    if (pat == P_DIAMOND) return ax + ay;
    if (pat == P_CIRCLE)  return seg_sqrt(d.x * d.x + d.y * d.y);
    if (pat == P_CROSS)   return seg_fmin(ax, ay);
    if (pat == P_STAR)    return starGauge(d);
    if (pat == P_HEART)   return heartGauge(d);
    if (pat == P_LOGO_GROW) return logoSdf(cust, cw, ch, range, f2(d.x / ls, d.y / ls)) * ls;
    return 0.0f;
}

SEG_FN float tangentC(int pat, struct SegF2 d)
{
    if (pat == P_H || pat == P_BLINDS_V || pat == P_BARN_H) return d.y;
    if (pat == P_V || pat == P_BLINDS_H || pat == P_BARN_V) return d.x;
    if (pat == P_DIAG)   return (d.x - d.y) * 0.7071f;
    if (pat == P_CORNER) return d.x + d.y;
    if (pat == P_CLOCK)  return seg_sqrt(d.x * d.x + d.y * d.y);
    if (pat == P_MATRIX || pat == P_GRAD) return d.x;
    return seg_atan2(d.y, d.x) / SEG_TWO_PI;   // radial: freq = lobes
}

// Pattern actually used (logo / gradient fall back when no custom map is loaded).
SEG_FN int seg_effective_pattern(struct SegParams P)
{
    int pat = P.pattern;
    if ((pat == P_LOGO_GROW || pat == P_LOGO_ZOOM) && P.custKind != CUST_LOGO) pat = P_STAR;
    if (pat == P_GRAD && P.custKind != CUST_GRAD) pat = P_H;
    return pat;
}

// Per-frame constants. Call once on the host before rendering (all backends).
// Normalise against points around the frame edge so the wipe starts and ends
// exactly at 0 / 1 whatever pos / rot / aspect.
#ifndef __METAL_VERSION__   // host only (thread pointer)
SEG_FN void seg_prepare(struct SegParams* P, SEG_GLOBAL const float* cust)
{
    int pat = seg_effective_pattern(*P);
    if (pat == P_LOGO_ZOOM) pat = P_CIRCLE;   // its wipe doesn't normalise; the map uses a circle
    const float fa = (float)P->width / (float)P->height;
    const float cx = P->posX * fa;
    const float cy = P->posY;
    const float rr = P->rotation * (SEG_TWO_PI / 360.0f);
    const float cr = seg_cos(rr);
    const float sr = seg_sin(rr);
    float fmax = -1e9f;
    float fmin = 1e9f;
    for (int i = 0; i < 16; i++) {
        float t = (float)i * 0.25f;
        float side = seg_floor(t);
        float l = t - side;
        float ex = (side == 0.0f) ? l * fa : ((side == 1.0f) ? fa : ((side == 2.0f) ? (1.0f - l) * fa : 0.0f));
        float ey = (side == 0.0f) ? 0.0f : ((side == 1.0f) ? l : ((side == 2.0f) ? 1.0f : 1.0f - l));
        float fe = shapeF(pat, patXform(ex, ey, cx, cy, cr, sr, P->aspect), P->logoScale, cust, P->custW, P->custH, P->custRange);
        fmax = seg_fmax(fmax, fe);
        fmin = seg_fmin(fmin, fe);
    }
    P->normMin = fmin;
    P->normMax = fmax;
}
#endif

// Wipe reveal value w in [0,1] (small = revealed first) at frame-unit (u*fa, v) — the
// part of seg_pixel shared with the temporal Time Displacement map. `d` is the
// pattern-space position, (cr, sr) the rotation. P_LOGO_ZOOM is mapped by the caller.
SEG_FN float seg_wipe_w(struct SegParams P, SEG_GLOBAL const float* cust, int pat, float u, float v, float p,
                        struct SegF2 d, float cr, float sr)
{
    const int cw = P.custW, ch = P.custH;
    const float fa = (float)P.width / (float)P.height;
    const float Xq = u * fa;
    const float Yq = v;
    const float ls = P.logoScale;
    float w;
    if (pat == P_CLOCK) {
        w = fractf_(seg_atan2(d.x, -d.y) / SEG_TWO_PI);
    } else if (pat == P_MATRIX) {
        float n = (float)P.repeats;
        struct SegF2 q = patXform(Xq, Yq, 0.0f, 0.0f, cr, sr, P.aspect);
        w = seg_fmax(seg_fabs(fractf_(q.x * n) - 0.5f), seg_fabs(fractf_(q.y * n) - 0.5f)) * 2.0f;
    } else if (pat == P_GRAD) {
        w = custSample(cust, cw, ch, u * (float)cw - 0.5f, v * (float)ch - 0.5f);
    } else {
        // Normalise against points around the frame edge so the wipe
        // starts and ends exactly at 0 / 1 whatever pos / rot / aspect.
        float f = shapeF(pat, d, ls, cust, cw, ch, P.custRange);
        float fHi = P.normMax;
        float fLo = P.normMin;
        int kind = patKind(pat);
        if (kind == 1) fLo = 0.0f;
        if (kind == 2) {
            // First 35% of the move draws the logo itself (inside the
            // letters), the rest grows its outline out to the frame edge.
            fLo = P.custMin * ls;
            w = (f < 0.0f) ? 0.35f * (f - fLo) / seg_fmax(-fLo, 1e-6f)
                           : 0.35f + 0.65f * f / seg_fmax(fHi, 1e-6f);
            w = seg_sat(w);
        } else {
            w = seg_sat((f - fLo) / seg_fmax(fHi - fLo, 1e-6f));
        }
        if (pat == P_BLINDS_H || pat == P_BLINDS_V)
            w = fractf_(w * (float)P.repeats * 0.9999f);
    }

    if (P.reverse) w = 1.0f - w;

    if (P.modAmp > 0.0f) {
        float tc = tangentC(pat, d);
        w += P.modAmp * seg_sin(SEG_TWO_PI * (P.modFreq * tc + P.modDrift * p));
        w = (w + P.modAmp) / (1.0f + 2.0f * P.modAmp);
    }
    return w;
}

// ================================================================ linear light
// Sign-preserving power: decode (g) / encode (1/g) timeline values. Alpha untouched.
SEG_FN float seg_spow(float v, float g) { return v >= 0.0f ? seg_pow(v, g) : -seg_pow(-v, g); }
SEG_FN struct SegF4 seg_gamma4(struct SegF4 c, float g)
{
    if (g <= 0.0f) return c;
    return f4(seg_spow(c.x, g), seg_spow(c.y, g), seg_spow(c.z, g), c.w);
}

// ================================================================ entry
// Pixel in the working space: timeline values, or linear light when P.linGamma > 0.
SEG_FN struct SegF4 seg_pixel_core(struct SegParams P,
                              SEG_GLOBAL const float* imgA, SEG_GLOBAL const float* imgB,
                              SEG_GLOBAL const float* cust, int px, int py)
{
    const int Wi = P.width, Hi = P.height;
    const float lg = P.linGamma;
#define TAPA(x, y) seg_gamma4(seg_tap(imgA, P.strideA, Wi, Hi, P.flipY, (x), (y)), lg)
#define TAPB(x, y) seg_gamma4(seg_tap(imgB, P.strideB, Wi, Hi, P.flipY, (x), (y)), lg)
    const int cw = P.custW, ch = P.custH;

    const struct SegF4 A = seg_gamma4(seg_fetch(imgA, P.strideA, Hi, P.flipY, px, py), lg);
    const struct SegF4 B = seg_gamma4(seg_fetch(imgB, P.strideB, Hi, P.flipY, px, py), lg);

    float p = seg_sat(P.progress);
    if (P.curve == C_S) p = p * p * (3.0f - 2.0f * p);

    const float W = (float)Wi;
    const float H = (float)Hi;
    const float fa = W / H;                       // frame aspect
    const float X = ((float)px + 0.5f) / H;       // frame units, height = 1
    const float Y = ((float)py + 0.5f) / H;
    const float cx = P.posX * fa;
    const float cy = P.posY;
    const struct SegF4 Bd = seg_gamma4(f4(P.borderCol[0], P.borderCol[1], P.borderCol[2], 1.0f), lg);
    const struct SegF4 Mt = seg_gamma4(f4(P.dipCol[0], P.dipCol[1], P.dipCol[2], 1.0f), lg);
    const float borderW = P.borderW;
    const float fxAmount = P.fxAmount;
    const float fxCycles = P.fxCycles;
    const int mode = P.mode;

    // ---------------------------------------------- analog raster (SD Raster / Field Offset)
    // Xe/Ye: position quantised to the SD raster (720 x 576/480 cells). Every mode
    // takes its edge/region decisions at (Xe, Ye) and samples the pictures at the
    // exact (X, Y), so window and tile edges stair-step like a real SD DVE while the
    // pictures keep full resolution. The second field lags by Field Offset in every mode.
    float Xe = X;
    float Ye = Y;
    if (P.sdRaster) {
        float lines = (P.sdStd == SD_PAL) ? 576.0f : 480.0f;
        float row = seg_floor(Y * lines);
        Xe = (seg_floor(X / fa * 720.0f) + 0.5f) / 720.0f * fa;
        Ye = (row + 0.5f) / lines;
        if (fractf_(row * 0.5f) > 0.25f) p = seg_sat(p - P.fieldOff);
    }

    // ============================================== classic mixes
    if (mode == M_MIX) return lerp4(A, B, p);

    if (mode == M_ADD || mode == M_NAM) {
        float gA = seg_fmin(1.0f, 2.0f * (1.0f - p));
        float gB = seg_fmin(1.0f, 2.0f * p);
        struct SegF4 a = scale4(A, gA);
        struct SegF4 b = scale4(B, gB);
        if (mode == M_ADD)
            return f4(a.x + b.x, a.y + b.y, a.z + b.z, seg_fmax(A.w, B.w));
        return (luma709(b) > luma709(a)) ? f4(b.x, b.y, b.z, B.w) : f4(a.x, a.y, a.z, A.w);
    }

    if (mode == M_DIP)
        return (p < 0.5f) ? lerp4(A, Mt, p * 2.0f) : lerp4(Mt, B, p * 2.0f - 1.0f);

    // ============================================== hortera FX bank
    if (mode == M_MOSAIC) {                       // Panasonic MX50 "Mosaic"
        float ks = seg_floor(tri(p) * 8.0f + 0.5f) / 8.0f;   // stepped, like the hardware
        float bs = 1.0f + ks * fxAmount * 0.25f * H;
        float bx = (seg_floor((float)px / bs) + 0.5f) * bs - 0.5f;
        float by = (seg_floor((float)py / bs) + 0.5f) * bs - 0.5f;
        return lerp4(TAPA(bx, by), TAPB(bx, by), smooth01(0.45f, 0.55f, p));
    }

    if (mode == M_PAINT) {                        // "Paint" = posterization
        float lv = 2.0f + seg_floor((1.0f - fxAmount) * 6.0f + 0.5f);
        float n = seg_floor(64.0f - tri(p) * (64.0f - lv) + 0.5f);
        struct SegF4 c = lerp4(A, B, smooth01(0.4f, 0.6f, p));
        return f4(poster(c.x, n), poster(c.y, n), poster(c.z, n), c.w);
    }

    if (mode == M_NEGA) {                         // negative flash hides the cut
        float wd = 0.04f + 0.4f * fxAmount;
        float fl = smooth01(0.5f - wd, 0.5f, p) * (1.0f - smooth01(0.5f, 0.5f + wd, p));
        struct SegF4 c = (p < 0.5f) ? A : B;
        return lerp4(c, f4(1.0f - c.x, 1.0f - c.y, 1.0f - c.z, c.w), fl);
    }

    if (mode == M_PSYCHO) {                       // Fairlight CVI-style colourise
        struct SegF4 c = lerp4(A, B, smooth01(0.35f, 0.65f, p));
        float h = luma709(c) * fxCycles + p * 2.0f;
        h = seg_floor(h * 8.0f) / 8.0f;           // banded palette
        struct SegF4 rb = f4(0.5f + 0.5f * seg_cos(SEG_TWO_PI * h),
                             0.5f + 0.5f * seg_cos(SEG_TWO_PI * (h + 0.333f)),
                             0.5f + 0.5f * seg_cos(SEG_TWO_PI * (h + 0.667f)), c.w);
        float k = seg_sat(tri(p) * 2.0f) * seg_sat(fxAmount * 2.0f);
        return lerp4(c, rb, k);
    }

    if (mode == M_KALEIDO) {                      // CVI mirror / kaleidoscope
        float N = seg_fmax(2.0f, seg_floor(fxCycles + 0.5f));
        float dx = X - cx;
        float dy = Y - cy;
        float r = seg_sqrt(dx * dx + dy * dy) * (1.0f - 0.3f * fxAmount * tri(p));
        float a = seg_atan2(dy, dx) + p * SEG_PI * fxAmount;
        float sg = SEG_TWO_PI / N;
        a = fractf_(a / sg) * sg;
        if (a > 0.5f * sg) a = sg - a;
        float kx = (cx + r * seg_cos(a)) * H - 0.5f;
        float ky = (cy + r * seg_sin(a)) * H - 0.5f;
        float m = smooth01(0.4f, 0.6f, p);
        struct SegF4 K = lerp4(TAPA(kx, ky), TAPB(kx, ky), m);
        struct SegF4 Pl = lerp4(A, B, m);
        return lerp4(Pl, K, seg_sat(tri(p) * 2.5f));
    }

    if (mode == M_MULTI) {                        // MX50 "Multi" 1/4, 1/9, 1/16...
        float maxN = seg_clamp(seg_floor(fxCycles + 0.5f), 2.0f, 8.0f);
        float n = 1.0f + seg_floor(tri(p) * (maxN - 1.0f) + 0.5f);
        float ue = Xe / fa * n;
        float ve = Ye * n;
        float ti = seg_floor(ue);                 // tile index from the raster position
        float tj = seg_floor(ve);
        float lu = X / fa * n - ti;               // in-tile position from the exact one
        float lv = Y * n - tj;
        float ts = 0.3f + 0.4f * hash2(ti, tj);
        if (borderW > 0.0f && n > 1.0f) {
            float lw = borderW * 0.25f * H;
            float lue = ue - ti;
            float lve = ve - tj;
            float du = seg_fmin(lue, 1.0f - lue) * W / n;
            float dv = seg_fmin(lve, 1.0f - lve) * H / n;
            if (seg_fmin(du, dv) < lw) return Bd;
        }
        float sx = lu * W - 0.5f;
        float sy = lv * H - 0.5f;
        return (p > ts) ? TAPB(sx, sy) : TAPA(sx, sy);
    }

    if (mode == M_SPIN) {                         // Toaster / DVE squeeze & spin
        float s = 1.0f - p;
        if (s < 1e-4f) return B;
        float ang = p * fxCycles * SEG_TWO_PI;
        float ccx = 0.5f * fa + (cx - 0.5f * fa) * p;
        float ccy = 0.5f + (cy - 0.5f) * p;
        float dx = X - ccx;
        float dy = Y - ccy;
        float ca = seg_cos(-ang);
        float sa = seg_sin(-ang);
        float ax = 0.5f * fa + (dx * ca - dy * sa) / s;
        float ay = 0.5f + (dx * sa + dy * ca) / s;
        float ex = Xe - ccx;                      // window edge test on the raster
        float ey = Ye - ccy;
        float bx = 0.5f * fa + (ex * ca - ey * sa) / s;
        float by = 0.5f + (ex * sa + ey * ca) / s;
        if (bx >= 0.0f && bx <= fa && by >= 0.0f && by <= 1.0f)
            return TAPA(ax * H - 0.5f, ay * H - 0.5f);
        float m = borderW * 0.5f;
        if (bx >= -m && bx <= fa + m && by >= -m && by <= 1.0f + m) return Bd;
        return B;
    }

    if (mode == M_FLIP) {                         // ADO-style card flip with perspective
        float phi = p * SEG_PI;
        float Dc = 1.0f + (1.0f - fxAmount) * 4.0f;
        float x = X - 0.5f * fa;
        float y = Y - 0.5f;
        float cph = seg_cos(phi);
        float sph = seg_sin(phi);
        float xe = Xe - 0.5f * fa;                // card outline tested on the raster
        float dene = cph - xe * sph / Dc;
        if (seg_fabs(dene) < 1e-5f) return Mt;
        float Xce = xe / dene;
        float te = 1.0f + Xce * sph / Dc;
        if (te <= 0.0f || seg_fabs(Xce) > 0.5f * fa || seg_fabs((Ye - 0.5f) * te) > 0.5f) return Mt;
        float den = cph - x * sph / Dc;
        if (seg_fabs(den) < 1e-5f) den = dene;
        float Xc = x / den;
        float t = 1.0f + Xc * sph / Dc;
        float Yc = y * t;
        float sh = 0.55f + 0.45f * seg_fabs(cph);
        if (p < 0.5f) return shade4(TAPA((Xc + 0.5f * fa) * H - 0.5f, (Yc + 0.5f) * H - 0.5f), sh);
        return shade4(TAPB((-Xc + 0.5f * fa) * H - 0.5f, (Yc + 0.5f) * H - 0.5f), sh);
    }

    if (mode == M_PAGE) {                         // DVE page turn (cylinder curl)
        float th = P.rotation * (SEG_TWO_PI / 360.0f);
        float dxr = seg_cos(th);
        float dyr = seg_sin(th);
        float c0 = 0.0f;
        float c1 = fa * dxr;
        float c2 = dyr;
        float c3 = fa * dxr + dyr;
        float smin = seg_fmin(seg_fmin(c0, c1), seg_fmin(c2, c3));
        float smax = seg_fmax(seg_fmax(c0, c1), seg_fmax(c2, c3));
        float R = 0.03f + 0.25f * fxAmount;
        float L = smin + p * (smax + R - smin);
        float s = Xe * dxr + Ye * dyr;           // fold/curl lines on the raster; pages sampled exactly
        float d = s - L;
        if (d < -R) {
            float shadow = smooth01(-R - 0.12f, -R, d);
            return shade4(B, 1.0f - 0.45f * shadow);
        }
        float so;
        const struct SegF4 paper = f4(0.92f, 0.92f, 0.9f, 1.0f);
        if (d >= 0.0f) {
            so = L - (d + SEG_PI * R);            // flap lying back over the page?
            if (so >= smin) {
                struct SegF4 pg = TAPA((X + dxr * (so - s)) * H - 0.5f, (Y + dyr * (so - s)) * H - 0.5f);
                return shade4(lerp4(pg, paper, 0.65f), 0.9f);
            }
            return A;
        }
        float z = -d / R;
        float th1 = seg_atan2(z, seg_sqrt(seg_fmax(0.0f, 1.0f - z * z)));
        float th2 = SEG_PI - th1;
        so = L - th2 * R;                         // upper (back) layer of the curl
        if (so >= smin) {
            struct SegF4 pg = TAPA((X + dxr * (so - s)) * H - 0.5f, (Y + dyr * (so - s)) * H - 0.5f);
            return shade4(lerp4(pg, paper, 0.65f), 0.7f + 0.3f * seg_sin(th1));
        }
        so = L - th1 * R;                         // lower (front) layer
        if (so >= smin) {
            struct SegF4 pg = TAPA((X + dxr * (so - s)) * H - 0.5f, (Y + dyr * (so - s)) * H - 0.5f);
            return shade4(pg, 0.65f + 0.35f * seg_cos(th1));
        }
        return B;
    }

    if (mode == M_RIPPLE) {                       // super-warp ripple
        float dx = X - cx;
        float dy = Y - cy;
        float r = seg_sqrt(dx * dx + dy * dy);
        float amp = fxAmount * 0.04f * tri(p);
        float wv = seg_sin(SEG_TWO_PI * (r * fxCycles * 2.0f - p * 3.0f));
        float ox = (r > 1e-5f) ? dx / r * amp * wv : 0.0f;
        float oy = (r > 1e-5f) ? dy / r * amp * wv : 0.0f;
        float sx = (X + ox) * H - 0.5f;
        float sy = (Y + oy) * H - 0.5f;
        return lerp4(TAPA(sx, sy), TAPB(sx, sy), smooth01(0.3f, 0.7f, p));
    }
#undef TAPA
#undef TAPB

    // ============================================== pattern wipe
    const int pat = seg_effective_pattern(P);

    float u = Xe / fa;                            // raster-quantised when SD Raster is on
    float v = Ye;
    const float Xq = u * fa;
    const float Yq = v;

    const float rr = P.rotation * (SEG_TWO_PI / 360.0f);
    const float cr = seg_cos(rr);
    const float sr = seg_sin(rr);
    struct SegF2 d = patXform(Xq, Yq, cx, cy, cr, sr, P.aspect);
    const float s = seg_fmax(P.soft, 1e-4f);
    const float ls = P.logoScale;
    float kO;
    float kB;

    if (pat == P_LOGO_ZOOM) {
        // Logo scales up from nothing, then dilates to swallow the frame
        float zs = ls * 12.0f * p * p;
        float g = smooth01(0.55f, 1.0f, p) * (fa + 2.5f);
        float e = 1e6f;
        if (zs > 1e-5f) e = logoSdf(cust, cw, ch, P.custRange, f2(d.x / zs, d.y / zs)) * zs - g;
        if (P.reverse) e = -e;   // inverted key: B outside the logo (use with care)
        kO = seg_sat(-e / s);
        kB = seg_sat((-e - borderW) / s);
    } else {
        const float w = seg_wipe_w(P, cust, pat, u, v, p, d, cr, sr);

        const float t = p * (1.0f + s + borderW);
        kO = seg_sat((t - w) / s);
        kB = seg_sat((t - borderW - w) / s);
    }

    struct SegF4 out = lerp4(A, Bd, kO);
    return lerp4(out, B, kB);
}

// Returns the output pixel at (px, py), py = 0 at the top of the frame.
// P must have been through seg_prepare().
SEG_FN struct SegF4 seg_pixel(struct SegParams P,
                              SEG_GLOBAL const float* imgA, SEG_GLOBAL const float* imgB,
                              SEG_GLOBAL const float* cust, int px, int py)
{
    struct SegF4 c = seg_pixel_core(P, imgA, imgB, cust, px, py);
    if (P.linGamma > 0.0f) c = seg_gamma4(c, 1.0f / P.linGamma);
    return c;
}

// Reveal map of the current wipe pattern at pixel (px, py) (top-down), in [0,1].
// Used by Time Displacement. Logo Zoom maps as a circle.
SEG_FN float seg_pattern_map(struct SegParams P, SEG_GLOBAL const float* cust, int px, int py)
{
    const float H = (float)P.height;
    const float fa = (float)P.width / H;
    const float X = ((float)px + 0.5f) / H;
    const float Y = ((float)py + 0.5f) / H;
    float p = seg_sat(P.progress);
    if (P.curve == C_S) p = p * p * (3.0f - 2.0f * p);
    int pat = seg_effective_pattern(P);
    if (pat == P_LOGO_ZOOM) pat = P_CIRCLE;
    const float rr = P.rotation * (SEG_TWO_PI / 360.0f);
    const float cr = seg_cos(rr);
    const float sr = seg_sin(rr);
    struct SegF2 d = patXform(X, Y, P.posX * fa, P.posY, cr, sr, P.aspect);
    return seg_sat(seg_wipe_w(P, cust, pat, X / fa, Y, p, d, cr, sr));
}
