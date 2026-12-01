// AnalogSEG — POD parameter block shared by CPU, CUDA and Metal renderers.
// Keep it plain C: no pointers, no constructors. Passed by value to kernels.
#pragma once

enum SegMode {
    M_WIPE = 0, M_MIX, M_ADD, M_NAM, M_DIP,
    M_MOSAIC, M_PAINT, M_NEGA, M_PSYCHO, M_KALEIDO, M_MULTI, M_SPIN, M_FLIP, M_PAGE, M_RIPPLE,
    M_COUNT
};

enum SegPattern {
    P_H = 0, P_V, P_BARN_H, P_BARN_V, P_DIAG, P_CORNER, P_BOX, P_DIAMOND, P_CIRCLE, P_CROSS,
    P_CLOCK, P_BLINDS_H, P_BLINDS_V, P_MATRIX, P_STAR, P_HEART, P_LOGO_GROW, P_LOGO_ZOOM, P_GRAD,
    P_COUNT
};

enum SegCurve { C_LIN = 0, C_S = 1 };
enum SegSdStd { SD_PAL = 0, SD_NTSC = 1 };
enum SegCustKind { CUST_NONE = 0, CUST_LOGO = 1, CUST_GRAD = 2 };
enum SegTrailBlend { TB_LIGHTEN = 0, TB_ADD = 1, TB_AVERAGE = 2 };

struct SegParams {
    // --- user parameters (names/defaults mirror AnalogSEG.dctl)
    int   mode;        // SegMode
    int   pattern;     // SegPattern
    int   reverse;
    int   repeats;
    int   curve;       // SegCurve
    int   sdRaster;
    int   sdStd;       // SegSdStd
    float posX, posY;
    float aspect;
    float rotation;    // degrees
    float logoScale;
    float soft;
    float borderW;
    float borderCol[3];
    float dipCol[3];
    float modAmp, modFreq, modDrift;
    float fxAmount, fxCycles;
    float fieldOff;
    float linGamma;    // > 0: mix in linear light, decoding the timeline with this power (0 = off, as the DCTL)

    // --- per-frame
    float progress;    // transition progress [0,1], before curve

    // --- image layout (A, B and output share size)
    int width, height;
    int strideA, strideB;  // in floats (rowBytes / 4)
    int flipY;             // 1: memory row 0 is the bottom of the frame (OFX); 0: top (harness)

    // --- custom map (logo SDF or gradient), values normalised to [0,1]
    int   custKind;    // SegCustKind
    int   custW, custH;
    float custRange;   // logo SDF: stored [0,1] maps to [-range, +range] logo units
    float custMin;     // logo SDF: most negative distance

    // --- per-frame constants filled by seg_prepare() (host side)
    float normMin, normMax;  // pattern value range over the frame perimeter
};

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
// Defaults identical to the DCTL UI defaults.
inline SegParams segDefaultParams()
{
    SegParams p = {};
    p.mode = M_WIPE;
    p.pattern = P_H;
    p.reverse = 0;
    p.repeats = 8;
    p.curve = C_LIN;
    p.sdRaster = 0;
    p.sdStd = SD_PAL;
    p.posX = 0.5f; p.posY = 0.5f;
    p.aspect = 1.0f;
    p.rotation = 0.0f;
    p.logoScale = 0.4f;
    p.soft = 0.0f;
    p.borderW = 0.0f;
    p.borderCol[0] = 0.75f; p.borderCol[1] = 0.75f; p.borderCol[2] = 0.1f;
    p.dipCol[0] = p.dipCol[1] = p.dipCol[2] = 0.0f;
    p.modAmp = 0.0f; p.modFreq = 6.0f; p.modDrift = 0.0f;
    p.fxAmount = 0.5f; p.fxCycles = 4.0f;
    p.fieldOff = 0.0f;
    p.progress = 0.0f;
    p.flipY = 0;
    p.custKind = CUST_NONE;
    p.custW = p.custH = 1;
    p.custRange = 1.0f;
    p.custMin = 0.0f;
    return p;
}
#endif
