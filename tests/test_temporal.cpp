// Temporal engine tests on a synthetic moving sequence (no Resolve needed).
// Usage: test_temporal [out_dir]   — writes PPM previews when out_dir is given.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "render_cpu.h"
#include "temporal.h"

static const int W = 320, H = 180, N = 24;   // 24-frame transition, frames 0..23
static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { ++failures; std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Memory is bottom-up (flipY = 1) like OFX. A: blue bg + white vertical bar moving right.
// B: orange bg + green horizontal bar moving down.
static void makeFrame(int t, std::vector<float>& A, std::vector<float>& B)
{
    A.assign(W * H * 4, 0); B.assign(W * H * 4, 0);
    for (int ym = 0; ym < H; ++ym) {
        const int py = H - 1 - ym;
        for (int x = 0; x < W; ++x) {
            float* a = &A[(ym * W + x) * 4];
            float* b = &B[(ym * W + x) * 4];
            const bool barA = std::abs(x - (20 + t * 12)) < 8;
            const bool barB = std::abs(py - (10 + t * 7)) < 6;
            a[0] = barA ? 1 : 0.1f; a[1] = barA ? 1 : 0.15f; a[2] = barA ? 1 : 0.5f; a[3] = 1;
            b[0] = barB ? 0.1f : 0.9f; b[1] = barB ? 1 : 0.45f; b[2] = barB ? 0.2f : 0.1f; b[3] = 1;
        }
    }
}

static SegParams paramsAt(int t, int mode)
{
    SegParams P = segDefaultParams();
    P.mode = mode;
    P.pattern = P_CIRCLE;
    P.borderW = 0.02f;
    P.fxCycles = 1;
    P.progress = (float)t / (N - 1);   // exact endpoints
    return P;
}

static std::vector<float> baseRender(int mode, int tParams, int tSrc)
{
    std::vector<float> A, B, O(W * H * 4);
    makeFrame(tSrc, A, B);
    SegParams P = paramsAt(tParams, mode);
    P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = 1;
    segRenderCPU(P, A.data(), B.data(), nullptr, O.data(), W * 4, 0, 0, W, H);
    return O;
}

static double maxDiff(const std::vector<float>& a, const std::vector<float>& b)
{
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::fabs(a[i] - b[i]));
    return m;
}

static void writePPM(const std::string& dir, const std::string& name, const std::vector<float>& img)
{
    if (dir.empty()) return;
    FILE* f = std::fopen((dir + "/" + name + ".ppm").c_str(), "wb");
    std::fprintf(f, "P6 %d %d 255\n", W, H);
    for (int py = 0; py < H; ++py)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = img[((H - 1 - py) * W + x) * 4 + c];
                v = v < 0 ? 0 : v > 1 ? 1 : v;
                std::fputc((int)(v * 255 + .5f), f);
            }
    std::fclose(f);
}

// Plays frames [from, to] through one engine and returns the outputs.
static std::vector<std::vector<float>> play(TemporalEngine& eng, const TemporalSettings& ts, int mode, int from, int to,
                                            std::vector<TemporalEngine::Stats>* stats = nullptr)
{
    std::vector<std::vector<float>> outs;
    std::vector<float> A, B;
    for (int t = from; t <= to; ++t) {
        makeFrame(t, A, B);
        std::vector<float> O(W * H * 4);
        FrameView fv{A.data(), B.data(), W * 4, W * 4};
        eng.render(t, 0, N - 1, ts, [mode](int tq) { return paramsAt(tq, mode); }, fv, W, H, 1, SegCust{}, O.data(), W * 4);
        outs.push_back(O);
        if (stats) stats->push_back(eng.lastStats());
    }
    return outs;
}

int main(int argc, char** argv)
{
    const std::string dir = argc > 1 ? argv[1] : "";

    {   // None: identical to the plain renderer
        TemporalEngine eng;
        TemporalSettings ts;
        auto o = play(eng, ts, M_WIPE, 0, N - 1);
        for (int t : {0, 7, 23}) CHECK(maxDiff(o[t], baseRender(M_WIPE, t, t)) == 0, "none t=%d differs", t);
    }
    {   // Strobe: frame t uses the sources of the start of its hold window
        TemporalEngine eng;
        TemporalSettings ts; ts.srcTime = ST_STROBE; ts.interval = 4;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        for (int t : {5, 6, 7, 9, 14})
            CHECK(maxDiff(o[t], baseRender(M_MIX, t, t / 4 * 4)) == 0, "strobe t=%d not held at %d", t, t / 4 * 4);
        CHECK(maxDiff(o[23], baseRender(M_MIX, 23, 23)) == 0, "strobe last frame not released (clean ends)");
        ts.cleanEnds = 0;
        TemporalEngine eng2;
        auto o2 = play(eng2, ts, M_MIX, 0, N - 1);
        CHECK(maxDiff(o2[23], baseRender(M_MIX, 23, 20)) == 0, "strobe without clean ends should hold 20 at 23");
        writePPM(dir, "strobe_t06", o[6]);
    }
    {   // Strobe, cold random access: falls back to the current frame, then holds it
        TemporalEngine eng;
        TemporalSettings ts; ts.srcTime = ST_STROBE; ts.interval = 4;
        auto o = play(eng, ts, M_MIX, 9, 11);
        CHECK(maxDiff(o[0], baseRender(M_MIX, 9, 9)) == 0, "cold strobe t=9 should use current");
        CHECK(maxDiff(o[2], baseRender(M_MIX, 11, 9)) == 0, "cold strobe t=11 should hold first seen (9)");
    }
    {   // Trail (lighten) on Spin Zoom
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_TRAIL; ts.length = 6; ts.step = 1; ts.decay = 0.75f; ts.blend = TB_LIGHTEN;
        std::vector<TemporalEngine::Stats> st;
        auto o = play(eng, ts, M_SPIN, 0, N - 1, &st);
        for (int t : {3, 10}) {
            auto b = baseRender(M_SPIN, t, t);
            bool ge = true; int gt = 0;
            for (size_t i = 0; i < b.size(); ++i) { if (o[t][i] < b[i] - 1e-6f) ge = false; if (o[t][i] > b[i] + 1e-3f) ++gt; }
            CHECK(ge, "trail t=%d darker than base", t);
            CHECK(gt > 100, "trail t=%d shows no echo (%d px brighter)", t, gt);
            CHECK(st[t].echoesUsed == std::min(t, 6), "trail t=%d used %d echoes", t, st[t].echoesUsed);
        }
        CHECK(maxDiff(o[23], baseRender(M_SPIN, 23, 23)) == 0, "trail last frame not clean");
        CHECK(st[10].baseRenders == 1, "trail playback re-rendered %d bases (expected 1)", st[10].baseRenders);
        writePPM(dir, "trail_spin_t10", o[10]);

        // Param change while parked: echoes re-rendered from cached inputs.
        TemporalSettings ts2 = ts; ts2.decay = 0.9f;
        std::vector<float> A, B, O(W * H * 4);
        makeFrame(12, A, B);
        FrameView fv{A.data(), B.data(), W * 4, W * 4};
        eng.render(12, 0, N - 1, ts2, [](int tq) { SegParams P = paramsAt(tq, M_SPIN); P.fxCycles = 2; return P; }, fv, W, H, 1,
                   SegCust{}, O.data(), W * 4);
        auto s = eng.lastStats();
        CHECK(s.echoesUsed == 6 && s.baseRenders == 7, "parked param change: used=%d renders=%d", s.echoesUsed, s.baseRenders);
    }
    {   // Trail cold: no history -> plain base, no crash
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_TRAIL;
        std::vector<TemporalEngine::Stats> st;
        auto o = play(eng, ts, M_SPIN, 12, 12, &st);
        CHECK(maxDiff(o[0], baseRender(M_SPIN, 12, 12)) == 0 && st[0].echoesMissing > 0, "cold trail");
    }
    {   // Video feedback with hue shift
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_FEEDBACK; ts.length = 8; ts.decay = 0.8f; ts.fbZoom = 0.9f; ts.fbRotate = 8; ts.fbHue = 0.1f;
        auto o = play(eng, ts, M_WIPE, 0, N - 1);
        CHECK(maxDiff(o[12], baseRender(M_WIPE, 12, 12)) > 0.1, "feedback has no effect");
        CHECK(maxDiff(o[23], baseRender(M_WIPE, 23, 23)) == 0, "feedback last frame not clean");
        writePPM(dir, "feedback_t12", o[12]);
    }
    {   // Echo Multi: tile k shows the sources of t - k*step
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_ECHO_MULTI; ts.step = 2;
        auto o = play(eng, ts, M_WIPE, 0, N - 1);
        const int t = 12;   // p ~ 0.52 -> n = 4 with fxCycles 4
        SegParams P = paramsAt(t, M_MULTI);
        P.fxCycles = 4;
        // paramsAt() uses fxCycles = 1 -> clamps to maxN 2 -> n = 2: tile (1,0) is k = 1 -> sources t-2
        auto ref = baseRender(M_MULTI, t, t - 2);
        const int px = W * 3 / 4, py = H / 4, ym = H - 1 - py;
        double d = 0;
        for (int c = 0; c < 3; ++c) d = std::max(d, (double)std::fabs(o[t][(ym * W + px) * 4 + c] - ref[(ym * W + px) * 4 + c]));
        CHECK(d == 0, "echo multi tile 1 not from t-2 (diff %g)", d);
        CHECK(maxDiff(o[t], baseRender(M_MULTI, t, t)) > 0.1, "echo multi identical to plain multi");
        writePPM(dir, "echo_multi_t12", o[t]);
    }

    {   // Stutter: odd blocks of N frames replay the previous block
        TemporalEngine eng;
        TemporalSettings ts; ts.srcTime = ST_STUTTER; ts.interval = 4;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        CHECK(maxDiff(o[5], baseRender(M_MIX, 5, 1)) == 0, "stutter t=5 should replay 1");
        CHECK(maxDiff(o[9], baseRender(M_MIX, 9, 9)) == 0, "stutter t=9 should be live");
        CHECK(maxDiff(o[14], baseRender(M_MIX, 14, 10)) == 0, "stutter t=14 should replay 10");
        CHECK(TemporalEngine::remapSourceTime(23, ts, 0, 23) == 23, "stutter last frame not clean");
    }
    {   // Rewind: forwards to the middle (11), then backwards
        TemporalEngine eng;
        TemporalSettings ts; ts.srcTime = ST_REWIND;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        CHECK(maxDiff(o[11], baseRender(M_MIX, 11, 11)) == 0, "rewind t=11");
        CHECK(maxDiff(o[15], baseRender(M_MIX, 15, 7)) == 0, "rewind t=15 should show 7");
        CHECK(maxDiff(o[23], baseRender(M_MIX, 23, 23)) == 0, "rewind last frame not clean");
        writePPM(dir, "rewind_t15", o[15]);
    }
    {   // Time Displacement: circle map -> centre is live, corners are length*step frames old
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_TIME_DISPLACE; ts.length = 6; ts.step = 1;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        const int t = 12;
        auto live = baseRender(M_MIX, t, t), old = baseRender(M_MIX, t - 6, t - 6);
        auto px = [&](const std::vector<float>& im, int x, int py) { return &im[((H - 1 - py) * W + x) * 4]; };
        const int cxp = W / 2, cyp = H / 2;
        CHECK(std::memcmp(px(o[t], cxp, cyp), px(live, cxp, cyp), 16) == 0, "time displace centre not live");
        CHECK(std::memcmp(px(o[t], 0, 0), px(old, 0, 0), 16) == 0, "time displace corner not t-6");
        CHECK(maxDiff(o[23], baseRender(M_MIX, 23, 23)) == 0, "time displace last frame not clean");
        writePPM(dir, "time_displace_t12", o[t]);
    }
    {   // Chroma Delay: luma is the live frame's, chroma comes from t-step
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_CHROMA_DELAY; ts.step = 3; ts.chromaShift = 0.02f;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        auto b = baseRender(M_MIX, 12, 12);
        double dy = 0;
        for (int i = 0; i < W * H; ++i) {
            const float* a = &o[12][i * 4]; const float* q = &b[i * 4];
            dy = std::max(dy, (double)std::fabs((0.299f * a[0] + 0.587f * a[1] + 0.114f * a[2]) - (0.299f * q[0] + 0.587f * q[1] + 0.114f * q[2])));
        }
        CHECK(dy < 1e-4, "chroma delay changed luma (%g)", dy);
        CHECK(maxDiff(o[12], b) > 0.05, "chroma delay has no effect");
        CHECK(maxDiff(o[23], baseRender(M_MIX, 23, 23)) < 1e-5, "chroma delay last frame not clean");
        writePPM(dir, "chroma_delay_t12", o[12]);
    }
    {   // Luma Key Trail: only bright echoes persist
        TemporalEngine eng;
        TemporalSettings ts; ts.fx = TFX_LUMA_TRAIL; ts.length = 8; ts.decay = 0.85f; ts.keyThresh = 0.6f; ts.keySoft = 0.05f;
        auto o = play(eng, ts, M_MIX, 0, N - 1);
        auto b = baseRender(M_MIX, 8, 8);
        CHECK(maxDiff(o[8], b) > 0.1, "luma trail has no effect");
        // Bottom rows: B's bar never reached them and A's background is dark -> no key -> unchanged
        // only where no bright echo passed; the white A bar sweeps every column, so test a pixel
        // to the right of all past bar positions instead.
        const int x = 20 + 8 * 12 + 30, ym = 3;
        CHECK(std::memcmp(&o[8][(ym * W + x) * 4], &b[(ym * W + x) * 4], 16) == 0, "luma trail touched a never-bright pixel");
        CHECK(maxDiff(o[23], baseRender(M_MIX, 23, 23)) == 0, "luma trail last frame not clean");
        writePPM(dir, "luma_trail_t08", o[8]);
    }

    std::printf(failures ? "%d temporal checks FAILED\n" : "all temporal checks pass\n", failures);
    return failures ? 1 : 0;
}
