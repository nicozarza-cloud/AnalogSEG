// Temporal engine, CUDA backend vs CPU backend: the same frame sequence through
// both, every Temporal FX / Source Time mode, plus a tiny VRAM budget (eviction)
// and a stream change mid-sequence. Pass = max abs diff < 2e-3 on every frame.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "temporal.h"
#include "temporal_cuda.h"

static const int W = 320, H = 180, N = 24;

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
    P.mode = mode; P.pattern = P_CIRCLE; P.borderW = 0.02f; P.fxCycles = 1;
    P.progress = (float)t / (N - 1);
    return P;
}

int main()
{
    const size_t n = (size_t)W * H * 4, bytes = n * sizeof(float);
    float *dA, *dB, *dO;
    if (cudaMalloc(&dA, bytes) || cudaMalloc(&dB, bytes) || cudaMalloc(&dO, bytes)) { std::printf("no CUDA\n"); return 1; }
    cudaStream_t s1, s2;
    cudaStreamCreate(&s1); cudaStreamCreate(&s2);

    struct Case { const char* name; int fx, src, mode, blend; size_t budget; };
    const size_t big = size_t(1) << 30, tiny = bytes * 7;   // tiny: ~2 frames of inputs + a base
    const Case cases[] = {
        {"trail", TFX_TRAIL, ST_NORMAL, M_WIPE, TB_LIGHTEN, big},
        {"trail_add", TFX_TRAIL, ST_NORMAL, M_SPIN, TB_ADD, big},
        {"trail_avg", TFX_TRAIL, ST_NORMAL, M_SPIN, TB_AVERAGE, big},
        {"feedback", TFX_FEEDBACK, ST_NORMAL, M_SPIN, TB_ADD, big},
        {"echo_multi", TFX_ECHO_MULTI, ST_NORMAL, M_WIPE, 0, big},
        {"luma_trail", TFX_LUMA_TRAIL, ST_NORMAL, M_MIX, 0, big},
        {"time_displace", TFX_TIME_DISPLACE, ST_NORMAL, M_WIPE, 0, big},
        {"chroma_delay", TFX_CHROMA_DELAY, ST_NORMAL, M_MIX, 0, big},
        {"strobe", TFX_NONE, ST_STROBE, M_SPIN, 0, big},
        {"stutter_trail", TFX_TRAIL, ST_STUTTER, M_WIPE, 0, big},
        {"rewind_luma", TFX_LUMA_TRAIL, ST_REWIND, M_MIX, 0, big},
        {"trail_tiny_budget", TFX_TRAIL, ST_NORMAL, M_WIPE, 0, tiny},
    };
    int fails = 0;
    std::vector<float> A, B, oc(n), og(n);
    for (const Case& c : cases) {
        TemporalSettings ts;
        ts.fx = c.fx; ts.srcTime = c.src; ts.blend = c.blend; ts.length = 6; ts.step = 1; ts.interval = 3;
        ts.fbHue = 0.05f; ts.chromaShift = 0.01f; ts.keyThresh = 0.5f;
        TemporalEngine cpu(c.budget), gpu(c.budget);
        gpu.useBackend(makeCudaTemporalBackend());
        double worst = 0;
        for (int t = 0; t < N; ++t) {
            makeFrame(t, A, B);
            auto pa = [&](int tq) { return paramsAt(tq, c.mode); };
            cpu.render(t, 0, N - 1, ts, pa, FrameView{A.data(), B.data(), W * 4, W * 4}, W, H, 1, SegCust{}, oc.data(), W * 4);
            cudaStream_t s = t < N / 2 ? s1 : s2;   // the host may change streams between renders
            cudaMemcpyAsync(dA, A.data(), bytes, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(dB, B.data(), bytes, cudaMemcpyHostToDevice, s);
            if (!gpu.render(t, 0, N - 1, ts, pa, FrameView{dA, dB, W * 4, W * 4}, W, H, 1, SegCust{}, dO, W * 4, s)) {
                std::printf("  %s t=%d: render failed\n", c.name, t); ++fails; break;
            }
            cudaMemcpyAsync(og.data(), dO, bytes, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            if (!segCudaCheck()) { std::printf("  %s t=%d: CUDA error\n", c.name, t); ++fails; break; }
            double m = 0;
            for (size_t i = 0; i < n; ++i) m = std::fmax(m, std::fabs(oc[i] - og[i]));
            worst = std::fmax(worst, m);
            const auto sc = cpu.lastStats(), sg = gpu.lastStats();
            if (sc.echoesUsed != sg.echoesUsed || sc.echoesMissing != sg.echoesMissing) {
                std::printf("  %s t=%d: stats differ (%d/%d vs %d/%d)\n", c.name, t, sc.echoesUsed, sc.echoesMissing,
                            sg.echoesUsed, sg.echoesMissing);
                ++fails;
            }
        }
        const bool ok = worst < 2e-3;
        if (!ok) ++fails;
        std::printf("%-18s max diff %.2e %s\n", c.name, worst, ok ? "ok" : "FAIL");
    }
    std::printf(fails ? "FAILED\n" : "all pass\n");
    return fails ? 1 : 0;
}
