// Metal vs CPU (macOS): every mode x pattern x parameter sets x progress, custom maps,
// and the temporal engine with the Metal backend. Mirrors test_cuda / test_temporal_cuda.
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "custom_map.h"
#include "render_cpu.h"
#include "render_metal.h"
#include "temporal.h"
#include "test_images.h"

static float A0[4][TW_ * TH_], B0[4][TW_ * TH_];

static id<MTLBuffer> shared(id<MTLDevice> d, const std::vector<float>& v)
{
    return [d newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
}
static float* H(id<MTLBuffer> b) { return reinterpret_cast<float*>(b); }
static double psnr(const std::vector<float>& a, const float* b, size_t n)
{
    double se = 0;
    for (size_t i = 0; i < n; ++i) { const double d = a[i] - b[i]; se += d * d; }
    return se > 0 ? 10 * std::log10(1.0 / (se / n)) : 200;
}

int main()
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no Metal device\n"); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    make_test_images(A0, B0);
    const int W = TW_, Hh = TH_, N = W * Hh * 4;
    std::vector<float> A(N), B(N), oc(N);
    for (int i = 0; i < W * Hh; ++i)
        for (int c = 0; c < 4; ++c) { A[i * 4 + c] = A0[c][i]; B[i * 4 + c] = B0[c][i]; }
    id<MTLBuffer> dA = shared(dev, A), dB = shared(dev, B), dO = shared(dev, oc);
    auto sync = [&] { id<MTLCommandBuffer> cb = [q commandBuffer]; [cb commit]; [cb waitUntilCompleted]; };

    struct Var { float soft, border, mod, rot; int rev, sd, curve; float field, lin; };
    const Var vars[] = {{0, 0, 0, 0, 0, 0, 0, 0, 0}, {0.08f, 0.03f, 0.05f, 30, 1, 0, 1, 0, 0},
                        {0.02f, 0.02f, 0, -15, 0, 1, 0, 0.03f, 0}, {0.05f, 0.02f, 0, 10, 0, 0, 0, 0, 2.4f}};
    const float prog[] = {0.0f, 0.15f, 0.4f, 0.5f, 0.73f, 1.0f};
    int total = 0, fails = 0;
    double worst = 1e9;
    for (int mode = 0; mode < M_COUNT; ++mode)
        for (int pat = 0; pat < (mode == M_WIPE ? (int)P_LOGO_GROW : 1); ++pat)
            for (const Var& v : vars)
                for (int flip = 0; flip < 2; ++flip)
                    for (float pr : prog) {
                        SegParams P = segDefaultParams();
                        P.mode = mode; P.pattern = pat; P.soft = v.soft; P.borderW = v.border; P.modAmp = v.mod;
                        P.rotation = v.rot; P.reverse = v.rev; P.sdRaster = v.sd; P.curve = v.curve;
                        P.fieldOff = v.field; P.linGamma = v.lin;
                        P.posX = 0.4f; P.posY = 0.55f; P.progress = pr;
                        P.width = W; P.height = Hh; P.strideA = P.strideB = W * 4; P.flipY = flip;
                        segRenderCPU(P, A.data(), B.data(), nullptr, oc.data(), W * 4, 0, 0, W, Hh, 1);
                        if (!segRenderMetal(P, H(dA), H(dB), nullptr, nullptr, H(dO), W * 4, 0, 0, W, Hh, q)) {
                            printf("Metal failed: %s\n", segMetalLastError()); return 1;
                        }
                        sync();
                        const double ps = psnr(oc, (const float*)dO.contents, N);
                        ++total; worst = std::fmin(worst, ps);
                        if (ps < 60) { ++fails; printf("FAIL mode=%d pat=%d var=%d flip=%d p=%.2f psnr=%.1f\n",
                                                       mode, pat, int(&v - vars), flip, pr, ps); }
                    }

    // Custom maps (logo SDF / gradient) through SegMetalMap.
    {
        LoadedImage im;
        im.w = 200; im.h = 120; im.rgba.assign(im.w * im.h * 4, 1.0f);
        for (int y = 0; y < im.h; ++y)
            for (int x = 0; x < im.w; ++x) {
                const float r = std::hypot(x - 60.0f, y - 60.0f);
                const bool ink = (r < 45 && r > 22) || (x > 120 && x < 150 && y > 15 && y < 105);
                float* p = &im.rgba[(y * im.w + x) * 4];
                p[0] = p[1] = p[2] = ink ? 0.0f : 0.3f + 0.7f * (0.5f + 0.5f * std::sin(x * 0.05f + y * 0.03f));
            }
        CustomMapOptions lo; lo.kind = CUST_LOGO; lo.size = 96; lo.threshold = 0.2f;
        CustomMapOptions go; go.kind = CUST_GRAD; go.size = 96;
        auto logo = buildLogoMap(im, lo), grad = buildGradientMap(im, go);
        SegMetalMap ml, mg;
        const float* dl = ml.ensure(logo->data.data(), logo->data.size(), logo->id, q);
        const float* dg = mg.ensure(grad->data.data(), grad->data.size(), grad->id, q);
        for (int pat : {(int)P_LOGO_GROW, (int)P_LOGO_ZOOM, (int)P_GRAD})
            for (float pr : prog) {
                const CustomMap* m = pat == P_GRAD ? grad.get() : logo.get();
                SegParams P = segDefaultParams();
                P.mode = M_WIPE; P.pattern = pat; P.soft = 0.03f; P.borderW = 0.02f; P.rotation = 20; P.progress = pr;
                P.width = W; P.height = Hh; P.strideA = P.strideB = W * 4; P.flipY = 1;
                m->apply(P);
                segRenderCPU(P, A.data(), B.data(), m->data.data(), oc.data(), W * 4, 0, 0, W, Hh, 1);
                segRenderMetal(P, H(dA), H(dB), m->data.data(), pat == P_GRAD ? dg : dl, H(dO), W * 4, 0, 0, W, Hh, q);
                sync();
                const double ps = psnr(oc, (const float*)dO.contents, N);
                ++total; worst = std::fmin(worst, ps);
                if (ps < 60) { ++fails; printf("FAIL custom pat=%d p=%.2f psnr=%.1f\n", pat, pr, ps); }
            }
    }
    printf("render: %d/%d pass, worst PSNR %.1f dB\n", total - fails, total, worst);

    // Temporal engine: Metal backend vs CPU backend over a moving sequence.
    const int T = 24;
    auto frame = [&](int t, std::vector<float>& a, std::vector<float>& b) {
        a.assign(N, 0); b.assign(N, 0);
        for (int ym = 0; ym < Hh; ++ym)
            for (int x = 0; x < W; ++x) {
                const int py = Hh - 1 - ym;
                float* pa = &a[(ym * W + x) * 4];
                float* pb = &b[(ym * W + x) * 4];
                const bool barA = std::abs(x - (20 + t * 12)) < 8, barB = std::abs(py - (10 + t * 7)) < 6;
                pa[0] = barA ? 1 : 0.1f; pa[1] = barA ? 1 : 0.15f; pa[2] = barA ? 1 : 0.5f; pa[3] = 1;
                pb[0] = barB ? 0.1f : 0.9f; pb[1] = barB ? 1 : 0.45f; pb[2] = barB ? 0.2f : 0.1f; pb[3] = 1;
            }
    };
    struct TCase { const char* name; int fx, src, mode, blend; };
    const TCase tcases[] = {
        {"trail", TFX_TRAIL, ST_NORMAL, M_WIPE, TB_LIGHTEN}, {"trail_avg", TFX_TRAIL, ST_NORMAL, M_SPIN, TB_AVERAGE},
        {"feedback", TFX_FEEDBACK, ST_NORMAL, M_SPIN, TB_ADD}, {"echo_multi", TFX_ECHO_MULTI, ST_NORMAL, M_WIPE, 0},
        {"luma_trail", TFX_LUMA_TRAIL, ST_NORMAL, M_MIX, 0}, {"time_displace", TFX_TIME_DISPLACE, ST_NORMAL, M_WIPE, 0},
        {"chroma_delay", TFX_CHROMA_DELAY, ST_NORMAL, M_MIX, 0}, {"strobe", TFX_NONE, ST_STROBE, M_SPIN, 0},
        {"rewind_luma", TFX_LUMA_TRAIL, ST_REWIND, M_MIX, 0},
    };
    int tfails = 0;
    std::vector<float> a, b;
    for (const TCase& c : tcases) {
        TemporalSettings ts;
        ts.fx = c.fx; ts.srcTime = c.src; ts.blend = c.blend; ts.length = 6; ts.interval = 3;
        ts.fbHue = 0.05f; ts.chromaShift = 0.01f; ts.keyThresh = 0.5f;
        TemporalEngine cpu, gpu;
        gpu.useBackend(makeMetalTemporalBackend());
        double maxd = 0;
        for (int t = 0; t < T; ++t) {
            frame(t, a, b);
            auto pa = [&](int tq) {
                SegParams P = segDefaultParams();
                P.mode = c.mode; P.pattern = P_CIRCLE; P.borderW = 0.02f; P.fxCycles = 1;
                P.progress = (float)tq / (T - 1);
                return P;
            };
            cpu.render(t, 0, T - 1, ts, pa, FrameView{a.data(), b.data(), W * 4, W * 4}, W, Hh, 1, SegCust{}, oc.data(), W * 4);
            id<MTLBuffer> ga = shared(dev, a), gb = shared(dev, b);
            gpu.render(t, 0, T - 1, ts, pa, FrameView{H(ga), H(gb), W * 4, W * 4}, W, Hh, 1, SegCust{}, H(dO), W * 4, q);
            sync();
            const float* go = (const float*)dO.contents;
            for (int i = 0; i < N; ++i) maxd = std::fmax(maxd, std::fabs(oc[i] - go[i]));
            [ga release]; [gb release];
        }
        const bool ok = maxd < 2e-3;
        tfails += !ok;
        printf("temporal %-14s max diff %.2e %s\n", c.name, maxd, ok ? "ok" : "FAIL");
    }
    printf((fails || tfails) ? "FAILED\n" : "all pass\n");
    return (fails || tfails) ? 1 : 0;
}
