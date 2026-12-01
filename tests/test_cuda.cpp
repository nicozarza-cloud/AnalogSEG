// CUDA vs CPU: every mode x pattern x a few parameter sets x progress values,
// both memory orientations. Pass = PSNR >= 60 dB per frame.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "custom_map.h"
#include "render_cpu.h"
#include "render_cuda.h"
#include "test_images.h"

static float A0[4][TW_ * TH_], B0[4][TW_ * TH_];

int main()
{
    make_test_images(A0, B0);
    const int W = TW_, H = TH_, N = W * H * 4;
    std::vector<float> A(N), B(N), oc(N), og(N);
    for (int i = 0; i < W * H; ++i)
        for (int c = 0; c < 4; ++c) { A[i * 4 + c] = A0[c][i]; B[i * 4 + c] = B0[c][i]; }
    float *dA, *dB, *dO;
    if (cudaMalloc(&dA, N * 4) || cudaMalloc(&dB, N * 4) || cudaMalloc(&dO, N * 4)) { printf("no CUDA device\n"); return 1; }
    cudaMemcpy(dA, A.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), N * 4, cudaMemcpyHostToDevice);

    struct Var { float soft, border, mod, rot; int rev, sd, curve; float field; float lin; };
    const Var vars[] = {{0, 0, 0, 0, 0, 0, 0, 0, 0}, {0.08f, 0.03f, 0.05f, 30, 1, 0, 1, 0, 0},
                        {0.02f, 0.02f, 0, -15, 0, 1, 0, 0.03f, 0}, {0.05f, 0.02f, 0, 10, 0, 0, 0, 0, 2.4f}};
    const float prog[] = {0.0f, 0.15f, 0.4f, 0.5f, 0.73f, 1.0f};
    int total = 0, fails = 0;
    double worst = 1e9;
    for (int mode = 0; mode < M_COUNT; ++mode)
        for (int pat = 0; pat < (mode == M_WIPE ? (int)P_COUNT : 1); ++pat)
            for (const Var& v : vars)
                for (int flip = 0; flip < 2; ++flip)
                    for (float pr : prog) {
                        SegParams P = segDefaultParams();
                        P.mode = mode; P.pattern = pat; P.soft = v.soft; P.borderW = v.border; P.modAmp = v.mod;
                        P.rotation = v.rot; P.reverse = v.rev; P.sdRaster = v.sd; P.curve = v.curve; P.fieldOff = v.field; P.linGamma = v.lin;
                        P.posX = 0.4f; P.posY = 0.55f; P.progress = pr;
                        P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = flip;
                        segRenderCPU(P, A.data(), B.data(), nullptr, oc.data(), W * 4, 0, 0, W, H, 1);
                        if (!segRenderCUDA(P, dA, dB, nullptr, nullptr, dO, W * 4, 0, 0, W, H, nullptr)) {
                            printf("launch failed: %s\n", segCudaLastError()); return 1;
                        }
                        cudaMemcpy(og.data(), dO, N * 4, cudaMemcpyDeviceToHost);
                        double se = 0; int bad = 0;
                        for (int i = 0; i < N; ++i) { double d = oc[i] - og[i]; se += d * d; if (std::fabs(d) > 0.05) ++bad; }
                        const double mse = se / N;
                        const double psnr = mse > 0 ? 10 * std::log10(1.0 / mse) : 200;
                        ++total;
                        worst = std::fmin(worst, psnr);
                        if (psnr < 60) {
                            ++fails;
                            printf("FAIL mode=%d pat=%d var=%d flip=%d p=%.2f psnr=%.1f bad=%d\n", mode, pat,
                                   int(&v - vars), flip, pr, psnr, bad);
                        }
                    }
    // Linear light: a 50% Mix must equal ((a^g + b^g) / 2)^(1/g).
    {
        SegParams P = segDefaultParams();
        P.mode = M_MIX; P.progress = 0.5f; P.linGamma = 2.4f;
        P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = 0;
        segRenderCPU(P, A.data(), B.data(), nullptr, oc.data(), W * 4, 0, 0, W, H, 1);
        double m = 0;
        for (int i = 0; i < N; ++i) {
            if (i % 4 == 3) continue;
            const double e = std::pow(0.5 * (std::pow(A[i], 2.4) + std::pow(B[i], 2.4)), 1 / 2.4);
            m = std::fmax(m, std::fabs(e - oc[i]));
        }
        ++total;
        if (m > 1e-4) { ++fails; printf("FAIL linear mix: max err %.2e\n", m); }
    }

    // Custom maps: logo SDF and gradient built from a synthetic image, uploaded to the device.
    {
        LoadedImage im;
        im.w = 200; im.h = 120; im.rgba.assign(im.w * im.h * 4, 1.0f);
        for (int y = 0; y < im.h; ++y)
            for (int x = 0; x < im.w; ++x) {
                const float r = std::hypot(x - 60.0f, y - 60.0f);
                const bool ink = (r < 45 && r > 22) || (x > 120 && x < 150 && y > 15 && y < 105);
                float* p = &im.rgba[(y * im.w + x) * 4];
                p[0] = p[1] = p[2] = ink ? 0.0f : 1.0f;
                if (!ink) { p[0] = (float)x / im.w; p[1] = (float)y / im.h; p[2] = 1.0f; }   // gradient source
                if (!ink) p[0] = p[1] = p[2] = 0.3f + 0.7f * (0.5f + 0.5f * std::sin(x * 0.05f + y * 0.03f));
            }
        CustomMapOptions lo; lo.kind = CUST_LOGO; lo.size = 96; lo.threshold = 0.2f;
        CustomMapOptions go; go.kind = CUST_GRAD; go.size = 96;
        auto logo = buildLogoMap(im, lo), grad = buildGradientMap(im, go);
        if (!logo || !grad) { printf("custom map build failed\n"); return 1; }
        SegCudaMap dl, dg;
        const float* dLogo = dl.ensure(logo->data.data(), logo->data.size(), logo->id, nullptr);
        const float* dGrad = dg.ensure(grad->data.data(), grad->data.size(), grad->id, nullptr);
        const int pats[] = {P_LOGO_GROW, P_LOGO_ZOOM, P_GRAD};
        for (int pat : pats)
            for (float pr : prog) {
                const CustomMap* m = pat == P_GRAD ? grad.get() : logo.get();
                const float* dm = pat == P_GRAD ? dGrad : dLogo;
                SegParams P = segDefaultParams();
                P.mode = M_WIPE; P.pattern = pat; P.soft = 0.03f; P.borderW = 0.02f; P.rotation = 20;
                P.progress = pr; P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = 1;
                m->apply(P);
                segRenderCPU(P, A.data(), B.data(), m->data.data(), oc.data(), W * 4, 0, 0, W, H, 1);
                segRenderCUDA(P, dA, dB, m->data.data(), dm, dO, W * 4, 0, 0, W, H, nullptr);
                cudaMemcpy(og.data(), dO, N * 4, cudaMemcpyDeviceToHost);
                double se = 0;
                for (int i = 0; i < N; ++i) { double d = oc[i] - og[i]; se += d * d; }
                const double psnr = se > 0 ? 10 * std::log10(1.0 / (se / N)) : 200;
                ++total;
                worst = std::fmin(worst, psnr);
                if (psnr < 60) { ++fails; printf("FAIL custom pat=%d p=%.2f psnr=%.1f\n", pat, pr, psnr); }
            }
    }
    printf("%d/%d pass, worst PSNR %.1f dB\n", total - fails, total, worst);
    cudaFree(dA); cudaFree(dB); cudaFree(dO);
    return fails ? 1 : 0;
}
