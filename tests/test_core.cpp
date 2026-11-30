// Core vs DCTL golden frames. Usage: test_core <golden_dir> <cases.txt> [filter]
// For every case/progress: renders with the CPU core (top-down AND bottom-up/flipped
// memory layout) and compares against the harness PPM in 8-bit.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "render_cpu.h"
#include "seg_params.h"
#include "test_images.h"

static const float kProgress[] = {0.0f, 0.1f, 0.2f, 0.4f, 0.5f, 0.6f, 0.8f, 0.9f, 1.0f};

struct Cust { int kind = 0, w = 1, h = 1; float range = 1, minv = 0; std::vector<float> v; };

static bool loadCust(const std::string& path, Cust& c)
{
    std::ifstream f(path);
    if (!f) return false;
    f >> c.kind >> c.w >> c.h >> c.range >> c.minv;
    c.v.resize((size_t)c.w * c.h);
    for (auto& x : c.v) f >> x;
    return (bool)f;
}

static bool readPPM(const std::string& path, std::vector<unsigned char>& rgb, int& w, int& h)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int mx;
    if (std::fscanf(f, "P6 %d %d %d", &w, &h, &mx) != 3) { std::fclose(f); return false; }
    std::fgetc(f);
    rgb.resize((size_t)w * h * 3);
    size_t n = std::fread(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    return n == rgb.size();
}

static bool setParam(SegParams& P, const std::string& k, const std::string& v)
{
#define I(n) if (k == #n) { P.n = std::atoi(v.c_str()); return true; }
#define F(n) if (k == #n) { P.n = (float)std::atof(v.c_str()); return true; }
#define C3(n) if (k == #n) { return std::sscanf(v.c_str(), "%f,%f,%f", &P.n[0], &P.n[1], &P.n[2]) == 3; }
    I(mode) I(pattern) I(reverse) I(repeats) I(curve) I(sdRaster) I(sdStd)
    F(posX) F(posY) F(aspect) F(rotation) F(logoScale) F(soft) F(borderW)
    F(modAmp) F(modFreq) F(modDrift) F(fxAmount) F(fxCycles) F(fieldOff)
    C3(borderCol) C3(dipCol)
    return false;
}

static float A0[4][TW_ * TH_], B0[4][TW_ * TH_];

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: %s golden_dir cases.txt [filter]\n", argv[0]); return 2; }
    const std::string gdir = argv[1];
    const char* filter = argc > 3 ? argv[3] : nullptr;
    make_test_images(A0, B0);

    const int W = TW_, H = TH_;
    // Interleaved RGBA, top-down and bottom-up copies.
    std::vector<float> A(W * H * 4), B(W * H * 4), Af(W * H * 4), Bf(W * H * 4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 4; ++c) {
                const int i = y * W + x, j = (H - 1 - y) * W + x;
                A[i * 4 + c] = A0[c][i]; B[i * 4 + c] = B0[c][i];
                Af[j * 4 + c] = A0[c][i]; Bf[j * 4 + c] = B0[c][i];
            }

    Cust logo, grad;
    if (!loadCust(gdir + "/cust_logo.txt", logo) || !loadCust(gdir + "/cust_grad.txt", grad)) {
        std::fprintf(stderr, "missing cust_*.txt in %s\n", gdir.c_str());
        return 2;
    }

    std::ifstream cf(argv[2]);
    std::string line;
    int fails = 0, total = 0;
    double worstPsnr = 1e9;
    std::vector<float> out(W * H * 4), outf(W * H * 4);
    std::vector<unsigned char> gold;
    while (std::getline(cf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string name, exe, args;
        std::getline(ss, name, '|');
        std::getline(ss, exe, '|');
        std::getline(ss, args);
        if (filter && name.find(filter) == std::string::npos) continue;

        SegParams P = segDefaultParams();
        std::stringstream as(args);
        std::string kv;
        while (as >> kv) {
            const size_t e = kv.find('=');
            if (!setParam(P, kv.substr(0, e), kv.substr(e + 1))) { std::fprintf(stderr, "bad param %s\n", kv.c_str()); return 2; }
        }
        const Cust* cu = exe == "tl" ? &logo : exe == "tg" ? &grad : nullptr;
        if (cu) { P.custKind = cu->kind; P.custW = cu->w; P.custH = cu->h; P.custRange = cu->range; P.custMin = cu->minv; }
        P.width = W; P.height = H; P.strideA = P.strideB = W * 4;

        int worstBad = 0, worstMax = 0;
        double casePsnr = 1e9;
        for (float p : kProgress) {
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/%s_p%03d.ppm", gdir.c_str(), name.c_str(), (int)std::lround(p * 100));
            int gw, gh;
            if (!readPPM(fn, gold, gw, gh) || gw != W || gh != H) { std::fprintf(stderr, "missing %s\n", fn); return 2; }
            P.progress = p;
            P.flipY = 0;
            segRenderCPU(P, A.data(), B.data(), cu ? cu->v.data() : nullptr, out.data(), W * 4, 0, 0, W, H);
            P.flipY = 1;
            segRenderCPU(P, Af.data(), Bf.data(), cu ? cu->v.data() : nullptr, outf.data(), W * 4, 0, 0, W, H);

            int bad = 0, mx = 0, flipDiff = 0;
            double se = 0;
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const float v = out[(y * W + x) * 4 + c];
                        const float vf = outf[((H - 1 - y) * W + x) * 4 + c];
                        if (v != vf) ++flipDiff;
                        const float q = v < 0 ? 0 : v > 1 ? 1 : v;
                        const int o = (int)(q * 255 + .5f);
                        const int d = std::abs(o - gold[(y * W + x) * 3 + c]);
                        se += (double)d * d;
                        mx = std::max(mx, d);
                        if (d > 2) ++bad;
                    }
            const double mse = se / (W * H * 3);
            const double psnr = mse > 0 ? 10 * std::log10(255.0 * 255.0 / mse) : 99.0;
            casePsnr = std::min(casePsnr, psnr);
            worstBad = std::max(worstBad, bad);
            worstMax = std::max(worstMax, mx);
            // Pass: <=0.1% of samples off by more than 2 levels, and flip path bit-identical.
            const bool ok = bad <= (W * H * 3) / 1000 && flipDiff == 0;
            ++total;
            if (!ok) {
                ++fails;
                std::printf("  FAIL %-18s p=%.1f bad=%d max=%d psnr=%.1f flipDiff=%d\n", name.c_str(), p, bad, mx, psnr, flipDiff);
            }
        }
        worstPsnr = std::min(worstPsnr, casePsnr);
        std::printf("%-18s minPSNR=%5.1f dB  worst(bad>2)=%4d  maxDiff=%3d\n", name.c_str(), casePsnr, worstBad, worstMax);
    }
    std::printf("\n%d/%d frames pass, worst PSNR %.1f dB\n", total - fails, total, worstPsnr);
    return fails ? 1 : 0;
}
