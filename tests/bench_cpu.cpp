// CPU render timing at a given resolution: bench_cpu [W H]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "render_cpu.h"
int main(int argc, char** argv)
{
    const int W = argc > 2 ? atoi(argv[1]) : 3840, H = argc > 2 ? atoi(argv[2]) : 2160;
    std::vector<float> A((size_t)W * H * 4, 0.3f), B((size_t)W * H * 4, 0.7f), O((size_t)W * H * 4);
    struct { const char* n; int mode, pat; } cases[] = {
        {"mix", M_MIX, 0}, {"wipe H", M_WIPE, P_H}, {"star", M_WIPE, P_STAR}, {"heart", M_WIPE, P_HEART},
        {"page", M_PAGE, 0}, {"kaleido", M_KALEIDO, 0}, {"spin", M_SPIN, 0}};
    for (auto& c : cases) {
        SegParams P = segDefaultParams();
        P.mode = c.mode; P.pattern = c.pat; P.progress = 0.45f; P.borderW = 0.02f;
        P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = 1;
        segRenderCPU(P, A.data(), B.data(), nullptr, O.data(), W * 4, 0, 0, W, H);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) segRenderCPU(P, A.data(), B.data(), nullptr, O.data(), W * 4, 0, 0, W, H);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
        printf("%-8s %7.1f ms\n", c.n, ms);
    }
}
