#include "render_cpu.h"

#include <algorithm>
#include <thread>
#include <vector>

#include "seg_math.h"

void segRenderCPU(const SegParams& P, const float* A, const float* B, const float* cust,
                  float* out, int outStride, int x0, int y0, int x1, int y1, int nThreads)
{
    static const float kNoCust[1] = {0.0f};
    const float* cu = cust ? cust : kNoCust;
    SegParams Q = P;
    if (!cust) { Q.custKind = CUST_NONE; Q.custW = Q.custH = 1; }
    seg_prepare(&Q, cu);

    auto rows = [&](int ya, int yb) {
        for (int ym = ya; ym < yb; ++ym) {
            const int py = Q.flipY ? (Q.height - 1 - ym) : ym;
            float* o = out + (long)ym * outStride + x0 * 4;
            for (int x = x0; x < x1; ++x, o += 4) {
                const SegF4 c = seg_pixel(Q, A, B, cu, x, py);
                o[0] = c.x; o[1] = c.y; o[2] = c.z; o[3] = c.w;
            }
        }
    };

    if (nThreads <= 0) nThreads = (int)std::max(1u, std::thread::hardware_concurrency());
    const int n = y1 - y0;
    nThreads = std::max(1, std::min(nThreads, n / 8 + 1));
    if (nThreads == 1) { rows(y0, y1); return; }
    // Interleaved chunks balance FX whose cost varies across the frame.
    const int chunk = 16;
    std::vector<std::thread> pool;
    for (int t = 0; t < nThreads; ++t)
        pool.emplace_back([&, t] {
            for (int ya = y0 + t * chunk; ya < y1; ya += nThreads * chunk) rows(ya, std::min(y1, ya + chunk));
        });
    for (auto& th : pool) th.join();
}
