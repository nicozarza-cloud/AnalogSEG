#include "temporal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "render_cpu.h"
#include "temporal_math.h"

namespace {

template <class F>
void parallelRows(int y0, int y1, F&& fn)
{
    const int n = y1 - y0;
    int nt = (int)std::max(1u, std::thread::hardware_concurrency());
    nt = std::max(1, std::min(nt, n / 16 + 1));
    if (nt == 1) { fn(y0, y1); return; }
    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) {
        const int a = y0 + n * i / nt, b = y0 + n * (i + 1) / nt;
        if (b > a) pool.emplace_back([&fn, a, b] { fn(a, b); });
    }
    for (auto& th : pool) th.join();
}

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull)
{
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

}  // namespace

void TemporalEngine::clear()
{
    std::lock_guard<std::mutex> lock(mutex_);
    inputs_.clear();
    bases_.clear();
    bytes_ = 0;
}

void TemporalEngine::storeInputs(int t, const FrameView& cur)
{
    const size_t rowF = (size_t)W_ * 4, n = rowF * H_;
    auto copy = [&](const float* src, int stride) {
        auto b = std::make_shared<Buf>(n);
        for (int y = 0; y < H_; ++y) std::memcpy(b->data() + y * rowF, src + (long)y * stride, rowF * sizeof(float));
        return b;
    };
    auto it = inputs_.find(t);
    if (it != inputs_.end()) bytes_ -= 2 * n * sizeof(float);
    inputs_[t] = Inputs{copy(cur.A, cur.strideA), copy(cur.B, cur.strideB), ++gen_};
    bytes_ += 2 * n * sizeof(float);
    auto bt = bases_.find(t);
    if (bt != bases_.end()) { bytes_ -= n * sizeof(float); bases_.erase(bt); }
}

int TemporalEngine::sourceKey(int tq, const TemporalSettings& ts, int tFirst, int tLast) const
{
    const bool atEnd = ts.cleanEnds && (tq <= tFirst || tq >= tLast);
    if (ts.strobe && ts.strobeN > 1 && !atEnd) {
        const int rel = tq - tFirst;
        const int hold = tFirst + (rel >= 0 ? rel / ts.strobeN : -((-rel + ts.strobeN - 1) / ts.strobeN)) * ts.strobeN;
        // First frame actually seen inside the hold window [hold, tq].
        auto it = inputs_.lower_bound(hold);
        if (it != inputs_.end() && it->first <= tq) return it->first;
        return -1;
    }
    return inputs_.count(tq) ? tq : -1;
}

std::shared_ptr<TemporalEngine::Buf> TemporalEngine::base(int tq, const TemporalSettings& ts, const ParamsAt& paramsAt,
                                                         int tFirst, int tLast, const float* cust, bool forceRender)
{
    const int key = sourceKey(tq, ts, tFirst, tLast);
    if (key < 0) return nullptr;
    const Inputs& in = inputs_.at(key);
    SegParams P = paramsAt(tq);
    P.width = W_; P.height = H_; P.strideA = P.strideB = W_ * 4; P.flipY = flipY_;
    uint64_t h = fnv1a(&P, sizeof P);
    h = fnv1a(&key, sizeof key, h);
    h = fnv1a(&in.gen, sizeof in.gen, h);

    auto it = bases_.find(tq);
    if (!forceRender && it != bases_.end() && it->second.hash == h) return it->second.img;

    const size_t n = (size_t)W_ * H_ * 4;
    auto img = (it != bases_.end() && it->second.img.use_count() == 1) ? it->second.img : std::make_shared<Buf>(n);
    if (it == bases_.end()) bytes_ += n * sizeof(float);
    segRenderCPU(P, in.A->data(), in.B->data(), cust, img->data(), W_ * 4, 0, 0, W_, H_);
    bases_[tq] = Base{h, img};
    stats_.baseRenders++;
    return img;
}

void TemporalEngine::evict(int tNow)
{
    const size_t img = (size_t)W_ * H_ * 4 * sizeof(float);
    while (bytes_ > budget_) {
        // Drop whatever is farthest in time from the frame being rendered.
        int farIn = tNow, farBase = tNow;
        for (auto& kv : inputs_) if (std::abs(kv.first - tNow) > std::abs(farIn - tNow)) farIn = kv.first;
        for (auto& kv : bases_) if (std::abs(kv.first - tNow) > std::abs(farBase - tNow)) farBase = kv.first;
        if (farIn == tNow && farBase == tNow) break;
        if (std::abs(farBase - tNow) >= std::abs(farIn - tNow)) { bases_.erase(farBase); bytes_ -= img; }
        else { inputs_.erase(farIn); bytes_ -= 2 * img; }
    }
}

void TemporalEngine::render(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                            const FrameView& cur, int W, int H, int flipY, const float* cust, float* out, int outStride)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (W != W_ || H != H_ || flipY != flipY_) {
        inputs_.clear(); bases_.clear(); bytes_ = 0;
        W_ = W; H_ = H; flipY_ = flipY;
    }
    stats_ = Stats();
    storeInputs(t, cur);
    const size_t rowF = (size_t)W * 4;

    if (ts.fx == TFX_ECHO_MULTI) {
        // Multi layout at the current progress; tile k shows the sources of t - k*step.
        SegParams P = paramsAt(t);
        P.mode = M_MULTI;
        P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = flipY;
        const float nf = seg_multi_n(P);
        const int n = (int)nf;
        const float Hf = (float)H, fa = (float)W / Hf;
        // Tile index per column / per top-down row, with the same float ops as seg_pixel.
        std::vector<int> colTile(W), rowTile(H);
        for (int x = 0; x < W; ++x) colTile[x] = std::min(n - 1, (int)seg_floor(((float)x + 0.5f) / Hf / fa * nf));
        for (int y = 0; y < H; ++y) rowTile[y] = std::min(n - 1, (int)seg_floor(((float)y + 0.5f) / Hf * nf));
        for (int tj = 0; tj < n; ++tj) {
            const int py0 = int(std::find(rowTile.begin(), rowTile.end(), tj) - rowTile.begin());
            int py1 = py0;
            while (py1 < H && rowTile[py1] == tj) ++py1;
            for (int ti = 0; ti < n; ++ti) {
                const int px0 = int(std::find(colTile.begin(), colTile.end(), ti) - colTile.begin());
                int px1 = px0;
                while (px1 < W && colTile[px1] == ti) ++px1;
                if (px1 <= px0 || py1 <= py0) continue;
                const int k = tj * n + ti;
                int key = sourceKey(t - k * ts.step, ts, tFirst, tLast);
                if (key < 0) {
                    // Missing: use the cached frame closest in time.
                    const int want = t - k * ts.step;
                    key = t;
                    for (auto& kv : inputs_) if (std::abs(kv.first - want) < std::abs(key - want)) key = kv.first;
                    stats_.echoesMissing++;
                } else if (k > 0) {
                    stats_.echoesUsed++;
                }
                const Inputs& in = inputs_.at(key);
                const int ym0 = flipY ? H - py1 : py0, ym1 = flipY ? H - py0 : py1;
                // Render into a packed scratch-free path: segRenderCPU writes straight into out.
                segRenderCPU(P, in.A->data(), in.B->data(), cust, out, outStride, px0, ym0, px1, ym1);
            }
        }
        evict(t);
        return;
    }

    std::shared_ptr<Buf> cb = base(t, ts, paramsAt, tFirst, tLast, cust, true);
    stats_.srcKey = sourceKey(t, ts, tFirst, tLast);

    struct Echo { float k, w; std::shared_ptr<Buf> img; };
    std::vector<Echo> echoes;
    if (ts.fx == TFX_TRAIL || ts.fx == TFX_FEEDBACK) {
        const float p = paramsAt(t).progress;
        const float env = ts.cleanEnds ? std::min(1.0f, std::max(0.0f, (1.0f - p) / 0.2f)) : 1.0f;
        float w = env;
        for (int k = 1; k <= ts.length; ++k) {
            w *= ts.decay;
            if (w < 1.0f / 1024.0f) break;
            auto b = base(t - k * ts.step, ts, paramsAt, tFirst, tLast, cust, false);
            if (!b) { stats_.echoesMissing++; continue; }
            stats_.echoesUsed++;
            echoes.push_back(Echo{(float)k, w, b});
        }
    }

    const float* c = cb->data();
    if (echoes.empty()) {
        for (int y = 0; y < H; ++y) std::memcpy(out + (long)y * outStride, c + y * rowF, rowF * sizeof(float));
        evict(t);
        return;
    }

    const bool fb = ts.fx == TFX_FEEDBACK;
    parallelRows(0, H, [&](int ya, int yb) {
        for (int ym = ya; ym < yb; ++ym) {
            const int py = flipY ? H - 1 - ym : ym;
            float* o = out + (long)ym * outStride;
            for (int x = 0; x < W; ++x) {
                const float* s = c + ym * rowF + x * 4;
                SegF4 acc = f4(s[0], s[1], s[2], s[3]);
                float wsum = 1.0f;
                for (const Echo& e : echoes) {
                    SegF4 v;
                    if (fb) {
                        v = seg_feedback_tap(e.img->data(), W * 4, W, H, flipY, x, py, e.k, ts.fbZoom, ts.fbRotate,
                                             ts.fbOffX, ts.fbOffY, ts.fbHue);
                        if (v.w == 0.0f) continue;
                    } else {
                        const float* q = e.img->data() + ym * rowF + x * 4;
                        v = f4(q[0], q[1], q[2], q[3]);
                    }
                    acc = seg_trail_accum(acc, v, e.w, ts.blend);
                    wsum += e.w;
                }
                if (ts.blend == TB_AVERAGE) acc = scale4(acc, 1.0f / wsum);
                o[x * 4 + 0] = acc.x; o[x * 4 + 1] = acc.y; o[x * 4 + 2] = acc.z; o[x * 4 + 3] = acc.w;
            }
        }
    });
    evict(t);
}
