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

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

struct Yiq { float y, i, q; };
inline Yiq toYiq(const SegF4& c)
{
    return {0.299f * c.x + 0.587f * c.y + 0.114f * c.z, 0.596f * c.x - 0.274f * c.y - 0.322f * c.z,
            0.211f * c.x - 0.523f * c.y + 0.312f * c.z};
}
inline SegF4 fromYiq(const Yiq& v, float a)
{
    return f4(v.y + 0.956f * v.i + 0.621f * v.q, v.y - 0.272f * v.i - 0.647f * v.q, v.y - 1.106f * v.i + 1.703f * v.q, a);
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
    if (inputs_.count(t)) bytes_ -= 2 * n * sizeof(float);
    inputs_[t] = Inputs{copy(cur.A, cur.strideA), copy(cur.B, cur.strideB), ++gen_};
    bytes_ += 2 * n * sizeof(float);
    auto bt = bases_.find(t);
    if (bt != bases_.end()) { bytes_ -= n * sizeof(float); bases_.erase(bt); }
}

int TemporalEngine::remapSourceTime(int tq, const TemporalSettings& ts, int tFirst, int tLast)
{
    if (ts.cleanEnds && (tq <= tFirst || tq >= tLast)) return tq;
    const int N = std::max(1, ts.interval);
    switch (ts.srcTime) {
    case ST_STROBE:
        return tFirst + floorDiv(tq - tFirst, N) * N;
    case ST_STUTTER:   // every other block of N frames replays the previous block
        return (floorDiv(tq - tFirst, N) & 1) ? tq - N : tq;
    case ST_REWIND: {  // play to the middle, then run backwards
        const int tm = tFirst + (tLast - tFirst) / 2;
        return tq <= tm ? tq : std::max(tFirst, 2 * tm - tq);
    }
    default:
        return tq;
    }
}

int TemporalEngine::sourceKey(int tq, const TemporalSettings& ts, int tFirst, int tLast, bool fallback) const
{
    const int ts_ = remapSourceTime(tq, ts, tFirst, tLast);
    const bool atEnd = ts.cleanEnds && (tq <= tFirst || tq >= tLast);
    if (ts.srcTime == ST_STROBE && !atEnd) {
        // First frame actually seen inside the hold window [hold, tq].
        auto it = inputs_.lower_bound(ts_);
        if (it != inputs_.end() && it->first <= tq) return it->first;
    } else if (inputs_.count(ts_)) {
        return ts_;
    }
    if (!fallback || inputs_.empty()) return -1;
    int best = inputs_.begin()->first;
    for (auto& kv : inputs_) if (std::abs(kv.first - ts_) < std::abs(best - ts_)) best = kv.first;
    return best;
}

std::shared_ptr<TemporalEngine::Buf> TemporalEngine::base(int tq, const TemporalSettings& ts, const ParamsAt& paramsAt,
                                                         int tFirst, int tLast, const float* cust, bool current)
{
    const int key = sourceKey(tq, ts, tFirst, tLast, current);
    if (key < 0) return nullptr;
    const Inputs& in = inputs_.at(key);
    SegParams P = paramsAt(tq);
    P.width = W_; P.height = H_; P.strideA = P.strideB = W_ * 4; P.flipY = flipY_;
    uint64_t h = fnv1a(&P, sizeof P);
    h = fnv1a(&key, sizeof key, h);
    h = fnv1a(&in.gen, sizeof in.gen, h);

    auto it = bases_.find(tq);
    if (!current && it != bases_.end() && it->second.hash == h) return it->second.img;

    const size_t n = (size_t)W_ * H_ * 4;
    auto img = (it != bases_.end() && it->second.img.use_count() == 1) ? it->second.img : std::make_shared<Buf>(n);
    if (it == bases_.end()) bytes_ += n * sizeof(float);
    segRenderCPU(P, in.A->data(), in.B->data(), cust, img->data(), W_ * 4, 0, 0, W_, H_);
    bases_[tq] = Base{h, img};
    stats_.baseRenders++;
    if (current) stats_.srcKey = key;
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

void TemporalEngine::renderEchoMulti(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                                     const float* cust, float* out, int outStride)
{
    const int W = W_, H = H_;
    // Multi layout at the current progress; tile k shows the sources of t - k*step.
    SegParams P = paramsAt(t);
    P.mode = M_MULTI;
    P.width = W; P.height = H; P.strideA = P.strideB = W * 4; P.flipY = flipY_;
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
            int key = sourceKey(t - k * ts.step, ts, tFirst, tLast, false);
            if (key < 0) {
                key = sourceKey(t - k * ts.step, ts, tFirst, tLast, true);
                stats_.echoesMissing++;
            } else if (k > 0) {
                stats_.echoesUsed++;
            }
            const Inputs& in = inputs_.at(key);
            const int ym0 = flipY_ ? H - py1 : py0, ym1 = flipY_ ? H - py0 : py1;
            segRenderCPU(P, in.A->data(), in.B->data(), cust, out, outStride, px0, ym0, px1, ym1);
        }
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
        renderEchoMulti(t, tFirst, tLast, ts, paramsAt, cust, out, outStride);
        evict(t);
        return;
    }

    std::shared_ptr<Buf> cb = base(t, ts, paramsAt, tFirst, tLast, cust, true);
    const float* c = cb->data();
    const float p = paramsAt(t).progress;
    const float env = ts.cleanEnds ? std::min(1.0f, std::max(0.0f, (1.0f - p) / 0.2f)) : 1.0f;

    auto copyOut = [&](const float* src) {
        for (int y = 0; y < H; ++y) std::memcpy(out + (long)y * outStride, src + y * rowF, rowF * sizeof(float));
    };

    // ------------------------------------------------ Time Displacement
    if (ts.fx == TFX_TIME_DISPLACE) {
        // Level j shows frame t - j*step; the wipe pattern picks the level per pixel.
        const int L = std::max(1, ts.length);
        std::vector<std::shared_ptr<Buf>> lv(L + 1);
        lv[0] = cb;
        for (int j = 1; j <= L; ++j) {
            lv[j] = base(t - j * ts.step, ts, paramsAt, tFirst, tLast, cust, false);
            if (lv[j]) stats_.echoesUsed++;
            else { stats_.echoesMissing++; lv[j] = lv[j - 1]; }   // older than the cache: hold the oldest known
        }
        SegParams Pm = paramsAt(t);
        Pm.width = W; Pm.height = H;
        static const float kNoCust[1] = {0.0f};
        const float* cu = cust ? cust : kNoCust;
        if (!cust) { Pm.custKind = CUST_NONE; Pm.custW = Pm.custH = 1; }
        seg_prepare(&Pm, cu);
        const float levels = (float)L * env;
        parallelRows(0, H, [&](int ya, int yb) {
            for (int ym = ya; ym < yb; ++ym) {
                const int py = flipY ? H - 1 - ym : ym;
                float* o = out + (long)ym * outStride;
                for (int x = 0; x < W; ++x) {
                    const float w = seg_pattern_map(Pm, cu, x, py);
                    const int j = std::min(L, std::max(0, (int)std::lround(w * levels)));
                    std::memcpy(o + x * 4, lv[j]->data() + ym * rowF + x * 4, 4 * sizeof(float));
                }
            }
        });
        evict(t);
        return;
    }

    // ------------------------------------------------ Chroma Delay
    if (ts.fx == TFX_CHROMA_DELAY) {
        std::shared_ptr<Buf> bd = base(t - std::max(1, ts.step), ts, paramsAt, tFirst, tLast, cust, false);
        if (bd) stats_.echoesUsed++; else { stats_.echoesMissing++; bd = cb; }
        const float shiftPx = ts.chromaShift * (float)H * env;
        const float* dl = bd->data();
        parallelRows(0, H, [&](int ya, int yb) {
            for (int ym = ya; ym < yb; ++ym) {
                const int py = flipY ? H - 1 - ym : ym;
                float* o = out + (long)ym * outStride;
                for (int x = 0; x < W; ++x) {
                    const float* s = c + ym * rowF + x * 4;
                    const SegF4 cc = f4(s[0], s[1], s[2], s[3]);
                    const SegF4 dd = seg_tap(dl, W * 4, W, H, flipY, (float)x - shiftPx, (float)py);
                    // Add only the chroma difference: exact passthrough when env = 0, luma untouched.
                    const Yiq a = toYiq(cc), b = toYiq(dd);
                    const SegF4 dc = fromYiq(Yiq{0.0f, (b.i - a.i) * env, (b.q - a.q) * env}, 0.0f);
                    const SegF4 r = f4(cc.x + dc.x, cc.y + dc.y, cc.z + dc.z, cc.w);
                    o[x * 4 + 0] = r.x; o[x * 4 + 1] = r.y; o[x * 4 + 2] = r.z; o[x * 4 + 3] = r.w;
                }
            }
        });
        evict(t);
        return;
    }

    // ------------------------------------------------ echo-based: Trail, Feedback, Luma Key Trail
    struct Echo { float k, w; std::shared_ptr<Buf> img; };
    std::vector<Echo> echoes;
    if (ts.fx == TFX_TRAIL || ts.fx == TFX_FEEDBACK || ts.fx == TFX_LUMA_TRAIL) {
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
    if (echoes.empty()) {
        copyOut(c);
        evict(t);
        return;
    }

    if (ts.fx == TFX_LUMA_TRAIL) {
        // Bright parts of each echo are keyed over the frame, oldest first; the current
        // frame's own bright parts stay on top.
        const float k0 = ts.keyThresh - ts.keySoft, k1 = ts.keyThresh + ts.keySoft + 1e-4f;
        parallelRows(0, H, [&](int ya, int yb) {
            for (int ym = ya; ym < yb; ++ym) {
                float* o = out + (long)ym * outStride;
                for (int x = 0; x < W; ++x) {
                    const float* s = c + ym * rowF + x * 4;
                    const SegF4 cc = f4(s[0], s[1], s[2], s[3]);
                    SegF4 acc = cc;
                    for (int i = (int)echoes.size() - 1; i >= 0; --i) {
                        const float* q = echoes[i].img->data() + ym * rowF + x * 4;
                        const SegF4 e = f4(q[0], q[1], q[2], q[3]);
                        acc = lerp4(acc, e, echoes[i].w * smooth01(k0, k1, luma709(e)));
                    }
                    acc = lerp4(acc, cc, smooth01(k0, k1, luma709(cc)));
                    o[x * 4 + 0] = acc.x; o[x * 4 + 1] = acc.y; o[x * 4 + 2] = acc.z; o[x * 4 + 3] = acc.w;
                }
            }
        });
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
