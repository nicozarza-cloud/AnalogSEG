#include "temporal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "temporal_math.h"

namespace {

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull)
{
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

}  // namespace

TemporalEngine::TemporalEngine(size_t budgetBytes) : backend_(makeCpuTemporalBackend()), budget_(budgetBytes) {}

TemporalEngine::~TemporalEngine() { clearLocked(); }

void TemporalEngine::useBackend(std::unique_ptr<TemporalBackend> b)
{
    std::lock_guard<std::mutex> lock(mutex_);
    clearLocked();
    backend_ = std::move(b);
}

void TemporalEngine::clearLocked()
{
    inputs_.clear();
    bases_.clear();
    bytes_ = 0;
}

void TemporalEngine::clear()
{
    std::lock_guard<std::mutex> lock(mutex_);
    clearLocked();
}

TemporalEngine::Buf TemporalEngine::allocImg()
{
    const int tNow = tNow_;
    for (;;) {
        Buf b = backend_->alloc(W_, H_);
        if (b) return b;
        if (!evictOne(tNow)) return nullptr;   // nothing left to drop
    }
}

bool TemporalEngine::storeInputs(int t, const FrameView& cur)
{
    const size_t img = (size_t)W_ * H_ * 4 * sizeof(float);
    auto it = inputs_.find(t);
    if (it != inputs_.end()) { inputs_.erase(it); bytes_ -= 2 * img; }
    auto bt = bases_.find(t);
    if (bt != bases_.end()) { bases_.erase(bt); bytes_ -= img; }
    Buf a = allocImg();
    Buf b = a ? allocImg() : nullptr;
    if (!a || !b) return false;
    backend_->copyIn(a.get(), cur.A, cur.strideA, W_, H_);
    backend_->copyIn(b.get(), cur.B, cur.strideB, W_, H_);
    inputs_[t] = Inputs{a, b, ++gen_};
    bytes_ += 2 * img;
    return true;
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

TemporalEngine::Buf TemporalEngine::base(int tq, const TemporalSettings& ts, const ParamsAt& paramsAt, int tFirst,
                                         int tLast, const SegCust& cust, bool current)
{
    const int key = sourceKey(tq, ts, tFirst, tLast, current);
    if (key < 0) return nullptr;
    SegParams P = paramsAt(tq);
    P.width = W_; P.height = H_; P.strideA = P.strideB = W_ * 4; P.flipY = flipY_;
    const Inputs in = inputs_.at(key);   // copy: holds the sources even if allocImg evicts them
    const uint64_t gen = in.gen;
    uint64_t h = fnv1a(&P, sizeof P);
    h = fnv1a(&key, sizeof key, h);
    h = fnv1a(&gen, sizeof gen, h);
    h = fnv1a(&cust.id, sizeof cust.id, h);

    auto it = bases_.find(tq);
    if (!current && it != bases_.end() && it->second.hash == h) return it->second.img;

    const size_t bytes = (size_t)W_ * H_ * 4 * sizeof(float);
    Buf img;
    if (it != bases_.end() && it->second.img.use_count() == 1) {
        img = it->second.img;                          // overwrite in place
    } else {
        if (it != bases_.end()) { bases_.erase(it); bytes_ -= bytes; }
        img = allocImg();
        if (!img) return nullptr;
        bytes_ += bytes;
    }
    backend_->renderBase(P, in.A.get(), in.B.get(), cust, img.get(), W_ * 4, 0, 0, W_, H_);
    bases_[tq] = Base{h, img};
    stats_.baseRenders++;
    if (current) stats_.srcKey = key;
    return img;
}

bool TemporalEngine::evictOne(int tNow)
{
    // Drop whatever is farthest in time from the frame being rendered (never tNow itself).
    const size_t img = (size_t)W_ * H_ * 4 * sizeof(float);
    int farIn = tNow, farBase = tNow;
    for (auto& kv : inputs_) if (std::abs(kv.first - tNow) > std::abs(farIn - tNow)) farIn = kv.first;
    for (auto& kv : bases_) if (std::abs(kv.first - tNow) > std::abs(farBase - tNow)) farBase = kv.first;
    if (farIn == tNow && farBase == tNow) return false;
    if (std::abs(farBase - tNow) >= std::abs(farIn - tNow)) { bases_.erase(farBase); bytes_ -= img; }
    else { inputs_.erase(farIn); bytes_ -= 2 * img; }
    return true;
}

void TemporalEngine::evict(int tNow)
{
    while (bytes_ > budget_ && evictOne(tNow)) {}
}

void TemporalEngine::renderEchoMulti(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                                     const SegCust& cust, float* out, int outStride)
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
            backend_->renderBase(P, in.A.get(), in.B.get(), cust, out, outStride, px0, ym0, px1, ym1);
        }
    }
}

bool TemporalEngine::render(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                            const FrameView& cur, int W, int H, int flipY, const SegCust& cust, float* out, int outStride,
                            void* stream)
{
    std::lock_guard<std::mutex> lock(mutex_);
    backend_->begin(stream);
    struct EndGuard { TemporalBackend* b; ~EndGuard() { b->end(); } } endGuard{backend_.get()};
    if (W != W_ || H != H_ || flipY != flipY_) {
        clearLocked();
        W_ = W; H_ = H; flipY_ = flipY;
    }
    stats_ = Stats();
    tNow_ = t;
    if (!storeInputs(t, cur)) return false;

    if (ts.fx == TFX_ECHO_MULTI) {
        renderEchoMulti(t, tFirst, tLast, ts, paramsAt, cust, out, outStride);
        evict(t);
        return true;
    }

    Buf cb = base(t, ts, paramsAt, tFirst, tLast, cust, true);
    if (!cb) return false;
    const float p = paramsAt(t).progress;
    const float env = ts.cleanEnds ? std::min(1.0f, std::max(0.0f, (1.0f - p) / 0.2f)) : 1.0f;

    // Echo list (images are kept alive by `keep` even if evicted meanwhile).
    std::vector<Buf> keep;
    SegEchoes e;
    e.n = 0;
    auto push = [&](const Buf& b, float k, float w) {
        keep.push_back(b);
        e.img[e.n] = b.get(); e.k[e.n] = k; e.w[e.n] = w; ++e.n;
    };

    // ------------------------------------------------ Time Displacement
    if (ts.fx == TFX_TIME_DISPLACE) {
        // Level j shows frame t - j*step; the wipe pattern picks the level per pixel.
        const int L = std::min(SEG_MAX_ECHOES - 1, std::max(1, ts.length));
        push(cb, 0, 1);
        for (int j = 1; j <= L; ++j) {
            Buf b = base(t - j * ts.step, ts, paramsAt, tFirst, tLast, cust, false);
            if (b) stats_.echoesUsed++;
            else { stats_.echoesMissing++; b = keep.back(); }   // older than the cache: hold the oldest known
            push(b, (float)j, 1);
        }
        SegParams Pm = paramsAt(t);
        Pm.width = W; Pm.height = H;
        backend_->timeDisplace(Pm, cust, e, (float)L * env, W, H, flipY, out, outStride);
        evict(t);
        return true;
    }

    // ------------------------------------------------ Chroma Delay
    if (ts.fx == TFX_CHROMA_DELAY) {
        Buf bd = base(t - std::max(1, ts.step), ts, paramsAt, tFirst, tLast, cust, false);
        if (bd) stats_.echoesUsed++; else { stats_.echoesMissing++; bd = cb; }
        backend_->chromaDelay(cb.get(), bd.get(), W, H, flipY, ts.chromaShift * (float)H * env, env, out, outStride);
        evict(t);
        return true;
    }

    // ------------------------------------------------ echo-based: Trail, Feedback, Luma Key Trail
    if (ts.fx == TFX_TRAIL || ts.fx == TFX_FEEDBACK || ts.fx == TFX_LUMA_TRAIL) {
        float w = env;
        for (int k = 1; k <= ts.length && e.n < SEG_MAX_ECHOES; ++k) {
            w *= ts.decay;
            if (w < 1.0f / 1024.0f) break;
            Buf b = base(t - k * ts.step, ts, paramsAt, tFirst, tLast, cust, false);
            if (!b) { stats_.echoesMissing++; continue; }
            stats_.echoesUsed++;
            push(b, (float)k, w);
        }
    }
    if (e.n == 0) {
        backend_->copyOut(out, outStride, cb.get(), W, H);
    } else if (ts.fx == TFX_LUMA_TRAIL) {
        const float k0 = ts.keyThresh - ts.keySoft, k1 = ts.keyThresh + ts.keySoft + 1e-4f;
        backend_->lumaTrail(cb.get(), e, k0, k1, W, H, out, outStride);
    } else {
        const float fb[5] = {ts.fbZoom, ts.fbRotate, ts.fbOffX, ts.fbOffY, ts.fbHue};
        backend_->trail(cb.get(), e, ts.fx == TFX_FEEDBACK, ts.blend, fb, W, H, flipY, out, outStride);
    }
    evict(t);
    return true;
}

// ================================================================ CPU backend
#include <thread>

#include "render_cpu.h"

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

// Calls fn(x, ym, py) -> SegF4 for every pixel and stores it.
template <class F>
void forEachPixel(int W, int H, int flipY, float* out, int outStride, F&& fn)
{
    parallelRows(0, H, [&](int ya, int yb) {
        for (int ym = ya; ym < yb; ++ym) {
            const int py = flipY ? H - 1 - ym : ym;
            float* o = out + (long)ym * outStride;
            for (int x = 0; x < W; ++x) {
                const SegF4 c = fn(x, ym, py);
                o[x * 4 + 0] = c.x; o[x * 4 + 1] = c.y; o[x * 4 + 2] = c.z; o[x * 4 + 3] = c.w;
            }
        }
    });
}

const float kNoCust[1] = {0.0f};

class CpuBackend final : public TemporalBackend
{
public:
    Kind kind() const override { return CPU; }
    Img alloc(int W, int H) override
    {
        float* p = new (std::nothrow) float[(size_t)W * H * 4];
        return p ? Img(p, [](float* q) { delete[] q; }) : nullptr;
    }
    void copyIn(float* dst, const float* src, int stride, int W, int H) override
    {
        for (int y = 0; y < H; ++y) std::memcpy(dst + (size_t)y * W * 4, src + (long)y * stride, sizeof(float) * W * 4);
    }
    void copyOut(float* out, int outStride, const float* src, int W, int H) override
    {
        for (int y = 0; y < H; ++y) std::memcpy(out + (long)y * outStride, src + (size_t)y * W * 4, sizeof(float) * W * 4);
    }
    void renderBase(const SegParams& P, const float* A, const float* B, const SegCust& cust, float* out, int outStride,
                    int x0, int y0, int x1, int y1) override
    {
        segRenderCPU(P, A, B, cust.host, out, outStride, x0, y0, x1, y1);
    }
    void timeDisplace(const SegParams& Pm0, const SegCust& cust, const SegEchoes& lv, float levels, int W, int H,
                      int flipY, float* out, int outStride) override
    {
        SegParams Pm = Pm0;
        const float* cu = cust.host ? cust.host : kNoCust;
        if (!cust.host) { Pm.custKind = CUST_NONE; Pm.custW = Pm.custH = 1; }
        seg_prepare(&Pm, cu);
        forEachPixel(W, H, flipY, out, outStride,
                     [&](int x, int ym, int py) { return seg_td_pixel(Pm, cu, lv, levels, W, x, ym, py); });
    }
    void chromaDelay(const float* cur, const float* dl, int W, int H, int flipY, float shiftPx, float env, float* out,
                     int outStride) override
    {
        forEachPixel(W, H, flipY, out, outStride, [&](int x, int ym, int py) {
            return seg_chroma_delay_pixel(cur, dl, W, H, flipY, shiftPx, env, x, ym, py);
        });
    }
    void lumaTrail(const float* cur, const SegEchoes& e, float k0, float k1, int W, int H, float* out,
                   int outStride) override
    {
        forEachPixel(W, H, 0, out, outStride,
                     [&](int x, int ym, int) { return seg_luma_trail_pixel(cur, e, k0, k1, W, x, ym); });
    }
    void trail(const float* cur, const SegEchoes& e, int feedback, int blend, const float fb[5], int W, int H,
               int flipY, float* out, int outStride) override
    {
        forEachPixel(W, H, flipY, out, outStride, [&](int x, int ym, int py) {
            return seg_trail_pixel(cur, e, feedback, blend, fb[0], fb[1], fb[2], fb[3], fb[4], W, H, flipY, x, ym, py);
        });
    }
};

}  // namespace

std::unique_ptr<TemporalBackend> makeCpuTemporalBackend() { return std::unique_ptr<TemporalBackend>(new CpuBackend()); }
