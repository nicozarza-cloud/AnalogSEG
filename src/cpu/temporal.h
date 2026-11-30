// AnalogSEG — temporal FX engine (Strobe, Trail, Video Feedback, Echo Multi).
//
// Resolve does not hand a transition frames at other times (fetchImage(t±k)
// returns the current frame), so the engine keeps its own per-instance cache of
// the source frames it has seen, plus the base (non-temporal) output per frame.
// Results therefore depend on render order: sequential playback / Deliver
// fills the cache; a cold random-access frame degrades gracefully (fewer echoes,
// strobe falls back to the current frame).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "seg_params.h"

enum TemporalFx { TFX_NONE = 0, TFX_TRAIL, TFX_FEEDBACK, TFX_ECHO_MULTI, TFX_COUNT };

struct TemporalSettings {
    int strobe = 0;        // hold sources every strobeN frames
    int strobeN = 4;
    int fx = TFX_NONE;     // TemporalFx
    int length = 6;        // number of echoes
    int step = 1;          // frames between echoes / Echo Multi tiles
    float decay = 0.7f;    // echo k weight = decay^k
    int blend = 0;         // SegTrailBlend
    int cleanEnds = 1;     // fade echoes out at the end, release strobe on first/last frame
    float fbZoom = 1.05f, fbRotate = 3.0f, fbOffX = 0.0f, fbOffY = 0.0f, fbHue = 0.0f;

    bool active() const { return strobe || fx != TFX_NONE; }
};

// One frame of the current render: interleaved RGBA float, `stride` floats per row.
struct FrameView {
    const float* A;
    const float* B;
    int strideA, strideB;
};

class TemporalEngine
{
public:
    using ParamsAt = std::function<SegParams(int t)>;  // full SegParams (incl. progress) at frame t

    explicit TemporalEngine(size_t budgetBytes = size_t(4) << 30) : budget_(budgetBytes) {}

    // Render frame t (transition frames are tFirst..tLast) into out (same size and
    // memory orientation as the sources). `cust` is the custom map (may be null).
    // Thread-safe (serialised per engine).
    void render(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                const FrameView& cur, int W, int H, int flipY, const float* cust, float* out, int outStride);

    void clear();
    size_t bytes() const { return bytes_; }

    // Stats of the last render (for logging / tests).
    struct Stats { int echoesUsed = 0, echoesMissing = 0, baseRenders = 0; int srcKey = 0; };
    Stats lastStats() const { return stats_; }

private:
    using Buf = std::vector<float>;
    struct Inputs { std::shared_ptr<Buf> A, B; uint64_t gen; };
    struct Base { uint64_t hash; std::shared_ptr<Buf> img; };

    // Source frame key used for time tq (strobe hold / fallback); -1 = none cached.
    int sourceKey(int tq, const TemporalSettings& ts, int tFirst, int tLast) const;
    // Base (non-temporal) output for frame tq, cached by params hash. Null if its sources are unknown.
    std::shared_ptr<Buf> base(int tq, const TemporalSettings& ts, const ParamsAt& paramsAt, int tFirst, int tLast,
                              const float* cust, bool forceRender);
    void storeInputs(int t, const FrameView& cur);
    void evict(int tNow);

    std::mutex mutex_;
    size_t budget_;
    size_t bytes_ = 0;
    int W_ = 0, H_ = 0, flipY_ = 1;
    std::map<int, Inputs> inputs_;
    std::map<int, Base> bases_;
    uint64_t gen_ = 0;
    Stats stats_;
};
