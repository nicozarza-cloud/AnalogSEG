// AnalogSEG — temporal FX engine.
//
// Resolve does not hand a transition frames at other times (fetchImage(t±k)
// returns the current frame), so the engine keeps its own per-instance cache of
// the source frames it has seen, plus the base (non-temporal) output per frame.
// Results therefore depend on render order: sequential playback / Deliver
// fills the cache; a cold random-access frame degrades gracefully (fewer echoes,
// remapped source time falls back to the nearest cached frame).
//
// Two independent stages:
//   Source Time  — remaps the time the SOURCES are taken from (Strobe, Stutter, Rewind).
//   Temporal FX  — combines base outputs of several frames (Trail, Feedback, Echo Multi,
//                  Luma Key Trail, Time Displacement, Chroma Delay).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "seg_params.h"
#include "temporal_backend.h"

enum SourceTime { ST_NORMAL = 0, ST_STROBE, ST_STUTTER, ST_REWIND, ST_COUNT };

enum TemporalFx {
    TFX_NONE = 0, TFX_TRAIL, TFX_FEEDBACK, TFX_ECHO_MULTI, TFX_LUMA_TRAIL, TFX_TIME_DISPLACE, TFX_CHROMA_DELAY,
    TFX_COUNT
};

struct TemporalSettings {
    int srcTime = ST_NORMAL;  // SourceTime
    int interval = 4;         // Strobe hold / Stutter loop length, in frames
    int fx = TFX_NONE;        // TemporalFx
    int length = 6;           // echoes (Trail/Feedback/Luma), delay levels (Time Displacement)
    int step = 1;             // frames between echoes / tiles / levels; Chroma Delay: delay in frames
    float decay = 0.7f;       // echo k weight = decay^k
    int blend = 0;            // SegTrailBlend
    int cleanEnds = 1;        // fade temporal FX out at the end, take current sources on first/last frame
    float fbZoom = 1.05f, fbRotate = 3.0f, fbOffX = 0.0f, fbOffY = 0.0f, fbHue = 0.0f;
    float keyThresh = 0.6f, keySoft = 0.1f;  // Luma Key Trail
    float chromaShift = 0.005f;              // Chroma Delay: horizontal chroma offset, frame heights

    bool active() const { return srcTime != ST_NORMAL || fx != TFX_NONE; }
};

// One frame of the current render: interleaved RGBA float, `stride` floats per row,
// in the backend's memory space (host for CPU, device for CUDA).
struct FrameView {
    const float* A;
    const float* B;
    int strideA, strideB;
};

class TemporalEngine
{
public:
    using ParamsAt = std::function<SegParams(int t)>;  // full SegParams (incl. progress) at frame t

    explicit TemporalEngine(size_t budgetBytes = size_t(4) << 30);
    ~TemporalEngine();

    // Switch pixel backend (drops the cache when the kind changes). Default: CPU.
    void useBackend(std::unique_ptr<TemporalBackend> b);
    TemporalBackend::Kind backendKind() const { return backend_->kind(); }

    // Render frame t (transition frames are tFirst..tLast) into out (same size and
    // memory orientation as the sources). `cust` is the custom map in the backend's
    // memory space (may be null). `stream` is passed to the backend (CUDA stream).
    // Thread-safe (serialised per engine). Returns false if the backend failed (e.g. out of memory).
    bool render(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                const FrameView& cur, int W, int H, int flipY, const float* cust, float* out, int outStride,
                void* stream = nullptr);

    void clear();
    size_t bytes() const { return bytes_; }

    // Source frame time used for frame tq under the Source Time mode (before cache lookup).
    static int remapSourceTime(int tq, const TemporalSettings& ts, int tFirst, int tLast);

    // Stats of the last render (for logging / tests).
    struct Stats { int echoesUsed = 0, echoesMissing = 0, baseRenders = 0; int srcKey = 0; };
    Stats lastStats() const { return stats_; }

private:
    using Buf = TemporalBackend::Img;
    struct Inputs { Buf A, B; uint64_t gen; };
    struct Base { uint64_t hash; Buf img; };

    // Cached source frame used for time tq; -1 if not cached (or, with fallback, the nearest cached).
    int sourceKey(int tq, const TemporalSettings& ts, int tFirst, int tLast, bool fallback) const;
    // Base (non-temporal) output for frame tq, cached by params hash. Null if its sources are unknown.
    Buf base(int tq, const TemporalSettings& ts, const ParamsAt& paramsAt, int tFirst, int tLast,
                              const float* cust, bool current);
    bool storeInputs(int t, const FrameView& cur);
    void clearLocked();
    void evict(int tNow);
    bool evictOne(int tNow);
    Buf allocImg();   // evicts (farthest from tNow_) until the backend can allocate
    void renderEchoMulti(int t, int tFirst, int tLast, const TemporalSettings& ts, const ParamsAt& paramsAt,
                         const float* cust, float* out, int outStride);

    std::unique_ptr<TemporalBackend> backend_;   // declared first: outlives the cached images
    std::mutex mutex_;
    size_t budget_;
    size_t bytes_ = 0;
    int W_ = 0, H_ = 0, flipY_ = 1, tNow_ = 0;
    std::map<int, Inputs> inputs_;
    std::map<int, Base> bases_;
    uint64_t gen_ = 0;
    Stats stats_;
};
