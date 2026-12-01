// AnalogSEG — pixel backend of the temporal engine (CPU or CUDA).
//
// The engine does the bookkeeping (frame cache, keys, hashing, eviction, echo
// selection) on the host; every pixel operation goes through a backend so the
// cached images can live in host RAM or in VRAM. Images are packed W x H RGBA
// float buffers (stride W*4) in the frame's memory orientation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "seg_params.h"

struct SegEchoes;

// Custom map (logo SDF / gradient) in both memory spaces: `host` is needed by
// seg_prepare on every backend, `dev` by the CUDA kernels. `id` changes with the map.
struct SegCust {
    const float* host = nullptr;
    const float* dev = nullptr;
    uint64_t id = 0;
};

class TemporalBackend
{
public:
    enum Kind { CPU = 0, CUDA = 1, METAL = 2 };
    using Img = std::shared_ptr<float>;

    virtual ~TemporalBackend() = default;
    virtual Kind kind() const = 0;
    // Called at the start of every engine render (CUDA: the host's stream; Metal: its command queue).
    virtual void begin(void* stream) { (void)stream; }
    // Called when the engine render returns (CUDA: marks the work queued on the stream).
    virtual void end() {}

    // Packed W x H RGBA image, or null when out of memory.
    virtual Img alloc(int W, int H) = 0;
    // Copy a frame (stride in floats, same memory space as the backend) into dst.
    virtual void copyIn(float* dst, const float* src, int stride, int W, int H) = 0;
    virtual void copyOut(float* out, int outStride, const float* src, int W, int H) = 0;

    // seg_pixel over the memory-row window [x0,x1) x [y0,y1). P has width/height/strides/flipY set.
    virtual void renderBase(const SegParams& P, const float* A, const float* B, const SegCust& cust, float* out,
                            int outStride, int x0, int y0, int x1, int y1) = 0;

    // Combine stages (see temporal_math.h); outputs are full frames into out/outStride.
    virtual void timeDisplace(const SegParams& Pm, const SegCust& cust, const SegEchoes& lv, float levels, int W, int H,
                              int flipY, float* out, int outStride) = 0;
    virtual void chromaDelay(const float* cur, const float* dl, int W, int H, int flipY, float shiftPx, float env,
                             float* out, int outStride) = 0;
    virtual void lumaTrail(const float* cur, const SegEchoes& e, float k0, float k1, int W, int H, float* out,
                           int outStride) = 0;
    virtual void trail(const float* cur, const SegEchoes& e, int feedback, int blend, const float fb[5], int W, int H,
                       int flipY, float* out, int outStride) = 0;
};

std::unique_ptr<TemporalBackend> makeCpuTemporalBackend();
