// AnalogSEG — Metal renderer (macOS). Same contract as the CUDA one: every image
// pointer is an id<MTLBuffer> handle (as Resolve hands them out), `cmdQ` is the
// host's id<MTLCommandQueue>. Work is committed, not waited on (the host orders
// its own work after ours on the same queue).
#pragma once

#include <cstddef>
#include <memory>

#include "seg_params.h"
#include "temporal_backend.h"

bool segRenderMetal(const SegParams& P, const float* A, const float* B, const float* hCust, const float* dCust,
                    float* out, int outStride, int x0, int y0, int x1, int y1, void* cmdQ);
bool segMetalClear(float* out, int outStride, int x0, int y0, int x1, int y1, void* cmdQ);
const char* segMetalLastError();

// Device copy of a custom map, re-created when `id` changes. Returns an id<MTLBuffer> handle.
class SegMetalMap
{
public:
    ~SegMetalMap();
    const float* ensure(const float* host, size_t n, unsigned long long id, void* cmdQ);

private:
    void* buf_ = nullptr;
    unsigned long long id_ = 0;
};

std::unique_ptr<TemporalBackend> makeMetalTemporalBackend();
