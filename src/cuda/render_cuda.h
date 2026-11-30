// AnalogSEG — CUDA renderer. Same contract as segRenderCPU, on device memory.
#pragma once

#include "seg_params.h"

// Renders the window [x0,x1) x [y0,y1) (memory rows) of `dOut` on `stream`
// (cudaStream_t, may be null). dA/dB/dOut/dCust are device pointers; hCust is the
// host copy of the custom map (used by seg_prepare on the host), both may be null.
// Asynchronous: returns once the kernel is queued. Returns false on a CUDA error.
bool segRenderCUDA(const SegParams& P, const float* dA, const float* dB, const float* hCust, const float* dCust,
                   float* dOut, int outStride, int x0, int y0, int x1, int y1, void* stream);

// Last CUDA error string (for logging).
const char* segCudaLastError();

// 2D copies between host and device on `stream`, synchronous (waits for the stream).
// Rows of `rowFloats` floats; strides in floats.
bool segCudaDownload(float* hDst, int hStride, const float* dSrc, int dStride, int rowFloats, int rows, void* stream);
bool segCudaUpload(float* dDst, int dStride, const float* hSrc, int hStride, int rowFloats, int rows, void* stream);
// Zero a 2D device region asynchronously.
bool segCudaClear(float* dDst, int dStride, int rowFloats, int rows, void* stream);

// Device copy of a custom map (logo SDF / gradient), re-uploaded when `id` changes.
class SegCudaMap
{
public:
    ~SegCudaMap();
    // Returns the device pointer (null on failure). Synchronous upload on `stream`.
    const float* ensure(const float* host, size_t n, unsigned long long id, void* stream);

private:
    float* d_ = nullptr;
    size_t n_ = 0;
    unsigned long long id_ = 0;
};
