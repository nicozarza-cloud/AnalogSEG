#include "render_cuda.h"

#include <cuda_runtime.h>

#include "seg_math.h"

namespace {

__constant__ float kNoCustDev[1] = {0.0f};
thread_local cudaError_t gLastErr = cudaSuccess;

__global__ void segKernel(SegParams P, const float* __restrict__ A, const float* __restrict__ B,
                          const float* __restrict__ cust, float* __restrict__ out, int outStride,
                          int x0, int y0, int x1, int y1)
{
    const int x = x0 + blockIdx.x * blockDim.x + threadIdx.x;
    const int ym = y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= x1 || ym >= y1) return;
    const int py = P.flipY ? (P.height - 1 - ym) : ym;
    const SegF4 c = seg_pixel(P, A, B, cust, x, py);
    float4* o = reinterpret_cast<float4*>(out + (long)ym * outStride + x * 4);
    *o = make_float4(c.x, c.y, c.z, c.w);
}

}  // namespace

bool segRenderCUDA(const SegParams& P, const float* dA, const float* dB, const float* hCust, const float* dCust,
                   float* dOut, int outStride, int x0, int y0, int x1, int y1, void* stream)
{
    static const float kNoCustHost[1] = {0.0f};
    SegParams Q = P;
    const float* hc = hCust;
    const float* dc = dCust;
    if (!hCust || !dCust) {
        Q.custKind = CUST_NONE;
        Q.custW = Q.custH = 1;
        hc = kNoCustHost;
        cudaGetSymbolAddress((void**)&dc, kNoCustDev);
    }
    seg_prepare(&Q, hc);
    if (x1 <= x0 || y1 <= y0) return true;
    const dim3 block(32, 8);
    const dim3 grid((x1 - x0 + block.x - 1) / block.x, (y1 - y0 + block.y - 1) / block.y);
    segKernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(Q, dA, dB, dc, dOut, outStride, x0, y0, x1, y1);
    gLastErr = cudaGetLastError();
    return gLastErr == cudaSuccess;
}

const char* segCudaLastError() { return cudaGetErrorString(gLastErr); }

bool segCudaDownload(float* hDst, int hStride, const float* dSrc, int dStride, int rowFloats, int rows, void* stream)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    gLastErr = cudaMemcpy2DAsync(hDst, hStride * sizeof(float), dSrc, dStride * sizeof(float), rowFloats * sizeof(float),
                                 rows, cudaMemcpyDeviceToHost, s);
    if (gLastErr == cudaSuccess) gLastErr = cudaStreamSynchronize(s);
    return gLastErr == cudaSuccess;
}

bool segCudaUpload(float* dDst, int dStride, const float* hSrc, int hStride, int rowFloats, int rows, void* stream)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    gLastErr = cudaMemcpy2DAsync(dDst, dStride * sizeof(float), hSrc, hStride * sizeof(float), rowFloats * sizeof(float),
                                 rows, cudaMemcpyHostToDevice, s);
    if (gLastErr == cudaSuccess) gLastErr = cudaStreamSynchronize(s);
    return gLastErr == cudaSuccess;
}

bool segCudaClear(float* dDst, int dStride, int rowFloats, int rows, void* stream)
{
    gLastErr = cudaMemset2DAsync(dDst, dStride * sizeof(float), 0, rowFloats * sizeof(float), rows,
                                 static_cast<cudaStream_t>(stream));
    return gLastErr == cudaSuccess;
}

SegCudaMap::~SegCudaMap()
{
    if (d_) cudaFree(d_);
}

const float* SegCudaMap::ensure(const float* host, size_t n, unsigned long long id, void* stream)
{
    if (d_ && id == id_) return d_;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (d_ && n > n_) {
        cudaStreamSynchronize(s);   // the old map may still be read by queued kernels
        cudaFree(d_);
        d_ = nullptr;
    }
    if (!d_) {
        gLastErr = cudaMalloc(&d_, n * sizeof(float));
        if (gLastErr != cudaSuccess) { d_ = nullptr; return nullptr; }
        n_ = n;
    }
    gLastErr = cudaMemcpyAsync(d_, host, n * sizeof(float), cudaMemcpyHostToDevice, s);
    if (gLastErr == cudaSuccess) gLastErr = cudaStreamSynchronize(s);
    if (gLastErr != cudaSuccess) return nullptr;
    id_ = id;
    return d_;
}
