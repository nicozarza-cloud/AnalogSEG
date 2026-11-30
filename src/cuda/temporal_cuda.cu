// AnalogSEG — CUDA backend of the temporal engine: the frame cache lives in VRAM.
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <vector>

#include "render_cuda.h"
#include "temporal_backend.h"
#include "temporal_cuda.h"
#include "temporal_math.h"

namespace {

__constant__ float kNoCustDev[1] = {0.0f};

__global__ void kTimeDisplace(SegParams Pm, const float* cust, SegEchoes lv, float levels, int W, int H, int flipY,
                              float* out, int outStride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, ym = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || ym >= H) return;
    const int py = flipY ? H - 1 - ym : ym;
    const SegF4 c = seg_td_pixel(Pm, cust, lv, levels, W, x, ym, py);
    *reinterpret_cast<float4*>(out + (long)ym * outStride + x * 4) = make_float4(c.x, c.y, c.z, c.w);
}

__global__ void kChromaDelay(const float* cur, const float* dl, int W, int H, int flipY, float shiftPx, float env,
                             float* out, int outStride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, ym = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || ym >= H) return;
    const int py = flipY ? H - 1 - ym : ym;
    const SegF4 c = seg_chroma_delay_pixel(cur, dl, W, H, flipY, shiftPx, env, x, ym, py);
    *reinterpret_cast<float4*>(out + (long)ym * outStride + x * 4) = make_float4(c.x, c.y, c.z, c.w);
}

__global__ void kLumaTrail(const float* cur, SegEchoes e, float k0, float k1, int W, int H, float* out, int outStride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, ym = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || ym >= H) return;
    const SegF4 c = seg_luma_trail_pixel(cur, e, k0, k1, W, x, ym);
    *reinterpret_cast<float4*>(out + (long)ym * outStride + x * 4) = make_float4(c.x, c.y, c.z, c.w);
}

__global__ void kTrail(const float* cur, SegEchoes e, int feedback, int blend, float z, float r, float ox, float oy,
                       float hue, int W, int H, int flipY, float* out, int outStride)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, ym = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || ym >= H) return;
    const int py = flipY ? H - 1 - ym : ym;
    const SegF4 c = seg_trail_pixel(cur, e, feedback, blend, z, r, ox, oy, hue, W, H, flipY, x, ym, py);
    *reinterpret_cast<float4*>(out + (long)ym * outStride + x * 4) = make_float4(c.x, c.y, c.z, c.w);
}

class CudaBackend final : public TemporalBackend
{
public:
    CudaBackend() { cudaEventCreateWithFlags(&done_, cudaEventDisableTiming); }
    ~CudaBackend() override
    {
        // All images handed out are released by the engine before the backend dies.
        if (used_) cudaEventSynchronize(done_);
        releasePool();
        if (done_) cudaEventDestroy(done_);
    }
    Kind kind() const override { return CUDA; }

    void begin(void* stream) override
    {
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        // Cached images were written on the previous render's stream: order this one after it.
        if (used_ && s != stream_) cudaStreamWaitEvent(s, done_, 0);
        stream_ = s;
        used_ = true;
    }
    void end() override { cudaEventRecord(done_, stream_); }

    Img alloc(int W, int H) override
    {
        const size_t n = (size_t)W * H * 4;
        float* p = nullptr;
        {
            std::lock_guard<std::mutex> lk(poolMutex_);
            auto& fl = pool_[n];
            if (!fl.empty()) { p = fl.back(); fl.pop_back(); }
        }
        if (!p && cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            releasePool();   // give unused pooled sizes back and retry once
            if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        }
        // Freed images return to the pool; stream ordering keeps reuse safe.
        return Img(p, [this, n](float* q) {
            std::lock_guard<std::mutex> lk(poolMutex_);
            pool_[n].push_back(q);
        });
    }

    void copyIn(float* dst, const float* src, int stride, int W, int H) override
    {
        cudaMemcpy2DAsync(dst, (size_t)W * 4 * sizeof(float), src, (size_t)stride * sizeof(float),
                          (size_t)W * 4 * sizeof(float), H, cudaMemcpyDeviceToDevice, stream_);
    }
    void copyOut(float* out, int outStride, const float* src, int W, int H) override
    {
        cudaMemcpy2DAsync(out, (size_t)outStride * sizeof(float), src, (size_t)W * 4 * sizeof(float),
                          (size_t)W * 4 * sizeof(float), H, cudaMemcpyDeviceToDevice, stream_);
    }

    void renderBase(const SegParams& P, const float* A, const float* B, const SegCust& cust, float* out,
                    int outStride, int x0, int y0, int x1, int y1) override
    {
        segRenderCUDA(P, A, B, cust.host, cust.dev, out, outStride, x0, y0, x1, y1, stream_);
    }

    void timeDisplace(const SegParams& Pm0, const SegCust& cust, const SegEchoes& lv, float levels, int W, int H,
                      int flipY, float* out, int outStride) override
    {
        static const float kNoCustHost[1] = {0.0f};
        SegParams Pm = Pm0;
        const float* hc = cust.host;
        const float* dc = cust.dev;
        if (!hc || !dc) {
            Pm.custKind = CUST_NONE;
            Pm.custW = Pm.custH = 1;
            hc = kNoCustHost;
            cudaGetSymbolAddress((void**)&dc, kNoCustDev);
        }
        seg_prepare(&Pm, hc);
        kTimeDisplace<<<grid(W, H), block(), 0, stream_>>>(Pm, dc, lv, levels, W, H, flipY, out, outStride);
    }
    void chromaDelay(const float* cur, const float* dl, int W, int H, int flipY, float shiftPx, float env, float* out,
                     int outStride) override
    {
        kChromaDelay<<<grid(W, H), block(), 0, stream_>>>(cur, dl, W, H, flipY, shiftPx, env, out, outStride);
    }
    void lumaTrail(const float* cur, const SegEchoes& e, float k0, float k1, int W, int H, float* out,
                   int outStride) override
    {
        kLumaTrail<<<grid(W, H), block(), 0, stream_>>>(cur, e, k0, k1, W, H, out, outStride);
    }
    void trail(const float* cur, const SegEchoes& e, int feedback, int blend, const float fb[5], int W, int H,
               int flipY, float* out, int outStride) override
    {
        kTrail<<<grid(W, H), block(), 0, stream_>>>(cur, e, feedback, blend, fb[0], fb[1], fb[2], fb[3], fb[4], W, H,
                                                    flipY, out, outStride);
    }

private:
    static dim3 block() { return dim3(32, 8); }
    static dim3 grid(int W, int H) { return dim3((W + 31) / 32, (H + 7) / 8); }

    void releasePool()
    {
        std::lock_guard<std::mutex> lk(poolMutex_);
        cudaDeviceSynchronize();   // pooled buffers may still be read by queued work (rare path)
        for (auto& kv : pool_)
            for (float* p : kv.second) cudaFree(p);
        pool_.clear();
    }

    cudaStream_t stream_ = nullptr;
    bool used_ = false;
    cudaEvent_t done_ = nullptr;
    std::mutex poolMutex_;
    std::map<size_t, std::vector<float*>> pool_;
};

}  // namespace

std::unique_ptr<TemporalBackend> makeCudaTemporalBackend()
{
    return std::unique_ptr<TemporalBackend>(new CudaBackend());
}

bool segCudaCheck() { return cudaGetLastError() == cudaSuccess; }
