// Built without ARC: buffers / pipelines are retained and released by hand,
// like Resolve's Metal sample.
#import <Metal/Metal.h>

#include "render_metal.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "seg_math.h"
#include "seg_metal_args.h"
#include "seg_metal_source.h"   // generated: kSegMetalSource
#include "temporal_math.h"

namespace {

std::mutex gMutex;
std::string gLastErr;

void setErr(const std::string& e)
{
    std::lock_guard<std::mutex> lk(gMutex);
    gLastErr = e;
}

struct Pipelines {
    id<MTLComputePipelineState> seg = nil, copy = nil, clear = nil, td = nil, chroma = nil, luma = nil, trail = nil;
    id<MTLBuffer> noCust = nil;
};
std::map<id<MTLDevice>, Pipelines> gPipes;

// Pipelines for the queue's device, compiled once (precise math, to match CPU / CUDA).
const Pipelines* pipelines(id<MTLCommandQueue> q)
{
    std::lock_guard<std::mutex> lk(gMutex);
    id<MTLDevice> dev = q.device;
    auto it = gPipes.find(dev);
    if (it != gPipes.end()) return &it->second;

    std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
    for (int i = 0; kSegMetalSource[i]; ++i) src += kSegMetalSource[i];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.fastMathEnabled = NO;
    opt.languageVersion = MTLLanguageVersion3_0;   // device pointers inside SegEchoes
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opt error:&err];
    [opt release];
    if (!lib) {
        gLastErr = std::string("Metal compile: ") + (err ? err.localizedDescription.UTF8String : "?");
        return nullptr;
    }
    Pipelines p;
    auto make = [&](const char* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
        if (!fn) { gLastErr = std::string("Metal: missing kernel ") + name; return nil; }
        NSError* e = nil;
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
        [fn release];
        if (!ps) gLastErr = std::string("Metal pipeline ") + name + ": " + (e ? e.localizedDescription.UTF8String : "?");
        return ps;
    };
    p.seg = make("segKernel");
    p.copy = make("segCopy");
    p.clear = make("segClear");
    p.td = make("segTimeDisplace");
    p.chroma = make("segChromaDelay");
    p.luma = make("segLumaTrail");
    p.trail = make("segTrail");
    [lib release];
    if (!p.seg || !p.copy || !p.clear || !p.td || !p.chroma || !p.luma || !p.trail) return nullptr;
    const float zero[4] = {0, 0, 0, 0};
    p.noCust = [dev newBufferWithBytes:zero length:sizeof zero options:MTLResourceStorageModeShared];
    return &(gPipes[dev] = p);
}

inline id<MTLBuffer> mbuf(const void* p) { return (id<MTLBuffer>)const_cast<void*>(p); }

void dispatch2D(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps, int w, int h)
{
    [enc setComputePipelineState:ps];
    const NSUInteger tw = ps.threadExecutionWidth;
    const NSUInteger th = std::max<NSUInteger>(1, ps.maxTotalThreadsPerThreadgroup / tw / 2);
    [enc dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

// seg_pixel kernel into an existing command buffer. P is prepared here (host).
bool encodeSeg(id<MTLCommandBuffer> cb, const Pipelines& pp, const SegParams& P, const float* A, const float* B,
               const float* hCust, const float* dCust, float* out, int outStride, int x0, int y0, int x1, int y1)
{
    static const float kNoCustHost[1] = {0.0f};
    SegParams Q = P;
    const float* hc = hCust;
    id<MTLBuffer> dc = dCust ? mbuf(dCust) : nil;
    if (!hCust || !dCust) {
        Q.custKind = CUST_NONE;
        Q.custW = Q.custH = 1;
        hc = kNoCustHost;
        dc = pp.noCust;
    }
    seg_prepare(&Q, hc);
    if (x1 <= x0 || y1 <= y0) return true;
    const SegMWin w = {x0, y0, x1, y1, outStride};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBytes:&Q length:sizeof Q atIndex:0];
    [enc setBuffer:mbuf(A) offset:0 atIndex:1];
    [enc setBuffer:mbuf(B) offset:0 atIndex:2];
    [enc setBuffer:dc offset:0 atIndex:3];
    [enc setBuffer:mbuf(out) offset:0 atIndex:4];
    [enc setBytes:&w length:sizeof w atIndex:5];
    dispatch2D(enc, pp.seg, x1 - x0, y1 - y0);
    [enc endEncoding];
    return true;
}

}  // namespace

const char* segMetalLastError()
{
    static thread_local std::string copy;
    std::lock_guard<std::mutex> lk(gMutex);
    copy = gLastErr;
    return copy.c_str();
}

bool segRenderMetal(const SegParams& P, const float* A, const float* B, const float* hCust, const float* dCust,
                    float* out, int outStride, int x0, int y0, int x1, int y1, void* cmdQ)
{
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)cmdQ;
    const Pipelines* pp = pipelines(q);
    if (!pp) return false;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    cb.label = @"AnalogSEG";
    encodeSeg(cb, *pp, P, A, B, hCust, dCust, out, outStride, x0, y0, x1, y1);
    [cb commit];
    return true;
}

bool segMetalClear(float* out, int outStride, int x0, int y0, int x1, int y1, void* cmdQ)
{
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)cmdQ;
    const Pipelines* pp = pipelines(q);
    if (!pp) return false;
    if (x1 <= x0 || y1 <= y0) return true;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    SegMFrame f = {};
    f.W = x1 - x0; f.H = y1 - y0; f.outStride = outStride;
    [enc setBuffer:mbuf(out) offset:(NSUInteger)(((long)y0 * outStride + x0 * 4) * sizeof(float)) atIndex:0];
    [enc setBytes:&f length:sizeof f atIndex:1];
    dispatch2D(enc, pp->clear, f.W * 4, f.H);
    [enc endEncoding];
    [cb commit];
    return true;
}

SegMetalMap::~SegMetalMap()
{
    if (buf_) [mbuf(buf_) release];
}

const float* SegMetalMap::ensure(const float* host, size_t n, unsigned long long id, void* cmdQ)
{
    if (buf_ && id == id_) return static_cast<const float*>(buf_);
    id<MTLDevice> dev = ((id<MTLCommandQueue>)cmdQ).device;
    id<MTLBuffer> b = [dev newBufferWithBytes:host length:n * sizeof(float) options:MTLResourceStorageModeShared];
    if (!b) { setErr("Metal: custom map allocation failed"); return nullptr; }
    // The old map is retained by any command buffer still using it.
    if (buf_) [mbuf(buf_) release];
    buf_ = (void*)b;
    id_ = id;
    return static_cast<const float*>(buf_);
}

// ================================================================ temporal backend
namespace {

class MetalBackend final : public TemporalBackend
{
public:
    ~MetalBackend() override
    {
        if (last_) { [last_ waitUntilCompleted]; [last_ release]; }
        releasePool();
    }
    Kind kind() const override { return METAL; }

    void begin(void* cmdQ) override
    {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)cmdQ;
        // Cached images were written through the previous queue: let that work finish first.
        if (last_ && q != queue_) [last_ waitUntilCompleted];
        queue_ = q;
        pp_ = pipelines(q);
        cb_ = [[q commandBuffer] retain];
        cb_.label = @"AnalogSEG temporal";
    }
    void end() override
    {
        if (!cb_) return;
        [cb_ commit];
        if (last_) [last_ release];
        last_ = cb_;
        cb_ = nil;
    }

    Img alloc(int W, int H) override
    {
        const size_t bytes = (size_t)W * H * 4 * sizeof(float);
        id<MTLBuffer> b = nil;
        {
            std::lock_guard<std::mutex> lk(poolMutex_);
            auto& fl = pool_[bytes];
            if (!fl.empty()) { b = fl.back(); fl.pop_back(); }
        }
        if (!b && queue_) b = [queue_.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!b) return nullptr;
        return Img(reinterpret_cast<float*>(b), [this, bytes](float* p) {
            std::lock_guard<std::mutex> lk(poolMutex_);
            pool_[bytes].push_back(mbuf(p));   // command buffers retain what they still use
        });
    }

    void copyIn(float* dst, const float* src, int stride, int W, int H) override { copy(dst, W * 4, src, stride, W, H); }
    void copyOut(float* out, int outStride, const float* src, int W, int H) override { copy(out, outStride, src, W * 4, W, H); }

    void renderBase(const SegParams& P, const float* A, const float* B, const SegCust& cust, float* out, int outStride,
                    int x0, int y0, int x1, int y1) override
    {
        if (!ok()) return;
        encodeSeg(cb_, *pp_, P, A, B, cust.host, cust.dev, out, outStride, x0, y0, x1, y1);
    }

    void timeDisplace(const SegParams& Pm0, const SegCust& cust, const SegEchoes& lv, float levels, int W, int H,
                      int flipY, float* out, int outStride) override
    {
        if (!ok()) return;
        static const float kNoCustHost[1] = {0.0f};
        SegParams Pm = Pm0;
        const float* hc = cust.host;
        id<MTLBuffer> dc = cust.dev ? mbuf(cust.dev) : nil;
        if (!hc || !dc) {
            Pm.custKind = CUST_NONE;
            Pm.custW = Pm.custH = 1;
            hc = kNoCustHost;
            dc = pp_->noCust;
        }
        seg_prepare(&Pm, hc);
        SegMFrame f = frame(W, H, flipY, outStride);
        f.a = levels;
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoder];
        [enc setBytes:&Pm length:sizeof Pm atIndex:0];
        [enc setBuffer:dc offset:0 atIndex:1];
        setEchoes(enc, lv, 2);
        [enc setBuffer:mbuf(out) offset:0 atIndex:3];
        [enc setBytes:&f length:sizeof f atIndex:4];
        dispatch2D(enc, pp_->td, W, H);
        [enc endEncoding];
    }

    void chromaDelay(const float* cur, const float* dl, int W, int H, int flipY, float shiftPx, float env, float* out,
                     int outStride) override
    {
        if (!ok()) return;
        SegMFrame f = frame(W, H, flipY, outStride);
        f.a = shiftPx;
        f.b = env;
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoder];
        [enc setBuffer:mbuf(cur) offset:0 atIndex:0];
        [enc setBuffer:mbuf(dl) offset:0 atIndex:1];
        [enc setBuffer:mbuf(out) offset:0 atIndex:2];
        [enc setBytes:&f length:sizeof f atIndex:3];
        dispatch2D(enc, pp_->chroma, W, H);
        [enc endEncoding];
    }

    void lumaTrail(const float* cur, const SegEchoes& e, float k0, float k1, int W, int H, float* out,
                   int outStride) override
    {
        if (!ok()) return;
        SegMFrame f = frame(W, H, 0, outStride);
        f.a = k0;
        f.b = k1;
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoder];
        [enc setBuffer:mbuf(cur) offset:0 atIndex:0];
        setEchoes(enc, e, 1);
        [enc setBuffer:mbuf(out) offset:0 atIndex:2];
        [enc setBytes:&f length:sizeof f atIndex:3];
        dispatch2D(enc, pp_->luma, W, H);
        [enc endEncoding];
    }

    void trail(const float* cur, const SegEchoes& e, int feedback, int blend, const float fb[5], int W, int H,
               int flipY, float* out, int outStride) override
    {
        if (!ok()) return;
        SegMFrame f = frame(W, H, flipY, outStride);
        f.feedback = feedback;
        f.blend = blend;
        f.a = fb[0]; f.b = fb[1]; f.c = fb[2]; f.d = fb[3]; f.e = fb[4];
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoder];
        [enc setBuffer:mbuf(cur) offset:0 atIndex:0];
        setEchoes(enc, e, 1);
        [enc setBuffer:mbuf(out) offset:0 atIndex:2];
        [enc setBytes:&f length:sizeof f atIndex:3];
        dispatch2D(enc, pp_->trail, W, H);
        [enc endEncoding];
    }

private:
    bool ok() const { return cb_ && pp_; }

    static SegMFrame frame(int W, int H, int flipY, int outStride)
    {
        SegMFrame f = {};
        f.W = W; f.H = H; f.flipY = flipY; f.outStride = outStride;
        return f;
    }

    void copy(float* dst, int dstStride, const float* src, int srcStride, int W, int H)
    {
        if (!ok()) return;
        SegMFrame f = frame(W, H, 0, dstStride);
        f.srcStride = srcStride;
        id<MTLComputeCommandEncoder> enc = [cb_ computeCommandEncoder];
        [enc setBuffer:mbuf(src) offset:0 atIndex:0];
        [enc setBuffer:mbuf(dst) offset:0 atIndex:1];
        [enc setBytes:&f length:sizeof f atIndex:2];
        dispatch2D(enc, pp_->copy, W * 4, H);
        [enc endEncoding];
    }

    // The echo list holds buffer handles; the shader needs GPU addresses (Metal 3), and
    // buffers reached only through them must be declared resident with useResource.
    static void setEchoes(id<MTLComputeCommandEncoder> enc, const SegEchoes& e, NSUInteger index)
    {
        SegEchoes g = e;
        for (int i = 0; i < e.n; ++i) {
            id<MTLBuffer> b = mbuf(e.img[i]);
            g.img[i] = reinterpret_cast<const float*>((uintptr_t)b.gpuAddress);
            [enc useResource:b usage:MTLResourceUsageRead];
        }
        [enc setBytes:&g length:sizeof g atIndex:index];
    }

    void releasePool()
    {
        std::lock_guard<std::mutex> lk(poolMutex_);
        for (auto& kv : pool_)
            for (id<MTLBuffer> b : kv.second) [b release];
        pool_.clear();
    }

    id<MTLCommandQueue> queue_ = nil;
    const Pipelines* pp_ = nullptr;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLCommandBuffer> last_ = nil;
    std::mutex poolMutex_;
    std::map<size_t, std::vector<id<MTLBuffer>>> pool_;
};

}  // namespace

std::unique_ptr<TemporalBackend> makeMetalTemporalBackend()
{
    return std::unique_ptr<TemporalBackend>(new MetalBackend());
}
