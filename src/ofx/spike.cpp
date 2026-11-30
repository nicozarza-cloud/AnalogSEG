// AnalogSEG Phase 0 spike: minimal CPU transition with diagnostic modes.
//   Crossfade   : plain dissolve From -> To (checks which clip is outgoing).
//   Orientation : crossfade + red block at memory row 0 / left, green at memory row 0 / right.
//                 If red shows at the BOTTOM of the viewer, rows are bottom-up (standard OFX).
//   Temporal    : left half = From @ t+offset, right half = To @ t+offset.
//                 Magenta = fetch returned null.
//   Strobe      : crossfade of From/To fetched at floor(t/N)*N.
// Every render appends a line to /tmp/AnalogSEG_spike.log.

#include <cmath>
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ofxsImageEffect.h"
#include "ofxsLog.h"

#define kPluginName "AnalogSEG Spike"
#define kPluginGrouping "AnalogSEG"
#define kPluginIdentifier "com.zarza.AnalogSEG.Spike"

static const char* kLogPath = "/tmp/AnalogSEG_spike.log";
static std::mutex g_logMutex;

static void logLine(const char* fmt, ...)
{
    std::lock_guard<std::mutex> lock(g_logMutex);
    FILE* f = std::fopen(kLogPath, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fputc('\n', f);
    std::fclose(f);
}

// Cheap content fingerprint: mean RGB over a sparse grid.
static void imageMean(OFX::Image* img, float out[3])
{
    out[0] = out[1] = out[2] = -1.f;
    if (!img) return;
    const OfxRectI b = img->getBounds();
    double s[3] = {0, 0, 0};
    int n = 0;
    for (int y = b.y1; y < b.y2; y += std::max(1, (b.y2 - b.y1) / 32))
        for (int x = b.x1; x < b.x2; x += std::max(1, (b.x2 - b.x1) / 32)) {
            const float* p = static_cast<const float*>(img->getPixelAddress(x, y));
            if (!p) continue;
            s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; ++n;
        }
    if (n) for (int c = 0; c < 3; ++c) out[c] = float(s[c] / n);
}

class SpikePlugin : public OFX::ImageEffect
{
public:
    explicit SpikePlugin(OfxImageEffectHandle h) : ImageEffect(h)
    {
        dst_ = fetchClip(kOfxImageEffectOutputClipName);
        from_ = fetchClip(kOfxImageEffectTransitionSourceFromClipName);
        to_ = fetchClip(kOfxImageEffectTransitionSourceToClipName);
        transition_ = fetchDoubleParam(kOfxImageEffectTransitionParamName);
        mode_ = fetchChoiceParam("spikeMode");
        offset_ = fetchIntParam("frameOffset");
        strobeN_ = fetchIntParam("strobeN");
    }

    void getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& setter) override
    {
        const double t = args.time;
        OfxRangeD r;
        r.min = t - 64;
        r.max = t + 64;
        setter.setFramesNeeded(*from_, r);
        setter.setFramesNeeded(*to_, r);
        logLine("getFramesNeeded t=%.3f -> [%.1f, %.1f]", t, r.min, r.max);
    }

    void render(const OFX::RenderArguments& args) override
    {
        const double t = args.time;
        int mode = 0;
        mode_->getValueAtTime(t, mode);
        const int off = offset_->getValueAtTime(t);
        const int N = std::max(1, strobeN_->getValueAtTime(t));
        const double prog = transition_->getValueAtTime(t);

        std::unique_ptr<OFX::Image> dst(dst_->fetchImage(t));
        if (!dst) OFX::throwSuiteStatusException(kOfxStatFailed);

        double tf = t, tt = t;
        if (mode == 2) tf = tt = t + off;
        if (mode == 3) tf = tt = std::floor(t / N) * N;

        std::unique_ptr<OFX::Image> a(from_->fetchImage(tf));
        std::unique_ptr<OFX::Image> b(to_->fetchImage(tt));
        std::unique_ptr<OFX::Image> aNow, bNow;
        if (tf != t) {
            aNow.reset(from_->fetchImage(t));
            bNow.reset(to_->fetchImage(t));
        }

        const OfxRectI db = dst->getBounds();
        const OfxRangeD fr = from_->getFrameRange(), trg = to_->getFrameRange();
        const OfxRangeD efr = dst_->getFrameRange();
        const OfxRangeD ufr = from_->getUnmappedFrameRange(), utr = to_->getUnmappedFrameRange();
        float ma[3], mb[3], man[3], mbn[3];
        imageMean(a.get(), ma);
        imageMean(b.get(), mb);
        imageMean(aNow.get(), man);
        imageMean(bNow.get(), mbn);
        logLine("render t=%.3f prog=%.4f mode=%d fetchT=(%.1f,%.1f) scale=(%.3f,%.3f) field=%d cuda=%d metal=%d opencl=%d "
                "dst=[%d,%d,%d,%d] rowBytes=%d depth=%d comps=%d | fromRange=[%.1f,%.1f] toRange=[%.1f,%.1f] outRange=[%.1f,%.1f] unmapped from=[%.1f,%.1f] to=[%.1f,%.1f] | "
                "A=%s mean(%.3f,%.3f,%.3f) B=%s mean(%.3f,%.3f,%.3f) | Anow(%.3f,%.3f,%.3f) Bnow(%.3f,%.3f,%.3f)",
                t, prog, mode, tf, tt, args.renderScale.x, args.renderScale.y, (int)args.fieldToRender,
                (int)args.isEnabledCudaRender, (int)args.isEnabledMetalRender, (int)args.isEnabledOpenCLRender,
                db.x1, db.y1, db.x2, db.y2, dst->getRowBytes(), (int)dst->getPixelDepth(), (int)dst->getPixelComponents(),
                fr.min, fr.max, trg.min, trg.max, efr.min, efr.max, ufr.min, ufr.max, utr.min, utr.max,
                a ? "ok" : "NULL", ma[0], ma[1], ma[2], b ? "ok" : "NULL", mb[0], mb[1], mb[2],
                man[0], man[1], man[2], mbn[0], mbn[1], mbn[2]);
        if (a) {
            const OfxRectI ab = a->getBounds();
            logLine("   A bounds=[%d,%d,%d,%d] rowBytes=%d", ab.x1, ab.y1, ab.x2, ab.y2, a->getRowBytes());
        }

        const int W = db.x2 - db.x1, H = db.y2 - db.y1;
        const OfxRectI rw = args.renderWindow;
        auto worker = [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                float* d = static_cast<float*>(dst->getPixelAddress(rw.x1, y));
                for (int x = rw.x1; x < rw.x2; ++x, d += 4) {
                    const float* pa = a ? static_cast<const float*>(a->getPixelAddress(x, y)) : nullptr;
                    const float* pb = b ? static_cast<const float*>(b->getPixelAddress(x, y)) : nullptr;
                    static const float magenta[4] = {1, 0, 1, 1};
                    if (!pa) pa = magenta;
                    if (!pb) pb = magenta;
                    if (mode == 2) {
                        const float* s = (x - db.x1) < W / 2 ? pa : pb;
                        for (int c = 0; c < 4; ++c) d[c] = s[c];
                    } else {
                        const float k = float(prog);
                        for (int c = 0; c < 4; ++c) d[c] = pa[c] * (1 - k) + pb[c] * k;
                    }
                    if (mode == 1) {
                        const int lx = x - db.x1, ly = y - db.y1;
                        if (ly < H / 8 && lx < W / 8) { d[0] = 1; d[1] = 0; d[2] = 0; d[3] = 1; }
                        if (ly < H / 8 && lx >= W - W / 8) { d[0] = 0; d[1] = 1; d[2] = 0; d[3] = 1; }
                    }
                }
            }
        };
        const int nT = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        const int rows = rw.y2 - rw.y1;
        for (int i = 0; i < nT; ++i) {
            const int y0 = rw.y1 + rows * i / nT, y1 = rw.y1 + rows * (i + 1) / nT;
            if (y1 > y0) pool.emplace_back(worker, y0, y1);
        }
        for (auto& th : pool) th.join();
    }

private:
    OFX::Clip *dst_, *from_, *to_;
    OFX::DoubleParam* transition_;
    OFX::ChoiceParam* mode_;
    OFX::IntParam *offset_, *strobeN_;
};

class SpikeFactory : public OFX::PluginFactoryHelper<SpikeFactory>
{
public:
    SpikeFactory() : OFX::PluginFactoryHelper<SpikeFactory>(kPluginIdentifier, 0, 1) {}
    void load() override
    {
        const OFX::ImageEffectHostDescription* h = OFX::getImageEffectHostDescription();
        logLine("=== load host=%s label=%s version=%d.%d.%d (%s) temporalClipAccess=%d sequentialRender=%d",
                h->hostName.c_str(), h->hostLabel.c_str(), h->versionMajor, h->versionMinor, h->versionMicro,
                h->versionLabel.c_str(), (int)h->temporalClipAccess, h->sequentialRender);
    }
    void unload() override {}

    void describe(OFX::ImageEffectDescriptor& d) override
    {
        d.setLabels(kPluginName, kPluginName, kPluginName);
        d.setPluginGrouping(kPluginGrouping);
        d.setPluginDescription("AnalogSEG phase 0 diagnostics");
        d.addSupportedContext(OFX::eContextTransition);
        d.addSupportedBitDepth(OFX::eBitDepthFloat);
        d.setSingleInstance(false);
        d.setHostFrameThreading(false);
        d.setSupportsMultiResolution(false);
        d.setSupportsTiles(false);
        d.setTemporalClipAccess(true);
        d.setRenderTwiceAlways(false);
        d.setSupportsMultipleClipPARs(false);
    }

    void describeInContext(OFX::ImageEffectDescriptor& d, OFX::ContextEnum) override
    {
        for (const char* name : {kOfxImageEffectTransitionSourceFromClipName, kOfxImageEffectTransitionSourceToClipName}) {
            OFX::ClipDescriptor* c = d.defineClip(name);
            c->addSupportedComponent(OFX::ePixelComponentRGBA);
            c->setTemporalClipAccess(true);
            c->setSupportsTiles(false);
        }
        OFX::ClipDescriptor* out = d.defineClip(kOfxImageEffectOutputClipName);
        out->addSupportedComponent(OFX::ePixelComponentRGBA);
        out->setSupportsTiles(false);

        OFX::PageParamDescriptor* page = d.definePageParam("Controls");

        OFX::DoubleParamDescriptor* tr = d.defineDoubleParam(kOfxImageEffectTransitionParamName);
        tr->setLabels("Transition", "Transition", "Transition");
        tr->setDefault(0);
        tr->setRange(0, 1);
        tr->setDisplayRange(0, 1);
        page->addChild(*tr);

        OFX::ChoiceParamDescriptor* m = d.defineChoiceParam("spikeMode");
        m->setLabels("Spike Mode", "Spike Mode", "Spike Mode");
        m->appendOption("Crossfade");
        m->appendOption("Orientation");
        m->appendOption("Temporal (From | To @ t+offset)");
        m->appendOption("Strobe");
        m->setDefault(0);
        page->addChild(*m);

        OFX::IntParamDescriptor* o = d.defineIntParam("frameOffset");
        o->setLabels("Frame Offset", "Frame Offset", "Frame Offset");
        o->setDefault(0);
        o->setRange(-200, 200);
        o->setDisplayRange(-50, 50);
        page->addChild(*o);

        OFX::IntParamDescriptor* s = d.defineIntParam("strobeN");
        s->setLabels("Strobe Interval", "Strobe Interval", "Strobe Interval");
        s->setDefault(4);
        s->setRange(1, 60);
        s->setDisplayRange(1, 30);
        page->addChild(*s);
    }

    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new SpikePlugin(h); }
};

void OFX::Plugin::getPluginIDs(PluginFactoryArray& ids)
{
    static SpikeFactory spike;
    ids.push_back(&spike);
}
