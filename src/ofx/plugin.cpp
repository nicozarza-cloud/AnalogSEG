// AnalogSEG — OFX transition plugin (Resolve). Phase 1: CPU renderer.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>

#include "ofxsImageEffect.h"
#include "render_cpu.h"
#include "seg_params.h"

#define kPluginName "AnalogSEG"
#define kPluginGrouping "AnalogSEG"
#define kPluginIdentifier "com.zarza.AnalogSEG"
#define kPluginDescription "Analog vision-mixer wipes, mixes and cheesy 80s/90s DVE transitions"
#define kVersionMajor 0
#define kVersionMinor 1

namespace {

const char* const kModeLabels[M_COUNT] = {
    "Wipe", "Mix", "Additive Mix", "Non Additive Mix", "Mix through Matte",
    "FX Mosaic", "FX Paint", "FX Nega Flash", "FX Psychedelic", "FX Kaleidoscope",
    "FX Multi", "FX Spin Zoom", "FX Card Flip", "FX Page Turn", "FX Ripple"};

const char* const kPatternLabels[P_COUNT] = {
    "Horizontal", "Vertical", "Barn Door H", "Barn Door V", "Diagonal", "Corner Box", "Box",
    "Diamond", "Circle Iris", "Cross", "Clock", "Blinds H", "Blinds V", "Matrix", "Star", "Heart",
    "Logo Grow", "Logo Zoom", "Gradient Map"};

class AnalogSEGPlugin : public OFX::ImageEffect
{
public:
    explicit AnalogSEGPlugin(OfxImageEffectHandle h) : ImageEffect(h)
    {
        dst_ = fetchClip(kOfxImageEffectOutputClipName);
        from_ = fetchClip(kOfxImageEffectTransitionSourceFromClipName);
        to_ = fetchClip(kOfxImageEffectTransitionSourceToClipName);
        transition_ = fetchDoubleParam(kOfxImageEffectTransitionParamName);
        mode_ = fetchChoiceParam("mode");
        curve_ = fetchChoiceParam("curve");
        exactEnds_ = fetchBooleanParam("exactEndpoints");
        pattern_ = fetchChoiceParam("pattern");
        reverse_ = fetchBooleanParam("reverse");
        posX_ = fetchDoubleParam("posX");
        posY_ = fetchDoubleParam("posY");
        aspect_ = fetchDoubleParam("aspect");
        rotation_ = fetchDoubleParam("rotation");
        repeats_ = fetchIntParam("repeats");
        logoScale_ = fetchDoubleParam("logoScale");
        soft_ = fetchDoubleParam("soft");
        borderW_ = fetchDoubleParam("borderW");
        borderCol_ = fetchRGBParam("borderCol");
        dipCol_ = fetchRGBParam("dipCol");
        modAmp_ = fetchDoubleParam("modAmp");
        modFreq_ = fetchDoubleParam("modFreq");
        modDrift_ = fetchDoubleParam("modDrift");
        fxAmount_ = fetchDoubleParam("fxAmount");
        fxCycles_ = fetchDoubleParam("fxCycles");
        sdRaster_ = fetchBooleanParam("sdRaster");
        sdStd_ = fetchChoiceParam("sdStd");
        fieldOff_ = fetchDoubleParam("fieldOff");
    }

    void render(const OFX::RenderArguments& args) override;

private:
    SegParams gatherParams(double t);

    OFX::Clip *dst_, *from_, *to_;
    OFX::DoubleParam *transition_, *posX_, *posY_, *aspect_, *rotation_, *logoScale_, *soft_, *borderW_;
    OFX::DoubleParam *modAmp_, *modFreq_, *modDrift_, *fxAmount_, *fxCycles_, *fieldOff_;
    OFX::ChoiceParam *mode_, *curve_, *pattern_, *sdStd_;
    OFX::BooleanParam *exactEnds_, *reverse_, *sdRaster_;
    OFX::IntParam* repeats_;
    OFX::RGBParam *borderCol_, *dipCol_;
};

SegParams AnalogSEGPlugin::gatherParams(double t)
{
    SegParams P = segDefaultParams();
    mode_->getValueAtTime(t, P.mode);
    curve_->getValueAtTime(t, P.curve);
    pattern_->getValueAtTime(t, P.pattern);
    sdStd_->getValueAtTime(t, P.sdStd);
    P.reverse = reverse_->getValueAtTime(t) ? 1 : 0;
    P.sdRaster = sdRaster_->getValueAtTime(t) ? 1 : 0;
    P.repeats = repeats_->getValueAtTime(t);
    P.posX = (float)posX_->getValueAtTime(t);
    P.posY = (float)posY_->getValueAtTime(t);
    P.aspect = (float)aspect_->getValueAtTime(t);
    P.rotation = (float)rotation_->getValueAtTime(t);
    P.logoScale = (float)logoScale_->getValueAtTime(t);
    P.soft = (float)soft_->getValueAtTime(t);
    P.borderW = (float)borderW_->getValueAtTime(t);
    double r, g, b;
    borderCol_->getValueAtTime(t, r, g, b);
    P.borderCol[0] = (float)r; P.borderCol[1] = (float)g; P.borderCol[2] = (float)b;
    dipCol_->getValueAtTime(t, r, g, b);
    P.dipCol[0] = (float)r; P.dipCol[1] = (float)g; P.dipCol[2] = (float)b;
    P.modAmp = (float)modAmp_->getValueAtTime(t);
    P.modFreq = (float)modFreq_->getValueAtTime(t);
    P.modDrift = (float)modDrift_->getValueAtTime(t);
    P.fxAmount = (float)fxAmount_->getValueAtTime(t);
    P.fxCycles = (float)fxCycles_->getValueAtTime(t);
    P.fieldOff = (float)fieldOff_->getValueAtTime(t);

    // Resolve samples progress at frame centres: T = (t + 0.5) / N, never 0 or 1.
    // "Exact endpoints" remaps so the first frame is pure A and the last pure B.
    double T = transition_->getValueAtTime(t);
    if (exactEnds_->getValueAtTime(t)) {
        const OfxRangeD r = dst_->getFrameRange();
        const double N = r.max - r.min + 1.0;
        if (N > 1.5) T = (T * N - 0.5) / (N - 1.0);
    }
    P.progress = (float)std::min(1.0, std::max(0.0, T));
    return P;
}

void AnalogSEGPlugin::render(const OFX::RenderArguments& args)
{
    if (dst_->getPixelDepth() != OFX::eBitDepthFloat || dst_->getPixelComponents() != OFX::ePixelComponentRGBA)
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);

    const double t = args.time;
    std::unique_ptr<OFX::Image> dst(dst_->fetchImage(t));
    std::unique_ptr<OFX::Image> a(from_->fetchImage(t));
    std::unique_ptr<OFX::Image> b(to_->fetchImage(t));
    if (!dst) OFX::throwSuiteStatusException(kOfxStatFailed);

    const OfxRectI db = dst->getBounds();
    const int W = db.x2 - db.x1, H = db.y2 - db.y1;
    auto sameBounds = [&](OFX::Image* im) {
        if (!im) return false;
        const OfxRectI ib = im->getBounds();
        return ib.x1 == db.x1 && ib.y1 == db.y1 && ib.x2 == db.x2 && ib.y2 == db.y2 &&
               im->getPixelDepth() == OFX::eBitDepthFloat && im->getPixelComponents() == OFX::ePixelComponentRGBA;
    };
    // Missing / mismatched source: substitute the other one (or black if both fail).
    OFX::Image* ia = sameBounds(a.get()) ? a.get() : (sameBounds(b.get()) ? b.get() : nullptr);
    OFX::Image* ib = sameBounds(b.get()) ? b.get() : ia;
    float* out = static_cast<float*>(dst->getPixelData());
    const int outStride = dst->getRowBytes() / (int)sizeof(float);
    const OfxRectI rw = args.renderWindow;
    if (!ia) {
        for (int y = rw.y1; y < rw.y2; ++y)
            std::memset(out + (long)(y - db.y1) * outStride + (rw.x1 - db.x1) * 4, 0, sizeof(float) * 4 * (rw.x2 - rw.x1));
        return;
    }

    SegParams P = gatherParams(t);
    P.width = W;
    P.height = H;
    P.strideA = ia->getRowBytes() / (int)sizeof(float);
    P.strideB = ib->getRowBytes() / (int)sizeof(float);
    P.flipY = 1;  // OFX: memory row 0 is the bottom of the frame

    segRenderCPU(P, static_cast<const float*>(ia->getPixelData()), static_cast<const float*>(ib->getPixelData()), nullptr,
                 out, outStride, rw.x1 - db.x1, rw.y1 - db.y1, rw.x2 - db.x1, rw.y2 - db.y1);
}

// ------------------------------------------------------------------ descriptor helpers
OFX::DoubleParamDescriptor* defDouble(OFX::ImageEffectDescriptor& d, OFX::GroupParamDescriptor* grp, const char* name,
                                      const char* label, double def, double mn, double mx, const char* hint = "")
{
    OFX::DoubleParamDescriptor* p = d.defineDoubleParam(name);
    p->setLabels(label, label, label);
    p->setScriptName(name);
    p->setHint(hint);
    p->setDefault(def);
    p->setRange(mn, mx);
    p->setDisplayRange(mn, mx);
    p->setDoubleType(OFX::eDoubleTypePlain);
    if (grp) p->setParent(*grp);
    return p;
}

OFX::ChoiceParamDescriptor* defChoice(OFX::ImageEffectDescriptor& d, OFX::GroupParamDescriptor* grp, const char* name,
                                      const char* label, const char* const* opts, int n, int def)
{
    OFX::ChoiceParamDescriptor* p = d.defineChoiceParam(name);
    p->setLabels(label, label, label);
    p->setScriptName(name);
    for (int i = 0; i < n; ++i) p->appendOption(opts[i]);
    p->setDefault(def);
    p->setAnimates(false);
    if (grp) p->setParent(*grp);
    return p;
}

OFX::BooleanParamDescriptor* defBool(OFX::ImageEffectDescriptor& d, OFX::GroupParamDescriptor* grp, const char* name,
                                     const char* label, bool def, const char* hint = "")
{
    OFX::BooleanParamDescriptor* p = d.defineBooleanParam(name);
    p->setLabels(label, label, label);
    p->setScriptName(name);
    p->setHint(hint);
    p->setDefault(def);
    p->setAnimates(false);
    if (grp) p->setParent(*grp);
    return p;
}

OFX::GroupParamDescriptor* defGroup(OFX::ImageEffectDescriptor& d, const char* name, const char* label, bool open = true)
{
    OFX::GroupParamDescriptor* g = d.defineGroupParam(name);
    g->setLabels(label, label, label);
    g->setOpen(open);
    return g;
}

class AnalogSEGFactory : public OFX::PluginFactoryHelper<AnalogSEGFactory>
{
public:
    AnalogSEGFactory() : OFX::PluginFactoryHelper<AnalogSEGFactory>(kPluginIdentifier, kVersionMajor, kVersionMinor) {}
    void load() override {}
    void unload() override {}

    void describe(OFX::ImageEffectDescriptor& d) override
    {
        d.setLabels(kPluginName, kPluginName, kPluginName);
        d.setPluginGrouping(kPluginGrouping);
        d.setPluginDescription(kPluginDescription);
        d.addSupportedContext(OFX::eContextTransition);
        d.addSupportedBitDepth(OFX::eBitDepthFloat);
        d.setSingleInstance(false);
        d.setHostFrameThreading(false);
        d.setSupportsMultiResolution(false);
        d.setSupportsTiles(false);
        d.setTemporalClipAccess(false);
        d.setRenderTwiceAlways(false);
        d.setSupportsMultipleClipPARs(false);
    }

    void describeInContext(OFX::ImageEffectDescriptor& d, OFX::ContextEnum) override
    {
        for (const char* name : {kOfxImageEffectTransitionSourceFromClipName, kOfxImageEffectTransitionSourceToClipName}) {
            OFX::ClipDescriptor* c = d.defineClip(name);
            c->addSupportedComponent(OFX::ePixelComponentRGBA);
            c->setTemporalClipAccess(false);
            c->setSupportsTiles(false);
        }
        OFX::ClipDescriptor* out = d.defineClip(kOfxImageEffectOutputClipName);
        out->addSupportedComponent(OFX::ePixelComponentRGBA);
        out->setSupportsTiles(false);

        OFX::PageParamDescriptor* page = d.definePageParam("Controls");

        // Mandatory transition progress (driven by Resolve's ratio / ease controls).
        OFX::DoubleParamDescriptor* tr = defDouble(d, nullptr, kOfxImageEffectTransitionParamName, "Transition", 0, 0, 1);
        page->addChild(*tr);

        static const char* const kCurves[] = {"Linear", "S Curve"};
        static const char* const kSd[] = {"PAL 576i", "NTSC 480i"};

        OFX::GroupParamDescriptor* gMode = defGroup(d, "grpMode", "Mode");
        page->addChild(*gMode);
        page->addChild(*defChoice(d, gMode, "mode", "Mode", kModeLabels, M_COUNT, M_WIPE));
        page->addChild(*defChoice(d, gMode, "curve", "Fader Curve", kCurves, 2, C_LIN));
        page->addChild(*defBool(d, gMode, "exactEndpoints", "Exact Endpoints", true,
                                "First frame is pure outgoing clip, last frame pure incoming clip"));

        OFX::GroupParamDescriptor* gPat = defGroup(d, "grpPattern", "Pattern");
        page->addChild(*gPat);
        page->addChild(*defChoice(d, gPat, "pattern", "Wipe Pattern", kPatternLabels, P_COUNT, P_H));
        page->addChild(*defBool(d, gPat, "reverse", "Reverse Pattern", false));
        page->addChild(*defDouble(d, gPat, "posX", "Position X", 0.5, 0, 1));
        page->addChild(*defDouble(d, gPat, "posY", "Position Y", 0.5, 0, 1));
        page->addChild(*defDouble(d, gPat, "aspect", "Aspect", 1.0, 0.25, 4.0));
        page->addChild(*defDouble(d, gPat, "rotation", "Rotation", 0.0, -180, 180, "Degrees. Also sets the Page Turn direction."));
        {
            OFX::IntParamDescriptor* p = d.defineIntParam("repeats");
            p->setLabels("Repeats", "Repeats", "Repeats");
            p->setScriptName("repeats");
            p->setDefault(8);
            p->setRange(2, 32);
            p->setDisplayRange(2, 32);
            p->setParent(*gPat);
            page->addChild(*p);
        }
        page->addChild(*defDouble(d, gPat, "logoScale", "Logo Size", 0.4, 0.05, 2.0));

        OFX::GroupParamDescriptor* gEdge = defGroup(d, "grpEdge", "Edge");
        page->addChild(*gEdge);
        page->addChild(*defDouble(d, gEdge, "soft", "Softness", 0.0, 0, 0.5));
        page->addChild(*defDouble(d, gEdge, "borderW", "Border Width", 0.0, 0, 0.2));
        {
            OFX::RGBParamDescriptor* c = d.defineRGBParam("borderCol");
            c->setLabels("Border Color", "Border Color", "Border Color");
            c->setScriptName("borderCol");
            c->setDefault(0.75, 0.75, 0.1);
            c->setParent(*gEdge);
            page->addChild(*c);
            OFX::RGBParamDescriptor* m = d.defineRGBParam("dipCol");
            m->setLabels("Matte Color", "Matte Color", "Matte Color");
            m->setScriptName("dipCol");
            m->setHint("Mix through Matte colour and Card Flip background");
            m->setDefault(0, 0, 0);
            m->setParent(*gEdge);
            page->addChild(*m);
        }

        OFX::GroupParamDescriptor* gMod = defGroup(d, "grpMod", "Modulation", false);
        page->addChild(*gMod);
        page->addChild(*defDouble(d, gMod, "modAmp", "Modulation Amount", 0.0, 0, 0.2));
        page->addChild(*defDouble(d, gMod, "modFreq", "Modulation Frequency", 6.0, 0, 40));
        page->addChild(*defDouble(d, gMod, "modDrift", "Modulation Drift", 0.0, -4, 4));

        OFX::GroupParamDescriptor* gFx = defGroup(d, "grpFx", "FX");
        page->addChild(*gFx);
        page->addChild(*defDouble(d, gFx, "fxAmount", "FX Amount", 0.5, 0, 1));
        page->addChild(*defDouble(d, gFx, "fxCycles", "FX Cycles", 4.0, 0, 16));

        OFX::GroupParamDescriptor* gAn = defGroup(d, "grpAnalog", "Analog", false);
        page->addChild(*gAn);
        page->addChild(*defBool(d, gAn, "sdRaster", "SD Raster Stepping", false));
        page->addChild(*defChoice(d, gAn, "sdStd", "SD Standard", kSd, 2, SD_PAL));
        page->addChild(*defDouble(d, gAn, "fieldOff", "Field Offset", 0.0, 0, 0.05));
    }

    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new AnalogSEGPlugin(h); }
};

}  // namespace

void OFX::Plugin::getPluginIDs(PluginFactoryArray& ids)
{
    static AnalogSEGFactory factory;
    ids.push_back(&factory);
}
