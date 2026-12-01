// AnalogSEG — OFX transition plugin (Resolve). Phase 1: CPU renderer.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ofxsImageEffect.h"
#include "custom_map.h"
#include "render_cpu.h"
#include "seg_params.h"
#include "temporal.h"
#if defined(SEG_WITH_CUDA)
#include "render_cuda.h"
#include "temporal_cuda.h"
#elif defined(SEG_WITH_METAL)
#include "render_metal.h"
#endif

#define kPluginName "AnalogSEG"
#define kPluginGrouping "AnalogSEG"
#define kPluginIdentifier "com.zarza.AnalogSEG"
#define kPluginDescription "Analog vision-mixer wipes, mixes and cheesy 80s/90s DVE transitions"
#define kVersionMajor 0
#define kVersionMinor 1


// ------------------------------------------------------------------ GPU layer
// One host GPU API per platform: CUDA on Linux, Metal on macOS. `q` is the host's
// CUDA stream / Metal command queue; image pointers are device pointers / MTLBuffers.
#if defined(SEG_WITH_CUDA) || defined(SEG_WITH_METAL)
#define SEG_WITH_GPU 1
namespace gpu {
#if defined(SEG_WITH_CUDA)
const char* const kName = "CUDA";
const TemporalBackend::Kind kKind = TemporalBackend::CUDA;
using Map = SegCudaMap;
inline bool enabled(const OFX::RenderArguments& a) { return a.isEnabledCudaRender; }
inline void* queue(const OFX::RenderArguments& a) { return a.pCudaStream; }
inline bool render(const SegParams& P, const float* A, const float* B, const SegCust& c, float* out, int outStride,
                   int x0, int y0, int x1, int y1, void* q)
{
    return segRenderCUDA(P, A, B, c.host, c.dev, out, outStride, x0, y0, x1, y1, q);
}
inline bool clear(float* out, int outStride, int x0, int y0, int x1, int y1, void* q)
{
    return segCudaClear(out + (long)y0 * outStride + x0 * 4, outStride, 4 * (x1 - x0), y1 - y0, q);
}
inline std::unique_ptr<TemporalBackend> backend() { return makeCudaTemporalBackend(); }
inline bool check() { return segCudaCheck(); }
inline const char* lastError() { return segCudaLastError(); }
#else
const char* const kName = "Metal";
const TemporalBackend::Kind kKind = TemporalBackend::METAL;
using Map = SegMetalMap;
inline bool enabled(const OFX::RenderArguments& a) { return a.isEnabledMetalRender; }
inline void* queue(const OFX::RenderArguments& a) { return a.pMetalCmdQ; }
inline bool render(const SegParams& P, const float* A, const float* B, const SegCust& c, float* out, int outStride,
                   int x0, int y0, int x1, int y1, void* q)
{
    return segRenderMetal(P, A, B, c.host, c.dev, out, outStride, x0, y0, x1, y1, q);
}
inline bool clear(float* out, int outStride, int x0, int y0, int x1, int y1, void* q)
{
    return segMetalClear(out, outStride, x0, y0, x1, y1, q);
}
inline std::unique_ptr<TemporalBackend> backend() { return makeMetalTemporalBackend(); }
inline bool check() { return segMetalLastError()[0] == 0; }   // pipeline compile errors stick
inline const char* lastError() { return segMetalLastError(); }
#endif
}  // namespace gpu
#endif

namespace {

// Native file chooser for the path params (the host only shows a text field).
// Linux: zenity, else kdialog. macOS: AppleScript "choose file". Runs the helper
// without a shell; Resolve's library path is dropped so the dialog uses system libs.
// Returns "" if cancelled or no helper is available.
std::string browseFile(const char* title, const std::string& current)
{
    std::string start = current;
    const size_t slash = start.find_last_of('/');
    start = slash == std::string::npos ? std::string(std::getenv("HOME") ? std::getenv("HOME") : "/") + "/"
                                       : start.substr(0, slash + 1);
    std::vector<std::string> args;
#ifdef __APPLE__
    args = {"/usr/bin/osascript", "-e",
            std::string("POSIX path of (choose file with prompt \"") + title + "\")"};
#else
    auto exists = [](const char* p) { return access(p, X_OK) == 0; };
    if (exists("/usr/bin/zenity"))
        args = {"/usr/bin/zenity", "--file-selection", std::string("--title=") + title, "--filename=" + start,
                "--file-filter=Images | *.png *.PNG *.jpg *.JPG *.jpeg *.tga *.psd *.hdr *.exr *.EXR *.bmp",
                "--file-filter=All files | *"};
    else if (exists("/usr/bin/kdialog"))
        args = {"/usr/bin/kdialog", "--title", title, "--getopenfilename", start,
                "Images (*.png *.jpg *.jpeg *.tga *.psd *.hdr *.exr *.bmp)"};
    else
        return "";
#endif
    int fds[2];
    if (pipe(fds) != 0) return "";
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return ""; }
    if (pid == 0) {
        dup2(fds[1], STDOUT_FILENO);
        close(fds[0]); close(fds[1]);
        unsetenv("LD_LIBRARY_PATH");
        unsetenv("LD_PRELOAD");
        unsetenv("QT_PLUGIN_PATH");
        std::vector<char*> av;
        for (auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        execv(av[0], av.data());
        _exit(127);
    }
    close(fds[1]);
    std::string outStr;
    char buf[1024];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) outStr.append(buf, (size_t)n);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return "";
    while (!outStr.empty() && (outStr.back() == '\n' || outStr.back() == '\r')) outStr.pop_back();
    return outStr;
}

// Debug log: ANALOGSEG_LOG=/path in the environment, or create /tmp/AnalogSEG.log to enable.
void dbg(const char* fmt, ...)
{
    static const char* envPath = std::getenv("ANALOGSEG_LOG");
    const char* path = envPath ? envPath : "/tmp/AnalogSEG.log";
    if (!envPath) {
        FILE* probe = std::fopen(path, "r");
        if (!probe) return;
        std::fclose(probe);
    }
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    FILE* f = std::fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fputc('\n', f);
    std::fclose(f);
}

const char* const kTfxLabels[TFX_COUNT] = {"None", "Trail / After Image", "Video Feedback", "Echo Multi",
                                           "Luma Key Trail", "Time Displacement", "Chroma Delay"};
const char* const kSrcTimeLabels[ST_COUNT] = {"Normal", "Strobe", "Stutter", "Rewind"};
const char* const kBlendLabels[] = {"Lighten", "Add", "Average"};

const char* const kModeLabels[M_COUNT] = {
    "Wipe", "Mix", "Additive Mix", "Non Additive Mix", "Mix through Matte",
    "FX Mosaic", "FX Paint", "FX Nega Flash", "FX Psychedelic", "FX Kaleidoscope",
    "FX Multi", "FX Spin Zoom", "FX Card Flip", "FX Page Turn", "FX Ripple"};

const char* const kPatternLabels[P_COUNT] = {
    "Horizontal", "Vertical", "Barn Door H", "Barn Door V", "Diagonal", "Corner Box", "Box",
    "Diamond", "Circle Iris", "Cross", "Clock", "Blinds H", "Blinds V", "Matrix", "Star", "Heart",
    "Logo Grow", "Logo Zoom", "Gradient Map"};

// Presets: "key=value ..." over the defaults (colours as r,g,b). Applying one resets
// every look parameter first; Custom Files, Exact Endpoints and Linear Light are kept.
// Indices: see SegMode / SegPattern / TemporalFx / SourceTime.
struct Preset { const char* name; const char* spec; };
const Preset kPresets[] = {
    {"Custom", ""},
    {"GVG 100 Star Wipe", "mode=0 pattern=14 borderW=0.012 borderCol=0.95,0.8,0.15 soft=0.004"},
    {"GVG Soft Circle Iris", "mode=0 pattern=8 soft=0.12"},
    {"Sony Heart Wipe", "mode=0 pattern=15 borderW=0.015 borderCol=1,0.35,0.6 soft=0.005"},
    {"Clock Wipe", "mode=0 pattern=10 soft=0.01"},
    {"Videonics Blinds", "mode=0 pattern=11 repeats=10 soft=0.02"},
    {"Wavy Box", "mode=0 pattern=6 modAmp=0.04 modFreq=8 modDrift=2 borderW=0.01 borderCol=0.2,0.9,1"},
    {"SD Interlaced Diamond", "mode=0 pattern=7 sdRaster=1 fieldOff=0.008 borderW=0.01"},
    {"MX50 Mosaic", "mode=5 fxAmount=0.6"},
    {"MX50 Strobe Mix", "mode=1 srcTime=1 srcInterval=3"},
    {"MX50 After Image Wipe", "mode=0 pattern=1 tfx=1 trailLen=8 trailDecay=0.75 borderW=0.01"},
    {"MX50 Multi Strobe", "mode=10 tfx=3 trailStep=2 borderW=0.01 fxCycles=4"},
    {"Toaster Spin Zoom", "mode=11 borderW=0.02 borderCol=0.9,0.9,0.9 fxCycles=1"},
    {"Toaster Spin Trail", "mode=11 borderW=0.02 fxCycles=1.5 tfx=1 trailLen=6 trailDecay=0.7"},
    {"ADO Card Flip", "mode=12 fxAmount=0.6"},
    {"Quantel Page Turn", "mode=13 fxAmount=0.4 rotation=-30"},
    {"CVI Psychedelic", "mode=8 fxAmount=0.8 fxCycles=4 tfx=2 fbZoom=1.04 fbRotate=2 fbHue=0.06 trailLen=8"},
    {"CVI Kaleidoscope", "mode=9 fxCycles=6 fxAmount=0.7"},
    {"Video Feedback Tunnel", "mode=1 tfx=2 fbZoom=0.92 fbRotate=5 fbHue=0.04 trailLen=12 trailDecay=0.8 trailBlend=1"},
    {"Luma Key Trail Mix", "mode=1 tfx=4 trailLen=10 trailDecay=0.85 keyThresh=0.55"},
    {"Time Displacement Iris", "mode=0 pattern=8 tfx=5 trailLen=10 trailStep=2"},
    {"VHS Chroma Delay Dip", "mode=4 tfx=6 trailStep=3 chromaShift=0.012"},
    {"Rewind Mix", "mode=1 srcTime=3"},
    {"Nega Flash Cut", "mode=7 fxAmount=0.3"},
    {"Ripple Dissolve", "mode=14 fxAmount=0.6 fxCycles=6"},
    {"Logo Grow (needs Logo File)", "mode=0 pattern=16 borderW=0.01 soft=0.005"},
};
const int kPresetCount = (int)(sizeof(kPresets) / sizeof(kPresets[0]));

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
        srcTime_ = fetchChoiceParam("srcTime");
        strobeN_ = fetchIntParam("srcInterval");
        tfx_ = fetchChoiceParam("tfx");
        tLen_ = fetchIntParam("trailLen");
        tStep_ = fetchIntParam("trailStep");
        tDecay_ = fetchDoubleParam("trailDecay");
        tBlend_ = fetchChoiceParam("trailBlend");
        cleanEnds_ = fetchBooleanParam("cleanEnds");
        fbZoom_ = fetchDoubleParam("fbZoom");
        fbRot_ = fetchDoubleParam("fbRotate");
        fbOffX_ = fetchDoubleParam("fbOffX");
        fbOffY_ = fetchDoubleParam("fbOffY");
        fbHue_ = fetchDoubleParam("fbHue");
        keyThresh_ = fetchDoubleParam("keyThresh");
        keySoft_ = fetchDoubleParam("keySoft");
        chromaShift_ = fetchDoubleParam("chromaShift");
        logoFile_ = fetchStringParam("logoFile");
        gradFile_ = fetchStringParam("gradFile");
        logoThresh_ = fetchDoubleParam("logoThresh");
        logoInvert_ = fetchBooleanParam("logoInvert");
        gradInvert_ = fetchBooleanParam("gradInvert");
        mapRes_ = fetchIntParam("mapRes");
        preset_ = fetchChoiceParam("preset");
        linearMix_ = fetchBooleanParam("linearMix");
        linGamma_ = fetchDoubleParam("linGamma");
        registerParams();
        updateVisibility();
    }

    void render(const OFX::RenderArguments& args) override;
    void purgeCaches() override { engine_.clear(); }
    void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override
    {
        if (applying_) return;
        if (name == "preset" && args.reason == OFX::eChangeUserEdit) {
            int idx = 0;
            preset_->getValue(idx);
            applyPreset(idx);
        }
        static const char* const kVisDrivers[] = {"preset", "mode", "pattern", "tfx", "srcTime", "sdRaster", "linearMix"};
        for (const char* d : kVisDrivers)
            if (name == d) { updateVisibility(); break; }
        if (name == "clearCache") engine_.clear();
        if (name == "logoBrowse" || name == "gradBrowse") {
            const bool logo = name == "logoBrowse";
            OFX::StringParam* target = logo ? logoFile_ : gradFile_;
            std::string cur;
            target->getValue(cur);
            const std::string picked = browseFile(logo ? "AnalogSEG: Logo File" : "AnalogSEG: Gradient File",
                                                  normalizeMapPath(cur));
            dbg("browse %s -> '%s'", name.c_str(), picked.c_str());
            if (!picked.empty()) target->setValue(picked);
        }
    }

private:
    SegParams gatherParams(double t, const CustomMap* map = nullptr);
    void registerParams();
    void applyPreset(int idx);
    void updateVisibility();
    void show(const char* name, bool on);
    // Custom map the current pattern needs at time t (null: none / failed -> Star / Horizontal fallback).
    std::shared_ptr<const CustomMap> customMapFor(double t);
    TemporalSettings gatherTemporal(double t);

    OFX::Clip *dst_, *from_, *to_;
    OFX::DoubleParam *transition_, *posX_, *posY_, *aspect_, *rotation_, *logoScale_, *soft_, *borderW_;
    OFX::DoubleParam *modAmp_, *modFreq_, *modDrift_, *fxAmount_, *fxCycles_, *fieldOff_;
    OFX::ChoiceParam *mode_, *curve_, *pattern_, *sdStd_;
    OFX::BooleanParam *exactEnds_, *reverse_, *sdRaster_;
    OFX::IntParam* repeats_;
    OFX::RGBParam *borderCol_, *dipCol_;
    OFX::BooleanParam* cleanEnds_;
    OFX::IntParam *strobeN_, *tLen_, *tStep_;
    OFX::ChoiceParam *srcTime_, *tfx_, *tBlend_;
    OFX::DoubleParam *tDecay_, *fbZoom_, *fbRot_, *fbOffX_, *fbOffY_, *fbHue_, *keyThresh_, *keySoft_, *chromaShift_;
    OFX::StringParam *logoFile_, *gradFile_;
    OFX::DoubleParam* logoThresh_;
    OFX::BooleanParam *logoInvert_, *gradInvert_;
    OFX::IntParam* mapRes_;
    std::string lastMapErr_;
    OFX::ChoiceParam* preset_;
    OFX::BooleanParam* linearMix_;
    OFX::DoubleParam* linGamma_;
    // name -> param (visibility), name -> setter (presets), resetters (look params only)
    std::map<std::string, OFX::Param*> params_;
    std::map<std::string, std::function<void(const std::vector<double>&)>> setters_;
    std::vector<std::function<void()>> resetters_;
    bool applying_ = false;
    TemporalEngine engine_;
#ifdef SEG_WITH_GPU
    std::mutex devMapMutex_;
    gpu::Map devMap_;
#endif
};

TemporalSettings AnalogSEGPlugin::gatherTemporal(double t)
{
    TemporalSettings ts;
    srcTime_->getValueAtTime(t, ts.srcTime);
    ts.interval = strobeN_->getValueAtTime(t);
    tfx_->getValueAtTime(t, ts.fx);
    ts.length = tLen_->getValueAtTime(t);
    ts.step = std::max(1, tStep_->getValueAtTime(t));
    ts.decay = (float)tDecay_->getValueAtTime(t);
    tBlend_->getValueAtTime(t, ts.blend);
    ts.cleanEnds = cleanEnds_->getValueAtTime(t) ? 1 : 0;
    ts.fbZoom = (float)fbZoom_->getValueAtTime(t);
    ts.fbRotate = (float)fbRot_->getValueAtTime(t);
    ts.fbOffX = (float)fbOffX_->getValueAtTime(t);
    ts.fbOffY = (float)fbOffY_->getValueAtTime(t);
    ts.fbHue = (float)fbHue_->getValueAtTime(t);
    ts.keyThresh = (float)keyThresh_->getValueAtTime(t);
    ts.keySoft = (float)keySoft_->getValueAtTime(t);
    ts.chromaShift = (float)chromaShift_->getValueAtTime(t);
    return ts;
}

void AnalogSEGPlugin::registerParams()
{
    // Params a preset must not touch.
    static const char* const kKeep[] = {"logoFile", "gradFile", "logoThresh", "logoInvert", "gradInvert", "mapRes",
                                        "exactEndpoints", "linearMix", "linGamma", "preset"};
    auto keep = [](const std::string& n) {
        for (const char* k : kKeep) if (n == k) return true;
        return false;
    };
    auto add = [&](const std::string& n, OFX::Param* p, std::function<void(const std::vector<double>&)> set,
                   std::function<void()> reset) {
        params_[n] = p;
        setters_[n] = std::move(set);
        if (!keep(n)) resetters_.push_back(std::move(reset));
    };
    auto dbl = [&](const char* n) {
        OFX::DoubleParam* p = fetchDoubleParam(n);
        add(n, p, [p](const std::vector<double>& v) { p->setValue(v[0]); }, [p] { p->setValue(p->getDefault()); });
    };
    auto integer = [&](const char* n) {
        OFX::IntParam* p = fetchIntParam(n);
        add(n, p, [p](const std::vector<double>& v) { p->setValue((int)std::lround(v[0])); },
            [p] { p->setValue(p->getDefault()); });
    };
    auto choice = [&](const char* n) {
        OFX::ChoiceParam* p = fetchChoiceParam(n);
        add(n, p, [p](const std::vector<double>& v) { p->setValue((int)std::lround(v[0])); }, [p] {
            int d = 0;
            p->getDefault(d);
            p->setValue(d);
        });
    };
    auto boolean = [&](const char* n) {
        OFX::BooleanParam* p = fetchBooleanParam(n);
        add(n, p, [p](const std::vector<double>& v) { p->setValue(v[0] != 0.0); }, [p] {
            bool d = false;
            p->getDefault(d);
            p->setValue(d);
        });
    };
    auto rgb = [&](const char* n) {
        OFX::RGBParam* p = fetchRGBParam(n);
        add(n, p, [p](const std::vector<double>& v) { if (v.size() >= 3) p->setValue(v[0], v[1], v[2]); }, [p] {
            double r, g, b;
            p->getDefault(r, g, b);
            p->setValue(r, g, b);
        });
    };
    auto other = [&](const char* n, OFX::Param* p) { params_[n] = p; };

    for (const char* n : {"mode", "curve", "pattern", "sdStd", "srcTime", "tfx", "trailBlend", "preset"}) choice(n);
    for (const char* n : {"exactEndpoints", "reverse", "sdRaster", "cleanEnds", "logoInvert", "gradInvert", "linearMix"})
        boolean(n);
    for (const char* n : {"repeats", "srcInterval", "trailLen", "trailStep", "mapRes"}) integer(n);
    for (const char* n : {"posX", "posY", "aspect", "rotation", "logoScale", "soft", "borderW", "modAmp", "modFreq",
                          "modDrift", "fxAmount", "fxCycles", "fieldOff", "trailDecay", "fbZoom", "fbRotate", "fbOffX",
                          "fbOffY", "fbHue", "keyThresh", "keySoft", "chromaShift", "logoThresh", "linGamma"})
        dbl(n);
    for (const char* n : {"borderCol", "dipCol"}) rgb(n);
    other("logoFile", logoFile_);
    other("gradFile", gradFile_);
    for (const char* n : {"logoBrowse", "gradBrowse", "clearCache"}) other(n, fetchPushButtonParam(n));
    for (const char* n : {"grpPattern", "grpFiles", "grpEdge", "grpMod", "grpFx", "grpAnalog", "grpTemporal"})
        other(n, fetchGroupParam(n));
}

void AnalogSEGPlugin::applyPreset(int idx)
{
    if (idx <= 0 || idx >= kPresetCount) return;   // "Custom": leave everything as is
    applying_ = true;
    for (auto& r : resetters_) r();
    std::istringstream in(kPresets[idx].spec);
    std::string kv;
    while (in >> kv) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = kv.substr(0, eq);
        std::vector<double> vals;
        std::stringstream vs(kv.substr(eq + 1));
        std::string item;
        while (std::getline(vs, item, ',')) vals.push_back(std::atof(item.c_str()));
        auto it = setters_.find(key);
        if (it != setters_.end() && !vals.empty()) it->second(vals);
        else dbg("preset '%s': unknown key %s", kPresets[idx].name, key.c_str());
    }
    applying_ = false;
    engine_.clear();
    dbg("preset applied: %s", kPresets[idx].name);
}

void AnalogSEGPlugin::show(const char* name, bool on)
{
    auto it = params_.find(name);
    if (it == params_.end()) return;
    it->second->setEnabled(on);
    it->second->setIsSecret(!on);
}

// Hide what the current Mode / Pattern / Temporal FX doesn't use.
void AnalogSEGPlugin::updateVisibility()
{
    int mode = 0, pat = 0, fx = 0, st = 0;
    mode_->getValue(mode);
    pattern_->getValue(pat);
    tfx_->getValue(fx);
    srcTime_->getValue(st);
    const bool sd = sdRaster_->getValue();
    const bool wipe = mode == M_WIPE;
    const bool usesPattern = wipe || fx == TFX_TIME_DISPLACE;
    const bool logo = usesPattern && (pat == P_LOGO_GROW || pat == P_LOGO_ZOOM);
    const bool grad = usesPattern && pat == P_GRAD;
    auto in = [&](std::initializer_list<int> l, int v) {
        for (int x : l) if (x == v) return true;
        return false;
    };

    show("grpPattern", usesPattern || in({M_KALEIDO, M_RIPPLE, M_SPIN, M_PAGE}, mode));
    for (const char* n : {"pattern", "reverse", "aspect"}) show(n, usesPattern);
    for (const char* n : {"posX", "posY"}) show(n, usesPattern || in({M_KALEIDO, M_RIPPLE, M_SPIN}, mode));
    show("rotation", usesPattern || mode == M_PAGE);
    show("repeats", usesPattern && in({P_BLINDS_H, P_BLINDS_V, P_MATRIX}, pat));
    show("logoScale", logo);

    show("grpFiles", logo || grad);
    for (const char* n : {"logoFile", "logoBrowse", "logoThresh", "logoInvert"}) show(n, logo);
    for (const char* n : {"gradFile", "gradBrowse", "gradInvert"}) show(n, grad);
    show("mapRes", logo || grad);

    const bool border = wipe || in({M_MULTI, M_SPIN}, mode);
    const bool matte = in({M_DIP, M_FLIP}, mode);
    show("grpEdge", border || matte);
    show("soft", wipe);
    show("borderW", border);
    show("borderCol", border);
    show("dipCol", matte);

    show("grpMod", wipe);
    for (const char* n : {"modAmp", "modFreq", "modDrift"}) show(n, wipe);

    const bool amount = in({M_MOSAIC, M_PAINT, M_NEGA, M_PSYCHO, M_KALEIDO, M_FLIP, M_PAGE, M_RIPPLE}, mode);
    const bool cycles = in({M_PSYCHO, M_KALEIDO, M_MULTI, M_SPIN, M_RIPPLE}, mode);
    show("grpFx", amount || cycles);
    show("fxAmount", amount);
    show("fxCycles", cycles);

    show("sdStd", sd);
    show("fieldOff", sd);

    show("srcInterval", st == ST_STROBE || st == ST_STUTTER);
    show("trailLen", in({TFX_TRAIL, TFX_FEEDBACK, TFX_LUMA_TRAIL, TFX_TIME_DISPLACE}, fx));
    show("trailStep", fx != TFX_NONE);
    show("trailDecay", in({TFX_TRAIL, TFX_FEEDBACK, TFX_LUMA_TRAIL}, fx));
    show("trailBlend", in({TFX_TRAIL, TFX_FEEDBACK}, fx));
    show("cleanEnds", fx != TFX_NONE || st != ST_NORMAL);
    for (const char* n : {"fbZoom", "fbRotate", "fbOffX", "fbOffY", "fbHue"}) show(n, fx == TFX_FEEDBACK);
    for (const char* n : {"keyThresh", "keySoft"}) show(n, fx == TFX_LUMA_TRAIL);
    show("chromaShift", fx == TFX_CHROMA_DELAY);

    show("linGamma", linearMix_->getValue());
}

std::shared_ptr<const CustomMap> AnalogSEGPlugin::customMapFor(double t)
{
    int pat = 0;
    pattern_->getValueAtTime(t, pat);
    const bool logo = pat == P_LOGO_GROW || pat == P_LOGO_ZOOM;
    if (!logo && pat != P_GRAD) return nullptr;
    CustomMapOptions o;
    o.kind = logo ? CUST_LOGO : CUST_GRAD;
    o.size = mapRes_->getValueAtTime(t);
    o.threshold = (float)logoThresh_->getValueAtTime(t);
    o.invert = logo ? logoInvert_->getValueAtTime(t) : gradInvert_->getValueAtTime(t);
    std::string path;
    (logo ? logoFile_ : gradFile_)->getValueAtTime(t, path);
    std::string err;
    auto map = getCustomMap(path, o, &err);
    const std::string msg = map ? "" : path + ": " + err;
    if (msg != lastMapErr_) {
        lastMapErr_ = msg;
        if (map) dbg("custom map %s: %dx%d range=%.4f", path.c_str(), map->w, map->h, map->range);
        else dbg("custom map not loaded (%s) -> fallback pattern", msg.c_str());
    }
    return map;
}

SegParams AnalogSEGPlugin::gatherParams(double t, const CustomMap* map)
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
    if (map) map->apply(P);
    P.linGamma = linearMix_->getValueAtTime(t) ? (float)linGamma_->getValueAtTime(t) : 0.0f;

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
#ifdef SEG_WITH_GPU
    const bool useGpu = gpu::enabled(args);
    void* q = gpu::queue(args);
    const char* gpuName = gpu::kName;
#else
    const bool useGpu = false;
    void* q = nullptr;
    const char* gpuName = "none";
#endif
    auto gpuFail = [&](const char* what) {
#ifdef SEG_WITH_GPU
        dbg("%s %s failed: %s", gpuName, what, gpu::lastError());
#endif
        OFX::throwSuiteStatusException(kOfxStatFailed);
    };
    const int wx0 = rw.x1 - db.x1, wy0 = rw.y1 - db.y1, wx1 = rw.x2 - db.x1, wy1 = rw.y2 - db.y1;

    if (!ia) {
#ifdef SEG_WITH_GPU
        if (useGpu) {
            if (!gpu::clear(out, outStride, wx0, wy0, wx1, wy1, q)) gpuFail("clear");
            return;
        }
#endif
        for (int y = wy0; y < wy1; ++y) std::memset(out + (long)y * outStride + wx0 * 4, 0, sizeof(float) * 4 * (wx1 - wx0));
        return;
    }
    const float* pa = static_cast<const float*>(ia->getPixelData());
    const float* pb = static_cast<const float*>(ib->getPixelData());
    const int strideA = ia->getRowBytes() / (int)sizeof(float);
    const int strideB = ib->getRowBytes() / (int)sizeof(float);

    const std::shared_ptr<const CustomMap> map = customMapFor(t);
    SegCust cust;
    if (map) {
        cust.host = map->data.data();
        cust.id = map->id;
#ifdef SEG_WITH_GPU
        if (useGpu) {
            std::lock_guard<std::mutex> lk(devMapMutex_);
            cust.dev = devMap_.ensure(map->data.data(), map->data.size(), map->id, q);
            if (!cust.dev) gpuFail("custom map upload");
        }
#endif
    }
    const CustomMap* mp = map.get();

    const TemporalSettings ts = gatherTemporal(t);
    if (ts.active()) {
        const OfxRangeD fr = dst_->getFrameRange();
        const int tFirst = (int)std::lround(fr.min), tLast = (int)std::lround(fr.max);
        // The engine's frame cache lives where the images are: VRAM on GPU, RAM otherwise.
#ifdef SEG_WITH_GPU
        const TemporalBackend::Kind want = useGpu ? gpu::kKind : TemporalBackend::CPU;
        if (engine_.backendKind() != want) {
            engine_.useBackend(useGpu ? gpu::backend() : makeCpuTemporalBackend());
            dbg("temporal backend -> %s", useGpu ? gpuName : "CPU");
        }
#endif
        if (!engine_.render((int)std::lround(t), tFirst, tLast, ts, [this, mp](int tq) { return gatherParams(tq, mp); },
                            FrameView{pa, pb, strideA, strideB}, W, H, 1, cust, out, outStride, useGpu ? q : nullptr))
            gpuFail("temporal render (out of memory?)");
#ifdef SEG_WITH_GPU
        if (useGpu && !gpu::check()) gpuFail("temporal kernels");
#endif
        const TemporalEngine::Stats st = engine_.lastStats();
        dbg("t=%.1f range=[%d,%d] seq=%d gpu=%d fx=%d srcTime=%d src=%d echoes used=%d missing=%d baseRenders=%d cacheMB=%zu",
            t, tFirst, tLast, (int)args.sequentialRenderStatus, (int)useGpu, ts.fx, ts.srcTime, st.srcKey, st.echoesUsed,
            st.echoesMissing, st.baseRenders, engine_.bytes() >> 20);
        return;
    }

    SegParams P = gatherParams(t, mp);
    P.width = W;
    P.height = H;
    P.strideA = strideA;
    P.strideB = strideB;
    P.flipY = 1;  // OFX: memory row 0 is the bottom of the frame

#ifdef SEG_WITH_GPU
    if (useGpu) {
        if (!gpu::render(P, pa, pb, cust, out, outStride, wx0, wy0, wx1, wy1, q)) gpuFail("render");
        static bool once = false;
        if (!once) { once = true; dbg("%s render path active (queue=%p, %dx%d)", gpuName, q, W, H); }
        return;
    }
#endif
    segRenderCPU(P, pa, pb, cust.host, out, outStride, wx0, wy0, wx1, wy1);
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
#if defined(SEG_WITH_CUDA)
        d.setSupportsCudaRender(true);
        d.setSupportsCudaStream(true);
#elif defined(SEG_WITH_METAL)
        d.setSupportsMetalRender(true);
#endif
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
        {
            std::vector<const char*> names;
            for (const Preset& pr : kPresets) names.push_back(pr.name);
            OFX::ChoiceParamDescriptor* p = defChoice(d, gMode, "preset", "Preset", names.data(), kPresetCount, 0);
            p->setHint("Loads a classic look (resets the look parameters; keeps Custom Files and Linear Light)");
            page->addChild(*p);
        }
        page->addChild(*defChoice(d, gMode, "mode", "Mode", kModeLabels, M_COUNT, M_WIPE));
        page->addChild(*defChoice(d, gMode, "curve", "Fader Curve", kCurves, 2, C_LIN));
        page->addChild(*defBool(d, gMode, "exactEndpoints", "Exact Endpoints", true,
                                "First frame is pure outgoing clip, last frame pure incoming clip"));

        page->addChild(*defBool(d, gMode, "linearMix", "Linear Light Mix", false,
                                "Mix in linear light instead of on timeline values (the hardware mixed gamma-encoded video)"));
        page->addChild(*defDouble(d, gMode, "linGamma", "Timeline Gamma", 2.4, 1.0, 3.0,
                                  "Power used to linearise the timeline (2.4 Rec.709/BT.1886, 2.2 sRGB-ish)"));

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

        OFX::GroupParamDescriptor* gFiles = defGroup(d, "grpFiles", "Custom Files", false);
        page->addChild(*gFiles);
        auto defFile = [&](const char* name, const char* label, const char* hint) {
            OFX::StringParamDescriptor* p = d.defineStringParam(name);
            p->setLabels(label, label, label);
            p->setScriptName(name);
            p->setHint(hint);
            p->setStringType(OFX::eStringTypeFilePath);
            p->setFilePathExists(true);
            p->setDefault("");
            p->setAnimates(false);
            p->setParent(*gFiles);
            page->addChild(*p);
        };
        defFile("logoFile", "Logo File",
                "Image for Logo Grow / Logo Zoom (PNG, JPG, TGA, PSD, HDR, EXR). Mask from alpha, or luma if "
                "there is no alpha. Without a file the pattern falls back to Star.");
        auto defBrowse = [&](const char* name, const char* label) {
            OFX::PushButtonParamDescriptor* b = d.definePushButtonParam(name);
            b->setLabels(label, label, label);
            b->setHint("Open a file chooser (or paste / drag a path into the field above)");
            b->setParent(*gFiles);
            page->addChild(*b);
        };
        defBrowse("logoBrowse", "Browse Logo...");
        page->addChild(*defDouble(d, gFiles, "logoThresh", "Logo Threshold", 0.5, 0.01, 0.99,
                                  "Alpha (or luma) level that separates logo from background"));
        page->addChild(*defBool(d, gFiles, "logoInvert", "Logo Invert", false,
                                "Luma logos: use for a light logo on a dark background"));
        defFile("gradFile", "Gradient File",
                "Grey map for Gradient Map: dark areas are revealed first. 16-bit / EXR keep smooth ramps. "
                "Without a file the pattern falls back to Horizontal.");
        defBrowse("gradBrowse", "Browse Gradient...");
        page->addChild(*defBool(d, gFiles, "gradInvert", "Gradient Invert", false));
        {
            OFX::IntParamDescriptor* p = d.defineIntParam("mapRes");
            p->setLabels("Map Resolution", "Map Resolution", "Map Resolution");
            p->setScriptName("mapRes");
            p->setHint("Longest side of the logo SDF / gradient map");
            p->setDefault(512);
            p->setRange(64, 2048);
            p->setDisplayRange(64, 2048);
            p->setAnimates(false);
            p->setParent(*gFiles);
            page->addChild(*p);
        }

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

        auto defInt = [&](OFX::GroupParamDescriptor* grp, const char* name, const char* label, int def, int mn, int mx,
                          const char* hint) {
            OFX::IntParamDescriptor* p = d.defineIntParam(name);
            p->setLabels(label, label, label);
            p->setScriptName(name);
            p->setHint(hint);
            p->setDefault(def);
            p->setRange(mn, mx);
            p->setDisplayRange(mn, mx);
            p->setParent(*grp);
            return p;
        };
        OFX::GroupParamDescriptor* gT = defGroup(d, "grpTemporal", "Temporal");
        page->addChild(*gT);
        page->addChild(*defChoice(d, gT, "srcTime", "Source Time", kSrcTimeLabels, ST_COUNT, ST_NORMAL));
        page->addChild(*defInt(gT, "srcInterval", "Source Interval", 4, 1, 30,
                               "Strobe: frames per held image. Stutter: loop length. "
                               "Temporal effects use frames already rendered: play the transition once to fill the cache."));
        page->addChild(*defChoice(d, gT, "tfx", "Temporal FX", kTfxLabels, TFX_COUNT, TFX_NONE));
        page->addChild(*defInt(gT, "trailLen", "Echoes", 6, 1, 16,
                               "Number of after-images. Time Displacement: number of delay levels"));
        page->addChild(*defInt(gT, "trailStep", "Echo Step", 1, 1, 12,
                               "Frames between echoes / Echo Multi tiles / delay levels. Chroma Delay: delay in frames"));
        page->addChild(*defDouble(d, gT, "trailDecay", "Decay", 0.7, 0, 1, "Weight of echo k = decay^k"));
        page->addChild(*defChoice(d, gT, "trailBlend", "Echo Blend", kBlendLabels, 3, TB_LIGHTEN));
        page->addChild(*defBool(d, gT, "cleanEnds", "Clean Ends", true,
                                "Fade echoes out over the last 20% and release the strobe on the first/last frame"));
        page->addChild(*defDouble(d, gT, "fbZoom", "Feedback Zoom", 1.05, 0.5, 2.0, "Per echo. >1 grows outwards, <1 tunnels in"));
        page->addChild(*defDouble(d, gT, "fbRotate", "Feedback Rotate", 3.0, -45, 45, "Degrees per echo"));
        page->addChild(*defDouble(d, gT, "fbOffX", "Feedback Offset X", 0.0, -0.2, 0.2, "Per echo, frame heights"));
        page->addChild(*defDouble(d, gT, "fbOffY", "Feedback Offset Y", 0.0, -0.2, 0.2, "Per echo, frame heights (+ = up)"));
        page->addChild(*defDouble(d, gT, "fbHue", "Feedback Hue Shift", 0.0, -0.5, 0.5, "Hue turns per echo (psychedelic rainbow)"));
        page->addChild(*defDouble(d, gT, "keyThresh", "Key Threshold", 0.6, 0, 1, "Luma Key Trail: echoes brighter than this persist"));
        page->addChild(*defDouble(d, gT, "keySoft", "Key Softness", 0.1, 0, 0.5));
        page->addChild(*defDouble(d, gT, "chromaShift", "Chroma Shift", 0.005, -0.05, 0.05,
                                  "Chroma Delay: horizontal chroma offset (frame heights), VHS-style"));
        {
            OFX::PushButtonParamDescriptor* b = d.definePushButtonParam("clearCache");
            b->setLabels("Clear Frame Cache", "Clear Frame Cache", "Clear Frame Cache");
            b->setHint("Forget cached frames (e.g. after editing the clips under the transition)");
            b->setParent(*gT);
            page->addChild(*b);
        }
    }

    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new AnalogSEGPlugin(h); }
};

}  // namespace

void OFX::Plugin::getPluginIDs(PluginFactoryArray& ids)
{
    static AnalogSEGFactory factory;
    ids.push_back(&factory);
}
