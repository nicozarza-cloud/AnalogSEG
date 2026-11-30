// AnalogSEG — custom wipe maps loaded from image files (Phase 4).
//
// Logo     -> signed distance field (same algorithm as reference/seg_pattern.py:
//             mask from alpha, or luma if no alpha; crop + pad; EDT at 4x the
//             target size, then 4x4 box downsample).
// Gradient -> luma normalised to the full [0,1] range.
// Values are stored as floats in [0,1], row 0 = top, ready for seg_math.h
// (custKind / custW / custH / custRange / custMin).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "seg_params.h"

struct CustomMap {
    int kind = CUST_NONE;   // CUST_LOGO / CUST_GRAD
    int w = 0, h = 0;
    float range = 1.0f;     // logo: stored [0,1] maps to [-range, +range]
    float minv = 0.0f;      // logo: most negative distance
    std::vector<float> data;
    uint64_t id = 0;        // unique per built map (cache keys downstream)

    void apply(SegParams& P) const { P.custKind = kind; P.custW = w; P.custH = h; P.custRange = range; P.custMin = minv; }
};

struct CustomMapOptions {
    int kind = CUST_LOGO;
    int size = 512;          // longest side of the stored map
    float threshold = 0.5f;  // logo mask threshold (alpha or luma)
    bool invert = false;     // logo: light-on-dark; gradient: reverse order
    float pad = 0.08f;       // logo padding around the bounding box
};

// Loaded image, RGBA float top-down. hasAlpha: alpha channel present and actually used.
struct LoadedImage { int w = 0, h = 0; bool hasAlpha = false; std::vector<float> rgba; };
bool loadImageFile(const std::string& path, LoadedImage& out, std::string* err = nullptr);

// Builders (no caching). Return null with *err set on failure.
std::shared_ptr<const CustomMap> buildLogoMap(const LoadedImage& im, const CustomMapOptions& o, std::string* err = nullptr);
std::shared_ptr<const CustomMap> buildGradientMap(const LoadedImage& im, const CustomMapOptions& o,
                                                  std::string* err = nullptr);

// Clean up a user-typed / pasted path: trims spaces and quotes, decodes file:// URLs
// (drag & drop), expands ~ and $HOME.
std::string normalizeMapPath(const std::string& raw);

// Cached load (path goes through normalizeMapPath): keyed by path + mtime + size + options. Process-wide, thread-safe.
std::shared_ptr<const CustomMap> getCustomMap(const std::string& path, const CustomMapOptions& o,
                                              std::string* err = nullptr);
