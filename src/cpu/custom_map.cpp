#include "custom_map.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_GIF
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "stb_image.h"

#define TINYEXR_IMPLEMENTATION
#define TINYEXR_USE_MINIZ 1
#define TINYEXR_USE_THREAD 0
#include "miniz.h"
#include "tinyexr.h"

namespace {

std::atomic<uint64_t> gNextId{1};

bool endsWithCI(const std::string& s, const char* suf)
{
    const size_t n = std::strlen(suf);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if (std::tolower((unsigned char)s[s.size() - n + i]) != suf[i]) return false;
    return true;
}

// Resample a single-channel image: box filter when shrinking, bilinear when enlarging.
std::vector<float> resample(const std::vector<float>& src, int sw, int sh, int dw, int dh)
{
    std::vector<float> dst((size_t)dw * dh);
    const float sx = (float)sw / dw, sy = (float)sh / dh;
    auto at = [&](int x, int y) {
        x = std::min(std::max(x, 0), sw - 1); y = std::min(std::max(y, 0), sh - 1);
        return src[(size_t)y * sw + x];
    };
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            float v;
            if (sx > 1.0f || sy > 1.0f) {   // area average over the footprint
                const float x0 = x * sx, x1 = (x + 1) * sx, y0 = y * sy, y1 = (y + 1) * sy;
                double acc = 0, wsum = 0;
                for (int j = (int)std::floor(y0); j < (int)std::ceil(y1); ++j) {
                    const float wy = std::min(y1, j + 1.0f) - std::max(y0, (float)j);
                    for (int i = (int)std::floor(x0); i < (int)std::ceil(x1); ++i) {
                        const float wx = std::min(x1, i + 1.0f) - std::max(x0, (float)i);
                        acc += (double)wx * wy * at(i, j);
                        wsum += (double)wx * wy;
                    }
                }
                v = (float)(acc / std::max(wsum, 1e-12));
            } else {
                const float fx = (x + 0.5f) * sx - 0.5f, fy = (y + 0.5f) * sy - 0.5f;
                const int ix = (int)std::floor(fx), iy = (int)std::floor(fy);
                const float ax = fx - ix, ay = fy - iy;
                const float a = at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * ax;
                const float b = at(ix, iy + 1) + (at(ix + 1, iy + 1) - at(ix, iy + 1)) * ax;
                v = a + (b - a) * ay;
            }
            dst[(size_t)y * dw + x] = v;
        }
    return dst;
}

// 1D squared distance transform (Felzenszwalb & Huttenlocher).
void dt1d(const float* f, float* d, int n, int* v, float* z)
{
    const float INF = std::numeric_limits<float>::infinity();
    int k = 0;
    v[0] = 0; z[0] = -INF; z[1] = INF;
    for (int q = 1; q < n; ++q) {
        if (f[q] == INF) continue;
        if (f[v[k]] == INF) { v[k] = q; continue; }
        float s;
        for (;;) {
            s = ((f[q] + (float)q * q) - (f[v[k]] + (float)v[k] * v[k])) / (2.0f * q - 2.0f * v[k]);
            if (s <= z[k] && k > 0) { --k; continue; }
            break;
        }
        if (s <= z[k]) { v[k] = q; continue; }   // k == 0 and parabola dominates
        ++k; v[k] = q; z[k] = s; z[k + 1] = INF;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        const float dq = (float)(q - v[k]);
        d[q] = f[v[k]] == INF ? INF : dq * dq + f[v[k]];
    }
}

// Euclidean distance from each `true` pixel to the nearest `false` pixel (scipy's distance_transform_edt).
std::vector<float> edt(const std::vector<uint8_t>& m, int w, int h)
{
    const float INF = std::numeric_limits<float>::infinity();
    std::vector<float> g((size_t)w * h);
    for (size_t i = 0; i < g.size(); ++i) g[i] = m[i] ? INF : 0.0f;
    const int n = std::max(w, h);
    std::vector<float> f(n), d(n), z(n + 1);
    std::vector<int> v(n);
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) f[y] = g[(size_t)y * w + x];
        dt1d(f.data(), d.data(), h, v.data(), z.data());
        for (int y = 0; y < h; ++y) g[(size_t)y * w + x] = d[y];
    }
    for (int y = 0; y < h; ++y) {
        dt1d(&g[(size_t)y * w], d.data(), w, v.data(), z.data());
        for (int x = 0; x < w; ++x) g[(size_t)y * w + x] = std::sqrt(d[x]);
    }
    return g;
}

void fitSize(int w, int h, int size, int& tw, int& th)
{
    const double s = (double)size / std::max(w, h);
    tw = std::max(2, (int)std::lround(w * s));
    th = std::max(2, (int)std::lround(h * s));
}

}  // namespace

bool loadImageFile(const std::string& path, LoadedImage& out, std::string* err)
{
    out = LoadedImage();
    if (endsWithCI(path, ".exr")) {
        float* px = nullptr;
        const char* e = nullptr;
        if (LoadEXR(&px, &out.w, &out.h, path.c_str(), &e) != TINYEXR_SUCCESS) {
            if (err) *err = e ? e : "EXR load failed";
            if (e) FreeEXRErrorMessage(e);
            return false;
        }
        out.rgba.assign(px, px + (size_t)out.w * out.h * 4);
        std::free(px);
    } else {
        int n = 0;
        float* px = nullptr;
        if (stbi_is_hdr(path.c_str())) {
            px = stbi_loadf(path.c_str(), &out.w, &out.h, &n, 4);
        } else {
            // 16-bit aware: load as 16 bit and normalise (8-bit files are scaled up by stb).
            stbi_us* p16 = stbi_load_16(path.c_str(), &out.w, &out.h, &n, 4);
            if (p16) {
                px = (float*)std::malloc(sizeof(float) * (size_t)out.w * out.h * 4);
                for (size_t i = 0; i < (size_t)out.w * out.h * 4; ++i) px[i] = p16[i] / 65535.0f;
                stbi_image_free(p16);
            }
        }
        if (!px) {
            if (err) *err = stbi_failure_reason() ? stbi_failure_reason() : "load failed";
            return false;
        }
        out.rgba.assign(px, px + (size_t)out.w * out.h * 4);
        std::free(px);
        if (n != 2 && n != 4) {   // no alpha channel in the file
            out.hasAlpha = false;
            return true;
        }
    }
    float amin = 1.0f;
    for (size_t i = 3; i < out.rgba.size(); i += 4) amin = std::min(amin, out.rgba[i]);
    out.hasAlpha = amin < 0.99f;   // alpha really used
    return true;
}

std::shared_ptr<const CustomMap> buildLogoMap(const LoadedImage& im, const CustomMapOptions& o, std::string* err)
{
    // Mask: alpha if used, else luma < threshold (dark logo on light bg); Invert flips it.
    const int W = im.w, H = im.h;
    std::vector<uint8_t> m((size_t)W * H);
    for (size_t i = 0; i < m.size(); ++i) {
        const float* p = &im.rgba[i * 4];
        bool v;
        if (im.hasAlpha) v = p[3] > o.threshold;
        else v = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) < o.threshold;
        m[i] = (v != o.invert) ? 1 : 0;
    }
    int x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (m[(size_t)y * W + x]) { x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
    if (x1 < 0) {
        if (err) *err = "no logo pixels found (try Invert or another Threshold)";
        return nullptr;
    }
    const int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
    const int p = std::max({(int)std::lround(cw * o.pad), (int)std::lround(ch * o.pad), 2});
    const int pw = cw + 2 * p, ph = ch + 2 * p;
    std::vector<float> mf((size_t)pw * ph, 0.0f);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) mf[(size_t)(y + p) * pw + x + p] = m[(size_t)(y + y0) * W + x + x0];

    int tw, th;
    fitSize(pw, ph, std::max(8, o.size), tw, th);
    const int hw = tw * 4, hh = th * 4;   // EDT at 4x the target resolution
    const std::vector<float> hiF = resample(mf, pw, ph, hw, hh);
    std::vector<uint8_t> hi(hiF.size()), lo(hiF.size());
    for (size_t i = 0; i < hi.size(); ++i) { hi[i] = hiF[i] > 0.5f; lo[i] = !hi[i]; }
    const std::vector<float> din = edt(hi, hw, hh), dout = edt(lo, hw, hh);

    auto map = std::make_shared<CustomMap>();
    map->kind = CUST_LOGO;
    map->w = tw; map->h = th;
    map->data.resize((size_t)tw * th);
    float amax = 0.0f, mn = std::numeric_limits<float>::max();
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x) {
            double acc = 0;
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) {
                    const size_t k = (size_t)(y * 4 + j) * hw + x * 4 + i;
                    acc += (dout[k] - din[k]) / hh;   // logo units: texture height = 1
                }
            const float s = (float)(acc / 16.0);
            map->data[(size_t)y * tw + x] = s;
            amax = std::max(amax, std::fabs(s));
            mn = std::min(mn, s);
        }
    map->range = amax * 1.001f;
    map->minv = mn;
    for (float& v : map->data) v = v / map->range * 0.5f + 0.5f;
    map->id = gNextId++;
    return map;
}

std::shared_ptr<const CustomMap> buildGradientMap(const LoadedImage& im, const CustomMapOptions& o, std::string*)
{
    std::vector<float> l((size_t)im.w * im.h);
    for (size_t i = 0; i < l.size(); ++i) {
        const float* p = &im.rgba[i * 4];
        l[i] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    }
    int tw, th;
    fitSize(im.w, im.h, std::max(8, o.size), tw, th);
    auto map = std::make_shared<CustomMap>();
    map->kind = CUST_GRAD;
    map->w = tw; map->h = th;
    map->data = resample(l, im.w, im.h, tw, th);
    const auto mm = std::minmax_element(map->data.begin(), map->data.end());
    const float lo = *mm.first, span = std::max(*mm.second - lo, 1e-9f);
    for (float& v : map->data) {
        v = (v - lo) / span;   // use the full range
        if (o.invert) v = 1.0f - v;
    }
    map->id = gNextId++;
    return map;
}

std::string normalizeMapPath(const std::string& raw)
{
    std::string p = raw;
    auto trim = [&] {
        const char* ws = " \t\r\n";
        const size_t a = p.find_first_not_of(ws);
        p = a == std::string::npos ? std::string() : p.substr(a, p.find_last_not_of(ws) - a + 1);
    };
    trim();
    if (p.size() >= 2 && (p[0] == '"' || p[0] == '\'') && p.back() == p[0]) { p = p.substr(1, p.size() - 2); trim(); }
    if (p.compare(0, 7, "file://") == 0) {
        p = p.substr(7);
        std::string d;   // percent-decode
        for (size_t i = 0; i < p.size(); ++i) {
            if (p[i] == '%' && i + 2 < p.size() && std::isxdigit((unsigned char)p[i + 1]) && std::isxdigit((unsigned char)p[i + 2])) {
                d += (char)std::stoi(p.substr(i + 1, 2), nullptr, 16);
                i += 2;
            } else {
                d += p[i];
            }
        }
        p = d;
    }
    const char* home = std::getenv("HOME");
    if (home) {
        if (p == "~" || p.compare(0, 2, "~/") == 0) p = home + p.substr(1);
        else if (p.compare(0, 5, "$HOME") == 0) p = home + p.substr(5);
        else if (p.compare(0, 7, "${HOME}") == 0) p = home + p.substr(7);
    }
    return p;
}

std::shared_ptr<const CustomMap> getCustomMap(const std::string& rawPath, const CustomMapOptions& o, std::string* err)
{
    const std::string path = normalizeMapPath(rawPath);
    struct stat st;
    if (path.empty() || stat(path.c_str(), &st) != 0) {
        if (err) *err = path.empty() ? "no file" : "file not found";
        return nullptr;
    }
    char opt[160];
#ifdef __APPLE__
    const struct timespec mt = st.st_mtimespec;
#else
    const struct timespec mt = st.st_mtim;
#endif
    std::snprintf(opt, sizeof opt, "|%ld.%09ld|%lld|%d|%d|%.4f|%d|%.4f", (long)mt.tv_sec, (long)mt.tv_nsec,
                  (long long)st.st_size, o.kind, o.size, o.threshold, (int)o.invert, o.pad);
    const std::string key = path + opt;

    static std::mutex mtx;
    static std::list<std::pair<std::string, std::shared_ptr<const CustomMap>>> lru;   // front = most recent
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (auto it = lru.begin(); it != lru.end(); ++it)
            if (it->first == key) { lru.splice(lru.begin(), lru, it); return lru.front().second; }
    }
    LoadedImage im;
    if (!loadImageFile(path, im, err)) return nullptr;
    auto map = o.kind == CUST_LOGO ? buildLogoMap(im, o, err) : buildGradientMap(im, o, err);
    if (!map) return nullptr;
    std::lock_guard<std::mutex> lk(mtx);
    lru.emplace_front(key, map);
    while (lru.size() > 8) lru.pop_back();
    return map;
}
