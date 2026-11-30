#!/usr/bin/env python3
"""
seg_pattern.py — embed a custom LOGO or GRADIENT MAP into AnalogSEG.dctl

DCTL cannot load images at render time, so this tool bakes the image into a
copy of the DCTL as a __CONSTANT__ table (12-bit values, two per float).

  logo      -> signed distance field (crisp edges at any size).
               Use with the "Logo Grow" / "Logo Zoom" wipe patterns.
  gradient  -> luminance map; dark pixels are revealed first.
               Use with the "Gradient Map" wipe pattern (render one in
               Houdini / Nuke / Krita: noise, radial bursts, text, anything).

Examples
  python3 seg_pattern.py zarza_logo.png --type logo --name ZARZA
  python3 seg_pattern.py burst.exr --type gradient --name Burst --size 160
  python3 seg_pattern.py logo.png --type logo --invert      # light logo on dark bg

Output: AnalogSEG_<name>.dctl next to the template (or --out DIR).
Copy it into Resolve's LUT folder; each logo appears as its own DCTL.

Requires: pip install pillow numpy scipy
"""
import argparse
import math
import os
import re
import sys

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import distance_transform_edt
except ImportError:
    sys.exit("scipy is required:  pip install scipy")

HERE = os.path.dirname(os.path.abspath(__file__))
BEGIN = "// @@CUSTOM_DATA_BEGIN"
END = "// @@CUSTOM_DATA_END"
MAX_FLOATS = 14000   # keep the table < ~56 KB (CUDA constant memory is 64 KB)


def load_mask(path, threshold, invert):
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
    if has_alpha:
        a = np.asarray(im.convert("RGBA"), dtype=np.float32)[..., 3] / 255.0
        if a.min() < 0.99:                       # alpha really used
            m = a > threshold
            return ~m if invert else m
    l = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    m = l < threshold                            # default: dark logo on light bg
    return ~m if invert else m


def fit_size(w, h, size):
    s = size / max(w, h)
    return max(2, round(w * s)), max(2, round(h * s))


def build_logo(path, size, threshold, invert, pad):
    m = load_mask(path, threshold, invert)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        sys.exit("No logo pixels found — try --invert or a different --threshold")
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    pw, ph = int(round(w * pad)), int(round(h * pad))
    p = max(pw, ph, 2)
    m = np.pad(m, p, constant_values=False)
    h, w = m.shape

    tw, th = fit_size(w, h, size)
    while math.ceil(tw * th / 2) > MAX_FLOATS:
        tw, th = int(tw * 0.9), int(th * 0.9)

    # work at 4x target resolution for an accurate field
    hw, hh = tw * 4, th * 4
    hi = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((hw, hh), Image.LANCZOS)) > 127
    din = distance_transform_edt(hi)
    dout = distance_transform_edt(~hi)
    sdf = (dout - din) / hh                       # logo units: texture height = 1
    sdf = sdf.reshape(th, 4, tw, 4).mean(axis=(1, 3))

    rng = float(np.abs(sdf).max()) * 1.001
    vals = np.clip(np.round((sdf / rng * 0.5 + 0.5) * 4095), 0, 4095).astype(np.int64)
    return vals, tw, th, rng, float(sdf.min())


def build_gradient(path, size, invert):
    im = Image.open(path)
    if im.mode in ("I;16", "I", "F"):
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
        im = Image.fromarray((a * 65535).astype(np.uint16))
        g = np.asarray(im, dtype=np.float32) / 65535.0
        w0, h0 = im.size
    else:
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        h0, w0 = g.shape
    tw, th = fit_size(w0, h0, size)
    while math.ceil(tw * th / 2) > MAX_FLOATS:
        tw, th = int(tw * 0.9), int(th * 0.9)
    g = np.asarray(Image.fromarray(g.astype(np.float32), mode="F").resize((tw, th), Image.BILINEAR))
    g = (g - g.min()) / max(g.max() - g.min(), 1e-9)   # use the full range
    if invert:
        g = 1.0 - g
    vals = np.clip(np.round(g * 4095), 0, 4095).astype(np.int64)
    return vals, tw, th


def pack(vals):
    flat = vals.reshape(-1)
    if len(flat) % 2:
        flat = np.append(flat, 0)
    words = flat[0::2] + flat[1::2] * 4096
    lines, row = [], []
    for i, wv in enumerate(words):
        row.append(f"{int(wv)}.0f")
        if len(row) == 12:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row))
    return "\n".join(lines), len(words)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--type", choices=["logo", "gradient"], default="logo")
    ap.add_argument("--name", default=None, help="suffix for the output DCTL (default: image name)")
    ap.add_argument("--size", type=int, default=128, help="longest side of the embedded map (default 128)")
    ap.add_argument("--threshold", type=float, default=0.5, help="logo mask threshold (alpha or luma)")
    ap.add_argument("--invert", action="store_true", help="logo: light-on-dark / gradient: reverse order")
    ap.add_argument("--pad", type=float, default=0.08, help="logo padding around the bounding box")
    ap.add_argument("--template", default=os.path.join(HERE, "AnalogSEG.dctl"))
    ap.add_argument("--out", default=None, help="output directory")
    a = ap.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.image))[0]
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)

    if a.type == "logo":
        vals, tw, th, rng, smin = build_logo(a.image, a.size, a.threshold, a.invert, a.pad)
        kind = 1
    else:
        vals, tw, th = build_gradient(a.image, a.size, a.invert)
        rng, smin, kind = 1.0, 0.0, 2

    body, nwords = pack(vals)
    block = (
        f"{BEGIN}  (generated by seg_pattern.py from {os.path.basename(a.image)})\n"
        f"#define CUST_KIND {kind}\n"
        f"#define CUST_W {tw}\n"
        f"#define CUST_H {th}\n"
        f"#define CUST_RANGE {rng:.6f}f\n"
        f"#define CUST_MIN {smin:.6f}f\n"
        f"__CONSTANT__ float CUST_DATA[{nwords}] = {{\n{body}\n}};\n"
        f"{END}"
    )

    src = open(a.template, encoding="utf-8").read()
    i, j = src.find(BEGIN), src.find(END)
    if i < 0 or j < 0:
        sys.exit("Template is missing the @@CUSTOM_DATA markers")
    j = src.find("\n", j)
    out = src[:i] + block + src[j:]

    out_dir = a.out or os.path.dirname(os.path.abspath(a.template))
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"AnalogSEG_{name}.dctl")
    open(dst, "w", encoding="utf-8").write(out)

    # preview of what got embedded
    prev = (vals.astype(np.float32) / 4095.0 * 255).astype(np.uint8)
    Image.fromarray(prev).resize((tw * 4, th * 4), Image.NEAREST).save(
        os.path.join(out_dir, f"AnalogSEG_{name}_map.png"))
    print(f"{dst}\n  {a.type} {tw}x{th}, {nwords} floats ({nwords * 4 / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
