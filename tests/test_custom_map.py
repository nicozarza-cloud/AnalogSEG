#!/usr/bin/env python3
"""Compare the C++ custom-map builder (dump_custom) with reference/seg_pattern.py.
usage: test_custom_map.py <dump_custom> <work_dir>"""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
import seg_pattern as sp

tool, work = sys.argv[1], sys.argv[2]
os.makedirs(work, exist_ok=True)
fails = 0

def run(img, kind, size, thr, inv):
    out = os.path.join(work, "dump.txt")
    subprocess.run([tool, img, kind, str(size), str(thr), str(int(inv)), out], check=True)
    with open(out) as f:
        k, w, h, rng, mn = f.readline().split()
        d = np.loadtxt(f, dtype=np.float64)
    return int(w), int(h), float(rng), float(mn), d.reshape(int(h), int(w))

# --- synthetic logo: dark ring + bar + triangle on white (no alpha), and an RGBA version
im = Image.new("RGB", (900, 600), "white")
dr = ImageDraw.Draw(im)
dr.ellipse((80, 80, 480, 480), fill="black"); dr.ellipse((180, 180, 380, 380), fill="white")
dr.rectangle((520, 120, 600, 520), fill="black"); dr.polygon([(650, 520), (850, 520), (750, 140)], fill="black")
logo = os.path.join(work, "logo.png"); im.save(logo)
rgba = Image.new("RGBA", im.size, (0, 0, 0, 0)); rgba.putalpha(Image.eval(im.convert("L"), lambda v: 255 - v))
logoa = os.path.join(work, "logo_rgba.png"); rgba.save(logoa)

for name, path in (("logo luma", logo), ("logo alpha", logoa)):
    vals, tw, th, rng, smin = sp.build_logo(path, 128, 0.5, False, 0.08)
    ref = (vals.astype(np.float64) / 4095.0 * 2 - 1) * rng            # logo units
    w, h, crng, cmin, d = run(path, "logo", 128, 0.5, False)
    got = (d * 2 - 1) * crng
    if (w, h) != (tw, th):
        print(f"FAIL {name}: size {w}x{h} vs {tw}x{th}"); fails += 1; continue
    err = np.abs(got - ref)
    px = 1.0 / th                                                       # one map texel in logo units
    inside_ok = np.mean((got < 0) == (ref < 0))
    ok = err.mean() < 0.25 * px and err.max() < 1.5 * px and inside_ok > 0.995 and abs(crng - rng) / rng < 0.02
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {w}x{h} mean {err.mean()/px:.3f} max {err.max()/px:.3f} texels, "
          f"sign agree {inside_ok*100:.2f}%, range {crng:.4f} vs {rng:.4f}")
    fails += not ok

# --- gradient: 16-bit radial ramp
yy, xx = np.mgrid[0:400, 0:640]
g = np.hypot(xx - 320, yy - 200) / 380.0
grad = os.path.join(work, "grad16.png")
Image.fromarray((np.clip(g, 0, 1) * 65535).astype(np.uint16)).save(grad)
for inv in (False, True):
    vals, tw, th = sp.build_gradient(grad, 160, inv)
    ref = vals / 4095.0
    w, h, _, _, got = run(grad, "gradient", 160, 0.5, inv)
    err = np.abs(got - ref) if (w, h) == (tw, th) else np.array([1.0])
    ok = err.max() < 0.01
    print(f"{'ok  ' if ok else 'FAIL'} gradient invert={inv}: {w}x{h} max err {err.max():.4f}")
    fails += not ok

print("all pass" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
