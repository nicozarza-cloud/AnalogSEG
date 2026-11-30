#!/usr/bin/env python3
"""Build the DCTL harness (plain, logo, gradient) and render golden frames.

Usage: make_golden.py <out_dir>    (run with the project .venv python: needs numpy/scipy/pillow)

Writes <out_dir>/<case>_p<NNN>.ppm, plus cust_logo.txt / cust_grad.txt with the
decoded custom map so the C++ core test feeds the exact same data.
"""
import os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "reference")
HARN = os.path.join(REF, "dctl_harness")
PROGRESS = [0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def build(work, dctl, exe):
    run([sys.executable, os.path.join(HARN, "conv.py"), dctl, os.path.join(work, "gen.c")])
    run(["gcc", "-O2", "-w", f"-I{work}", f"-I{HERE}", "-o", os.path.join(work, exe),
         os.path.join(HERE, "golden", "harness_main.c"), "-lm"])


def dump_custom(dctl, out_txt):
    src = open(dctl).read()
    g = lambda n: re.search(rf"#define {n} ([-\d.]+)f?", src).group(1)
    kind, w, h, rng, smin = int(g("CUST_KIND")), int(g("CUST_W")), int(g("CUST_H")), float(g("CUST_RANGE")), float(g("CUST_MIN"))
    body = re.search(r"CUST_DATA\[\d*\] = \{(.*?)\};", src, re.S).group(1)
    words = [int(float(x)) for x in re.findall(r"[\d.]+", body)]
    vals = []
    for wv in words:
        vals += [wv & 4095, wv >> 12]
    vals = vals[: w * h]
    with open(out_txt, "w") as f:
        f.write(f"{kind} {w} {h} {rng:.6f} {smin:.6f}\n")
        f.write(" ".join(f"{v / 4095.0:.8f}" for v in vals) + "\n")


def main():
    out = os.path.abspath(sys.argv[1])
    work = os.path.join(out, "_work")
    os.makedirs(work, exist_ok=True)
    shutil.copy(os.path.join(HARN, "stub.h"), work)

    dctl = os.path.join(REF, "AnalogSEG.dctl")
    build(work, dctl, "t")
    seg = os.path.join(REF, "seg_pattern.py")
    run([sys.executable, seg, os.path.join(HARN, "logo.png"), "--type", "logo", "--name", "logo", "--template", dctl, "--out", work],
        stdout=subprocess.DEVNULL)
    run([sys.executable, seg, os.path.join(HARN, "grad.png"), "--type", "gradient", "--name", "grad", "--template", dctl, "--out", work],
        stdout=subprocess.DEVNULL)
    build(work, os.path.join(work, "AnalogSEG_logo.dctl"), "tl")
    build(work, os.path.join(work, "AnalogSEG_grad.dctl"), "tg")
    dump_custom(os.path.join(work, "AnalogSEG_logo.dctl"), os.path.join(out, "cust_logo.txt"))
    dump_custom(os.path.join(work, "AnalogSEG_grad.dctl"), os.path.join(out, "cust_grad.txt"))

    n = 0
    for line in open(os.path.join(HERE, "cases.txt")):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, exe, args = line.split("|")
        for p in PROGRESS:
            img = subprocess.run([os.path.join(work, exe)] + args.split() + [f"p={p}"], check=True, capture_output=True).stdout
            open(os.path.join(out, f"{name}_p{int(round(p * 100)):03d}.ppm"), "wb").write(img)
            n += 1
    print(f"{n} golden frames in {out}")


if __name__ == "__main__":
    main()
