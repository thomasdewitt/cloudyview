#!/usr/bin/env python
"""The corona comparison as a figure: corona.py's radial profile and the two
pictures. uv run python benchmarking/2026-12-16-witness/corona_figure.py
(run from the repository, after corona.py --out temp/witness-2026-12-16/corona)."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
d = Path("temp/witness-2026-12-16/corona")
n = json.load(open(d / "numbers.json"))
L = np.array([0.2126, 0.7152, 0.0722])
pr = n["profile"]
deg = np.array(pr["deg"]); mid = 0.5 * (deg[1:] + deg[:-1])
lum = {k: np.array(pr[k]).T @ L for k in ("tracer", "witness", "single-exact")}
ok = lum["tracer"] > 0
INK, GRID = "#222222", "#d9d9d9"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#888888", "axes.labelcolor": INK,
                     "xtick.color": "#555555", "ytick.color": "#555555"})
fig = plt.figure(figsize=(8.0, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.38, wspace=0.28)
a = fig.add_subplot(gs[0, 0])
a.plot(mid[ok], lum["tracer"][ok], color=INK, lw=2, label="path tracer")
a.plot(mid[ok], lum["witness"][ok], color=BLUE, lw=2, label="witness")
a.plot(mid[ok], lum["single-exact"][ok], color=ORANGE, lw=2, ls=(0, (4, 2)), label="exact single scattering + even")
a.set_yscale("log"); a.set_xlim(0, 15)
a.set_xlabel("angle from the sun's centre (deg)"); a.set_ylabel("radiance / sun's irradiance (sr$^{-1}$)")
a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
for s in ("top", "right"): a.spines[s].set_visible(False)
a.legend(frameon=False, loc="upper right")
a.set_title("Luminance, mean over each 0.1° ring", fontsize=8, color=INK, loc="left")
b = fig.add_subplot(gs[0, 1])
b.axhline(1, color="#999999", lw=1)
b.plot(mid[ok], (lum["witness"] / np.where(ok, lum["tracer"], 1))[ok], color=BLUE, lw=2)
b.plot(mid[ok], (lum["single-exact"] / np.where(ok, lum["tracer"], 1))[ok], color=ORANGE, lw=2, ls=(0, (4, 2)))
b.text(9.0, 0.76, "witness", color=INK, fontsize=8, ha="center")
b.text(9.0, 0.36, "exact single + even", color=INK, fontsize=8, ha="center")
b.set_xlim(0, 15); b.set_ylim(0.3, 1.6)
b.set_xlabel("angle from the sun's centre (deg)"); b.set_ylabel("÷ path tracer")
b.grid(color=GRID, lw=0.6); b.set_axisbelow(True)
for s in ("top", "right"): b.spines[s].set_visible(False)
b.set_title("Ratio to the path tracer", fontsize=8, color=INK, loc="left")
# images: a 30% crop about the sun, the same exposure
t = np.load(d / "tracer.npz")["mean"]; w = np.load(d / "witness.npy").astype(np.float64)
c = slice(256 - 150, 256 + 150)
scale = np.quantile(t[c, c] @ L, 0.97)
def tm(x):
    x = x[c, c] / scale
    return np.clip(x / (1 + x) * 2.0, 0, 1) ** (1 / 2.2)
for i, (img, name) in enumerate(((t, "path tracer, 16384 samples a pixel"), (w, "witness"))):
    ax = fig.add_subplot(gs[1, i]); ax.imshow(tm(img)); ax.set_axis_off()
    ax.set_title(name, fontsize=8, color=INK, loc="left")
fig.suptitle("Looking at the sun through a thin layer of droplets (column τ 0.3–3, sun at 35°)", fontsize=9, color=INK, x=0.06, ha="left")
fig.savefig(d / "corona_profile.png", dpi=170, bbox_inches="tight")
print(d / "corona_profile.png")
