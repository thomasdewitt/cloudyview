#!/usr/bin/env python
"""How well the optical depth to the sun predicts the light in a cloudy cell.

    uv run python benchmarking/2026-11-28-full-monte-carlo/light_vs_tau_sun.py \\
        FLUENCE_DIR CASE OUT.png

FLUENCE_DIR holds tools/behold_fluence.py's grids for CASE (branch
behold-majorants): the scalar flux per cell of 4 voxels from a forward walk
of sun photons, by number of scatterings, the same for the sky, the optical
depth from each cell's centre to the sun, and the cell-mean extinction.
Flux is in units of the sun's irradiance on a plane facing it.

Left: scattered sunlight (one scattering or more) in every cloudy cell
against the optical depth to the sun, with the median and the 10th and 90th
percentiles at each depth. Right: the medians of the unscattered beam, the
scattered sunlight and the skylight. Printed: the share of the variance of
log light that the optical depth accounts for, alone and with a second
variable.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DENSITY = LinearSegmentedColormap.from_list(
    "density", ["#ffffff", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])


def explained(y, *xs, bins=40):
    """The share of the variance of y that its mean in bins of xs accounts
    for (bins of equal count along each x)."""
    idx = np.zeros(y.size, np.int64)
    mult = 1
    for x in xs:
        q = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
        idx += np.searchsorted(q, x) * mult
        mult *= bins
    n = np.bincount(idx, minlength=mult)
    mean = np.bincount(idx, y, minlength=mult) / np.maximum(n, 1)
    return 1.0 - np.mean((y - mean[idx]) ** 2) / np.var(y)


def main():
    src, case, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    bands = np.load(src / f"{case}_flux_bands.npy")
    sky = np.load(src / f"{case}_sky_flux.npy")
    tau = np.load(src / f"{case}_tau_sun.npy")
    sigma = np.load(src / f"{case}_sigma.npy")
    # Cloudy: a cell-mean extinction above a twentieth of the field's 99th
    # percentile.
    cloudy = sigma > 0.05 * np.percentile(sigma[sigma > 0], 99)
    direct, scattered = bands[0][cloudy], bands[1:].sum(axis=0)[cloudy]
    skylight = sky[cloudy]
    t = np.maximum(tau[cloudy], 1e-3)
    height = np.broadcast_to(np.arange(sigma.shape[0], dtype=float)[:, None, None],
                             sigma.shape)[cloudy]
    log_t = np.log10(t)
    print(f"{case}: {cloudy.sum()} cloudy cells")
    for name, q in (("scattered sunlight", scattered), ("unscattered beam", direct),
                    ("skylight", skylight),
                    ("all three", direct + scattered + skylight)):
        y = np.log10(np.maximum(q, 1e-6))
        print(f"  {name:20s} spread {y.std():.2f} dex; share of its variance "
              f"accounted for by tau_sun {explained(y, log_t):.2f}, by tau_sun "
              f"and height {explained(y, log_t, height, bins=24):.2f}")

    edges = np.logspace(-2, np.log10(400), 33)
    mid = np.sqrt(edges[:-1] * edges[1:])
    which = np.clip(np.searchsorted(edges, t) - 1, 0, mid.size - 1)

    def percentiles(q, ps):
        return np.array([np.percentile(q[which == k], ps) if (which == k).sum() > 200
                         else [np.nan] * len(ps) for k in range(mid.size)])
    p_scat = percentiles(scattered, [10, 50, 90])
    p_dir = percentiles(direct, [50])[:, 0]
    p_sky = percentiles(skylight, [50])[:, 0]
    for lo, hi in ((0.01, 1), (1, 10), (10, 30), (30, 100), (100, 1e9)):
        m = (t >= lo) & (t < hi)
        p = np.percentile(scattered[m], [10, 50, 90])
        print(f"  tau_sun {lo:g}-{hi:g}: scattered sunlight median {p[1]:.2f}, "
              f"10th to 90th percentile {p[0]:.2f} to {p[2]:.2f} (x{p[2] / p[0]:.1f})")

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    yb = np.logspace(-2, 1, 90)
    h, _, _ = np.histogram2d(t, np.clip(scattered, yb[0], yb[-1]), bins=[edges, yb])
    a.pcolormesh(edges, yb, np.where(h.T > 0, h.T, np.nan), cmap=DENSITY,
                 norm=LogNorm(1, h.max()), rasterized=True)
    a.plot(mid, p_scat[:, 1], color=INK, lw=1.6)
    a.plot(mid, p_scat[:, 0], color=INK, lw=0.9, ls=(0, (4, 2)))
    a.plot(mid, p_scat[:, 2], color=INK, lw=0.9, ls=(0, (4, 2)))
    a.annotate("median", (mid[8], p_scat[8, 1]), (0.02, 0.35), color=INK,
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    a.annotate("10th and 90th\npercentiles", (mid[10], p_scat[10, 2]), (0.02, 6.2),
               color=INK, va="top",
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    a.set_title("Scattered sunlight in each cloudy cell", loc="left", fontsize=9)
    b.plot(mid, p_scat[:, 1], color=BLUE, lw=2, label="scattered sunlight")
    b.plot(mid, p_dir, color=ORANGE, lw=2, label="unscattered beam")
    b.plot(mid, p_sky, color=AQUA, lw=2, label="skylight")
    b.set_title("Medians of the three parts", loc="left", fontsize=9)
    b.legend(frameon=False, loc="lower left", fontsize=8)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(1e-2, 10)
        ax.set_xlabel("optical depth from the cell to the sun")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    a.set_ylabel("scalar flux / sun's irradiance")
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
