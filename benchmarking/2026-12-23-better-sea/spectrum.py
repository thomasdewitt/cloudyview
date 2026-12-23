"""The sea's wave spectrum: the one asked for (tools/ocean_waves.py) and the one
the shipped tile has.

    uv run --extra dev python benchmarking/2026-12-23-better-sea/spectrum.py OUT.png

Left, the variance of height per wavenumber, S(k). Right, the slope variance per
unit of ln k, k^3 S(k), which is what the light sees. The tile's come from the
Fourier transform of its finest level's slopes, summed over direction in bands
of k: the short layer's from its 102.4 m patch, the long one's from its
1638.4 m.
"""

import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

import ocean_waves as waves
from cloudyview.soar import surfaces

INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
SHORT, LONG = "#257de0", "#f47230"


def asked(k):
    """S(k) of the wind's waves and of the swell (m^3)."""
    wind = waves.wind_sea(k)[0]
    k0 = 2 * np.pi / waves.SWELL_LENGTH_M
    turn = np.linspace(0, 2 * np.pi, 721)[:-1]

    def bump(k):
        along, across = k[:, None] * np.cos(turn), k[:, None] * np.sin(turn)
        return k * 2 * np.pi * np.exp(
            -0.5 * ((np.abs(along) - k0) / (0.30 * k0)) ** 2
            - 0.5 * (across / (0.40 * k0)) ** 2).mean(1)
    fine = np.linspace(1e-4, 8 * k0, 4000)
    whole = np.sum(bump(fine)) * (fine[1] - fine[0])
    return wind, bump(k) * (waves.SWELL_HEIGHT_M / 4) ** 2 / whole


def tile_layers():
    """k, S(k) of the shipped tile's two layers."""
    folder = surfaces.SURFACE_DIRS["ocean"]
    meta = json.loads((folder / "meta.json").read_text())
    n, dx = meta["n"], meta["dx_m"]
    raw = surfaces.decode_surface_level(
        gzip.decompress((folder / meta["files"][0]).read_bytes()), n, meta)
    slopes = np.frombuffer(raw, np.float16).reshape(n, n, 4).astype(np.float64)
    for i, cell in enumerate((dx, waves.LONG_RATIO * dx)):
        f = 2 * np.pi * np.fft.fftfreq(n, cell)
        k = np.hypot(*np.meshgrid(f, f)).ravel()
        power = sum(np.abs(np.fft.fft2(slopes[..., 2 * i + j])) ** 2
                    for j in (0, 1)).ravel() / n ** 4
        first = 2 * np.pi / (n * cell)
        edges = first * np.concatenate(
            [np.arange(0.5, 8), np.geomspace(8.5, n / 2, 40)])
        band = np.digitize(k, edges)
        total = np.bincount(band, power, len(edges) + 1)[1:-1]
        middle = np.sqrt(edges[1:] * edges[:-1])
        yield middle, total / np.diff(edges) / middle ** 2


def main():
    k = np.geomspace(2 * np.pi / 1638.4, 2 * np.pi / 0.2, 1200)
    wind, swell = asked(k)
    short, long = tile_layers()
    split = 2 * np.pi / waves.SPLIT_M

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": QUIET,
                         "axes.linewidth": 0.6, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": QUIET,
                         "ytick.color": QUIET})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), dpi=220,
                             layout="constrained")
    for ax, power in zip(axes, (0, 3)):
        ax.axvline(split, color=QUIET, lw=0.6, ls=(0, (2, 2)))
        ax.plot(k, (wind + swell) * k ** power, color=INK, lw=1.1,
                label="Spectrum asked for")
        ax.plot(k, wind * k ** power, color=INK, lw=0.9, ls=(0, (4, 2)),
                label="Its wind waves alone")
        for (at, s), colour, name in ((long, LONG, "Tile, long layer"),
                                      (short, SHORT, "Tile, short layer")):
            keep = s * at ** 2 > 1e-7
            keep &= (at > split / 1.02) if colour == SHORT else (at < split * 1.02)
            ax.plot(at[keep], s[keep] * at[keep] ** power, "o", ms=3.4,
                    color=colour, mec="white", mew=0.5, label=name)
        ax.set_xscale("log")
        ax.set_xlim(k[0], k[-1])
        ax.set_xlabel("Wavenumber k (rad/m)")
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["right"]].set_visible(False)
        top = ax.secondary_xaxis("top", functions=(
            lambda q: 2 * np.pi / np.maximum(q, 1e-12),) * 2)
        top.set_xlabel("Wavelength (m)")
        top.set_xticks([1000, 100, 10, 1], ["1000", "100", "10", "1"])
        top.minorticks_off()
    left, right = axes
    left.set_yscale("log")
    left.set_ylim(1e-8, 3)
    left.set_ylabel("Height variance, S(k) (m³)")
    left.text(split * 1.12, 0.8, "split, 9 m", color=QUIET, fontsize=7)
    guide = np.array([1.5, 15.0])
    left.plot(guide, 0.03 * guide ** -3.0, color=QUIET, lw=0.8)
    left.text(5.5, 5e-4, "k⁻³", color=QUIET, fontsize=8)
    left.text(0.062, 0.62, "swell", color=QUIET, fontsize=7, ha="center")
    left.text(0.27, 0.11, "wind waves", color=QUIET, fontsize=7, ha="center")
    fig.legend(*left.get_legend_handles_labels(), frameon=False, fontsize=7.5,
               loc="outside lower center", ncols=4, handlelength=2.0)
    right.set_ylim(0, None)
    right.text(0.03, 0.95, "The tile is scaled down to Cox and\n"
               "Munk's slope variance for a slick\nsea at 5 m/s, 0.0158.",
               transform=right.transAxes, va="top", color=QUIET, fontsize=7)
    right.set_ylabel("Slope variance per ln k, k³S(k)")
    fig.savefig(sys.argv[1])
    inside = k < split
    print("swell's share of the height variance",
          np.trapezoid(swell, k) / np.trapezoid(wind + swell, k))
    print("peak of the wind's S(k): %.1f m" % (2 * np.pi / k[np.argmax(wind)]))
    print("slope variance asked for", np.trapezoid(k ** 2 * (wind + swell), k),
          "long", np.trapezoid((k ** 2 * (wind + swell))[inside], k[inside]))


if __name__ == "__main__":
    main()
