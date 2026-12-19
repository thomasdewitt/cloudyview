#!/usr/bin/env python
"""The tables of thin_cloud.py's npz files.

    python benchmarking/2026-12-18-glimpse-thin-cloud/thin_tables.py \\
        DIR/*.npz [--own before|after] [--turned 2] [--scale S]

By slant optical depth: how much of what is behind comes through (glimpse,
the tracer within SHOWN's angles, and the depth factor the tracer's
share amounts to), then the cloud's own light, glimpse over the tracer, by
angle from the sun. The tracer's own light is everything its paths bring
after a turn of more than --turned degrees.

The two brightnesses are put on one scale by the view's thick cloud (deeper
than --thick): glimpse's unit is its own. --scale gives that factor instead,
so that several views, or a view before and after a change, share one.

With thin_change.py's parts in the files, a last table gives the share of
the beam's terms (without powder) that would make glimpse's own light the
tracer's: what THIN_BEAM is chosen from.
"""

import argparse
from pathlib import Path

import numpy as np

LUM = np.array((0.2126, 0.7152, 0.0722))
DEPTHS = (0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 5.0, 10.0, 20.0, 1e9)
ANGLES = (2, 5, 10, 25, 45, 75, 105, 135, 180)
# Turned by less than (degrees): one 1080p pixel (thin_cloud.py), three, ...
SHOWN = (0.071, 0.213, 0.5, 1.0, 2.0, 4.0, 8.0)
UNSCATTERED, ONCE, MORE, MISSED, TURNED = range(5)


def load(path, turned, own="own"):
    z = np.load(path)
    o = {"name": Path(path).stem}
    o["tau"] = -np.log(np.maximum(z["T"], 1e-9))
    # The march ends at a transmittance of 0.002; deeper than 4 the depth is
    # the coarse pass's over the whole ray.
    o["tau"] = np.where(o["tau"] > 4.0,
                        np.maximum(z["tau_total"], o["tau"]), o["tau"])
    o["T_high"] = z["T_high"]
    o["T"], o["angle"] = z["T"], z["angle"]
    crossed = -np.log(np.maximum(z["T"], 1e-9))
    tau_ice = -np.log(np.maximum(z["ice_T"], 1e-9))
    o["ice"] = np.where(crossed > 1e-3,
                        tau_ice / np.maximum(crossed, 1e-3), 0.0)
    o["tau_sun"] = z["tau_sun"]
    wall = float((z["cloud_sun"] @ LUM) / np.pi)
    o["g_own"] = z[own] @ LUM / wall
    if "beam" in z:
        o["beam"], o["fills"] = z["beam"] @ LUM / wall, z["fills"] @ LUM / wall
    if "classes" not in z:
        return o
    edges = z["edges"]
    first = TURNED + int(np.searchsorted(edges, turned, side="right"))
    if not np.any(np.isclose(edges, turned)):
        raise SystemExit(f"--turned is one of {list(edges)}")
    through = z["through"]
    o["t_unscattered"] = through[..., UNSCATTERED]
    for e in SHOWN:
        k = TURNED + int(np.searchsorted(edges, e, side="right"))
        o[f"t_{e:g}"] = (through[..., UNSCATTERED]
                           + through[..., TURNED:k].sum(axis=-1))
    c = z["classes"]
    unit = z["sun_irradiance"] * z["air_to_sun"] / np.pi * z["air_to_cam"]
    light = c[..., ONCE, :] + c[..., MORE, :] + c[..., first:, :].sum(axis=-2)
    o["t_own"] = (light / unit) @ LUM
    o["t_once"] = (c[..., ONCE, :] / unit) @ LUM
    o["t_sky"] = (c[..., first:, :].sum(axis=-2) / unit) @ LUM
    o["behind"] = (c[..., MISSED, :] + c[..., TURNED:first, :].sum(axis=-2)
                   ) @ LUM
    return o


def groups(o, phase):
    ok = o["angle"] > ANGLES[0]
    return ok & ((o["ice"] > 0.8) if phase == "ice" else
                 (o["ice"] < 0.2) if phase == "liquid" else ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--turned", type=float, default=2.0)
    ap.add_argument("--thick", type=float, default=10.0)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--own", default="own",
                    choices=("own", "before", "after"))
    args = ap.parse_args()
    data = [load(f, args.turned, args.own) for f in args.files]
    for phase in ("liquid", "ice"):
        def cat(key):
            return np.concatenate([o[key][groups(o, phase)] for o in data])
        tau = cat("tau")
        if (tau > 0.1).sum() < 200:
            continue
        print(f"\n== {phase}: {(tau > 0.05).sum()} cloud pixels")
        T, g, t, angle = cat("T"), cat("g_own"), cat("t_own"), cat("angle")
        print("  what comes through, by depth: glimpse, unscattered in the "
              "tracer, turned < " + ", ".join(f"{e:g}" for e in SHOWN)
              + " deg, and 1 - f with "
              "exp(-(1 - f) depth) = the 2 deg share")
        for a, b in zip(DEPTHS[:-1], DEPTHS[1:]):
            m = (tau >= a) & (tau < b)
            if m.sum() < 50:
                continue
            v = [cat("T_high")[m].mean()] + [cat(k)[m].mean() for k in (
                "t_unscattered", *(f"t_{e:g}" for e in SHOWN))]
            x = (-np.log(v[2 + SHOWN.index(2.0)]) / tau[m].mean()
                 if a < 10 else float("nan"))
            print(f"    {a:5.2f}-{min(b, 999):6.2f} {m.sum():7d}  "
                  + " ".join(f"{q:.3f}" for q in v) + f"   {x:.2f}")
        thick = tau > args.thick
        s = args.scale
        if s is None:
            s = float(t[thick].sum() / g[thick].sum())
        print(f"  scale (tracer over glimpse on cloud deeper than "
              f"{args.thick:.0f}): {s:.3f}, {thick.sum()} pixels")
        print("  the cloud's own light, glimpse (scaled) over the tracer, by "
              "angle from the sun; then both per unit of 1 - exp(-depth)")
        print("    depth        " + " ".join(
            f"{a:4d}-{b:<4d}" for a, b in zip(ANGLES[:-1], ANGLES[1:]))
            + "   all    glimpse tracer (once, sky)")
        for a, b in zip(DEPTHS[:-1], DEPTHS[1:]):
            m = (tau >= a) & (tau < b)
            if m.sum() < 50:
                continue
            cells = []
            for lo, hi in zip(ANGLES[:-1], ANGLES[1:]):
                k = m & (angle >= lo) & (angle < hi)
                cells.append(s * g[k].sum() / t[k].sum()
                             if k.sum() >= 50 else float("nan"))
            c = (1.0 - T[m]).sum()
            print(f"    {a:5.2f}-{min(b, 999):6.2f} "
                  + " ".join(f"{q:8.2f} " for q in cells)
                  + f" {s * g[m].sum() / t[m].sum():6.2f}   "
                  f"{s * g[m].sum() / c:6.3f} {t[m].sum() / c:6.3f} "
                  f"({cat('t_once')[m].sum() / t[m].sum():.2f}, "
                  f"{cat('t_sky')[m].sum() / t[m].sum():.2f})")
        if "beam" not in data[0]:
            continue
        print("  the beam's share that would match the tracer")
        beam, fills = cat("beam"), cat("fills")
        for a, b in zip(DEPTHS[:9], DEPTHS[1:10]):
            m = (tau >= a) & (tau < b)
            line = []
            for lo, hi in zip(ANGLES[:-1], ANGLES[1:]):
                k = m & (angle >= lo) & (angle < hi)
                line.append((t[k].sum() / s - fills[k].sum())
                            / beam[k].sum() if k.sum() >= 50 else np.nan)
            print(f"    {a:5.2f}-{b:6.2f} "
                  + " ".join(f"{q:8.3f} " for q in line))


if __name__ == "__main__":
    main()
