#!/usr/bin/env python
"""How far the march toward the sun goes per point before reading the grid.

    uv run --extra dev python benchmarking/2026-12-16-witness/near_study.py \\
        --demo utah-convection --tracer DIR --out DIR [--crop]

From each point of a view ray the march goes NEAR voxels toward the sun
itself, then reads the optical depth of the rest from a grid
(lightmarch.wgsl lm_tau_sun; render's near_voxels, 16 by default, 0 the grid
alone). Here 16, 8, 4 and 0 against the march all the way from each point
(direct_tau), in air, on one bake (1 km grid, black floor), both views:

  - at --width (1920): each near's time (median of --repeats; the caller
    arranges a quiet GPU), and against the march all the way the share of
    cloud pixels (optical depth over 1) whose luminance is off by more than
    2 % and 5 %, and the sums of the cloud's and all pixels' luminance;
  - at the tracer's width (its tracer_VIEW.npz, from score_air.py with a
    black floor): each one's cloud luminance over the tracer's, and the
    tracer's standard error of that sum;
  - with --crop: the place where near 4 is furthest from near 16, a window
    of --window pixels at --width chosen by the mean of |L4 / L16 - 1| over
    it (pixels without cloud count as 0), cut out at full size from 16, 4
    and all the way (one exposure: the automatic one of near 16's whole
    picture) beside a map of L4 / L16 - 1; and the same window at the
    tracer's width, each against the tracer.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_air as sa                                         # noqa: E402
from cloudyview import image, scattering                       # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.radiance import RadianceImage                  # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker  # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher            # noqa: E402

NEARS = (16.0, 8.0, 4.0, 0.0)
LUM = np.array([0.2126, 0.7152, 0.0722])


def ways():
    """(name, render keywords) for each way the sun is reached."""
    return ([(f"near {n:g}", {"near_voxels": n}) for n in NEARS]
            + [("all the way", {"direct_tau": True})])


def worst_window(score, size):
    """The top-left corner of the size x size window with the largest mean
    of `score`."""
    s = np.pad(np.cumsum(np.cumsum(score, 0), 1), ((1, 0), (1, 0)))
    sums = s[size:, size:] - s[:-size, size:] - s[size:, :-size] + \
        s[:-size, :-size]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(y), int(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tracer", type=Path, required=True,
                    help="score_air.py's directory with tracer_VIEW.npz "
                         "(black floor)")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--view", nargs="*", default=["opening", "under"])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--photons", type=int, default=1 << 26)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--window", type=int, default=240)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    tracers = {n: np.load(args.tracer / f"tracer_{n}.npz") for n in args.view}
    small = {n: sa.view_of(n, spec, sigma, bmin, bmax,
                           tracers[n]["mean"].shape[1]) for n in args.view}
    large = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in args.view}
    sun = spec["sun"]
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    el = np.radians(sun["elevation"])
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice,
        air=Air(haze_dry=sa.DEFAULT_HAZE,
                relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
        margin=None if periodic else bmax[2] / np.tan(el), grid_m=1000.0,
        photons=args.photons, rounds=args.rounds)
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    out = {"demo": args.demo, "width": args.width, "views": {}}
    for name in args.view:
        row = {"time_s": {}, "against_all_the_way": {}, "over_tracer": {}}
        big, little = {}, {}
        for way, kw in ways():
            m.render(large[name], **kw)                   # warm
            runs = [m.render(large[name], **kw) for _ in range(args.repeats)]
            row["time_s"][way] = float(np.median([r.seconds for r in runs]))
            big[way] = runs[-1]
            little[way] = m.render(small[name], **kw)
        ref = big["all the way"]
        cloud = ref.depth > 1.0
        l_ref = ref.radiance.astype(np.float64) @ LUM
        for way, r in big.items():
            lum = r.radiance.astype(np.float64) @ LUM
            rel = np.abs(lum[cloud] / np.maximum(l_ref[cloud], 1e-30) - 1)
            row["against_all_the_way"][way] = {
                "cloud_over_2pc": float(np.mean(rel > 0.02)),
                "cloud_over_5pc": float(np.mean(rel > 0.05)),
                "cloud_sum": float(lum[cloud].sum() / l_ref[cloud].sum()),
                "all_sum": float(lum.sum() / l_ref.sum())}
        t_mean = tracers[name]["mean"].astype(np.float64) @ LUM
        t_se = tracers[name]["luminance_se"].astype(np.float64)
        t_cloud = little["all the way"].depth > 1.0
        se = np.sqrt(np.sum(t_se[t_cloud] ** 2)) / t_mean[t_cloud].sum()
        for way, r in little.items():
            lum = r.radiance.astype(np.float64) @ LUM
            row["over_tracer"][way] = float(lum[t_cloud].sum()
                                            / t_mean[t_cloud].sum())
        row["tracer_se"] = float(se)
        print(f"{args.demo} {name} ({args.width} wide):", flush=True)
        for way, _ in ways():
            a = row["against_all_the_way"][way]
            print(f"  {way:12s} {row['time_s'][way]:7.3f} s; against all the "
                  f"way: cloud px >2% {a['cloud_over_2pc']:.3%}, >5% "
                  f"{a['cloud_over_5pc']:.3%}, cloud sum "
                  f"{a['cloud_sum']:.5f}, all {a['all_sum']:.5f}; cloud / "
                  f"tracer {row['over_tracer'][way]:.4f}", flush=True)
        print(f"  tracer's standard error of its cloud sum {se:.4f}",
              flush=True)
        if args.crop:
            row["crop"] = crop(args, name, big, little, t_mean, t_se)
        out["views"][name] = row
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


def crop(args, name, big, little, t_mean, t_se):
    """The window where near 4 is furthest from near 16 (the docstring)."""
    from PIL import Image
    l16 = big["near 16"].radiance.astype(np.float64) @ LUM
    l4 = big["near 4"].radiance.astype(np.float64) @ LUM
    cloud = big["near 16"].depth > 1.0
    rel = np.where(cloud, l4 / np.maximum(l16, 1e-30) - 1, 0.0)
    w = args.window
    y, x = worst_window(np.abs(rel), w)
    win = (slice(y, y + w), slice(x, x + w))
    c = cloud[win]
    r = np.abs(rel[win][c])
    exposure = image.auto_exposure(RadianceImage(big["near 16"].radiance))
    panels = []
    for way in ("near 16", "near 4", "all the way"):
        pic = image.to_image(RadianceImage(big[way].radiance[win]), exposure)
        panels.append((pic * 255 + 0.5).astype(np.uint8))
    # L4 / L16 - 1 from -5 % (blue) through 0 (grey) to +5 % (red).
    v = np.clip(rel[win] / 0.05, -1, 1)
    grey = np.array([0.85, 0.85, 0.85])
    cold, warm = np.array([0.13, 0.4, 0.75]), np.array([0.8, 0.2, 0.15])
    t = np.abs(v)[..., None]
    diff = np.where(v[..., None] < 0, grey + (cold - grey) * t,
                    grey + (warm - grey) * t)
    diff[~cloud[win]] = 1.0
    panels.append((diff * 255 + 0.5).astype(np.uint8))
    gap = np.full((w, 8, 3), 255, np.uint8)
    strip = np.concatenate(sum(([p, gap] for p in panels), [])[:-1], axis=1)
    path = args.out / f"crop_{name}.png"
    Image.fromarray(strip).save(path)
    # The same window at the tracer's width.
    k = big["near 16"].radiance.shape[1] / t_mean.shape[1]
    ys, xs = int(y / k), int(x / k)
    n = max(int(round(w / k)), 1)
    swin = (slice(ys, ys + n), slice(xs, xs + n))
    s_cloud = little["all the way"].depth[swin] > 1.0
    there = {}
    for way, rr in little.items():
        lum = (rr.radiance.astype(np.float64) @ LUM)[swin]
        there[way] = float(lum[s_cloud].sum() / t_mean[swin][s_cloud].sum())
    se = float(np.sqrt(np.sum(t_se[swin][s_cloud] ** 2))
               / t_mean[swin][s_cloud].sum())
    res = {"window_xy": [x, y], "size": w, "png": str(path),
           "exposure": float(exposure), "cloud_share": float(c.mean()),
           "near4_vs_16_over_2pc": float(np.mean(r > 0.02)),
           "near4_vs_16_over_5pc": float(np.mean(r > 0.05)),
           "near4_vs_16_mean_abs": float(r.mean()),
           "near4_vs_16_max_abs": float(r.max()),
           "near4_vs_16_sum": float(l4[win][c].sum() / l16[win][c].sum()),
           "over_tracer_there": there, "tracer_se_there": se}
    print(f"  worst window for 4 against 16: x {x}..{x + w}, y {y}..{y + w}"
          f" of {l16.shape[1]} x {l16.shape[0]}; cloud {c.mean():.0%}; "
          f"|L4/L16 - 1| mean {r.mean():.2%}, max {r.max():.1%}, over 2% on "
          f"{np.mean(r > 0.02):.1%}, over 5% on {np.mean(r > 0.05):.1%}; "
          f"sum {res['near4_vs_16_sum']:.4f}", flush=True)
    print("  there, cloud / tracer: " + ", ".join(
        f"{w_} {v_:.4f}" for w_, v_ in there.items())
        + f" (tracer's standard error {se:.4f}); {path}", flush=True)
    return res


if __name__ == "__main__":
    sys.exit(main())
