"""The bake's colour noise, with each channel's own phase function in cloud
and with the mean of the three for all (LightBaker.bake's grey_phase).

For each way, --seeds bakes of --photons photons (seeds 0, 1, ...), over the
sea at 5 m/s, in the demo's air. Per cell with cloud in it: the scatter
over the seeds of the flux's luminance and of its colour, R/G and B/G, each
as a fraction of its mean (median and 90th percentile over the cells).
Then the bias of the one phase function: the seeds' mean flux per channel
against the own phase functions', per cell and over the whole field. And in
the picture: the opening view at --width, marched from each bake, the
scatter over the seeds of a cloud pixel's R/G and B/G (depth over 1).

--main is the checkout whose data/demos holds the fields (not in git).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa
from cloudyview.soar.lightmarch import LightMarcher             # noqa: E402

WIND = 5.0
WAYS = {"own": False, "grey": True}


def spread(stack):
    """Per element, the scatter over axis 0 as a fraction of the mean."""
    mean = stack.mean(axis=0)
    return stack.std(axis=0, ddof=1) / np.maximum(np.abs(mean), 1e-30)


def quantiles(x):
    x = x[np.isfinite(x)]
    return {"median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "p99": float(np.quantile(x, 0.99))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--photons", type=int, default=1 << 26)
    ap.add_argument("--width", type=int, default=480)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    sun = spec["sun"]
    v = sa.view_of("opening", spec, sigma, bmin, bmax, args.width)
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    # The cells with cloud in them.
    n = baker.cell_voxels
    cx, cy, cz = baker.cell_dims
    pad = [(0, c * n - s) for c, s in zip((cx, cy, cz), sigma.shape)]
    cloudy = np.pad(sigma > 0, pad).reshape(cx, n, cy, n, cz, n).any(
        axis=(1, 3, 5))
    del sigma
    margin = None if periodic else bmax[2] / math.tan(
        math.radians(sun["elevation"]))
    print(f"{args.demo}: {cloudy.sum()} of {cloudy.size} cells with cloud",
          flush=True)

    flux, pics = {}, {}
    for way, grey in WAYS.items():
        fl, pc = [], []
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            light = baker.bake(
                sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
                sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air,
                margin=margin, photons=args.photons, seed=seed,
                wind_speed=WIND, grey_phase=grey)
            fl.append(light.total()[cloudy].astype(np.float64))
            m = LightMarcher(baker, light, liquid=liquid, ice=ice)
            r = m.render(v, wind_speed=WIND)
            pc.append((r.radiance.astype(np.float64), r.depth))
            del m, light
            print(f"  {way} seed {seed}: {time.perf_counter() - t0:.0f} s",
                  flush=True)
        flux[way] = np.stack(fl)
        pics[way] = pc
    np.savez(args.out / "blotches.npz",
             **{f"flux_{w}": f for w, f in flux.items()},
             **{f"pic_{w}": np.stack([p[0] for p in pc])
                for w, pc in pics.items()})

    out = {"demo": args.demo, "seeds": args.seeds, "photons": args.photons,
           "cloudy_cells": int(cloudy.sum()), "ways": {}}
    for way, f in flux.items():
        lum = f @ LUM
        g = np.maximum(f[..., 1], 1e-30)
        rg, bg = f[..., 0] / g, f[..., 2] / g
        stack = np.stack([p[0] for p in pics[way]])
        depth = np.mean([p[1] for p in pics[way]], axis=0)
        cloud = depth > 1.0
        pg = np.maximum(stack[..., 1], 1e-30)
        out["ways"][way] = {
            "cell_luminance": quantiles(spread(lum)),
            "cell_r_over_g": quantiles(spread(rg)),
            "cell_b_over_g": quantiles(spread(bg)),
            "pixel_r_over_g": quantiles(spread(stack[..., 0] / pg)[cloud]),
            "pixel_b_over_g": quantiles(spread(stack[..., 2] / pg)[cloud]),
            "pixel_luminance": quantiles(spread(stack @ LUM)[cloud])}
    own, grey = flux["own"].mean(axis=0), flux["grey"].mean(axis=0)
    ratio = grey / np.maximum(own, 1e-30)
    colour = (grey[:, [0, 2]] / np.maximum(grey[:, [1]], 1e-30)) / np.maximum(
        own[:, [0, 2]] / np.maximum(own[:, [1]], 1e-30), 1e-30)
    out["bias"] = {
        "field_sum_per_channel": (grey.sum(axis=0) / own.sum(axis=0)).tolist(),
        "cell_per_channel": [quantiles(ratio[:, c] - 1.0) for c in range(3)],
        "cell_r_over_g": quantiles(colour[:, 0] - 1.0),
        "cell_b_over_g": quantiles(colour[:, 1] - 1.0)}
    po = np.mean([p[0] for p in pics["own"]], axis=0)
    pg_ = np.mean([p[0] for p in pics["grey"]], axis=0)
    out["bias"]["picture_sum_per_channel"] = (
        pg_.sum(axis=(0, 1)) / po.sum(axis=(0, 1))).tolist()
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))
    for way, r in out["ways"].items():
        print(f"  {way}: " + "; ".join(
            f"{k} {q['median']:.4f} / {q['p90']:.4f}" for k, q in r.items())
            + " (median / 90% over cells or cloud pixels)", flush=True)
    b = out["bias"]
    print(f"  bias, grey over own: field sums {np.round(b['field_sum_per_channel'], 4)}"
          f", picture sums {np.round(b['picture_sum_per_channel'], 4)}", flush=True)
    for c, q in zip("RGB", b["cell_per_channel"]):
        print(f"    cells {c}: median {q['median']:+.4f}, 90% {q['p90']:+.4f}, "
              f"99% {q['p99']:+.4f}", flush=True)
    for k in ("cell_r_over_g", "cell_b_over_g"):
        q = b[k]
        print(f"    {k}: median {q['median']:+.4f}, 90% {q['p90']:+.4f}, "
              f"99% {q['p99']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
