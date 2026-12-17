"""The bake's noise in the picture, with each channel's own phase function in
cloud and with the mean of the three for all (LightBaker.bake's grey_phase),
at several photon counts.

For each way and each of --photons, --seeds bakes (seeds 0, 1, ...) over the
sea at 5 m/s in the demo's air, and from each the opening and under views
at --width, marched at one ray's settings (one ray a pixel, no near march,
the march's own seed fixed, so that bakes alone differ). In the cloud
pixels (optical depth over 1 along the ray), per pixel over the seeds: the
scatter of the luminance and of the colour, R/G and B/G, as a fraction of
the mean; median and 99th percentile over the pixels. Then the bias of the
one phase function at the most photons: the seeds' mean picture against
the own phase functions', per pixel (median and 99th percentile of the
size of the difference, luminance and colour) and summed; and, per cell
with cloud, the seeds' mean flux per channel likewise.

--main is the checkout whose data/demos holds the fields (not in git).

It ran at 5c5cf8b (mc-witness-grey). The switch it compares is gone since:
the shared phase function is the bake's only way.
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
VIEWS = ("opening", "under")


def spread(stack):
    """Per element, the scatter over axis 0 as a fraction of the mean."""
    mean = stack.mean(axis=0)
    return stack.std(axis=0, ddof=1) / np.maximum(np.abs(mean), 1e-30)


def q(x):
    x = x[np.isfinite(x)]
    return {"median": float(np.median(x)), "p99": float(np.quantile(x, 0.99))}


def colours(rgb):
    g = np.maximum(rgb[..., 1], 1e-30)
    return rgb[..., 0] / g, rgb[..., 2] / g


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--photons", type=int, nargs="+",
                    default=[1 << 22, 1 << 24, 1 << 26])
    ap.add_argument("--width", type=int, default=640)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    sun = spec["sun"]
    views = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in VIEWS}
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    n = baker.cell_voxels
    cx, cy, cz = baker.cell_dims
    pad = [(0, c * n - s) for c, s in zip((cx, cy, cz), sigma.shape)]
    cloudy = np.pad(sigma > 0, pad).reshape(cx, n, cy, n, cz, n).any(
        axis=(1, 3, 5))
    del sigma
    margin = None if periodic else bmax[2] / math.tan(
        math.radians(sun["elevation"]))
    print(f"{args.demo}: {int(cloudy.sum())} of {cloudy.size} cells with "
          f"cloud", flush=True)

    pics, flux, depth = {}, {}, {}
    for way, grey in WAYS.items():
        for photons in args.photons:
            key = f"{way} {photons}"
            pics[key] = {v: [] for v in VIEWS}
            fl = []
            t0 = time.perf_counter()
            for seed in range(args.seeds):
                light = baker.bake(
                    sun_azimuth=sun["azimuth"],
                    sun_elevation=sun["elevation"], sun_irradiance=sa.E,
                    liquid=liquid, ice=ice, air=air, margin=margin,
                    photons=photons, seed=seed, wind_speed=WIND,
                    grey_phase=grey)
                fl.append(light.total()[cloudy].astype(np.float64))
                m = LightMarcher(baker, light, liquid=liquid, ice=ice)
                for name, v in views.items():
                    r = m.render(v, sub=1, near_voxels=0.0, seed=0,
                                 wind_speed=WIND)
                    pics[key][name].append(r.radiance.astype(np.float64))
                    depth[name] = r.depth
                del m, light
            flux[key] = np.stack(fl)
            for name in VIEWS:
                pics[key][name] = np.stack(pics[key][name])
            print(f"  {key}: {args.seeds} bakes and pictures in "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)

    np.savez(args.out / "blotches.npz",
             **{f"{k} {v}": p for k, d in pics.items() for v, p in d.items()},
             **{f"depth {v}": d for v, d in depth.items()})
    cloud = {v: depth[v] > 1.0 for v in VIEWS}
    out = {"demo": args.demo, "seeds": args.seeds, "photons": args.photons,
           "width": args.width, "noise": {}, "bias": {}}
    print("  the picture's scatter over bakes, cloud pixels, median / 99%:",
          flush=True)
    for key, d in pics.items():
        row = {}
        for v in VIEWS:
            stack = d[v]
            rg, bg = colours(stack)
            row[v] = {"luminance": q(spread(stack @ LUM)[cloud[v]]),
                      "r_over_g": q(spread(rg)[cloud[v]]),
                      "b_over_g": q(spread(bg)[cloud[v]])}
        out["noise"][key] = row
        print(f"    {key:>14}: " + "; ".join(
            f"{v} lum {r['luminance']['median']:.4f}/{r['luminance']['p99']:.4f}"
            f" R/G {r['r_over_g']['median']:.4f}/{r['r_over_g']['p99']:.4f}"
            f" B/G {r['b_over_g']['median']:.4f}/{r['b_over_g']['p99']:.4f}"
            for v, r in row.items()), flush=True)
    most = max(args.photons)
    own, grey = pics[f"own {most}"], pics[f"grey {most}"]
    print(f"  the one phase function's bias at {most} photons (means of "
          f"{args.seeds} bakes, so with their noise in it):", flush=True)
    for v in VIEWS:
        a, b = own[v].mean(axis=0), grey[v].mean(axis=0)
        ra, ba = colours(a)
        rb, bb = colours(b)
        c = cloud[v]
        res = {"luminance": q(np.abs(b @ LUM / np.maximum(a @ LUM, 1e-30)
                                     - 1)[c]),
               "r_over_g": q(np.abs(rb / ra - 1)[c]),
               "b_over_g": q(np.abs(bb / ba - 1)[c]),
               "sum_per_channel": (b[c].sum(axis=0)
                                   / a[c].sum(axis=0)).tolist()}
        out["bias"][v] = res
        print(f"    {v}: |grey/own - 1| lum {res['luminance']['median']:.4f}"
              f"/{res['luminance']['p99']:.4f}, R/G "
              f"{res['r_over_g']['median']:.4f}/{res['r_over_g']['p99']:.4f},"
              f" B/G {res['b_over_g']['median']:.4f}/"
              f"{res['b_over_g']['p99']:.4f}; cloud's sum per channel "
              f"{np.round(res['sum_per_channel'], 4)}", flush=True)
    fo, fg = flux[f"own {most}"].mean(axis=0), flux[f"grey {most}"].mean(axis=0)
    out["bias"]["cells_sum_per_channel"] = (fg.sum(axis=0)
                                            / fo.sum(axis=0)).tolist()
    print(f"    cells with cloud, summed flux per channel grey/own: "
          f"{np.round(out['bias']['cells_sum_per_channel'], 4)}", flush=True)
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
