#!/usr/bin/env python
"""What the air and the ray's stopping rule cost witness's march.

    uv run --extra dev python benchmarking/2026-12-16-witness/march_cost.py \\
        --demo dycoms [--width 1920] [--cutoff 1e-4 3e-3]

A demo's opening view (score_air.py's field and view), marched from a bake
without air and from one in air (behold's default haze at RH 0.8, the air's
grid --grid-m wide), at each --cutoff. The settings are interleaved, in
turned order every other round; the first two rounds are left out, and each setting's time is
the median of the rest, with the middle half beside it. The march's time is
the GPU's for the picture alone (MarchResult.seconds), not the bake's.

Then what the stopping rule changes in the picture, for each bake: every
cutoff against the first, over cloud pixels (cloud optical depth along the
ray above 0.5): the change of the sum, and the median, 99th percentile and
largest of each pixel's relative change.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                             # noqa: E402
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.soar import lightmarch as LM                       # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--cutoff", type=float, nargs="*", default=[1e-4, 3e-3])
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--photons", type=int, default=1 << 23,
                    help="the bakes' (the march's time does not depend on it)")
    ap.add_argument("--rounds", type=int, default=14)
    args = ap.parse_args()

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    view = sa.view_of("opening", spec, sigma, bmin, bmax, args.width)
    sun = spec["sun"]
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    margin = None if periodic else bmax[2] / np.tan(np.radians(
        sun["elevation"]))
    marchers = {}
    for name, a in (("no air", None), ("air", air)):
        light = baker.bake(
            sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
            sun_irradiance=sa.E, liquid=liquid, ice=ice, air=a,
            margin=None if a is None else margin,
            **({} if a is None else {"grid_m": args.grid_m}),
            photons=args.photons, rounds=8, seed=0)
        marchers[name] = LM.LightMarcher(baker, light, liquid=liquid, ice=ice)

    settings = [(name, c) for name in marchers for c in args.cutoff]
    times = {s: [] for s in settings}
    pictures = {}
    default = LM.CUTOFF
    try:
        for r in range(args.rounds):
            # ABBA: the order turns every round, since a slot later in a
            # round ran 1-3 % slower on identical code.
            for name, c in (settings if r % 2 == 0 else settings[::-1]):
                LM.CUTOFF = c
                q = marchers[name].render(view)
                pictures[(name, c)] = q
                if r > 1:
                    times[(name, c)].append(q.seconds * 1e3)
    finally:
        LM.CUTOFF = default

    out = {"demo": args.demo, "size": list(view.output_size),
           "grid_m": args.grid_m, "settings": []}
    print(f"{args.demo}: {view.output_size[0]} x {view.output_size[1]}, "
          f"{'tiled' if periodic else 'open'}", flush=True)
    for name in marchers:
        first = pictures[(name, args.cutoff[0])]
        a = first.radiance @ LUM
        cloud = (first.depth > 0.5) & (a > 0)
        for c in args.cutoff:
            t = np.asarray(times[(name, c)])
            lum = pictures[(name, c)].radiance @ LUM
            d = np.abs(lum[cloud] / a[cloud] - 1)
            row = {"bake": name, "cutoff": c, "ms_median": float(np.median(t)),
                   "ms_quartiles": [float(np.quantile(t, 0.25)),
                                    float(np.quantile(t, 0.75))],
                   "cloud_share": float(cloud.mean()),
                   "sum_change": float(lum[cloud].sum() / a[cloud].sum() - 1),
                   "median": float(np.median(d)),
                   "p99": float(np.quantile(d, 0.99)), "max": float(d.max())}
            out["settings"].append(row)
            print(f"  {name:6s} cutoff {c:g}: {row['ms_median']:7.1f} ms "
                  f"(middle half {row['ms_quartiles'][0]:.0f}-"
                  f"{row['ms_quartiles'][1]:.0f}); cloud pixels "
                  f"{row['cloud_share']:.0%}, change from {args.cutoff[0]:g}: "
                  f"sum {row['sum_change']:+.4f}, median {row['median']:.1e}, "
                  f"99% {row['p99']:.4f}, max {row['max']:.3f}", flush=True)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"cost_{args.demo}.json").write_text(
            json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
