"""What each proposed tier costs: witness's march over the sea (5 m/s, the
light step_tiers.py baked: 67 million photons, air, 1 km grid) at the app's
field of view (100 degrees) and a window's size (--size, 1920 x 1080), in
three views a demo: the opening, under the cloud looking 2 degrees down
(score_air's "under") and from 300 m looking 30 degrees down toward the sun
("down30"); at 100 degrees the last two hold the horizon, where the march
is dearest.

A tier is a render scale (the picture marched at that share of the
window's side), rays a pixel (sub: 1 or 2, so 1 or 4), the step and the
ray on from the sea (in voxels, on = ON x step), the near march toward the
sun, and the grid's divisor (one process per divisor: --divisor).

The settings are timed in turn, round after round (--rounds, after --warm
renders of each), so that any drift of the card's clock over the run falls
on all of them alike; the card's clock, power and temperature are logged
each round. Each render's time is MarchResult.seconds, which includes
reading the picture back. The caller arranges a quiet card.

    tier_times.py --demo utah-convection --divisor 2 --out DIR
"""

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.soar.lightbake import (BakedLight, FieldOnDevice,  # noqa: E402
                                       LightBaker)
from cloudyview.soar.lightmarch import LightMarcher            # noqa: E402

WIND = 5.0
# name: render scale, sub, step (voxels), ray on over the step, near march.
TIERS = {
    "still": (1.0, 2, 0.5, 1.0, 0.0),
    "still, near 16": (1.0, 2, 0.5, 1.0, 16.0),
    "high": (1.0, 1, 0.5, 4.0, 0.0),
    "high, step 1": (1.0, 1, 1.0, 4.0, 0.0),
    "0.7, step 1": (0.7, 1, 1.0, 4.0, 0.0),
    "0.5, step 1": (0.5, 1, 1.0, 4.0, 0.0),
    "0.5, step 1.5": (0.5, 1, 1.5, 4.0, 0.0),
    "0.35, step 1.5": (0.35, 1, 1.5, 4.0, 0.0),
    "0.25, step 1.5": (0.25, 1, 1.5, 4.0, 0.0),
    "0.25, step 2": (0.25, 1, 2.0, 4.0, 0.0),
}
VIEWS = ("opening", "under", "down30")


def card():
    """The card's SM clock (MHz), power (W) and temperature (C) now."""
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        check=True).stdout.strip().split(",")
    return [float(v) for v in q]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--divisor", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--light", type=Path, default=None,
                    help="default: OUT/../steps-DEMO/light.npz")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--tiers", nargs="*", default=list(TIERS))
    ap.add_argument("--views", nargs="*", default=list(VIEWS))
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=9)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    light_path = args.light or (args.out.parent / f"steps-{args.demo}"
                                / "light.npz")

    sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    W, H = args.size
    views = {}
    for name in args.views:
        v = sa.view_of(name, spec, sigma, bmin, bmax, W)
        for tier in args.tiers:
            scale = TIERS[tier][0]
            size = (int(round(W * scale)), int(round(H * scale)))
            views[name, tier] = dataclasses.replace(
                v, fov=args.fov, output_size=size, render_size=size)
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    light = BakedLight.load(light_path)
    m = LightMarcher(baker, light, liquid=scattering.liquid(),
                     ice=None if share is None else scattering.ice(),
                     tau_divisor=args.divisor)

    def render(name, tier, seed):
        _, sub, step, on, near = TIERS[tier]
        return m.render(views[name, tier], sub=sub, step_voxels=step,
                        on_step_voxels=on * step, near_voxels=near,
                        seed=seed, wind_speed=WIND).seconds

    keys = list(views)
    for k in keys:
        for s in range(args.warm):
            render(*k, s)
    times = {k: [] for k in keys}
    log = []
    t0 = time.perf_counter()
    for r in range(args.rounds):
        log.append([time.perf_counter() - t0] + card())
        for k in keys:
            times[k].append(render(*k, 100 + r) * 1e3)
    log.append([time.perf_counter() - t0] + card())
    out = {"demo": args.demo, "divisor": args.divisor, "size": [W, H],
           "fov": args.fov, "light": str(light_path),
           "card (s, MHz, W, C)": log, "tiers": {t: TIERS[t]
                                                 for t in args.tiers},
           "ms": {f"{name} | {tier}": [float(np.median(v)),
                                       float(np.quantile(v, 0.25)),
                                       float(np.quantile(v, 0.75))]
                  for (name, tier), v in times.items()}}
    path = args.out / f"tier_times_{args.demo}_d{args.divisor}.json"
    path.write_text(json.dumps(out, indent=1))
    clocks = np.array(log)[:, 1]
    print(f"{args.demo}, divisor {args.divisor}, {W} x {H} at {args.fov:g} "
          f"degrees; SM clock {clocks.min():.0f} to {clocks.max():.0f} MHz",
          flush=True)
    for tier in args.tiers:
        print(f"  {tier:16s} " + "  ".join(
            f"{name} {np.median(times[name, tier]):7.1f}"
            for name in args.views) + "  ms", flush=True)
    print(f"  saved {path}", flush=True)


if __name__ == "__main__":
    main()
