"""What each proposed tier costs: witness's march over the sea (5 m/s, the
light step_tiers.py baked: 67 million photons, air, 1 km grid) at the app's
field of view (100 degrees) and a window's size (--size, 1920 x 1080), in
three views a demo: the opening, under the cloud looking 2 degrees down
(score_air's "under") and from 300 m looking 30 degrees down toward the sun
("down30"); at 100 degrees the last two hold the horizon, where the march
is dearest.

A tier's own settings (TIERS) are a render scale (the picture marched at
that share of the window's side), rays a pixel (sub: 1 or 2, so 1 or 4),
the step and the ray on from the sea (in voxels, on = ON x step), and
which grid of the optical depth toward the sun it takes: "fit", the grid
at full resolution where that is at most FULL_GRID_MAX_BYTES, else at
half (with the near march NEAR_IF_HALF); "half"; or "small", half where
that is at most SMALL_GRID_MAX_BYTES, else a quarter. What the field
decides is kept apart (grid_for), so that a menu can say which grid is in
use. --divisor and --near override it, to time a tier on another grid.

One tier a process (several settings in one process were slower than each
alone, 2026-12-17); its views in turn, each --warm renders then --repeats
timed; the card's clock, power and temperature logged before each view
and at the end. Each render's time is MarchResult.seconds, which includes
reading the picture back. The caller arranges a quiet card.

    tier_times.py --demo utah-convection --tier high --out DIR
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
# name: render scale, sub, step (voxels), ray on over the step, grid.
# The tiers taken (2026-12-17); max is the still. f8fc237 holds the ones
# proposed, which results.md's times are for.
TIERS = {
    "max": (1.0, 2, 0.5, 1.0, "fit"),
    "high": (1.0, 1, 1.0, 4.0, "fit"),
    "medium": (0.6, 1, 1.0, 4.0, "fit"),
    "low": (0.35, 1, 1.0, 4.0, "half"),
    "minimal": (0.2, 1, 1.5, 4.0, "small"),
}
# The grid's bytes at full resolution are the field's voxels times two
# (r16float); at a divisor d, that over d cubed.
FULL_GRID_MAX_BYTES = 1 << 30
SMALL_GRID_MAX_BYTES = 256 << 20
# The near march where "fit" falls back to half: none (the still's near 16
# there costs 3.3 to 11 times as much in views with the horizon, 2026-12-17).
NEAR_IF_HALF = {}
VIEWS = ("opening", "under", "down30")


def grid_for(tier, shape):
    """What the field decides for `tier`: (divisor, near march)."""
    grid, full = TIERS[tier][4], 2 * int(np.prod(shape))
    if grid == "fit":
        if full <= FULL_GRID_MAX_BYTES:
            return 1, 0.0
        return 2, NEAR_IF_HALF.get(tier, 0.0)
    if grid == "half" or full / 8 <= SMALL_GRID_MAX_BYTES:
        return 2, 0.0
    return 4, 0.0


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
    ap.add_argument("--tier", choices=list(TIERS), required=True)
    ap.add_argument("--divisor", type=int, choices=(1, 2, 4), default=None,
                    help="the grid's divisor in place of the tier's own")
    ap.add_argument("--near", type=float, default=None,
                    help="the near march in place of the tier's own")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--light", type=Path, default=None,
                    help="default: OUT/../steps-DEMO/light.npz")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--views", nargs="*", default=list(VIEWS))
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=15)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    light_path = args.light or (args.out.parent / f"steps-{args.demo}"
                                / "light.npz")

    sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    W, H = args.size
    scale, sub, step, on, _ = TIERS[args.tier]
    divisor, near = grid_for(args.tier, sigma.shape)
    if args.divisor is not None:
        divisor = args.divisor
    if args.near is not None:
        near = args.near
    size = (int(round(W * scale)), int(round(H * scale)))
    views = {name: dataclasses.replace(
        sa.view_of(name, spec, sigma, bmin, bmax, W), fov=args.fov,
        output_size=size, render_size=size) for name in args.views}
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    light = BakedLight.load(light_path)
    m = LightMarcher(baker, light, liquid=scattering.liquid(),
                     ice=None if share is None else scattering.ice(),
                     tau_divisor=divisor)

    def render(name, seed):
        return m.render(views[name], sub=sub, step_voxels=step,
                        on_step_voxels=on * step, near_voxels=near,
                        seed=seed, wind_speed=WIND).seconds

    times, log = {}, []
    t0 = time.perf_counter()
    for name in args.views:
        log.append([time.perf_counter() - t0] + card())
        for s in range(args.warm):
            render(name, s)
        times[name] = [render(name, 100 + k) * 1e3
                       for k in range(args.repeats)]
    log.append([time.perf_counter() - t0] + card())
    out = {"demo": args.demo, "tier": args.tier, "settings": TIERS[args.tier],
           "divisor": divisor, "near": near, "render_size": list(size),
           "window": [W, H], "fov": args.fov, "light": str(light_path),
           "card (s, MHz, W, C)": log,
           "ms": {name: [float(np.median(v)), float(np.quantile(v, 0.25)),
                         float(np.quantile(v, 0.75))]
                  for name, v in times.items()}}
    path = args.out / (f"tier_{args.demo}_{args.tier}_d{divisor}"
                       f"_near{near:g}.json")
    path.write_text(json.dumps(out, indent=1))
    clocks = np.array(log)[:, 1]
    print(f"{args.demo} {args.tier}: {size[0]} x {size[1]} of {W} x {H} at "
          f"{args.fov:g} degrees, divisor {divisor}, near {near:g}; "
          + "  ".join(f"{n} {np.median(v):7.1f}" for n, v in times.items())
          + f" ms; SM clock {clocks.min():.0f} to {clocks.max():.0f} MHz",
          flush=True)


if __name__ == "__main__":
    main()
