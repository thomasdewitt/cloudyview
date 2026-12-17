#!/usr/bin/env python
"""What the air's grid costs the bake, by the sun's elevation.

    uv run --extra dev python benchmarking/2026-12-16-witness/grid_cost.py \\
        --demo stratified [--elevation 4.5 10 20 45] [--grid-m 0 2000 1000]

Below the grid's top the bake cuts every stretch of a photon's path through
clear air at the columns' bounds (lightbake.wgsl lb_profile), so its cost
grows with the horizontal distance a photon covers there, about as
1 / (grid_m tan(elevation)) for the sun's beam. Each elevation is baked in
air (behold's default haze at RH 0.8) with each grid, --grid-m 0 meaning
one column over the whole period: no cuts. The grids are interleaved, in
turned order every other round; a bake's time is the median over the
rounds of the bake's own clock (BakedLight.stats["sun"]["seconds"]).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                             # noqa: E402
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--elevation", type=float, nargs="*",
                    default=[4.5, 10.0, 20.0, 45.0])
    ap.add_argument("--grid-m", type=float, nargs="*",
                    default=[0.0, 2000.0, 1000.0])
    ap.add_argument("--photons", type=int, default=1 << 22)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos")
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    azimuth = spec["sun"]["azimuth"]
    whole = max(bmax[0] - bmin[0], bmax[1] - bmin[1])
    print(f"{args.demo}: {args.photons} photons a bake, sun azimuth "
          f"{azimuth}", flush=True)
    for elevation in args.elevation:
        margin = None if periodic else bmax[2] / np.tan(np.radians(elevation))
        times = {g: [] for g in args.grid_m}
        events = {}
        for r in range(args.rounds):
            order = args.grid_m if r % 2 == 0 else args.grid_m[::-1]
            for g in order:
                light = baker.bake(
                    sun_azimuth=azimuth, sun_elevation=elevation,
                    sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air,
                    margin=margin, grid_m=g if g > 0 else 4.0 * whole,
                    photons=args.photons, rounds=2, seed=r)
                st = light.stats["sun"]
                times[g].append(st["seconds"])
                events[g] = st["events"] / st["photons"]
        base = float(np.median(times[args.grid_m[0]]))
        for g in args.grid_m:
            t = float(np.median(times[g]))
            name = "one column" if g <= 0 else f"{g:.0f} m"
            print(f"  elevation {elevation:5.1f}, grid {name:>10}: "
                  f"{t:7.1f} s, {t / base:5.2f} x the first "
                  f"({events[g]:.0f} events a photon)", flush=True)


if __name__ == "__main__":
    main()
