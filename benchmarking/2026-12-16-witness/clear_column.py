#!/usr/bin/env python
"""An open demo's box with its cloud taken out: the bake's light with a
clear margin about the box, against a tiled clear column's, which is what
an open box of clear air must give (the air is the same everywhere across).

    clear_column.py --demo twpice --even --out DIR [--margin M ...]

The same air as score_air.py (behold's haze at --rh), the sea at --wind,
the sun's irradiance 1, the demo's sun and box. Printed and kept in
numbers.json, for each margin against the tiled column:
  - the bake's budget: what left by the top, reached the floor or the sea,
    and was let go at the period's wall;
  - the air's profile, level by level (luminance), up to the box's top;
  - the air's grid, each column's flux at a few heights over the tiled
    column's mean there, by the column's distance from the period's wall;
  - score_air's views (their cameras from the demo with its cloud), marched
    over the clear box with each light: the sums of the sky (rays going up)
    and the floor (rays going down), open over tiled.
"""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                          # noqa: E402
from cloudyview import scattering                               # noqa: E402
from cloudyview.atmosphere import Air                           # noqa: E402
from cloudyview.behold import (DEFAULT_HAZE,                    # noqa: E402
                               DEFAULT_RELATIVE_HUMIDITY)
from cloudyview.soar.lightbake import (LUM, FieldOnDevice,      # noqa: E402
                                       LightBaker)
from cloudyview.soar.lightmarch import LightMarcher             # noqa: E402

HEIGHTS_M = (250.0, 2000.0, 8000.0)


def bake(field, sun, air, args, margin):
    baker = LightBaker(field)
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=(1.0, 1.0, 1.0), liquid=scattering.liquid(),
        ice=None, air=air, margin=margin, grid_m=args.grid_m,
        photons=args.photons, rounds=args.rounds, seed=args.seed,
        wind_speed=args.wind)
    return baker, light


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--margin", type=float, nargs="*", default=None,
                    help="default: the box's top over tan(sun elevation), "
                         "and twice that")
    ap.add_argument("--view", nargs="*", default=["opening", "under"])
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--photons", type=int, default=1 << 27)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--rh", type=float, default=DEFAULT_RELATIVE_HUMIDITY)
    ap.add_argument("--wind", type=float, default=5.0)
    ap.add_argument("--cells", type=int, default=16,
                    help="the clear field's voxels a side (any: it is empty)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, _, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    if periodic:
        raise SystemExit(f"{args.demo} tiles: there is no margin to check")
    views = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in args.view}
    del sigma
    gc.collect()
    sun = spec["sun"]
    top = bmax[2]
    margins = args.margin or [top / math.tan(math.radians(sun["elevation"]))
                              * k for k in (1, 2)]
    air = Air(haze_dry=DEFAULT_HAZE, relative_humidity=args.rh)
    clear = np.zeros((args.cells, args.cells, max(args.cells // 4, 2)),
                     np.float32)
    print(f"{args.demo} without its cloud: box {bmin} .. {bmax}, sun "
          f"{sun['azimuth']} / {sun['elevation']}, margins "
          f"{', '.join(f'{m:.0f}' for m in margins)} m", flush=True)

    lights, marches = {}, {}
    for tag, margin in [("tiled", None)] + [(f"m{m:.0f}", m)
                                            for m in margins]:
        field = FieldOnDevice(clear, bmin=bmin, bmax=bmax,
                              periodic=margin is None)
        baker, light = bake(field, sun, air, args, margin)
        lights[tag] = light
        march = LightMarcher(baker, light, liquid=scattering.liquid(),
                             ice=None)
        marches[tag] = {n: march.render(v, sub=2, wind_speed=args.wind)
                        .radiance.astype(np.float64) @ LUM
                        for n, v in views.items()}
        st = light.stats["sun"]
        print(f"  {tag}: bake {st['seconds']:.1f} s, leaving "
              + ", ".join(f"{k} {np.dot(v, LUM):.4f}"
                          for k, v in st["leaving"].items()), flush=True)
        del march, baker, field
        gc.collect()

    ref = lights["tiled"]
    dz = ref.level_dz
    n_top = int(math.ceil(top / dz))
    ref_prof = ref.profile[:n_top] @ LUM
    ref_se = ref.profile_se[:n_top]
    out = {"demo": args.demo, "box": [bmin, bmax], "sun": sun,
           "photons": args.photons, "grid_m": args.grid_m,
           "leaving": {t: lights[t].stats["sun"]["leaving"] for t in lights},
           "margins": {}}
    for tag, light in lights.items():
        if tag == "tiled":
            continue
        rec = out["margins"][tag] = {"margin_m": light.margin}
        prof = light.profile[:n_top] @ LUM
        ratio = prof / ref_prof
        se = np.hypot(light.profile_se[:n_top] / prof, ref_se / ref_prof)
        rec["profile_ratio"] = ratio.tolist()
        rec["profile_ratio_se"] = se.tolist()
        print(f"  {tag}, the profile over the tiled column's, levels of "
              f"{dz:.0f} m to the box's top: "
              f"{ratio.min():.4f} to {ratio.max():.4f}, median "
              f"{np.median(ratio):.4f} (one level's se about "
              f"{np.median(se):.4f}); "
              + ", ".join(f"{h / 1000:g} km "
                          f"{ratio[min(int(h // dz), n_top - 1)]:.4f}"
                          for h in HEIGHTS_M), flush=True)
        # The grid: each column over the tiled column's mean, by the
        # column's distance from the period's nearest wall.
        g = light.air_grid @ LUM
        nx, ny = g.shape[:2]
        cell = np.asarray(light.air_grid_cell, np.float64)
        lo = np.asarray(light.air_grid_lo, np.float64)
        xc = lo[0] + (np.arange(nx) + 0.5) * cell[0]
        yc = lo[1] + (np.arange(ny) + 0.5) * cell[1]
        period = cell[:2] * (nx, ny)
        wall = np.minimum.outer(np.minimum(xc - lo[0], lo[0] + period[0] - xc),
                                np.minimum(yc - lo[1], lo[1] + period[1] - yc))
        inside = np.logical_and.outer((xc > bmin[0]) & (xc < bmax[0]),
                                      (yc > bmin[1]) & (yc < bmax[1]))
        bands = [0, 2e3, 5e3, light.margin, light.margin + 10e3,
                 light.margin + 25e3, np.inf]
        rg = ref.air_grid @ LUM
        rec["grid"] = {}
        for h in HEIGHTS_M:
            k = min(int(h // dz), g.shape[2] - 1, rg.shape[2] - 1)
            r = g[:, :, k] / rg[:, :, k].mean()
            rows = []
            for a, b in zip(bands[:-1], bands[1:]):
                m = (wall >= a) & (wall < b)
                if m.any():
                    rows.append((a, b, float(r[m].mean()), int(m.sum())))
            rec["grid"][f"{h:g}"] = {"by_wall_distance": rows,
                                     "box": float(r[inside].mean())}
            print(f"    grid at {h / 1000:g} km over the tiled mean: box "
                  f"{r[inside].mean():.4f}; by distance from the wall "
                  + ", ".join(f"{a / 1000:.0f}-{b / 1000:.0f} km "
                              f"{v:.4f}" for a, b, v, _ in rows),
                  flush=True)
        rec["views"] = {}
        for n, v in views.items():
            d = sa.ray_dirs(v)[..., 2].reshape(v.output_size[1],
                                               v.output_size[0])
            a, b = marches[tag][n], marches["tiled"][n]
            row = {}
            for kind, m in (("sky", d >= 0), ("floor", d < 0)):
                if m.any():
                    row[kind] = float(a[m].sum() / b[m].sum())
            rec["views"][n] = row
            print(f"    {n}: open over tiled, "
                  + ", ".join(f"{k} {x:.4f}" for k, x in row.items()),
                  flush=True)
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
