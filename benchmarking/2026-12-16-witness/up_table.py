"""The table of the air above the air's grid (lightmarch.wgsl's lm_up_fill):
what it costs a frame and how far it is from the air marched.

--phase errors: views from halfway between the box's top and the grid's
top, where every rising ray is clear: "sky" (50 degrees up, away from the
sun, 90 degree field), "glow" (at the sun, 40 degree field) and "horizon"
(2 degrees up, across the sun, 20 degree field); and "water" (300 m up, 30
degrees down toward the sun), where the table lights the ray on from the
sea. Each is rendered with the table, with the air marched to space at the
march's steps, and marched at steps --fine times finer (the reference),
each the mean over --seeds seeds. Reported per view, over the rising
pixels with the sun's disc left out: a pixel's luminance against the
reference's (median, 99th percentile, largest), and in two rings, within
10 degrees of the sun and within 3 degrees of the horizon; and the disc's
own pixels.

--phase times: at --time-size, one ray a pixel and a near march of --near
voxels (0, the app's High), the march's own seconds
(the median of --repeats after a warm one) with the table and without, at
"sky" (from 12.5 m up, 30 degrees up away from the sun, 60 degree field),
"cloud" (the demo's opening view) and "water" (as above). Needs the card
to itself.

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
from cloudyview.soar.lightmarch import (AIR_DTAU, AIR_DZ,      # noqa: E402
                                        LightMarcher)
from cloudyview.soar.uniforms import (ViewState, camera_basis,  # noqa
                                      camera_world_origin)

WIND = 5.0


def view(position, azimuth, elevation, fov, size, sun):
    return ViewState(camera_position=[float(v) for v in position],
                     azimuth=azimuth % 360.0, elevation=elevation, fov=fov,
                     output_size=size, render_size=size,
                     sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"])


def lum(r):
    return np.asarray(r, np.float64) @ LUM


def mean_render(m, v, seeds, **kw):
    acc = None
    for s in range(seeds):
        r = m.render(v, seed=s, wind_speed=WIND, **kw).radiance
        acc = r.astype(np.float64) if acc is None else acc + r
    return acc / seeds


def stats(a, ref, mask):
    if not mask.any():
        return None
    e = np.abs(lum(a)[mask] / np.maximum(lum(ref)[mask], 1e-30) - 1.0)
    return {"pixels": int(mask.sum()), "median": float(np.median(e)),
            "p99": float(np.quantile(e, 0.99)), "max": float(e.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", default="congestus")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--phase", choices=("errors", "times"), required=True)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--fine", type=float, default=8.0)
    ap.add_argument("--photons", type=int, default=1 << 24)
    ap.add_argument("--time-size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--near", type=float, default=0.0,
                    help="the near march (voxels) for --phase times: 0 is "
                         "the app's High")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    sun = spec["sun"]
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    margin = None if periodic else bmax[2] / math.tan(
        math.radians(sun["elevation"]))
    light = baker.bake(sun_azimuth=sun["azimuth"],
                       sun_elevation=sun["elevation"], sun_irradiance=sa.E,
                       liquid=liquid, ice=ice, air=air, margin=margin,
                       photons=args.photons, seed=0, wind_speed=WIND)
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    print(f"{args.demo}: box top {bmax[2]:.0f} m, grid top {m.grid_top:.0f} m;"
          f" table filled in {m.up_seconds * 1e3:.1f} ms", flush=True)
    centre = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])]
    az = sun["azimuth"]
    out = {"demo": args.demo, "box_top": bmax[2], "grid_top": m.grid_top,
           "fill_s": m.up_seconds}

    if args.phase == "errors":
        w = args.width
        high = centre + [0.5 * (bmax[2] + m.grid_top)]
        low = centre + [300.0]
        views = {
            "sky": view(high, az + 180.0, 50.0, 90.0, (w, w * 2 // 3), sun),
            "glow": view(high, az, sun["elevation"], 40.0, (w, w * 2 // 3),
                         sun),
            "horizon": view(high, az + 90.0, 2.0, 20.0, (w, w // 2), sun),
            "water": view(low, az, -30.0, 60.0, (w, w * 2 // 3), sun)}
        out["views"] = {}
        toward = np.asarray(camera_basis(az, sun["elevation"])[0],
                            np.float64)
        for name, v in views.items():
            t0 = time.perf_counter()
            table = mean_render(m, v, args.seeds, up=True)
            march = mean_render(m, v, args.seeds, up=False)
            fine = mean_render(m, v, args.seeds, up=False,
                               air_dtau=AIR_DTAU / args.fine,
                               air_dz=AIR_DZ / args.fine)
            np.savez(args.out / f"up_{name}.npz", table=table, march=march,
                     fine=fine)
            d = sa.ray_dirs(v)
            cos_sun = d @ toward
            disc = cos_sun > math.cos(math.radians(0.6))
            rising = d[..., 2] > 0
            if name == "water":
                rising = ~rising          # the sea, lit by the ray on
            keep = rising & ~disc
            rings = {"all": keep,
                     "within 10 deg of the sun": keep & (cos_sun > math.cos(
                         math.radians(10.0))),
                     "within 3 deg of the horizon": keep & (
                         np.abs(d[..., 2]) < math.sin(math.radians(3.0))),
                     "the sun's disc": rising & disc}
            res = {}
            for ring, mask in rings.items():
                res[ring] = {"table": stats(table, fine, mask),
                             "march": stats(march, fine, mask)}
            out["views"][name] = res
            print(f"  {name} ({time.perf_counter() - t0:.0f} s)", flush=True)
            for ring, r in res.items():
                if r["table"] is None:
                    continue
                t, mm = r["table"], r["march"]
                print(f"    {ring} ({t['pixels']} px): against the fine march"
                      f" table {t['median']:.2e} / {t['p99']:.2e} / "
                      f"{t['max']:.2e}, march {mm['median']:.2e} / "
                      f"{mm['p99']:.2e} / {mm['max']:.2e} "
                      f"(median / 99% / largest)", flush=True)
    else:
        size = tuple(args.time_size)
        still = spec["still"]
        ground = [float(v) for v in camera_world_origin(still["position"],
                                                        bmin, bmax)]
        views = {
            "sky": view(ground, az + 180.0, 30.0, 60.0, size, sun),
            "cloud": view(ground, still["azimuth"], still["elevation"],
                          still["fov"], size, sun),
            "water": view(centre + [300.0], az, -30.0, 60.0, size, sun)}
        out["times"] = {}
        for name, v in views.items():
            row = {}
            for up in (False, True):
                m.render(v, sub=1, up=up, wind_speed=WIND,
                         near_voxels=args.near)
                s = [m.render(v, sub=1, seed=k + 1, up=up, wind_speed=WIND,
                              near_voxels=args.near).seconds
                     for k in range(args.repeats)]
                row["table" if up else "marched"] = float(np.median(s))
            out["times"][name] = row
            print(f"  {name}: marched {row['marched'] * 1e3:.1f} ms, with the "
                  f"table {row['table'] * 1e3:.1f} ms", flush=True)
    (args.out / f"numbers_{args.phase}.json").write_text(
        json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
