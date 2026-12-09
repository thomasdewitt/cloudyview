#!/usr/bin/env python
"""The STEAM opening field with air, from hero.py's camera position, with
the camera and the sun turned freely.

    uv run --extra dev python benchmarking/2026-12-08-air-in-volume/air_views.py \\
        --out DIR --name NAME [--sun-elevation 53.1] [--sun-azimuth 126.9] \\
        [--azimuth-from-sun 0] [--elevation 5] [--fov 70] \\
        [--haze-depth 0.4] [--haze-g 0.76] [--spp 4096] [--exposure E]

With air in the scene the sky table is not read, so the sun can be put
anywhere without a sky baked for it. Its irradiance above the air is
hero.py's (the baked sun at 53.1 degrees, taken back up through the air).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# How haze swells with relative humidity: its extinction goes as
# (1 - RH)^-GROWTH (Kasten 1969's form), RH taken as no more than RH_MOST.
GROWTH = 0.6
RH_MOST = 0.98

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarking" / "2026-11-28-full-monte-carlo"))
import hero                                                       # noqa: E402
from still import tone_map                                        # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import ViewState                    # noqa: E402


def humid_haze(path, state, depth, height, levels=96):
    """The haze of a STEAM file's humidity, over the scene's box.

    `path` is steam_humidity.py's output for the field's case. Dry haze
    falls off with height as exp(-z / height) and swells with the relative
    humidity where it is; its amount is set so that its vertical optical
    depth, averaged over the domain, is `depth`. Returns the haze's most
    extinction at z = 0 (m^-1) and its share of the most over the box,
    (nx, ny, levels).
    """
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        z = np.asarray(ds["z"][:], np.float64)
        dz = np.asarray(ds["dz"][:], np.float64)
        t = np.asarray(ds["T"][:], np.float64)
        p = np.asarray(ds["p"][:], np.float64)
        qv = np.asarray(ds["qv"][:], np.float64)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    rh = np.clip(qv / (0.622 * es / (p - es)), 0.0, RH_MOST)
    growth = (1.0 - rh) ** -GROWTH
    most = (1.0 - RH_MOST) ** -GROWTH
    mean_depth = float((growth.mean((0, 1)) * np.exp(-z / height) * dz).sum())
    dry = depth / mean_depth
    # The box's levels, between the file's.
    zb = state.bmin[2] + (np.arange(levels) + 0.5) / levels * (
        state.bmax[2] - state.bmin[2])
    k = np.clip(np.searchsorted(z, zb) - 1, 0, len(z) - 2)
    w = np.clip((zb - z[k]) / (z[k + 1] - z[k]), 0.0, 1.0)
    share = (growth[:, :, k] * (1 - w) + growth[:, :, k + 1] * w) / most
    print(f"humid haze: dry extinction at the sea {dry:.3g} m^-1, mean "
          f"growth by height " + ", ".join(
              f"{z[i]:.0f} m x{growth[:, :, i].mean():.1f}"
              for i in range(0, len(z), 20)))
    return dry * most, share.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    ap.add_argument("--spp", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sun-azimuth", type=float, default=hero.SUN["azimuth"])
    ap.add_argument("--sun-elevation", type=float,
                    default=hero.SUN["elevation"])
    ap.add_argument("--azimuth-from-sun", type=float, default=0.0)
    ap.add_argument("--elevation", type=float, default=5.0)
    ap.add_argument("--fov", type=float, default=70.0)
    ap.add_argument("--haze-depth", type=float, default=0.4)
    ap.add_argument("--haze-height", type=float, default=hero.HAZE_HEIGHT)
    ap.add_argument("--haze-g", type=float, default=hero.HAZE_G)
    ap.add_argument("--exposure", type=float, default=hero.LOOK["exposure"])
    ap.add_argument("--humid", type=Path,
                    help="steam_humidity.py's file: the haze follows its "
                         "relative humidity, with --haze-depth its mean "
                         "vertical optical depth")
    ap.add_argument("--position", type=float, nargs=3,
                    help="the camera, in metres (default: hero.py's)")
    ap.add_argument("--unshadowed", action="store_true",
                    help="light the air as if no cloud shadowed it")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baked = json.loads((Path(hero.HERE) / "cases" / "sky_hero" / "sun.json"
                        ).read_text())
    depth = np.asarray(hero.RAYLEIGH) * hero.RAYLEIGH_HEIGHT \
        + hero.HAZE_DEPTH_OF_SKY
    outer = np.asarray(baked["sun_irradiance"]) * np.exp(
        depth / np.sin(np.radians(hero.SUN["elevation"])))
    sigma, ice, state, view = hero.scene(args.size, periodic=True)
    view = ViewState(
        camera_position=args.position or view.camera_position,
        azimuth=args.sun_azimuth + args.azimuth_from_sun,
        elevation=args.elevation, fov=args.fov,
        output_size=tuple(args.size), render_size=tuple(args.size),
        sun_azimuth=args.sun_azimuth, sun_elevation=args.sun_elevation)
    table = phase_table_from_angles
    pt = PathTracer(periodic=True)
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.zeros((4, 8, 3), np.float32))
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)
    air = dict(rayleigh=hero.RAYLEIGH, rayleigh_height=hero.RAYLEIGH_HEIGHT,
               haze=args.haze_depth / args.haze_height,
               haze_height=args.haze_height, haze_albedo=hero.HAZE_ALBEDO,
               haze_g=args.haze_g, unshadowed=args.unshadowed)
    if args.humid:
        air["haze"], air["haze_field"] = humid_haze(
            args.humid, state, args.haze_depth, args.haze_height)
    r = pt.render(state, view, spp=args.spp, sun_irradiance=outer,
                  seed=args.seed, air=air, sea_slope_variance=0.0289)
    if not r.complete or r.violations:
        raise SystemExit(f"complete {r.complete}, violations {r.violations}")
    print(f"{args.name}: {r.seconds:.0f} s")
    np.save(args.out / f"{args.name}_linear.npy", r.mean.astype(np.float32))
    np.save(args.out / f"{args.name}_cloud.npy",
            (r.scatterings / np.maximum(r.samples, 1)).astype(np.float32))
    from PIL import Image
    look = dict(hero.LOOK, exposure=args.exposure)
    Image.fromarray((tone_map(np.nan_to_num(r.mean), look) * 255 + 0.5
                     ).astype(np.uint8)).save(args.out / f"{args.name}.png")


if __name__ == "__main__":
    sys.exit(main())
