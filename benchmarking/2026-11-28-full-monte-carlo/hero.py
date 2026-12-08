#!/usr/bin/env python
"""The STEAM paper's opening picture, path traced.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/hero.py \\
        --out DIR [--size 960 720] [--spp 1024] [--exposure E]

The view of turbulon-analysis/small-domain/scripts/render_witness_views.sh's
"Introductory image" (witness_small_c002_s0100_into_sun.png): the parent
grid of runs/small-domain/small_c002_s0100.nc, the camera low over the sea
looking into the sun, the sun at azimuth 20, elevation 55. The sky is
behold's for that sun (bake_sky.py, cases/sky_hero); the nest is left out.

Writes hero_linear.npy, hero_se.npy and hero.png (soar's tone map at the
witness render's gamma and white point; --exposure where the witness
render's own does not suit, the two renderers' radiances not being on one
scale).
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import cloudyview as cv                                           # noqa: E402
from still import tone_map                                        # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import (SceneState, ViewState,      # noqa: E402
                                      camera_world_origin)

FIELD = Path.home() / ("code-and-data/turbulon-analysis/runs/small-domain/"
                       "small_c002_s0100.nc")
CAMERA = dict(position=(0.911461519518, -0.536014667707, -0.993581514763),
              azimuth=148.56, elevation=28.88, fov=100.0)
# The script renders the view with the sun at azimuth 20, elevation 55; the
# picture in the paper has it in the frame. Its disc sits where a sun at
# this azimuth and elevation falls (measured off the picture, and a witness
# render with it matches).
SUN = dict(azimuth=126.9, elevation=53.1)
LOOK = dict(exposure=3.86376735762, gamma=1.66, white_point=15.0,
            contrast=1.0)
LUM = np.array((0.2126, 0.7152, 0.0722))
# The air, for --air (the top of pathtrace.wgsl): the molecules' extinction
# at sea level in red, green and blue (m^-1; Hillaire 2020's values, at 680,
# 550 and 440 nm) and the two scale heights (m). The haze scatters forward
# (g) and absorbs a little.
RAYLEIGH = (5.802e-6, 13.558e-6, 33.1e-6)
RAYLEIGH_HEIGHT = 8000.0
HAZE_HEIGHT = 1500.0
HAZE_ALBEDO = 0.95
HAZE_G = 0.76
# The haze's vertical optical depth at which the sun's beam at sea level is
# taken to be the baked sky's own: its irradiance above the atmosphere is
# the baked one divided by the transmittance of this much air.
HAZE_DEPTH_OF_SKY = 0.1


def scene(size, *, periodic):
    """The field as behold prepares it, and the hero's scene and view."""
    field = cv.load(FIELD, dataset_group="parent")
    behold = importlib.import_module("cloudyview.behold")
    sigma, ice, geom, _dx, _dy, _dz = behold._prepare_extinction(field)
    half_x, half_y = 0.5 * geom.width_x, 0.5 * geom.width_y
    bmin = [-half_x, -half_y, float(geom.z_bottom)]
    bmax = [half_x, half_y, float(geom.z_bottom + geom.height_z)]
    voxel = min((bmax[k] - bmin[k]) / sigma.shape[k] for k in range(3))
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=voxel, dt_light=voxel,
                       periodic=periodic, ocean_enabled=True, ocean_z=0.0)
    view = ViewState(
        camera_position=[float(v) for v in camera_world_origin(
            CAMERA["position"], bmin, bmax)],
        azimuth=CAMERA["azimuth"], elevation=CAMERA["elevation"],
        fov=CAMERA["fov"], output_size=tuple(size), render_size=tuple(size),
        sun_azimuth=SUN["azimuth"], sun_elevation=SUN["elevation"])
    return sigma, ice, state, view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--exposure", type=float, default=LOOK["exposure"])
    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--sea-slope-variance", type=float, default=0.0289,
                    help="the sea's total mean square slope (0.0289: Cox "
                         "and Munk at 5 m/s, the march's glint); 0 for the "
                         "matte sea")
    ap.add_argument("--air", action="store_true",
                    help="put the air in the scene, molecules and haze, in "
                         "place of the baked sky")
    ap.add_argument("--haze-depth", type=float, default=HAZE_DEPTH_OF_SKY,
                    help="with --air: the haze's vertical optical depth")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="hero")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sky_dir = HERE / "cases" / "sky_hero"
    sun = json.loads((sky_dir / "sun.json").read_text())
    if (sun["sun_azimuth"], sun["sun_elevation"]) != (SUN["azimuth"],
                                                      SUN["elevation"]):
        raise SystemExit("cases/sky_hero was baked for another sun")
    sigma, ice, state, view = scene(args.size, periodic=args.periodic)
    table = phase_table_from_angles
    pt = PathTracer(periodic=args.periodic) if args.periodic else PathTracer()
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.load(sky_dir / "sky.npy"))
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)
    irradiance = np.asarray(sun["sun_irradiance"], np.float64)
    air = None
    if args.air:
        air = dict(rayleigh=RAYLEIGH, rayleigh_height=RAYLEIGH_HEIGHT,
                   haze=args.haze_depth / HAZE_HEIGHT,
                   haze_height=HAZE_HEIGHT, haze_albedo=HAZE_ALBEDO,
                   haze_g=HAZE_G)
        depth = (np.asarray(RAYLEIGH) * RAYLEIGH_HEIGHT + HAZE_DEPTH_OF_SKY)
        irradiance = irradiance * np.exp(
            depth / np.sin(np.radians(SUN["elevation"])))
        print(f"box z {state.bmin[2]:.0f} to {state.bmax[2]:.0f} m, "
              f"{state.bmax[0] - state.bmin[0]:.0f} m wide; camera at "
              f"{np.round(view.camera_position)}; sun above the air "
              f"{np.round(irradiance, 3)} (baked, at the sea: "
              f"{np.round(sun['sun_irradiance'], 3)})")
    r = pt.render(state, view, spp=args.spp, sun_irradiance=irradiance,
                  seed=args.seed, air=air,
                  sea_slope_variance=args.sea_slope_variance or None)
    if not r.complete or r.violations:
        raise SystemExit(f"complete {r.complete}, violations {r.violations}")
    n = float(r.samples.sum(dtype=np.int64))
    cloud = (r.scatterings > 0.5 * r.samples) & ((r.mean @ LUM) > 0)
    print(f"{args.size[0]} x {args.size[1]}, {args.spp} spp: {r.seconds:.0f} s"
          f", {r.scatterings.sum() / n:.1f} scatterings a path, cloud noise "
          f"{float(np.median((r.luminance_se / (r.mean @ LUM))[cloud])):.3f}")
    np.save(args.out / f"{args.name}_linear.npy", r.mean.astype(np.float32))
    np.save(args.out / f"{args.name}_se.npy",
            r.luminance_se.astype(np.float32))
    from PIL import Image
    look = dict(LOOK, exposure=args.exposure)
    Image.fromarray((tone_map(np.nan_to_num(r.mean), look) * 255 + 0.5
                     ).astype(np.uint8)).save(args.out / f"{args.name}.png")
    print(f"wrote {args.out / (args.name + '.png')}")


if __name__ == "__main__":
    sys.exit(main())
