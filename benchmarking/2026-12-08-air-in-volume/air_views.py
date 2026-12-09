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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarking" / "2026-11-28-full-monte-carlo"))
import hero                                                       # noqa: E402
from still import tone_map                                        # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import ViewState                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    ap.add_argument("--spp", type=int, default=4096)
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
        camera_position=view.camera_position,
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
    r = pt.render(state, view, spp=args.spp, sun_irradiance=outer, seed=1,
                  air=air, sea_slope_variance=0.0289)
    if not r.complete or r.violations:
        raise SystemExit(f"complete {r.complete}, violations {r.violations}")
    print(f"{args.name}: {r.seconds:.0f} s")
    np.save(args.out / f"{args.name}_linear.npy", r.mean.astype(np.float32))
    from PIL import Image
    look = dict(hero.LOOK, exposure=args.exposure)
    Image.fromarray((tone_map(np.nan_to_num(r.mean), look) * 255 + 0.5
                     ).astype(np.uint8)).save(args.out / f"{args.name}.png")


if __name__ == "__main__":
    sys.exit(main())
