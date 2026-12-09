#!/usr/bin/env python
"""What the air, and the haze by a field, cost in the sunward view.

    uv run --extra dev python benchmarking/2026-12-08-air-in-volume/humid_cost.py \\
        --humid FILE.nc [--spp 2048]

The view of results.md's humid-haze section (camera at (1000, 0, 12 m), sun
45 degrees high) three ways at equal samples: no air (the sky table left
black, so only the cloud and sea pixels mean anything), uniform haze of
depth 0.2, and haze of the same mean depth following the humidity. For
each: the time, and the median relative standard error of the luminance
over the pixels that show cloud and over those that show clear sky. Which
pixels show cloud comes from the airless render, where only cloud scatters.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from air_views import hero, humid_haze                            # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import ViewState, camera_basis      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humid", type=Path, required=True)
    ap.add_argument("--spp", type=int, default=2048)
    args = ap.parse_args()
    size = (960, 720)
    baked = json.loads((Path(hero.HERE) / "cases" / "sky_hero" / "sun.json"
                        ).read_text())
    depth = np.asarray(hero.RAYLEIGH) * hero.RAYLEIGH_HEIGHT \
        + hero.HAZE_DEPTH_OF_SKY
    outer = np.asarray(baked["sun_irradiance"]) * np.exp(
        depth / np.sin(np.radians(hero.SUN["elevation"])))
    sigma, ice, state, _ = hero.scene(size, periodic=True)
    table = phase_table_from_angles
    pt = PathTracer(periodic=True)
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.zeros((4, 8, 3), np.float32))
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)
    elevation, fov = 12.0, 80.0
    view = ViewState(camera_position=[1000.0, 0.0, 12.0], azimuth=0.0,
                     elevation=elevation, fov=fov, output_size=size,
                     render_size=size, sun_azimuth=20.0, sun_elevation=45.0)
    uniform = dict(rayleigh=hero.RAYLEIGH,
                   rayleigh_height=hero.RAYLEIGH_HEIGHT,
                   haze=0.2 / hero.HAZE_HEIGHT, haze_height=hero.HAZE_HEIGHT,
                   haze_albedo=hero.HAZE_ALBEDO, haze_g=hero.HAZE_G)
    most, share = humid_haze(args.humid, state, 0.2, hero.HAZE_HEIGHT)
    humid = dict(uniform, haze=most, haze_field=share)

    forward, right, up = camera_basis(0.0, elevation)
    t = np.tan(0.5 * np.radians(fov))
    x = (2 * (np.arange(size[0]) + 0.5) / size[0] - 1) * t
    y = (1 - 2 * (np.arange(size[1]) + 0.5) / size[1]) * t * size[1] / size[0]
    above = (forward[2] + x[None, :] * right[2] + y[:, None] * up[2]) > 0.02

    cloud = None
    for name, air in (("no air", None), ("uniform haze", uniform),
                      ("humid haze", humid), ("no air again", None)):
        r = pt.render(state, view, spp=args.spp, sun_irradiance=outer, seed=1,
                      air=air, sea_slope_variance=0.0289)
        if not r.complete or r.violations:
            raise SystemExit(f"complete {r.complete}, violations "
                             f"{r.violations}")
        if cloud is None:
            per_sample = r.scatterings / np.maximum(r.samples, 1)
            cloud = above & (per_sample > 0.5)
            clear = above & (per_sample < 0.005)
            print(f"cloud {cloud.mean():.2f} of the frame, clear sky "
                  f"{clear.mean():.2f}")
        lum = r.mean @ hero.LUM
        rse = r.luminance_se / np.maximum(lum, 1e-12)
        line = (f"{name:13s} {r.seconds:5.1f} s, noise in cloud "
                f"{np.median(rse[cloud]):.4f}")
        if air is not None:
            line += f", in clear sky {np.median(rse[clear]):.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
