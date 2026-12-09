#!/usr/bin/env python
"""Where in the STEAM opening field light shafts show: a search over views.

    uv run --extra dev python benchmarking/2026-12-08-air-in-volume/ray_search.py \\
        --humid FILE.nc [--haze-depth 0.2]

For each candidate (camera place, sun azimuth and elevation; the camera
looks along +y from 12 m above the sea) two small renders: the scene, and
the scene with the air lit as if no cloud shadowed it. Their ratio is the
shadow in the air alone. A third, without air, says which pixels show
cloud. A view's score is the streaks in that ratio across
the pixels that show clear sky: the rms of the ratio (smoothed over 9
pixels) about its own mean over 41, since a shaft is a shadow with sky
behind it and lit air beside it. The ratio's 10th to 90th percentile range
is printed too; it is large for a sky that is evenly dimmed.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import air_views                                                  # noqa: E402
from air_views import hero, humid_haze                            # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import ViewState, camera_basis      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humid", type=Path, required=True)
    ap.add_argument("--haze-depth", type=float, default=0.2)
    ap.add_argument("--spp", type=int, default=512)
    args = ap.parse_args()
    size = (480, 360)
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
    most, share = humid_haze(args.humid, state, args.haze_depth,
                             hero.HAZE_HEIGHT)
    air = dict(rayleigh=hero.RAYLEIGH, rayleigh_height=hero.RAYLEIGH_HEIGHT,
               haze=most, haze_height=hero.HAZE_HEIGHT,
               haze_albedo=hero.HAZE_ALBEDO, haze_g=hero.HAZE_G,
               haze_field=share)
    elevation, fov = 12.0, 80.0
    forward, right, up = camera_basis(0.0, elevation)
    t = np.tan(0.5 * np.radians(fov))
    x = (2 * (np.arange(size[0]) + 0.5) / size[0] - 1) * t
    y = (1 - 2 * (np.arange(size[1]) + 0.5) / size[1]) * t * size[1] / size[0]
    above = (forward[2] + x[None, :] * right[2] + y[:, None] * up[2]) > 0.03
    rows = []
    for cam_x, cam_y, sun_az, sun_el in itertools.product(
            (1000.0, 3000.0, 5000.0, 7000.0), (-4800.0, 0.0), (0.0, 20.0),
            (15.0, 30.0, 45.0)):
        view = ViewState(camera_position=[cam_x, cam_y, 12.0], azimuth=0.0,
                         elevation=elevation, fov=fov, output_size=size,
                         render_size=size, sun_azimuth=sun_az,
                         sun_elevation=sun_el)
        pair = [pt.render(state, view, spp=args.spp, sun_irradiance=outer,
                          seed=1, air=dict(air, unshadowed=flag),
                          sea_slope_variance=0.0289) for flag in (False, True)]
        lum = [uniform_filter(r.mean @ hero.LUM, 9) for r in pair]
        ratio = lum[0] / np.maximum(lum[1], 1e-9)
        # Where the camera sees cloud: without air only a ray that meets
        # cloud scatters at all.
        bare = pt.render(state, view, spp=32, sun_irradiance=(0, 0, 0),
                         seed=1, sea_slope_variance=0.0289)
        cloudy = uniform_filter(
            bare.scatterings / np.maximum(bare.samples, 1), 9)
        clear = above & (cloudy < 0.02) & (lum[1] < 3.0)
        if clear.sum() < 2000:
            continue
        lo, mid, hi = np.percentile(ratio[clear], [10, 50, 90])
        streaks = float((ratio / uniform_filter(ratio, 41) - 1)[clear].std())
        rows.append((streaks, cam_x, cam_y, sun_az, sun_el,
                     clear.mean(), lo, mid, hi))
        print(f"camera ({cam_x:5.0f}, {cam_y:5.0f}) sun az {sun_az:3.0f} el "
              f"{sun_el:2.0f}: clear sky {clear.mean():.2f} of the frame, "
              f"shadow ratio 10/50/90%: {lo:.2f} {mid:.2f} {hi:.2f}, "
              f"streaks {100 * streaks:.1f}%",
              flush=True)
    print("best:")
    for row in sorted(rows, reverse=True)[:5]:
        print("  streaks %.3f: camera (%.0f, %.0f) sun az %.0f el %.0f, clear "
              "%.2f" % row[:6])


if __name__ == "__main__":
    sys.exit(main())
