#!/usr/bin/env python
"""What air in the volume costs: the STEAM opening view with and without.

    uv run --extra dev python benchmarking/2026-12-08-air-in-volume/air_cost.py \\
        --out DIR [--spp 2048] [--size 960 720] [--haze 0.02,0.1,0.4]

Renders hero.py's view (tiled, sea with waves) without air, under the baked
sky, and then with air at each haze optical depth, all at the same samples.
For each: seconds of stepping, and the median over a set of pixels of the
standard error over the mean, for the pixels where most paths scatter in
cloud (as the airless render has them) and for clear sky above the horizon.
From those, what the render costs at equal noise in cloud: seconds times
the squared noise, over the airless render's.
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
from cloudyview.soar.uniforms import camera_basis                 # noqa: E402

LUM = hero.LUM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 720))
    ap.add_argument("--haze", default="0.02,0.1,0.4")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sky_dir = Path(hero.HERE) / "cases" / "sky_hero"
    sun = json.loads((sky_dir / "sun.json").read_text())
    sigma, ice, state, view = hero.scene(args.size, periodic=True)
    table = phase_table_from_angles
    pt = PathTracer(periodic=True)
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.load(sky_dir / "sky.npy"))
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)

    # Which pixels look above the horizon.
    w, h = args.size
    forward, right, up = camera_basis(view.azimuth, view.elevation)
    t = np.tan(0.5 * np.radians(view.fov))
    x = (2 * (np.arange(w) + 0.5) / w - 1) * t
    y = (1 - 2 * (np.arange(h) + 0.5) / h) * t / (w / h)
    z = forward[2] + x[None, :] * right[2] + y[:, None] * up[2]
    above = z > 0.02

    base = np.asarray(sun["sun_irradiance"], np.float64)
    depth = np.asarray(hero.RAYLEIGH) * hero.RAYLEIGH_HEIGHT \
        + hero.HAZE_DEPTH_OF_SKY
    outer = base * np.exp(depth / np.sin(np.radians(hero.SUN["elevation"])))
    cases = [("no air, baked sky", None)] + [
        (f"air, haze depth {v}", float(v)) for v in args.haze.split(",")]
    first = None
    for name, haze in cases:
        air = None if haze is None else dict(
            rayleigh=hero.RAYLEIGH, rayleigh_height=hero.RAYLEIGH_HEIGHT,
            haze=haze / hero.HAZE_HEIGHT, haze_height=hero.HAZE_HEIGHT,
            haze_albedo=hero.HAZE_ALBEDO, haze_g=hero.HAZE_G)
        r = pt.render(state, view, spp=args.spp,
                      sun_irradiance=base if air is None else outer, seed=1,
                      air=air, sea_slope_variance=0.0289)
        if not r.complete or r.violations:
            raise SystemExit(f"complete {r.complete}, violations "
                             f"{r.violations}")
        lum = r.mean @ LUM
        if first is None:
            cloud = (r.scatterings > 0.5 * r.samples) & (lum > 0)
            clear = (r.scatterings < 0.01 * r.samples) & above
        rel = r.luminance_se / np.maximum(lum, 1e-30)
        n = float(r.samples.sum(dtype=np.int64))
        noise = float(np.median(rel[cloud]))
        if first is None:
            first = (r.seconds, noise)
        cost = r.seconds * noise ** 2 / (first[0] * first[1] ** 2)
        print(f"{name:22s}: {r.seconds:6.1f} s (x{r.seconds / first[0]:.2f})"
              f", steps a path {r.steps / n:6.1f}, cloud scatterings a path "
              f"{r.scatterings.sum() / n:5.1f}, noise in cloud {noise:.4f}, "
              f"in clear sky {float(np.median(rel[clear])):.4f}; at equal "
              f"noise in cloud x{cost:.2f}", flush=True)
        tag = "none" if haze is None else f"haze{haze}"
        np.save(args.out / f"cost_{tag}_linear.npy", r.mean.astype(np.float32))
        from PIL import Image
        Image.fromarray((tone_map(np.nan_to_num(r.mean), hero.LOOK) * 255
                         + 0.5).astype(np.uint8)).save(
            args.out / f"cost_{tag}.png")


if __name__ == "__main__":
    sys.exit(main())
