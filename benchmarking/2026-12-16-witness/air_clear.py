#!/usr/bin/env python
"""witness's clear sky against the path tracer's: an empty tiled field in
air (molecules, and haze of optical depth 0.3 at 60 % humidity), no sea, the
sun at 35 degrees, seen from a few heights in a few directions.

    uv run --extra dev python benchmarking/2026-12-16-witness/air_clear.py \\
        --out temp/witness-2026-12-16/air-clear [--spp 4096]

Prints the air's grid's noise per cell (the standard error of a cell's
luminance over its own, median and 99th percentile, and the rms spread of
the columns of a level about their mean), then, per view, the sums of the two pictures' luminance and per channel,
and their ratio in bands of elevation and of angle from the sun (the disc
and two pixels about it left out); writes numbers.json and the pictures
(.npy) to --out. --haze-tau and --haze-g change the haze, for measuring.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from cloudyview import atmosphere, scattering
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker
from cloudyview.soar.lightmarch import LightMarcher
from cloudyview.soar.pathtracer import SUN_HALF_ANGLE_DEG, PathTracer
from cloudyview.soar.uniforms import SceneState, ViewState, camera_basis

SUN_AZ, SUN_EL = 150.0, 35.0
SHAPE = (16, 16, 8)
VOXEL = 50.0
FLOOR = 1000.0
SIZE = (160, 120)
E = (1.0, 1.0, 1.0)
# (name, camera height m, azimuth, elevation, fov)
VIEWS = [
    ("low-antisolar", 200.0, SUN_AZ + 180.0, 12.0, 90.0),
    ("low-solar", 200.0, SUN_AZ, 20.0, 90.0),
    ("low-up", 200.0, SUN_AZ + 90.0, 70.0, 90.0),
    ("high-antisolar", 3000.0, SUN_AZ + 180.0, -5.0, 90.0),
    ("high-down", 3000.0, SUN_AZ + 90.0, -60.0, 90.0),
    ("ten-km-horizon", 10000.0, SUN_AZ + 90.0, 0.0, 90.0),
]


def air(haze_tau=0.3, haze_g=atmosphere.HAZE_G):
    return atmosphere.Air(haze_dry=haze_tau / atmosphere.HAZE_HEIGHT_M
                          / float(atmosphere.haze_growth(0.6)),
                          relative_humidity=0.6, haze_g=haze_g)


def ray_dirs(view: ViewState) -> np.ndarray:
    """Each pixel centre's direction, as the shaders aim a camera ray."""
    fwd, right, up = camera_basis(view.azimuth, view.elevation)
    w, h = view.output_size
    t = math.tan(math.radians(0.5 * view.fov))
    x = (2.0 * (np.arange(w) + 0.5) / w - 1.0) * t
    y = (1.0 - 2.0 * (np.arange(h) + 0.5) / h) * t / (w / h)
    d = (fwd[None, None] + x[None, :, None] * right[None, None]
         + y[:, None, None] * up[None, None])
    return d / np.linalg.norm(d, axis=2, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spp", type=int, default=4096)
    ap.add_argument("--photons", type=int, default=1 << 25)
    ap.add_argument("--haze-tau", type=float, default=0.3)
    ap.add_argument("--haze-g", type=float, default=atmosphere.HAZE_G)
    ap.add_argument("--tile-m", type=float, default=SHAPE[0] * VOXEL,
                    help="the tile's side (m): wider gives the air's grid "
                         "more columns")
    ap.add_argument("--views", default=None,
                    help="comma-separated names of the views to render")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = air(args.haze_tau, args.haze_g)
    p = scattering.liquid()
    sigma = np.zeros(SHAPE, np.float32)
    bmin = (0.0, 0.0, FLOOR)
    bmax = (args.tile_m, args.tile_m, FLOOR + SHAPE[2] * VOXEL)
    state = SceneState(bmin=list(bmin), bmax=list(bmax), dt_view=0.5 * VOXEL,
                       dt_light=0.5 * VOXEL, periodic=True,
                       ocean_enabled=False)

    pt = PathTracer(periodic=True)
    pt.upload_volume(sigma)
    pt.set_phase(p)

    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=True)
    baker = LightBaker(field)
    light = baker.bake(sun_azimuth=SUN_AZ, sun_elevation=SUN_EL,
                       sun_irradiance=E, liquid=p, air=a,
                       photons=args.photons, rounds=8)
    march = LightMarcher(baker, light, liquid=p)
    lum = light.air_grid @ LUM
    rel = light.air_grid_se / np.maximum(lum, 1e-30)
    out = {"bake_s": light.stats["sun"]["seconds"],
           "leaving": light.stats["sun"]["leaving"],
           "grid": {"dims": list(light.air_grid.shape[:3]),
                    "cell_m": list(light.air_grid_cell),
                    "noise_median": float(np.median(rel)),
                    "noise_99": float(np.quantile(rel, 0.99)),
                    # The spread over each level's columns, over the profile.
                    "spread_rms": float(np.sqrt(np.mean(
                        (lum / lum.mean(axis=(0, 1)) - 1) ** 2)))},
           "views": {}}
    print(f"grid {out['grid']}", flush=True)
    print(f"bake {out['bake_s']:.1f} s; leaving {out['leaving']}",
          flush=True)
    sun = np.array(camera_basis(SUN_AZ, SUN_EL)[0])
    for name, z, az, el, fov in VIEWS:
        if args.views and name not in args.views.split(","):
            continue
        view = ViewState(camera_position=[400.0, 400.0, z], azimuth=az % 360,
                         elevation=el, fov=fov, output_size=SIZE,
                         render_size=SIZE, sun_azimuth=SUN_AZ,
                         sun_elevation=SUN_EL)
        r = pt.render(state, view, spp=args.spp, air=a, sun_irradiance=E,
                      seed=11)
        if not r.complete or r.violations:
            raise SystemExit(f"{name}: the tracer did not finish cleanly")
        m = march.render(view, sub=4)
        d = ray_dirs(view)
        angle = np.degrees(np.arccos(np.clip(d @ sun, -1, 1)))
        keep = angle > SUN_HALF_ANGLE_DEG + 2.0 * fov / SIZE[0]
        t, w = r.mean, m.radiance.astype(np.float64)
        np.save(args.out / f"{name}_tracer.npy", t)
        np.save(args.out / f"{name}_witness.npy", w)
        lt, lw = t @ LUM, w @ LUM
        noise = float(np.median(r.luminance_se[keep]
                                / np.maximum(lt[keep], 1e-30)))
        sums = (w[keep].sum(axis=0) / t[keep].sum(axis=0)).tolist()
        elev = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
        bands = {}
        for lo, hi in ((-90, -30), (-30, -5), (-5, 0), (0, 5), (5, 15),
                       (15, 40), (40, 90)):
            b = keep & (elev >= lo) & (elev < hi)
            if b.sum() > 20:
                bands[f"{lo}..{hi}"] = [int(b.sum()),
                                        float(lw[b].sum() / lt[b].sum())]
        around = {}
        for lo, hi in ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0),
                       (20.0, 45.0), (45.0, 90.0), (90.0, 180.0)):
            b = keep & (angle >= lo) & (angle < hi)
            if b.sum() > 20:
                around[f"{lo:g}..{hi:g}"] = [int(b.sum()),
                                             float(lw[b].sum() / lt[b].sum())]
        out["views"][name] = {
            "sun_angle_bands": around,
            "tracer_s": r.seconds, "march_s": m.seconds,
            "tracer_noise": noise,
            "sum_ratio_lum": float(lw[keep].sum() / lt[keep].sum()),
            "sum_ratio_rgb": sums, "elevation_bands": bands,
            "pixel_ratio_5_50_95": np.quantile(
                (lw / np.maximum(lt, 1e-30))[keep], [0.05, 0.5, 0.95]).tolist()}
        v = out["views"][name]
        print(f"{name}: tracer {r.seconds:.1f} s (noise {noise:.3f}), march "
              f"{m.seconds:.2f} s; witness/tracer luminance "
              f"{v['sum_ratio_lum']:.3f}, rgb "
              + " ".join(f"{x:.3f}" for x in sums)
              + "; pixels 5/50/95% "
              + " ".join(f"{x:.3f}" for x in v["pixel_ratio_5_50_95"]),
              flush=True)
        for k, (n, ratio) in bands.items():
            print(f"    elevation {k:>8}: {n:6d} px  {ratio:.3f}")
        for k, (n, ratio) in around.items():
            print(f"    from the sun {k:>8} deg: {n:6d} px  {ratio:.3f}")
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
