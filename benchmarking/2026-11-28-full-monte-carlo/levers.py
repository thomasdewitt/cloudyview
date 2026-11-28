#!/usr/bin/env python
"""The tracer's speed knobs on a demo still: time and noise for each setting.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/levers.py \\
        --demo congestus --sky DIR [--width 480] [--spp 1024] \\
        [--walk 1,4] [--sun-roulette 0,0.3] [--brick 4] [--steps 64]

Renders the demo's still once for every combination of the listed values
and prints, for each: seconds of stepping, tracker steps and tentative
collisions a path, and against the first combination: the ratio of the
summed luminance over cloud pixels with its standard error (a knob must
leave it at 1), the ratio of the summed variance at equal samples, and the
efficiency, 1 / (variance x seconds), which is what a knob is for. The
variance is the samples' own scatter in each pixel, summed over the cloud
pixels of the first combination.
"""

import argparse
import importlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import (SceneState, ViewState,      # noqa: E402
                                      camera_world_origin)

LUM = np.array((0.2126, 0.7152, 0.0722))


def load_still(demo, sky_dir, width, demo_src=REPO / "data" / "demos"):
    """The demo still's field, scene and view as still.py sets them up."""
    import prebake_demos as pb
    spec = next(s for s in pb.DEMOS if s["id"] == demo)
    if spec.get("src") is None:
        spec = dict(spec, src=demo_src)
    still = spec["still"]
    # Without a baked sky, the demo's own sun and no irradiance.
    sun = ({"sun_azimuth": float(spec["sun"]["azimuth"]),
            "sun_elevation": float(spec["sun"]["elevation"])}
           if sky_dir is None
           else json.loads((Path(sky_dir) / "sun.json").read_text()))
    field = pb.load_demo(spec)
    behold = importlib.import_module("cloudyview.behold")
    sigma, ice, geom, _dx, _dy, _dz = behold._prepare_extinction(field)
    half_x, half_y = 0.5 * geom.width_x, 0.5 * geom.width_y
    bmin = [-half_x, -half_y, float(geom.z_bottom)]
    bmax = [half_x, half_y, float(geom.z_bottom + geom.height_z)]
    w0, h0 = still["size"]
    size = (width, int(round(width * h0 / w0)))
    voxel = min((bmax[k] - bmin[k]) / sigma.shape[k] for k in range(3))
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=voxel, dt_light=voxel,
                       periodic=False, ocean_enabled=True, ocean_z=0.0)
    view = ViewState(
        camera_position=[float(v) for v in camera_world_origin(
            still["position"], bmin, bmax)],
        azimuth=still["azimuth"], elevation=still["elevation"],
        fov=still["fov"], output_size=size, render_size=size,
        sun_azimuth=sun["sun_azimuth"], sun_elevation=sun["sun_elevation"])
    return sigma, ice, state, view, sun


def numbers(text, kind):
    return [kind(v) for v in text.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--sky", type=Path, required=True)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--walk", default="4")
    ap.add_argument("--sun-roulette", default="0")
    ap.add_argument("--brick", default="4")
    ap.add_argument("--steps", default="64")
    ap.add_argument("--repeats", type=int, default=2,
                    help="renders of each combination; the fastest is timed")
    args = ap.parse_args()

    sigma, ice, state, view, sun = load_still(args.demo, args.sky, args.width)
    table = phase_table_from_angles
    pt = PathTracer()
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.load(args.sky / "sky.npy"))
    print(f"{args.demo} {view.render_size[0]} x {view.render_size[1]}, "
          f"{args.spp} spp, grid {sigma.shape}")

    first = None
    brick_now = None
    for brick, steps, walk, roulette in itertools.product(
            numbers(args.brick, int), numbers(args.steps, int),
            numbers(args.walk, int), numbers(args.sun_roulette, float)):
        if brick != brick_now:
            pt.upload_volume(sigma, ice_fraction=ice, brick=brick)
            brick_now = brick
        best = None
        for _ in range(args.repeats):
            r = pt.render(state, view, spp=args.spp,
                          sun_irradiance=sun["sun_irradiance"], seed=1,
                          steps=steps, walk=walk, sun_roulette=roulette)
            if best is None or r.seconds < best.seconds:
                best = r
        r = best
        if not r.complete or r.violations:
            raise SystemExit(f"complete {r.complete}, violations "
                             f"{r.violations}")
        n = float(r.samples.sum(dtype=np.int64))
        lum = r.mean @ LUM
        var = r.luminance_se ** 2
        if first is None:
            cloud = r.scatterings > 0.5 * r.samples
            first = (lum, var, r.seconds)
        total, total0 = lum[cloud].sum(), first[0][cloud].sum()
        v, v0 = var[cloud].sum(), first[1][cloud].sum()
        rel = np.median(r.luminance_se[cloud] / lum[cloud])
        print(f"brick {brick} steps {steps:3d} walk {walk:2d} "
              f"sun roulette {roulette:4g}: {r.seconds:6.2f} s, "
              f"{n / r.seconds:.3g} paths/s, "
              f"steps a path {r.steps / n:7.1f} "
              f"({r.seconds / r.steps * 1e9:.3f} ns), "
              f"scatterings {r.scatterings.sum() / n:6.1f}, "
              f"tentatives path {r.path_tentatives.sum() / n:6.1f} "
              f"shadow {r.shadow_tentatives.sum() / n:6.1f} | "
              f"cloud sum {total / total0:.4f} "
              f"+-{np.sqrt(v + v0) / total0:.4f}, "
              f"variance x{v / v0:.3f}, median rel se {rel:.4f}, "
              f"efficiency x{(v0 * first[2]) / (v * r.seconds):.2f}",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
