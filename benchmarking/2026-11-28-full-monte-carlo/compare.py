#!/usr/bin/env python
"""The WGSL path tracer against a behold reference of the same scene.

    uv run python benchmarking/2026-11-28-full-monte-carlo/compare.py CASE_DIR \\
        [--spp 1024] [--brick 4] [--save]

CASE_DIR is what behold_reference.py wrote. Prints, for luminance: the ratio
of the two images' sums over cloud and over everything; the z score of the
difference per pixel and per 8 x 8 block, against the two standard errors
combined (the reference's from the scatter of its passes, the tracer's from
the scatter of its samples); and the tracer's counters and rate.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar.pathtracer import (PathTracer,          # noqa: E402
                                        phase_table_from_cosines)
from cloudyview.soar.uniforms import SceneState, ViewState    # noqa: E402

LUM = np.array((0.2126, 0.7152, 0.0722))


def load_case(case: Path):
    sc = json.loads((case / "scene.json").read_text())
    sigma = np.load(case / "sigma.npy")
    voxel = (np.array(sc["bmax"]) - np.array(sc["bmin"])) / np.array(sigma.shape)
    state = SceneState(
        bmin=sc["bmin"], bmax=sc["bmax"], dt_view=float(voxel.min()),
        dt_light=float(voxel.min()), periodic=False,
        ocean_enabled=sc["sea_z"] is not None,
        ocean_z=0.0 if sc["sea_z"] is None else sc["sea_z"],
        ocean_reflectance=sc["sea_reflectance"])
    size = tuple(sc["size"])
    view = ViewState(
        camera_position=sc["camera_position"], azimuth=sc["azimuth"],
        elevation=sc["elevation"], fov=sc["fov"], output_size=size,
        render_size=size, sun_azimuth=sc["sun_azimuth"],
        sun_elevation=sc["sun_elevation"])
    return sc, sigma, state, view


def blocks(a, b=8):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b)


def report(name, mine, mine_se, ref, ref_se, cloud):
    diff = mine - ref
    se = np.sqrt(mine_se ** 2 + ref_se ** 2)
    ok = se > 0
    z = diff[ok] / se[ok]
    zb = blocks(diff).sum(axis=(1, 3)) / np.sqrt(
        np.maximum(blocks(se ** 2).sum(axis=(1, 3)), 1e-300))
    zc = diff[cloud & ok] / se[cloud & ok]
    print(f"  {name}: sum ratio all {mine.sum() / ref.sum():.4f}, "
          f"cloud {mine[cloud].sum() / ref[cloud].sum():.4f} "
          f"(+-{np.sqrt((se[cloud] ** 2).sum()) / ref[cloud].sum():.4f})")
    print(f"    per pixel: z mean {z.mean():+.3f}, rms {np.sqrt((z ** 2).mean()):.3f}, "
          f"beyond 5 sigma {np.mean(np.abs(z) > 5) * 100:.3f}%;  "
          f"cloud pixels: z mean {zc.mean():+.3f}, rms {np.sqrt((zc ** 2).mean()):.3f}")
    print(f"    8x8 blocks: z mean {zb.mean():+.3f}, rms {np.sqrt((zb ** 2).mean()):.3f}, "
          f"max |z| {np.abs(zb).max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--brick", type=int, default=4)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--walk", type=int, default=4)
    ap.add_argument("--sun-roulette", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--weight-roulette", type=float, default=0.0)
    ap.add_argument("--lanes", type=int, default=1 << 20)
    ap.add_argument("--sea-range", type=float, default=None,
                    help="metres along a ray that the sea reaches; beyond "
                         "it the tracer sees the horizon's sky, where "
                         "behold, whose sea is 100 box half-widths, sees "
                         "black")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    sc, sigma, state, view = load_case(args.case)
    ref = np.load(args.case / "reference_mean.npy")
    ref_se = np.load(args.case / "reference_se.npy")
    pt = PathTracer()
    mixed = sc.get("mixed_phase", False)
    pt.upload_volume(sigma, brick=args.brick,
                     ice_fraction=(np.load(args.case / "ice_fraction.npy")
                                   if mixed else None))
    # behold's functions as it hands them to Mitsuba: evenly spaced in the
    # cosine. With peak_by_shadow, the rests the same way.
    def table(name):
        return phase_table_from_cosines(np.load(args.case / name))
    rests = {}
    if sc.get("peak_by_shadow"):
        rests = {"liquid_rest": table("phase_rest.npy"),
                 "ice_rest": table("phase_ice_rest.npy") if mixed else None,
                 "peak_share": sc["peak_share"]}
    pt.set_phase(table("phase.npy"), table("phase_ice.npy") if mixed else None,
                 **rests)
    pt.set_sky(np.load(args.case / "sky.npy"))
    r = pt.render(state, view, spp=args.spp,
                  sun_irradiance=sc["sun_irradiance"], albedo=sc["albedo"],
                  shadow_roulette=sc["transmittance_rr"],
                  weight_roulette=args.weight_roulette, seed=args.seed,
                  lanes=args.lanes,
                  sea_range_m=args.sea_range,
                  steps=args.steps, walk=args.walk,
                  sun_roulette=args.sun_roulette)
    n = float(r.samples.sum(dtype=np.int64))
    print(f"{args.case.name}: {args.spp} spp, brick {args.brick}, "
          f"{r.seconds:.2f} s, {n / r.seconds:.3g} paths/s, "
          f"{r.dispatches} dispatches of {r.lanes} lanes, complete {r.complete}, "
          f"violations {r.violations}")
    print(f"  {r.steps / n:.1f} tracker steps a path, "
          f"{r.seconds / r.steps * 1e9:.3f} ns each")
    print(f"  per path: scatterings {r.scatterings.sum() / n:.2f}, "
          f"path tentatives {r.path_tentatives.sum() / n:.2f}, "
          f"shadow tentatives {r.shadow_tentatives.sum() / n:.2f}")
    mine = r.mean @ LUM
    ref_l = ref @ LUM
    cloud = r.scatterings > 0.5 * r.samples       # a scattering every other path
    report("luminance", mine, r.luminance_se, ref_l, ref_se, cloud)
    for c, name in enumerate("RGB"):
        print(f"  {name}: sum ratio all {r.mean[..., c].sum() / ref[..., c].sum():.4f}, "
              f"cloud {r.mean[..., c][cloud].sum() / ref[..., c][cloud].sum():.4f}")
    if args.save:
        np.save(args.case / "wgsl_mean.npy", r.mean)
        np.save(args.case / "wgsl_se.npy", r.luminance_se)
    return 0


if __name__ == "__main__":
    sys.exit(main())
