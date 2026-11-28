#!/usr/bin/env python
"""A soar demo's still, path traced by the WGSL tracer.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/still.py \\
        --demo stratified --sky DIR --out DIR [--spp 1024] [--width 1920]

The camera, field of view, sun and look are the demo still's
(tools/prebake_demos.py and the shipped meta.json). The field is the one
the demo baker loads, prepared as behold prepares it (the same extinction,
the same z crop, the same box, the ice's share of the extinction), one box
with clear air around it. The phase functions are cloudyview.phase's: both
on their own angle grids, the ice forward. --sky is what bake_sky.py wrote
for this demo's sun.

The forward peak is gathered by the shadow rays (the top of pathtrace.wgsl
says how, and what it approximates). --exact follows the peak literally
instead, with a share of scattered directions aimed at the sun and no
throughput roulette: unbiased, and many times the samples for the same
noise.

Writes <demo>_mc_linear.npy, <demo>_mc_se.npy (the standard error of the
luminance), <demo>_mc.png (the still's tone map) and <demo>_mc.json.
"""

import argparse
import importlib
import json
import sys
import time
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
TONE_MAP_SHOULDER = 0.35          # cloudyview/soar/shader/tonemap.wgsl


def tone_map(hdr, look):
    """cloudyview/soar/shader/tonemap.wgsl's tone_map, in numpy."""
    e = np.asarray(hdr, np.float64) * look["exposure"]
    w2 = look["white_point"] ** 2
    per = e * (1.0 + e / w2) / (1.0 + e)
    y = e @ LUM
    chroma = e * ((1.0 + y / w2) / (1.0 + y))[..., None]
    t = np.clip((y - 1.0) / 2.0, 0.0, 1.0)
    k = TONE_MAP_SHOULDER * t * t * (3.0 - 2.0 * t)
    m = per + (chroma - per) * k[..., None]
    enc = np.clip(m, 0.0, 1.0) ** (1.0 / look["gamma"])
    return np.clip(0.5 + (enc - 0.5) * look["contrast"], 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--sky", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demo-src", type=Path, default=REPO / "data" / "demos")
    ap.add_argument("--meta-dir", type=Path,
                    default=REPO / "web" / "soar" / "demos")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--brick", type=int, default=4)
    ap.add_argument("--weight-roulette", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lanes", type=int, default=1 << 20)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--liquid-only", action="store_true",
                    help="scatter the ice with the liquid phase function")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import prebake_demos as pb
    from PIL import Image
    spec = next(s for s in pb.DEMOS if s["id"] == args.demo)
    if spec.get("src") is None:
        spec = dict(spec, src=args.demo_src)
    still = spec["still"]
    look = json.loads((args.meta_dir / args.demo / "meta.json").read_text()
                      )["still"]["look"]
    sun = json.loads((args.sky / "sun.json").read_text())
    want = (float(spec["sun"]["azimuth"]), float(spec["sun"]["elevation"]))
    if (sun["sun_azimuth"], sun["sun_elevation"]) != want:
        raise SystemExit(f"--sky was baked for the sun at "
                         f"{sun['sun_azimuth']}, {sun['sun_elevation']}; "
                         f"{args.demo}'s is at {want[0]}, {want[1]}")

    t0 = time.perf_counter()
    field = pb.load_demo(spec)
    behold = importlib.import_module("cloudyview.behold")
    sigma, ice, geom, _dx, _dy, _dz = behold._prepare_extinction(field)
    del field
    if args.liquid_only:
        ice = None
    half_x, half_y = 0.5 * geom.width_x, 0.5 * geom.width_y
    bmin = [-half_x, -half_y, float(geom.z_bottom)]
    bmax = [half_x, half_y, float(geom.z_bottom + geom.height_z)]
    w0, h0 = still["size"]
    size = (args.width, int(round(args.width * h0 / w0)))
    voxel = min((bmax[k] - bmin[k]) / sigma.shape[k] for k in range(3))
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=voxel, dt_light=voxel,
                       periodic=False, ocean_enabled=True, ocean_z=0.0)
    view = ViewState(
        camera_position=[float(v) for v in camera_world_origin(
            still["position"], bmin, bmax)],
        azimuth=still["azimuth"], elevation=still["elevation"],
        fov=still["fov"], output_size=size, render_size=size,
        sun_azimuth=want[0], sun_elevation=want[1])
    print(f"{args.demo}: grid {sigma.shape}, box {bmin} .. {bmax}, "
          f"ice {'none' if ice is None else f'{float(np.mean(ice > 0)):.3f} of cells'}, "
          f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    pt = PathTracer()
    t0 = time.perf_counter()
    pt.upload_volume(sigma, ice_fraction=ice, brick=args.brick)
    del sigma, ice
    table = phase_table_from_angles
    if args.exact:
        pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()))
    else:
        pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                     liquid_rest=table(*phase.liquid_rest()),
                     ice_rest=table(*phase.ice_rest()),
                     peak_share=phase.PEAK_SHARE)
    pt.set_sky(np.load(args.sky / "sky.npy"))
    print(f"  uploaded in {time.perf_counter() - t0:.0f} s; "
          f"{pt.empty_fraction:.3f} of bricks empty", flush=True)

    last = [0.0]

    def progress(samples, lanes, seconds):
        if seconds - last[0] >= 30.0:
            last[0] = seconds
            print(f"  {seconds:6.0f} s: {samples / (size[0] * size[1]):8.1f} "
                  "spp on average", flush=True)

    r = pt.render(state, view, spp=args.spp,
                  sun_irradiance=sun["sun_irradiance"],
                  weight_roulette=0.0 if args.exact else args.weight_roulette,
                  aim=0.3 if args.exact else 0.0, seed=args.seed,
                  lanes=args.lanes,
                  time_limit_s=args.time_limit, progress=progress)
    n = int(r.samples.sum(dtype=np.int64))
    lum = r.mean @ LUM
    cloud = r.scatterings > 0.5 * r.samples
    with np.errstate(invalid="ignore", divide="ignore"):
        rse = np.where(lum > 0, r.luminance_se / lum, 0.0)
    info = {
        "demo": args.demo, "size": list(size), "spp": args.spp,
        "complete": r.complete, "seconds": r.seconds,
        "paths": n, "paths_per_second": n / r.seconds,
        "scatterings_per_path": float(r.scatterings.sum()) / n,
        "path_tentatives_per_path": float(r.path_tentatives.sum()) / n,
        "shadow_tentatives_per_path": float(r.shadow_tentatives.sum()) / n,
        "steps_per_path": r.steps / n,
        "nanoseconds_per_step": r.seconds / r.steps * 1e9,
        "violations": r.violations, "cloud_pixels": float(cloud.mean()),
        "cloud_rse_median": float(np.median(rse[cloud])) if cloud.any() else None,
        "cloud_rse_p90": float(np.percentile(rse[cloud], 90)) if cloud.any() else None,
        "look": look, "sun": sun, "brick": args.brick,
        "weight_roulette": args.weight_roulette,
        "forward_peak": ("followed literally, aim 0.3" if args.exact else
                         f"through the shadow rays, share {phase.PEAK_SHARE}"),
        "phase": "cloudyview.phase (angle grids; ice forward)"
                 + ("; ice scattered as liquid" if args.liquid_only else ""),
    }
    stem = args.out / f"{args.demo}_mc"
    np.save(f"{stem}_linear.npy", r.mean.astype(np.float32))
    np.save(f"{stem}_se.npy", r.luminance_se.astype(np.float32))
    Image.fromarray((tone_map(np.nan_to_num(r.mean), look) * 255 + 0.5
                     ).astype(np.uint8)).save(f"{stem}.png")
    Path(f"{stem}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in (
        "seconds", "paths_per_second", "scatterings_per_path",
        "violations", "complete", "cloud_rse_median", "cloud_rse_p90")}))


if __name__ == "__main__":
    main()
