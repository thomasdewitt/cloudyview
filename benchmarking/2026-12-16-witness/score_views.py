#!/usr/bin/env python
"""witness against November's path tracer: a demo's opening view.

    uv run --extra dev python benchmarking/2026-12-16-witness/score_views.py \\
        --demo congestus --out DIR [--photons 2**29] [--width 1920]

November's comparison (benchmarking/2026-11-28-full-monte-carlo/
compare_views.py, in the checkout where it ran) saved the path tracer's
picture at 1024 samples a pixel, 1_full-monte-carlo.npy, and the scores of
its marches. This bakes witness's light for the same scene (the old grey
phase tables with an albedo of 0.9999, the demo's sky table and sun, one
open box, a black sea), marches the same view, and scores it the way
November scored its marches, over the same cloud pixels.

November did not save its cloud mask (paths that scattered at least every
other time). It is rebuilt here as the pixels whose mean optical depth
along the march's rays passes a threshold, chosen so that the mask covers
the share of the picture November's did; November's own scores of its
"2_offline-cache_b" picture, recomputed with that mask from its saved
file, say how good a stand-in it is.

--november is November's compare/<demo> directory; --main is the checkout
whose data/demos and benchmarking/2026-11-28-full-monte-carlo/cases hold
the fields and the sky tables (neither is in git).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from cloudyview import phase, scattering                          # noqa: E402
from cloudyview.soar.lightbake import (LUM, BakedLight,           # noqa: E402
                                       FieldOnDevice, LightBaker)
from cloudyview.soar.lightmarch import LightMarcher               # noqa: E402
from cloudyview.soar.uniforms import ViewState, camera_world_origin  # noqa

ALBEDO = 0.9999         # November's tracer's default


def grey(angles_values):
    """November's grey table: the same function in three channels,
    normalised to 1 over the sphere (phase.ice_phase() is IceP11's, which
    integrates to 4 pi; November's tracer normalised what it was given)."""
    angles, values = angles_values
    angles = np.asarray(angles, np.float64)
    values = np.asarray(values, np.float64)
    x = 2.0 * np.sin(0.5 * np.radians(angles)) ** 2
    values = values / scattering.sphere_integral(x, values)
    return scattering.PhaseFunction(
        angles, np.repeat(values[:, None], 3, axis=1),
        np.full(3, 1.0 - ALBEDO))


def load_still(demo, sky_dir, width, demo_src):
    """levers.load_still, without its tracer imports."""
    import importlib
    import prebake_demos as pb
    spec = next(s for s in pb.DEMOS if s["id"] == demo)
    if spec.get("src") is None:
        spec = dict(spec, src=demo_src)
    still = spec["still"]
    sun = json.loads((Path(sky_dir) / "sun.json").read_text())
    field = pb.load_demo(spec)
    behold = importlib.import_module("cloudyview.behold")
    sigma, ice, geom, _dx, _dy, _dz = behold._prepare_extinction(field)
    half_x, half_y = 0.5 * geom.width_x, 0.5 * geom.width_y
    bmin = [-half_x, -half_y, float(geom.z_bottom)]
    bmax = [half_x, half_y, float(geom.z_bottom + geom.height_z)]
    w0, h0 = still["size"]
    size = (width, int(round(width * h0 / w0)))
    view = ViewState(
        camera_position=[float(v) for v in camera_world_origin(
            still["position"], bmin, bmax)],
        azimuth=still["azimuth"], elevation=still["elevation"],
        fov=still["fov"], output_size=size, render_size=size,
        sun_azimuth=sun["sun_azimuth"], sun_elevation=sun["sun_elevation"])
    return sigma, ice, bmin, bmax, view, sun


def scores(lum, lum_mc, cloud):
    ratio = lum[cloud] / lum_mc[cloud]
    logs = np.log(np.maximum(ratio, 1e-6))
    return {
        "sum_ratio": float(lum[cloud].sum() / lum_mc[cloud].sum()),
        "pixel_ratio_5_50_95": [float(v) for v in np.quantile(
            ratio, (0.05, 0.5, 0.95))],
        "rms_log_ratio": float(np.sqrt(np.mean((logs - logs.mean()) ** 2))),
        "correlation": float(np.corrcoef(lum[cloud], lum_mc[cloud])[0, 1]),
    }


def line(name, m):
    q = m["pixel_ratio_5_50_95"]
    return (f"  {name:34s} sum {m['sum_ratio']:.3f}, pixels 5/50/95% "
            f"{q[0]:.2f} {q[1]:.2f} {q[2]:.2f}, rms log "
            f"{m['rms_log_ratio']:.3f}, correlation {m['correlation']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--november", type=Path, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--photons", type=int, default=1 << 29)
    ap.add_argument("--sky-photons", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--light", type=Path, default=None,
                    help="a light.npz from an earlier run: march it, no bake")
    args = ap.parse_args()
    demo = args.demo
    nov = args.november or (args.main / "temp/renders-2026-11-28/compare"
                            / demo)
    sky_dir = (args.main / "benchmarking/2026-11-28-full-monte-carlo/cases"
               / f"sky_{demo}")
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, ice, bmin, bmax, view, sun = load_still(
        demo, sky_dir, args.width, args.main / "data" / "demos")
    sky = np.load(sky_dir / "sky.npy")
    sun_rgb = np.asarray(sun["sun_irradiance"], np.float64)
    liquid, icep = grey(phase.liquid_phase()), grey(phase.ice_phase())
    mc = np.load(nov / "1_full-monte-carlo.npy").astype(np.float64)
    if mc.shape[:2] != tuple(view.output_size)[::-1]:
        raise SystemExit(f"November's picture is {mc.shape}, the view "
                         f"{view.output_size}")
    print(f"{demo}: field {sigma.shape}, view {view.output_size}", flush=True)

    t = time.perf_counter()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=False,
                          ice_fraction=ice)
    upload_s = time.perf_counter() - t
    del sigma
    t = time.perf_counter()
    baker = LightBaker(field)
    majorant_s = time.perf_counter() - t
    if args.light is not None:
        light = BakedLight.load(args.light)
    else:
        light = baker.bake(
            sun_azimuth=sun["sun_azimuth"],
            sun_elevation=sun["sun_elevation"], sun_irradiance=sun_rgb,
            liquid=liquid, ice=icep if ice is not None else None, sky=sky,
            photons=args.photons, sky_photons=args.sky_photons,
            rounds=args.rounds)
        light.save(args.out / "light.npz")
    st = light.stats
    print(f"  bake: sun {st['sun']['seconds']:.1f} s "
          f"({st['sun']['events'] / st['sun']['photons']:.0f} events a "
          f"photon), sky {st['sky']['seconds']:.1f} s; violations "
          f"{st['sun']['violations'] + st['sky']['violations']}, cut "
          f"{st['sun']['cut'] + st['sky']['cut']}", flush=True)
    inside = light.complete & (baker.majorants() > 0)
    lum_flux = light.total() @ LUM
    rel = (np.hypot(light.sun_se, light.sky_se) / np.maximum(lum_flux, 1e-30)
           )[inside]
    print(f"  flux noise in cloud cells: median {np.median(rel):.4f}, 90% "
          f"{np.quantile(rel, 0.9):.4f}", flush=True)

    march = LightMarcher(baker, light, liquid=liquid,
                         ice=icep if ice is not None else None, sky=sky)
    print(f"  optical depth toward the sun: {march.tau_seconds:.2f} s; "
          f"the even flux: {march.even_seconds:.2f} s", flush=True)
    images = {}
    for name, kw in (("witness", {}),
                     ("witness_first-scaled", {"through": "scaled"}),
                     ("witness_exact-beam", {"beam_thinned": False,
                                             "through": "scaled"}),
                     ("witness_grid-only", {"near_voxels": 0.0}),
                     ("witness_direct-tau", {"direct_tau": True})):
        r = march.render(view, sub=args.sub, **kw)
        images[name] = r
        np.save(args.out / f"{name}.npy", r.radiance)
        print(f"  march {name}: {r.seconds:.2f} s", flush=True)
    depth = images["witness"].depth
    np.save(args.out / "depth.npy", depth)

    numbers = json.loads((nov / "numbers.json").read_text())
    lum_mc = mc @ LUM
    share = numbers["cloud_share_of_picture"]
    lit = lum_mc > 0
    # The depth threshold that gives the mask November's share.
    order = np.sort(depth[lit])[::-1]
    k = int(round(share * depth.size))
    threshold = float(order[min(k, order.size - 1)])
    cloud = lit & (depth > threshold)
    out = {"demo": demo, "size": list(view.output_size),
           "mask": {"depth_threshold": threshold, "share": float(cloud.mean()),
                    "november_share": share},
           "costs_s": {"upload": upload_s, "majorants": majorant_s,
                       "bake_sun": st["sun"]["seconds"],
                       "bake_sky": st["sky"]["seconds"],
                       "tau_sun": march.tau_seconds,
                       "even_flux": march.even_seconds,
                       **{f"march_{n}": r.seconds for n, r in images.items()}},
           "bake": {k: v for k, v in st.items()},
           "flux_noise_median": float(np.median(rel)),
           "scores": {}, "november_recomputed": {}, "november": {}}
    print(f"  mask: optical depth > {threshold:.3f}, {cloud.mean():.4f} of "
          f"the picture (November's {share:.4f})")
    for name in ("2_offline-cache_a_even-scattering",
                 "2_offline-cache_b_first-scatter-exact"):
        img = np.load(nov / f"{name}.npy").astype(np.float64)
        out["november_recomputed"][name] = scores(img @ LUM, lum_mc, cloud)
        out["november"][name] = numbers["marches"][name]
        print(line(name + " (Nov)", numbers["marches"][name]))
        print(line(name + " (Nov, this mask)",
                   out["november_recomputed"][name]))
    for name, r in images.items():
        out["scores"][name] = scores(r.radiance.astype(np.float64) @ LUM,
                                     lum_mc, cloud)
        print(line(name, out["scores"][name]), flush=True)
    for name in ("witness", "witness_grid-only"):
        out[f"cache_vs_direct_{name}"] = c = cache_vs_direct(
            images[name].radiance @ LUM,
            images["witness_direct-tau"].radiance @ LUM, depth, cloud)
        for k, v in c.items():
            print(f"  {name} / per-point tau, {k}: {v['pixels']} pixels, "
                  f"|ratio - 1| median {v['median']:.2e}, 99% "
                  f"{v['p99']:.2e}, max {v['max']:.2e}, over 5 % "
                  f"{v['over_5pc']:.2e}; sums {v['sum_ratio']:.5f}")
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


def cache_vs_direct(grid, direct, depth, cloud):
    """How the image from the grid of the optical depth toward the sun
    differs from the one marched per point: by the cloud's optical depth
    along the pixel's rays, and at edges (pixels whose 3 x 3 neighbourhood
    spans a factor of ten in that depth)."""
    from scipy.ndimage import maximum_filter, minimum_filter
    hi = maximum_filter(depth, size=3)
    lo = minimum_filter(depth, size=3)
    edge = hi > 10.0 * np.maximum(lo, 1e-3)
    groups = {"all cloud": cloud, "edges": cloud & edge}
    for a, b in ((0, 1), (1, 3), (3, 10), (10, np.inf)):
        groups[f"depth {a}-{b}"] = cloud & (depth >= a) & (depth < b)
    out = {}
    for k, m in groups.items():
        if not m.any():
            continue
        r = np.abs(grid[m] / np.maximum(direct[m], 1e-30) - 1.0)
        out[k] = {"pixels": int(m.sum()), "median": float(np.median(r)),
                  "p99": float(np.quantile(r, 0.99)), "max": float(r.max()),
                  "over_5pc": float((r > 0.05).mean()),
                  "sum_ratio": float(grid[m].sum() / direct[m].sum())}
    return out


if __name__ == "__main__":
    sys.exit(main())
