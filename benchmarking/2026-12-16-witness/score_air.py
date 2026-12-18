#!/usr/bin/env python
"""witness against the path tracer, in air: a demo's views.

    uv run --extra dev python benchmarking/2026-12-16-witness/score_air.py \\
        --demo dycoms --out DIR [--view opening under] [--grid-m 500 1000]
        [--width 640] [--spp 1024] [--photons 2**27]

One field for both: the demo's extinction on its own levels, which must be
even (witness._field_level; nothing is resampled), the droplets' and the
ice's phase functions (scattering.liquid, scattering.ice), the tracer's
forward peak as behold takes it. The air is behold's default haze (H_d
5e-5 m^-1) at one relative humidity, 0.8 unless --rh says otherwise. Both
renders have a black floor, or with --wind (m/s) the sea in both (and in
witness's bake, in air), and the sun's
irradiance is 1. A
demo that tiles is tiled in both; an open one has, in witness's bake, a
clear margin about it (--margin, by default the box's top over the tangent
of the sun's elevation). witness's bake keeps the air's flux on a grid of
columns --grid-m wide, and each bake is marched with the grid and without
it (the profile alone).

--view opening is the demo's opening view; --view under looks across the
air under the cloud: from the box's middle, half way up to the cloud's
base, 2 degrees down, square to the sun.
--view downDEG (down10, down30, down85) looks at the sea from 300 m over
the box's middle, toward the sun, DEG degrees down.
--view upDEGaREL (up30a90) looks at the cloud's base from the under view's
place, DEG degrees up and REL degrees of azimuth from the sun's (0: toward
it); --view dnDEGaREL (dn30a180) looks at its top from 1 km over the box.

The scores, per channel: the ratio of sums (witness / tracer) and the
correlation over pixels, over the whole picture and in each kind of pixel,
by the optical depth of the cloud along the march's rays: cloud (above 1),
thin cloud (0.05 to 1), and with less, clear sky (rays going up) and the
floor (rays going down); the floor's split again by the cloud's optical
depth from where the ray meets it toward the sun, in shade (above 2) and in
sun (below 0.05). What is seen of the floor is the air before it. The sun's disc and two pixels about it are
left out. Pixel ratios are quantiles over the pixels where the tracer's
is three standard errors clear of zero. The tracer's noise is said beside
them: each kind's standard
error of the sum in luminance, the median per pixel, and the correlation
that noise alone would leave between the tracer and the truth.

--march-seeds K renders each view K more times with other seeds (the
first grid), for the march's own scatter: per kind, the median over pixels
of a pixel's standard deviation over the K + 1 renders as a fraction of its
mean, and the same for the kind's sum.

--main is the checkout whose data/demos holds the fields (not in git).
--tracer reads the tracer's pictures from an earlier run's directory.
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview import optical_depth                              # noqa: E402
from cloudyview.behold import (DEFAULT_HAZE,                       # noqa: E402
                               DEFAULT_RELATIVE_HUMIDITY)
from cloudyview.soar.lightbake import (LUM, FieldOnDevice,         # noqa: E402
                                       LightBaker)
from cloudyview.soar.lightmarch import STEP_VOXELS, LightMarcher  # noqa: E402
from cloudyview.soar.pathtracer import SUN_HALF_ANGLE_DEG          # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,       # noqa: E402
                                      camera_basis, camera_world_origin)
from cloudyview.glimpse import (EXTINCTION_MULTIPLIER,             # noqa: E402
                                RE_LIQUID_UM, _field_level, _x_slabs)

E = (1.0, 1.0, 1.0)
KINDS = ("cloud", "thin", "clear sky", "floor", "floor in shade",
         "floor in sun")


def even_levels(a, zc, lo, hi, dz):
    """`a` on levels centred at zc, linear in z onto even levels of side
    about dz over [lo, hi]."""
    n = int(round((hi - lo) / dz))
    znew = lo + (np.arange(n) + 0.5) * (hi - lo) / n
    i = np.clip(np.searchsorted(zc, znew) - 1, 0, len(zc) - 2)
    w = np.clip((znew - zc[i]) / (zc[i + 1] - zc[i]), 0.0, 1.0)
    w = w.astype(np.float32)
    out = np.empty(a.shape[:2] + (n,), np.float32)
    for xs in _x_slabs(out.shape):
        out[xs] = a[xs][..., i] * (1 - w) + a[xs][..., i + 1] * w
    return out


def load(demo: str, demo_src: Path, even: bool = False):
    """The demo's extinction on its own (even) levels, the ice's share of it
    (None where there is no ice), its box, whether it tiles, its entry in
    prebake_demos and its smallest voxel side. With `even`, a demo on uneven
    levels is taken linearly onto even ones of its finest spacing."""
    import prebake_demos as pb
    spec = next(s for s in pb.DEMOS if s["id"] == demo)
    if spec.get("src") is None:
        spec = dict(spec, src=demo_src)
    periodic = bool(spec.get("periodic", True))
    field = pb.load_demo(spec)
    level = _field_level(field, "single")
    sigma = level.sigma
    z = np.asarray(field.z, np.float64)
    band = np.nonzero((z > level.bmin[2]) & (z < level.bmax[2]))[0]
    if band.size != sigma.shape[2]:
        raise RuntimeError(f"the extinction has {sigma.shape[2]} levels and "
                           f"the field {band.size} inside its box")
    dz = np.diff(z[band])
    uneven = dz.max() > dz.min() * (1 + 1e-4)
    if uneven and not even:
        raise SystemExit(f"{demo}'s levels are uneven ({dz.min():.1f} to "
                         f"{dz.max():.1f} m): score only even-level demos")
    share = None
    if field.iwc is not None and np.any(field.iwc[..., band] > 0):
        share = np.zeros(sigma.shape, np.float32)
        for xs in _x_slabs(sigma.shape):
            liquid = optical_depth.compute_extinction_field(
                field.lwc[xs, :, band], z[band], re=RE_LIQUID_UM)
            liquid *= EXTINCTION_MULTIPLIER
            np.divide(sigma[xs] - liquid, sigma[xs], out=share[xs],
                      where=sigma[xs] > 0, casting="same_kind")
        np.clip(share, 0.0, 1.0, out=share)
        if not share.any():
            share = None
    bmin = [float(v) for v in level.bmin]
    bmax = [float(v) for v in level.bmax]
    if uneven:
        zc = z[band]
        sigma = even_levels(sigma, zc, bmin[2], bmax[2], dz.min())
        if share is not None:
            share = even_levels(share, zc, bmin[2], bmax[2], dz.min())
        print(f"{demo}: uneven levels ({dz.min():.1f} to {dz.max():.1f} m) "
              f"taken onto {sigma.shape[2]} even ones", flush=True)
    return sigma, share, bmin, bmax, periodic, spec, float(min(level.dx))


def view_of(which, spec, sigma, bmin, bmax, width):
    """The view --view names (the head of the file)."""
    still, sun = spec["still"], spec["sun"]
    w0, h0 = still["size"]
    size = (width, int(round(width * h0 / w0)))
    if which == "opening":
        position = [float(v) for v in camera_world_origin(
            still["position"], bmin, bmax)]
        azimuth, elevation, fov = (still["azimuth"], still["elevation"],
                                   still["fov"])
    elif which == "under":
        filled = np.nonzero(sigma.max(axis=(0, 1)) > 0)[0]
        base = bmin[2] + filled[0] * (bmax[2] - bmin[2]) / sigma.shape[2]
        position = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]),
                    0.5 * base]
        azimuth, elevation, fov = (sun["azimuth"] + 90.0) % 360.0, -2.0, 70.0
    elif which.startswith("down"):
        # sea_settings.py's: from 300 m over the box's middle, toward the
        # sun, DOWN degrees down, 16 by 9.
        size = (width, width * 9 // 16)
        position = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]),
                    300.0]
        azimuth, elevation, fov = sun["azimuth"], -float(which[4:]), 60.0
    elif which.startswith("up") or which.startswith("dn"):
        # upDEGaREL from the under view's place (half way up to the cloud's
        # base, the box's middle), dnDEGaREL from 1 km over the box's top
        # at its middle: DEG degrees up or down, REL degrees of azimuth from
        # the sun's (0: toward it), 30 degrees wide, 16 by 9.
        size = (width, width * 9 // 16)
        if which.startswith("up"):
            filled = np.nonzero(sigma.max(axis=(0, 1)) > 0)[0]
            z = 0.5 * (bmin[2] + filled[0] * (bmax[2] - bmin[2])
                       / sigma.shape[2])
        else:
            z = bmax[2] + 1000.0
        position = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), z]
        deg, rel = which[2:].split("a")
        azimuth = (sun["azimuth"] + float(rel)) % 360.0
        elevation = float(deg) if which.startswith("up") else -float(deg)
        fov = 30.0
    else:
        raise SystemExit("--view is opening, under, downDEG, upDEGaREL or "
                         f"dnDEGaREL, not {which}")
    view = ViewState(
        camera_position=position, azimuth=azimuth, elevation=elevation,
        fov=fov, output_size=size, render_size=size,
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"])
    return view


def sun_depth(sigma, bmin, bmax, periodic, start, toward):
    """The cloud's optical depth from each point of `start` (n, 3) toward
    the sun `toward`, on the nearest voxel, two steps a level."""
    if len(start) == 0:
        return np.zeros(0)
    bmin, bmax = np.asarray(bmin), np.asarray(bmax)
    shape = np.asarray(sigma.shape)
    voxel = (bmax - bmin) / shape
    ds = 0.5 * voxel[2] / toward[2]
    s0 = np.maximum((bmin[2] - start[:, 2]) / toward[2], 0.0)
    s1 = (bmax[2] - start[:, 2]) / toward[2]
    steps = int(np.ceil((s1 - s0).max() / ds))
    tau = np.zeros(len(start))
    for k in range(steps):
        s = s0 + (k + 0.5) * ds
        inside = s < s1
        p = start + s[:, None] * toward[None]
        i = np.floor((p - bmin) / voxel).astype(np.int64)
        if periodic:
            i[:, :2] %= shape[:2]
        else:
            inside &= np.all((i[:, :2] >= 0) & (i[:, :2] < shape[:2]), axis=1)
        i = np.clip(i, 0, shape - 1)
        tau += np.where(inside, sigma[i[:, 0], i[:, 1], i[:, 2]], 0.0) * ds
    return tau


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


def kinds(view, depth, shade):
    """The pixels of each kind (KINDS), the sun's disc left out of all;
    `shade` is the cloud's optical depth toward the sun from where each
    pixel's ray meets the floor."""
    d = ray_dirs(view)
    sun = camera_basis(view.sun_azimuth, view.sun_elevation)[0]
    angle = np.degrees(np.arccos(np.clip(d @ sun, -1.0, 1.0)))
    pixel_deg = view.fov / view.output_size[0]
    keep = angle > SUN_HALF_ANGLE_DEG + 2.0 * pixel_deg
    clear = depth <= 0.05
    return keep, {"cloud": keep & (depth > 1.0),
                  "thin": keep & (depth > 0.05) & (depth <= 1.0),
                  "clear sky": keep & clear & (d[..., 2] > 0),
                  "floor": keep & clear & (d[..., 2] <= 0),
                  "floor in shade": keep & clear & (d[..., 2] < 0)
                  & (shade > 2.0),
                  "floor in sun": keep & clear & (d[..., 2] < 0)
                  & (shade < 0.05)}


def score(wit, tracer, tracer_se, mask):
    lum_t = tracer[mask] @ LUM
    out = {"pixels": int(mask.sum()),
           "share": float(mask.mean()),
           "sum_ratio": (wit[mask].sum(axis=0)
                         / tracer[mask].sum(axis=0)).tolist(),
           "correlation": [float(np.corrcoef(wit[mask][:, c],
                                             tracer[mask][:, c])[0, 1])
                           for c in range(3)]}
    se = tracer_se[mask]
    # Each pixel's ratio, where the tracer's pixel is three standard errors
    # clear of zero.
    sure = lum_t > 3.0 * se
    out["pixel_ratio_5_50_95"] = (np.quantile(
        (wit[mask][sure] @ LUM) / lum_t[sure], (0.05, 0.5, 0.95)).tolist()
        if sure.sum() > 50 else [float("nan")] * 3)
    var = float(np.var(lum_t))
    out["tracer_noise"] = {
        "sum_rel_se": float(np.sqrt(np.sum(se ** 2)) / lum_t.sum()),
        "pixel_rel_se_median": float(np.median(se / np.maximum(lum_t,
                                                               1e-30))),
        "correlation_ceiling": float(math.sqrt(max(
            1.0 - np.mean(se ** 2) / var, 0.0))) if var > 0 else None}
    return out


def show(name, s):
    r, c, n = s["sum_ratio"], s["correlation"], s["tracer_noise"]
    q = s["pixel_ratio_5_50_95"]
    ceiling = n["correlation_ceiling"]
    return (f"  {name:10s} {s['share']:6.1%}: sum rgb "
            + " ".join(f"{v:.3f}" for v in r) + ", correlation rgb "
            + " ".join(f"{v:.3f}" for v in c)
            + f", pixels 5/50/95% {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}; tracer "
            f"noise {n['sum_rel_se']:.4f} in sum, {n['pixel_rel_se_median']:.3f}"
            f" a pixel, correlation ceiling "
            + ("-" if ceiling is None else f"{ceiling:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--photons", type=int, default=1 << 27)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--view", nargs="*", default=["opening"],
                    help="opening, under, down10, down30 and/or down85 (the head "
                         "of the file, view_of)")
    ap.add_argument("--open", action="store_true",
                    help="take a demo that tiles as one open field")
    ap.add_argument("--tile", action="store_true",
                    help="take an open demo as tiled, in both renderers")
    ap.add_argument("--sun-elevation", type=float, default=None,
                    help="the sun's elevation (degrees) instead of the demo's")
    ap.add_argument("--rh", type=float, default=DEFAULT_RELATIVE_HUMIDITY)
    ap.add_argument("--haze", type=float, default=DEFAULT_HAZE)
    ap.add_argument("--margin", type=float, nargs="*", default=None,
                    help="the bake's clear margins (m) to score; default "
                         "the box's top over tan(sun elevation)")
    ap.add_argument("--grid-m", type=float, nargs="*", default=[1000.0],
                    help="the air's grid's columns (m), a bake each; each "
                         "also marched without the grid")
    ap.add_argument("--no-air", action="store_true",
                    help="no molecules and no haze, for measuring: witness "
                         "bakes without air (photons start on the box)")
    ap.add_argument("--tracer", type=Path, default=None,
                    help="an earlier run's directory: its tracer_VIEW.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--even", action="store_true",
                    help="take a demo on uneven levels onto even ones")
    ap.add_argument("--wind", type=float, default=None,
                    help="m/s: the floor is the sea, in both")
    ap.add_argument("--march-seeds", type=int, default=0)
    ap.add_argument("--on-step", type=float, default=None,
                    help="the ray on from the sea's step over the camera "
                         "ray's (LightMarcher.render's on_step_voxels)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = load(
        args.demo, args.main / "data" / "demos", even=args.even)
    if args.open and args.tile:
        raise SystemExit("--open or --tile, not both")
    periodic = (periodic and not args.open) or args.tile
    if args.sun_elevation is not None:
        spec = dict(spec, sun=dict(spec["sun"],
                                   elevation=args.sun_elevation))
    views, shades = {}, {}
    for name in args.view:
        view = views[name] = view_of(name, spec, sigma, bmin, bmax,
                                     args.width)
        # Where each pixel's ray meets the floor, and the cloud toward the
        # sun from there.
        d = ray_dirs(view).reshape(-1, 3)
        cam = np.asarray(view.camera_position, np.float64)
        down = d[:, 2] < 0
        hit = cam[None] + (-cam[2] / np.where(down, d[:, 2], -1.0))[:, None] * d
        shade = np.full(len(d), np.nan)
        toward = camera_basis(view.sun_azimuth, view.sun_elevation)[0]
        shade[down] = sun_depth(sigma, bmin, bmax, periodic, hit[down],
                                np.asarray(toward, np.float64))
        shades[name] = shade.reshape(view.output_size[1], view.output_size[0])
    air = (Air.none() if args.no_air
           else Air(haze_dry=args.haze, relative_humidity=args.rh))
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    sun = spec["sun"]
    print(f"{args.demo}: field {sigma.shape}, "
          f"{'tiled' if periodic else 'open'}, box {bmin} .. {bmax}, sun "
          f"{sun['azimuth']} / {sun['elevation']}", flush=True)
    out = {"demo": args.demo, "periodic": periodic, "wind": args.wind,
           "air": {"haze_dry": args.haze, "relative_humidity": args.rh},
           "views": {name: {"size": list(v.output_size),
                            "camera": list(v.camera_position),
                            "azimuth": v.azimuth, "elevation": v.elevation,
                            "fov": v.fov} for name, v in views.items()},
           "tracer": {}, "runs": {}}

    tracers = {}
    pt = None
    for name, view in views.items():
        if args.tracer is not None:
            z = np.load(args.tracer / f"tracer_{name}.npz")
            tracers[name] = (z["mean"], z["luminance_se"])
            out["tracer"][name] = {"spp": int(z["spp"]),
                                   "seconds": float(z["seconds"])}
            continue
        if pt is None:
            from cloudyview.soar.pathtracer import PathTracer
            pt = PathTracer(periodic=periodic)
            pt.upload_volume(sigma, ice_fraction=share)
            pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
            state = SceneState(bmin=bmin, bmax=bmax, dt_view=step,
                               dt_light=step, periodic=periodic,
                               ocean_enabled=args.wind is not None)
        t0 = time.perf_counter()
        r = pt.render(state, view, spp=args.spp, air=air, sun_irradiance=E,
                      seed=args.seed, wind_speed=args.wind)
        wall = time.perf_counter() - t0
        if not r.complete or r.violations:
            raise SystemExit(f"the tracer did not finish cleanly: "
                             f"{r.violations} violations, {r.violation}")
        tracers[name] = (r.mean, r.luminance_se)
        np.savez(args.out / f"tracer_{name}.npz", mean=r.mean,
                 luminance_se=r.luminance_se, seconds=wall, spp=args.spp)
        out["tracer"][name] = {"spp": args.spp, "seconds": wall}
        print(f"  tracer, {name}: {args.spp} spp in {wall:.1f} s", flush=True)
        del r
    del pt
    gc.collect()

    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    el = math.radians(sun["elevation"])
    margins = ([None] if args.no_air or periodic
               else args.margin or [bmax[2] / math.tan(el)])
    runs = [(m, g) for m in margins
            for g in ([None] if args.no_air else args.grid_m)]
    for margin, grid_m in runs:
        light = baker.bake(
            sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
            sun_irradiance=E, liquid=liquid, ice=ice,
            air=None if args.no_air else air, margin=margin,
            **({} if grid_m is None else {"grid_m": grid_m}),
            photons=args.photons, rounds=args.rounds, seed=args.seed,
            wind_speed=None if args.no_air else args.wind)
        st = light.stats["sun"]
        bake = ("no-air" if args.no_air else
                ("tiled" if margin is None else f"m{margin:.0f}")
                + f"_g{grid_m:.0f}")
        print(f"  {bake}: bake {st['seconds']:.1f} s "
              f"({st['events'] / st['photons']:.0f} events a photon, "
              f"violations {st['violations']}, cut {st['cut']})", flush=True)
        if grid_m is not None:
            lum = light.air_grid @ LUM
            rel = light.air_grid_se / np.maximum(lum, 1e-30)
            print(f"    grid {light.air_grid.shape[:3]}, noise a cell "
                  f"{np.median(rel):.4f} median, {np.quantile(rel, 0.99):.4f}"
                  f" 99%", flush=True)
        march = LightMarcher(baker, light, liquid=liquid, ice=ice)
        on = {}
        if args.on_step is not None:
            on["on_step_voxels"] = args.on_step * STEP_VOXELS
        for name, view in views.items():
            tracer, tracer_se = tracers[name]
            for with_grid in ([True] if grid_m is None else [True, False]):
                r = march.render(view, sub=args.sub, wind_speed=args.wind,
                                 **on, **({} if grid_m is None
                                          else {"grid": with_grid}))
                wit = r.radiance.astype(np.float64)
                tag = f"{name}_{bake}" + ("" if with_grid else "_profile")
                np.save(args.out / f"witness_{tag}.npy", r.radiance)
                np.save(args.out / f"depth_{name}.npy", r.depth)
                keep, masks = kinds(view, r.depth, shades[name])
                run = {"view": name, "margin_m": margin,
                       "grid_m": grid_m if with_grid else None,
                       "bake_s": st["seconds"],
                       "events_a_photon": st["events"] / st["photons"],
                       "violations": st["violations"], "cut": st["cut"],
                       "leaving": st.get("leaving"),
                       "tau_grid_s": march.tau_seconds, "march_s": r.seconds,
                       "scores": {"all": score(wit, tracer, tracer_se, keep)}}
                if grid_m is not None:
                    run["grid_noise_median"] = float(np.median(rel))
                    run["grid_noise_99"] = float(np.quantile(rel, 0.99))
                for k in KINDS:
                    if masks[k].sum() > 50:
                        run["scores"][k] = score(wit, tracer, tracer_se,
                                                 masks[k])
                if args.march_seeds and with_grid and (margin, grid_m) \
                        == runs[0]:
                    lum = [wit @ LUM] + [
                        march.render(view, sub=args.sub, seed=k + 1,
                                     wind_speed=args.wind, **on, **(
                                         {} if grid_m is None
                                         else {"grid": True})).radiance
                        @ LUM for k in range(args.march_seeds)]
                    lum = np.stack(lum)
                    run["march_scatter"] = {}
                    for k in ("all", *KINDS):
                        mask = keep if k == "all" else masks[k]
                        if mask.sum() <= 50:
                            continue
                        px = lum[:, mask]
                        mean = np.maximum(px.mean(axis=0), 1e-30)
                        sums = px.sum(axis=1)
                        run["march_scatter"][k] = {
                            "pixel_rel_sd_median": float(np.median(
                                px.std(axis=0, ddof=1) / mean)),
                            "sum_rel_sd": float(sums.std(ddof=1)
                                                / sums.mean())}
                    print("    march scatter over " + str(args.march_seeds + 1)
                          + " seeds: " + "; ".join(
                              f"{k} {v['pixel_rel_sd_median']:.4f} a pixel, "
                              f"{v['sum_rel_sd']:.5f} in sum"
                              for k, v in run["march_scatter"].items()),
                          flush=True)
                out["runs"][tag] = run
                print(f"  {tag}: march {r.seconds:.2f} s", flush=True)
                for k, sc in run["scores"].items():
                    print(show(k, sc), flush=True)
        (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
