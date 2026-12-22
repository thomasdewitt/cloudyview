#!/usr/bin/env python
"""glimpse's thin cloud against the path tracer's: how much of what is behind
it comes through, and how bright the cloud itself is.

    python benchmarking/2026-12-18-glimpse-thin-cloud/thin_cloud.py \\
        --demo congestus --out DIR --view up30a90 dn30a0 ... [--spp 512]

Both shaders are changed in memory for the measurement (patched_tracer,
patched_glimpse); no file of the package is. A pattern that is no longer in
the shader stops the script.

The tracer. Every camera path is followed as it always is, and labelled by
what has happened to it:

    nothing yet            no scattering
    in the cloud           it has scattered, in cloud only
    gone on, turned by k   it has scattered in cloud, and then something else
                           happened: it left the scene, scattered in air or
                           met the sea. k is the bin (EDGES, degrees) of the
                           angle between its direction then and the camera
                           ray's: how far the cloud turned it
    missed                 its first event was not in cloud

Each piece of light goes to its path's label. With a least angle a the
picture is then three sums: what is seen through the cloud turned by less
than a (the background, as the eye takes it), the cloud's own light (the sun
its scatterings sent to the camera, and all that came by paths it turned by
more than a), and what came past no cloud.

How much comes through is a second render with no air, no sea and no sun: the
share of paths that leave the scene turned by less than a. The share not
turned at all is exp(-optical depth), which is what glimpse uses; the two
renderers' agreement on it is the check that both look at the same cloud.

glimpse. The march's colour before the sea or the sky is added is the cloud's
own light; the transmittance it has left is how much comes through. The haze
in front of the cloud is taken out of the march, and the tracer's own light
is divided by the air's transmittance to the cloud.

Brightness is in units of a white wall facing the sun at the cloud: the
tracer's radiance over E T / pi (T the air's transmittance from the sun to
the cloud), glimpse's over cloud_sun / pi. So neither has an exposure in it.

Writes one npz a view: per pixel, the optical depth, the ice's share of it,
the optical depth toward the sun, the angle from the sun, what comes through
and what the cloud adds in each. thin_tables.py reads them.
"""

import argparse
import dataclasses
import gc
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                             # noqa: E402
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.radiance import SUN_IRRADIANCE                     # noqa: E402
from cloudyview.soar import look, pathtracer, shader               # noqa: E402
from cloudyview.soar.renderer import SoarRenderer                  # noqa: E402
from cloudyview.soar.surfaces import surface_cell_m                # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,       # noqa: E402
                                      camera_basis)
assert Path(shader.__file__).is_relative_to(REPO), shader.__file__

# The bins of the angle a path has been turned by (degrees). The first is the
# width of a pixel at the middle of a 1920-wide picture 100 degrees across
# (the demos' opening views), the second three of them.
EDGES = (0.071, 0.213, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 180.0)
CLASSES = 4 + len(EDGES)    # unscattered, once, more, missed, then the bins
UNSCATTERED, ONCE, MORE, MISSED, TURNED = range(5)
WORDS = 8                   # of a class: rgb, 64 bits each, and throughput
FILM = 17
LANE = 128


def replaced(text: str, pairs) -> str:
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"the shader has {text.count(old)} of:\n{old}")
        text = text.replace(old, new)
    return text


def tracer_source(source: str, gap_m: float) -> str:
    """pathtrace.wgsl's module with the labels (the head of the file).
    `gap_m`: cloud farther than this along the camera ray counts as
    something behind, as air and sea do."""
    cosines = ", ".join(f"{1.0 - math.cos(math.radians(e)):.9g}"
                        for e in EDGES)
    n = len(EDGES)
    return replaced(source, [
        ("    air_t: u32,\n    air_kind: u32,\n};",
         "    air_t: u32,\n    air_kind: u32,\n"
         "    d0: vec3<f32>,\n    label: u32,\n};"),
        (f"const PT_PIXEL_WORDS: u32 = {FILM}u;",
         f"const PT_PIXEL_WORDS: u32 = {FILM + CLASSES * WORDS}u;"),
        ("// --- the step ---",
         f"""const TC_EDGES: array<f32, {n}> = array<f32, {n}>({cosines});
const TC_GAP: f32 = {gap_m!r};
fn tc_at(pixel: u32, c: u32) -> u32 {{
    return pixel * PT_PIXEL_WORDS + {FILM}u + c * {WORDS}u;
}}
// Light a path has brought, to its label's sum.
fn tc_light(ln: ptr<function, Lane>, light: vec3<f32>) {{
    var c = (*ln).label;
    if (c == 0u) {{ c = {UNSCATTERED}u; }}
    else if (c == 1u) {{ c = select({MORE}u, {ONCE}u, (*ln).depth == 1u); }}
    let at = tc_at((*ln).pixel, c);
    pt_add_value(at, light.x, PT_RADIANCE_UNITS);
    pt_add_value(at + 2u, light.y, PT_RADIANCE_UNITS);
    pt_add_value(at + 4u, light.z, PT_RADIANCE_UNITS);
}}
// Something other than the cloud in front happens to the path.
fn tc_goes_on(ln: ptr<function, Lane>) {{
    if ((*ln).label > 1u) {{ return; }}
    var c = {UNSCATTERED}u;
    var label = {MISSED}u;
    if ((*ln).label == 1u) {{
        let turned = mc_one_minus_dot((*ln).d, (*ln).d0);
        var k = 0u;
        for (var i = 0u; i < {n - 1}u; i = i + 1u) {{
            if (turned > TC_EDGES[i]) {{ k = i + 1u; }}
        }}
        label = {TURNED}u + k;
        c = label;
    }}
    (*ln).label = label;
    pt_add_value(tc_at((*ln).pixel, c) + 6u, (*ln).thr.y, PT_RADIANCE_UNITS);
}}

// --- the step ---"""),
        ("            let first_event = ln.depth == 0u;\n",
         "            let first_event = ln.depth == 0u;\n"
         "            if (dot(here - u.cam_origin, ln.d0) > TC_GAP) {\n"
         "                tc_goes_on(&ln);\n"
         "            } else if (ln.label == 0u) {\n"
         "                ln.label = 1u;\n"
         "            }\n"),
        ("                ln.radiance = ln.radiance + ln.pending * "
         "ln.shadow_t;\n",
         "                ln.radiance = ln.radiance + ln.pending * "
         "ln.shadow_t;\n"
         "                tc_light(&ln, ln.pending * ln.shadow_t);\n"),
        ("                    pt_scatter_in_air(&ln, &rng);\n",
         "                    tc_goes_on(&ln);\n"
         "                    pt_scatter_in_air(&ln, &rng);\n"),
        ("                    pt_meet_sea(&ln, &rng, t_floor);\n",
         "                    tc_goes_on(&ln);\n"
         "                    pt_meet_sea(&ln, &rng, t_floor);\n"),
        ("                    ln.radiance = ln.radiance + ln.thr * "
         "pp.escape;\n",
         "                    tc_goes_on(&ln);\n"
         "                    ln.radiance = ln.radiance + ln.thr * "
         "pp.escape;\n"),
        ("            ln.depth = 0u;\n            pt_path(&ln, &rng, "
         "u.cam_origin, dir);\n",
         "            ln.depth = 0u;\n            ln.d0 = dir;\n"
         "            ln.label = 0u;\n"
         "            pt_path(&ln, &rng, u.cam_origin, dir);\n"),
    ])


PATHTRACE = shader.assemble_program("pathtrace")         # as the package has it


def make_tracer(gap_m: float, **kw) -> pathtracer.PathTracer:
    source = tracer_source(PATHTRACE, gap_m)
    pathtracer.shader.assemble_program = lambda program: source
    pathtracer.LANE_NBYTES = LANE + 16
    pathtracer.PIXEL_WORDS = FILM + CLASSES * WORDS
    return pathtracer.PathTracer(**kw)


def classes(result, spp: int, scale: float) -> tuple:
    """(light (h, w, CLASSES, 3), throughput (h, w, CLASSES)) per sample."""
    w = result.film[..., FILM:].reshape(result.film.shape[:2]
                                        + (CLASSES, WORDS)).astype(np.float64)
    v = (w[..., 0::2] + w[..., 1::2] * 2.0 ** 32) / pathtracer.RADIANCE_UNITS
    return v[..., :3] / spp * scale, v[..., 3] / spp


# What glimpse's march returns in place of its picture.
OWN = "col"
DEPTHS = ("vec3<f32>(transmittance, guide_m1 / max(1.0 - transmittance, 1e-6),"
          " guide_m2 / max(1.0 - transmittance, 1e-6))")
TOTAL = "vec3<f32>(tau_total)"      # the whole depth: the march stops at 6


def glimpse_source(source: str, returns: str, gap_m: float) -> str:
    """The march's module, returning `returns` as it stands when the cloud in
    front (nearer than `gap_m`) is crossed; no haze before the cloud. Under
    DEPTHS the guide's two sums hold, over the cloud's opacity, its optical
    depth toward the sun and its distance (m)."""
    return replaced(source, [
        ("    let aerial_strength = select(1.0, 0.3, ice_on);\n",
         "    let aerial_strength = 0.0;\n"),
        ("            if (t >= t_far || transmittance < "
         "TRANSMITTANCE_CUTOFF) {\n",
         f"            if (t >= min(t_far, {gap_m!r}) || transmittance < "
         "TRANSMITTANCE_CUTOFF) {\n"),
        ("            if (MOTION_GUIDE) {\n"
         "                let w = transmittance * (1.0 - step_atten);\n"
         "                let rho = guide_rho(t + 0.5 * dt);\n"
         "                guide_m1 = guide_m1 + w * rho;\n"
         "                guide_m2 = guide_m2 + w * rho * rho;\n"
         "            }\n",
         "            {\n"
         "                let w = transmittance * (1.0 - step_atten);\n"
         "                guide_m1 = guide_m1 + w * tau_sun;\n"
         "                guide_m2 = guide_m2 + w * (t + 0.5 * dt);\n"
         "            }\n"),
        ("    // The water, for rays that leave or miss the box without "
         "becoming\n",
         "    if (true) {\n        var early: MarchOut;\n"
         f"        early.color = vec4<f32>({returns}, 1.0);\n"
         "        early.guide = vec4<f32>(0.0);\n"
         "        return early;\n    }\n"
         "    // The water, for rays that leave or miss the box without "
         "becoming\n"),
    ])


def glimpse(sigma, state, view, frames, gap_m, returns, edit=None,
            device=None):
    source = glimpse_source(shader.assemble("ocean"), returns, gap_m)
    if edit is not None:
        source = edit(source)
    r = SoarRenderer(device=device, periodic=state.periodic, tone_map=False,
                     shader_source=source)
    r.upload_volume(sigma)
    return r.render(state, view, frames=frames)


def air_between(air, z, view, dist):
    """The air's transmittance per channel from the camera to `dist` (m)
    along each pixel's ray, and from the sun to the cloud there."""
    n = pathtracer.air_numbers(air)
    d = sa.ray_dirs(view)
    z0 = view.camera_position[2]
    z1 = z0 + d[..., 2] * dist

    def column(h, a, b, mu, length):
        with np.errstate(divide="ignore", invalid="ignore"):
            slanted = h * (np.exp(-a / h) - np.exp(-b / h)) / mu
        return np.where(np.abs(mu) > 1e-6, slanted, np.exp(-a / h) * length)
    up = math.sin(math.radians(view.sun_elevation))
    ray = np.asarray(n["rayleigh"])
    to_cam = (ray * column(n["rayleigh_height"], z0, z1, d[..., 2],
                           dist)[..., None]
              + n["haze_most"] * column(n["haze_height"], z0, z1, d[..., 2],
                                        dist)[..., None])
    to_sun = (ray * (n["rayleigh_height"]
                     * np.exp(-z1 / n["rayleigh_height"]) / up)[..., None]
              + n["haze_most"] * (n["haze_height"]
                                  * np.exp(-z1 / n["haze_height"])
                                  / up)[..., None])
    return np.exp(-to_cam), np.exp(-to_sun)


def view_named(name, spec, sigma, bmin, bmax, width, sun_elevation, fov):
    """score_air's views (upDEGaREL, dnDEGaREL, opening), and atZ_DEGaREL:
    from Z metres over the box's middle (or atX,Y,Z_), DEG degrees up, REL
    degrees of azimuth from the sun's."""
    spec = dict(spec, sun=dict(spec["sun"]))
    if sun_elevation is not None:
        spec["sun"]["elevation"] = sun_elevation
    if name.startswith("at"):
        place, rest = name[2:].split("_")
        middle = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])]
        place = [float(q) for q in place.split(",")]
        place = place if len(place) == 3 else middle + place
        deg, rel = rest.split("a")
        size = (width, width * 9 // 16)
        return ViewState(
            camera_position=place,
            azimuth=(spec["sun"]["azimuth"] + float(rel)) % 360.0,
            elevation=float(deg), fov=fov, output_size=size, render_size=size,
            sun_azimuth=spec["sun"]["azimuth"],
            sun_elevation=spec["sun"]["elevation"])
    v = sa.view_of(name, spec, sigma, bmin, bmax, width)
    if name != "opening":
        v.fov = fov
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--view", nargs="+", required=True)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--spp-through", type=int, default=512)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--wind", type=float, default=5.0)
    ap.add_argument("--sun-elevation", type=float, default=None)
    ap.add_argument("--gap", type=float, default=1e9,
                    help="cloud farther than this (m) is something behind")
    ap.add_argument("--glimpse-only", action="store_true")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos", even=True)
    views = {n: view_named(n, spec, sigma, bmin, bmax, args.width,
                           args.sun_elevation, args.fov) for n in args.view}
    print(f"{args.demo}: field {sigma.shape}, box {bmin} .. {bmax}, "
          f"{'tiled' if periodic else 'open'}", flush=True)

    out = {n: {} for n in views}
    # glimpse, at High's march with the sun marched, under its own haze (it
    # sets only how far a tiled ray goes).
    common = dict(bmin=bmin, bmax=bmax, periodic=periodic)
    g_state = SceneState(dt_view=2 * step, dt_light=2 * step,
                         ocean_enabled=False, **common)
    # The depths are marched in half voxels, at every distance: High's step,
    # which grows with distance, lets 1 to 9 % more through thin cloud (a
    # noisy depth averages to a larger exp(-depth)).
    fine = {n: dataclasses.replace(v, view_step_lod_degrees=0.0)
            for n, v in views.items()}
    ice_sigma = None if share is None else sigma * share
    for returns, key, field in ((OWN, "own", sigma), (DEPTHS, "high", sigma),
                                (DEPTHS, "depths", sigma),
                                (TOTAL, "total", sigma),
                                (DEPTHS, "ice", ice_sigma)):
        if field is None:
            continue
        r = None
        for n, v in views.items():
            if r is None:
                source = glimpse_source(shader.assemble("ocean"), returns,
                                        args.gap)
                r = SoarRenderer(periodic=periodic, tone_map=False,
                                 shader_source=source)
                r.upload_volume(field)
                meta = r.surface_meta
                g_state.ocean_fif_dx = surface_cell_m("ocean", meta)
                g_state.ocean_tile_extent = float(meta["tile_extent_m"])
                g_state.ocean_max_lod = int(meta["mips"]) - 1
            sharp = key not in ("own", "high")
            g_state.dt_view = (0.5 if sharp else 2.0) * step
            out[n][key] = r.render(g_state, fine[n] if sharp else v,
                                   frames=args.frames)
        del r
        gc.collect()
    del ice_sigma

    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    if not args.glimpse_only:
        E = np.asarray(SUN_IRRADIANCE)
        for kind in ("light", "through"):
            pt = make_tracer(args.gap, periodic=periodic)
            pt.upload_volume(sigma, ice_fraction=share)
            pt.set_phase(scattering.liquid(), scattering.ice(),
                         peak_share=scattering.PEAK_SHARE)
            light = kind == "light"
            for n, v in views.items():
                state = SceneState(dt_view=step, dt_light=step,
                                   ocean_enabled=light, **common)
                t0 = time.time()
                spp = args.spp if light else args.spp_through
                r = pt.render(
                    state, v, spp=spp, air=air if light else Air.none(),
                    wind_speed=args.wind if light else None,
                    sun_irradiance=E if light else (0.0, 0.0, 0.0),
                    escape_radiance=((0.0,) * 3 if light else (1.0,) * 3))
                if not r.complete or r.violations:
                    raise SystemExit(f"{n}: {r.violations} violations")
                scale = E.max() if light else 1.0
                lum, thr = classes(r, spp, scale)
                if light:
                    out[n]["classes"] = lum
                    out[n]["picture"] = r.mean
                    out[n]["luminance_se"] = r.luminance_se
                    off = np.abs(lum.sum(axis=2) - r.mean).max()
                    print(f"  {n}: the classes' sum is the picture to "
                          f"{off / r.mean.max():.1e}", flush=True)
                else:
                    out[n]["through"] = thr
                print(f"  tracer {kind}, {n}: {time.time() - t0:.0f} s",
                      flush=True)
            del pt
            gc.collect()

    for n, v in views.items():
        o = out[n]
        sun = camera_basis(v.sun_azimuth, v.sun_elevation)[0]
        cosine = np.clip(sa.ray_dirs(v) @ sun, -1.0, 1.0)
        to_cam, to_sun = air_between(air, None, v, o["depths"][..., 2])
        cloud_sun = look._spectral_lighting_colors(
            tuple(float(x) for x in sun), look.SUN_COLOR,
            v.spectral_lighting_strength)[0]
        np.savez_compressed(
            args.out / f"{args.demo}_{n}.npz", angle=np.degrees(
                np.arccos(cosine)), dir_z=sa.ray_dirs(v)[..., 2],
            own=o["own"], T_high=o["high"][..., 0],
            tau_total=o["total"][..., 0], T=o["depths"][..., 0],
            tau_sun=o["depths"][..., 1],
            distance=o["depths"][..., 2],
            ice_T=(np.ones(cosine.shape) if share is None
                   else o["ice"][..., 0]),
            cloud_sun=cloud_sun, air_to_cam=to_cam, air_to_sun=to_sun,
            edges=EDGES, sun_irradiance=SUN_IRRADIANCE,
            **{k: o[k] for k in ("classes", "picture", "luminance_se",
                                 "through") if k in o})
        tau = -np.log(np.maximum(o["depths"][..., 0], 1e-9))
        thin = (tau > 0.1) & (tau < 3)
        print(f"  {n}: {thin.mean():.1%} of the pixels between 0.1 and 3 deep,"
              f" angles from the sun {np.degrees(np.arccos(cosine)).min():.0f}"
              f" to {np.degrees(np.arccos(cosine)).max():.0f}", flush=True)
        if "through" in o:
            same = o["through"][..., UNSCATTERED]
            print(f"  {n}: unscattered share, tracer over glimpse "
                  f"{same[thin].sum() / o['depths'][..., 0][thin].sum():.4f}",
                  flush=True)


if __name__ == "__main__":
    sys.exit(main())
