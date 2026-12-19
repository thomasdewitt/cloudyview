#!/usr/bin/env python
"""The colour glimpse gives cloud, sky and sea, beside witness's and the path
tracer's: renders.

    python benchmarking/2026-12-18-glimpse-colour/colour.py \\
        --demo stratified --out DIR [--elevation 20 45 70]
        [--view opening dn30a0 ...] [--spp 256] [--haze -0.038]
        [--glimpse-from DIR] [--parts] [--try tint tint+horizon ...]

Each view is rendered over the sea, with the same sun, by glimpse (at High's
march), witness and the tracer (both in behold's
default air), all in linear light. glimpse's are kept in its own units;
witness's and the tracer's in units of a sunlit white wall, as the app shows
them (image.relative_radiance).

glimpse's haze is the app's at a tier (--haze: -0.038 at High and Max, an
e-folding of 70 km; 0.4027 at Medium, 25 km; 1.0905 at Minimal, 8 km), the
same at every height as the app has it.

Where glimpse's colour comes from is found by taking the colour out of one
thing at a time (--parts, GREY): the same picture with that light made grey at
its own luminance. The module is edited in memory; nothing in the package is.

--try draws glimpse with constants made neutral at their own luminance
(NEUTRAL; "half" is a horizon half way there), one picture a combination.
--parts and the tint of --try were for the shader of a3c9c93, before the
change made here; on a later one they stop, as what they edit is gone.

One npz a demo and elevation: per view the pictures, and per pixel the
cloud's optical depth along the ray (as the march has it, which stops near
6.2), its optical depth toward the sun weighted by what is seen, and its
distance. colour_tables.py reads them.
"""
import argparse
import gc
import inspect
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-18-glimpse-thin-cloud"))
import thin_cloud as tc                                            # noqa: E402
from thin_cloud import (SUN_IRRADIANCE, Air, SceneState,           # noqa: E402
                        SoarRenderer, look, pathtracer, sa, scattering,
                        shader, surface_cell_m)
from cloudyview import image                                       # noqa: E402
from cloudyview.radiance import RadianceImage                      # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker    # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher                # noqa: E402

GREY_FN = """
fn grey(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(c, LUMA_WEIGHTS));
}
"""
# What is made grey: (pattern, its number of places in the march).
GREY = {
    "sun": (("contrib * u.cloud_sun", 1), ("exp(-tau_sun) * u.cloud_sun", 1),
            ("DIFFUSE_BEAM_TINT * u.cloud_sun,\n", 1)),
    "diffuse tint": (("DIFFUSE_BEAM_TINT * u.cloud_sun,\n", 1),),
    "fill": (("deep_fill_tint(u.ambient_tint)", 1),
             ("mix(deep_tint, u.ambient_tint, shallow_open)", 1),
             ("amb_w_sky * u.ambient_tint", 1),
             ("fill_w_sky * u.ambient_tint", 1),
             ("vis * u.ambient_tint", 1)),
    "haze": (("aer_in * aer;", 1),),
    "bounce": (("air_t * BOUNCE_TINT", 1),),
}
COLOUR = {"sun": "u.cloud_sun", "diffuse tint": "DIFFUSE_BEAM_TINT",
          "fill": "u.ambient_tint", "haze": "aer;", "bounce": "BOUNCE_TINT"}


def greyed(source: str, what: str) -> str:
    for pattern, places in GREY[what]:
        if source.count(pattern) != places:
            raise SystemExit(f"{source.count(pattern)} of {pattern}")
        colour = COLOUR[what]
        new = ("grey(aer);" if colour == "aer;" else f"grey({colour})")
        source = source.replace(pattern, pattern.replace(colour, new))
    return source + GREY_FN


def luminance(c):
    return float(np.dot(c, image.LUMINANCE))


# The constants a trial makes neutral: in the shader, (text, its replacement);
# in look.py's _spectral_lighting_colors, the same.
TINT = "vec3<f32>(0.85, 0.97, 1.08)"
SKY = "SKY_BASE_HORIZON: vec3<f32> = vec3<f32>{}"
BLUE, WHITE, HALF = ("(0.10, 0.18, 0.38)", "(0.177, 0.177, 0.177)",
                     "(0.139, 0.179, 0.279)")
NEUTRAL = {
    "tint": ((TINT, f"vec3<f32>({luminance((0.85, 0.97, 1.08)):.4f})"), None),
    "horizon": ((SKY.format(BLUE), SKY.format(WHITE)), (BLUE, WHITE)),
    "half": ((SKY.format(BLUE), SKY.format(HALF)), (BLUE, HALF)),
    "sun": (None, ("    legacy_ambient =",
                   f"    sun_color = ({luminance(look.SUN_COLOR)!r},) * 3\n"
                   "    legacy_ambient =")),
    "fill": (None, ("(AMBIENT_TINT_R, AMBIENT_TINT_G, AMBIENT_TINT_B)",
                    f"({luminance((0.18, 0.225, 0.33))!r},) * 3")),
}
COLOURS = inspect.getsource(look._spectral_lighting_colors)


def trial(source: str, names) -> tuple:
    """(the module, the host's colours function) with `names` neutral."""
    colours = COLOURS
    for name in names:
        in_shader, in_host = NEUTRAL[name]
        if in_shader is not None:
            source = tc.replaced(source, [in_shader])
        if in_host is not None:
            colours = tc.replaced(colours, [in_host])
    space = dict(vars(look))
    exec(colours, space)
    return source, space["_spectral_lighting_colors"]


def sea_state(r, state):
    m = r.surface_meta
    state.ocean_fif_dx = surface_cell_m("ocean", m)
    state.ocean_tile_extent = float(m["tile_extent_m"])
    state.ocean_max_lod = int(m["mips"]) - 1
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--elevation", type=float, nargs="+",
                    default=[20.0, 45.0, 70.0])
    ap.add_argument("--view", nargs="+", default=[
        "opening", "dn30a0", "dn30a180", "up30a90", "up30a180"])
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--wind", type=float, default=5.0)
    ap.add_argument("--photons", type=int, default=2 ** 26)
    ap.add_argument("--haze", type=float, default=-0.038)
    ap.add_argument("--glimpse-from", type=Path, default=None,
                    help="take the other renderers' pictures from this "
                         "folder's files, and draw glimpse's alone")
    ap.add_argument("--parts", action="store_true")
    ap.add_argument("--try", dest="trials", nargs="+", default=[])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)
    common = dict(bmin=bmin, bmax=bmax, periodic=periodic)
    views = {(e, n): tc.view_named(n, spec, sigma, bmin, bmax, args.width, e,
                                   args.fov)
             for e in args.elevation for n in args.view}
    for v in views.values():
        v.haze, v.haze_height_dependent = args.haze, False
    out = {k: {} for k in views}

    plain = shader.assemble("ocean")
    as_is = look._spectral_lighting_colors
    modules = {"glimpse": (plain, as_is)}
    for names in args.trials:
        modules[names] = trial(plain, names.split("+"))
    if args.parts:
        for what in GREY:
            modules[f"grey {what}"] = (greyed(plain, what), as_is)
    modules["depths"] = (tc.glimpse_source(plain, tc.DEPTHS, 1e9), as_is)
    for name, (source, colours) in modules.items():
        look._spectral_lighting_colors = colours
        r = SoarRenderer(periodic=periodic, tone_map=False,
                         shader_source=source)
        r.upload_volume(sigma)
        state = sea_state(r, SceneState(
            dt_view=2 * step, dt_light=2 * step, ocean_enabled=True,
            **common))
        for k, v in views.items():
            out[k][name] = r.render(state, v, frames=args.frames)
        del r
        gc.collect()
    print(f"{args.demo}: glimpse drawn", flush=True)

    if args.glimpse_from:
        for (e, n), o in out.items():
            z = np.load(args.glimpse_from / f"{args.demo}_{e:g}.npz")
            for kind in ("witness", "tracer"):
                o[kind] = z[f"{n}|{kind}"]
    else:
        E = np.asarray(SUN_IRRADIANCE)
        air = Air(haze_dry=sa.DEFAULT_HAZE,
                  relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
        liquid = scattering.liquid()
        ice = None if share is None else scattering.ice()

        def relative(radiance):
            return image.relative_radiance(
                RadianceImage(radiance=radiance)).astype(np.float32)
        pt = pathtracer.PathTracer(periodic=periodic)
        pt.upload_volume(sigma, ice_fraction=share)
        pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
        for k, v in views.items():
            r = pt.render(SceneState(dt_view=step, dt_light=step,
                                     ocean_enabled=True, **common), v,
                          spp=args.spp, air=air, wind_speed=args.wind,
                          sun_irradiance=E, escape_radiance=(0.0,) * 3)
            if not r.complete or r.violations:
                raise SystemExit(f"{k}: {r.violations} violations")
            out[k]["tracer"] = relative(r.mean)
        del pt
        gc.collect()
        print(f"{args.demo}: traced", flush=True)
        field = FieldOnDevice(sigma, ice_fraction=share, **common)
        baker = LightBaker(field)
        for e in args.elevation:
            t0 = time.time()
            light = baker.bake(
                sun_azimuth=spec["sun"]["azimuth"], sun_elevation=e,
                sun_irradiance=E, liquid=liquid, ice=ice, air=air,
                margin=(None if periodic
                        else bmax[2] / np.tan(np.radians(e))),
                photons=args.photons, wind_speed=args.wind)
            march = LightMarcher(baker, light, liquid=liquid, ice=ice)
            for (el, n), v in views.items():
                if el == e:
                    out[el, n]["witness"] = relative(march.render(
                        v, wind_speed=args.wind).radiance)
            print(f"{args.demo}: witness at {e:g} deg, {time.time() - t0:.0f}"
                  " s with its bake", flush=True)
            del march, light
            gc.collect()

    for e in args.elevation:
        arrays = {}
        for n in args.view:
            o = out[e, n]
            arrays[f"{n}|dir_z"] = sa.ray_dirs(views[e, n])[..., 2]
            for key, a in o.items():
                arrays[f"{n}|{key}"] = np.asarray(a, np.float32)
        np.savez_compressed(args.out / f"{args.demo}_{e:g}.npz", **arrays)


if __name__ == "__main__":
    main()
