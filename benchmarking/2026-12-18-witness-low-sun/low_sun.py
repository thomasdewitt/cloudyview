#!/usr/bin/env python
"""A low sun through the renderers' flat air and through a round Earth's.

    python benchmarking/2026-12-18-witness-low-sun/low_sun.py \\
        --demo stratified --out DIR [--elevation 0.5 1 2 3 5]
        [--witness 0.5 3] [--spp 512] [--width 480]

The demo's opening view, over the sea, in behold's default air. For each
elevation the path tracer twice: as the package has it (the air's layers are
flat, so the sun's beam crosses 1 / sin(elevation) of the column), and with
the beam's air mass that of a sphere. Everything else, the scattered light
included, stays flat: the pseudo-spherical approximation (Dahlback and
Stamnes 1991). --witness runs witness both ways too at those elevations, its
bake and its march. glimpse's picture is drawn at each, for the sheet. The
modules are edited in memory; nothing in the package is.

The sphere's air mass is Chapman's function in the closed form of Smith and
Smith (1972), sqrt(pi X / 2) erfcx(sqrt(X / 2) sin(elevation)), X the
radius over the scale height; beam.py's integral is what it is checked
against here. It is the flat one's, scale height exp(-z / scale height) /
mu, with another mu, which hardly depends on the height (X changes by 0.2 %
in 15 km): so every closed form the bake draws the beam's first scattering
from stays, with each scatterer's own mu in it.

In the bake the geometry stays flat and only the air along the beam is
thinned, by mu over the scatterer's. A beam photon then meets a layer's air
less often than the light at that height asks for, by the same ratio, and
one scattered by the air takes the inverse as a weight.

witness's round march also shows the sun's disc through the cloud's depth
and the round air. As it is, the disc is seen through whatever the ray had
left when it was given up (lm.cutoff), which is far too much at 0.5 deg.
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beam                                                        # noqa: E402
import score_air as sa                                             # noqa: E402
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.radiance import SUN_IRRADIANCE                     # noqa: E402
from cloudyview.soar import pathtracer, shader                     # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker    # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher                # noqa: E402
from cloudyview.soar.renderer import SoarRenderer                  # noqa: E402
from cloudyview.soar.surfaces import surface_cell_m                # noqa: E402
from cloudyview.soar.uniforms import SceneState                    # noqa: E402

# The round mass is the flat one's with this for the sun's cosine `mu`.
ROUND_MU = f"""
fn round_mu(mu: f32, height: f32) -> f32 {{
    let x = {beam.EARTH_M!r} / height;
    let y = sqrt(0.5 * x) * max(mu, 0.0);
    var e = (1.0606963 + 0.55643831 * y)
          / (1.0619896 + 1.7245609 * y + y * y);
    if (y > 8.0) {{
        e = 0.56498823 / (0.06651874 + y);
    }}
    return 1.0 / (sqrt(0.5 * 3.14159265 * x) * e);
}}
"""

TRACER = (
    ("mc_air_mass(p.z, sun.z, pp.rayleigh_height, MC_FAR)",
     "mc_air_mass(p.z, round_mu(sun.z, pp.rayleigh_height),"
     " pp.rayleigh_height, MC_FAR)"),
    ("mc_air_mass(p.z, sun.z, pp.haze_height, MC_FAR)",
     "mc_air_mass(p.z, round_mu(sun.z, pp.haze_height),"
     " pp.haze_height, MC_FAR)"),
)

# tallied is 0 for a sun photon still in the beam, and 1 for any other.
BAKE = (
    ("    let z_molecules = lb_first_height(lb.rayleigh[channel], "
     "lb.rayleigh_height,\n                                      mu,",
     "    let mu_m = round_mu(mu, lb.rayleigh_height);\n"
     "    let mu_h = round_mu(mu, lb.haze_height);\n"
     "    let z_molecules = lb_first_height(lb.rayleigh[channel], "
     "lb.rayleigh_height,\n                                      mu_m,"),
    ("lb_first_height(lb.haze, lb.haze_height, mu,",
     "lb_first_height(lb.haze, lb.haze_height, mu_h,"),
    ("exp(-first / lb.rayleigh_height) / mu;",
     "exp(-first / lb.rayleigh_height) / mu_m;"),
    ("exp(-top / lb.rayleigh_height) / mu;",
     "exp(-top / lb.rayleigh_height) / mu_m;"),
    ("    let mass = (*ln).mass0\n        + mc_air_mass((*ln).z0, "
     "(*ln).dir.z, lb.rayleigh_height, s);",
     "    var along = mc_air_mass((*ln).z0, (*ln).dir.z, "
     "lb.rayleigh_height, s);\n"
     "    if ((*ln).tallied == 0u) {\n"
     "        along = along * -(*ln).dir.z\n"
     "              / round_mu(-(*ln).dir.z, lb.rayleigh_height);\n"
     "    }\n"
     "    let mass = (*ln).mass0 + along;"),
    ("    var w = lb_weight_at(ln, (*ln).s, molecules);\n",
     "    var w = lb_weight_at(ln, (*ln).s, molecules);\n"
     "    if ((*ln).tallied == 0u) {\n"
     "        w = w * round_mu(-(*ln).dir.z, select(lb.haze_height,\n"
     "                         lb.rayleigh_height, molecules))\n"
     "              / -(*ln).dir.z;\n"
     "    }\n"),
)

MARCH = (
    ("    return exp(-lm_air_tau(z, u.sun_dir.z, MC_FAR));",
     "    let mu = u.sun_dir.z;\n"
     "    return exp(-(lm.rayleigh * mc_air_mass(z, round_mu(mu,\n"
     "        lm.rayleigh_height), lm.rayleigh_height, MC_FAR)\n"
     "        + vec3<f32>(lm.haze * mc_air_mass(z, round_mu(mu,\n"
     "        lm.haze_height), lm.haze_height, MC_FAR))));"),
    ("        carry.radiance = carry.radiance + carry.exact * "
     "lm.sun_irradiance\n                 / (MC_TWO_PI",
     "        // The cloud the ray met, or, of a ray given up on the way,\n"
     "        // all there is toward the sun.\n"
     "        let cloud = select(lm_tau_from_outside(origin), depth, going);\n"
     "        carry.radiance = carry.radiance + exp(-cloud)\n"
     "                 * lm_air_sun(origin.z) * lm.sun_irradiance\n"
     "                 / (MC_TWO_PI"),
)


def rounded(source: str, edits) -> str:
    for old, new in edits:
        if source.count(old) != 1:
            raise SystemExit(f"{source.count(old)} places, not 1, with\n{old}")
        source = source.replace(old, new)
    return source + ROUND_MU


EDITS = {"pathtrace.wgsl": TRACER, "lightbake.wgsl": BAKE,
         "lightmarch.wgsl": MARCH}
assembled = shader.assemble_transport


def use_air(kind: str) -> None:
    """The Monte Carlo modules assembled from here on: as the package has
    them ("flat"), or with the beam's air round."""
    def assemble(program):
        source = assembled(program)
        return source if kind == "flat" else rounded(source, EDITS[program])
    shader.assemble_transport = assemble


def round_mass(z0, elevation, height):
    """mc_air_mass with round_mu, here."""
    x = beam.EARTH_M / height
    y = np.sqrt(0.5 * x) * np.sin(np.radians(elevation))
    e = np.where(y > 8.0, 0.56498823 / (0.06651874 + y),
                 (1.0606963 + 0.55643831 * y)
                 / (1.0619896 + 1.7245609 * y + y * y))
    return height * np.exp(-z0 / height) * np.sqrt(0.5 * np.pi * x) * e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--elevation", type=float, nargs="+",
                    default=[0.5, 1.0, 2.0, 3.0, 5.0])
    ap.add_argument("--witness", type=float, nargs="*", default=[])
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--wind", type=float, default=5.0)
    ap.add_argument("--photons", type=int, default=2 ** 27)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for e in (0.3, 0.5, 1.0, 3.0, 10.0):
        for h in (8446.0, 1500.0):
            for z in (0.0, 4000.0, 15000.0):
                off = round_mass(z, e, h) / beam.round_mass(z, e, h) - 1.0
                if abs(off) > 0.02:
                    raise SystemExit(f"the closed form is off by {off:.1%} at "
                                     f"{e} deg, {z} m, scale height {h} m")

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)

    def view_at(elevation):
        s = dict(spec, sun=dict(spec["sun"], elevation=elevation))
        return sa.view_of("opening", s, sigma, bmin, bmax, args.width)
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    E = np.asarray(SUN_IRRADIANCE)
    common = dict(bmin=bmin, bmax=bmax, periodic=periodic)
    out = {}
    for kind in ("flat", "round"):
        use_air(kind)
        pt = pathtracer.PathTracer(periodic=periodic)
        pt.upload_volume(sigma, ice_fraction=share)
        pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
        for e in args.elevation:
            t0 = time.time()
            r = pt.render(SceneState(dt_view=step, dt_light=step,
                                     ocean_enabled=True, **common),
                          view_at(e), spp=args.spp, air=air,
                          wind_speed=args.wind, sun_irradiance=E,
                          escape_radiance=(0.0,) * 3)
            if not r.complete or r.violations:
                raise SystemExit(f"{kind} {e}: {r.violations} violations")
            out[f"{kind}_{e:g}"] = r.mean.astype(np.float32)
            print(f"  tracer {kind}, {e:g} deg: {time.time() - t0:.0f} s",
                  flush=True)
        del pt
        gc.collect()
    r = SoarRenderer(periodic=periodic, tone_map=False)
    r.upload_volume(sigma)
    m = r.surface_meta
    for e in args.elevation:
        out[f"glimpse_{e:g}"] = r.render(
            SceneState(dt_view=2 * step, dt_light=2 * step,
                       ocean_enabled=True,
                       ocean_fif_dx=surface_cell_m("ocean", m),
                       ocean_tile_extent=float(m["tile_extent_m"]),
                       ocean_max_lod=int(m["mips"]) - 1, **common),
            view_at(e), frames=32)
    del r
    gc.collect()
    if args.witness:
        field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                              ice_fraction=share)
        for kind in ("flat", "round"):
            use_air(kind)
            baker = LightBaker(field)
            for e in args.witness:
                margin = (None if periodic
                          else bmax[2] / np.tan(np.radians(e)))
                light = baker.bake(
                    sun_azimuth=spec["sun"]["azimuth"], sun_elevation=e,
                    sun_irradiance=E, liquid=liquid, ice=ice, air=air,
                    margin=margin, photons=args.photons, wind_speed=args.wind)
                march = LightMarcher(baker, light, liquid=liquid, ice=ice)
                out[f"witness-{kind}_{e:g}"] = np.asarray(march.render(
                    view_at(e), wind_speed=args.wind).radiance, np.float32)
                print(f"  witness {kind}, {e:g} deg: bake "
                      f"{light.stats['sun']['seconds']:.0f} s", flush=True)
                del march, light
                gc.collect()
            del baker
            gc.collect()
    np.savez_compressed(args.out / f"{args.demo}.npz",
                        sun_irradiance=E, **out)


if __name__ == "__main__":
    main()
