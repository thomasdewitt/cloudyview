#!/usr/bin/env python
"""Thin cloud in the shade of other cloud: which of glimpse's lights makes it
brighter than the tracer's.

    python benchmarking/2026-12-18-glimpse-thin-cloud/shade.py \\
        --demo congestus --tracer DIR --out DIR [--sun-elevation 45]
    python benchmarking/2026-12-18-glimpse-thin-cloud/shade.py \\
        --table DIR --tracer DIR

Takes the views thin_cloud.py wrote to the --tracer folder and draws
glimpse's own light in each again, whole and with one of its lights left out
at a time (LIGHTS). They add up, so a light is the difference. The sun's beam
(the octaves, with the thin-cloud correction) is what is left of the whole.

The table: pixels through cloud of slant depth 0.1 to 3, more than 2 deg from
the sun, by the cloud's depth toward the sun; glimpse over the tracer, with
glimpse times 4 as in thin_tables.py, and each light's share of glimpse. For
the tracer, the share that met the cloud from the sun itself (once), from the
sun after more of the cloud, and from the sky, the sea and the air.

"directed" is a trial of a cure (DIRECTED): on a thin ray the diffused beam is
multiplied by 1 + 1.2 dir.z, as light that has leaked through cloud travels
mostly down. It comes in with the depth toward the sun and goes out with the
ray's own depth as the thin-cloud correction does. "weighted" gives that light
the beam's weight, THIN_BEAM, instead. Both are edits in memory. --pictures
writes the whole picture too, as it is and directed.
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np

import thin_cloud as tc
import thin_tables as tt
from cloudyview.soar import shader
from cloudyview.soar.renderer import SoarRenderer
from cloudyview.soar.surfaces import surface_cell_m
from cloudyview.soar.uniforms import SceneState

SCALE = 4.0
LIGHTS = {
    "ambient": ("let amb = AMBIENT_STRENGTH", "let amb = 0.0"),
    "low-sun sky": ("let sky_fill = light_transfer_split_strength",
                    "let sky_fill = 0.0"),
    "high-sun sky": ("let high_sun_fill = (1.0 - "
                     "light_transfer_split_strength)",
                     "let high_sun_fill = 0.0"),
    "diffused beam": ("let diffuse_beam = DIFFUSE_BEAM_STRENGTH",
                      "let diffuse_beam = 0.0"),
    "bounce": ("var bounce = BOUNCE_STRENGTH * bounce_frac;",
               "var bounce = 0.0;"),
}
AFTER = """                    * ISO_PHASE * u.cloud_sun,
                    phase_tint, ice_on);
"""
ON_THIN = AFTER + """                thin_col = thin_col + ice_recolor(
                    transmittance * d_tau * diffuse_beam * air_t
                    * ISO_PHASE * u.cloud_sun * (FACTOR),
                    phase_tint, ice_on);
"""
DIRECTED = (AFTER, ON_THIN.replace(
    "FACTOR", "max(1.2 * dir.z, -1.0) * (1.0 - exp(-tau_sun / 3.0))"))
WEIGHTED = (AFTER, ON_THIN.replace("FACTOR", "THIN_BEAM - 1.0"))
SHADE = ((0, 1), (1, 3), (3, 8), (8, 20), (20, 100), (100, 1e9))


def draw(args):
    files = sorted(f for f in args.tracer.glob(f"{args.demo}_*.npz")
                   if f.name.count(".") == 1 and "classes" in np.load(f))
    if not files:
        raise SystemExit(f"no tracer pictures of {args.demo} in {args.tracer}")
    sigma, _, bmin, bmax, periodic, spec, step = tc.sa.load(
        args.demo, args.main / "data" / "demos", even=True)
    whole = tc.glimpse_source(shader.assemble("ocean"), tc.OWN, 1e9)
    sources = {"whole": whole, **{
        k: tc.replaced(whole, [pair]) for k, pair in LIGHTS.items()},
        "directed": tc.replaced(whole, [DIRECTED]),
        "weighted": tc.replaced(whole, [WEIGHTED])}
    if args.pictures:
        plain = shader.assemble("ocean")
        sources |= {"picture": plain,
                    "picture directed": tc.replaced(plain, [DIRECTED])}
    out = {f: {} for f in files}
    for name, source in sources.items():
        r = SoarRenderer(periodic=periodic, tone_map=False,
                         shader_source=source)
        r.upload_volume(sigma)
        m = r.surface_meta
        state = SceneState(
            bmin=bmin, bmax=bmax, periodic=periodic, dt_view=2 * step,
            dt_light=2 * step, ocean_enabled=name.startswith("picture"),
            ocean_fif_dx=surface_cell_m("ocean", m),
            ocean_tile_extent=float(m["tile_extent_m"]),
            ocean_max_lod=int(m["mips"]) - 1)
        for f in files:
            width = np.load(f)["T"].shape[1]
            view = tc.view_named(f.stem.split("_", 1)[1], spec, sigma, bmin,
                                 bmax, width, args.sun_elevation, args.fov)
            out[f][name] = r.render(state, view, frames=args.frames)
        del r
        gc.collect()
        print(f"{args.demo}: {name}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for f, o in out.items():
        np.savez_compressed(args.out / f.name, **{
            k: o["whole"] - a if k in LIGHTS else a for k, a in o.items()})


def table(args):
    print("pixels, glimpse x 4 over the tracer, and the share of glimpse's "
          "light by its source; then the tracer's once, more, sky and sea")
    total = {}
    for f in sorted(args.table.glob("*.npz")):
        o = tt.load(args.tracer / f.name, 2.0)
        z, t = np.load(f), np.load(args.tracer / f.name)
        wall = float((t["cloud_sun"] @ tt.LUM) / np.pi)
        own = {k: SCALE * (z[k] @ tt.LUM) / wall for k in z.files
               if not k.startswith("picture")}
        own["beam"] = own["whole"] - sum(own[k] for k in LIGHTS)
        thin = (o["tau"] > 0.1) & (o["tau"] < 3) & (o["angle"] > 2)
        for lo, hi in SHADE:
            k = thin & (o["tau_sun"] >= lo) & (o["tau_sun"] < hi)
            if k.sum() < 200:
                continue
            row = np.array([k.sum(), o["t_own"][k].sum(),
                            o["t_once"][k].sum(), o["t_sky"][k].sum(),
                            own["whole"][k].sum(), own["beam"][k].sum(),
                            *(own[name][k].sum() for name in (
                                *LIGHTS, "directed", "weighted"))])
            line(f"{f.stem}, {lo:g}-{hi:g}", row)
            way = ("ice" if o["ice"][k].mean() > 0.5 else "droplets") + (
                ", down" if t["dir_z"].mean() < 0 else ", up")
            total[way, lo, hi] = total.get((way, lo, hi), 0) + row
    print()
    for (way, lo, hi), row in sorted(total.items()):
        line(f"all {way}, {lo:g}-{hi:g}", row)


def line(name, row):
    n, tracer, once, sky, whole, *lights, directed, weighted = row
    print(f"{name:38s}{n:8.0f} {whole / tracer:5.2f} directed "
          f"{directed / tracer:.2f} weighted {weighted / tracer:.2f}  "
          + "  ".join(
        f"{k} {v / whole:.2f}" for k, v in zip(("beam", *LIGHTS), lights))
        + f"  | {once / tracer:.2f} {1 - (once + sky) / tracer:.2f} "
          f"{sky / tracer:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo")
    ap.add_argument("--tracer", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--table", type=Path)
    ap.add_argument("--sun-elevation", type=float, default=None)
    ap.add_argument("--pictures", action="store_true")
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    args = ap.parse_args()
    if args.table:
        return table(args)
    return draw(args)


if __name__ == "__main__":
    sys.exit(main())
