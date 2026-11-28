#!/usr/bin/env python
"""A reference render by behold's local-majorant integrator, and the scene
it rendered, in the form the WGSL path tracer takes.

Run it with the environment of a checkout that has cloudyview.local_majorant
(the behold-majorants branch); it reads that checkout and writes only to
--out:

    cd ../cloudyview-census && uv run --extra behold python \\
        ../cloudyview/benchmarking/2026-11-28-full-monte-carlo/behold_reference.py \\
        --field data/TWPICE_subvolume_128x128_5km.nc --view above --out DIR

The scene is behold's own (its sun and sky, its Mie table, its matte sea)
with three things pinned so that the two renderers are given the same
problem:

- the outermost plane of cells on every face of the field is set to zero.
  Mitsuba's grid mirrors at a face and the WGSL field tapers to zero there;
  with empty outer cells both read zero;
- the film's reconstruction filter is a box, one pixel wide, which is the
  WGSL tracer's uniform draw over the pixel;
- with --ice-as-liquid, the ice's extinction is kept and scattered with the
  liquid phase function. Without it a field with ice is rendered as behold
  renders it, the two phase functions mixed by the ice fraction.

The phase functions written out are the ones the checkout's behold hands
Mitsuba, read back from its scene: values evenly spaced in the scattering
cosine, backward first. A behold from before 2026-11-28 builds each from
two tables mixed half and half (and has the ice one back to front); a later
one hands over cloudyview.phase's. Either way the tracer is given the same
function the reference used.

It writes scene.json (the box, camera, sun and sea in metres and degrees),
sigma.npy (m^-1), phase.npy (behold's phase function at its table's nodes),
sky.npy (the sky-only emitter's radiance, rows from the horizon to the
zenith) and the sun's irradiance, then reference_mean.npy and
reference_se.npy: the mean of --passes passes of --spp-per-pass samples and
the standard error of its luminance from the scatter of the passes.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

LUM = np.array((0.2126, 0.7152, 0.0722))
MAX_DEPTH = 1 << 20
# (relative position, azimuth, elevation, horizontal fov), behold's
# conventions: x and y in units of the half-box, z = -1 at the sea and +1 at
# the top of the data.
VIEWS = {
    "above": ((-1.9, -1.7, 1.9), 48.0, -32.0, 55.0),
    "below": ((0.1, -0.2, -0.95), 20.0, 62.0, 90.0),
}
SKY_ROWS, SKY_COLS = 361, 1440


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", required=True,
                    help="a NetCDF file, or one of tools/behold_fields.py's "
                         "names (twpice, dycoms, ...) with --demo-src")
    ap.add_argument("--demo-src", type=Path, default=None)
    ap.add_argument("--crop", type=int, default=0,
                    help="keep a window of 2 x CROP columns a side around "
                         "the thickest column (behold_fields.column_crop)")
    ap.add_argument("--ice-as-liquid", action="store_true",
                    help="keep the ice's extinction and scatter it with the "
                         "liquid phase function")
    ap.add_argument("--view", choices=sorted(VIEWS), required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, nargs=2, default=(240, 160))
    ap.add_argument("--sun", type=float, nargs=2, default=(100.0, 51.5),
                    metavar=("AZIMUTH", "ELEVATION"))
    ap.add_argument("--passes", type=int, default=64)
    ap.add_argument("--spp-per-pass", type=int, default=16)
    ap.add_argument("--transmittance-rr", type=float, default=0.1)
    ap.add_argument("--peak-by-shadow", action="store_true",
                    help="the reference gathers the forward peak by its "
                         "shadow rays (local_majorant's peak_by_shadow, "
                         "with sky_by_escape), and the functions' rests "
                         "are written out for the tracer to do the same")
    ap.add_argument("--scene-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import cloudyview as cv
    import importlib
    B = importlib.import_module("cloudyview.behold")   # the name is also a function
    from cloudyview import local_majorant
    from cloudyview import radiative_transfer as rt

    if Path(args.field).suffix == ".nc":
        field = cv.load(args.field)
    else:
        import sys
        sys.path.insert(0, str(Path(B.__file__).resolve().parents[1] / "tools"))
        import behold_fields as bf
        field = bf.load(args.field, args.demo_src)
    if args.crop:
        import sys
        sys.path.insert(0, str(Path(B.__file__).resolve().parents[1] / "tools"))
        import behold_fields as bf
        field, window = bf.column_crop(field, args.crop)
        print("cropped to columns", window)
    has_ice = field.iwc is not None and float(np.max(field.iwc)) > 0
    mixed = has_ice and not args.ice_as_liquid
    sigma, ice, geom, dx, dy, dz = B._prepare_extinction(field)
    sigma = np.array(sigma, np.float32)
    ice = np.array(ice, np.float32) if (mixed and ice is not None) else None
    for axis in range(3):
        face = [slice(None)] * 3
        for end in (0, -1):
            face[axis] = end
            sigma[tuple(face)] = 0.0

    pos, az, el, fov = VIEWS[args.view]
    camera = cv.Camera(position=pos, azimuth=az, elevation=el, fov=fov)
    vc = B._build_view_config(geom, camera, args.sun[0], args.sun[1],
                              "custom", args.spp_per_pass, tuple(args.size),
                              MAX_DEPTH, -1)
    sd = rt.mitsuba_scene_dict(sigma, dx, dy, dz, vc, spp=vc["spp"],
                               ice_fraction=ice, ar_x=vc["ar_x"],
                               ar_y=vc["ar_y"], height_z=vc["height_z"],
                               verbose=False)
    sd["sensor"]["film"]["rfilter"] = {"type": "box"}

    # --- the scene, for the WGSL tracer -------------------------------------
    scale = 0.5 * geom.height_z                  # metres per scene unit
    z0 = geom.z_bottom + scale                   # the cube's centre (m)

    def to_metres(p):
        return [p[0] * scale, p[1] * scale, p[2] * scale + z0]

    emitter = dict(sd["sunsky"])
    sky = mi.load_dict({**emitter, "sun_scale": 0.0})
    sun = mi.load_dict({**emitter, "sky_scale": 0.0})
    # The sky table. Azimuth from +y toward +x, as the tracer reads it.
    rows = np.linspace(0.0, 0.5 * math.pi, SKY_ROWS)
    cols = (np.arange(SKY_COLS) + 0.5) / SKY_COLS * 2 * math.pi
    e, a = np.meshgrid(rows, cols, indexing="ij")
    d = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)],
                 axis=-1).reshape(-1, 3).astype(np.float32)
    si = dr.zeros(mi.SurfaceInteraction3f, d.shape[0])
    si.wi = -mi.Vector3f(d[:, 0], d[:, 1], d[:, 2])
    sky_table = np.array(sky.eval(si)).T.reshape(SKY_ROWS, SKY_COLS, 3)
    # Below the horizon, for the record.
    si1 = dr.zeros(mi.SurfaceInteraction3f, 1)
    si1.wi = -mi.Vector3f(0.6, 0.0, -0.8)
    below = np.array(sky.eval(si1)).ravel()
    # The sun's irradiance as the reference's shadow rays weigh it: the mean
    # weight of the sun-only emitter's own direction samples.
    n = 1 << 22
    rng = mi.PCG32(size=n)
    it = dr.zeros(mi.Interaction3f, n)
    _, weight = sun.sample_direction(
        it, mi.Point2f(rng.next_float32(), rng.next_float32()))
    sun_irradiance = np.array(weight).reshape(3, -1).mean(axis=1) \
        if np.array(weight).shape[0] == 3 else np.array(weight).mean(axis=0)
    sun_dir = np.array(emitter["sun_direction"], np.float64)
    sun_dir /= np.linalg.norm(sun_dir)

    def unit(v):
        h = 2.0 / (v.size - 1)
        return v / (2 * math.pi * 0.5 * (v[1:] + v[:-1]).sum() * h)

    def table(node):
        """The function a phase node of behold's scene dict stands for, on
        tabphase's grid: a tabphase's own values, or a fixed-weight mix of
        two tables of one length."""
        if node["type"] == "tabphase":
            return unit(np.array([float(x) for x in node["values"].split(",")]))
        if node["type"] == "blendphase" and isinstance(node["weight"], float):
            w = node["weight"]
            return (1.0 - w) * table(node["phase_0"]) + w * table(node["phase_1"])
        raise ValueError(f"cannot tabulate a {node['type']} phase node")

    node = sd["cloud"]["interior"]["phase"]
    if ice is not None:
        phase = table(node["phase_0"])       # liquid where the weight is 0
        np.save(args.out / "phase_ice.npy", table(node["phase_1"]))
        np.save(args.out / "ice_fraction.npy", ice)
    else:
        phase = table(node)
    if args.peak_by_shadow:
        from cloudyview import phase as tables
        np.save(args.out / "phase_rest.npy", unit(tables.cosine_table(
            *tables.liquid_rest())))
        if ice is not None:
            np.save(args.out / "phase_ice_rest.npy", unit(tables.cosine_table(
                *tables.ice_rest())))

    ocean = sd["ocean"]["to_world"].matrix if "ocean" in sd else None
    scene = {
        "field": str(args.field), "view": args.view,
        "shape": list(sigma.shape),
        "bmin": to_metres([-vc["ar_x"], -vc["ar_y"], -1.0]),
        "bmax": to_metres([vc["ar_x"], vc["ar_y"], 1.0]),
        "camera_position": to_metres(vc["camera_origin"]),
        "azimuth": az, "elevation": el, "fov": fov,
        "size": list(args.size),
        "sun_azimuth": args.sun[0], "sun_elevation": args.sun[1],
        "sun_direction": sun_dir.tolist(),
        "sun_irradiance": sun_irradiance.tolist(),
        "sky_below_horizon": below.tolist(),
        "sea_z": None if ocean is None else float(np.array(ocean)[2, 3]) * scale + z0,
        "sea_half_width_m": None if ocean is None else float(np.array(ocean)[0, 0]) * scale,
        "sea_reflectance": vc["ocean_reflectance"],
        "crop": args.crop, "ice_as_liquid": bool(has_ice and not mixed),
        "mixed_phase": bool(ice is not None),
        "peak_by_shadow": bool(args.peak_by_shadow),
        "peak_share": 0.5 if args.peak_by_shadow else 0.0,
        "albedo": 0.9999, "transmittance_rr": args.transmittance_rr,
        "turbidity": vc["turbidity"],
    }
    np.save(args.out / "sigma.npy", sigma)
    np.save(args.out / "phase.npy", phase)
    np.save(args.out / "sky.npy", sky_table.astype(np.float32))
    (args.out / "scene.json").write_text(json.dumps(scene, indent=1))
    print(json.dumps({k: scene[k] for k in ("bmin", "bmax", "camera_position",
                                            "sun_irradiance", "sea_z",
                                            "sky_below_horizon")}))
    if args.scene_only:
        return

    # --- the reference ---------------------------------------------------------
    sigma_scene = (sigma * vc["extinction_multiplier"] * scale).astype(np.float32)
    scn, integrator = local_majorant.build(
        sd, sigma_scene, brick=4, max_depth=MAX_DEPTH, rr_depth=-1,
        transmittance_rr=args.transmittance_rr,
        **({"sky_by_escape": True, "peak_by_shadow": True}
           if args.peak_by_shadow else {}))
    total = None
    total_lum_sq = None
    t0 = time.perf_counter()
    for k in range(args.passes):
        img = np.array(mi.render(scn, spp=args.spp_per_pass, seed=1000 + k,
                                 integrator=integrator), np.float64)[..., :3]
        lum = img @ LUM
        total = img if total is None else total + img
        total_lum_sq = lum * lum if total_lum_sq is None else total_lum_sq + lum * lum
    seconds = time.perf_counter() - t0
    mean = total / args.passes
    lum = mean @ LUM
    var = np.maximum(total_lum_sq / args.passes - lum * lum, 0.0) \
        * args.passes / (args.passes - 1)
    np.save(args.out / "reference_mean.npy", mean)
    np.save(args.out / "reference_se.npy", np.sqrt(var / args.passes))
    (args.out / "reference.json").write_text(json.dumps({
        "passes": args.passes, "spp_per_pass": args.spp_per_pass,
        "seconds": seconds,
        "paths_per_second": args.passes * args.spp_per_pass
        * args.size[0] * args.size[1] / seconds}, indent=1))
    print(f"reference: {args.passes * args.spp_per_pass} spp in {seconds:.1f} s")


if __name__ == "__main__":
    main()
