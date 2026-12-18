#!/usr/bin/env python
"""What the ice's share per 2 x 2 x 2 block costs the picture.

    cd <checkout>; uv run --extra dev python \\
        benchmarking/2026-12-17-ice-blocks/ice_blocks.py \\
        --demo utah-convection --out DIR [--view opening under dn30a0]
        [--width 640] [--spp 1024] [--photons 2**27]

One field and one scene as score_air.py makes them (the demo's extinction on
its own levels, behold's haze, a black floor, the sun's irradiance 1, the
views it names), under three ice shares:

  voxel     the share per voxel as it was before 2026-12-17: 0 in every
            voxel without extinction;
  block     per 2 x 2 x 2 block (ice_share.ice_share), as now;
  filled    with --filled, per voxel, the empty voxels filled as ice_share
            fills them (per = 1), which tells the fill's part of the change
            from the halving's. Its block sums are float64 on the field's
            own grid, 16 bytes a voxel and more: only for a small field (on
            utah-convection it took the process past 85 GB).

Run a large field in a scope of its own with a memory cap, so that a run
that outgrows it is the only thing killed:

    systemd-run --user --scope --quiet -p MemoryMax=40G \\
        -p MemorySwapMax=0 uv run --extra dev python ...

The path tracer renders each view with `voxel` and with `block`, from the
same seed, so that the two runs' paths stay together until the shares
differ, and with `voxel` from a second seed, which says what noise alone
does to the same statistics. witness bakes a light with `voxel` (seeds 0
and 1) and with `block`, and marches: the voxel light over each share (what
the march's read of the share costs), the block light over the block share
(the whole change), and the second seed's light (the bake's noise). A light
marched over another share than it was baked with is let past the field's
fingerprint for this comparison only.

The scores are over cloud pixels (the march's optical depth along the ray
above 1) and over all of them: the ratio of the sums of luminance, and the
share of pixels whose ratio is more than 2 % from 1.
"""

import argparse
import dataclasses
import gc
import json
import math
import resource
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-16-witness"))
import score_air as sa                                           # noqa: E402
from cloudyview import ice_share, scattering                     # noqa: E402
from cloudyview.atmosphere import Air                            # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa
from cloudyview.soar.lightmarch import LightMarcher              # noqa: E402
from cloudyview.soar.pathtracer import PathTracer                # noqa: E402
from cloudyview.soar.uniforms import SceneState                  # noqa: E402

OFF = 0.02


def compare(a, b, mask):
    """a against b over `mask`: the ratio of the sums of luminance and the
    share of pixels more than OFF from 1."""
    la, lb = a.reshape(-1, 3) @ LUM, b.reshape(-1, 3) @ LUM
    m = mask.reshape(-1) & (lb > 0)
    r = la[m] / lb[m]
    return {"pixels": int(m.sum()), "ratio": float(la[m].sum() / lb[m].sum()),
            "off": float(np.mean(np.abs(r - 1.0) > OFF)),
            "q99": float(np.quantile(np.abs(r - 1.0), 0.99))}


def peak_gb():
    """The most this process has held resident, in GB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def fields(demo, demo_src, filled):
    """The demo as score_air.load gives it, the extinction in half precision
    as the GPU takes it, and its ice shares, eight bits each."""
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(demo, demo_src)
    if share is None:
        raise SystemExit(f"{demo} has no ice")
    print(f"{demo}: loaded {sigma.shape}, peak {peak_gb():.1f} GB",
          flush=True)

    def read(i0, i1):
        total = sigma[i0:i1].astype(np.float64)
        return total, share[i0:i1] * total

    shares = {name: ice_share.share_of_sums(
        *ice_share.block_sums(read, sigma.shape, per))
        for name, per in [("block", 2)] + [("filled", 1)] * filled}
    shares["voxel"] = ice_share.texels(share, sigma.shape)
    half = sigma.astype(np.float16)
    print(f"  shares made, peak {peak_gb():.1f} GB", flush=True)
    return half, shares, bmin, bmax, periodic, spec, step


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--view", nargs="*", default=["opening", "under",
                                                   "dn30a0", "dn30a180"])
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--photons", type=int, default=1 << 27)
    ap.add_argument("--filled", action="store_true",
                    help="the third share (the head of the file); small "
                         "fields only")
    ap.add_argument("--rh", type=float, default=sa.DEFAULT_RELATIVE_HUMIDITY)
    ap.add_argument("--haze", type=float, default=sa.DEFAULT_HAZE)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, shares, bmin, bmax, periodic, spec, step = fields(
        args.demo, args.main / "data" / "demos", args.filled)
    sun = spec["sun"]
    views = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in args.view}
    air = Air(haze_dry=args.haze, relative_humidity=args.rh)
    liquid, ice = scattering.liquid(), scattering.ice()

    tracers = {}
    for name, seed in (("voxel", 0), ("block", 0), ("voxel", 1)):
        todo = {}
        for v in views:
            path = args.out / f"tracer_{name}_s{seed}_{v}.npy"
            if path.exists():
                tracers[name, seed, v] = np.load(path)
            else:
                todo[v] = path
        if not todo:
            continue
        pt = PathTracer(periodic=periodic)
        pt.upload_volume(sigma, ice_fraction=shares[name])
        pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
        state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                           periodic=periodic, ocean_enabled=False)
        for v, path in todo.items():
            r = pt.render(state, views[v], spp=args.spp, air=air,
                          sun_irradiance=sa.E, seed=seed)
            if not r.complete or r.violations:
                raise SystemExit(f"the tracer did not finish cleanly: "
                                 f"{r.violations} violations, {r.violation}")
            np.save(path, r.mean)
            tracers[name, seed, v] = r.mean
            print(f"  tracer {name} seed {seed} {v}: done", flush=True)
        del pt
        gc.collect()

    margin = None if periodic else bmax[2] / math.tan(
        math.radians(sun["elevation"]))
    lights, marches, depth = {}, {}, {}
    for name in ["voxel"] + ["filled"] * args.filled + ["block"]:
        field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                              ice_fraction=shares[name])
        baker = LightBaker(field)
        for seed in {"voxel": (0, 1), "filled": (), "block": (0,)}[name]:
            light = baker.bake(
                sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
                sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air,
                margin=margin, photons=args.photons, rounds=8, seed=seed)
            st = light.stats["sun"]
            print(f"  light {name} seed {seed}: violations "
                  f"{st['violations']}, cut {st['cut']}", flush=True)
            lights[name, seed] = light
        for lname, lseed in {"voxel": [("voxel", 0), ("voxel", 1)],
                             "filled": [("voxel", 0)],
                             "block": [("voxel", 0), ("block", 0)]}[name]:
            # The light marched over another share than it was baked with:
            # past the fingerprint, for this comparison only.
            light = dataclasses.replace(lights[lname, lseed],
                                        fingerprint=field.fingerprint)
            march = LightMarcher(baker, light, liquid=liquid, ice=ice)
            for v, view in views.items():
                r = march.render(view, sub=2)
                marches[name, lname, lseed, v] = r.radiance.astype(np.float64)
                np.save(args.out / f"witness_{name}_L{lname}{lseed}_{v}.npy",
                        r.radiance)
                if name == "voxel" and (lname, lseed) == ("voxel", 0):
                    depth[v] = r.depth
            del march
        del baker, field
        gc.collect()

    pairs = {
        "tracer: block / voxel": lambda v: (tracers["block", 0, v],
                                            tracers["voxel", 0, v]),
        "tracer noise: seed 1 / seed 0": lambda v: (tracers["voxel", 1, v],
                                                    tracers["voxel", 0, v]),
        "witness read: block / voxel": lambda v: (
            marches["block", "voxel", 0, v], marches["voxel", "voxel", 0, v]),
        "witness light: block's / voxel's": lambda v: (
            marches["block", "block", 0, v], marches["block", "voxel", 0, v]),
        "witness light noise: seed 1 / seed 0": lambda v: (
            marches["voxel", "voxel", 1, v], marches["voxel", "voxel", 0, v]),
        "witness all: block / voxel": lambda v: (
            marches["block", "block", 0, v], marches["voxel", "voxel", 0, v]),
    }
    if args.filled:
        pairs["witness read: filled / voxel"] = lambda v: (
            marches["filled", "voxel", 0, v], marches["voxel", "voxel", 0, v])
        pairs["witness read: block / filled"] = lambda v: (
            marches["block", "voxel", 0, v], marches["filled", "voxel", 0, v])
    out = {"demo": args.demo, "field": list(sigma.shape),
           "block": list(shares["block"].shape), "periodic": periodic,
           "spp": args.spp, "photons": args.photons, "views": {}}
    for v, view in views.items():
        keep, masks = sa.kinds(view, depth[v], np.zeros(depth[v].shape))
        out["views"][v] = {}
        print(f"\n{args.demo} {v}: cloud pixels {masks['cloud'].mean():.1%}")
        for label, pick in pairs.items():
            a, b = pick(v)
            s = {"cloud": compare(a, b, masks["cloud"]),
                 "all": compare(a, b, keep)}
            out["views"][v][label] = s
            c, al = s["cloud"], s["all"]
            print(f"  {label:38s} cloud {c['ratio']:.4f}, "
                  f"{100 * c['off']:5.2f}% > 2% off, q99 {c['q99']:.3f} | "
                  f"all {al['ratio']:.4f}, {100 * al['off']:5.2f}%",
                  flush=True)
    print(f"\npeak {peak_gb():.1f} GB", flush=True)
    (args.out / "ice_blocks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
