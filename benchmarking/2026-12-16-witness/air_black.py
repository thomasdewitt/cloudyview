#!/usr/bin/env python
"""congestus over a black floor, the floor's pixels (clear air all the way
down) looking 60 degrees down: witness over the tracer for the light the air
scattered after something else had, as the haze, its lobe, the air's grid and
the cloud are changed one at a time; and the tracer against itself.

The first scattering is taken out of both by the march's own (exact there to
0.0005 of the whole, results.md). One scene each case, rendered by both.
Writes air_black.json.

    python benchmarking/2026-12-16-witness/air_black.py --out DIR --checks
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                         # noqa: E402
assert Path(sa.__file__).resolve().is_relative_to(HERE), sa.__file__
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa
from cloudyview.soar.lightmarch import LightMarcher            # noqa: E402
from cloudyview.soar.pathtracer import PathTracer              # noqa: E402
from cloudyview.soar.uniforms import SceneState                # noqa: E402

H = sa.DEFAULT_HAZE
# name: haze, its g, cloud or none, the grids (m; 0 the profile alone)
CASES = {"base": (H, None, True, (1000.0, 0.0, 500.0, 2000.0)),
         "no haze": (0.0, None, True, (1000.0,)),
         "half haze": (H / 2, None, True, (1000.0,)),
         "twice the haze": (2 * H, None, True, (1000.0,)),
         "haze, g 0": (H, 0.0, True, (1000.0,)),
         "no cloud": (H, None, False, (1000.0,))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", nargs="*", default=list(CASES))
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument("--photons", type=int, default=1 << 27)
    ap.add_argument("--checks", action="store_true",
                    help="the tracer against itself, and a second bake")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        "congestus", Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)
    views = {n: sa.view_of(n, spec, sigma, bmin, bmax, 480)
             for n in ("dn60a0", "dn60a180")}
    mask = {}
    liquid, ice = scattering.liquid(), scattering.ice()
    lum = np.asarray(LUM, np.float64)
    sun = spec["sun"]
    done = args.out / "air_black.json"
    out = json.loads(done.read_text()) if done.exists() else {}

    def trace(field, sh, air, seed=0, spp=args.spp, peak=scattering.PEAK_SHARE):
        pt = PathTracer(periodic=True)
        pt.upload_volume(field, ice_fraction=sh)
        pt.set_phase(liquid, ice, peak_share=peak)
        state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                           periodic=True, ocean_enabled=False)
        res = {}
        for n, v in views.items():
            r = pt.render(state, v, spp=spp, air=air, sun_irradiance=sa.E,
                          seed=seed, wind_speed=None)
            if not r.complete or r.violations:
                raise SystemExit(f"tracer: {r.violations} violations")
            res[n] = (r.mean @ lum, r.luminance_se)
        del pt
        gc.collect()
        return res

    def march(baker, light, first=False, grid=True, ice=ice):
        m = LightMarcher(baker, light, liquid=liquid,
                         ice=ice)
        res = {}
        for n, v in views.items():
            r = m.render(v, sub=2, wind_speed=None, grid=grid,
                         even_gain=0.0 if first else 1.0)
            res[n] = r.radiance.astype(np.float64) @ lum
            if n not in mask:
                mask[n] = r.depth <= 0.05
        del m
        gc.collect()
        return res

    for case in args.case:
        haze, g, cloud, grids = CASES[case]
        kw = {} if g is None else {"haze_g": g}
        air = Air(haze_dry=haze,
                  relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY, **kw)
        fld = sigma if cloud else np.zeros_like(sigma)
        sh = share if cloud else None
        t0 = time.time()
        tr = trace(fld, sh, air)
        field = FieldOnDevice(fld, bmin=bmin, bmax=bmax, periodic=True,
                              ice_fraction=sh)
        baker = LightBaker(field)

        def bake(grid_m, seed=0):
            return baker.bake(
                sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
                sun_irradiance=sa.E, liquid=liquid, ice=ice if cloud else None,
                air=air, margin=None, grid_m=grid_m, photons=args.photons,
                rounds=8, seed=seed, wind_speed=None)
        wit, light = {}, None
        for gm in sorted(grids, reverse=True):
            if gm:
                light = bake(gm)
            wit[gm] = march(baker, light, grid=gm > 0,
                            ice=ice if cloud else None)
        first = march(baker, light, first=True,
                      ice=ice if cloud else None)
        seed2 = march(baker, bake(1000.0, seed=1)) if (
            args.checks and case == "base") else None
        baker = field = light = None
        gc.collect()
        for n in views:
            m = mask[n]
            t, se = tr[n]
            T0, F0 = t[m].mean(), first[n][m].mean()
            s = float(np.sqrt((se[m] ** 2).sum()) / m.sum())
            rec = out.setdefault(case, {})[n] = {
                "pixels": int(m.sum()), "tracer": T0, "tracer_se": s,
                "first": F0, "witness": {str(k): float(w[n][m].mean())
                                         for k, w in wit.items()}}
            print(f"{case:15s} {n:9s} tracer {T0:.5f} +- {s:.6f}, first "
                  f"{F0/T0:.3f} of it; witness/tracer whole, rest: " + "  ".join(
                      f"[{int(k)} m] {w[n][m].mean()/T0:.3f}, "
                      f"{(w[n][m].mean()-F0)/(T0-F0):.3f}"
                      for k, w in wit.items())
                  + f"  excess {wit[1000.0][n][m].mean()-T0:+.5f}", flush=True)
            if seed2 is not None:
                rec["seed2"] = float(seed2[n][m].mean())
                print(f"     a second bake's seed: {seed2[n][m].mean()/T0:.4f}"
                      f" against {wit[1000.0][n][m].mean()/T0:.4f}")
        print(f"     {time.time()-t0:.0f} s", flush=True)
        if args.checks and case == "base":
            for word, kw in (("seed 1", dict(seed=1)),
                             ("8192 spp", dict(seed=2, spp=8192)),
                             ("the peak followed whole, 8192 spp",
                              dict(seed=3, spp=8192, peak=0.0))):
                r = trace(fld, sh, air, **kw)
                for n in views:
                    m = mask[n]
                    q = r[n][0][m].mean() / tr[n][0][m].mean()
                    e = float(np.sqrt((r[n][1][m] ** 2).sum())
                              / r[n][0][m].sum())
                    out[case][n][word] = q
                    print(f"     tracer, {word}: {n} {q:.4f} +- {e:.4f}",
                          flush=True)
        (args.out / "air_black.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
