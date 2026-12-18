#!/usr/bin/env python
"""congestus over a black floor: the light the clear air scatters toward a
camera looking 60 degrees down, at points, the tracer's against witness's.

Two sets of points at the same heights, for the same lines of sight: `seen`,
on the rays of pixels whose ray meets no cloud down to the floor; and
`anywhere`, the same heights and directions at places drawn evenly over the
period, in clear air but with no condition on the line of sight. If witness
is right for the second and not for the first, the error is the selection of
clear lines; if it is wrong for both, it is the bake's amount or shape.

At each point the tracer's radiance arriving from every direction is taken as
six cube faces. Against it: the scalar flux (the grid's, and the profile's),
and the light scattered toward the camera by the molecules and by the haze
(the bake's radiance by direction at that height, times the grid's ratio, as
lightmarch.wgsl takes it). The same sum is also cut by where the light
arrives from: the angle from the direction the camera looks.

Writes points.json; prints the sums, each with its standard error over the
points.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                         # noqa: E402
assert Path(sa.__file__).resolve().is_relative_to(HERE), sa.__file__
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa
from cloudyview.soar.pathtracer import PathTracer              # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      camera_basis)

FACES = [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0),
         (0.0, 89.999), (0.0, -89.999)]
AHEAD = (0.0, 15.0, 30.0, 60.0, 90.0, 180.0)


def lin(a, f):
    f = min(max(f, 0.0), a.shape[0] - 1.0)
    i = min(int(math.floor(f)), a.shape[0] - 2)
    return (1 - (f - i)) * a[i] + (f - i) * a[i + 1]


def wrap(a, f):
    i, n = int(math.floor(f)), a.shape[0]
    return (1 - (f - i)) * a[i % n] + (f - i) * a[(i + 1) % n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--view", default="dn60a0")
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--face", type=int, default=32)
    ap.add_argument("--spp", type=int, default=1024)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        "congestus", Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)
    lo, hi = np.asarray(bmin, np.float64), np.asarray(bmax, np.float64)
    shape = np.array(sigma.shape)
    vox = (hi - lo) / shape
    sun = spec["sun"]
    s3 = np.asarray(camera_basis(sun["azimuth"], sun["elevation"])[0], float)
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid, ice = scattering.liquid(), scattering.ice()
    lum = np.asarray(LUM, np.float64)
    view = sa.view_of(args.view, spec, sigma, bmin, bmax, 480)
    cam = np.asarray(view.camera_position, np.float64)
    dirs = sa.ray_dirs(view).reshape(-1, 3)

    def sigma_at(p):
        q = p.copy()
        q[:, :2] = lo[:2] + np.mod(q[:, :2] - lo[:2], (hi - lo)[:2])
        i = np.floor((q - lo) / vox).astype(int)
        inside = (i[:, 2] >= 0) & (i[:, 2] < shape[2])
        i = np.clip(i, 0, shape - 1)
        return np.where(inside, sigma[i[:, 0], i[:, 1], i[:, 2]], 0.0), q

    def clear_down(d):
        """Whether the camera's ray along d meets no cloud to the floor."""
        n = int(math.ceil(cam[2] / -d[2] / (0.5 * vox.min())))
        t = (np.arange(n) + 0.5) / n * cam[2] / -d[2]
        return sigma_at(cam + t[:, None] * d)[0].max() == 0.0

    # --- the bake
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=True,
                          ice_fraction=share)
    baker = LightBaker(field)
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air, margin=None,
        grid_m=1000.0, photons=1 << 27, rounds=8, seed=0, wind_speed=None)
    del field, baker
    grid = np.moveaxis(light.air_grid.astype(np.float64), 2, 0)
    cell, glo, dz = light.air_grid_cell, light.air_grid_lo, light.level_dz
    prof = light.profile.astype(np.float64)
    rad = light.profile_radiance.astype(np.float64)
    nm, nf = rad.shape[1:3]
    g = light.air["haze_g"]
    hz = air.haze_height
    print("the bake's air:", {k: np.round(v, 8) for k, v in light.air.items()
                              if np.size(v) <= 3}, flush=True)

    def bins(t):
        m = np.minimum(((t[:, 2] + 1) * 0.5 * nm).astype(int), nm - 1)
        a = np.arctan2(np.abs(t[:, 0] * s3[1] - t[:, 1] * s3[0]),
                       t[:, :2] @ s3[:2])
        return m, np.minimum((a / np.pi * nf).astype(int), nf - 1)

    # --- the points: the height drawn as the air's extinction falls, haze's
    # scale height; the two sets share each height and direction
    rng = np.random.default_rng(5)
    pts = []
    while len(pts) < args.count:
        d = dirs[rng.integers(len(dirs))]
        if not clear_down(d):
            continue
        u = (len(pts) + rng.random()) / args.count
        top = min(cam[2], 4000.0)
        z = -hz * math.log(1 - u * (1 - math.exp(-top / hz)))
        pts.append((d, z))
    pt = PathTracer(periodic=True)
    pt.upload_volume(sigma, ice_fraction=share)
    pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                       periodic=True, ocean_enabled=False)
    rows = []
    for k, (d, z) in enumerate(pts):
        while True:
            q = np.array([*(lo[:2] + rng.random(2) * (hi - lo)[:2]), z])
            if sigma_at(q[None])[0][0] == 0.0:
                break
        for word, p in (("seen", cam + d * (cam[2] - z) / -d[2]),
                        ("anywhere", q)):
            p = sigma_at(p[None])[1][0]
            L, W, D = [], [], []
            for az, el in FACES:
                v = ViewState(camera_position=p.tolist(), azimuth=az,
                              elevation=el, fov=90.0,
                              output_size=(args.face,) * 2,
                              render_size=(args.face,) * 2,
                              sun_azimuth=sun["azimuth"],
                              sun_elevation=sun["elevation"])
                r = pt.render(state, v, spp=args.spp, air=air,
                              sun_irradiance=sa.E, seed=k, wind_speed=None)
                if not r.complete or r.violations:
                    raise SystemExit(f"tracer: {r.violations} violations")
                e = sa.ray_dirs(v).reshape(-1, 3)
                f = e.mean(axis=0)
                f /= np.linalg.norm(f)
                L.append(r.mean.reshape(-1, 3) @ lum)
                W.append(np.clip(e @ f, 0, None) ** 3)
                D.append(e)
            L, W, D = map(np.concatenate, (L, W, D))
            W = W * 4 * math.pi / W.sum()
            keep = D @ s3 < math.cos(math.radians(2.0))
            zf = z / dz - 0.5
            at = [(p[i] - glo[i]) / cell[i] - 0.5 for i in (0, 1)]
            flux_g = wrap(wrap(lin(grid, zf), at[0]), at[1]) @ lum
            flux_p = lin(prof, zf) @ lum
            m, f = bins(-D)
            B = (lin(rad, zf) @ lum)[m, f]
            c = D @ d                 # the turn: from -D to -d
            ph = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)
            pm = 3 / (16 * np.pi) * (1 + c * c)
            ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
            row = {"set": word, "z": z, "p": p.tolist(),
                   "flux_tracer": float((L * W)[keep].sum()),
                   "flux_grid": float(flux_g), "flux_profile": float(flux_p),
                   "ahead": []}
            for name, ker in (("haze", ph), ("molecules", pm)):
                row[name] = [float((L * W * ker)[keep].sum()),
                             float((B * W * ker)[keep].sum())]
            for a, b in zip(AHEAD[:-1], AHEAD[1:]):
                s = keep & (ang >= a) & (ang < b)
                row["ahead"].append([float((L * W * ph)[s].sum()),
                                     float((B * W * ph)[s].sum())])
            rows.append(row)
        if k % 16 == 15:
            print(f"  {k + 1} of {args.count} pairs", flush=True)
    (args.out / "points.json").write_text(json.dumps(
        {"view": args.view, "rows": rows}, indent=1))

    def ratio(a, b):
        """sum a / sum b with its standard error over the points."""
        a, b = np.asarray(a), np.asarray(b)
        r = a.sum() / b.sum()
        return r, math.sqrt(((a - r * b) ** 2).sum()) / b.sum()

    print(f"{args.view}: witness over the tracer, {args.count} points each")
    for word in ("seen", "anywhere"):
        R = [r for r in rows if r["set"] == word]
        t = np.array([r["flux_tracer"] for r in R])
        gr = np.array([r["flux_grid"] for r in R])
        pr = np.array([r["flux_profile"] for r in R])
        say = [("flux, grid", gr, t), ("flux, profile", pr, t)]
        for n in ("haze", "molecules"):
            a = np.array([r[n] for r in R])
            say += [(f"{n}, grid's ratio", a[:, 1] * gr / pr, a[:, 0]),
                    (f"{n}, profile", a[:, 1], a[:, 0])]
        for n, a, b in say:
            print(f"  {word:8s} {n:24s} %.3f +- %.3f" % ratio(a, b))
        H = np.array([r["ahead"] for r in R])
        whole = np.array([r["haze"][0] for r in R]).sum()
        for i, (a, b) in enumerate(zip(AHEAD[:-1], AHEAD[1:])):
            w = H[:, i, 1] * gr / pr
            print(f"  {word:8s} haze, light from {a:3.0f}-{b:3.0f} deg off the "
                  f"line ahead: tracer {H[:, i, 0].sum()/whole:.3f}, witness "
                  f"{w.sum()/whole:.3f} of the tracer's whole")


if __name__ == "__main__":
    main()
