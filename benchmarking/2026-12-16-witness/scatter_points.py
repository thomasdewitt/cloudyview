#!/usr/bin/env python
"""TWP-ICE tiled, the light the air scatters toward the under
view's camera, at points along its rays: the tracer's radiance arriving
there as six cube faces, convolved with the molecules' and the haze's
phase functions toward the camera, against witness's own table of it
(lightmarch.air_scattered of the bake's profile by direction) times the
grid's ratio, read as lightmarch.wgsl reads them. Also the scalar flux:
the tracer's against the grid's linear read and the profile's.

Saves each point's faces.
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
from cloudyview.soar.lightmarch import air_scattered           # noqa: E402
from cloudyview.soar.pathtracer import PathTracer              # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      camera_basis)

FACES = [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0),
         (0.0, 89.999), (0.0, -89.999)]


def lin1(a, f):
    """a (n, ...) at fractional index f, linear, clamped to [0, n - 1]."""
    f = min(max(f, 0.0), a.shape[0] - 1.0)
    i = min(int(math.floor(f)), max(a.shape[0] - 2, 0))
    t = f - i
    return a[i] if a.shape[0] == 1 else (1 - t) * a[i] + t * a[i + 1]


def wrap_lin(a, f, n):
    """a (n, ...) at fractional index f, linear, wrapping (repeat)."""
    i = int(math.floor(f))
    t = f - i
    return (1 - t) * a[i % n] + t * a[(i + 1) % n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--face", type=int, default=48)
    ap.add_argument("--spp", type=int, default=4096)
    ap.add_argument("--up", type=float, default=3.0)
    ap.add_argument("--km", type=float, nargs="*", default=[1, 3, 10, 20])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        "twpice", args.main / "data" / "demos", even=True)
    periodic = True
    shape = np.array(sigma.shape)
    lo, hi = np.asarray(bmin, np.float64), np.asarray(bmax, np.float64)
    vox = (hi - lo) / shape
    sun = spec["sun"]
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    under = sa.view_of("under", spec, sigma, bmin, bmax, 480)
    cam = np.asarray(under.camera_position, np.float64)
    ray = np.asarray(camera_basis(under.azimuth, args.up)[0], np.float64)
    toward_sun = np.asarray(camera_basis(sun["azimuth"], sun["elevation"])[0],
                            np.float64)
    print("under view camera", cam, "azimuth", under.azimuth, "ray", ray,
          flush=True)

    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air, margin=None,
        grid_m=1000.0, photons=1 << 27, rounds=8, seed=0, wind_speed=5.0)
    del field, baker
    grid = light.air_grid.astype(np.float64)                 # (gx, gy, gz, 3)
    gx, gy, gz = grid.shape[:3]
    cell, glo, dz = light.air_grid_cell, light.air_grid_lo, light.level_dz
    prof = light.profile.astype(np.float64)
    mol_t, haze_t = air_scattered(light.profile_radiance.astype(np.float64),
                                  light.air["haze_g"])
    g = light.air["haze_g"]
    nodes = np.array(mol_t.shape[1:3], np.float64)           # (mu, phi)

    def grid_at(p):
        fx = (p[0] - glo[0]) / cell[0] - 0.5
        fy = (p[1] - glo[1]) / cell[1] - 0.5
        fz = p[2] / dz - 0.5
        a = np.moveaxis(grid, 2, 0)                          # (gz, gx, gy, 3)
        a = lin1(a, fz)                                      # (gx, gy, 3)
        a = wrap_lin(a, fx, gx)                              # (gy, 3)
        return wrap_lin(a, fy, gy)

    def table_at(t, z, d):
        """lm_air_scattered for a camera ray along d at height z."""
        s = toward_sun[:2]
        a = math.atan2(abs(d[0] * s[1] - d[1] * s[0]), -(d[:2] @ s))
        zf = z / dz - 0.5
        lev = lin1(t, zf)                                    # (mu, phi, 3)
        fm = (0.5 - 0.5 * d[2]) * (nodes[0] - 1)
        fp = a / math.pi * (nodes[1] - 1)
        return lin1(np.moveaxis(lin1(np.moveaxis(lev, 1, 0), fp), 0, 0), fm)

    pt = PathTracer(periodic=periodic)
    pt.upload_volume(sigma, ice_fraction=share)
    pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                       periodic=periodic, ocean_enabled=True)
    w = -ray                       # the scattered light travels to the camera
    out = {"camera": cam.tolist(), "ray": ray.tolist(), "points": {}}
    for km in args.km:
        p = cam + ray * km * 1000.0
        q = p.copy()
        q[:2] = lo[:2] + np.mod(q[:2] - lo[:2], hi[:2] - lo[:2])
        idx = np.minimum(((q - lo) / vox).astype(int), shape - 1)
        in_cloud = float(sigma[tuple(idx)])
        L, W, D = [], [], []
        for az, el in FACES:
            view = ViewState(camera_position=q.tolist(), azimuth=az,
                             elevation=el, fov=90.0,
                             output_size=(args.face, args.face),
                             render_size=(args.face, args.face),
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            r = pt.render(state, view, spp=args.spp, air=air,
                          sun_irradiance=sa.E, seed=0, wind_speed=5.0)
            if not r.complete or r.violations:
                raise SystemExit(f"tracer: {r.violations} violations")
            d = sa.ray_dirs(view).reshape(-1, 3)
            f = d.mean(axis=0)
            f /= np.linalg.norm(f)
            L.append(r.mean.reshape(-1, 3).astype(np.float64))
            W.append((2.0 / args.face) ** 2 * np.clip(d @ f, 0, None) ** 3)
            D.append(d)
        L, W, D = np.concatenate(L), np.concatenate(W), np.concatenate(D)
        W = W * 4 * math.pi / W.sum()
        np.savez(args.out / f"faces_{km:g}km.npz", L=L, W=W, D=D, p=q)
        near_sun = (D @ toward_sun) > math.cos(math.radians(1.0))
        keep = ~near_sun
        c = (-D) @ w                              # cos of the turn toward w
        p_mol = 3.0 / (16.0 * math.pi) * (1.0 + c * c)
        p_haze = (1.0 - g * g) / (4.0 * math.pi * np.maximum(
            1.0 + g * g - 2.0 * g * c, 1e-12) ** 1.5)
        lw = L[keep] * W[keep, None]
        flux_t = lw.sum(axis=0)
        jm_t = (lw * p_mol[keep, None]).sum(axis=0)
        jh_t = (lw * p_haze[keep, None]).sum(axis=0)
        g_p = grid_at(q)
        pr = lin1(prof, q[2] / dz - 0.5)
        ratio = g_p / pr
        jm_w = table_at(mol_t, q[2], ray) * ratio
        jh_w = table_at(haze_t, q[2], ray) * ratio
        lum = np.asarray(LUM)
        rec = {"km": km, "p": q.tolist(), "sigma_here": in_cloud,
               "sun_disc": float((L[near_sun] @ lum * W[near_sun]).sum()),
               "flux": {"tracer": float(flux_t @ lum),
                        "grid": float(g_p @ lum),
                        "profile": float(pr @ lum)},
               "molecules": {"tracer": float(jm_t @ lum),
                             "witness": float(jm_w @ lum)},
               "haze": {"tracer": float(jh_t @ lum),
                        "witness": float(jh_w @ lum)}}
        out["points"][f"{km:g} km"] = rec
        print(f"\n{km:g} km: p {np.round(q, 0)} (sigma there {in_cloud:.2g}),"
              f" sun disc {rec['sun_disc']:.2e}")
        f_ = rec["flux"]
        print(f"  flux: tracer {f_['tracer']:.4f}, grid {f_['grid']:.4f} "
              f"({f_['grid'] / f_['tracer']:.3f}), profile "
              f"{f_['profile']:.4f} ({f_['profile'] / f_['tracer']:.3f})")
        for k in ("molecules", "haze"):
            v = rec[k]
            print(f"  {k:9s} toward the camera: tracer {v['tracer']:.5f}, "
                  f"witness {v['witness']:.5f} "
                  f"({v['witness'] / v['tracer']:.3f})")
        (args.out / "scatter_points.json").write_text(
            json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
