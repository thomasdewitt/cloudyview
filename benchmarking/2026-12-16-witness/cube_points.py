#!/usr/bin/env python
"""TWP-ICE tiled, the light in clear air at a few points. The
tracer's radiance arriving there, as six cube faces, against what witness's
bake keeps for that place: the grid's flux (the point's own cell, and the
march's linear read), the profile's flux at that height, and the profile's
radiance by direction times the grid's ratio.

Writes cube_points.json.
"""

import argparse
import json
import math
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
from cloudyview.soar.pathtracer import PathTracer              # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      camera_basis)

FACES = [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0),
         (0.0, 89.999), (0.0, -89.999)]


def lin(a, f):
    """a (n, ...) read at fractional index f, linear between centres,
    clamped at the ends."""
    f = min(max(f, 0.0), a.shape[0] - 1.0)
    i = min(int(math.floor(f)), a.shape[0] - 2)
    t = f - i
    return (1 - t) * a[i] + t * a[i + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--face", type=int, default=48)
    ap.add_argument("--spp", type=int, default=4096)
    ap.add_argument("--photons", type=int, default=1 << 27)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        "twpice", args.main / "data" / "demos", even=True)
    periodic = True
    nx, ny, nz = sigma.shape
    dxyz = (np.asarray(bmax) - np.asarray(bmin)) / np.array(sigma.shape)
    zc = bmin[2] + (np.arange(nz) + 0.5) * dxyz[2]
    cloudy = sigma > 0
    frac = cloudy.mean(axis=(0, 1))
    print("voxel", dxyz, "cloud fraction by km:",
          {int(z // 1000): round(float(frac[(zc // 1000) == z // 1000].mean()), 3)
           for z in range(0, 18000, 1000)}, flush=True)

    sun = spec["sun"]
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()

    # --- witness's bake, as split_light's
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air, margin=None,
        grid_m=1000.0, photons=args.photons, rounds=8, seed=0, wind_speed=5.0)
    grid = light.air_grid.astype(np.float64)                 # (gx, gy, gz, 3)
    gx, gy, gz = grid.shape[:3]
    cell = light.air_grid_cell
    glo = light.air_grid_lo
    dz = light.level_dz
    prof = light.profile.astype(np.float64)                  # (levels, 3)
    rad = light.profile_radiance.astype(np.float64)          # (L, MU, PHI, 3)
    nmu, nphi = rad.shape[1:3]
    solid = 4 * math.pi / (nmu * nphi)
    check = rad.sum(axis=(1, 2)) * solid
    print("grid", grid.shape, "cell", cell, "lo", glo, "level_dz", dz,
          "\nprofile flux against the profile's radiance summed, levels 0-3:",
          (prof[:4] @ LUM).round(4), (check[:4] @ LUM).round(4), flush=True)
    del field, baker

    # --- the grid's cells' cloud share (from the voxels)
    # --- the points: grid cells' centres (x, y), at a level's middle
    # Columns clear from the floor to 6 km, by grid column.
    top = np.searchsorted(zc, 6000.0)
    col_clear = ~cloudy[:, :, :top].any(axis=2)              # (nx, ny)
    vx = int(round(cell[0] / dxyz[0]))
    vy = int(round(cell[1] / dxyz[1]))
    off_x = int(round((glo[0] - bmin[0]) / dxyz[0]))
    off_y = int(round((glo[1] - bmin[1]) / dxyz[1]))
    def cell_cloud(i, j, k):
        xs = (off_x + i * vx + np.arange(vx)) % nx
        ys = (off_y + j * vy + np.arange(vy)) % ny
        zs = np.nonzero((zc >= k * dz) & (zc < (k + 1) * dz))[0]
        return float(cloudy[np.ix_(xs, ys, zs)].mean())

    share_clear = np.zeros((gx, gy))
    for i in range(gx):
        for j in range(gy):
            xs = (off_x + i * vx + np.arange(vx)) % nx
            ys = (off_y + j * vy + np.arange(vy)) % ny
            share_clear[i, j] = col_clear[np.ix_(xs, ys)].mean()
    # A column clear to 6 km whose neighbours are too: the most clear 3x3.
    nb = sum(np.roll(np.roll(share_clear, a, 0), b, 1)
             for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
    ia, ja = np.unravel_index(np.argmax(nb + share_clear), nb.shape)
    # Beside a tower: a cell about half clear to 6 km whose centre column is
    # clear to 6 km.
    best, ib, jb = 9.0, 0, 0
    for i in range(gx):
        for j in range(gy):
            cx = (off_x + i * vx + vx // 2) % nx
            cy = (off_y + j * vy + vy // 2) % ny
            if col_clear[cx, cy] and abs(share_clear[i, j] - 0.5) < best:
                best, ib, jb = abs(share_clear[i, j] - 0.5), i, j
    k_low = 3                       # 750 to 1000 m
    k_floor = 0                     # 0 to 250 m
    k_5 = int(5000 // dz)           # 5000 to 5250 m
    # At 5 km: the cell most clear there, with its neighbours.
    lev = (zc >= k_5 * dz) & (zc < (k_5 + 1) * dz)
    clear5 = ~cloudy[:, :, lev].any(axis=2)
    s5 = np.zeros((gx, gy))
    for i in range(gx):
        for j in range(gy):
            xs = (off_x + i * vx + np.arange(vx)) % nx
            ys = (off_y + j * vy + np.arange(vy)) % ny
            s5[i, j] = clear5[np.ix_(xs, ys)].mean()
    nb5 = sum(np.roll(np.roll(s5, a, 0), b, 1)
              for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
    i5, j5 = np.unravel_index(np.argmax(nb5 + s5), s5.shape)
    points = {
        "clear column, 875 m": (ia, ja, k_low),
        "beside a tower, 875 m": (ib, jb, k_low),
        "clear column, 125 m": (ia, ja, k_floor),
        "clear at 5 km, 5125 m": (i5, j5, k_5),
    }

    # --- the tracer at each point
    pt = PathTracer(periodic=periodic)
    pt.upload_volume(sigma, ice_fraction=share)
    pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                       periodic=periodic, ocean_enabled=True)
    sun_dir = np.asarray(camera_basis(sun["azimuth"], sun["elevation"])[0],
                         np.float64)
    out = {"points": {}}
    for label, (i, j, k) in points.items():
        p = [glo[0] + (i + 0.5) * cell[0], glo[1] + (j + 0.5) * cell[1],
             (k + 0.5) * dz]
        t0 = time.perf_counter()
        L, W, D = [], [], []
        for az, el in FACES:
            view = ViewState(camera_position=p, azimuth=az, elevation=el,
                             fov=90.0, output_size=(args.face, args.face),
                             render_size=(args.face, args.face),
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            r = pt.render(state, view, spp=args.spp, air=air,
                          sun_irradiance=sa.E, seed=0, wind_speed=5.0)
            if not r.complete or r.violations:
                raise SystemExit(f"tracer: {r.violations} violations")
            d = sa.ray_dirs(view).reshape(-1, 3)
            fwd = d.mean(axis=0)
            fwd /= np.linalg.norm(fwd)
            w = (2.0 / args.face) ** 2 * np.clip(d @ fwd, 0, None) ** 3
            L.append(r.mean.reshape(-1, 3).astype(np.float64))
            W.append(w)
            D.append(d)
        L, W, D = np.concatenate(L), np.concatenate(W), np.concatenate(D)
        near_sun = (D @ sun_dir) > math.cos(math.radians(1.0))
        sun_part = float((L[near_sun] @ LUM * W[near_sun]).sum())
        keep = ~near_sun
        flux_t = (L[keep] * W[keep, None]).sum(axis=0) * 4 * math.pi / W.sum()
        # By the direction the light travels: mu = -d.z, in the bake's bins.
        mu = -D[:, 2]
        b = np.clip(((mu + 1) / 2 * nmu).astype(int), 0, nmu - 1)
        rad_t = np.array([((L[keep & (b == m)] @ LUM)
                           * W[keep & (b == m)]).sum()
                          / max(W[keep & (b == m)].sum(), 1e-30)
                          for m in range(nmu)])
        # witness's
        g_cell = grid[i, j, k]
        # The point is at a cell's centre, in x, y and z, so the march's
        # linear read of the grid there is the cell's own value.
        g_lin = g_cell
        prof_p = lin(prof, p[2] / dz - 0.5)
        ratio = (g_lin @ LUM) / (prof_p @ LUM)
        rad_w = rad[k].mean(axis=1) @ LUM * ratio            # (MU,)
        rec = {
            "point": p, "cell": [int(i), int(j), int(k)],
            "cell_cloud_share": cell_cloud(i, j, k),
            "tracer_flux": float(flux_t @ LUM),
            "tracer_sun_disc": sun_part,
            "grid_flux": float(g_cell @ LUM),
            "profile_flux": float(prof_p @ LUM),
            "grid_over_tracer": float((g_cell @ LUM) / (flux_t @ LUM)),
            "profile_over_tracer": float((prof_p @ LUM) / (flux_t @ LUM)),
            "radiance_by_mu_tracer": rad_t.tolist(),
            "radiance_by_mu_witness": rad_w.tolist(),
            "seconds": time.perf_counter() - t0}
        out["points"][label] = rec
        print(f"\n{label}: p {np.round(p, 0)}, cell {(i, j, k)}, "
              f"cloud share of the cell {rec['cell_cloud_share']:.3f}")
        print(f"  flux: tracer {rec['tracer_flux']:.4f} (sun disc "
              f"{sun_part:.2e}), grid {rec['grid_flux']:.4f} "
              f"({rec['grid_over_tracer']:.3f}), profile "
              f"{rec['profile_flux']:.4f} ({rec['profile_over_tracer']:.3f})")
        edges = np.linspace(-1, 1, nmu + 1)
        print("  radiance by mu of travel (bin centre: tracer, witness "
              "J x ratio, ratio)")
        for m in range(0, nmu, 2):
            c = 0.5 * (edges[m] + edges[m + 1])
            print(f"   {c:+.2f}: {rad_t[m]:.5f} {rad_w[m]:.5f} "
                  f"{rad_w[m] / max(rad_t[m], 1e-30):.3f}")
        (args.out / "cube_points.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
