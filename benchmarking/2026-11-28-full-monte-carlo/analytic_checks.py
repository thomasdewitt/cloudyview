#!/usr/bin/env python
"""Two checks of the path tracer that have exact answers.

    uv run python benchmarking/2026-11-28-full-monte-carlo/analytic_checks.py

Furnace: albedo 1, a sky of radiance 1 in every direction, no sun, no sea.
No light is lost anywhere, so every sample of every pixel is exactly 1.

Absorption: albedo 0, the same sky. A pixel is then the chance that its ray
crosses the field without a real collision, the mean of exp(-tau) over the
pixel, which is integrated here in numpy along the same rays through the
same trilinear field. It tests the free-path sampling and the majorant grid
and nothing else.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar.pathtracer import (PathTracer,          # noqa: E402
                                        phase_table_from_cosines)
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      pack_uniforms)

N = 64
VOXEL = 100.0
BMIN = np.array([0.0, 0.0, 1000.0])
BMAX = BMIN + N * VOXEL


def blob():
    """Lumpy cloud: a Gaussian blob times a field of bumps, so that bricks
    differ and some are empty."""
    g = (np.arange(N) + 0.5) / N - 0.5
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    r2 = x * x + y * y + z * z
    bumps = 0.5 + 0.5 * np.sin(23 * x) * np.sin(19 * y + 1) * np.sin(29 * z + 2)
    sigma = 4e-3 * np.exp(-r2 / (2 * 0.16 ** 2)) * bumps
    sigma[r2 > 0.42 ** 2] = 0.0
    return sigma.astype(np.float32)


def read_field(half, p):
    """sample_level's read of the half-precision field at world points p."""
    g = (p - BMIN) / (BMAX - BMIN) * N - 0.5
    taper = np.prod(np.clip(np.minimum(g + 1.0, N - g), 0.0, 1.0), axis=-1)
    gc = np.clip(g, 0.0, N - 1.0)
    i0 = np.minimum(np.floor(gc).astype(int), N - 2)
    f = gc - i0
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (np.where(dx, f[..., 0], 1 - f[..., 0])
                     * np.where(dy, f[..., 1], 1 - f[..., 1])
                     * np.where(dz, f[..., 2], 1 - f[..., 2]))
                out = out + w * half[i0[..., 0] + dx, i0[..., 1] + dy,
                                     i0[..., 2] + dz]
    return out * taper


def transmittance_reference(half, state, view, sub=4, step=5.0):
    """Mean over each pixel of exp(-tau), by midpoint quadrature."""
    rows = pack_uniforms(state, view).reshape(-1, 4).astype(np.float64)
    origin, tan_half = rows[0, :3], rows[0, 3]
    fwd, aspect = rows[1, :3], rows[1, 3]
    right, up = rows[2, :3], rows[3, :3]
    w, h = view.render_size
    out = np.zeros((h, w))
    offs = (np.arange(sub) + 0.5) / sub
    for oy in offs:
        for ox in offs:
            px = (np.arange(w) + ox)[None, :]
            py = (np.arange(h) + oy)[:, None]
            nx = (2 * px / w - 1) * tan_half
            ny = (1 - 2 * py / h) * tan_half / aspect
            d = fwd + nx[..., None] * right + ny[..., None] * up
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (BMIN - origin) / d
                t1 = (BMAX - origin) / d
            near = np.max(np.minimum(t0, t1), axis=-1)
            far = np.min(np.maximum(t0, t1), axis=-1)
            near = np.maximum(near, 0.0)
            length = np.maximum(far - near, 0.0)
            n = int(math.ceil((BMAX - BMIN).max() * 1.8 / step))
            tau = np.zeros((h, w))
            for k in range(n):
                t = near + (k + 0.5) / n * length
                tau += read_field(half, origin + t[..., None] * d) * length / n
            out += np.exp(-tau)
    return out / sub ** 2


def main():
    sigma = blob()
    half = sigma.astype(np.float16).astype(np.float64)
    state = SceneState(bmin=list(BMIN), bmax=list(BMAX), dt_view=VOXEL,
                       dt_light=VOXEL, periodic=False, ocean_enabled=False)
    centre = 0.5 * (BMIN + BMAX)
    view = ViewState(camera_position=list(centre + np.array([-9000.0, -6000.0, 2500.0])),
                     azimuth=56.3, elevation=-13.0, fov=50.0,
                     output_size=(96, 64), render_size=(96, 64),
                     sun_azimuth=120.0, sun_elevation=40.0)
    pt = PathTracer()
    pt.set_phase(phase_table_from_cosines(np.ones(3)))
    pt.set_sky(np.ones((4, 8, 3)))
    ok = True
    for brick in (1, 4, 8):
        pt.upload_volume(sigma, brick=brick)
        r = pt.render(state, view, spp=64, sun_irradiance=(0, 0, 0),
                      albedo=1.0, seed=1)
        err = np.abs(r.mean - 1.0).max()
        print(f"furnace     brick {brick}: max |pixel - 1| = {err:.2e}, "
              f"violations {r.violations}, scatterings/sample "
              f"{r.scatterings.sum() / r.samples.sum():.2f}, "
              f"{r.seconds:.2f} s, complete {r.complete}")
        ok &= err < 1e-5 and r.violations == 0 and r.complete

    ref = transmittance_reference(half, state, view)
    for brick in (1, 4, 8):
        pt.upload_volume(sigma, brick=brick)
        spp = 4096
        r = pt.render(state, view, spp=spp, sun_irradiance=(0, 0, 0),
                      albedo=0.0, seed=2 + brick)
        got = r.mean[..., 1]
        se = np.sqrt(np.maximum(ref * (1 - ref), 1e-12) / spp)
        z = (got - ref) / se
        inside = (ref > 1e-3) & (ref < 1 - 1e-3)
        print(f"absorption  brick {brick}: pixels in cloud {inside.sum()}, "
              f"z mean {z[inside].mean():+.3f} (se {1 / math.sqrt(inside.sum()):.3f}), "
              f"z rms {np.sqrt((z[inside] ** 2).mean()):.3f}, "
              f"max |z| {np.abs(z[inside]).max():.2f}, "
              f"clear pixels max err {np.abs(got - ref)[~inside].max():.1e}, "
              f"violations {r.violations}, {r.seconds:.2f} s")
        ok &= (abs(z[inside].mean()) < 4 / math.sqrt(inside.sum())
               and np.sqrt((z[inside] ** 2).mean()) < 1.15
               and r.violations == 0)
    # The sun's roulette leaves the mean alone: a sunlit render with it
    # against one without, at thresholds from mild to far too eager, each
    # with its own seed.
    pt.upload_volume(sigma, brick=4)
    runs = {}
    for k, roulette in enumerate((0.0, 0.3, 10.0)):
        runs[roulette] = pt.render(state, view, spp=16384,
                                   sun_irradiance=(1, 1, 1), albedo=0.95,
                                   seed=20 + k, sun_roulette=roulette)
    plain = runs[0.0]
    lit = plain.scatterings > 0.5 * plain.samples
    for roulette in (0.3, 10.0):
        r = runs[roulette]
        diff = (r.mean - plain.mean)[..., 1]
        se = np.sqrt(r.luminance_se ** 2 + plain.luminance_se ** 2)
        z = diff[lit] / se[lit]
        total = diff[lit].sum() / np.sqrt((se[lit] ** 2).sum())
        print(f"sun roulette {roulette:g}: shadow collisions "
              f"{r.shadow_tentatives.sum() / plain.shadow_tentatives.sum():.3f} "
              f"of the plain run's, sum over cloud "
              f"{r.mean[..., 1][lit].sum() / plain.mean[..., 1][lit].sum():.5f}"
              f" (z {total:+.2f}), per pixel z mean {z.mean():+.3f} "
              f"rms {np.sqrt((z ** 2).mean()):.3f}")
        ok &= abs(total) < 4 and np.sqrt((z ** 2).mean()) < 1.15
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
