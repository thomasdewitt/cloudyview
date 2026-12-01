#!/usr/bin/env python
"""The tiled field against the same field laid out in tiles.

    uv run python benchmarking/2026-11-28-full-monte-carlo/periodic_check.py

A lumpy field of 48 x 40 x 32 cells is rendered twice from above its
middle, looking steeply down: by a periodic PathTracer, and by an open one
given 7 x 7 copies of the field in one box. Light that matters to the
pictures stays well inside the 7 x 7, so the two are the same problem.

- Furnace (albedo 1, sky 1 everywhere, no sun): the periodic picture is 1.
- Absorption (albedo 0) and a sunlit scattering cloud (albedo 0.99): the
  two pictures agree within their noise (per-pixel z, rms near 1).
- No read exceeds its brick's majorant, with bricks of 1, 4 and 8 cells.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar.pathtracer import (PathTracer,           # noqa: E402
                                        phase_table_from_cosines)
from cloudyview.soar.uniforms import SceneState, ViewState    # noqa: E402

SHAPE = (48, 40, 32)
VOXEL = 50.0
TILES = 7


def field():
    """Lumps that reach every side, so the seams carry cloud."""
    rng = np.random.default_rng(3)
    x, y, z = np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij")
    f = np.zeros(SHAPE)
    for _ in range(14):
        c = rng.random(3) * SHAPE
        r = 4.0 + 6.0 * rng.random()
        d2 = sum(np.minimum(np.abs(a - c[k]), SHAPE[k] - np.abs(a - c[k])) ** 2
                 if k < 2 else (a - c[k]) ** 2
                 for k, a in enumerate((x, y, z)))
        f += np.exp(-d2 / (2 * r * r))
    f = np.where(f > 0.6, f, 0.0) * 4e-3
    f[:, :, :2] = 0.0
    f[:, :, -2:] = 0.0
    return f.astype(np.float32)


def scenes(size):
    box = np.array(SHAPE) * VOXEL
    one = SceneState(bmin=[0.0, 0.0, 500.0], bmax=list(box + [0, 0, 500.0]),
                     dt_view=VOXEL, dt_light=VOXEL, periodic=True,
                     ocean_enabled=False)
    k = TILES // 2
    many = SceneState(
        bmin=[-k * box[0], -k * box[1], 500.0],
        bmax=[(k + 1) * box[0], (k + 1) * box[1], 500.0 + box[2]],
        dt_view=VOXEL, dt_light=VOXEL, periodic=False, ocean_enabled=False)
    view = ViewState(
        camera_position=[0.37 * box[0], 0.61 * box[1], 500.0 + box[2] + 900.0],
        azimuth=35.0, elevation=-62.0, fov=55.0, output_size=size,
        render_size=size, sun_azimuth=140.0, sun_elevation=48.0)
    return one, many, view


def main():
    f = field()
    tiled = np.tile(f, (TILES, TILES, 1))
    size = (96, 64)
    one, many, view = scenes(size)
    iso = phase_table_from_cosines(np.ones(3))
    ok = True
    for brick in (1, 4, 8):
        wrapped = PathTracer(periodic=True)
        opened = PathTracer()
        for pt, sigma in ((wrapped, f), (opened, tiled)):
            pt.set_phase(iso)
            pt.set_sky(np.ones((4, 8, 3)))
            pt.upload_volume(sigma, brick=brick)
        r = wrapped.render(one, view, spp=64, sun_irradiance=(0, 0, 0),
                           albedo=1.0, seed=1, sun_roulette=0.0)
        err = np.abs(r.mean - 1.0).max()
        print(f"brick {brick} furnace: max |pixel - 1| = {err:.1e}, "
              f"violations {r.violations}, scatterings a path "
              f"{r.scatterings.sum() / r.samples.sum():.2f}")
        ok &= err < 1e-5 and r.violations == 0 and r.complete
        for name, albedo, sun, roulette in (
                ("absorption", 0.0, (0, 0, 0), 0.0),
                ("sunlit, albedo 0.99", 0.99, (3, 3, 3), 0.0),
                ("sunlit, sun roulette 0.3", 0.99, (3, 3, 3), 0.3)):
            a = wrapped.render(one, view, spp=4096, sun_irradiance=sun,
                               albedo=albedo, seed=5, sun_roulette=roulette)
            b = opened.render(many, view, spp=4096, sun_irradiance=sun,
                              albedo=albedo, seed=9, sun_roulette=roulette)
            diff = (a.mean - b.mean)[..., 1]
            if albedo == 0.0:
                # A pixel's samples are 0 or 1: binomial errors.
                p = 0.5 * (a.mean + b.mean)[..., 1]
                se = np.sqrt(np.maximum(2 * p * (1 - p), 1e-12) / 4096)
                use = (p > 1e-3) & (p < 1 - 1e-3)
            else:
                se = np.sqrt(a.luminance_se ** 2 + b.luminance_se ** 2)
                use = se > 0
            z = diff[use] / se[use]
            total = diff[use].sum() / np.sqrt((se[use] ** 2).sum())
            print(f"brick {brick} {name}: {use.sum()} pixels, sums "
                  f"{a.mean[..., 1][use].sum() / b.mean[..., 1][use].sum():.4f}"
                  f" (z {total:+.2f}), per pixel z mean {z.mean():+.3f} rms "
                  f"{np.sqrt((z ** 2).mean()):.3f}, violations "
                  f"{a.violations} and {b.violations}")
            ok &= (abs(total) < 4 and np.sqrt((z ** 2).mean()) < 1.15
                   and a.violations == 0 and b.violations == 0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
