"""The grid toward the sun near the walls of a field with open sides: how far
the sun's beam (exp(-tau)) read from a grid of places and from one of lines is
from a march, by the distance from the wall the sun is beyond, at points
between the grid's levels. march.md has the numbers.

    sun_grid_walls.py [ELEVATION ...]

Two fields of 40 x 40 x 24 voxels of 50 m, the grid of half resolution (texels
of 100 m), the sun in the east: two uniform slabs of cloud with sunlit
vertical faces, and random blocks of 200 m.
"""
import sys
from pathlib import Path

import numpy as np
import wgpu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar import lightmarch as lmh                  # noqa: E402
from tests.renderer.test_lightmarch import (                   # noqa: E402
    grid_and_march_at, marcher)

SHAPE, VOXEL = (40, 40, 24), 50.0


def fields():
    slabs = np.zeros(SHAPE, np.float32)
    slabs[2:14, :, 6:18] = slabs[26:38, :, 6:18] = 0.01
    block = np.random.default_rng(3).uniform(0, 1, (10, 10, 24))
    block = np.repeat(np.repeat(block, 4, 0), 4, 1)
    return {"slabs": slabs, "blocks": np.where(block > 0.6, 0.012, 0.0)
                                        .astype(np.float32)}


def main():
    suns = [float(v) for v in sys.argv[1:]] or [70.0, 45.0, 30.0, 22.0, 15.0, 10.0]
    device = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()
    side = SHAPE[0] * VOXEL
    x = (np.arange(200) + 0.5) / 200 * side
    y = (np.arange(8) + 0.5) / 8 * side
    z = np.arange(103.0, 1100.0, 25.0)
    at = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    lines = lmh.LINES_SHEAR
    for name, sigma in fields().items():
        for el in suns:
            for kind, limit in (("places", -1.0), ("lines", lines)):
                lmh.LINES_SHEAR = limit
                m, _ = marcher(device, sigma, (VOXEL,) * 3, False, 90.0, el,
                               photons=1 << 12)
                got = [np.concatenate(v) for v in zip(*(
                    grid_and_march_at(m, part)
                    for part in np.array_split(at.reshape(-1, 3), 16)))]
                off = (np.exp(-got[0]) - np.exp(-got[1])).reshape(at.shape[:3])
                texel = x / (2 * VOXEL)
                near = lambda lo, hi: np.abs(
                    off[(texel >= lo) & (texel < hi)]).mean()
                laid = ("" if m.tau_lines is None else
                        f" {m.tau_lines.ring} x {m.tau_lines.levels}")
                print(f"{name} sun {el:g} {kind}: last texel by the sun's wall "
                      f"{near(19, 20):.3f}, two before it {near(17, 19):.3f}, "
                      f"middle {near(5, 15):.3f}, first texel {near(0, 1):.3f}, "
                      f"mean {off.mean():+.4f}{laid}", flush=True)


if __name__ == "__main__":
    main()
