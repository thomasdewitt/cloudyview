"""Witness against behold inside a nest: TWP-ICE at a quarter of its resolution
with its middle at full, the middle filling the frame, beside the whole field at
full resolution. By the light's cells (voxels of the outer field a side) and the
spacing of the grid of the optical depth toward the sun. results.md has what it
printed.

    PYTHONPATH=. uv run --extra dev python benchmarking/2026-12-23-nested-light/framed.py
"""
import dataclasses

import numpy as np

import cloudyview as cv
from cloudyview import held
from cloudyview.glimpse import field_pair
from cloudyview.image import LUMINANCE
from cloudyview.soar.lightbake import LightBaker
from cloudyview.soar.lightmarch import LightMarcher
from tests.conftest import DATA_DIR

SIZE, BLOCK = (256, 256), 8            # pixels, compared in means of blocks
SHIPPED = (held.LightBaker, held.LightMarcher)


def part(field, middle, every):
    """The columns `middle` of `field`, in means of `every` x `every`."""
    def mean(a, axis):
        a = np.asarray(a)[(slice(None),) * axis + (middle,)]
        return a.reshape(a.shape[:axis] + (-1, every)
                         + a.shape[axis + 1:]).mean(axis + 1)
    return dataclasses.replace(
        field, x=mean(field.x, 0), y=mean(field.y, 0),
        lwc=mean(mean(field.lwc, 0), 1).astype(np.float32))


def blocks(picture):
    light = np.asarray(picture.radiance) @ LUMINANCE
    return light.reshape(SIZE[1] // BLOCK, BLOCK, SIZE[0] // BLOCK,
                         BLOCK).mean((1, 3))


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / b.mean())


def use(cells, spacing, direct):
    """Have witness make its light in such cells and march with such a grid,
    or toward the sun from every point (`direct`); as it ships for None."""
    held.release()
    held.LightBaker, held.LightMarcher = SHIPPED
    if cells is None:
        return
    held.LightBaker = lambda field: LightBaker(field, cell_voxels=cells)

    def marcher(*args, **kw):
        march = LightMarcher(*args, **{**kw, "tau_divisor": spacing})
        if direct:
            render = march.render
            march.render = lambda *a, **k: render(*a, **{**k, "direct_tau": True})
        return march
    held.LightMarcher = marcher


def main():
    whole = cv.load(DATA_DIR / "TWPICE_subvolume_128x128_5km.nc", no_ice=True)
    outer, nest = part(whole, slice(None), 4), part(whole, slice(32, 96), 1)
    box, fine = field_pair(outer, nest)
    span = box.bmax - box.bmin
    half = 0.5 * (fine.bmax[0] - fine.bmin[0])

    def camera(at, azimuth, elevation, far):
        """At `at` (m), 0.9 of the nest's width filling the frame `far` off."""
        x, y = (2 * (at[k] - box.bmin[k]) / span[k] - 1 for k in (0, 1))
        return cv.Camera(
            position=(x, y, 2 * at[2] / box.bmax[2] - 1), azimuth=azimuth,
            elevation=elevation,
            fov=float(2 * np.degrees(np.arctan(0.9 * half / far))))
    middle = 0.5 * (box.bmin + box.bmax)
    views = {
        "above": camera((middle[0], middle[1], 12e3), 0, -89.9,
                        12e3 - fine.bmin[2]),
        "side": camera((middle[0], box.bmin[1] - 9e3,
                        0.5 * (fine.bmin[2] + fine.bmax[2])), 0, 0,
                       9e3 + fine.bmax[1] - box.bmin[1])}
    beheld = {}
    for name, field, inside, how in (
            ("fine", whole, None, (None, None, False)),
            ("nested", outer, nest, (None, None, False)),
            ("nested", outer, nest, (4, 2, False)),
            ("nested", outer, nest, (2, 2, False)),
            ("nested", outer, nest, (1, 1, False)),
            ("nested", outer, nest, (4, 1, False)),
            ("nested", outer, nest, (4, 2, True)),
            ("fine", whole, None, (16, 2, False)),
            ("fine", whole, None, (16, 4, False)),
            ("fine", whole, None, (16, 8, False)),
            ("fine", whole, None, (4, 2, True))):
        use(*how)
        light = cv.bake(field, nest=inside, photons=1 << 27)
        said = []
        for v, cam in views.items():
            seen = blocks(cv.witness(field, cam, nest=inside, light=light,
                                     size=SIZE))
            if (name, v) not in beheld:
                beheld[name, v] = blocks(cv.behold(
                    field, cam, nest=inside, size=SIZE, spp=512))
            true = beheld[name, v]
            said.append(f"{v}: {seen.mean() / true.mean():.3f} of behold, "
                        f"rms {rms(seen, true):.3f}")
        cells, spacing, direct = how
        print(f"{name:6s} " + ("as shipped           " if cells is None else
              f"cells {cells:2d}, " + ("marched  " if direct else
                                       f"grid at {spacing}")), *said,
              sep="  ", flush=True)
    held.release()


if __name__ == "__main__":
    main()
