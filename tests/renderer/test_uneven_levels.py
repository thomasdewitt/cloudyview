"""A field on uneven levels is read at its levels' own heights.

One cloud, written twice: on a fine even grid of levels 50 m apart, and on
a stretched grid whose levels are some of the fine ones, 50 m apart at the
top and bottom and up to 300 m apart between. Its profile in height is
linear between the stretched levels, so both grids hold it exactly: read
at the right heights, they are the same cloud. The control is the stretched
grid read as if its levels were even, which is a different cloud, and what
every renderer drew before uneven levels were read.

The path tracer is exact for any field it reads, so there the two grids
must agree within noise. witness's march is not: its lighting is tuned, and
its light and gradient stencils follow each grid's own levels. There the
stretched grid must be far closer to the fine one than the control is.
"""

import numpy as np
import pytest

from cloudyview import levels
from cloudyview.atmosphere import Air
from cloudyview.soar.uniforms import SceneState, ViewState
from cloudyview.witness import NestedLevel, render_nested
from tests.conftest import soar_gpu_adapter

pytestmark = pytest.mark.skipif(soar_gpu_adapter() is None,
                                reason="needs a real GPU adapter")

DX = 50.0
NXY = 24
FINE = 25.0 + DX * np.arange(80)                 # 0 to 4000 m
# Fine levels skipped between neighbouring stretched ones.
STRIDES = [1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 5, 4, 3, 3, 3, 2,
           2, 1, 1, 1, 1]
PICK = np.concatenate([[0], np.cumsum(STRIDES)])
STRETCHED = FINE[PICK]
BMIN = (0.0, 0.0, 0.0)
BMAX = (NXY * DX, NXY * DX, 4000.0)


def clouds():
    """(fine, stretched): the same field on each grid, m^-1."""
    assert PICK[-1] == FINE.size - 1
    assert levels.box_z(STRETCHED) == levels.box_z(FINE) == (0.0, 4000.0)
    # The profile at the stretched levels: none in the outer three on either
    # side, so the edges' taper reads nothing, and linear between levels.
    t = np.linspace(0.0, 1.0, STRETCHED.size)
    profile = np.sin(np.pi * t) ** 2 * (1.0 + 0.6 * np.sin(5.0 * t))
    profile[:3] = profile[-3:] = 0.0
    fine_profile = np.interp(FINE, STRETCHED, profile)
    x = (np.arange(NXY) + 0.5) / NXY
    xx, yy = np.meshgrid(x, x, indexing="ij")
    lumps = (np.exp(-((xx - 0.35) ** 2 + (yy - 0.5) ** 2) / 0.02)
             + 0.7 * np.exp(-((xx - 0.7) ** 2 + (yy - 0.3) ** 2) / 0.01))
    plan = 0.03 * lumps
    return ((plan[:, :, None] * fine_profile).astype(np.float32),
            (plan[:, :, None] * profile).astype(np.float32))


def test_the_stretched_grid_is_uneven_and_the_fine_one_even():
    assert levels.uneven(STRETCHED) and not levels.uneven(FINE)
    fine, stretched = clouds()
    # The two hold the same column of cloud; read as even, the stretched
    # grid would hold a different one.
    column = np.trapezoid(fine[12, 12], FINE)
    assert np.trapezoid(stretched[12, 12], STRETCHED) == pytest.approx(
        column, rel=1e-5)
    as_even = levels.even_levels(STRETCHED.size, 0.0, 4000.0)
    assert abs(np.trapezoid(stretched[12, 12], as_even) / column - 1) > 0.1


def blocks(image, size=8):
    h, w = image.shape[:2]
    return image.reshape(h // size, size, w // size, size,
                         *image.shape[2:]).mean(axis=(1, 3))


# Renders of each grid, each with its own seed. A block's error is the
# scatter of its value over them, not the film's standard error: the film
# caps each sample's squared luminance (PT_SQUARE_CAP), so wherever a path
# brings back more than that its standard error is too small, and the more
# samples, the smaller. Two renders of one field differed by up to 9.7 of
# those errors in 48 blocks. The droplets' forward peak is treated as behold
# treats it (PEAK_SHARE): followed literally, it sends a few paths back
# brighter than the rest of their block, and those, not the grids, set the
# scatter.
SEEDS = 16


def test_the_path_tracer_sees_the_stretched_grid_as_the_fine_one():
    from cloudyview import scattering
    from cloudyview.soar.pathtracer import LUM, PathTracer
    fine, stretched = clouds()
    view = ViewState(camera_position=[-1500.0, 300.0, 1200.0], azimuth=75.0,
                     elevation=12.0, fov=60.0, output_size=(32, 24),
                     render_size=(32, 24), sun_azimuth=200.0,
                     sun_elevation=40.0)

    def traces(sigma, z, first_seed):
        """Each block's mean over SEEDS renders, and its error."""
        state = SceneState(bmin=list(BMIN), bmax=list(BMAX), dt_view=DX,
                           dt_light=DX, periodic=False, ocean_enabled=False,
                           z_levels=None if z is None else list(z))
        pt = PathTracer(periodic=False, uneven_levels=levels.uneven(z))
        pt.upload_volume(sigma, brick=4)
        pt.set_phase(scattering.liquid(), peak_share=scattering.PEAK_SHARE)
        runs = []
        for seed in range(first_seed, first_seed + SEEDS):
            r = pt.render(state, view, spp=1024, air=Air.none(),
                          sun_irradiance=(1.0, 1.0, 1.0), seed=seed)
            assert r.complete and r.violations == 0
            runs.append(blocks(r.mean @ np.asarray(LUM)))
        runs = np.asarray(runs)
        return runs, runs.mean(0), runs.std(0, ddof=1) / np.sqrt(SEEDS)

    ra, a, sa = traces(fine, FINE, 0)
    rb, b, sb = traces(stretched, STRETCHED, 1000)
    rc, c, sc = traces(stretched, None, 2000)
    # Where neither grid's renders vary, no light reaches the block at all
    # (the sky is black without air): there the two must be equal outright.
    still = (sa == 0) & (sb == 0)
    assert np.array_equal(ra[:, still], rb[:, still])
    assert (~still).sum() >= 6, "too few blocks with light to compare"
    z_same = np.abs(a - b)[~still] / np.hypot(sa, sb)[~still]
    assert z_same.max() < 4.5, z_same.max()
    lit = (sa > 0) | (sc > 0)
    z_control = np.abs(a - c)[lit] / np.hypot(sa, sc)[lit]
    assert z_control.max() > 20, z_control.max()


def test_witness_sees_the_stretched_grid_as_the_fine_one():
    fine, stretched = clouds()

    def render(sigma, z):
        level = NestedLevel(sigma=sigma, bmin=np.array(BMIN),
                            bmax=np.array(BMAX), name="uneven-test",
                            z=None if z is None else np.asarray(z))
        return render_nested(
            [level], [-1500.0, 300.0, 1200.0], azimuth=75.0, elevation=12.0,
            sun_azimuth=200.0, sun_elevation=40.0, image_size=(96, 64),
            fov_degrees=60.0, accumulate=4, return_linear=True,
            verbose=False)

    a = render(fine, FINE)
    b = render(stretched, STRETCHED)
    c = render(stretched, None)
    same = np.abs(a - b).mean()
    control = np.abs(a - c).mean()
    assert same < 0.15 * control, (same, control)
