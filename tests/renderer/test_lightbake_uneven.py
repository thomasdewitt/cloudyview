"""witness's bake and march on uneven levels (levels.py; UNEVEN_LEVELS in
lightbake.wgsl and shader/lightmarch/): each level read at its own height,
the cells groups of four levels, each as tall as its levels.

Exact answers first, on a tiled slab whose cloud is unevenly spread over
levels 20 m apart at its bottom and 130 m at its top (test_slab.py's): the
unscattered beam in each cell, and the march's single scattering, which
depends on the slab's optical depth alone; and the air's grid's clear
volume, its cells with cloud taken out at their own heights. Then one
cloud written on a fine even grid and on a stretched grid that holds it
exactly (test_uneven_levels.py's), in air: the march's picture from each
must agree, and the stretched grid read as if its levels were even must
not.
"""

import math

import numpy as np
import pytest

from cloudyview import levels, scattering
from cloudyview.soar import lightbake as lbk
from cloudyview.soar import lightmarch as lmh
from tests.conftest import soar_gpu_adapter
from tests.renderer.test_lightbake_air import hazy
from tests.renderer.test_lightmarch import (ray_directions, single_scattering,
                                            view)
from tests.renderer.test_slab import UNEVEN_Z, uneven_profile
from tests.renderer.test_uneven_levels import BMAX, BMIN, FINE, STRETCHED, clouds

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")

SUN = (1.5, 1.3, 1.0)
SLAB_XY = 16
SLAB_VOXEL = 50.0


@pytest.fixture(scope="module")
def device():
    if soar_gpu_adapter() is None:
        pytest.skip("needs a real GPU adapter")
    import wgpu
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def slab(device, tau):
    """A tiled slab of optical depth tau on UNEVEN_Z: its field on the
    device and the profile it holds."""
    profile = uneven_profile(tau)
    sigma = np.ascontiguousarray(np.broadcast_to(
        profile, (SLAB_XY, SLAB_XY, UNEVEN_Z.size)), np.float32)
    bottom, top = levels.box_z(UNEVEN_Z)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, bottom),
        bmax=(SLAB_XY * SLAB_VOXEL, SLAB_XY * SLAB_VOXEL, top),
        periodic=True, z_levels=UNEVEN_Z, device=device)
    assert field.uneven
    return field, profile


@gpu
def test_the_beam_in_a_tiled_slab_on_uneven_levels(device):
    """band0_only tallies the unscattered beam: in each cell, its mean over
    the cell's height of exp(-tau(z) / sin(elevation)), tau(z) the slab's
    depth above z with the field linear in height between levels. The
    cells are four levels each, from 80 m to 500 m tall."""
    elevation = 60.0
    field, profile = slab(device, 2.0)
    b = lbk.LightBaker(field)
    light = b.bake(sun_azimuth=30.0, sun_elevation=elevation,
                   sun_irradiance=(1.0, 1.0, 1.0),
                   liquid=scattering.liquid(), photons=1 << 22, rounds=8,
                   band0_only=True, lanes=1 << 16)
    assert light.stats["sun"]["violations"] == 0
    bottom, top = field.bmin[2], field.bmax[2]
    z = np.linspace(bottom, top, 200001)
    sigma = np.interp(z, UNEVEN_Z, profile)     # nothing in the outer two
    dz = np.diff(z)
    above = np.concatenate([np.cumsum((0.5 * (sigma[1:] + sigma[:-1])
                                       * dz)[::-1])[::-1], [0.0]])
    beam = np.exp(-above / math.sin(math.radians(elevation)))
    faces = np.minimum(field.cell_faces_z(lbk.CELL_VOXELS,
                                          light.sun.shape[2]), top)
    heights = np.diff(faces)
    assert heights.min() < 100.0 and heights.max() > 450.0
    want = np.array([beam[(z >= a) & (z <= b_)].mean()
                     for a, b_ in zip(faces[:-1], faces[1:])])
    got = light.sun[..., 1]
    # Each layer's mean within 0.3 %, each cell within its own noise.
    np.testing.assert_allclose(got.mean(axis=(0, 1)), want, rtol=3e-3)
    assert np.abs((got - want) / light.sun_se).max() < 5.0
    # The cells' volumes are their own heights.
    np.testing.assert_allclose(b.cell_volumes()[0, 0],
                               (4 * SLAB_VOXEL) ** 2 * heights)


@gpu
@pytest.mark.parametrize("direct_tau", [True, False])
def test_single_scattering_in_a_tiled_slab_on_uneven_levels(device,
                                                           direct_tau):
    """The first scattering alone, the exact beam seen through the exact
    transmittance, below a thin tiled slab: the closed form, which depends
    on the slab's optical depth alone, however it is spread in height. With
    direct_tau the optical depth toward the sun is marched per point, else
    read from lm_tau's grid, whose texels are even in level index."""
    tau, az, el = 0.12, 0.0, 55.0
    field, _ = slab(device, tau)
    b = lbk.LightBaker(field)
    liquid = scattering.liquid()
    light = b.bake(sun_azimuth=az, sun_elevation=el, sun_irradiance=SUN,
                   liquid=liquid, photons=1 << 16, rounds=2)
    m = lmh.LightMarcher(b, light, liquid=liquid)
    v = view((400.0, 400.0, 600.0), 180.0, 60.0, 4.0, (32, 32), az, el)
    got = m.render(v, sub=4, even_gain=0.0, through="exact",
                   beam_thinned=False, direct_tau=direct_tau,
                   sun_disc=False).radiance.astype(np.float64)
    ys, xs = np.mgrid[0:32, 0:32] + 0.5
    d = ray_directions(v, np.stack([xs, ys], axis=-1))
    sun = np.asarray(lbk.sun_direction(az, el), np.float64)
    p = lmh.disc_averaged(liquid, light.sun_half_angle_deg)
    albedo = 1.0 - np.asarray(p.coalbedo, np.float64)
    x = 1.0 - d @ sun
    want = np.zeros(d.shape)
    for c in range(3):
        pv = albedo[c] * np.interp(x, p.one_minus_mu, p.values[:, c])
        want[..., c] = SUN[c] * np.vectorize(single_scattering)(
            pv, d[..., 2], sun[2], tau)
    ratio = got / want
    assert abs(ratio.mean() - 1.0) < 1e-3
    assert np.abs(ratio - 1.0).max() < 5e-3


@gpu
def test_the_grids_clear_volume_leaves_out_the_cells_with_cloud(device):
    """The air's grid divides by the volume of each of its cells outside
    the box's cells with cloud: on uneven levels each of those as tall as
    its own levels, however many of the grid's levels it spans. Against a
    count over a lattice of points 5 cm apart in height."""
    sigma = np.zeros((SLAB_XY, SLAB_XY, UNEVEN_Z.size), np.float32)
    sigma[4:7, 9:12, 22:30] = 0.01
    bottom, top = levels.box_z(UNEVEN_Z)
    field = lbk.FieldOnDevice(
        sigma, bmin=(0.0, 0.0, bottom),
        bmax=(SLAB_XY * SLAB_VOXEL, SLAB_XY * SLAB_VOXEL, top),
        periodic=True, z_levels=UNEVEN_Z, device=device)
    b = lbk.LightBaker(field)
    # Columns of two cells a side, levels 250 m deep to 1 km above the box.
    cell, dz = (400.0, 400.0), 250.0
    dims = (2, 2, int(math.ceil((top + 1000.0) / dz)))
    clear = b._grid_clear(dims, cell, (0.0, 0.0), dz)
    cloudy = b.majorants() > 0
    assert 0 < cloudy.sum() < cloudy.size
    faces = field.cell_faces_z(lbk.CELL_VOXELS, cloudy.shape[2])
    step = 0.05
    z = np.arange(0.5 * step, dims[2] * dz, step)
    k = np.searchsorted(faces, z, side="right") - 1
    inside = (z > bottom) & (z < top)
    area = (lbk.CELL_VOXELS * SLAB_VOXEL) ** 2
    want = np.full(dims, cell[0] * cell[1] * dz)
    for i, j in zip(*np.nonzero(cloudy.any(axis=2))):
        for kk in np.nonzero(cloudy[i, j])[0]:
            here = inside & (k == kk)
            np.subtract.at(want[i // 2, j // 2], (z[here] // dz).astype(int),
                           area * step)
    np.testing.assert_allclose(clear, want, atol=area * 0.2)
    assert np.any(want < cell[0] * cell[1] * dz)


def blocks(image, size=4):
    h, w = image.shape[:2]
    return image.reshape(h // size, size, w // size, size,
                         *image.shape[2:]).mean(axis=(1, 3))


@gpu
def test_the_stretched_grid_is_the_fine_one_in_air(device):
    """One cloud on a fine even grid and on a stretched grid that holds it
    exactly, in air, each baked (with the same seed, so much of their noise
    is shared) and marched. The march's first scattering, the exact beam
    through the exact transmittance, is the same field's read at the same
    points: within the half floats. The whole picture's flux is each grid's
    own cells', 200 m tall on the fine grid and up to 1200 m on the
    stretched one, so it agrees to a few percent in blocks. The air's
    profile above the box is the same air's. Read as if its levels were
    even, the stretched grid is another cloud, far off.

    Measured when written: the first scattering within 0.3 % of the fine
    grid's at the 99th percentile (the control 31 %); the whole picture's
    4 x 4 blocks within 2.7 % at the 95th (another seed of the fine grid
    1.5 %, the control 19 %). In the box, the profile differs by up to
    9 %: a cell with cloud adds to the level of its centre (lb_flush), and
    a stretched cell spans five; the march reads the profile there only
    over itself (lm_air_ratio, lm_air_grid_ratio), so that cancels."""
    fine, stretched = clouds()
    liquid = scattering.liquid()
    air = hazy()
    sun_az, sun_el = 200.0, 40.0
    v = view((-1500.0, 300.0, 1200.0), 75.0, 12.0, 60.0, (64, 48),
             sun_az, sun_el)

    def picture(sigma, z):
        field = lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=BMAX,
                                  periodic=False, z_levels=z, device=device)
        b = lbk.LightBaker(field)
        light = b.bake(sun_azimuth=sun_az, sun_elevation=sun_el,
                       sun_irradiance=SUN, liquid=liquid, air=air,
                       margin=5000.0, photons=1 << 22, rounds=4, seed=7)
        assert light.stats["sun"]["violations"] == 0
        m = lmh.LightMarcher(b, light, liquid=liquid)
        first = m.render(v, sub=4, even_gain=0.0, through="exact",
                         beam_thinned=False, direct_tau=True,
                         sun_disc=False).radiance.astype(np.float64)
        whole = m.render(v, sub=4, sun_disc=False).radiance.astype(np.float64)
        return light, first, whole

    la, fa, wa = picture(fine, FINE)
    lb, fb, wb = picture(stretched, STRETCHED)
    lc, fc, wc = picture(stretched, None)
    first_b = np.abs(fb / fa - 1.0)
    first_c = np.abs(fc / fa - 1.0)
    assert np.percentile(first_b, 99) < 0.01
    assert np.percentile(first_c, 99) > 0.1
    ba, bb, bc = blocks(wa), blocks(wb), blocks(wc)
    off_b = np.percentile(np.abs(bb / ba - 1.0), 95)
    off_c = np.percentile(np.abs(bc / ba - 1.0), 95)
    assert off_b < 0.04 and off_c > 4 * off_b, (off_b, off_c)
    above = np.arange(la.profile.shape[0]) * la.level_dz >= BMAX[2]
    lum = np.asarray(lbk.LUM)
    pa, pb = (la.profile @ lum)[above], (lb.profile @ lum)[above]
    se = np.hypot(la.profile_se, lb.profile_se)[above]
    assert np.all(np.abs(pa - pb) < 5 * se + 1e-3 * pa)


@gpu
def test_a_field_on_levels_not_its_own_is_refused(device):
    sigma = np.zeros((8, 8, STRETCHED.size), np.float32)
    with pytest.raises(ValueError):
        lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=(400.0, 400.0, 3000.0),
                          periodic=True, z_levels=STRETCHED, device=device)
    with pytest.raises(ValueError):
        lbk.FieldOnDevice(sigma[:, :, :-1], bmin=BMIN, bmax=BMAX,
                          periodic=True, z_levels=STRETCHED, device=device)
    # Even levels given as heights are even levels: the same field.
    even = levels.even_levels(STRETCHED.size, BMIN[2], BMAX[2])
    a = lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=BMAX, periodic=True,
                          z_levels=even, device=device)
    b = lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=BMAX, periodic=True,
                          device=device)
    assert not a.uneven and a.fingerprint == b.fingerprint
    c = lbk.FieldOnDevice(sigma, bmin=BMIN, bmax=BMAX, periodic=True,
                          z_levels=STRETCHED, device=device)
    assert c.uneven and c.fingerprint != b.fingerprint
