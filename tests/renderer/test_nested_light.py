"""Behold and Witness of a field with a finer one inside it (its nest).

The reference is a fine field alone. The pair shows the same cloud: its nest is
the fine field's middle, which holds all of the cloud, and the outer field is
random cloud where the nest hides it and clear elsewhere. So a read of the
outer field where the nest lies, a nest misplaced, or a bound of the outer
field's alone, each changes the picture."""

from types import SimpleNamespace

import numpy as np
import pytest

import cloudyview as cv
from cloudyview import scattering
from cloudyview.atmosphere import Air
from cloudyview.held import release
from cloudyview.image import LUMINANCE
from cloudyview.radiance import SUN_IRRADIANCE
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker
from cloudyview.soar.lightmarch import LightMarcher
from cloudyview.soar.pathtracer import PathTracer
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import soar_gpu_adapter

pytestmark = pytest.mark.skipif(soar_gpu_adapter() is None,
                                reason="needs a real GPU adapter")

N, FINER, VOXEL = 32, 3, 100.0
FIRST, LAST = 4, N - 4                 # the outer voxels the nest spans
LOW = np.array([0.0, 0.0, 1000.0])
HIGH = LOW + N * VOXEL
AIR = Air(haze_dry=1e-5, relative_humidity=0.8)
SUN = dict(sun_azimuth=120.0, sun_elevation=40.0)


@pytest.fixture(scope="module")
def fields():
    """(the fine field, the outer one, its nest)."""
    n = N * FINER
    g = (np.arange(n) + 0.5) / n - 0.5
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    r2 = x * x + y * y + z * z
    fine = 0.06 * np.exp(-r2 / (2 * 0.14 ** 2)) * (
        0.5 + 0.5 * np.sin(61 * x) * np.sin(53 * y + 1) * np.sin(71 * z + 2))
    fine[r2 > 0.33 ** 2] = 0.0
    fine = fine.astype(np.float32)
    middle = (slice(FIRST * FINER, LAST * FINER),) * 3
    outer = np.zeros((N, N, N), np.float32)
    hidden = (slice(FIRST + 1, LAST - 1),) * 3
    outer[hidden] = np.random.default_rng(1).uniform(
        0.0, 0.05, outer[hidden].shape)
    nest = SimpleNamespace(sigma=fine[middle], bmin=LOW + FIRST * VOXEL,
                           bmax=LOW + LAST * VOXEL, z=None)
    return fine, outer, nest


def heights(uneven):
    """The outer field's levels, every other one moved by a fifth of a layer
    but by the box's faces: or None, even ones."""
    if not uneven:
        return None
    z = LOW[2] + (np.arange(N) + 0.5) * VOXEL
    z[2:-2:2] += 0.2 * VOXEL
    return z


def view(width, height):
    at = 0.5 * (LOW + HIGH) + np.array([-2600.0, -1800.0, 900.0])
    return ViewState(camera_position=[float(v) for v in at], azimuth=55.0,
                     elevation=-15.0, fov=45.0, output_size=(width, height),
                     render_size=(width, height), **SUN)


@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_behold_of_a_pair_is_that_of_the_fine_field(fields, periodic, uneven):
    fine, outer, nest = fields
    box = dict(bmin=list(LOW), bmax=list(HIGH), periodic=periodic,
               ocean_enabled=False)
    got = []
    for seed, nested in ((3, True), (4, False)):
        tracer = PathTracer(periodic=periodic)
        tracer.set_phase(scattering.liquid(), peak_share=scattering.PEAK_SHARE)
        state = SceneState(**box)
        if nested:
            tracer.upload_volume(outer, z_levels=heights(uneven), nest=nest,
                                 box=(LOW, HIGH))
            with pytest.raises(ValueError, match="has not a nest"):
                tracer.render(state, view(8, 8), spp=1, air=AIR)
            state = SceneState(**box, nested=True, nest_bmin=list(nest.bmin),
                               nest_bmax=list(nest.bmax))
        else:
            tracer.upload_volume(fine)
        r = tracer.render(state, view(48, 32), spp=8192, air=AIR, seed=seed)
        assert r.violations == 0
        got.append(r)
    pair, alone = got
    off = (pair.mean - alone.mean) @ LUMINANCE
    noise = np.hypot(pair.luminance_se, alone.luminance_se)
    assert np.mean((off / noise) ** 2) < 1.2
    assert abs(off.sum()) < 4 * np.sqrt((noise ** 2).sum())


@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_witness_of_a_pair_is_that_of_the_fine_field(fields, periodic, uneven):
    """The light is kept in cells of 4 outer voxels, so the fine field's is
    baked in cells of as many metres."""
    fine, outer, nest = fields
    lights, pictures = [], []
    for seed, nested in ((1, True), (2, False)):
        field = FieldOnDevice(
            outer if nested else fine, bmin=LOW, bmax=HIGH, periodic=periodic,
            z_levels=heights(uneven) if nested else None,
            nest=nest if nested else None)
        baker = LightBaker(field, cell_voxels=4 if nested else 4 * FINER)
        light = baker.bake(
            sun_irradiance=SUN_IRRADIANCE, liquid=scattering.liquid(), ice=None,
            air=AIR, margin=None if periodic else 5000.0, photons=1 << 24,
            rounds=8, seed=seed, wind_speed=5.0, **SUN)
        assert light.stats["sun"]["violations"] == 0
        lights.append(light)
        pictures.append(LightMarcher(
            baker, light, liquid=scattering.liquid(), ice=None).render(
                view(96, 64), wind_speed=5.0).radiance @ LUMINANCE)
    if not uneven:                      # else the cells differ in height
        both = lights[0].complete & lights[1].complete & (
            baker.majorants() > 0)
        sums = [(light.sun[both] @ LUMINANCE).sum() for light in lights]
        assert sums[0] == pytest.approx(sums[1], rel=5e-3)
    pair, alone = pictures
    assert pair.mean() == pytest.approx(alone.mean(), rel=1e-2)
    assert np.sqrt(np.mean((pair - alone) ** 2)) < 0.02 * alone.mean()


def small_pair():
    """A low cloud, and in its middle a finer one that stands 1 km higher."""
    x = 100.0 * (np.arange(16) + 0.5)
    z = 100.0 * (np.arange(40) + 0.5)
    lwc = np.zeros((16, 16, 40), np.float32)
    lwc[2:14, 2:14, 10:14] = 0.3
    outer = cv.CloudField(lwc=lwc, iwc=None, x=x, y=x, z=z)
    x = 400.0 + 50.0 * (np.arange(16) + 0.5)
    lwc = np.zeros((16, 16, 40), np.float32)
    lwc[2:14, 2:14, 10:24] = 0.5
    return outer, cv.CloudField(lwc=lwc, iwc=None, x=x, y=x, z=z)


def test_witness_agrees_with_behold_on_a_nest_taller_than_its_field():
    """From the side, where its cloud stands above the low one's: cloud and not
    the sky beside it, and as bright in witness as in behold."""
    outer, nest = small_pair()
    camera = cv.Camera(position=(0.5, -1.0, 0.75), azimuth=0, elevation=0,
                       fov=40)
    size, haze = (48, 32), 1e-5
    try:
        light = cv.bake(outer, nest=nest, photons=1 << 23, haze=haze)
        witness = cv.witness(outer, camera, nest=nest, light=light, size=size)
        behold = cv.behold(outer, camera, nest=nest, size=size, spp=1024,
                           haze=haze)
        assert behold.metadata["nest"] == witness.metadata["nest"] == {
            "source": None, "shape": [16, 16, 40]}
        with pytest.raises(ValueError, match="another field|fingerprint"):
            cv.witness(outer, camera, light=light, size=size)
        with pytest.raises(ValueError, match="nest"):
            cv.behold(outer, camera, nest=outer, size=size, spp=1)
    finally:
        release()
    a, b = (np.asarray(p.radiance) @ LUMINANCE for p in (witness, behold))
    cloud = b[:, 18:30]                      # the columns of the nest
    clear = b[:, :4]
    top = 32 // 4
    print("nest over sky", cloud[top].mean() / clear[top].mean(), "witness/behold",
          a.mean() / b.mean(), a[:, 18:30].mean() / cloud.mean())
    assert abs(cloud[top].mean() / clear[top].mean() - 1) > 0.2
    assert a.mean() == pytest.approx(b.mean(), rel=0.05)
    assert a[:, 18:30].mean() == pytest.approx(cloud.mean(), rel=0.08)
