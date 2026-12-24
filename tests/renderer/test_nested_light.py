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
from cloudyview import held, scattering
from cloudyview.atmosphere import Air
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
HAZE = 1e-5
AIR = Air(haze_dry=HAZE, relative_humidity=0.8)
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


def witnessed(sigma, periodic, cell_voxels, seed, **levels_and_nest):
    """A field's light, its picture, and the cells that hold cloud."""
    field = FieldOnDevice(sigma, bmin=LOW, bmax=HIGH, periodic=periodic,
                          **levels_and_nest)
    baker = LightBaker(field, cell_voxels=cell_voxels)
    light = baker.bake(
        sun_irradiance=SUN_IRRADIANCE, liquid=scattering.liquid(), ice=None,
        air=AIR, margin=None if periodic else 5000.0, photons=1 << 24,
        rounds=8, seed=seed, wind_speed=5.0, **SUN)
    assert light.stats["sun"]["violations"] == 0
    picture = LightMarcher(
        baker, light, liquid=scattering.liquid(), ice=None).render(
            view(96, 64), wind_speed=5.0).radiance @ LUMINANCE
    return light, picture, baker.majorants() > 0


@pytest.fixture(scope="module", params=[False, True],
                ids=["open", "periodic"])
def fine_alone(fields, request):
    """(whether it is periodic, witnessed() of the fine field), the light in
    cells of as many metres as 4 outer voxels."""
    return request.param, witnessed(fields[0], request.param, 4 * FINER, 2)


@pytest.mark.parametrize("uneven", [False, True])
def test_witness_of_a_pair_is_that_of_the_fine_field(fields, fine_alone, uneven):
    _, outer, nest = fields
    periodic, (fine_light, alone, cloudy) = fine_alone
    light, pair, _ = witnessed(outer, periodic, 4, 1, z_levels=heights(uneven),
                               nest=nest)
    if not uneven:                      # else the cells differ in height
        both = light.complete & fine_light.complete & cloudy
        sums = [(one.sun[both] @ LUMINANCE).sum() for one in (light, fine_light)]
        assert sums[0] == pytest.approx(sums[1], rel=5e-3)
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


def test_a_nest_taller_than_its_field_is_drawn_whole():
    """From the side, where the nest's cloud stands above the low one's: cloud and
    not the sky beside it, and in witness and behold as bright as the same cloud
    in one fine field. (Witness is at 0.81 of behold on it with the nest and
    without: a small block of cloud is where its even light is worst.)"""
    outer, nest = small_pair()
    lwc = np.repeat(np.repeat(outer.lwc, 2, axis=0), 2, axis=1)
    lwc[8:24, 8:24] = nest.lwc
    x = 50.0 * (np.arange(32) + 0.5)
    one = cv.CloudField(lwc=lwc, iwc=None, x=x, y=x, z=outer.z)
    camera = cv.Camera(position=(0.0, -3.5, 0.5), azimuth=0, elevation=0,
                       fov=40)
    size, got = (48, 32), {}
    try:
        for name, field, inside in (("one", one, None), ("pair", outer, nest)):
            light = cv.bake(field, nest=inside, photons=1 << 23, haze=HAZE)
            got[name] = (cv.witness(field, camera, nest=inside, light=light,
                                    size=size),
                         cv.behold(field, camera, nest=inside, size=size,
                                   spp=1024, haze=HAZE))
            # The nest's shadows need the grid toward the sun whole.
            assert held._held.march.tau_divisor == (2 if inside is None else 1)
        for picture in got["pair"]:
            assert picture.metadata["nest"] == {"source": None,
                                                "shape": [16, 16, 40]}
        with pytest.raises(ValueError, match="another field|fingerprint"):
            cv.witness(outer, camera, light=light, size=size)
        with pytest.raises(ValueError, match="nest"):
            cv.behold(outer, camera, nest=outer, size=size, spp=1)
    finally:
        held.release()
    for one, pair in zip(*(got[k] for k in ("one", "pair"))):
        one, pair = (np.asarray(p.radiance) @ LUMINANCE for p in (one, pair))
        assert pair.mean() == pytest.approx(one.mean(), rel=0.03)
        assert pair[:, 18:30].mean() == pytest.approx(one[:, 18:30].mean(),
                                                      rel=0.03)
        high = pair[8]                       # above the low cloud's top
        assert abs(high[18:30].mean() / high[:4].mean() - 1) > 0.2
