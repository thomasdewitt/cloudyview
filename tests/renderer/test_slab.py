"""The slab solution held to known answers, and the path tracer held to it."""

from functools import lru_cache

import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.atmosphere import Air
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import soar_gpu_adapter
from tests.renderer.slab import h_function, radiance, radiance_of

ISOTROPIC = (np.array([0.0, 2.0]), np.full(2, 1 / (4 * np.pi)))


def test_a_thin_slab_scatters_once():
    p = scattering.liquid()
    tau, mu = 1e-4, 0.6
    up, down = radiance(p.one_minus_mu, p.values[:, 1], 1.0, tau, mu)
    for got, x in ((up, 1 + mu), (down, 1 - mu)):
        single = tau * np.interp(x, p.one_minus_mu, p.values[:, 1])
        assert got == pytest.approx(single, rel=2e-3)


@pytest.mark.parametrize("albedo", [0.5, 0.9, 0.99])
def test_an_endlessly_thick_slab_is_chandrasekhars(albedo):
    """Isotropic scattering: albedo / 4 pi * mu0 / (mu + mu0) H(mu) H(mu0)."""
    mu = 0.6
    up, _ = radiance(*ISOTROPIC, albedo, 400.0, mu, streams=32)
    exact = (albedo / (4 * np.pi) * mu / (1 + mu)
             * h_function(albedo, 1.0) * h_function(albedo, mu))
    assert up == pytest.approx(exact, rel=1e-5)


def test_the_numerical_choices_do_not_show():
    p = scattering.liquid()
    v = p.values[:, 2]
    base = radiance(p.one_minus_mu, v, 1.0, 10.0, 0.766)
    finer = radiance(p.one_minus_mu, v, 1.0, 10.0, 0.766, streams=360,
                     thinnest=1e-8)
    np.testing.assert_allclose(base, finer, rtol=2e-4)


def test_rain_is_solved_with_its_peak_taken_as_straight_on():
    """The rain's peak is far too narrow for the series, whose answer to the whole
    function is negative. Without it, and with the rainbow (looking down, the light
    has turned by 140 degrees) in closed form, the number of angles does not show;
    and droplets, solved both ways, say what the peak's half costs."""
    mu, rain, droplets = np.sin(np.radians(50.0)), scattering.rain(), scattering.liquid()
    for c in range(3):
        base = radiance_of(rain, c, 3.0, mu, 0.5)
        assert np.all(base > 0)
        np.testing.assert_allclose(base, radiance_of(rain, c, 3.0, mu, 0.5, 360),
                                   rtol=2e-3)
    np.testing.assert_allclose(radiance_of(droplets, 1, 3.0, mu, 0.5),
                               radiance_of(droplets, 1, 3.0, mu), rtol=0.02)


CELLS = (8, 8, 64)
DEPTH = 1600.0
# The slab the path tracer is held to: its optical depth, and the sun's elevation.
TAU, ELEVATION = 3.0, 50.0


@lru_cache
def exact_slab(kind, straight_on=0.0):
    """What the slab of droplets or rain sends, per channel: (up, down)."""
    p = getattr(scattering, kind)()
    return np.array([radiance_of(p, c, TAU, np.sin(np.radians(ELEVATION)),
                                 straight_on) for c in range(3)])


@pytest.mark.skipif(soar_gpu_adapter() is None,
                    reason="needs a real GPU adapter")
@pytest.mark.parametrize("looking", ["down", "up"])
@pytest.mark.parametrize("peak_share, kind", [(0.0, "liquid"), (0.5, "liquid"),
                                              (0.5, "rain")])
def test_the_path_tracer_finds_the_same_light(peak_share, looking, kind):
    """Droplets or rain, optical depth 3, the sun 40 degrees from the
    vertical. With the forward peak traced whole the tracer is exact, to its
    noise; with half of each scattering taken as straight on it is within
    1.2 %. (The rain's half is its forward peak, 0.04 degrees wide, which the
    solution takes as straight on too.)"""
    from cloudyview.soar.pathtracer import PathTracer
    p = getattr(scattering, kind)()
    exact = exact_slab(kind, 0.5 if kind == "rain" else 0.0)[
        :, 0 if looking == "down" else 1]
    pt = PathTracer(periodic=True)
    # The field fades to half across the outer half cell of the box
    # (volume.wgsl, edge_taper), which takes a quarter of a cell from a column.
    sigma = TAU / DEPTH / (1 - 0.25 / CELLS[2])
    raining = kind == "rain"
    pt.upload_volume(np.full(CELLS, sigma, np.float32),
                     rain_fraction=np.ones(CELLS, np.float32) if raining else None)
    pt.set_phase(scattering.liquid(), rain=p if raining else None,
                 peak_share=peak_share)
    state = SceneState(bmin=[0.0, 0.0, 1000.0],
                       bmax=[800.0, 800.0, 1000.0 + DEPTH],
                       periodic=True, ocean_enabled=False)
    view = ViewState(
        camera_position=[400.0, 400.0, 4000.0 if looking == "down" else 300.0],
        azimuth=0.0, elevation=-90.0 if looking == "down" else 90.0, fov=0.5,
        output_size=(64, 64), render_size=(64, 64), sun_azimuth=150.0,
        sun_elevation=ELEVATION)
    r = pt.render(state, view, spp=16384 if peak_share else 131072,
                  air=Air.none(), sun_irradiance=(1, 1, 1), seed=5)
    assert r.complete and r.violations == 0
    v = r.mean.reshape(-1, 3)
    se = v.std(0, ddof=1) / np.sqrt(len(v))
    assert np.all(se < 5e-3 * exact)
    slack = 4 * se + (0.012 * exact if peak_share else 0)
    assert np.all(np.abs(v.mean(0) - exact) < slack), (v.mean(0) / exact, se / exact)


# Levels 20 m apart at the bottom of the slab and 130 m at its top.
UNEVEN_Z = 1010.0 + np.concatenate([[0.0], np.cumsum(20.0 * 1.05 ** np.arange(39))])


def uneven_profile(tau):
    """Cloud on UNEVEN_Z, none in the outer two levels on either side and
    unevenly spread between, holding optical depth `tau` with the field
    linear in height between levels."""
    from cloudyview import levels
    t = np.linspace(0.0, 1.0, UNEVEN_Z.size)
    s = 1.0 + 0.8 * np.sin(7.0 * t)
    s[:2] = s[-2:] = 0.0
    s *= tau / np.trapezoid(s, UNEVEN_Z)
    # Read as even levels, the same values would hold another optical depth.
    as_even = levels.even_levels(UNEVEN_Z.size, *levels.box_z(UNEVEN_Z))
    assert abs(np.trapezoid(s, as_even) / tau - 1) > 0.15
    return s


@pytest.mark.skipif(soar_gpu_adapter() is None,
                    reason="needs a real GPU adapter")
@pytest.mark.parametrize("looking", ["down", "up"])
def test_a_slab_on_uneven_levels_is_the_exact_slab(looking):
    """With one albedo and one phase function, a slab's light depends on
    its optical depth alone, however the cloud is spread in height. So the
    cloud of optical depth 3 on uneven levels, read at their own heights,
    must send the uniform slab's light (half the peak taken as straight on,
    so within 1.2 %, as above)."""
    from cloudyview import levels
    from cloudyview.soar.pathtracer import PathTracer
    p = scattering.liquid()
    exact = exact_slab("liquid")[:, 0 if looking == "down" else 1]
    bottom, top = levels.box_z(UNEVEN_Z)
    assert bottom == 1000.0 and top < 4000.0
    pt = PathTracer(periodic=True)
    sigma = np.broadcast_to(uneven_profile(TAU), (8, 8, UNEVEN_Z.size))
    pt.upload_volume(np.ascontiguousarray(sigma, np.float32),
                     z_levels=UNEVEN_Z)
    pt.set_phase(p, peak_share=0.5)
    state = SceneState(bmin=[0.0, 0.0, bottom], bmax=[800.0, 800.0, top],
                       periodic=True, ocean_enabled=False)
    view = ViewState(
        camera_position=[400.0, 400.0, 4000.0 if looking == "down" else 300.0],
        azimuth=0.0, elevation=-90.0 if looking == "down" else 90.0, fov=0.5,
        output_size=(64, 64), render_size=(64, 64), sun_azimuth=150.0,
        sun_elevation=ELEVATION)
    r = pt.render(state, view, spp=16384, air=Air.none(),
                  sun_irradiance=(1, 1, 1), seed=6)
    assert r.complete and r.violations == 0
    v = r.mean.reshape(-1, 3)
    se = v.std(0, ddof=1) / np.sqrt(len(v))
    assert np.all(se < 5e-3 * exact)
    slack = 4 * se + 0.012 * exact
    assert np.all(np.abs(v.mean(0) - exact) < slack), (v.mean(0) / exact, se / exact)
