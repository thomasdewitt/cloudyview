"""The slab solution held to known answers, and the path tracer held to it."""

import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.atmosphere import Air
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import soar_gpu_adapter
from tests.renderer.slab import h_function, radiance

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


CELLS = (8, 8, 64)
DEPTH = 1600.0


@pytest.mark.skipif(soar_gpu_adapter() is None,
                    reason="needs a real GPU adapter")
@pytest.mark.parametrize("looking", ["down", "up"])
@pytest.mark.parametrize("peak_share", [0.0, 0.5])
def test_the_path_tracer_finds_the_same_light(peak_share, looking):
    """Droplets, optical depth 3, the sun 40 degrees from the vertical. With
    the forward peak traced whole the tracer is exact, to its noise; with
    half of each scattering taken as straight on it is within 1.2 %."""
    from cloudyview.soar.pathtracer import PathTracer
    tau, elevation = 3.0, 50.0
    p = scattering.liquid()
    exact = np.array([radiance(p.one_minus_mu, p.values[:, c],
                               1 - p.coalbedo[c], tau,
                               np.sin(np.radians(elevation)))
                      for c in range(3)])[:, 0 if looking == "down" else 1]
    pt = PathTracer(periodic=True)
    # The field fades to half across the outer half cell of the box
    # (volume.wgsl, edge_taper), which takes a quarter of a cell from a column.
    sigma = tau / DEPTH / (1 - 0.25 / CELLS[2])
    pt.upload_volume(np.full(CELLS, sigma, np.float32))
    pt.set_phase(p, peak_share=peak_share)
    state = SceneState(bmin=[0.0, 0.0, 1000.0],
                       bmax=[800.0, 800.0, 1000.0 + DEPTH], dt_view=100.0,
                       dt_light=100.0, periodic=True, ocean_enabled=False)
    view = ViewState(
        camera_position=[400.0, 400.0, 4000.0 if looking == "down" else 300.0],
        azimuth=0.0, elevation=-90.0 if looking == "down" else 90.0, fov=0.5,
        output_size=(64, 64), render_size=(64, 64), sun_azimuth=150.0,
        sun_elevation=elevation)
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
    tau, elevation = 3.0, 50.0
    p = scattering.liquid()
    exact = np.array([radiance(p.one_minus_mu, p.values[:, c],
                               1 - p.coalbedo[c], tau,
                               np.sin(np.radians(elevation)))
                      for c in range(3)])[:, 0 if looking == "down" else 1]
    bottom, top = levels.box_z(UNEVEN_Z)
    assert bottom == 1000.0 and top < 4000.0
    pt = PathTracer(periodic=True, uneven_levels=True)
    sigma = np.broadcast_to(uneven_profile(tau), (8, 8, UNEVEN_Z.size))
    pt.upload_volume(np.ascontiguousarray(sigma, np.float32))
    pt.set_phase(p, peak_share=0.5)
    state = SceneState(bmin=[0.0, 0.0, bottom], bmax=[800.0, 800.0, top],
                       dt_view=100.0, dt_light=100.0, periodic=True,
                       ocean_enabled=False, z_levels=UNEVEN_Z.tolist())
    view = ViewState(
        camera_position=[400.0, 400.0, 4000.0 if looking == "down" else 300.0],
        azimuth=0.0, elevation=-90.0 if looking == "down" else 90.0, fov=0.5,
        output_size=(64, 64), render_size=(64, 64), sun_azimuth=150.0,
        sun_elevation=elevation)
    r = pt.render(state, view, spp=16384, air=Air.none(),
                  sun_irradiance=(1, 1, 1), seed=6)
    assert r.complete and r.violations == 0
    v = r.mean.reshape(-1, 3)
    se = v.std(0, ddof=1) / np.sqrt(len(v))
    assert np.all(se < 5e-3 * exact)
    slack = 4 * se + 0.012 * exact
    assert np.all(np.abs(v.mean(0) - exact) < slack), (v.mean(0) / exact, se / exact)
