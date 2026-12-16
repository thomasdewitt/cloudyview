"""The path tracer (cloudyview/soar/pathtrace.wgsl and transport.wgsl).

Checks with exact answers, and checks of one render against another that
must agree within noise. The GPU ones skip without a real adapter.
"""

import dataclasses

import numpy as np
import pytest

from cloudyview import scattering
from cloudyview.soar.pathtracer import PHASE_BINS, phase_buffer, phase_rows
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import soar_gpu_adapter

gpu = pytest.mark.skipif(soar_gpu_adapter() is None,
                         reason="needs a real GPU adapter")


def lossless(p):
    """The same phase function with an albedo of exactly 1."""
    return dataclasses.replace(p, coalbedo=np.zeros(3))


def grey(p, channel):
    """The function and albedo of one channel, in all three."""
    return scattering.PhaseFunction(
        p.angles_deg, np.repeat(p.values[:, channel:channel + 1], 3, axis=1),
        np.full(3, p.coalbedo[channel]))


# --- the phase buffer ------------------------------------------------------------

def test_the_phase_buffer_says_where_each_table_is():
    liquid = scattering.liquid()
    ice = scattering.ice("column", "smooth")
    buf = phase_buffer([liquid, None, liquid.without_peak(), ice])
    head = buf[:5].view(np.uint32)
    assert head[0, 0] == 4
    assert head[2, 1] == 0                              # table 1 is absent
    for k, p in ((0, liquid), (2, liquid.without_peak()), (3, ice)):
        first, n, index = head[1 + k, :3]
        assert n == p.angles_deg.size
        assert index == first + 2 * n
        nodes = buf[first:first + 2 * n]
        np.testing.assert_allclose(nodes[0::2, 0], p.one_minus_mu,
                                   rtol=1e-6, atol=1e-12)
        # Each channel integrates to 1, and its cumulative column ends there.
        np.testing.assert_allclose(
            scattering.sphere_integral(nodes[0::2, 0].astype(float),
                                       nodes[0::2, 1:].astype(float)),
            1.0, rtol=1e-5)
        np.testing.assert_array_equal(nodes[-1, :3], 1.0)
        assert np.all(np.diff(nodes[1::2, :3], axis=0) >= 0)


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_each_bin_brackets_what_falls_in_it(channel):
    """A value of the cumulative column in bin j lies between the nodes the
    bin's bracket names, so the shader's short search starts right."""
    nodes, index = phase_rows(scattering.liquid())
    cdf = nodes[1::2, channel].astype(np.float64)
    rows = index.reshape(PHASE_BINS, 8)
    lo, hi = rows[:, 2 + 2 * channel], rows[:, 3 + 2 * channel]
    c = np.random.default_rng(channel).random(20000)
    j = np.minimum((c * PHASE_BINS).astype(int), PHASE_BINS - 1)
    at = np.searchsorted(cdf, c, side="right") - 1
    assert np.all(lo[j] <= at) and np.all(at < hi[j])


# --- renders ---------------------------------------------------------------------

N = 64
VOXEL = 100.0
BMIN = np.array([0.0, 0.0, 1000.0])
BMAX = BMIN + N * VOXEL


def blob():
    """Lumpy cloud: a Gaussian blob times a field of bumps, so that bricks
    differ and some are empty. Its middle is some 130 optical depths across."""
    g = (np.arange(N) + 0.5) / N - 0.5
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    r2 = x * x + y * y + z * z
    bumps = 0.5 + 0.5 * np.sin(23 * x) * np.sin(19 * y + 1) * np.sin(29 * z + 2)
    sigma = 1e-1 * np.exp(-r2 / (2 * 0.16 ** 2)) * bumps
    sigma[r2 > 0.42 ** 2] = 0.0
    return sigma.astype(np.float32)


def blob_scene():
    state = SceneState(bmin=list(BMIN), bmax=list(BMAX), dt_view=VOXEL,
                       dt_light=VOXEL, periodic=False, ocean_enabled=False)
    centre = 0.5 * (BMIN + BMAX)
    view = ViewState(
        camera_position=list(centre + np.array([-9000.0, -6000.0, 2500.0])),
        azimuth=56.3, elevation=-13.0, fov=50.0, output_size=(48, 32),
        render_size=(48, 32), sun_azimuth=120.0, sun_elevation=40.0)
    return state, view


def channel_means(r, mask=None):
    """The mean over pixels per channel, and its standard error from the
    pixels' scatter (every pixel's samples are independent of every
    other's)."""
    v = r.mean.reshape(-1, 3) if mask is None else r.mean[mask]
    return v.mean(axis=0), v.std(axis=0, ddof=1) / np.sqrt(v.shape[0])


@pytest.fixture(scope="module")
def tracer():
    from cloudyview.soar.pathtracer import PathTracer
    return PathTracer()


@gpu
@pytest.mark.parametrize("with_ice", [False, True])
def test_a_white_furnace_stays_white_in_every_channel(tracer, with_ice):
    """Albedo 1, a sky of radiance 1 in every direction, no sun: no light is
    lost anywhere, so every pixel's mean is 1 in every channel. The phase
    functions differ by channel, so a sample's three throughputs differ and
    only their means are 1; a wrong weight in the choice of channel shows
    here."""
    state, view = blob_scene()
    sigma = blob()
    ice = None
    if with_ice:
        g = (np.arange(N) + 0.5) / N
        ice = np.broadcast_to(g[None, None, :], sigma.shape).astype(np.float32)
    tracer.upload_volume(sigma, ice_fraction=ice, brick=4)
    tracer.set_phase(lossless(scattering.liquid()),
                     lossless(scattering.ice("plate", "smooth")),
                     peak_share=0.5)
    tracer.set_sky(np.ones((4, 8, 3)))
    r = tracer.render(state, view, spp=256, sun_irradiance=(0, 0, 0), seed=3)
    assert r.complete and r.violations == 0
    deep = r.scatterings > 50 * r.samples
    assert deep.sum() > 100, "the furnace should have deep paths to test"
    mean, se = channel_means(r, deep)
    assert np.all(np.abs(mean - 1.0) < 4 * se + 1e-6), (mean, se)
    mean, se = channel_means(r)
    assert np.all(np.abs(mean - 1.0) < 4 * se + 1e-6), (mean, se)


def slab_scene(tau):
    """A horizontally endless slab of uniform cloud, `tau` thick, seen from
    below through a narrow field: every pixel sees the same thing."""
    n = (8, 8, 16)
    depth = 1600.0
    sigma = np.full(n, tau / depth, np.float32)
    bmin = [0.0, 0.0, 1000.0]
    bmax = [800.0, 800.0, 1000.0 + depth]
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=100.0, dt_light=100.0,
                       periodic=True, ocean_enabled=False)
    view = ViewState(camera_position=[400.0, 400.0, 300.0], azimuth=0.0,
                     elevation=75.0, fov=6.0, output_size=(24, 24),
                     render_size=(24, 24), sun_azimuth=150.0,
                     sun_elevation=50.0)
    return sigma, state, view


@gpu
def test_three_channels_together_match_each_alone():
    """Thick cloud from below, deep multiple scattering: the three-channel
    render against three renders each carrying one channel's phase function
    and albedo in all three. They must agree within noise, which tests the
    channel choice and its weights over paths hundreds of scatterings long,
    and everything that samples by channel."""
    from cloudyview.soar.pathtracer import PathTracer
    pt = PathTracer(periodic=True)
    sigma, state, view = slab_scene(tau=30.0)
    pt.upload_volume(sigma, brick=4)
    pt.set_sky(np.zeros((4, 8, 3)))
    liquid = scattering.liquid()
    sun = (1.0, 1.0, 1.0)
    pt.set_phase(liquid, peak_share=0.5)
    together = pt.render(state, view, spp=4096, sun_irradiance=sun, seed=11)
    assert together.violations == 0
    assert (together.scatterings.sum() / together.samples.sum()) > 50
    mean, se = channel_means(together)
    for c in range(3):
        pt.set_phase(grey(liquid, c), peak_share=0.5)
        alone = pt.render(state, view, spp=4096, sun_irradiance=sun,
                          seed=20 + c)
        m, s = channel_means(alone)
        assert np.allclose(m, m[c]), "a grey render is grey"
        z = (mean[c] - m[c]) / np.hypot(se[c], s[c])
        assert abs(z) < 4, (c, mean[c], m[c], z)
