"""The path tracer (cloudyview/soar/pathtrace.wgsl and transport.wgsl).

Checks with exact answers, and checks of one render against another that
must agree within noise. The GPU ones skip without a real adapter.
"""

import dataclasses
import math

import numpy as np
import pytest

from cloudyview import radiance, scattering
from cloudyview.atmosphere import Air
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


def grey_air(air, channel):
    """The air with one channel's extinction and albedo in all three."""
    return dataclasses.replace(
        air, rayleigh=(air.rayleigh[channel],) * 3,
        haze_albedo=(air.haze_albedo[channel],) * 3)


# Air with more haze than a clear day, so that a small render has many
# scatterings in it.
HAZY = Air(haze_dry=5e-5, relative_humidity=0.8)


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
    state = SceneState(bmin=list(BMIN), bmax=list(BMAX), periodic=False,
                       ocean_enabled=False)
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


def lossless_air(kind):
    """No air, or air that absorbs nothing: the molecules, and the haze at
    one humidity or following a field of it."""
    if kind == "none":
        return Air.none()
    rh = 0.8
    if kind == "field":
        g = (np.arange(N) + 0.5) / N
        rh = np.broadcast_to(0.5 + 0.45 * g[None, :, None],
                             (N, N, N)).copy()
    return dataclasses.replace(HAZY, relative_humidity=rh,
                               haze_albedo=(1.0, 1.0, 1.0))


@gpu
@pytest.mark.parametrize("with_ice,with_rain,air", [
    (False, False, "none"), (True, False, "none"), (True, False, "uniform"),
    (True, False, "field"), (True, True, "none")])
def test_a_white_furnace_stays_white_in_every_channel(tracer, with_ice,
                                                      with_rain, air):
    """Albedo 1, radiance 1 from every direction where a ray leaves the
    scene, no sun: no light is lost anywhere, so every pixel's mean is 1 in
    every channel. The phase functions and the molecules' extinction differ
    by channel, so a sample's three throughputs differ and only their means
    are 1; a wrong weight in the choice of channel shows here."""
    state, view = blob_scene()
    sigma = blob()
    ice = None
    if with_ice:
        g = (np.arange(N) + 0.5) / N
        ice = np.broadcast_to(g[None, None, :], sigma.shape).astype(np.float32)
    tracer.upload_volume(sigma, ice_fraction=ice, brick=4,
                         rain_fraction=0.6 * (1 - ice) if with_rain else None)
    tracer.set_phase(lossless(scattering.liquid()),
                     lossless(scattering.ice("plate", "smooth")),
                     lossless(scattering.rain()), peak_share=0.5)
    r = tracer.render(state, view, spp=256, air=lossless_air(air),
                      sun_irradiance=(0, 0, 0), escape_radiance=(1, 1, 1),
                      seed=3)
    assert r.complete and r.violations == 0 and r.violation is None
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
    state = SceneState(bmin=bmin, bmax=bmax, periodic=True, ocean_enabled=False)
    view = ViewState(camera_position=[400.0, 400.0, 300.0], azimuth=0.0,
                     elevation=75.0, fov=6.0, output_size=(24, 24),
                     render_size=(24, 24), sun_azimuth=150.0,
                     sun_elevation=50.0)
    return sigma, state, view


@gpu
def test_three_channels_together_match_each_alone():
    """Thick cloud from below through hazy air, deep multiple scattering:
    the three-channel render against three renders each carrying one
    channel's phase function, albedos, molecules and sun in all three. They
    must agree within noise, which tests the channel choice and its weights
    over paths hundreds of scatterings long, and everything that samples by
    channel."""
    from cloudyview.soar.pathtracer import PathTracer
    pt = PathTracer(periodic=True)
    sigma, state, view = slab_scene(tau=30.0)
    pt.upload_volume(sigma, brick=4)
    liquid = scattering.liquid()
    sun = np.asarray(radiance.SUN_IRRADIANCE)
    pt.set_phase(liquid, peak_share=0.5)
    together = pt.render(state, view, spp=4096, air=HAZY,
                         sun_irradiance=sun, seed=11)
    assert together.violations == 0
    assert (together.scatterings.sum() / together.samples.sum()) > 50
    mean, se = channel_means(together)
    for c in range(3):
        pt.set_phase(grey(liquid, c), peak_share=0.5)
        alone = pt.render(state, view, spp=4096, air=grey_air(HAZY, c),
                          sun_irradiance=(sun[c],) * 3, seed=20 + c)
        m, s = channel_means(alone)
        assert np.allclose(m, m[c]), "a grey render is grey"
        z = (mean[c] - m[c]) / np.hypot(se[c], s[c])
        assert abs(z) < 4, (c, mean[c], m[c], z)


def empty_scene():
    """A box with no cloud in it, out of the way."""
    sigma = np.zeros((8, 8, 8), np.float32)
    state = SceneState(bmin=[-1e5, -1e5, 1000.0], bmax=[-9e4, -9e4, 2000.0],
                       periodic=False,
                       ocean_enabled=False)
    return sigma, state


@gpu
def test_the_sun_through_the_air_is_the_transmitted_disc(tracer):
    """Every pixel inside the sun's disc, seen from near the sea through
    clear air: the radiance is the sun's above the atmosphere over the
    disc's solid angle, times the air's transmittance along the way, in
    W m^-2 sr^-1 um^-1. What the air scatters toward the camera from beside
    the sun adds a part in a million. Tests the molecules' weights on rays
    that leave unscattered, per channel, and the units."""
    sigma, state = empty_scene()
    tracer.upload_volume(sigma, brick=4)
    tracer.set_phase(scattering.liquid())
    elevation, height = 30.0, 50.0
    view = ViewState(camera_position=[0.0, 0.0, height], azimuth=200.0,
                     elevation=elevation, fov=0.15, output_size=(16, 16),
                     render_size=(16, 16), sun_azimuth=200.0,
                     sun_elevation=elevation)
    r = tracer.render(state, view, spp=256, air=HAZY, seed=5)
    assert r.complete and r.violations == 0
    half = np.radians(0.2665)
    disc = 2 * np.pi * (1 - np.cos(half))
    mu = np.sin(np.radians(elevation))
    depth = (np.asarray(HAZY.rayleigh) * HAZY.rayleigh_height
             * np.exp(-height / HAZY.rayleigh_height)
             + HAZY.haze_most() * HAZY.haze_height
             * np.exp(-height / HAZY.haze_height)) / mu
    want = np.asarray(radiance.SUN_IRRADIANCE) / disc * np.exp(-depth)
    mean, se = channel_means(r)
    assert np.all(np.abs(mean / want - 1) < 4 * se / want + 1e-4), (
        mean / want, se / want)


@gpu
def test_radiance_is_in_the_suns_units(tracer):
    """The same samples under a sun twice as bright give twice the
    radiance, to rounding: the film holds the picture in the sun's units
    whatever their size."""
    state, view = blob_scene()
    tracer.upload_volume(blob(), brick=4)
    tracer.set_phase(scattering.liquid(), peak_share=0.5)
    sun = np.asarray(radiance.SUN_IRRADIANCE)
    one = tracer.render(state, view, spp=16, air=HAZY, sun_irradiance=sun,
                        seed=9)
    two = tracer.render(state, view, spp=16, air=HAZY,
                        sun_irradiance=2 * sun, seed=9)
    assert one.mean.max() > 1.0
    np.testing.assert_allclose(two.mean, 2 * one.mean, rtol=1e-6, atol=1e-9)


@gpu
def test_a_violated_majorant_is_counted_and_recorded(tracer):
    """Majorants set below the field must show: counted per pixel, and the
    first recorded with the point read, which lies in the brick named."""
    state, view = blob_scene()
    sigma = blob()
    tracer.upload_volume(sigma, brick=4)
    tracer.set_phase(scattering.liquid(), peak_share=0.5)
    m = np.ascontiguousarray(
        np.maximum(np.asarray(np.max(sigma)) * 0.25, 1e-6)
        * np.ones(tracer._brick_dims, np.float32))
    tracer.device.queue.write_buffer(tracer._majorant_buf, 0, m.tobytes())
    r = tracer.render(state, view, spp=4, air=Air.none(), seed=1)
    assert r.violations > 0
    v = r.violation
    assert v is not None and v["sigma"] > v["majorant"]
    brick = (BMAX - BMIN) / N * 4
    at = (np.array([v["x"], v["y"], v["z"]]) - BMIN) / brick
    stored = np.array([v["brick_x"], v["brick_y"], v["brick_z"]])
    assert np.all(np.abs(at - (stored + 0.5)) <= 0.5 + 1e-3), (at, stored)


def transport_source() -> str:
    """transport.wgsl after the files it reads (its sea reads the wave tile)."""
    from cloudyview.soar import shader
    return "\n".join((shader.SHADER_DIR / name).read_text() for name in (
        *shader.manifest()["core"], "ocean.wgsl", "transport.wgsl"))


@gpu
def test_fresnel_matches_its_formula():
    """transport.wgsl's mc_fresnel against the unpolarised Fresnel
    reflectance of a plane of water, from normal incidence to grazing."""
    import wgpu
    from cloudyview.soar import shader
    n = 1.34
    c = np.linspace(0.0, 1.0, 257).astype(np.float32)
    # The test's own bindings are clear of group 0's.
    code = shader.specialize(
        transport_source() + """
@group(0) @binding(20) var<storage, read> mc_phase: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&out)) {
        out[gid.x] = mc_fresnel(out[gid.x], 1.34);
    }
}
""", periodic=False, nested=False, field_bricks=False)
    d = soar_gpu_adapter().request_device_sync()
    module = d.create_shader_module(code=code)
    buf = d.create_buffer_with_data(
        data=c.tobytes(), usage=(wgpu.BufferUsage.STORAGE
                                 | wgpu.BufferUsage.COPY_SRC))
    pipe = d.create_compute_pipeline(layout="auto", compute={
        "module": module, "entry_point": "main"})
    # mc_phase is declared, since transport.wgsl reads it, and not used.
    group = d.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 21, "resource": {"buffer": buf, "offset": 0,
                                     "size": buf.size}}])
    enc = d.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, group)
    cp.dispatch_workgroups(-(-c.size // 64))
    cp.end()
    d.queue.submit([enc.finish()])
    got = np.frombuffer(d.queue.read_buffer(buf), np.float32)
    ci = c.astype(np.float64)
    ct = np.sqrt(1 - (1 - ci ** 2) / n ** 2)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((n * ci - ct) / (n * ci + ct)) ** 2
    np.testing.assert_allclose(got, 0.5 * (rs + rp), atol=2e-6)
    assert abs(got[-1] - ((n - 1) / (n + 1)) ** 2) < 1e-6
    assert got[0] == pytest.approx(1.0)


def sea_facets_quadrature(theta_o, alpha2, n=1.34):
    """Over the hemisphere above a level sea, the facets' reflectance times
    the cosine, as transport.wgsl's sea has it (Beckmann's slopes, Smith's
    shadowing in Walter et al.'s rational form, Fresnel), for light leaving
    toward theta_o: its integral, and of its z and x (toward's side)
    components. Midpoint rule in the polar angle and azimuth."""
    def visible(c):
        c = np.clip(c, 1e-4, 1.0)
        tangent = np.sqrt(1 - c * c) / c
        a = 1 / (np.sqrt(alpha2) * np.maximum(tangent, 1e-30))
        g = (3.535 * a + 2.181 * a * a) / (1 + 2.276 * a + 2.577 * a * a)
        return np.where((tangent <= 1e-6) | (a >= 1.6), 1.0, g)
    o = np.array([math.sin(theta_o), 0.0, math.cos(theta_o)])
    th = (np.arange(3000) + 0.5) * (math.pi / 2) / 3000
    ph = (np.arange(1440) + 0.5) * 2 * math.pi / 1440
    t, p = np.meshgrid(th, ph, indexing="ij")
    w = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    h = w + o
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    ci = np.clip(h @ o, 0, 1)
    ct = np.sqrt(np.maximum(1 - (1 - ci ** 2) / n ** 2, 0))
    fres = 0.5 * (((ci - n * ct) / (ci + n * ct)) ** 2
                  + ((n * ci - ct) / (n * ci + ct)) ** 2)
    c2 = np.maximum(h[..., 2] ** 2, 1e-8)
    d = np.exp(-(1 - c2) / (c2 * alpha2)) / (math.pi * alpha2 * c2 * c2)
    nz = max(o[2], 1e-3)
    f = fres * d * visible(nz) * visible(w[..., 2]) / (4 * nz * w[..., 2])
    f = np.where(w[..., 2] > 1e-4, f, 0.0)
    dw = np.sin(t) * (math.pi / 2 / 3000) * (2 * math.pi / 1440)
    fc = f * w[..., 2] * dw
    return fc.sum(), (fc * w[..., 2]).sum(), (fc * w[..., 0]).sum()


@gpu
@pytest.mark.parametrize("theta_deg, alpha2", [
    (0.0, 0.0286), (40.0, 0.0286), (75.0, 0.0286), (85.0, 0.0286),
    (88.0, 0.0286), (85.0, 0.0644)])
def test_the_seas_facets_are_drawn_by_their_reflectance(theta_deg, alpha2):
    """transport.wgsl's mc_sea_onward off the facets (the water's body
    black): over many draws its weights, and their z and x parts, are the
    facets' reflectance times the cosine integrated over the hemisphere
    (sea_facets_quadrature), from overhead to near grazing. Drawn among the
    facets the ray sees, the weight is near even from draw to draw."""
    import wgpu
    from cloudyview.soar import shader
    th = math.radians(theta_deg)
    count = 1 << 20
    code = shader.specialize(
        transport_source() + f"""
@group(0) @binding(20) var<storage, read> mc_phase: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x < arrayLength(&out)) {{
        var rng = mc_stream(gid.x, 7u, 11u);
        let toward = vec3<f32>({math.sin(th):.9f}, 0.0, {math.cos(th):.9f});
        let on = mc_sea_onward(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0),
                               toward, {alpha2}, vec3<f32>(1.0),
                               MC_SEA_REFLECT_SHARE, &rng);
        out[gid.x] = vec4<f32>(on.dir, on.thr.x);
    }}
}}
""", periodic=False, nested=False, field_bricks=False)
    d = soar_gpu_adapter().request_device_sync()
    buf = d.create_buffer(size=count * 16, usage=(wgpu.BufferUsage.STORAGE
                                                  | wgpu.BufferUsage.COPY_SRC))
    pipe = d.create_compute_pipeline(layout="auto", compute={
        "module": d.create_shader_module(code=code), "entry_point": "main"})
    group = d.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 21, "resource": {"buffer": buf, "offset": 0,
                                     "size": buf.size}}])
    enc = d.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, group)
    cp.dispatch_workgroups(count // 64)
    cp.end()
    d.queue.submit([enc.finish()])
    got = np.frombuffer(d.queue.read_buffer(buf), np.float32).reshape(-1, 4)
    got = got.astype(np.float64)
    w = np.where(np.any(got[:, :3] != 0, axis=1), got[:, 3], 0.0)
    assert np.all(np.isfinite(got)) and np.all(w >= 0)
    want = sea_facets_quadrature(th, alpha2)
    for k, x in enumerate((w, w * got[:, 2], w * got[:, 0])):
        se = x.std() / math.sqrt(count)
        assert abs(x.mean() - want[k]) < 4 * se + 2e-4 * abs(want[0]), \
            (k, x.mean(), want[k], se)
    # Off a facet (nine in ten draws; the body is black here) the weight
    # spreads little: Fresnel's reflectance times the way on's share of the
    # facets, over MC_SEA_REFLECT_SHARE.
    facet = w > 0
    assert facet.mean() > 0.85 * 0.9
    assert w[facet].std() / w[facet].mean() < 0.6


def wgsl_piece(source: str, name: str) -> str:
    """`fn name` or `const name` as it stands in a WGSL source."""
    import re
    if m := re.search(rf"^const {name}\b[^\n]*\n", source, re.M):
        return m.group(0)
    start = source.index(f"\nfn {name}(") + 1
    return source[start:source.index("\n}\n", start) + 3]


@gpu
def test_the_squares_carry_across_their_three_words():
    """pathtrace.wgsl's pt_add_square, by value: a carry out of the low word
    into the middle one, out of both into the top, a value that reaches
    the top word itself, values that are not numbers or past the guard,
    and many adds at once into one sum, held to the exact sum of each
    value's floor in units of 2^-30."""
    import wgpu
    from fractions import Fraction
    from cloudyview.soar import shader
    source = (shader.SHADER_DIR / "pathtrace.wgsl").read_text()
    code = "".join(wgsl_piece(source, n) for n in (
        "PT_SQUARE_UNITS", "PT_SQUARE_MOST", "pt_add_square")) + """
@group(0) @binding(0) var<storage, read_write> pt_film: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> slots: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&values)) {
        pt_add_square(3u * slots[gid.x], values[gid.x]);
    }
}
"""
    most = np.float32(1e12)
    rng = np.random.default_rng(7)
    # (words the sum starts at, low first; the values added to it)
    cases = [
        ((0xFFFFFFF0, 0, 0), [2.0 ** -25]),            # low into middle
        ((0xFFFFFFFF, 0xFFFFFFFF, 0), [2.0 ** -30]),   # both into the top
        ((0, 0, 0), [2.0 ** 34 + 2.0 ** 12]),          # the top word itself
        ((0, 0, 0), [5.75]),                           # low and middle
        ((0, 0, 0), [np.nan, -1.0, np.inf, 2e12, 1e12, 1e-12]),
        ((0, 0, 0), 10.0 ** rng.uniform(-6, 12, 65536)),
        ((0, 0, 0), np.full(65536, 3.75)),             # a carry nearly every add
    ]
    start = np.array([w for c in cases for w in c[0]], np.uint32)
    values = np.concatenate([np.asarray(v, np.float32) for _, v in cases])
    slots = np.concatenate([np.full(len(v), i, np.uint32)
                            for i, (_, v) in enumerate(cases)])
    d = soar_gpu_adapter().request_device_sync()
    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    film = d.create_buffer_with_data(data=start.tobytes(), usage=usage)
    vbuf = d.create_buffer_with_data(data=values.tobytes(), usage=usage)
    sbuf = d.create_buffer_with_data(data=slots.tobytes(), usage=usage)
    pipe = d.create_compute_pipeline(layout="auto", compute={
        "module": d.create_shader_module(code=code), "entry_point": "main"})
    group = d.create_bind_group(
        layout=pipe.get_bind_group_layout(0),
        entries=[{"binding": i, "resource": {"buffer": b, "offset": 0,
                                             "size": b.size}}
                 for i, b in enumerate((film, vbuf, sbuf))])
    enc = d.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, group)
    cp.dispatch_workgroups(-(-values.size // 64))
    cp.end()
    d.queue.submit([enc.finish()])
    got = np.frombuffer(d.queue.read_buffer(film), np.uint32).reshape(-1, 3)

    def units(v):
        """What one value adds, in units of 2^-30."""
        if not v >= 0:
            return 0
        return int(Fraction(float(min(v, most))) * 2 ** 30)
    for i, (first, vs) in enumerate(cases):
        want = sum(int(w) << (32 * k) for k, w in enumerate(first)) + sum(
            units(v) for v in np.asarray(vs, np.float32))
        have = sum(int(w) << (32 * k) for k, w in enumerate(got[i]))
        assert have == want, (i, hex(have), hex(want))
    # The cases reach every word: the carries happened.
    assert tuple(got[0]) == (0x10, 1, 0) and tuple(got[1]) == (0, 0, 1)
    assert tuple(got[2]) == (0, 1024, 1) and got[5][2] > 0


def water_fresnel(c, n=1.34):
    """Unpolarised Fresnel reflectance of water at incidence cosine c."""
    c = np.clip(c, 0.0, 1.0)
    ct = np.sqrt(np.maximum(1 - (1 - c * c) / n ** 2, 0.0))
    rs = ((c - n * ct) / (c + n * ct)) ** 2
    rp = ((n * c - ct) / (n * c + ct)) ** 2
    return 0.5 * (rs + rp)


def facets_visible(c, alpha2):
    """transport.wgsl's mc_facets_visible: Smith's G1 for Beckmann facets,
    in Walter et al. (2007)'s rational form."""
    c = np.clip(c, 1e-4, 1.0)
    tangent = np.sqrt(np.maximum(1 - c * c, 0.0)) / c
    a = 1.0 / (np.sqrt(alpha2) * np.maximum(tangent, 1e-12))
    g = (3.535 * a + 2.181 * a * a) / (1 + 2.276 * a + 2.577 * a * a)
    return np.where((tangent <= 1e-6) | (a >= 1.6), 1.0, g)


def sea_albedo(view_cos, alpha2, body):
    """What a flat sea of Beckmann facets reflects, toward a viewer at
    cosine view_cos to the vertical, of radiance 1 from every direction
    above it: its BRDF times the cosine, over the upper hemisphere, by the
    midpoint rule. `body` is the water's reflectance at normal incidence."""
    f0 = water_fresnel(1.0)
    o = np.array([np.sqrt(1 - view_cos ** 2), 0.0, view_cos])
    k = 3000
    theta = (np.arange(k) + 0.5) / k * 0.5 * np.pi
    phi = (np.arange(2 * k) + 0.5) / (2 * k) * 2 * np.pi
    cell = (0.5 * np.pi / k) * (np.pi / k)
    total = 0.0
    for chunk in np.array_split(np.arange(k), 30):
        t = theta[chunk, None]
        i = np.stack(np.broadcast_arrays(np.sin(t) * np.cos(phi),
                                         np.sin(t) * np.sin(phi),
                                         np.cos(t)), axis=-1)
        h = i + o
        h /= np.linalg.norm(h, axis=-1, keepdims=True)
        nh = h[..., 2]
        d = np.exp(-(1 - nh ** 2) / (nh ** 2 * alpha2)) / (
            np.pi * alpha2 * nh ** 4)
        f = (water_fresnel(h @ o) * d * facets_visible(view_cos, alpha2)
             * facets_visible(i[..., 2], alpha2) / (4 * view_cos))
        total += np.sum(f * np.sin(t)) * cell
    mu = (np.arange(100000) + 0.5) / 100000
    through = 2 * np.mean((1 - water_fresnel(mu)) * mu)
    return total + np.asarray(body) * (1 - water_fresnel(view_cos)) / (
        1 - f0) * through


@gpu
@pytest.mark.parametrize("wind", [3.0, 10.0])
def test_the_sea_reflects_what_its_brdf_says(tracer, wind):
    """A sea seen from far off, where the wave tile's footprint is the whole
    tile and its normal is vertical, under radiance 1 from every direction
    and no air: each pixel's mean is the sea's BRDF times the cosine over
    the hemisphere, its facets' and its body's, which tests the weights of
    both ways a path goes on from the sea."""
    from cloudyview.soar.pathtracer import COX_MUNK
    sigma, state = empty_scene()
    state = dataclasses.replace(state, ocean_enabled=True)
    tracer.upload_volume(sigma, brick=4)
    tracer.set_phase(scattering.liquid())
    elevation = -25.0
    view = ViewState(camera_position=[0.0, 0.0, 30000.0], azimuth=90.0,
                     elevation=elevation, fov=0.5, output_size=(4, 4),
                     render_size=(4, 4), sun_azimuth=0.0, sun_elevation=40.0)
    r = tracer.render(state, view, spp=65536, air=Air.none(), wind_speed=wind,
                      sun_irradiance=(0, 0, 0), escape_radiance=(1, 1, 1),
                      seed=2)
    assert r.complete and r.violations == 0
    alpha2 = COX_MUNK[0] + COX_MUNK[1] * wind
    want = sea_albedo(np.sin(np.radians(-elevation)), alpha2,
                      state.ocean_reflectance)
    mean, se = channel_means(r)
    assert np.all(np.abs(mean - want) < 4 * se + 2e-4 * want), (
        mean, want, se)


# Far from the field (the top of pathtrace.wgsl): cells of 1.3 m, which
# float32 positions thousands of kilometres out cannot tell apart.
FAR_CELL = 1.3
FAR_MIN = np.array([0.7, 0.3, 1000.0])


def hot_cells(n=32, seed=0):
    """A faint field with one cell in a thousand a hundred times denser:
    four bricks in five hold only the faint cells, so a read that strays
    from its brick into a dense cell is above that brick's majorant."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n, n, n)) < 1e-3, 2.0, 0.02).astype(np.float32)


def far_state(periodic):
    return SceneState(bmin=list(FAR_MIN), bmax=list(FAR_MIN + 32 * FAR_CELL),
                      periodic=periodic, ocean_enabled=False)


def far_view(position, azimuth, elevation, fov):
    return ViewState(camera_position=list(position), azimuth=azimuth,
                     elevation=elevation, fov=fov, output_size=(32, 32),
                     render_size=(32, 32), sun_azimuth=30.0,
                     sun_elevation=50.0)


@gpu
@pytest.mark.parametrize("case", ["tiled, camera far off",
                                  "tiled, entered far along the ray",
                                  "boxed, camera far off"])
def test_majorants_hold_far_from_the_field(case):
    """Rays that walk the field from far away, with no air to stop them,
    read no cell above its brick's majorant. Without the shader's guards
    (pt_aim's wrap, PT_FAR_ENTRY_M) each case gave from 150 to 550 such
    reads on 2026-12-16."""
    from cloudyview.soar.pathtracer import PathTracer
    periodic = case.startswith("tiled")
    top = FAR_MIN[2] + 32 * FAR_CELL
    if case == "tiled, camera far off":
        view = far_view((1e8 + 5.0, 7.0, top + 20.0), 70.0, -30.0, 40.0)
    elif case == "tiled, entered far along the ray":
        # 100 m above the field, looking down at 1e-5 radians: the ray
        # meets the field's top 1e7 m away.
        view = far_view((5.0, 7.0, top + 100.0), 70.0,
                        -np.degrees(1e-5), 1e-5)
    else:
        view = far_view((-1e7, FAR_MIN[1] + 20.0, FAR_MIN[2] + 20.0),
                        90.0, 0.0, np.degrees(2e-6))
    pt = PathTracer(periodic=periodic)
    pt.upload_volume(hot_cells(), brick=4)
    pt.set_phase(scattering.liquid(), peak_share=0.5)
    r = pt.render(far_state(periodic), view, spp=64, air=Air.none(),
                  sun_irradiance=(1.0, 1.0, 1.0), seed=4)
    assert r.path_tentatives.sum() > 5e5, "the rays should walk the field"
    assert r.violations == 0, r.violation


@gpu
@pytest.mark.parametrize("periodic", [False, True])
def test_the_majorants_are_numpys(periodic):
    """bricks.wgsl's grid, built from the texture, is brick_majorant's and
    empty_reach's, rounded up as the shader needs, to the bit: cloud in
    two corners of a field whose sides are not whole bricks (whole along x
    and y when tiled), so that bricks overhang, bricks are empty at every
    reach, and tiled, the reach wraps."""
    from cloudyview.soar.pathtracer import (PathTracer, brick_majorant,
                                            empty_reach)
    shape = (24, 20, 30) if periodic else (23, 19, 30)
    rng = np.random.default_rng(3)
    sigma = np.zeros(shape, np.float32)
    sigma[:3, :4, :5] = rng.uniform(0.01, 3.0, (3, 4, 5))
    sigma[-2:, 7:9, -4:] = rng.uniform(0.01, 3.0, (2, 2, 4))
    pt = PathTracer(periodic=periodic)
    pt.upload_volume(sigma, brick=2)
    half = sigma.astype(np.float16)
    m = brick_majorant(half, 2, periodic).astype(np.float32)
    empty = m == 0
    want = np.nextafter(m * np.float32(1.0 + 1e-5), np.float32(np.inf))
    want[empty] = -empty_reach(~empty, periodic=periodic)[empty].astype(
        np.float32)
    got = pt.majorants()
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    assert len(np.unique(got[empty])) > 4, "empty bricks at several reaches"
