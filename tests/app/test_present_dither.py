"""The browser's dither (web/soar/renderer/present.js, DITHER_WGSL), run on
the GPU: that its noise is the noise it is meant to be.

It is drawn from one hash a pixel, six fields of ten bits. A field too many
or a shift too few would leave two channels sharing bits, which shows as
tinted grain and in no error.
"""
import re

import numpy as np
import pytest

from tests.conftest import REPO, soar_gpu_adapter

PRESENT_JS = REPO / "web" / "soar" / "renderer" / "present.js"
W, H = 512, 512

pytestmark = pytest.mark.skipif(soar_gpu_adapter() is None,
                                reason="needs a real GPU adapter")


@pytest.fixture(scope="module")
def dithered():
    """What dither_present adds to a grey, in 8-bit levels: (H, W, 3) at each
    of four greys, 0 and 1 the first and last."""
    import wgpu
    device = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()
    wgsl = re.search(r"const DITHER_WGSL = `(.*?)`;", PRESENT_JS.read_text(),
                     re.S).group(1)
    greys = (0.0, 0.25, 0.7, 1.0)
    code = wgsl + f"""
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> greys: vec4<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x + gid.y * {W * 64}u;
    let grey = greys[i / {W * H}u];
    let at = vec2<f32>(f32(i % {W}u), f32((i / {W}u) % {H}u));
    out[i] = vec4<f32>((dither_present(vec3<f32>(grey), at)
                        - vec3<f32>(grey)) * 255.0, 0.0);
}}
"""
    pipeline = device.create_compute_pipeline(layout="auto", compute={
        "module": device.create_shader_module(code=code),
        "entry_point": "main"})
    size = 4 * W * H * 16
    out = device.create_buffer(size=size, usage=(wgpu.BufferUsage.STORAGE
                                                 | wgpu.BufferUsage.COPY_SRC))
    given = device.create_buffer_with_data(
        data=np.asarray(greys, np.float32).tobytes(),
        usage=wgpu.BufferUsage.UNIFORM)
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": out}},
                 {"binding": 1, "resource": {"buffer": given}}])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipeline)
    cp.set_bind_group(0, group)
    cp.dispatch_workgroups(W, 4 * H // 64, 1)
    cp.end()
    device.queue.submit([enc.finish()])
    got = np.frombuffer(device.queue.read_buffer(out), np.float32)
    return got.reshape(4, H, W, 4)[..., :3].astype(float)


def test_the_rails_are_left_alone(dithered):
    assert not dithered[0].any() and not dithered[3].any()


@pytest.mark.parametrize("grey", [1, 2])
def test_the_noise_is_a_triangle_with_no_mean(dithered, grey):
    noise = dithered[grey]
    # One sigma of the mean of W x H draws of variance 1/6.
    sigma = np.sqrt(1 / 6 / (W * H))
    assert np.abs(noise.mean((0, 1))).max() < 4 * sigma
    assert noise.var((0, 1)) == pytest.approx([1 / 6] * 3, rel=0.01)
    assert 0.98 < np.abs(noise).max() < 1.0 + 1e-3


def test_channels_and_neighbours_do_not_share_their_noise(dithered):
    noise = dithered[1]
    flat = noise.reshape(-1, 3)
    between = np.corrcoef(flat.T) - np.eye(3)
    assert np.abs(between).max() < 0.01
    lags = [(dy, dx) for dy in range(9) for dx in range(9) if dy or dx]
    for dy, dx in lags:
        a, b = noise[:H - dy, :W - dx], noise[dy:, dx:]
        lag = np.einsum("yxi,yxj->ij", a, b) / a[..., 0].size * 6
        assert np.abs(lag).max() < 0.02, (dy, dx, lag)
