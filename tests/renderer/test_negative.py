"""A picture made from a render's light (web/soar/negative.wgsl) is image.py's,
on the GPU: from the light itself, as behold gives it, and from the light held
through the tone curve, as glimpse and witness average theirs.

Skips without a real GPU adapter.
"""

import re

import numpy as np
import pytest

from cloudyview import image
from cloudyview.soar.shader import SHADER_DIR
from tests.conftest import REPO, soar_gpu_adapter

SOAR = REPO / "web" / "soar"

LOOKS = [
    dict(exposure=4.0, gamma=1.66, white_point=30.0, contrast=1.0),
    dict(exposure=1.3, gamma=2.2, white_point=6.0, contrast=1.4),
    dict(exposure=7.0, gamma=1.66, white_point=15.0, contrast=0.6),
    dict(exposure=0.5, gamma=1.0, white_point=40.0, contrast=1.0)]
HEIGHT, WIDTH = 60, 64


# The renderer's part: the light through the curve it is held in, unclamped.
_HOLD = """
@fragment
fn fs_hold(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    u = developing.held;
    let light = textureLoad(held, vec2<i32>(at.xy), 0).rgb;
    return vec4<f32>(tone_map(light, u.exposure, u.gamma), 1.0);
}
"""


def _source():
    dither = re.search(r"export const DITHER_WGSL = `(.*?)`;",
                       (SOAR / "renderer" / "present.js").read_text(), re.S)
    return "\n".join([dither[1], (SHADER_DIR / "tonemap.wgsl").read_text(),
                      (SOAR / "negative.wgsl").read_text(), _HOLD])


def _held_white_point():
    return float(re.search(r"HELD_WHITE_POINT = ([\d.]+);",
                           (SOAR / "constants.js").read_text())[1])


@pytest.fixture(scope="module")
def develop():
    """develop(light, look, held=None): the picture of `light`, in levels of 255,
    from the light itself or held through the curve `held`."""
    adapter = soar_gpu_adapter()
    if adapter is None:
        pytest.skip("No GPU adapter available (a software rasterizer does not count).")
    import wgpu
    device = adapter.request_device_sync()
    module = device.create_shader_module(code=_source())
    layout = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {}},
        {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
         "texture": {"sample_type": "unfilterable-float"}}])
    size = (WIDTH, HEIGHT, 1)
    usage = wgpu.TextureUsage

    def draw(entry_point, source, format, uniforms):
        pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
            vertex={"module": module, "entry_point": "vs_main"},
            fragment={"module": module, "entry_point": entry_point,
                      "targets": [{"format": format}]})
        target = device.create_texture(size=size, format=format, usage=(
            usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING | usage.COPY_SRC))
        encoder = device.create_command_encoder()
        render = encoder.begin_render_pass(color_attachments=[
            {"view": target.create_view(), "load_op": "clear", "store_op": "store"}])
        render.set_pipeline(pipeline)
        render.set_bind_group(0, device.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": {"buffer": uniforms, "offset": 0, "size": 48}},
            {"binding": 1, "resource": source.create_view()}]))
        render.draw(3)
        render.end()
        device.queue.submit([encoder.finish()])
        return target

    def go(light, look, held=None):
        numbers = [[c["exposure"], c["gamma"], c["white_point"], c["contrast"]]
                   for c in (held or look, look)]
        uniforms = device.create_buffer_with_data(
            data=np.array([*numbers[0], *numbers[1], float(held is None), 0, 0, 0],
                          np.float32).tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        rgba = np.ones((HEIGHT, WIDTH, 4), np.float32)
        rgba[..., :3] = light
        source = device.create_texture(size=size, format="rgba32float", usage=(
            usage.TEXTURE_BINDING | usage.COPY_DST))
        device.queue.write_texture({"texture": source}, rgba.tobytes(),
                                   {"bytes_per_row": rgba.strides[0]}, size)
        if held:
            source = draw("fs_hold", source, "rgba16float", uniforms)
        target = draw("fs_develop", source, "rgba32float", uniforms)
        got = np.frombuffer(device.queue.read_texture(
            {"texture": target}, {"bytes_per_row": WIDTH * 16}, size), np.float32)
        return got.reshape(HEIGHT, WIDTH, 4)[..., :3] * 255
    return go


@pytest.fixture(scope="module")
def light():
    """In units of a sunlit white wall's: deep shade to a glint, some black."""
    rng = np.random.default_rng(2)
    level = np.exp(rng.uniform(np.log(1e-4), np.log(12.0), (HEIGHT, WIDTH, 1)))
    rgb = level * np.exp(rng.uniform(-0.8, 0.8, (HEIGHT, WIDTH, 3)))
    rgb[0] = 0.0
    return rgb


def _close(got, want, most=1.5, bias=0.05):
    """Within the dither, which is up to a level either way and none on the
    average."""
    off = got - 255 * want
    inside = (want > 0.01) & (want < 0.99)
    assert np.max(np.abs(off)) < most
    assert abs(np.mean(off[inside])) < bias


@pytest.mark.parametrize("look", LOOKS)
def test_from_the_light_itself(develop, light, look):
    _close(develop(light, look), image.tone_map(light, **look))


@pytest.mark.parametrize("look", LOOKS)
@pytest.mark.parametrize("exposure", [0.5, 4.0])
def test_from_the_light_held_through_the_curve(develop, light, exposure, look):
    held = dict(exposure=exposure, gamma=1.66, white_point=_held_white_point(),
                contrast=1.0)
    # And what half floats, cut and not rounded, lose of light far up the curve.
    _close(develop(light, look, held), image.tone_map(light, **look), 3.0, 0.25)


def test_the_two_held_white_points_are_one():
    wgsl = re.search(r"const HELD_WHITE_POINT: f32 = ([\d.]+);",
                     (SHADER_DIR / "tonemap.wgsl").read_text())[1]
    assert _held_white_point() == float(wgsl)
