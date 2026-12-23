"""Water on the camera's lens after it flies through cloud: the state of the
lens, a step of it a frame (shader/lenswater.wgsl), and a picture seen through
it (shader/lens.wgsl). A recorded flight's frames are drawn through it
(trackframes.py); the browser's present pass draws the flown ones.
"""

from __future__ import annotations

import math

import numpy as np

from . import shader
from .uniforms import SLOT_LENS_DT, ViewState, pack_uniforms

STATE_FORMAT = "rgba32float"

# The picture through the lens. The browser's present pass includes the same
# lens.wgsl; this is that pass without its dither (image.quantize_uint8
# dithers when a picture is saved).
_PICTURE_SHADER = """
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lens_state_tex: texture_2d<f32>;
fn lens_src(uv: vec2<f32>) -> vec3<f32> { return lens_bilinear(src_tex, uv); }
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let rgb = textureLoad(src_tex, vec2<i32>(frag_pos.xy), 0).rgb;
    let st = textureLoad(lens_state_tex, vec2<i32>(0, 0), 0);
    return vec4<f32>(lens_apply(rgb, frag_pos.xy / dims, dims.x / dims.y,
                                vec2<f32>(1.0) / dims, st), 1.0);
}
"""


class Lens:
    """A lens, dry to begin with, that flies through `field`
    (lightbake.FieldOnDevice)."""

    def __init__(self, field):
        self.field = field
        self.wgpu, self.device = wgpu, d = field.wgpu, field.device
        unfilterable = {"sample_type": "unfilterable-float",
                        "view_dimension": "2d"}

        def reads(*bindings):
            return d.create_bind_group_layout(entries=[
                {"binding": b, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": unfilterable} for b in bindings])

        def pipeline(code, entry, *layouts):
            module = d.create_shader_module(code=code)
            return d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=layouts),
                vertex={"module": module, "entry_point": "vs_main"},
                fragment={"module": module, "entry_point": entry,
                          "targets": [{"format": STATE_FORMAT}]},
                primitive={"topology": "triangle-list"})
        self.before, self.seen = reads(1), reads(0, 1)
        self.state_pipeline = pipeline(
            shader.specialize(shader.assemble("lensstate"),
                              **field.switches()),
            "fs_lens_state", field.scene_layout, self.before)
        self.picture_pipeline = pipeline(
            (shader.SHADER_DIR / "lens.wgsl").read_text() + _PICTURE_SHADER,
            "fs_main", self.seen)
        # The state is a texel, and the step reads the last one's: two, in
        # turn. Textures begin as zeros, which is dry.
        self.states = [self._texture((1, 1)) for _ in range(2)]

    def _texture(self, size):
        usage = self.wgpu.TextureUsage
        return self.device.create_texture(
            size=(*size, 1), dimension="2d", format=STATE_FORMAT,
            usage=(usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING
                   | usage.COPY_SRC | usage.COPY_DST))

    def _draw(self, enc, target, pipeline, *groups) -> None:
        rp = enc.begin_render_pass(color_attachments=[{
            "view": target.create_view(), "load_op": "clear",
            "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 0.0)}])
        rp.set_pipeline(pipeline)
        for k, group in enumerate(groups):
            rp.set_bind_group(k, group)
        rp.draw(3)
        rp.end()

    def state(self) -> np.ndarray:
        """The state's texel: wetness, the level it heads for, 0, 0."""
        return self.field.read_texture(self.states[0], np.float32, 4)[0, 0, 0]

    def through(self, picture: np.ndarray, view: ViewState,
                dt: float) -> np.ndarray:
        """`picture`, (height, width, 3) display values, as `view` sees it
        through the lens `dt` seconds after the last one."""
        if not (math.isfinite(dt) and dt >= 0.0):
            raise ValueError(f"dt must be finite and 0 or more; got {dt}.")
        f, d = self.field, self.device
        h, w = picture.shape[:2]
        u = pack_uniforms(f.scene_state(), view, field=f.store.shape)
        u[SLOT_LENS_DT] = dt
        d.queue.write_buffer(f.uniform_buf, 0, u.tobytes())
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :3] = picture
        source, out = self._texture((w, h)), self._texture((w, h))
        d.queue.write_texture(
            {"texture": source}, rgba,
            {"bytes_per_row": 16 * w, "rows_per_image": h}, (w, h, 1))
        before, after = self.states

        def group(layout, textures):
            return d.create_bind_group(layout=layout, entries=[
                {"binding": b, "resource": t.create_view()}
                for b, t in textures.items()])
        enc = d.create_command_encoder()
        self._draw(enc, after, self.state_pipeline, f.scene_group(),
                   group(self.before, {1: before}))
        self._draw(enc, out, self.picture_pipeline,
                   group(self.seen, {0: source, 1: after}))
        d.queue.submit([enc.finish()])
        self.states = [after, before]
        seen = f.read_texture(out, np.float32, 4)[0].astype(np.float64)
        source.destroy()
        out.destroy()
        return seen[..., :3]
