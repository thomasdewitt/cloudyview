"""The night city under a cloud field, drawn on the GPU.

    field = FieldOnDevice(sigma, bmin=..., bmax=..., periodic=...)
    march = LightMarcher(...)          # of the night's light (QuickLight)
    picture = NightCity(field).render(march, view, frames=32)

Each picture is the mean of `frames` samples a pixel, each through the camera's
tone curve first, as the app's are: a city is all lights far smaller than a
pixel, and the mean of their light alone would be white with them. A sample is the city's
passes (passgraph.py), which find what stands under each pixel's ray and
light it; the march through the clouds before it, witness's own; and the
picture of the two (shader/city/cloudlayer.wgsl). The browser app runs the
same shader files, so a picture made here is the picture soar shows.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Optional

import numpy as np

from . import shader
from .blocktable import BlockTable
from .lightbake import FieldOnDevice
from .lightmarch import LightMarcher
from .passgraph import PassGraph
from .surfaces import surface_meta
from .uniforms import ViewState, pack_uniforms

# How long one submitted band of a pass should take (s), and how many pixels
# the first band of a frame covers, before anything is known of the scene's
# cost. macOS's GPU watchdog kills a command buffer that runs too long.
SUBMIT_BUDGET_S = 0.25
INITIAL_BAND_PIXELS = 65536

# One sample of the picture.
SAMPLE_FORMAT = "rgba16float"
# The running mean. It is a feedback loop: this pass's output is the next
# pass's input, so its round-off accumulates, and in half precision the mean
# drifts darker with the number of passes.
ACCUM_FORMAT = "rgba32float"
# The clouds' layer (city/cloudlayer.wgsl).
CLOUD_LAYER_FORMAT = "rgba32uint"

_FULL_PICTURE = """
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
"""

# Folds one sample into the running mean.
_ACCUM_SHADER = _FULL_PICTURE + """
@group(0) @binding(0) var<uniform> weights: vec4<f32>;
@group(0) @binding(1) var sample_tex: texture_2d<f32>;
@group(0) @binding(2) var mean_tex: texture_2d<f32>;
@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(frag_pos.xy);
    let one = textureLoad(sample_tex, xy, 0).rgb;
    if (weights.x <= 0.0) { return vec4<f32>(one, 1.0); }
    return vec4<f32>(textureLoad(mean_tex, xy, 0).rgb * weights.x
                     + one * weights.y, 1.0);
}
"""


class NightCity:
    """The city's pipelines and tables for one field, and the targets of the
    last size drawn. `source` is the city's own shader text, for a test that
    changes it."""

    def __init__(self, field: FieldOnDevice, source: Optional[str] = None):
        self.field = field
        self.wgpu, self.device = wgpu, d = field.wgpu, field.device
        vis = wgpu.ShaderStage.FRAGMENT
        self.meta = surface_meta("city")
        self.table = BlockTable(d, wgpu, int(self.meta["n"]))
        self.graph = PassGraph(d, wgpu, field.scene_layout, self.table.layout)
        module = d.create_shader_module(code=shader.specialize(
            source or shader.assemble("city"), city=True, **field.switches()))
        self.city_pipelines = {
            key: self._pipeline(module, p["entry"], p["formats"], p["layout"],
                                p["depth_stencil"])
            for key, p in self.graph.pipeline_specs.items()}
        self._city_module = module

        unfilterable = {"sample_type": "unfilterable-float",
                        "view_dimension": "2d"}
        uint = {"sample_type": "uint", "view_dimension": "2d"}

        def reads(**textures):
            return d.create_bind_group_layout(entries=[
                {"binding": int(b[1:]), "visibility": vis, "texture": kind}
                for b, kind in textures.items()])
        # Group 1 of the march, which reads how far the city is, and of the
        # picture, which reads the city, its steam and the clouds.
        self.march_reads = reads(_0=unfilterable)
        self.over_reads = reads(_0=unfilterable, _2=uint, _7=uint)
        self.march_layout = None        # LightMarcher.drawn_layout, and by
        self.march_pipelines = {}       # `linear` what is compiled with it

        self.accum_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis, "texture": unfilterable},
            {"binding": 2, "visibility": vis, "texture": unfilterable}])
        self.accum_pipeline = self._pipeline(
            d.create_shader_module(code=_ACCUM_SHADER), "fs_main",
            (ACCUM_FORMAT,),
            d.create_pipeline_layout(bind_group_layouts=[self.accum_layout]))
        self.accum_buf = d.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.targets = None
        self.band_rows = {}         # by pass and size: rows a band may have

    def _pipeline(self, module, entry, formats, layout, depth_stencil=None):
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": module, "entry_point": "vs_main"},
            fragment={"module": module, "entry_point": entry,
                      "targets": [{"format": f} for f in formats]},
            primitive={"topology": "triangle-list"},
            depth_stencil=depth_stencil)

    def _march_pipelines(self, march: LightMarcher, linear: bool):
        """The march's pipeline and the picture's, of the display's values or
        `linear` radiance."""
        if linear not in self.march_pipelines:
            f, d = self.field, self.device
            if self.march_layout is None:
                self.march_layout = march.drawn_layout()
            module = d.create_shader_module(code=shader.specialize(
                shader.assemble("citymarch"), city=True, tone_map=not linear,
                **f.switches()))
            self.march_pipelines[linear] = tuple(
                self._pipeline(module, entry, (fmt,),
                               d.create_pipeline_layout(
                                   bind_group_layouts=[f.scene_layout, *reads]))
                for entry, fmt, reads in (
                    ("fs_clouds", CLOUD_LAYER_FORMAT,
                     (self.march_reads, self.march_layout)),
                    ("fs_over_clouds", SAMPLE_FORMAT, (self.over_reads,))))
        return self.march_pipelines[linear]

    def _target(self, size, fmt):
        usage = self.wgpu.TextureUsage
        return self.device.create_texture(
            size=(*size, 1), dimension="2d", format=fmt,
            usage=(usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING
                   | usage.COPY_SRC))

    def _targets(self, size, stride: int) -> dict:
        """The textures of pictures of `size` with a marched ray every
        `stride` pixels, and the groups that read them."""
        if self.targets is None or self.targets["for"] != (size, stride):
            d = self.device
            graph = self.graph.make_targets(size)
            clouds_size = tuple(-(-n // stride) for n in size)
            clouds = self._target(clouds_size, CLOUD_LAYER_FORMAT)
            views = {0: graph["surface"].create_view(),
                     2: graph["veil"].create_view(), 7: clouds.create_view()}

            def group(layout, *bindings):
                return d.create_bind_group(layout=layout, entries=[
                    {"binding": b, "resource": views[b]} for b in bindings])
            self.targets = {
                "for": (size, stride), "graph": graph,
                "graph_groups": self.graph.bind(graph),
                "clouds": clouds, "clouds_size": clouds_size,
                "march_group": group(self.march_reads, 0),
                "over_group": group(self.over_reads, 0, 2, 7),
                "sample": self._target(size, SAMPLE_FORMAT),
                "mean": [self._target(size, ACCUM_FORMAT) for _ in range(2)]}
        return self.targets

    def scene_group(self, march: Optional[LightMarcher] = None):
        """Group 0 over the city, its block table being made with the first."""
        f = self.field
        group = f.scene_group(light_tau=march and march.tau_tex, surface="city")
        if not self.table.filled:
            self.table.fill(self._city_module, f.tiles["city"].create_view(),
                            float(self.meta["cell_m"]))
        return group

    def _in_bands(self, name: str, size, budget_s: float, encode) -> None:
        """Draw a picture of `size` in horizontal bands, one command buffer a
        band, waiting for each. `encode(encoder, rows)` encodes the `rows` (y,
        count) of it, clearing its targets with the first band. The height of
        a band aims at `budget_s` from the last one's cost and is kept by
        `name`, so cheap frames settle to one band."""
        w, h = size
        band = self.band_rows.get(
            (name, size), max(1, min(h, INITIAL_BAND_PIXELS // max(w, 1))))
        y = 0
        while y < h:
            rows = min(band, h - y)
            enc = self.device.create_command_encoder()
            encode(enc, (y, rows))
            t0 = time.perf_counter()
            self.device.queue.submit([enc.finish()])
            # wgpu-py 0.32's on_submitted_work_done_sync is broken (its C
            # callback is declared with the wrong arity); a blocking device
            # poll is what its map_sync waits on.
            self.device._poll_wait()
            took = time.perf_counter() - t0
            y += rows
            # Never more than doubling: a band of cheap sky says little of
            # the cloud below it.
            band = int(max(1, min(2 * band, h,
                                  budget_s * rows / max(took, 1e-4))))
        self.band_rows[(name, size)] = band

    def render(self, march: LightMarcher, view: ViewState, *, frames: int,
               surface_offset, step_voxels: float = 1.0,
               near_voxels: float = 0.0, close_at: float = 3e-3,
               linear: bool = False,
               budget_s: float = SUBMIT_BUDGET_S) -> np.ndarray:
        """What `view` sees: (height, width, 3) display values in [0, 1] by its
        exposure and tone curve, or with `linear` radiance, float64, the
        mean of `frames` samples a pixel. `march` is of the night's light
        (held.Held.night_march) with the view's moon, `surface_offset` where
        the city's tile sits (SceneState.surface_offset_m), and the rest the
        march's, as LightMarcher.render takes them.

        The first sample is through the middle of each pixel and every later
        one is jittered within it, as in the browser. Each pass is drawn in
        bands that aim at `budget_s` a command buffer, so that a slow picture
        finishes at all: a driver ends one that runs too long, and its pixels
        come back as whatever was in memory. The picture is the same however
        it is banded. Raises if any pixel is not finite, which the shader
        cannot make: it is always a picture the GPU did not finish.
        """
        if frames < 1:
            raise ValueError(f"frames must be >= 1; got {frames}.")
        if not budget_s > 0.0:
            raise ValueError(f"budget_s must be > 0; got {budget_s}.")
        if march.field is not self.field:
            raise ValueError("the march is of another field")
        light = march.light
        if (abs(view.sun_azimuth - light.sun_azimuth) > 1e-6
                or abs(view.sun_elevation - light.sun_elevation) > 1e-6):
            raise ValueError("the view's moon is not the light's")
        f, d = self.field, self.device
        size = w, h = tuple(int(n) for n in view.render_size)
        t = self._targets(size, view.cloud_stride)
        clouds_pipeline, over_pipeline = self._march_pipelines(march, linear)
        scene = self.scene_group(march)
        lit = d.create_bind_group(layout=self.march_layout,
                                  entries=march.march_entries())
        d.queue.write_buffer(march.params_buf, 0, march._params(
            size, sub=1, step_voxels=step_voxels, near_voxels=near_voxels,
            close_at=close_at, seed=0, sun_disc=False).tobytes())
        d.queue.write_buffer(march.capped_buf, 0, bytes(16))
        state = f.scene_state(surface_offset, surface="city")

        def draw(name, texture, texture_size, pipeline, group):
            target = texture.create_view()

            def encode(enc, rows):
                y, count = rows
                rp = enc.begin_render_pass(color_attachments=[{
                    "view": target, "load_op": "clear" if y == 0 else "load",
                    "store_op": "store",
                    "clear_value": (0.0, 0.0, 0.0, 1.0)}])
                rp.set_pipeline(pipeline)
                rp.set_bind_group(0, scene)
                rp.set_bind_group(1, group)
                rp.set_bind_group(2, lit)
                rp.set_scissor_rect(0, y, texture_size[0], count)
                rp.draw(3)
                rp.end()
            self._in_bands(name, texture_size, budget_s, encode)

        for i in range(frames):
            u = pack_uniforms(state, dataclasses.replace(
                view, frame_index=view.frame_index + i, subpixel=i > 0,
                jitter_scale=1.0), field=f.store.shape, tone_mapped=not linear)
            d.queue.write_buffer(f.uniform_buf, 0, u.tobytes())
            self._in_bands("city", size, budget_s,
                           lambda enc, rows: self.graph.encode(
                               enc, scene, self.table.group,
                               self.city_pipelines, t["graph"],
                               t["graph_groups"], size, rows))
            draw("clouds", t["clouds"], t["clouds_size"], clouds_pipeline,
                 t["march_group"])
            draw("picture", t["sample"], size, over_pipeline, t["over_group"])
            self._fold(t, i)
        march._check_capped("the clouds over the city")
        return self._read(t["mean"][(frames - 1) % 2], size)

    def _fold(self, t: dict, i: int) -> None:
        """Sample `i` into the mean, which is then in t["mean"][i % 2]."""
        d = self.device
        d.queue.write_buffer(self.accum_buf, 0, np.array(
            [i / (i + 1.0), 1.0 / (i + 1.0), 0.0, 0.0], np.float32).tobytes())
        group = d.create_bind_group(layout=self.accum_layout, entries=[
            {"binding": 0, "resource": {"buffer": self.accum_buf,
                                        "offset": 0, "size": 16}},
            {"binding": 1, "resource": t["sample"].create_view()},
            {"binding": 2, "resource": t["mean"][1 - i % 2].create_view()}])
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": t["mean"][i % 2].create_view(), "load_op": "clear",
            "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)}])
        rp.set_pipeline(self.accum_pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3)
        rp.end()
        d.queue.submit([enc.finish()])

    def _read(self, texture, size) -> np.ndarray:
        w, h = size
        picture = self.field.read_texture(texture, np.float32, 4)
        picture = picture[0].astype(np.float64)[..., :3]     # (h, w, 3)
        bad = ~np.isfinite(picture).all(axis=-1)
        if bad.any():
            rows = np.flatnonzero(bad.any(axis=1))
            raise RuntimeError(
                f"{int(bad.sum())} of {w * h} pixels came back non-finite "
                f"(rows {rows.min()}-{rows.max()}). The shader cannot make "
                "one, so the GPU did not finish this picture. Lower budget_s, "
                "or the resolution.")
        return picture
