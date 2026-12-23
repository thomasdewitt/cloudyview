"""Water on the camera's lens after it flies through cloud: the drops and what
they do (shader/lens/water.wgsl), and a picture seen through them
(shader/lens/view.wgsl). A recorded flight's frames are drawn through it
(trackframes.py); in the browser web/soar/renderer/lens.js does the same for
the flown ones.
"""

from __future__ import annotations

import math
import re

import numpy as np

from . import shader
from .uniforms import ViewState, pack_uniforms

AIR_FORMAT = "rgba32float"
LAYER_FORMAT = "rgba16float"
SOURCE = shader.lens_source()


def _const(name: str) -> str:
    return re.search(rf"^const {name}: [^=]+ = ([^;]+);", SOURCE, re.M)[1]


DROPS = int(_const("LENS_DROPS").rstrip("u"))
SMALL_SIZE = tuple(int(float(v)) for v in re.findall(
    r"[\d.]+", _const("LENS_SMALL").split("(")[1]))
SMALL_LEVELS = int(float(_const("LENS_SMALL_LAST"))) + 1
STEPS_PER_SECOND = 60                       # LENS_STEP
FRAME = shader.struct_layout(SOURCE, "LensFrame")
DROP_BYTES = 32                             # struct Drop
HEAD_BYTES = 16 + 2 * 4 * (DROPS // 32)     # struct LensHead
# How bright the sun is in a drop, in display values, and the night city's moon.
GLINT, GLINT_NIGHT = 2.0, 0.15


# The module's bindings.
BINDINGS = dict(lens=0, air=1, head=2, drops=3, after=4, meets=5, small=6, samp=7)


class LensClock:
    """Whole steps of the water in the frames' time (web/soar/renderer/lens.js)."""

    def __init__(self):
        self.left = 0.0                     # of a step

    def advance(self, dt: float) -> int:
        """How many steps to take `dt` seconds on; `left` is what is over."""
        if not (math.isfinite(dt) and dt >= 0.0):
            raise ValueError(f"dt must be finite and 0 or more; got {dt}.")
        due = self.left + dt * STEPS_PER_SECOND
        # A frame of two steps to within rounding is two steps.
        steps = math.floor(due + 1e-6)
        self.left = max(due - steps, 0.0)
        return steps

    @property
    def since(self) -> float:
        return self.left / STEPS_PER_SECOND


def pack_frame(u: np.ndarray, height: int, since: float,
               glint: float) -> np.ndarray:
    """struct LensFrame, for the view of the packed block `u`, drawn `height`
    pixels tall."""
    tan_half_fov, aspect = float(u[0, 3]), float(u[1, 3])
    forward, right, up, sun = (u[k, :3].astype(np.float64) for k in (1, 2, 3, 4))
    return FRAME.pack(
        aspect=aspect, focal=0.5 * aspect / tan_half_fov, down=float(up[2]),
        pixel=1.0 / height,
        sun=(float(right @ sun), -float(up @ sun), float(forward @ sun)),
        glint=glint, since=since)


class Lens:
    """A lens, dry to begin with, that flies through `field`
    (lightbake.FieldOnDevice), by day or over the city at `night`."""

    def __init__(self, field, *, night: bool = False):
        self.field = field
        self.wgpu, self.device = wgpu, d = field.wgpu, field.device
        self.glint = GLINT_NIGHT if night else GLINT
        self.clock = LensClock()
        stage, buffers = wgpu.ShaderStage, wgpu.BufferUsage

        def layout(visibility, **kinds):
            return d.create_bind_group_layout(entries=[
                {"binding": BINDINGS[name], "visibility": visibility, **kind}
                for name, kind in kinds.items()])
        uniform = {"buffer": {"type": "uniform"}}
        reads = {"buffer": {"type": "read-only-storage"}}
        writes = {"buffer": {"type": "storage"}}
        exact = {"texture": {"sample_type": "unfilterable-float",
                             "view_dimension": "2d"}}
        smooth = {"texture": {"sample_type": "float", "view_dimension": "2d"}}
        sampler = {"sampler": {"type": "filtering"}}
        self.step_layout = layout(
            stage.COMPUTE, lens=uniform, air=exact, head=writes, drops=reads,
            after=writes, meets=writes)
        self.small_layout = layout(stage.FRAGMENT, small=exact)
        self.smaller_layout = layout(stage.FRAGMENT, small=smooth, samp=sampler)
        self.drop_layout = layout(
            stage.VERTEX | stage.FRAGMENT, lens=uniform, air=exact, drops=reads,
            small=smooth, samp=sampler)

        module = d.create_shader_module(code=SOURCE)

        def pipeline_layout(*layouts):
            return d.create_pipeline_layout(bind_group_layouts=list(layouts))
        self.steps = [d.create_compute_pipeline(
            layout=pipeline_layout(self.step_layout),
            compute={"module": module, "entry_point": entry})
            for entry in ("cs_begin", "cs_meet", "cs_move")]

        def draws(module, vertex, fragment, fmt, *layouts, over=False):
            target = {"format": fmt}
            if over:
                add = {"src_factor": "one", "dst_factor": "one-minus-src-alpha",
                       "operation": "add"}
                target["blend"] = {"color": add, "alpha": add}
            return d.create_render_pipeline(
                layout=pipeline_layout(*layouts),
                vertex={"module": module, "entry_point": vertex},
                fragment={"module": module, "entry_point": fragment,
                          "targets": [target]},
                primitive={"topology": "triangle-strip" if over
                           else "triangle-list"})
        self.air_pipeline = draws(
            d.create_shader_module(code=shader.specialize(
                shader.assemble("lensair"), **field.switches())),
            "vs_main", "fs_lens_air", AIR_FORMAT, field.scene_layout)
        self.small_pipeline = draws(module, "vs_full", "fs_small",
                                    LAYER_FORMAT, self.small_layout)
        self.smaller_pipeline = draws(module, "vs_full", "fs_smaller",
                                      LAYER_FORMAT, self.smaller_layout)
        self.drop_pipeline = draws(module, "vs_drop", "fs_drop", LAYER_FORMAT,
                                   self.drop_layout, over=True)

        self.air = self._texture((1, 1), AIR_FORMAT)
        self.small = self._texture(SMALL_SIZE, LAYER_FORMAT, SMALL_LEVELS)
        self.sampler = d.create_sampler(mag_filter="linear", min_filter="linear",
                                        mipmap_filter="linear")
        self.frame = d.create_buffer(
            size=FRAME.nbytes, usage=buffers.UNIFORM | buffers.COPY_DST)

        def storage(size):                   # zeros: no drop, no step
            return d.create_buffer(size=size, usage=buffers.STORAGE
                                   | buffers.COPY_SRC | buffers.COPY_DST)
        self.head, self.meets = storage(HEAD_BYTES), storage(4 * DROPS)
        # The drops, and the drops a step later: two, in turn.
        self.drops = [storage(DROP_BYTES * DROPS) for _ in range(2)]

    def _texture(self, size, fmt, levels=1):
        usage = self.wgpu.TextureUsage
        return self.device.create_texture(
            size=(*size, 1), dimension="2d", format=fmt, mip_level_count=levels,
            usage=(usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING
                   | usage.COPY_SRC | usage.COPY_DST))

    def _group(self, layout, **resources):
        return self.device.create_bind_group(layout=layout, entries=[
            {"binding": BINDINGS[name],
             "resource": {"buffer": r} if hasattr(r, "map_state") else r}
            for name, r in resources.items()])

    @staticmethod
    def _draw(enc, view, pipeline, group, vertices=3, instances=1) -> None:
        rp = enc.begin_render_pass(color_attachments=[{
            "view": view, "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 0.0)}])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(vertices, instances)
        rp.end()

    def state(self) -> np.ndarray:
        """The drops there are, (n, 8): struct Drop's members in order."""
        words = np.frombuffer(self.device.queue.read_buffer(self.drops[0]),
                              np.float32).reshape(DROPS, 8)
        return words[words[:, 2] > 0.0]

    def through(self, picture: np.ndarray, view: ViewState,
                dt: float) -> np.ndarray:
        """`picture`, (height, width, 3) display values, as `view` sees it
        through the lens `dt` seconds after the last one."""
        steps = self.clock.advance(dt)
        f, d = self.field, self.device
        h, w = picture.shape[:2]
        u = pack_uniforms(f.scene_state(), view, field=f.store.shape)
        d.queue.write_buffer(f.uniform_buf, 0, u.tobytes())
        d.queue.write_buffer(self.frame, 0, pack_frame(
            u, h, self.clock.since, self.glint).tobytes())
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :3] = picture
        source = self._texture((w, h), AIR_FORMAT)
        layer = self._texture((w, h), LAYER_FORMAT)
        d.queue.write_texture(
            {"texture": source}, rgba,
            {"bytes_per_row": 16 * w, "rows_per_image": h}, (w, h, 1))

        enc = d.create_command_encoder()
        self._draw(enc, self.air.create_view(), self.air_pipeline,
                   f.scene_group())
        air = self.air.create_view()
        for _ in range(steps):
            before, after = self.drops
            group = self._group(self.step_layout, lens=self.frame, air=air,
                                head=self.head, drops=before, after=after,
                                meets=self.meets)
            cp = enc.begin_compute_pass()
            for pipeline, jobs in zip(self.steps, (1, DROPS // 64, DROPS // 64)):
                cp.set_pipeline(pipeline)
                cp.set_bind_group(0, group)
                cp.dispatch_workgroups(jobs)
            cp.end()
            self.drops = [after, before]
        levels = [self.small.create_view(base_mip_level=k, mip_level_count=1)
                  for k in range(SMALL_LEVELS)]
        self._draw(enc, levels[0], self.small_pipeline,
                   self._group(self.small_layout, small=source.create_view()))
        for above, level in zip(levels, levels[1:]):
            self._draw(enc, level, self.smaller_pipeline,
                       self._group(self.smaller_layout, small=above,
                                   samp=self.sampler))
        self._draw(enc, layer.create_view(), self.drop_pipeline,
                   self._group(self.drop_layout, lens=self.frame, air=air,
                               drops=self.drops[0],
                               small=self.small.create_view(),
                               samp=self.sampler), 4, DROPS)
        d.queue.submit([enc.finish()])
        # The drops over the picture. Where there is none it is untouched.
        water = f.read_texture(layer, np.float16, 4)[0].astype(np.float64)
        source.destroy()
        layer.destroy()
        return picture * (1.0 - water[..., 3:]) + water[..., :3]
