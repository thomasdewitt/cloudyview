"""The majorant grid of the Monte Carlo programs, built on the GPU from the
field's texture (shader/bricks.wgsl says what it holds).

pathtracer.brick_majorant and pathtracer.empty_reach say the same in numpy;
the tests hold this to them. web/soar/bricks.js is the browser's twin.
"""

import math

import numpy as np

from . import shader

WORKGROUP = 64
# The most bricks one dispatch covers: 32768 workgroups of 64, under the
# 65535 a dimension may have.
ROW = 1 << 21
REACH_CAP = 32             # bricks.wgsl's BR_REACH_CAP
# The boxes the hop codes past 0 stand for, in bricks: width and height
# (bricks.wgsl's head).
HOP_BOXES = tuple((1 << k + r, 1 << k) for k in range(5) for r in range(3))
# The most reads of the field, or of the grid, in one submit. A driver gives
# a job some 2 s and then resets the device, every context on it lost
# (amdgpu's default lockup timeout; Windows's TdrDelay), and the whole grid
# of a 2048 x 2048 x 385 field in one submit was 2 s on an integrated Radeon
# 610M, which makes some 5e9 of these reads a second: a submit of this many
# is a tenth of a second there
# (benchmarking/2026-12-18-witness-perf/results.md).
SUBMIT_READS = 1 << 29


def submit_bricks(reads_per_brick: int, submit_reads: int = SUBMIT_READS) -> int:
    """How many bricks one submit of a pass covers, the pass reading
    `reads_per_brick` values a brick: whole workgroups, at most ROW."""
    most = int(submit_reads) // int(reads_per_brick) // WORKGROUP * WORKGROUP
    return max(WORKGROUP, min(ROW, most))


def brick_dims(shape, brick_voxels: int) -> tuple:
    """Bricks per field axis: the field's voxels over the brick's, rounded
    up (the last brick of an axis may overhang the box)."""
    return tuple(-(-int(n) // int(brick_voxels)) for n in shape)


class BrickBuilder:
    """bricks.wgsl's pipelines on one device, for a tiled field or not. `scene`
    is the field itself (lightbake.FieldOnDevice) where it has a nest: the
    majorants are then of both, and its uniforms must have been written."""

    def __init__(self, device, *, periodic: bool, scene=None):
        import wgpu                                    # local: GPU only on use
        self.wgpu, self.device = wgpu, device
        self.periodic = bool(periodic)
        d = device
        self.module = d.create_shader_module(code=shader.specialize(
            shader.assemble("bricks"), periodic=self.periodic,
            nested=scene is not None,
            uneven_levels=scene is not None and scene.uneven,
            # For either form of field: BrParams says which, build by build.
            field_bricks=False))
        vis = wgpu.ShaderStage.COMPUTE
        rw = {"buffer": {"type": "storage"}}
        uni = {"buffer": {"type": "uniform"}}
        self.scene = scene
        self.field_layout = d.create_bind_group_layout(entries=[
            {"binding": 1, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}}])
        empty = d.create_bind_group_layout(entries=[])
        self.empty_group = d.create_bind_group(layout=empty, entries=[])

        def layout(*bindings):
            return d.create_bind_group_layout(entries=[
                {"binding": b, "visibility": vis, **kind}
                for b, kind in bindings])
        self.layouts = {
            "br_brick_max": layout((0, uni), (1, rw), (3, rw)),
            "br_reach": layout((0, uni), (2, rw), (3, rw)),
            "br_reach_finish": layout((0, uni), (1, rw), (2, rw)),
            "br_hop_first": layout((0, uni), (1, rw), (3, rw), (5, rw)),
            "br_hop_wide": layout((0, uni), (2, rw), (3, rw), (5, rw)),
            "br_hop_tall": layout((0, uni), (2, rw), (3, rw), (5, rw)),
            "br_hop_out": layout((0, uni), (5, rw), (4, {"storage_texture": {
                "access": "write-only", "format": "r32uint",
                "view_dimension": "3d"}})),
        }
        if scene is not None:
            self.layouts["br_nest_max"] = self.layouts["br_brick_max"]
        self.pipelines = {
            name: d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    empty if name.startswith("br_hop_") else
                    scene.scene_layout if name == "br_nest_max" else
                    self.field_layout, empty, lay]),
                compute={"module": self.module, "entry_point": name})
            for name, lay in self.layouts.items()}

    def build(self, store, brick_voxels: int, majorant_buf=None, *,
              submit_reads: int = SUBMIT_READS):
        """The grid of the field in `store` (a fieldbricks.FieldStore: every
        voxel in one texture, or the field's own bricks, which are not this
        grid's), in a storage buffer of float32 per brick;
        `majorant_buf` is written if given, else made (STORAGE, COPY_SRC,
        COPY_DST). Submitted, not waited for: the queue orders what reads it
        after. Each pass goes in submits of at most `submit_reads` reads
        (SUBMIT_READS says why); the grid is the same however it is cut."""
        wgpu, d = self.wgpu, self.device
        c = int(brick_voxels)
        if c < 1:
            raise ValueError(f"a brick is at least 1 voxel; got {brick_voxels}")
        shape = store.shape
        nx, ny, nz = shape
        if self.periodic and (nx % c or ny % c):
            raise ValueError(f"a tiled field's bricks must tile its sides: "
                             f"{nx} x {ny} voxels are not whole bricks of {c}")
        dims = brick_dims(shape, c)
        count = int(np.prod(dims))
        usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                 | wgpu.BufferUsage.COPY_DST)
        if majorant_buf is None:
            majorant_buf = d.create_buffer(size=count * 4, usage=usage)
        elif majorant_buf.size < count * 4:
            raise ValueError("the majorant buffer is smaller than the grid")
        dist = [d.create_buffer(size=count * 4, usage=usage) for _ in range(2)]
        layout = shader.program_struct("bricks", "BrParams")
        # One block, written again before each submit (its axis and its
        # first brick): the queue keeps a write and a submit in order.
        params = d.create_buffer(size=layout.nbytes,
                                 usage=(wgpu.BufferUsage.UNIFORM
                                        | wgpu.BufferUsage.COPY_DST))
        block = layout.pack(brick_dims=dims, bricks=count, brick_voxels=c,
                            field_bricks=1 if store.bricks else 0,
                            field_dims=shape)
        field_group = d.create_bind_group(layout=self.field_layout, entries=[
            {"binding": 1, "resource": store.vol.create_view()},
            {"binding": 11, "resource": store.index.create_view()}])
        per_brick = self._passes(params, layout, block, count, submit_reads,
                                 field_group)
        group = self._group
        # What a thread reads: a brick's voxels and one beyond each face, and
        # as much of the nest; the bricks along an axis out to the cap and one
        # more, both ways; its own distance.
        first = group("br_brick_max", {
            0: params, 1: majorant_buf, 3: dist[0]})
        per_brick("br_brick_max", first, (c + 2) ** 3)
        if self.scene is not None:
            per_brick("br_nest_max", first, math.prod(
                math.ceil(c * v / n) + 2 for v, n in zip(
                    self.scene.voxel, self.scene.nest_voxel)),
                scene=self.scene.scene_group())
        src, dst = dist
        for axis in range(3):
            per_brick("br_reach", group("br_reach", {
                0: params, 2: src, 3: dst}), 2 * (REACH_CAP + 1) + 1, axis)
            src, dst = dst, src
        per_brick("br_reach_finish", group("br_reach_finish", {
            0: params, 1: majorant_buf, 2: src}), 1)
        for buf in (*dist, params):
            buf.destroy()
        return majorant_buf

    def _group(self, name, resources):
        """The bind group of pass `name`: buffers whole, and texture views."""
        return self.device.create_bind_group(
            layout=self.layouts[name], entries=[
                {"binding": b, "resource":
                 {"buffer": r, "offset": 0, "size": r.size}
                 if isinstance(r, self.wgpu.GPUBuffer) else r}
                for b, r in resources.items()])

    def _passes(self, params, layout, block, count: int, submit_reads: int,
                field_group=None):
        """per_brick(name, group, reads, **words): a pass over the `count`
        bricks, `reads` values each, in submits of at most `submit_reads`,
        with `words` of BrParams set."""
        d = self.device

        def per_brick(name, grp, reads, axis=0, code=0, scene=None):
            per = submit_bricks(reads, submit_reads)
            for first in range(0, count, per):
                layout.write(block, axis=axis, first=first, code=code)
                d.queue.write_buffer(params, 0, block.tobytes())
                enc = d.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self.pipelines[name])
                cp.set_bind_group(0, scene or field_group
                                  or self.empty_group)
                cp.set_bind_group(1, self.empty_group)
                cp.set_bind_group(2, grp)
                cp.dispatch_workgroups(
                    math.ceil(min(per, count - first) / WORKGROUP), 1, 1)
                cp.end()
                d.queue.submit([enc.finish()])
        return per_brick

    def hops(self, majorant_buf, dims, *, submit_reads: int = SUBMIT_READS):
        """The texture of how far a ray may hop from each brick by the octant
        it goes in (bricks.wgsl's head), from the majorants of `build` over
        `dims` bricks: r32uint, (z, y, x). Submitted, not waited for."""
        wgpu, d = self.wgpu, self.device
        dims = tuple(int(n) for n in dims)
        count = int(np.prod(dims))
        usage = wgpu.BufferUsage.STORAGE
        *held, codes = [d.create_buffer(size=count * 4, usage=usage)
                        for _ in range(3)]
        tex = d.create_texture(size=dims[::-1], dimension="3d",
                               format="r32uint",
                               usage=(wgpu.TextureUsage.STORAGE_BINDING
                                      | wgpu.TextureUsage.TEXTURE_BINDING
                                      | wgpu.TextureUsage.COPY_SRC))
        layout = shader.program_struct("bricks", "BrParams")
        params = d.create_buffer(size=layout.nbytes,
                                 usage=(wgpu.BufferUsage.UNIFORM
                                        | wgpu.BufferUsage.COPY_DST))
        block = layout.pack(brick_dims=dims, bricks=count)
        per_brick = self._passes(params, layout, block, count, submit_reads)
        src, dst = held
        per_brick("br_hop_first", self._group("br_hop_first", {
            0: params, 1: majorant_buf, 3: src, 5: codes}), 1)
        # The boxes 1 high, then each height's from the last's.
        for code in range(2, len(HOP_BOXES) + 1):
            if code > 3 and code % 3 == 2:
                continue                       # made with the one before it
            name, reads = (("br_hop_tall", 6) if code > 3 and code % 3 == 1
                           else ("br_hop_wide", 9))
            per_brick(name, self._group(name, {
                0: params, 2: src, 3: dst, 5: codes}), reads, code=code)
            src, dst = dst, src
        per_brick("br_hop_out", self._group("br_hop_out", {
            0: params, 5: codes, 4: tex.create_view()}), 1)
        for buf in (*held, codes, params):
            buf.destroy()
        return tex
