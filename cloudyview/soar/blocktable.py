"""The night city's block table, on the GPU.

What stands on each of the tile's blocks, and a pyramid of how high it stands:
city/blocks.wgsl says what they hold and how the passes read them. They are a
function of the tile alone, filled once by the shader's own entry points.
web/soar/blocktable.js is the browser's twin.
"""

import numpy as np

from .uniforms import SLOT_TILE_CELL, UNIFORM_NBYTES

BLOCK_BYTES = 64
TABLE_WORKGROUP = 8


def pyramid_values(n: int) -> int:
    """How many values the pyramid over n by n blocks holds, down to one."""
    return (4 * n * n - 1) // 3


class BlockTable:
    """The table of an n by n tile. `layout` and `group` are group 2 of the
    passes that read it."""

    def __init__(self, device, wgpu, n: int):
        if n < 1 or n & (n - 1):
            raise ValueError(
                f"the city's tile must be a power of two blocks a side, for "
                f"the pyramid over it; this one is {n}.")
        self.device, self.n = device, n
        self.filled = False
        self._wgpu = wgpu
        self._buffers = [
            device.create_buffer(size=size, usage=wgpu.BufferUsage.STORAGE)
            for size in (n * n * BLOCK_BYTES, 4 * pyramid_values(n))]
        self.layout = self._layout(wgpu.ShaderStage.FRAGMENT,
                                   {0: "read-only-storage",
                                    1: "read-only-storage"})
        self.group = self._group(self.layout, (0, 1))

    def _layout(self, stage, types):
        return self.device.create_bind_group_layout(entries=[
            {"binding": b, "visibility": stage, "buffer": {"type": t}}
            for b, t in types.items()])

    def _group(self, layout, bindings):
        return self.device.create_bind_group(layout=layout, entries=[
            {"binding": b, "resource": {"buffer": buf, "offset": 0,
                                        "size": buf.size}}
            for b, buf in zip(bindings, self._buffers)])

    def fill(self, module, tile_view, cell_m: float) -> None:
        """Work the table out from the tile, whose blocks are `cell_m`
        metres: `module` is the city's."""
        d, wgpu = self.device, self._wgpu
        # Of the scene's uniforms the table reads the size of a block.
        block = np.zeros((UNIFORM_NBYTES // 16, 4), np.float32)
        block[SLOT_TILE_CELL] = cell_m
        uniforms = d.create_buffer_with_data(
            data=block.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        scene_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
             "buffer": {"type": "uniform"}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE,
             "texture": {"sample_type": "float", "view_dimension": "2d"}}])
        none = d.create_bind_group_layout(entries=[])
        out = self._layout(wgpu.ShaderStage.COMPUTE,
                           {2: "storage", 3: "storage"})
        layout = d.create_pipeline_layout(
            bind_group_layouts=[scene_layout, none, out])
        groups = (
            d.create_bind_group(layout=scene_layout, entries=[
                {"binding": 0, "resource": {"buffer": uniforms, "offset": 0,
                                            "size": uniforms.size}},
                {"binding": 3, "resource": tile_view}]),
            d.create_bind_group(layout=none, entries=[]),
            self._group(out, (2, 3)))
        table, tops = (d.create_compute_pipeline(
            layout=layout, compute={"module": module, "entry_point": e})
            for e in ("cs_city_table", "cs_city_tops"))
        encoder = d.create_command_encoder()
        cp = encoder.begin_compute_pass()
        for k, g in enumerate(groups):
            cp.set_bind_group(k, g)
        cp.set_pipeline(table)
        across = -(-self.n // TABLE_WORKGROUP)
        cp.dispatch_workgroups(across, across)
        cp.set_pipeline(tops)
        m = self.n // 2
        while m >= 1:
            cp.dispatch_workgroups(m, m)
            m //= 2
        cp.end()
        d.queue.submit([encoder.finish()])
        self.filled = True
