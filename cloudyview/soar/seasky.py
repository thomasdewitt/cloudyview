"""The sea's sky: the table of the light that comes down on the sea, which
witness's march reads its reflection from (shader/lightmarch/seasky.wgsl,
whose head says what is in it). One belongs to a LightMarcher, whose light it
is filled from. The twin of web/soar/seasky.js."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

# lm.sea_sky's values, by name (seasky.wgsl's LM_SEA_TRACED and on).
MODES = ("traced", "table", "guided")
# The table: places a side, azimuths, rings from the horizon to straight up,
# and the rays a texel is the mean of.
PLACES = 48
AZIMUTHS = 32
RINGS = 16
RAYS = 4
# An open field's: how far past each of its sides the places go, over its
# extent (LmParams.sea_sky_margin), and how many there are a side then. The
# sea out there reflects the field from beside it, or clear sky.
OPEN_MARGIN = 0.5
OPEN_PLACES = 72
# The angle the fill's steps are at least as long as, seen from the sea
# (degrees), and its step near the sea (voxels): a texel's cell is 11 degrees
# across.
LOD_DEGREES = 1.5
STEP_VOXELS = 4.0
# How far toward the sun its rays march the optical depth before reading the
# grid (voxels).
NEAR_VOXELS = 0.0
# Where the table's plane lies in the field's height, from its floor.
PLANE = 0.15
# The time one slab of the fill should take (s).
SUBMIT_BUDGET_S = 0.25


class SeaSky:
    """The table for one marcher's light. `tex` is the texture, `seconds`
    what filling it took."""

    def __init__(self, marcher, *, places: Optional[int] = None,
                 azimuths: int = AZIMUTHS, rings: int = RINGS,
                 rays: int = RAYS, lod_degrees: float = LOD_DEGREES,
                 step_voxels: float = STEP_VOXELS, plane: float = PLANE,
                 near_voxels: float = NEAR_VOXELS):
        self.marcher = marcher
        tiled = marcher.field.periodic
        self.margin = 0.0 if tiled else OPEN_MARGIN
        self.places = (PLACES if tiled else OPEN_PLACES) if places is None else places
        self.azimuths, self.rings = azimuths, rings
        self.rays = rays
        self.lod_degrees, self.step_voxels = lod_degrees, step_voxels
        self.near_voxels = near_voxels
        f = marcher.field
        self.height = float(f.bmin[2] - f.scene_state().ocean_z
                            + plane * (f.bmax[2] - f.bmin[2]))
        self.tex, self.seconds = self._fill()

    def params(self, mode: str) -> dict:
        """LmParams' members of the table's own, for lm_meet_sea to use it
        by `mode` (MODES)."""
        return {"sea_sky": MODES.index(mode),
                "sea_sky_azimuths": self.azimuths, "sea_sky_rays": self.rays,
                "sea_sky_height": self.height, "sea_sky_margin": self.margin}

    def _fill(self):
        from .lightmarch import (CAPPED_NBYTES, EVEN_WRITTEN_WORD,
                                 params_layout)
        m = self.marcher
        f, d, wgpu = m.field, m.device, m.wgpu
        vis = wgpu.ShaderStage.COMPUTE
        slices = self.rings * (self.azimuths + 1)
        size = (self.places, self.places, slices)
        entries = m.march_entries()
        used = {e["binding"] for e in entries}
        layout = d.create_bind_group_layout(entries=[
            *(e for e in m.layout_entries if e["binding"] in used),
            {"binding": 18, "visibility": vis, "storage_texture": {
                "access": "write-only", "format": "rgba16float",
                "view_dimension": "3d"}}])
        pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                f.scene_layout, f.empty_layout, layout]),
            compute={"module": m.module, "entry_point": "lm_sea_sky_fill"})
        tex = d.create_texture(
            size=size, dimension="3d", format="rgba16float",
            usage=(wgpu.TextureUsage.STORAGE_BINDING
                   | wgpu.TextureUsage.TEXTURE_BINDING
                   | wgpu.TextureUsage.COPY_SRC))
        light = m.light
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        scene = f.scene_group(light_tau=m.tau_tex)
        group = d.create_bind_group(layout=layout, entries=[
            *entries, {"binding": 18, "resource": tex.create_view()}])
        p = m._params((1, 1), sub=1, step_voxels=self.step_voxels, seed=0,
                      near_voxels=self.near_voxels, sun_disc=False,
                      lod_degrees=self.lod_degrees,
                      sea_sky=self.params("traced"))
        d.queue.write_buffer(m.capped_buf, 0, bytes(CAPPED_NBYTES))
        t0 = time.perf_counter()
        # Slabs of the table's z, sized to the budget from the last one's
        # time. The horizon's ring comes first and is the longest.
        z0, planes = 0, 1
        while z0 < slices:
            n = min(planes, slices - z0)
            params_layout().write(p, row_base=z0)
            d.queue.write_buffer(m.params_buf, 0, p.tobytes())
            t1 = time.perf_counter()
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, scene)
            cp.set_bind_group(1, f.empty_group)
            cp.set_bind_group(2, group)
            side = math.ceil(self.places / 4)
            cp.dispatch_workgroups(side, side, n)
            cp.end()
            d.queue.submit([enc.finish()])
            m.baker._wait()
            took = time.perf_counter() - t1
            z0 += n
            planes = int(min(max(n * SUBMIT_BUDGET_S / max(took, 1e-4), 1),
                             4 * n))
        seconds = time.perf_counter() - t0
        m._check_capped("the sea's sky", written=self.places ** 2 * slices,
                        word=EVEN_WRITTEN_WORD)
        return tex, seconds

    def read(self) -> np.ndarray:
        """The table: (rings, azimuths + 1, places y, places x, 3)."""
        m = self.marcher
        d, n = m.device, self.places
        slices = self.rings * (self.azimuths + 1)
        row = -(-n * 8 // 256) * 256
        buf = d.create_buffer(size=row * n * slices,
                              usage=(m.wgpu.BufferUsage.COPY_DST
                                     | m.wgpu.BufferUsage.COPY_SRC))
        enc = d.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": self.tex, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buf, "offset": 0, "bytes_per_row": row,
             "rows_per_image": n}, (n, n, slices))
        d.queue.submit([enc.finish()])
        raw = np.frombuffer(d.queue.read_buffer(buf), np.uint8)
        buf.destroy()
        t = raw.reshape(slices, n, row)[:, :, :n * 8].copy().view(np.float16)
        t = t.reshape(self.rings, self.azimuths + 1, n, n, 4)[..., :3]
        return t.astype(np.float32) * m.flux_scale
