"""witness's light bake: the scalar flux of scattered light in every cell of a
cloud field, by a Monte Carlo walk of photons from the sun and the sky, on
the GPU (shader/lightbake.wgsl, whose head says how).

One bake serves every image of its field under its sun: the march
(lightmarch.py) reads the flux, scattered evenly over 4 pi, and adds the
first scattering of the sun's beam exactly. So the flux kept here leaves out
the sun's unscattered beam.

    field = FieldOnDevice(sigma, bmin=..., bmax=..., periodic=...)
    light = LightBaker(field).bake(sun_azimuth=..., sun_elevation=...,
                                   sun_irradiance=..., liquid=...,
                                   air=atmosphere.Air(...), margin=...)
    light.save("cloud.light.npz")
    BakedLight.load("cloud.light.npz").require(field.fingerprint, ...)

A BakedLight knows the field (a fingerprint of the field as the GPU holds
it), the sun and the air it was made for, and require() and require_air()
raise when one differs.

The light comes either from the sun and a sky table (sky=, no air: the box
alone, lit on its faces), or from the sun above an atmosphere.Air (air=):
the sky is then the sun's light scattered by the air, and the walk is the
whole column over the box and a clear margin about it (the head of
shader/lightbake.wgsl). With air the bake also keeps the air's profile: the
flux averaged over the period at each height, which the march reads where
there is no cloud.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .. import atmosphere, ice_share, levels, scattering
from . import shader
from . import fieldbricks
from .batches import BatchSize
from .bricks import BrickBuilder
from .pathtracer import (COX_MUNK, SUN_HALF_ANGLE_DEG, WIND_RANGE_M_S,
                         phase_buffer)
from .surfaces import (SURFACE_FRAME_TILES, surface_cell_m,
                       surface_clock_period_s, surface_meta,
                       surface_period_m, surface_tile_texture)
from .uniforms import UNIFORM_NBYTES, SceneState, ViewState, pack_uniforms

# The tally's cell, in voxels a side (the majorant grid's brick).
CELL_VOXELS = 4
LANE_NBYTES = 128
STATUS_NBYTES = 44
WORKGROUP = 64
# Threads of a per-cell pass per row of its dispatch (LB_ROW).
ROW = 1 << 21
# The most photons in flight at once. A round of the default count's has some
# five times as many, so its last photons are a small share of its time.
DEFAULT_LANES = 1 << 18
# Rounds of lb_walk a lane takes per dispatch.
STEPS = 8
# A round's tickets: the counter, past its end by up to a lane each, stays
# in 32 bits.
MAX_ROUND_PHOTONS = 1 << 31
# How long a batch of dispatches aims to take (s): batches.BatchSize.
SUBMIT_BUDGET_S = 0.25
# The longest the host waits for the device before it takes the device as
# lost (s). wgpu-native does not report a lost context (a dispatch that would
# not yield, NVRM Xid 109): its read never returns.
WAIT_LIMIT_S = 120.0
PACK_SHARE = 0.5
PACK_FLOOR = 4096
REACH_CAP = 32
# The counters' fixed point: lb.unit is set so that a cell whose scalar flux
# is UNIT_HEADROOM times the source's reference irradiance (a deep, bright
# cloud's is a few) reaches UNIT_TARGET in a round, a sixteenth of the
# counters' range. A round whose largest counter passes UNIT_CEILING lowers
# the unit for the next; one past COUNTER_HALF, half its range, raises, since
# another may have wrapped (shader/lightbake.wgsl: Integer tallies).
UNIT_HEADROOM = 16.0
UNIT_TARGET = 2.0 ** 28
UNIT_CEILING = 2.0 ** 30
COUNTER_HALF = 2.0 ** 31
# The air's profile: levels of this height (m) from the floor, this many
# (to 40 km, past all but a thousandth of the molecules' optical depth); the
# shader's copies of it (LB_LEVEL_COPIES); its bins of direction per level
# (LB_MU_BINS even in the vertical cosine of the direction the light
# travels, times LB_PHI_BINS even in its azimuth from the sun's, 0 to pi);
# and the counters after each copy's levels (the weight that left by the
# top, reached the floor, was let go at the period's wall: three channels
# each).
LEVEL_DZ = 250.0
LEVELS = 160
LEVEL_COPIES = 8
# The largest share of a source's photons that may be cut off at
# lightbake.wgsl's LB_MAX_EVENTS. Without air in a tiled field a photon all
# but level above the cloud may truly go on that long, one in many millions;
# more than this is a fault, and voids the bake.
CUT_SHARE_MAX = 1e-6
MU_BINS = 24
PHI_BINS = 16
LEVEL_TAIL = 12
# The profile's fixed point: a copy's level reaches UNIT_TARGET in a round
# when the photons' tallied track through it averages this (m).
LEVEL_HEADROOM_M = 20000.0
# The air's grid (shader/lightbake.wgsl's head): columns about this wide
# (m), at most this many along an axis, on the profile's levels up to this
# far above the box's top (m).
GRID_M = 1000.0
GRID_MAX = 512
GRID_HEADROOM_M = 2000.0
# A cell of the grid with less than this share of it clear of cloud takes the
# profile's flux (its tally is too thin to read).
GRID_CLEAR_MIN = 0.05
LUM = np.array((0.2126, 0.7152, 0.0722))
SOURCES = ("sun", "sky")
FORMAT = 3


def field_fingerprint_start(shape, bmin, bmax, periodic: bool,
                            z_levels=None):
    """The hash a field's fingerprint grows from: its shape, box, tiling
    and, where they are uneven, its levels' heights. FieldOnDevice adds the
    field's bytes as it uploads them."""
    h = hashlib.sha256()
    key = {"shape": [int(v) for v in shape],
           "bmin": [float(v) for v in bmin],
           "bmax": [float(v) for v in bmax],
           "periodic": bool(periodic)}
    if z_levels is not None:
        key["z_levels"] = [float(v) for v in z_levels]
    h.update(json.dumps(key, sort_keys=True).encode())
    return h


# -- the parameter block (LbParams) -------------------------------------------
# Built here from plain numbers alone, so that another host can be held to it
# word for word.

def profile_words(levels: int) -> int:
    """The words of the air's profile, all copies, tails included: the start
    of the air's grid in the same buffer."""
    return LEVEL_COPIES * (3 * levels * MU_BINS * PHI_BINS + LEVEL_TAIL)


def params_layout():
    """Where LbParams' members sit (structs.Layout)."""
    return shader.program_struct("lightbake", "LbParams")


def field_params(cell_dims, cell_size, cells: int,
                 cell_voxels: int) -> np.ndarray:
    """LbParams with only the field's members filled: the cells' grid (cells
    along each axis, their size in metres, how many, and voxels a side)."""
    return params_layout().pack(cell_dims=cell_dims, steps=STEPS,
                                cell_size=cell_size, cells=cells,
                                cell_voxels=cell_voxels)


def bake_params(*, cell_dims, cell_size, cells: int, cell_voxels: int,
                sun_irradiance, liquid_coalbedo, ice_coalbedo, mixed: bool,
                seed: int, band0_only: bool, weight_roulette: float,
                sun_half_angle_deg: float, sky_area: float, sun_area: float,
                rain_coalbedo=None, air: Optional[dict] = None,
                wind_speed: Optional[float] = None) -> np.ndarray:
    """LbParams (shader/lightbake.wgsl), but for the members each round sets
    (round_params).

    `sun_irradiance` is the sun's three channels; the block carries them
    over their luminance. `ice_coalbedo` and `rain_coalbedo` are None without
    their phase functions; `mixed` says the field has either. `sky_area` is
    the box's top (m^2), where sky photons start;
    `sun_area` the area across the beam that sun photons start over.
    `air` is None, or the air's: its description (air_description) under
    "desc", and margin, period, domain_lo, level_dz, levels, grid_cell and
    grid_dims as bake() works them out. `wind_speed` (m/s, with air only)
    makes the floor the sea, as lightmarch.march_params takes it; None
    leaves it black.
    """
    e = np.asarray(sun_irradiance, np.float64)
    e_ref = float(e @ LUM)
    p = field_params(cell_dims, cell_size, cells, cell_voxels)
    v = {}
    v["sun_weight"] = e / e_ref
    v["liquid_albedo"] = 1.0 - np.asarray(liquid_coalbedo, np.float64)
    v["seed"] = seed
    if ice_coalbedo is not None:
        v["ice_albedo"] = 1.0 - np.asarray(ice_coalbedo, np.float64)
    if rain_coalbedo is not None:
        v["rain_albedo"] = 1.0 - np.asarray(rain_coalbedo, np.float64)
    v["mixed"] = 1 if mixed else 0
    v["band0_only"] = 1 if band0_only else 0
    v["weight_roulette"] = weight_roulette
    v["sun_one_minus_cos"] = 2.0 * math.sin(0.5 * math.radians(sun_half_angle_deg)) ** 2
    v["sky_scale"] = 1.0 / (e_ref * sky_area)
    v["shadow_area"] = sun_area
    if air is not None:
        desc = air["desc"]
        v["rayleigh"] = desc["rayleigh"]
        v["rayleigh_height"] = desc["rayleigh_height"]
        v["haze_albedo"] = desc["haze_albedo"]
        v["haze"] = desc["haze"]
        v["haze_height"] = desc["haze_height"]
        v["haze_g"] = desc["haze_g"]
        v["air_on"] = 1
        v["margin"] = air["margin"]
        v["period"] = air["period"]
        v["domain_lo"] = air["domain_lo"]
        v["level_dz"] = air["level_dz"]
        v["levels"] = int(air["levels"])
        v["grid_cell"] = air["grid_cell"]
        v["grid_base"] = profile_words(int(air["levels"]))
        v["grid_dims"] = air["grid_dims"]
    if wind_speed is not None:
        if air is None:
            raise ValueError("the sea is under the air: without air the walk "
                             "never reaches the floor")
        v["sea_on"] = 1
        v["sea_alpha2"] = COX_MUNK[0] + COX_MUNK[1] * wind_speed
    params_layout().write(p, **v)
    return p


def round_params(p: np.ndarray, *, source: str, per_round: int, first: int,
                 unit: float, level_unit: float, grid_unit: float,
                 steps: int = STEPS) -> np.ndarray:
    """A copy of bake_params's block with a round's members: its source ("sun"
    or "sky"), its photons and the index of its first, the fixed-point units
    of the cells' tally, the profile's and the grid's (bake() rescales these
    between rounds from what it reads back), and the events a lane takes in a
    dispatch, which bake() changes within a round too."""
    p = p.copy()
    params_layout().write(p, steps=steps, tickets=per_round,
                          photon_base=first, source=SOURCES.index(source),
                          unit=unit, level_unit=level_unit,
                          grid_unit=grid_unit)
    return p


def require_room(largest, what: str) -> None:
    """Raise where a round's largest counter is past half its range: another
    may have wrapped (shader/lightbake.wgsl: Integer tallies)."""
    if largest >= COUNTER_HALF:
        raise RuntimeError(
            f"{what}: a tally counter came to {int(largest)}, past half its "
            f"range, so another may have wrapped; the result is void")


class _Reader:
    """A thread that reads buffers from the device for a caller who waits
    at most WAIT_LIMIT_S for each."""

    def __init__(self):
        self.jobs = queue.SimpleQueue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            q, buf, box, done = self.jobs.get()
            try:
                box.append(q.read_buffer(buf))
            except BaseException as e:                 # handed to the caller
                box.append(e)
            done.set()

    def read(self, q, buf):
        box, done = [], threading.Event()
        self.jobs.put((q, buf, box, done))
        if not done.wait(WAIT_LIMIT_S):
            raise RuntimeError(
                f"the device has not answered in {WAIT_LIMIT_S:g} s: its "
                f"context is probably lost (look for an NVRM Xid in the "
                f"kernel log), and nothing it returns can be trusted")
        if isinstance(box[0], BaseException):
            raise box[0]
        return box[0]


_READER = None


def read_waiting(q, buf):
    """queue.read_buffer(buf), raising if the device does not answer within
    WAIT_LIMIT_S."""
    global _READER
    if _READER is None:
        _READER = _Reader()
    return _READER.read(q, buf)


class FieldOnDevice:
    """A field on the GPU as the bake and the march read it: the extinction
    in half precision, the ice's and the rain's shares of it in eight bits
    (ice_share.py; None for none), the box, and the
    levels' heights (`z_levels`, levels.py; None, or levels evenly spaced,
    for levels even over the box). `nest` is a finer field inside it, or None:
    an object with `sigma`, `bmin`, `bmax` and `z` (its levels' heights or
    None), such as glimpse.NestedLevel. It tapers to nothing at its edges,
    also in a tiled field, whose every tile it stands in. The fingerprint is a
    hash of exactly those, taken as they are uploaded."""

    def __init__(self, sigma: np.ndarray, *, bmin: Sequence[float],
                 bmax: Sequence[float], periodic: bool,
                 ice_fraction: Optional[np.ndarray] = None,
                 rain_fraction: Optional[np.ndarray] = None,
                 z_levels: Optional[Sequence[float]] = None, nest=None,
                 device=None, bricks=None):
        import wgpu                                    # local: GPU only on use
        self.wgpu = wgpu
        if device is None:
            adapter = wgpu.gpu.request_adapter_sync(
                power_preference="high-performance")
            device = adapter.request_device_sync(required_limits={
                "max-storage-buffer-binding-size":
                    adapter.limits["max-storage-buffer-binding-size"],
                "max-buffer-size": adapter.limits["max-buffer-size"]})
        self.device = d = device
        self.periodic = bool(periodic)
        sigma = np.asarray(sigma)
        if sigma.ndim != 3:
            raise ValueError("the extinction field is (nx, ny, nz)")
        nx, ny, nz = self.shape = tuple(int(v) for v in sigma.shape)
        self.bmin = tuple(float(v) for v in bmin)
        self.bmax = tuple(float(v) for v in bmax)
        if not all(b > a for a, b in zip(self.bmin, self.bmax)):
            raise ValueError("bmax must exceed bmin on every axis")
        limit = d.limits.get("max-texture-dimension-3d", 2048)
        if max(self.shape) > limit:
            raise ValueError(f"Volume {nx}x{ny}x{nz} exceeds this device's "
                             f"3D texture limit of {limit} on one axis.")
        # Uneven levels are read at their own heights (UNEVEN_LEVELS): the
        # bake's and the march's cells are groups of levels, as tall as the
        # levels make them.
        self.z_levels = None
        if z_levels is not None:
            z = levels.check_box(z_levels, self.bmin[2], self.bmax[2], nz)
            if levels.uneven(z):
                self.z_levels = z
        if nest is not None and levels.uneven(nest.z) and self.z_levels is None:
            # One switch says how both fields' heights are read.
            self.z_levels = levels.even_levels(nz, self.bmin[2], self.bmax[2])
        self.uneven = self.z_levels is not None
        digest = field_fingerprint_start(self.shape, self.bmin, self.bmax,
                                         self.periodic, self.z_levels)
        def check(slab):
            # A half's bits from 0x7c00 on are the infinities, the NaNs and
            # everything with a sign: one look at the largest passes a field
            # as it should be, many times faster than three comparisons.
            if (slab.view(np.uint16).max() >= 0x7C00
                    and (not np.all(np.isfinite(slab)) or np.any(slab < 0))):
                raise ValueError("the extinction field must be finite and "
                                 "non-negative in half precision")
            digest.update(np.ascontiguousarray(slab))
        # Every voxel in one texture, or the field's bricks that hold cloud
        # (fieldbricks.py): bindings 1 and 11, the block's field_dims, and the
        # switch FIELD_BRICKS of the modules that sample it. The
        # fingerprint is of the field, whichever way it is stored.
        self.store = fieldbricks.FieldStore(d, sigma, on_slab=check,
                                            bricks=bricks)
        self.vol_tex = self.store.vol
        self.has_ice = ice_fraction is not None
        self.has_rain = rain_fraction is not None
        self.shares_tex = None
        digest.update(b"ice" if self.has_ice else b"no ice")
        if self.has_rain:
            digest.update(b"rain")
        shares = ice_share.shares_texels(ice_fraction, rain_fraction,
                                         sigma.shape)
        if shares is not None:
            self.shares_tex = ice_share.upload_shares(
                d, shares, on_slab=lambda slab: digest.update(slab.tobytes()))
        self.nested = nest is not None
        if self.nested:
            self._upload_nest(nest, digest)
        self.fingerprint = digest.hexdigest()
        self.voxel = tuple((b - a) / n for a, b, n in
                           zip(self.bmin, self.bmax, self.shape))
        # What the march's steps are counted in: the smallest voxel side, on
        # uneven levels the horizontal one (lightmarch/field.wgsl lm_step_near
        # shortens the steps where the levels are closer than that).
        self.step_voxel = min(self.voxel[:2] if self.uneven else self.voxel)
        # The least a step is of that anywhere (volume.wgsl level_step_share).
        self.finest = 1.0
        if self.uneven:
            self.finest = min(1.0, levels.thinnest(self.z_levels)
                              / self.step_voxel)
        if self.nested:
            fine = self.nest_voxel[:2] if self.uneven else self.nest_voxel
            if self.uneven:
                fine = (*fine, levels.thinnest(self.nest_z))
            self.finest = min(self.finest, min(fine) / self.step_voxel)

        linear = {"mag_filter": "linear", "min_filter": "linear"}
        self.clamp_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
            address_mode_w="clamp-to-edge", **linear)
        # The field's sampler in a tiled domain: the texture's u is the
        # field's z, which does not repeat.
        self.wrap_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="repeat",
            address_mode_w="repeat", **linear)
        # The surfaces' tiles (surfaces.py), each loaded when a view first
        # stands on it, and their sampler (bindings 3 and 4).
        self.tiles = {}
        self.tile_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat",
            mipmap_filter="linear", **linear)
        self.dummy_3d = self.texture((1, 1, 1), "3d", "r16float",
                                     np.zeros(1, np.float16), 2)
        self.dummy_2d = self.texture((1, 1, 1), "2d", "rgba16float",
                                     np.zeros(4, np.float16), 8)
        # Bindings 9 and 10, the levels' height tables (uniforms.wgsl), of the
        # field and of its nest: 1x1 stand-ins where levels are even.
        dummy = np.zeros((1, 1, 4), np.float32)
        self.level_table, self.nest_table = (
            self._table(levels.height_table(z) if self.uneven and z is not None
                        else dummy)
            for z in (self.z_levels, self.nest_z if self.nested else None))
        vis = wgpu.ShaderStage.COMPUTE | wgpu.ShaderStage.FRAGMENT
        tex3d = {"sample_type": "float", "view_dimension": "3d"}
        # Group 0 as uniforms.wgsl declares it.
        self.scene_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis, "texture": tex3d},
            {"binding": 2, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 3, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            {"binding": 4, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 5, "visibility": vis, "texture": tex3d},
            {"binding": 6, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 7, "visibility": vis, "texture": tex3d},
            {"binding": 8, "visibility": vis, "texture": tex3d},
            {"binding": 9, "visibility": vis,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "2d"}},
            {"binding": 10, "visibility": vis,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "2d"}},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}},
        ])
        self.empty_layout = d.create_bind_group_layout(entries=[])
        self.empty_group = d.create_bind_group(layout=self.empty_layout,
                                               entries=[])
        self.uniform_buf = d.create_buffer(
            size=UNIFORM_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

    def _upload_nest(self, nest, digest) -> None:
        """The finer field, at binding 5: every voxel of it, in half
        precision."""
        sigma = np.asarray(nest.sigma)
        if sigma.ndim != 3:
            raise ValueError("the nest is (nx, ny, nz)")
        lo = self.nest_bmin = tuple(float(v) for v in nest.bmin)
        hi = self.nest_bmax = tuple(float(v) for v in nest.bmax)
        n = sigma.shape
        limit = self.device.limits.get("max-texture-dimension-3d", 2048)
        if max(n) > limit:
            raise ValueError(f"The nest's {n[0]}x{n[1]}x{n[2]} exceeds this "
                             f"device's 3D texture limit of {limit} on one "
                             "axis.")
        self.nest_voxel = tuple((b - a) / k for a, b, k in zip(lo, hi, n))
        if not min(self.nest_voxel) > 0:
            raise ValueError("the nest's bmax must exceed its bmin on every "
                             "axis")
        self.nest_z = None
        if self.uneven:
            self.nest_z = (levels.even_levels(n[2], lo[2], hi[2])
                           if nest.z is None else
                           levels.check_box(nest.z, lo[2], hi[2], n[2]))
        digest.update(field_fingerprint_start(n, lo, hi, False,
                                              self.nest_z).digest())
        usage = self.wgpu.TextureUsage
        self.nest_tex = self.device.create_texture(
            size=n[::-1], dimension="3d", format="r16float",
            usage=usage.TEXTURE_BINDING | usage.COPY_DST)
        fieldbricks.write_r16(self.device, self.nest_tex, sigma,
                              on_slab=lambda slab: digest.update(slab))

    def _table(self, table: np.ndarray):
        rows, width = table.shape[:2]
        return self.texture((width, rows, 1), "2d", "rgba32float",
                            np.ascontiguousarray(table, np.float32).tobytes(),
                            width * 16)

    def switches(self) -> dict:
        """What of a program's compile-time switches (shader.switches) is the
        field's."""
        return dict(periodic=self.periodic, nested=self.nested,
                    uneven_levels=self.uneven, field_bricks=self.store.bricks)

    def texture(self, size, dimension, fmt, data, bytes_per_row):
        tex = self.device.create_texture(
            size=size, dimension=dimension, format=fmt,
            usage=(self.wgpu.TextureUsage.TEXTURE_BINDING
                   | self.wgpu.TextureUsage.COPY_DST))
        self.device.queue.write_texture(
            {"texture": tex}, data,
            {"bytes_per_row": bytes_per_row, "rows_per_image": size[1]}, size)
        return tex

    def read_texture(self, tex, dtype, channels: int) -> np.ndarray:
        """A 3D texture of `channels` values of `dtype` a texel, read back in
        the field's order: (x, y, z, channels) for texels (z, y, x)."""
        cz, cy, cx = tex.size
        texel = channels * np.dtype(dtype).itemsize
        row = -(-cz * texel // 256) * 256
        buf = self.device.create_buffer(
            size=row * cy * cx, usage=(self.wgpu.BufferUsage.COPY_DST
                                       | self.wgpu.BufferUsage.COPY_SRC))
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buf, "offset": 0, "bytes_per_row": row,
             "rows_per_image": cy},
            (cz, cy, cx))
        self.device.queue.submit([enc.finish()])
        raw = np.frombuffer(self.device.queue.read_buffer(buf), np.uint8)
        buf.destroy()
        return np.ascontiguousarray(
            raw.reshape(cx, cy, row)[:, :, :cz * texel]).view(dtype).reshape(
                cx, cy, cz, channels)

    def scene_state(self, surface_offset=None,
                    surface: str = "ocean") -> SceneState:
        """The uniform block's scene: the box and the nest's, and what the
        field stands on, whose tile sits at `surface_offset`
        (SceneState.surface_offset_m)."""
        # The march's sea is its own (LmParams' sea_on), and still: no clock.
        ground = {"ocean_enabled": False, "clock_period_s": None,
                  "surface_period_m": SURFACE_FRAME_TILES["ocean"]
                  * SceneState.ocean_tile_extent}
        if surface == "city":
            meta = surface_meta(surface)
            ground = dict(
                ocean_fif_dx=surface_cell_m(surface, meta),
                ocean_tile_extent=float(meta["tile_extent_m"]),
                ocean_max_lod=int(meta["mips"]) - 1,
                surface_period_m=surface_period_m(surface, meta),
                clock_period_s=surface_clock_period_s(surface, meta))
        if self.nested:
            ground.update(nested=True, nest_bmin=list(self.nest_bmin),
                          nest_bmax=list(self.nest_bmax))
        return SceneState(bmin=list(self.bmin), bmax=list(self.bmax),
                          periodic=self.periodic, surface=surface,
                          surface_offset_m=surface_offset, **ground)

    def cell_faces_z(self, per: int, count: int) -> np.ndarray:
        """The heights of the z faces of `count` cells of `per` levels
        (count + 1,): on uneven levels the edges between layers
        (volume.wgsl level_cell_face_z), the last perhaps past the box's
        top."""
        k = np.arange(count + 1)
        if self.uneven:
            return levels.height_at(self.z_levels, k * per - 0.5)
        return self.bmin[2] + k * (self.voxel[2] * per)

    def write_uniforms(self, sun_azimuth: float, sun_elevation: float,
                       view: Optional[ViewState] = None,
                       surface_offset=None) -> None:
        if view is None:
            view = ViewState(
                camera_position=list(self.bmin), azimuth=0.0, elevation=0.0,
                fov=40.0, output_size=(64, 64), render_size=(64, 64),
                sun_azimuth=float(sun_azimuth),
                sun_elevation=float(sun_elevation))
        self.device.queue.write_buffer(
            self.uniform_buf, 0,
            pack_uniforms(self.scene_state(surface_offset), view,
                          field=self.store.shape).tobytes())

    def scene_group(self, light_tau=None, surface: Optional[str] = None):
        """Group 0: the uniform block, the field and its nest, the ice, the
        optical depth toward the sun at binding 7 when given, and the tile of
        `surface` ("ocean" or "city") at binding 3 when given."""
        tile, tile_sampler = self.dummy_2d, self.clamp_sampler
        if surface is not None:
            if surface not in self.tiles:
                self.tiles[surface] = surface_tile_texture(
                    self.device, self.wgpu, surface)
            tile, tile_sampler = self.tiles[surface], self.tile_sampler
        nest = self.nest_tex if self.nested else self.dummy_3d
        return self.device.create_bind_group(
            layout=self.scene_layout, entries=[
                {"binding": 0, "resource": {"buffer": self.uniform_buf,
                                            "offset": 0,
                                            "size": UNIFORM_NBYTES}},
                {"binding": 1, "resource": self.vol_tex.create_view()},
                {"binding": 2, "resource": self.clamp_sampler},
                {"binding": 3, "resource": tile.create_view()},
                {"binding": 4, "resource": tile_sampler},
                {"binding": 5, "resource": nest.create_view()},
                {"binding": 6, "resource": self.wrap_sampler},
                {"binding": 7, "resource": (light_tau or self.dummy_3d
                                            ).create_view()},
                {"binding": 8, "resource": (self.shares_tex or self.dummy_3d
                                            ).create_view()},
                {"binding": 9, "resource": self.level_table.create_view()},
                {"binding": 10, "resource": self.nest_table.create_view()},
                {"binding": 11, "resource": self.store.index.create_view()},
            ])


def sun_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """The unit vector toward the sun: azimuth from +y (north) toward +x
    (east), elevation above the horizon."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el),
                     math.sin(el)))


def require_normalised(p, name: str) -> None:
    """Raise unless each channel of `p` integrates to 1 over the sphere, in
    the reading the GPU's tables use (linear in the cosine between nodes).
    Sampling would not notice a table that integrates to 4 pi; evaluating
    it, and its asymmetry, would."""
    total = scattering.sphere_integral(p.one_minus_mu, p.values)
    if np.any(np.abs(total - 1.0) > 1e-4):
        raise ValueError(f"the {name} phase function integrates to {total} "
                         f"over the sphere, not 1")


# How the bake draws a scattering's angle in cloud, in describe_phase's
# hash: a light baked another way (each channel's own function, before
# 2026-12-17) is refused.
PHASE_DRAW = b"one angle from the channels' mean phase function"


def kinds_buffer(kinds) -> np.ndarray:
    """The bake's phase tables, one a kind (shader/ice.wgsl), of (droplets, ice
    or None, rain or None). Without rain there is no third."""
    return phase_buffer(list(kinds if kinds[2] is not None else kinds[:2]))


def require_kinds(field: "FieldOnDevice", kinds) -> None:
    """Raise unless `kinds` (droplets, ice or None, rain or None) are phase
    functions, normalised, and has all that the field is made of."""
    for name, p in zip(("liquid", "ice", "rain"), kinds):
        if p is not None:
            if not isinstance(p, scattering.PhaseFunction):
                raise TypeError(f"{name} is a scattering.PhaseFunction")
            require_normalised(p, name)
    for name, has, p in (("ice", field.has_ice, kinds[1]),
                         ("rain", field.has_rain, kinds[2])):
        if has and p is None:
            raise ValueError(f"the field has a share of {name}: give the "
                             f"{name}'s phase function")


def describe_phase(kinds) -> str:
    """A hash of what the cloud scatters with, (droplets, ice or None, rain or
    None): the tables as the GPU reads them, the albedos, and how the bake draws
    an angle (PHASE_DRAW)."""
    h = hashlib.sha256(kinds_buffer(kinds).tobytes())
    h.update(PHASE_DRAW)
    for p in kinds if kinds[2] is not None else kinds[:2]:
        h.update(b"none" if p is None else
                 np.asarray(p.coalbedo, np.float64).tobytes())
    return h.hexdigest()


def ice_name(ice: Optional["scattering.PhaseFunction"]):
    """Which ice a bake scattered with, for its header: (habit, roughness)
    when `ice` is scattering.ice(habit, roughness)'s tables exactly,
    "custom" for any other tables, None for none."""
    if ice is None:
        return None
    for habit in scattering.HABITS:
        for roughness in scattering.ROUGHNESS:
            named = scattering.ice(habit, roughness)
            if (np.array_equal(named.angles_deg, ice.angles_deg)
                    and np.array_equal(named.values, ice.values)
                    and np.array_equal(named.coalbedo, ice.coalbedo)):
                return (habit, roughness)
    return "custom"


def air_description(air: "atmosphere.Air") -> dict:
    """The air as the bake and the march take it, in plain numbers: the
    molecules' extinction at z = 0 (m^-1) and scale height (m); the haze's
    extinction at z = 0 at its one relative humidity, its scale height, albedo
    and g; and what that extinction was made from, the dry haze's (H_d,
    m^-1) and the relative humidity, so that a light says what it was asked
    for. Raises for a humidity field, which neither takes yet."""
    if not isinstance(air, atmosphere.Air):
        raise TypeError(f"air is an atmosphere.Air; got {type(air).__name__}")
    if np.ndim(air.relative_humidity) != 0:
        raise ValueError("witness takes one relative humidity for the whole "
                         "air; a humidity field is not supported yet")
    return {"rayleigh": [float(v) for v in air.rayleigh],
            "rayleigh_height": float(air.rayleigh_height),
            "haze": float(air.haze_most()),
            "haze_height": float(air.haze_height),
            "haze_albedo": [float(v) for v in air.haze_albedo],
            "haze_g": float(air.haze_g),
            "haze_dry": float(air.haze_dry),
            "relative_humidity": float(air.relative_humidity)}


@dataclass
class BakedLight:
    """The scalar flux of scattered light per cell and channel, from the sun
    (without its unscattered beam) and from the sky, in the units of the
    sun's irradiance (radiance.SUN_IRRADIANCE's W m^-2 um^-1 by default);
    and what it was made for.

    Arrays are (cx, cy, cz[, 3]) over cells of `cell_voxels` voxels a side,
    cell k of an axis covering voxels [k c, (k + 1) c). `*_se` is the
    standard error of each cell's luminance, from the spread between
    rounds. `complete` is False for cells whose flux the walk left
    incomplete (two or more cells from any cloud; shader/lightbake.wgsl);
    the march reads none of them.
    """
    sun: np.ndarray
    sun_se: Optional[np.ndarray]
    sky: Optional[np.ndarray]
    sky_se: Optional[np.ndarray]
    complete: np.ndarray
    cell_voxels: int
    shape: tuple
    bmin: tuple
    bmax: tuple
    periodic: bool
    fingerprint: str
    sun_azimuth: float
    sun_elevation: float
    sun_half_angle_deg: float
    sun_irradiance: tuple
    sky_fingerprint: Optional[str]
    phase: str
    photons: dict
    stats: dict
    # The ice it was baked with (ice_name): (habit, roughness) of
    # scattering.HABITS and ROUGHNESS, "custom" for other tables, None for
    # none. `phase` is the hash of the tables themselves.
    ice: Optional[tuple | str] = None
    # Whether the field had rain, which scatters with scattering.rain().
    rain: bool = False
    # With air (else None): the air as air_description gives it, the clear
    # margin about an open field (m), the profile's level height (m), and
    # the profile itself, (levels, 3) in the units of `sun`, with the
    # standard error of each level's luminance; and its radiance by the
    # direction the light travels, (levels, MU_BINS, PHI_BINS, 3) in the
    # units of `sun` per steradian (each bin's mean). Then the air's grid:
    # its flux (nx, ny, levels, 3), the standard error of each cell's
    # luminance, its columns' size (m) and its low corner (the period's).
    air: Optional[dict] = None
    margin: Optional[float] = None
    level_dz: Optional[float] = None
    profile: Optional[np.ndarray] = None
    profile_se: Optional[np.ndarray] = None
    profile_radiance: Optional[np.ndarray] = None
    air_grid: Optional[np.ndarray] = None
    air_grid_se: Optional[np.ndarray] = None
    air_grid_cell: Optional[tuple] = None
    air_grid_lo: Optional[tuple] = None
    # With air, the floor: None black, else the sea at this wind speed (m/s
    # at 12.5 m). Without air the walk never reaches a floor (None).
    wind_speed: Optional[float] = None
    # What made it: "photons" (LightBaker), or "quick" (quicklight.py), whose
    # `photons` are none and which has no standard errors.
    made_by: str = "photons"

    def require_air(self, air: Optional["atmosphere.Air"]) -> None:
        """Raise unless this light was baked in this air (None: none)."""
        want = None if air is None else air_description(air)
        if want != self.air:
            raise ValueError(f"this light was baked in other air: "
                             f"{self.air}; asked for {want}")

    def require_floor(self, wind_speed: Optional[float]) -> None:
        """Raise unless a march with this floor (None black, else the sea's
        wind speed) may read this light: with air, only on the floor it was
        baked over. A light without air never met a floor; the sea over it
        has none of its light in the cloud."""
        if self.air is None:
            return
        if wind_speed != self.wind_speed:
            def floor(w):
                return "a black floor" if w is None else f"the sea at {w} m/s"
            raise ValueError(f"this light was baked over {floor(self.wind_speed)}; "
                             f"the march asks for {floor(wind_speed)}")

    def require(self, fingerprint: str, sun_azimuth: float,
                sun_elevation: float) -> None:
        """Raise unless this light was baked for this field and this sun."""
        if fingerprint != self.fingerprint:
            raise ValueError(
                "this light was baked for another field (or another box, "
                "tiling, ice or rain): fingerprint "
                f"{self.fingerprint[:12]}..., the field's {fingerprint[:12]}...")
        if (abs(float(sun_azimuth) - self.sun_azimuth) > 1e-6
                or abs(float(sun_elevation) - self.sun_elevation) > 1e-6):
            raise ValueError(
                f"this light was baked for the sun at azimuth "
                f"{self.sun_azimuth} deg, elevation {self.sun_elevation} deg; "
                f"asked for {sun_azimuth}, {sun_elevation}")

    def save(self, path) -> None:
        """An .npz of the arrays and a JSON header of everything else."""
        if self.made_by != "photons":
            raise ValueError("a quick light is not saved: it is made anew "
                             "in less time than a file is read")
        head = {k: v for k, v in dataclasses.asdict(self).items()
                if not isinstance(v, np.ndarray) and v is not None}
        head["format"] = FORMAT
        arrays = {"sun": self.sun, "sun_se": self.sun_se,
                  "complete": self.complete,
                  "header": np.frombuffer(json.dumps(head).encode(), np.uint8)}
        if self.sky is not None:
            arrays["sky"] = self.sky
            arrays["sky_se"] = self.sky_se
        if self.profile is not None:
            arrays["profile"] = self.profile
            arrays["profile_se"] = self.profile_se
            arrays["profile_radiance"] = self.profile_radiance
            arrays["air_grid"] = self.air_grid
            arrays["air_grid_se"] = self.air_grid_se
        with open(path, "wb") as f:
            np.savez(f, **arrays)

    @classmethod
    def load(cls, path) -> "BakedLight":
        with np.load(path) as z:
            head = json.loads(z["header"].tobytes().decode())
            if head.pop("format", None) != FORMAT:
                raise ValueError(f"{path} is not a format-{FORMAT} light bake")
            sky = z["sky"] if "sky" in z else None
            sky_se = z["sky_se"] if "sky_se" in z else None
            for name in ("profile", "profile_se", "profile_radiance",
                         "air_grid", "air_grid_se"):
                head[name] = z[name] if name in z else None
            for name in ("air_grid_cell", "air_grid_lo"):
                if name in head:
                    head[name] = tuple(head[name])
            if isinstance(head.get("ice"), list):
                head["ice"] = tuple(head["ice"])
            return cls(sun=z["sun"], sun_se=z["sun_se"], sky=sky,
                       sky_se=sky_se, complete=z["complete"],
                       shape=tuple(head.pop("shape")),
                       bmin=tuple(head.pop("bmin")),
                       bmax=tuple(head.pop("bmax")),
                       sun_irradiance=tuple(head.pop("sun_irradiance")),
                       sky_fingerprint=head.pop("sky_fingerprint", None),
                       **head)

    def total(self) -> np.ndarray:
        """The sun's flux and the sky's, summed."""
        return self.sun if self.sky is None else self.sun + self.sky


class LightBaker:
    """The bake's pipelines on a FieldOnDevice, and its majorant grid."""

    def __init__(self, field: FieldOnDevice, *,
                 cell_voxels: int = CELL_VOXELS):
        self.field = f = field
        wgpu, d = f.wgpu, f.device
        self.wgpu, self.device = wgpu, d
        nx, ny, nz = f.shape
        c = int(cell_voxels)
        if c < 1:
            raise ValueError(f"cell_voxels is at least 1; got {cell_voxels}")
        if f.periodic and (nx % c or ny % c):
            raise ValueError(f"a tiled field's cells must tile its sides: "
                             f"{nx} x {ny} voxels are not whole cells of {c}")
        self.cell_voxels = c
        self.cell_dims = (-(-nx // c), -(-ny // c), -(-nz // c))
        self.cells = int(np.prod(self.cell_dims))
        if self.cells * 4 > d.limits["max-storage-buffer-binding-size"]:
            raise ValueError(f"{self.cells} cells need more than this "
                             f"device's largest storage binding per channel")
        self.cell_size = tuple(v * c for v in f.voxel)
        self.module = d.create_shader_module(code=shader.specialize(
            shader.assemble("lightbake"), **f.switches()))

        vis = wgpu.ShaderStage.COMPUTE
        uni = {"type": "uniform"}
        rw = {"type": "storage"}
        ro = {"type": "read-only-storage"}

        def layout(*entries):
            return d.create_bind_group_layout(entries=[
                {"binding": b, "visibility": vis, **kind}
                for b, kind in entries])

        self.layouts = {
            "lb_step": layout(
                (0, {"buffer": uni}), (1, {"buffer": rw}), (2, {"buffer": rw}),
                (3, {"buffer": rw}), (4, {"buffer": rw}), (5, {"buffer": rw}),
                (6, {"buffer": rw}), (7, {"buffer": ro}),
                (8, {"texture": {"sample_type": "float",
                                 "view_dimension": "2d"}}),
                (9, {"sampler": {"type": "filtering"}}),
                (17, {"buffer": rw})),
            "lb_pack": layout((2, {"buffer": rw}), (3, {"buffer": rw}),
                              (16, {"buffer": rw})),
            "lb_fold": layout(
                (0, {"buffer": uni}), (3, {"buffer": rw}), (4, {"buffer": rw}),
                (5, {"buffer": rw}), (6, {"buffer": rw}), (10, {"buffer": rw}),
                (11, {"buffer": rw}), (12, {"buffer": rw}),
                (13, {"buffer": rw})),
        }
        self.pipelines = {
            name: d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, f.empty_layout, lay]),
                compute={"module": self.module, "entry_point": name})
            for name, lay in self.layouts.items()}

        self.params_buf = d.create_buffer(
            size=params_layout().nbytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.sky_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="clamp-to-edge",
            mag_filter="linear", min_filter="linear")
        storage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                   | wgpu.BufferUsage.COPY_DST)
        self.storage_usage = storage
        self.majorant_buf = d.create_buffer(size=self.cells * 4, usage=storage)
        # Reading it waits for the device (on_submitted_work_done_sync is
        # broken in this wgpu-py).
        self._fence = d.create_buffer(size=4, usage=storage)
        self.empty_fraction = None
        # Each cell's majorant, or minus its empty reach (the head of
        # shader/lightbake.wgsl): bricks.wgsl's grid, the cells its bricks.
        if f.nested:
            # The nest's boxes, for the bricks it stands in.
            f.write_uniforms(0.0, 90.0)
        BrickBuilder(d, periodic=f.periodic,
                     scene=f if f.nested else None).build(
            f.store, self.cell_voxels, majorant_buf=self.majorant_buf)
        self._wait()

    # -- plumbing -----------------------------------------------------------

    def _params(self) -> np.ndarray:
        """A parameter block with the field's rows filled."""
        return field_params(self.cell_dims, self.cell_size, self.cells,
                            self.cell_voxels)

    def _group(self, name, resources: dict):
        entries = []
        for b, res in resources.items():
            if isinstance(res, self.wgpu.GPUBuffer):
                res = {"buffer": res, "offset": 0, "size": res.size}
            elif isinstance(res, self.wgpu.GPUTexture):
                res = res.create_view()
            entries.append({"binding": b, "resource": res})
        return self.device.create_bind_group(layout=self.layouts[name],
                                             entries=entries)

    def _per_cell(self, enc, name, group, scene_group):
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipelines[name])
        cp.set_bind_group(0, scene_group)
        cp.set_bind_group(1, self.field.empty_group)
        cp.set_bind_group(2, group)
        cp.dispatch_workgroups(math.ceil(min(self.cells, ROW) / WORKGROUP),
                               math.ceil(self.cells / ROW), 1)
        cp.end()

    def _write_params(self, p: np.ndarray) -> None:
        self.device.queue.write_buffer(self.params_buf, 0, p.tobytes())

    def _wait(self) -> None:
        """Return when the device has finished what was submitted; raise if
        it has not within WAIT_LIMIT_S."""
        read_waiting(self.device.queue, self._fence)

    def _read(self, buf, dtype) -> np.ndarray:
        return np.frombuffer(read_waiting(self.device.queue, buf), dtype)

    # -- the majorant grid --------------------------------------------------

    def majorants(self) -> np.ndarray:
        """The majorant grid as the walk reads it, (cx, cy, cz) float32: a
        majorant (m^-1), or minus the empty reach."""
        return self._read(self.majorant_buf, np.float32).reshape(
            self.cell_dims).copy()

    def cell_volumes(self) -> np.ndarray:
        """Each cell's volume inside the box (m^3), (cx, cy, cz)."""
        f = self.field
        lengths = []
        for k, n in enumerate(self.cell_dims):
            lo = f.bmin[k] + np.arange(n) * self.cell_size[k]
            hi = np.minimum(lo + self.cell_size[k], f.bmax[k])
            if k == 2 and f.uneven:
                faces = f.cell_faces_z(self.cell_voxels, n)
                lo, hi = faces[:-1], np.minimum(faces[1:], f.bmax[2])
            lengths.append(hi - lo)
        return (lengths[0][:, None, None] * lengths[1][None, :, None]
                * lengths[2][None, None, :])

    def _grid_clear(self, dims, cell, lo, dz) -> np.ndarray:
        """The clear volume of each of the air's grid cells (m^3), dims:
        its volume less its overlap with the cells of the box that have
        cloud (majorant above 0), which add nothing to the grid; the rest
        of the air's light is tallied where it was flown (lb_profile)."""
        f = self.field
        bounds = []
        for k, n in enumerate(self.cell_dims):
            a = f.bmin[k] + np.arange(n) * self.cell_size[k]
            b = a + self.cell_size[k]
            if k == 2 and f.uneven:
                faces = f.cell_faces_z(self.cell_voxels, n)
                a, b = faces[:-1], faces[1:]
            bounds.append((a, np.minimum(b, f.bmax[k])))
        edges = [lo[0] + np.arange(dims[0] + 1) * cell[0],
                 lo[1] + np.arange(dims[1] + 1) * cell[1],
                 np.arange(dims[2] + 1) * dz]
        # Each axis's overlaps (m), cells by the grid's bins.
        overlap = [np.clip(np.minimum(b[:, None], e[None, 1:])
                           - np.maximum(a[:, None], e[None, :-1]), 0.0, None)
                   for (a, b), e in zip(bounds, edges)]
        cloudy = (self.majorants() > 0).astype(np.float32)
        t = np.tensordot(cloudy, overlap[2].astype(np.float32), ([2], [0]))
        t = np.tensordot(t.astype(np.float64), overlap[1], ([1], [0]))
        t = np.tensordot(t, overlap[0], ([0], [0]))       # (gz, gy, gx)
        clear = cell[0] * cell[1] * dz - t.transpose(2, 1, 0)
        return np.maximum(clear, 0.0)

    def _shadow_area(self, d: np.ndarray) -> float:
        """The box's shadow on a plane normal to the beam direction d."""
        ext = np.subtract(self.field.bmax, self.field.bmin)
        faces = np.array((ext[1] * ext[2], ext[0] * ext[2], ext[0] * ext[1]))
        if self.field.periodic:
            return float(faces[2] * abs(d[2]))
        return float(np.dot(faces, np.abs(d)))

    @staticmethod
    def _profile(rounds: np.ndarray, levels: int, level_dz: float,
                 per_weight: float, period) -> tuple:
        """The air's profile from each round's summed counters (rounds,
        3 levels MU_BINS PHI_BINS + LEVEL_TAIL), in weight metres: the flux
        per level (levels, 3), its luminance's standard error, the radiance
        by direction (levels, MU_BINS, PHI_BINS, 3), and what left the
        column, per unit of the period's area (the sun's irradiance on the
        ground plane goes in: these, and what the cloud and haze absorb, add
        up to it). `per_weight` is the irradiance-times-area one unit of
        weight a photon stands for."""
        n = rounds.shape[0]
        area = float(period[0] * period[1])
        words = 3 * levels * MU_BINS * PHI_BINS
        bins = rounds[:, :words].reshape(n, levels, MU_BINS, PHI_BINS, 3) * (
            per_weight / (area * level_dz))
        flux = bins.sum(axis=(2, 3))
        mean = flux.mean(axis=0)
        lum = flux @ LUM
        se = lum.std(axis=0, ddof=1) / math.sqrt(n)
        # Every bin has the same solid angle.
        radiance = bins.mean(axis=0) * (MU_BINS * PHI_BINS / (4 * math.pi))
        tail = rounds[:, words:].mean(axis=0) * per_weight / (
            area * level_dz)
        leaving = {"top": tail[0:3].tolist(), "floor": tail[3:6].tolist(),
                   "wall": tail[6:9].tolist(), "sea": tail[9:12].tolist()}
        return (mean.astype(np.float32), se.astype(np.float32),
                radiance.astype(np.float32), leaving)

    def bake(self, *, sun_azimuth: float, sun_elevation: float,
             sun_irradiance, liquid: "scattering.PhaseFunction",
             ice: Optional["scattering.PhaseFunction"] = None,
             rain: Optional["scattering.PhaseFunction"] = None,
             sky: Optional[np.ndarray] = None,
             air: Optional["atmosphere.Air"] = None,
             margin: Optional[float] = None,
             level_dz: float = LEVEL_DZ, levels: int = LEVELS,
             grid_m: float = GRID_M, photons: int = 10_000_000, sky_photons: Optional[int] = None,
             rounds: int = 8, lanes: int = DEFAULT_LANES, seed: int = 0,
             weight_roulette: float = 0.1,
             sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG,
             band0_only: bool = False, wind_speed: Optional[float] = None,
             progress=None) -> BakedLight:
        """Walk `photons` photons from the sun and `sky_photons` (default
        the same) from the sky, in `rounds` rounds of equal size, and return
        the flux they leave.

        `sun_irradiance` is the sun's irradiance per channel on a plane
        facing it; the flux comes out in its units. `sky` is the sky's
        radiance over the upper hemisphere (rows from the horizon to the
        zenith, columns in azimuth from +y toward +x), in the same units per
        steradian; None bakes the sun alone.

        `air` puts the field in an atmosphere.Air instead (one relative
        humidity), above a floor at z = 0, black unless `wind_speed` (m/s at
        12.5 m, WIND_RANGE_M_S) makes it the path tracer's sea, which the
        march must then draw at the same wind (BakedLight.require_floor): the sun's irradiance is
        then the one above the air, there is no sky table, and the walk is
        the column (the head of shader/lightbake.wgsl). An open field then
        needs `margin`, the clear air kept about it on every side (m); a
        tiled one has none. The air's profile has `levels` levels of
        `level_dz` metres from the floor, and its grid columns about
        `grid_m` wide. `liquid`, `ice` and `rain` are what the cloud
        scatters with; the last two are needed by a field with a share of
        them. `band0_only` (a test) tallies the sun's
        unscattered beam instead, each photon ending at its first real
        collision.
        """
        f, d, wgpu = self.field, self.device, self.wgpu
        if rounds < 2:
            raise ValueError("rounds is at least 2: the noise is their spread")
        kinds = liquid, ice, rain
        require_kinds(f, kinds)
        if f.periodic and sun_elevation <= 0:
            raise ValueError("a tiled field needs the sun above the horizon")
        e = np.asarray(sun_irradiance, np.float64)
        if e.shape != (3,) or np.any(e < 0) or not np.all(np.isfinite(e)):
            raise ValueError("sun_irradiance is three finite non-negative "
                             "numbers")
        air_desc = None
        if air is not None:
            air_desc = air_description(air)
            if sky is not None:
                raise ValueError("with air the sky is the air's: give no sky "
                                 "table")
            if band0_only:
                raise ValueError("band0_only is a test without air")
            if f.bmin[2] < 0:
                raise ValueError("the air stands on the floor at z = 0: the "
                                 "box must be above it")
            if sun_elevation <= 0:
                raise ValueError("with air the sun must be above the horizon")
            if f.periodic:
                if margin not in (None, 0, 0.0):
                    raise ValueError("a tiled field has no margin")
                margin = 0.0
            elif margin is None or not margin >= 0:
                raise ValueError("an open field in air needs margin=, the "
                                 "clear air about it (m)")
            if not (level_dz > 0 and int(levels) >= 1):
                raise ValueError("level_dz > 0 and levels >= 1")
        elif margin is not None:
            raise ValueError("margin is for a field in air")
        if wind_speed is not None:
            if air is None:
                raise ValueError("the sea is under the air: without air the "
                                 "walk never reaches the floor")
            lo, hi = WIND_RANGE_M_S
            if not lo <= wind_speed <= hi:
                raise ValueError(
                    f"the sea needs a wind speed from {lo:.2f} to {hi} m/s "
                    f"(WIND_RANGE_M_S); got {wind_speed}")
        sky_photons = photons if sky_photons is None else sky_photons
        work = {"sun": int(photons)}
        sky_tex, sky_fp = f.dummy_2d, None
        if sky is not None and not band0_only:
            table = np.asarray(sky, np.float64)
            if table.ndim != 3 or table.shape[2] != 3 or table.shape[0] < 2:
                raise ValueError("the sky table is (rows >= 2, columns, 3)")
            if not np.all(np.isfinite(table)) or np.any(table < 0):
                raise ValueError("the sky table must be finite and "
                                 "non-negative")
            texels = np.zeros(table.shape[:2] + (4,), np.float16)
            texels[..., :3] = table
            rows, cols = table.shape[:2]
            sky_tex = f.texture((cols, rows, 1), "2d", "rgba16float", texels,
                                cols * 8)
            sky_fp = hashlib.sha256(texels.tobytes()).hexdigest()
            work["sky"] = int(sky_photons)
        for name, n in work.items():
            if n < rounds or n % rounds:
                raise ValueError(f"{name} photons ({n}) must be a positive "
                                 f"multiple of rounds ({rounds})")
            if n // rounds > MAX_ROUND_PHOTONS or n > 1 << 32:
                raise ValueError(f"{name}: at most {MAX_ROUND_PHOTONS} "
                                 f"photons a round and 2^32 in all")

        phase_buf = d.create_buffer_with_data(
            data=kinds_buffer(kinds), usage=wgpu.BufferUsage.STORAGE)
        f.write_uniforms(sun_azimuth, sun_elevation)
        scene = f.scene_group(
            surface=None if wind_speed is None else "ocean")

        toward = sun_direction(sun_azimuth, sun_elevation)
        e_ref = float(e @ LUM)
        if e_ref <= 0:
            raise ValueError("the sun's irradiance has no luminance")
        area = {"sun": self._shadow_area(-toward)}
        ext = np.subtract(f.bmax, f.bmin)
        area["sky"] = float(ext[0] * ext[1])
        if air is not None:
            period = ext[:2] + 2.0 * margin
            domain_lo = np.asarray(f.bmin[:2]) - margin
            # Sun photons start over the period: its area across the beam.
            area["sun"] = float(period[0] * period[1] * toward[2])
            if not grid_m > 0:
                raise ValueError("grid_m is a width (m), more than 0")
            grid_xy = [int(min(max(round(v / grid_m), 1), GRID_MAX))
                       for v in period]
            grid_cell = period / np.asarray(grid_xy)
            grid_dims = (*grid_xy, int(min(levels, math.ceil(
                (f.bmax[2] + GRID_HEADROOM_M) / level_dz))))
        if area["sun"] <= 0:
            raise ValueError("the sun casts no shadow of the box")
        volumes = self.cell_volumes()
        # The tally's headroom is set by the largest cell.
        cell_volume = (float(volumes.max()) if f.uneven
                       else float(np.prod(self.cell_size)))

        block = bake_params(
            cell_dims=self.cell_dims, cell_size=self.cell_size,
            cells=self.cells, cell_voxels=self.cell_voxels,
            sun_irradiance=e, liquid_coalbedo=liquid.coalbedo,
            ice_coalbedo=ice.coalbedo if ice is not None else None,
            rain_coalbedo=rain.coalbedo if rain is not None else None,
            mixed=f.shares_tex is not None, seed=seed, band0_only=band0_only,
            weight_roulette=weight_roulette,
            sun_half_angle_deg=sun_half_angle_deg, sky_area=area["sky"],
            sun_area=area["sun"],
            air=None if air is None else {
                "desc": air_desc, "margin": margin, "period": period,
                "domain_lo": domain_lo, "level_dz": level_dz,
                "levels": int(levels), "grid_cell": grid_cell,
                "grid_dims": grid_dims},
            wind_speed=wind_speed)
        n_levels = int(levels) if air is not None else 0
        level_words = profile_words(n_levels)

        lanes = max(math.ceil(lanes / WORKGROUP), 1) * WORKGROUP
        lane_bufs = [d.create_buffer(size=lanes * LANE_NBYTES,
                                     usage=self.storage_usage)
                     for _ in range(2)]
        status = d.create_buffer(size=STATUS_NBYTES, usage=self.storage_usage)
        # A cell's three counters lie side by side in one of the three
        # (shader/lightbake.wgsl).
        tally = [d.create_buffer(size=-(-self.cells // 3) * 12,
                                 usage=self.storage_usage) for _ in range(3)]
        sums = [d.create_buffer(size=self.cells * 4, usage=self.storage_usage)
                for _ in range(4)]
        # The air's grid follows the profile's words in the same buffer.
        grid_cells = int(np.prod(grid_dims)) if air is not None else 0
        n_grid_levels = grid_dims[2] if air is not None else 0
        level_buf = d.create_buffer(
            size=4 * max(level_words + 3 * grid_cells, 1),
            usage=self.storage_usage)
        step_groups = [self._group("lb_step", {
            0: self.params_buf, 1: self.majorant_buf, 2: buf, 3: status,
            4: tally[0], 5: tally[1], 6: tally[2], 7: phase_buf,
            8: sky_tex, 9: self.sky_sampler, 17: level_buf})
            for buf in lane_bufs]
        pack_groups = [self._group("lb_pack", {
            2: lane_bufs[k], 3: status, 16: lane_bufs[1 - k]})
            for k in range(2)]
        fold_group = self._group("lb_fold", {
            0: self.params_buf, 3: status, 4: tally[0], 5: tally[1],
            6: tally[2], 10: sums[0], 11: sums[1], 12: sums[2], 13: sums[3]})

        out, stats = {}, {"lanes": 0, "cell_voxels": self.cell_voxels}
        zero = np.zeros(1, np.uint32).tobytes()
        try:
            for source, total in work.items():
                per_round = total // rounds
                # Integers per weight metre: a cell at UNIT_HEADROOM times
                # the reference irradiance reaches UNIT_TARGET in a round.
                # The sum a cell gets in a round is flux / E_ref x its volume
                # x photons / the source's area, in weight metres.
                unit = UNIT_TARGET / (UNIT_HEADROOM * cell_volume * per_round
                                      / area[source])
                units = []
                level_unit = UNIT_TARGET * LEVEL_COPIES / (
                    per_round * LEVEL_HEADROOM_M)
                level_rounds = []
                # As the profile's: a level's cell reaches UNIT_TARGET when
                # the photons' track through the level averages
                # LEVEL_HEADROOM_M, spread over its columns.
                grid_unit = UNIT_TARGET * max(
                    grid_cells // max(n_grid_levels, 1), 1) / (
                    per_round * LEVEL_HEADROOM_M)
                grid_sum = np.zeros((max(grid_cells, 1), 3))
                grid_sq = np.zeros(max(grid_cells, 1))
                enc = d.create_command_encoder()
                for buf in sums:
                    enc.clear_buffer(buf)
                d.queue.submit([enc.finish()])
                batch = BatchSize(budget_s=SUBMIT_BUDGET_S, lanes_most=lanes,
                                  workgroup=WORKGROUP, steps_most=STEPS)
                dispatches, events = 0, 0
                violations, cut, largest = 0, 0, 0
                t_start = time.perf_counter()
                for r in range(rounds):
                    units.append(unit)
                    batch.begin_round()
                    words_now = round_params(
                        block, source=source, per_round=per_round,
                        first=r * per_round, unit=unit,
                        level_unit=level_unit, grid_unit=grid_unit,
                        steps=batch.steps)
                    self._write_params(words_now)
                    cur = 0
                    enc = d.create_command_encoder()
                    enc.clear_buffer(lane_bufs[cur])
                    enc.clear_buffer(status)
                    enc.clear_buffer(level_buf)
                    d.queue.submit([enc.finish()])
                    # The lanes that have had a dispatch, and those that get
                    # the next.
                    begun = stepped = batch.lanes
                    spare_lanes, got = 0, 0
                    while got < per_round:
                        t0 = time.perf_counter()
                        enc = d.create_command_encoder()
                        cp = enc.begin_compute_pass()
                        cp.set_pipeline(self.pipelines["lb_step"])
                        cp.set_bind_group(0, scene)
                        cp.set_bind_group(1, f.empty_group)
                        cp.set_bind_group(2, step_groups[cur])
                        for _ in range(batch.dispatches):
                            cp.dispatch_workgroups(
                                math.ceil(stepped / WORKGROUP), 1, 1)
                        cp.end()
                        d.queue.submit([enc.finish()])
                        words = self._read(status, np.uint32)
                        resting, got = int(words[1]), int(words[2])
                        dispatches += batch.dispatches
                        stats["lanes"] = max(stats["lanes"], begun)
                        took = time.perf_counter() - t0
                        if progress is not None:
                            progress(source, r * per_round + got, total,
                                     time.perf_counter() - t_start)
                        batch.took(took, all_flying=resting == 0)
                        if resting == 0:
                            begun = stepped = batch.lanes
                        if batch.steps != words_now.view(np.uint32)[3]:
                            words_now.view(np.uint32)[3] = batch.steps
                            self._write_params(words_now)
                        flying = begun + spare_lanes - resting
                        if (got < per_round and stepped > PACK_FLOOR
                                and flying <= PACK_SHARE * stepped):
                            d.queue.write_buffer(status, 20, zero)
                            enc = d.create_command_encoder()
                            enc.clear_buffer(lane_bufs[1 - cur])
                            cp = enc.begin_compute_pass()
                            cp.set_pipeline(self.pipelines["lb_pack"])
                            cp.set_bind_group(0, scene)
                            cp.set_bind_group(1, f.empty_group)
                            cp.set_bind_group(2, pack_groups[cur])
                            cp.dispatch_workgroups(
                                math.ceil(stepped / WORKGROUP), 1, 1)
                            cp.end()
                            d.queue.submit([enc.finish()])
                            packed = int(self._read(status, np.uint32)[5])
                            if packed != flying:
                                raise RuntimeError(
                                    f"packed {packed} lanes where {flying} "
                                    f"were in flight")
                            cur = 1 - cur
                            # Lanes past the packed ones are zero, LB_NEW:
                            # each finds the tickets gone and rests.
                            stepped = math.ceil(packed / WORKGROUP) * WORKGROUP
                            spare_lanes += stepped - packed
                    enc = d.create_command_encoder()
                    self._per_cell(enc, "lb_fold", fold_group, scene)
                    d.queue.submit([enc.finish()])
                    words = self._read(status, np.uint32)
                    if words[10] != self.cells:
                        # A job the driver ends part-way is reported done.
                        raise RuntimeError(
                            f"{int(words[10])} of the {self.cells} cells "
                            f"were folded in round {r} of the {source}'s "
                            f"bake (lightbake.wgsl lb_fold); the result is "
                            f"void")
                    if words[3]:
                        raise RuntimeError(
                            f"{int(words[3])} tally counters wrapped in "
                            f"round {r} of the {source}'s bake (unit "
                            f"{unit:.4g}); the result is void")
                    require_room(words[9], f"round {r} of the {source}'s bake")
                    events += int(words[6]) + (int(words[7]) << 32)
                    violations += int(words[4])
                    cut += int(words[8])
                    if cut > CUT_SHARE_MAX * total:
                        raise RuntimeError(
                            f"{cut} of the {source}'s {total} photons were "
                            f"still in flight after the most steps one may "
                            f"take (lightbake.wgsl LB_MAX_EVENTS), by round "
                            f"{r}; the result is void")
                    largest = max(largest, int(words[9]))
                    if words[9] > UNIT_CEILING:
                        unit *= UNIT_TARGET / float(words[9])
                    if n_levels:
                        both = self._read(level_buf, np.uint32)
                        counts = both[:level_words].reshape(LEVEL_COPIES, -1)
                        top = int(counts.max())
                        require_room(both.max(), f"the air's light in round "
                                                 f"{r} of the {source}'s bake")
                        level_rounds.append(
                            counts.astype(np.float64).sum(axis=0) / level_unit)
                        if top > UNIT_CEILING or 0 < top < UNIT_TARGET / 64:
                            level_unit *= UNIT_TARGET / float(top)
                        counts = both[level_words:].reshape(grid_cells, 3)
                        top = int(counts.max())
                        one = counts.astype(np.float64) / grid_unit
                        grid_sum += one
                        grid_sq += (one @ LUM) ** 2
                        if top > UNIT_CEILING or 0 < top < UNIT_TARGET / 64:
                            grid_unit *= UNIT_TARGET / float(top)
                seconds = time.perf_counter() - t_start
                s = [self._read(buf, np.float32).astype(np.float64).reshape(
                    self.cell_dims) for buf in sums]
                rgb = np.stack(s[:3], axis=-1)
                # Weight metres to flux: E_ref x area / (photons x volume).
                conv = e_ref * area[source] / (per_round * volumes)
                flux = rgb / rounds * conv[..., None]
                lum_mean = (rgb @ LUM) / rounds
                var = np.maximum(s[3] / rounds - lum_mean ** 2, 0.0) \
                    * rounds / (rounds - 1)
                se = np.sqrt(var / rounds) * conv
                out[source] = (flux.astype(np.float32), se.astype(np.float32))
                if n_levels and source == "sun":
                    per_weight = e_ref * area[source] / per_round
                    out["air"] = self._profile(
                        np.stack(level_rounds), n_levels, level_dz,
                        per_weight, period)
                    # The grid: weight metres over each cell's clear
                    # volume to flux, the mean over rounds and the standard
                    # error of its luminance. A cell with less than
                    # GRID_CLEAR_MIN of it clear takes the profile's flux.
                    clear = self._grid_clear(grid_dims, grid_cell, domain_lo,
                                             level_dz).reshape(-1)
                    full = grid_cell[0] * grid_cell[1] * level_dz
                    seen = clear >= GRID_CLEAR_MIN * full
                    conv = np.where(seen, per_weight / np.maximum(clear, 1.0),
                                    0.0)
                    mean = grid_sum / rounds
                    var = np.maximum(grid_sq / rounds - (mean @ LUM) ** 2,
                                     0.0) * rounds / (rounds - 1)
                    flux = mean * conv[:, None]
                    level = np.broadcast_to(
                        out["air"][0][None, None, :grid_dims[2]],
                        (*grid_dims, 3)).reshape(-1, 3)
                    flux[~seen] = level[~seen]
                    out["grid"] = (
                        flux.reshape(*grid_dims, 3).astype(np.float32),
                        (np.sqrt(var / rounds) * conv).reshape(
                            grid_dims).astype(np.float32))
                stats[source] = {
                    "photons": total, "rounds": rounds, "seconds": seconds,
                    "events": events, "dispatches": dispatches,
                    "violations": violations, "cut": cut,
                    "largest_counter": largest,
                    "units": [float(v) for v in units]}
        finally:
            for buf in (*lane_bufs, status, *tally, *sums, phase_buf,
                        level_buf):
                buf.destroy()

        majorant = self.majorants()
        sky_flux, sky_se = out.get("sky", (None, None))
        profile, profile_se, profile_radiance = None, None, None
        grid, grid_se = out.get("grid", (None, None))
        if "air" in out:
            profile, profile_se, profile_radiance, leaving = out["air"]
            stats["sun"]["leaving"] = leaving
        return BakedLight(
            sun=out["sun"][0], sun_se=out["sun"][1], sky=sky_flux,
            sky_se=sky_se, complete=majorant >= 0,
            cell_voxels=self.cell_voxels, shape=f.shape, bmin=f.bmin,
            bmax=f.bmax, periodic=f.periodic, fingerprint=f.fingerprint,
            sun_azimuth=float(sun_azimuth), sun_elevation=float(sun_elevation),
            sun_half_angle_deg=float(sun_half_angle_deg),
            sun_irradiance=tuple(float(v) for v in e),
            sky_fingerprint=sky_fp,
            phase=describe_phase(kinds), ice=ice_name(ice),
            rain=rain is not None,
            photons={k: int(v) for k, v in work.items()},
            stats=dict(stats, band0_only=bool(band0_only),
                       weight_roulette=float(weight_roulette), seed=int(seed)),
            air=air_desc, margin=None if air is None else float(margin),
            level_dz=None if air is None else float(level_dz),
            profile=profile, profile_se=profile_se,
            profile_radiance=profile_radiance, air_grid=grid,
            air_grid_se=grid_se,
            air_grid_cell=None if air is None else tuple(
                float(v) for v in grid_cell),
            air_grid_lo=None if air is None else tuple(
                float(v) for v in domain_lo),
            wind_speed=None if wind_speed is None else float(wind_speed))
