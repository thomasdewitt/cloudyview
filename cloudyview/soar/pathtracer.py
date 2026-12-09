"""The path tracer's wgpu host: shader/pathtrace.wgsl on a device.

The shader file says what is traced and how. This host uploads what it reads
(the field and the majorant grid made from it, the phase table, the sky
table), steps it until every pixel has its samples, and reads the sums back.
It takes the same SceneState and ViewState as SoarRenderer, packed into the
same uniform block, so a view is the same view in both.
"""

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import shader
from .renderer import write_r16_volume
from .surfaces import (SURFACE_DIRS, SURFACE_FORMAT_CHANNELS,
                       SURFACE_TILE_SCHEMAS, decode_surface_level,
                       surface_level_files)
from .uniforms import UNIFORM_NBYTES, SceneState, ViewState, pack_uniforms

# Bytes of the shader's Lane and PathParams structs, and the film's words
# per pixel (PT_PIXEL_WORDS) with the units of its fixed-point sums.
LANE_NBYTES = 128
PARAMS_NBYTES = 192
PIXEL_WORDS = 16
RADIANCE_UNITS = 2.0 ** 28
SQUARE_UNITS = 2.0 ** 30
STATUS_NBYTES = 24

# The shader's workgroup, in lanes.
WORKGROUP = 64
# Lanes when the caller does not say: paths in flight at once. More than
# the GPU has threads to run, so that it is never short of work, and few
# enough that their state (128 bytes each) is small.
DEFAULT_LANES = 1 << 20
# How far along a ray the sea reaches when the caller does not say (m). Far
# enough that what lies beyond it, a sliver under the horizon where the
# shader shows the horizon's sky, is under a thousandth of a radian from
# any cloud, and near enough that a float32 position there still means
# something.
DEFAULT_SEA_RANGE_M = 1e7
# The most tickets in one round. The ticket counter is 32 bits and every
# lane runs it one past the end.
MAX_ROUND_TICKETS = 1 << 31
# How long one submitted batch of dispatches should take (s). macOS's GPU
# watchdog kills a command buffer that runs too long, and the status is read
# between batches.
SUBMIT_BUDGET_S = 0.25
# pt_guide's dispatch row, in corners (the shader's PT_GUIDE_ROW), and its
# marching step in voxels of the field's finest axis.
GUIDE_ROW = 262144
GUIDE_STEP_VOXELS = 0.5
# The tail (the top of pathtrace.wgsl): the lanes in flight are packed
# together when no more than this share of those being stepped still are,
# and not below this many.
PACK_SHARE = 0.5
PACK_FLOOR = 4096
# Rows of a phase table's index (the shader's PT_PHASE_BINS).
PHASE_BINS = 1024
# The sun's angular radius (degrees).
SUN_HALF_ANGLE_DEG = 0.2665
LUM = np.array((0.2126, 0.7152, 0.0722))


def brick_majorant(sigma: np.ndarray, brick: int,
                   periodic: bool = False) -> np.ndarray:
    """An upper bound of the trilinearly read field over each brick.

    `sigma` is (nx, ny, nz); the result is (ceil(nx / brick), ...). Brick k
    of an axis covers cell-edge coordinates [k brick, (k + 1) brick]. A
    trilinear read at a point there mixes the cells from k brick - 1 to
    (k + 1) brick inclusive, one cell beyond the brick's own on each side,
    so the bound is the maximum over the brick dilated by one cell. The
    shader's taper at the box edge only lowers a read. A maximum over a box
    is the maxima along each axis in turn.

    `periodic`: the field repeats along x and y, so a brick at a side also
    reads the cells across the seam.
    """
    out = sigma
    for axis in np.argsort(sigma.shape)[::-1]:
        a = np.moveaxis(out, axis, 0)
        n = a.shape[0]
        starts = np.arange(-(-n // brick)) * brick
        core = np.maximum.reduceat(a, starts, axis=0)
        if periodic and axis < 2:
            before = a[(starts - 1) % n]
            after = a[(starts + brick) % n]
        else:
            before = a[np.maximum(starts - 1, 0)]
            after = a[np.minimum(starts + brick, n - 1)]
        out = np.moveaxis(np.maximum(core, np.maximum(before, after)),
                          0, axis)
    return out


def empty_reach(occupied: np.ndarray, cap: int = 32,
                periodic: bool = False) -> np.ndarray:
    """For each empty brick, how many bricks beyond it are empty too.

    The result at an empty brick is the largest r <= cap such that every
    brick within r of it (in each axis: a cube of 2 r + 1 bricks a side) is
    empty, bricks outside the grid counting as empty. It is one less than
    the brick's chessboard distance to the nearest occupied brick, found by
    growing the occupied set one brick at a time; the growth of a cube is
    the growth along each axis in turn. Occupied bricks get 0.

    `periodic`: the grid repeats along x and y, so the bricks beyond a side
    are those of the opposite side, and only those above and below the
    grid count as empty.
    """
    reach = np.zeros(occupied.shape, np.uint8)
    grown = occupied.copy()
    undecided = ~occupied
    for k in range(1, cap + 1):
        for axis in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            step = grown.copy()
            step[tuple(lo)] |= grown[tuple(hi)]
            step[tuple(hi)] |= grown[tuple(lo)]
            if periodic and axis < 2:
                first = [slice(None)] * 3
                last = [slice(None)] * 3
                first[axis], last[axis] = 0, -1
                step[tuple(first)] |= grown[tuple(last)]
                step[tuple(last)] |= grown[tuple(first)]
            grown = step
        reach[grown & undecided] = k - 1
        undecided &= ~grown
        if not undecided.any():
            break
    reach[undecided] = cap
    return reach


def phase_table(one_minus_mu, values) -> np.ndarray:
    """One of the shader's phase tables, from samples of a phase function.

    `one_minus_mu` are the nodes, 1 - cos(scattering angle), rising from 0
    (forward) to 2 (backward) at any spacing; `values` are the function
    there, in any units. It is linear in the cosine between nodes. Returns
    (nodes, 4) float32: the node, the function normalised to integrate to 1
    over the sphere, its integral from the first node, and a spare.
    """
    x = np.asarray(one_minus_mu, np.float64)
    v = np.asarray(values, np.float64)
    if x.ndim != 1 or x.shape != v.shape or x.size < 2:
        raise ValueError("a phase table is two or more nodes and as many "
                         "values")
    if abs(x[0]) > 1e-12 or abs(x[-1] - 2.0) > 1e-9 or np.any(np.diff(x) <= 0):
        raise ValueError("a phase table's nodes rise from 1 - cos = 0 "
                         "(forward) to 2 (backward)")
    if np.any(v < 0) or not np.any(v > 0) or not np.all(np.isfinite(v)):
        raise ValueError("phase function values are finite, non-negative "
                         "and not all zero")
    cells = 2.0 * math.pi * 0.5 * (v[1:] + v[:-1]) * np.diff(x)
    total = cells.sum()
    cdf = np.concatenate(([0.0], np.cumsum(cells) / total))
    cdf[-1] = 1.0
    out = np.zeros((x.size, 4), np.float32)
    out[:, 0], out[:, 1], out[:, 2] = x, v / total, cdf
    return out


def phase_index(table: np.ndarray, bins: Optional[int] = None) -> np.ndarray:
    """A phase table's index (the shader's binding 4): (bins, 4) float32.

    Row j brackets, by node number, every node position with
    j <= bins sqrt((1 - mu) / 2) < j + 1 (columns 0 and 1) and every value
    of the cumulative column with j <= bins c < j + 1 (columns 2 and 3).
    The brackets are a hair wider than their bins, so that the shader's
    float32 arithmetic cannot put a value outside its bin's bracket.
    """
    bins = PHASE_BINS if bins is None else bins
    n = table.shape[0]
    edges = np.arange(bins + 1) / bins
    hair = 1e-6
    out = np.zeros((bins, 4), np.float32)
    columns = (np.sqrt(0.5 * table[:, 0].astype(np.float64)),
               table[:, 2].astype(np.float64))
    for k, column in enumerate(columns):
        lo = np.searchsorted(column, edges[:-1] - hair, side="right") - 1
        hi = np.searchsorted(column, edges[1:] + hair, side="left")
        lo = np.clip(lo, 0, n - 2)
        out[:, 2 * k] = lo
        out[:, 2 * k + 1] = np.clip(hi, lo + 1, n - 1)
    return out


def phase_table_from_angles(angles_deg, values) -> np.ndarray:
    """phase_table() for a function tabulated by scattering angle, rising
    from 0 degrees (forward) to 180."""
    a = np.radians(np.asarray(angles_deg, np.float64))
    # 1 - cos(a) as 2 sin^2(a / 2): exact where the forward peak is.
    return phase_table(2.0 * np.sin(0.5 * a) ** 2, values)


def phase_table_from_cosines(values) -> np.ndarray:
    """phase_table() for values evenly spaced in the scattering cosine from
    -1 (backward) to 1 (forward): Mitsuba's `tabphase` reading."""
    v = np.asarray(values, np.float64)[::-1]
    return phase_table(np.linspace(0.0, 2.0, v.size), v)


@dataclass
class PathTraceResult:
    """One render: per-pixel means and what it took."""
    mean: np.ndarray            # (h, w, 3) float64, linear radiance
    samples: np.ndarray         # (h, w) finished samples
    luminance_se: np.ndarray    # (h, w) standard error of the mean luminance
    scatterings: np.ndarray     # (h, w) scattering events, all samples
    path_tentatives: np.ndarray     # (h, w) tentative collisions, path rays
    shadow_tentatives: np.ndarray   # (h, w) tentative collisions, shadow rays
    violations: int             # reads above their majorant; must be 0
    seconds: float              # wall time of the stepping
    dispatches: int
    steps: int                  # tracker steps, all lanes
    lanes: int
    complete: bool              # every pixel has all its samples


class PathTracer:
    """A device, the path tracer's module, and one uploaded scene."""

    def __init__(self, *, device=None, periodic: bool = False):
        """`periodic`: the field repeats without end along x and y (the top
        of pathtrace.wgsl); a scene rendered must say the same."""
        self.periodic = bool(periodic)
        import wgpu                                    # local: GPU only on use
        self.wgpu = wgpu
        if device is None:
            adapter = wgpu.gpu.request_adapter_sync(
                power_preference="high-performance")
            # The lanes of a large image are one binding of several hundred
            # megabytes, over the default limit of 128.
            device = adapter.request_device_sync(required_limits={
                "max-storage-buffer-binding-size":
                    adapter.limits["max-storage-buffer-binding-size"],
                "max-buffer-size": adapter.limits["max-buffer-size"]})
        self.device = d = device
        self._module = d.create_shader_module(code=shader.specialize(
            shader.assemble_pathtrace(), periodic=self.periodic,
            nested=False))

        vis = wgpu.ShaderStage.COMPUTE
        tex3d = {"sample_type": "float", "view_dimension": "3d"}
        # Group 0 as uniforms.wgsl declares it. The tracer reads the uniform
        # block and the field; the rest are bound as 1-texel stand-ins.
        self._scene_layout = d.create_bind_group_layout(entries=[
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
        ])
        # Group 1 is the march's per-frame targets; the tracer has none.
        self._empty_layout = d.create_bind_group_layout(entries=[])
        storage = {"type": "storage"}
        self._path_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "3d"}},
            {"binding": 2, "visibility": vis, "buffer": storage},
            {"binding": 3, "visibility": vis, "buffer": storage},
            {"binding": 4, "visibility": vis,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 5, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            {"binding": 6, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 7, "visibility": vis, "buffer": storage},
            {"binding": 8, "visibility": vis,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "3d"}},
            {"binding": 15, "visibility": vis, "texture": tex3d},
        ])
        self._pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                self._scene_layout, self._empty_layout, self._path_layout]),
            compute={"module": self._module, "entry_point": "pt_step"})
        # pt_guide reads the scene and the parameters and writes one buffer.
        self._guide_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 9, "visibility": vis, "buffer": storage},
        ])
        # pt_pack moves lanes from one buffer to another and counts them.
        self._pack_layout = d.create_bind_group_layout(entries=[
            {"binding": 2, "visibility": vis, "buffer": storage},
            {"binding": 7, "visibility": vis, "buffer": storage},
            {"binding": 10, "visibility": vis, "buffer": storage},
        ])
        self._pack_pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                self._scene_layout, self._empty_layout, self._pack_layout]),
            compute={"module": self._module, "entry_point": "pt_pack"})
        self._guide_pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                self._scene_layout, self._empty_layout, self._guide_layout]),
            compute={"module": self._module, "entry_point": "pt_guide"})

        self._uniform_buf = d.create_buffer(
            size=UNIFORM_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._params_buf = d.create_buffer(
            size=PARAMS_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        linear = {"mag_filter": "linear", "min_filter": "linear"}
        # The field's sampler in a tiled domain (binding 6): the texture's
        # u is the field's z, which does not repeat.
        self._wrap_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="repeat",
            address_mode_w="repeat", mag_filter="linear", min_filter="linear")
        # The sea's wave tile and its sampler (bindings 3 and 4), read when
        # a render asks for the sea's waves.
        self._ocean_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat",
            mag_filter="linear", min_filter="linear", mipmap_filter="linear")
        self._ocean_tex = None
        self._clamp_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
            address_mode_w="clamp-to-edge", **linear)
        self._sky_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="clamp-to-edge", **linear)
        self._dummy_3d = self._texture((1, 1, 1), "3d", "r16float",
                                       np.zeros(1, np.float16), 2)
        self._dummy_2d = self._texture((1, 1, 1), "2d", "rgba16float",
                                       np.zeros(4, np.float16), 8)
        self._empty_group = d.create_bind_group(layout=self._empty_layout,
                                                entries=[])
        self._vol_tex = None
        self._majorant_tex = None
        self._brick = None
        self._shape = None
        self._ice_tex = None
        self._phase_buf = None
        self._phase_tables = {}
        self._peak_share = 0.0
        self._sky_tex = None
        self._guide = None

    def _texture(self, size, dimension, fmt, data, bytes_per_row):
        tex = self.device.create_texture(
            size=size, dimension=dimension, format=fmt,
            usage=(self.wgpu.TextureUsage.TEXTURE_BINDING
                   | self.wgpu.TextureUsage.COPY_DST))
        self.device.queue.write_texture(
            {"texture": tex}, data,
            {"bytes_per_row": bytes_per_row, "rows_per_image": size[1]}, size)
        return tex

    # -- the scene ----------------------------------------------------------

    def upload_volume(self, sigma: np.ndarray, *,
                      ice_fraction: Optional[np.ndarray] = None,
                      brick: int = 4) -> None:
        """Upload the (nx, ny, nz) extinction field (m^-1) and the majorant
        of every brick of `brick` cells a side.

        The majorants are taken from the field as the texture holds it, in
        half precision, so they bound what the shader reads. `ice_fraction`
        is the ice's share of each cell's extinction, in [0, 1]; without it
        the field scatters as liquid. It is stored in eight bits, the form
        the browser holds it in.
        """
        wgpu = self.wgpu
        nx, ny, nz = sigma.shape
        limit = self.device.limits.get("max-texture-dimension-3d", 2048)
        if max(nx, ny, nz) > limit:
            raise ValueError(
                f"Volume {nx}x{ny}x{nz} exceeds this device's 3D texture "
                f"limit of {limit} on one axis.")
        if brick < 1:
            raise ValueError(f"brick must be at least 1 cell; got {brick}")
        half = np.asarray(sigma, dtype=np.float16)
        if not np.all(np.isfinite(half)) or np.any(half < 0):
            raise ValueError("the extinction field must be finite and "
                             "non-negative in half precision")
        self._vol_tex = self.device.create_texture(
            size=(nz, ny, nx), dimension="3d", format="r16float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        write_r16_volume(self.device, self._vol_tex, half)
        # Rounded up into float32, then one more step, so that the filter's
        # arithmetic cannot land above it.
        # An empty brick holds minus its reach instead (see the shader's
        # binding 1): zero or less, never a majorant.
        if self.periodic and (nx % brick or ny % brick):
            raise ValueError(
                f"a tiled field's bricks must tile its sides: {nx} x {ny} "
                f"cells are not whole bricks of {brick}")
        m = brick_majorant(half, brick, self.periodic).astype(np.float32)
        empty = m == 0
        m = np.nextafter(m * np.float32(1.0 + 1e-5), np.float32(np.inf))
        m[empty] = -empty_reach(~empty, periodic=self.periodic)[empty].astype(
            np.float32)
        self.empty_fraction = float(empty.mean())
        bx, by, bz = m.shape
        self._majorant_tex = self._texture(
            (bz, by, bx), "3d", "r32float", np.ascontiguousarray(m), bz * 4)
        self._brick = int(brick)
        self._shape = (nx, ny, nz)
        self._brick_dims = (bx, by, bz)
        self._guide = None
        self._ice_tex = None
        if ice_fraction is not None:
            ice = np.asarray(ice_fraction)
            if ice.shape != sigma.shape:
                raise ValueError("the ice fraction has the field's shape")
            if not (np.nanmin(ice) >= 0 and np.nanmax(ice) <= 1
                    and np.all(np.isfinite(ice[::8, ::8]))):
                raise ValueError("an ice fraction lies in [0, 1]")
            self._ice_tex = self.device.create_texture(
                size=(nz, ny, nx), dimension="3d", format="r8unorm",
                usage=(wgpu.TextureUsage.TEXTURE_BINDING
                       | wgpu.TextureUsage.COPY_DST))
            step = max(1, (1 << 24) // max(1, ny * nz))
            for i0 in range(0, nx, step):
                slab = np.rint(ice[i0:i0 + step].astype(np.float32)
                               * np.float32(255.0)).astype(np.uint8)
                self.device.queue.write_texture(
                    {"texture": self._ice_tex, "origin": (0, 0, i0)},
                    np.ascontiguousarray(slab),
                    {"bytes_per_row": nz, "rows_per_image": ny},
                    (nz, ny, slab.shape[0]))

    def set_phase(self, liquid: np.ndarray,
                  ice: Optional[np.ndarray] = None, *,
                  liquid_rest: Optional[np.ndarray] = None,
                  ice_rest: Optional[np.ndarray] = None,
                  peak_share: float = 0.0) -> None:
        """The phase functions: tables as phase_table() and its two
        relatives return them. `ice` is needed by a field uploaded with an
        ice fraction, and unused by any other.

        `peak_share` > 0 turns on the shader's treatment of the forward
        peak (the top of pathtrace.wgsl): the share of each function's
        energy that is its peak, with `liquid_rest` (and `ice_rest`, if
        there is `ice`) the functions without it. 0, the default, follows
        the peak literally.
        """
        if not 0.0 <= peak_share < 1.0:
            raise ValueError(f"peak_share is in [0, 1); got {peak_share}")
        rests = [liquid_rest] + ([ice_rest] if ice is not None else [])
        if peak_share > 0 and any(t is None for t in rests):
            raise ValueError("peak_share needs the rest of every phase "
                             "function it is given")
        if peak_share == 0 and (liquid_rest is not None
                                or ice_rest is not None):
            raise ValueError("the rests are only read with peak_share > 0")
        tables = {"liquid": liquid, "ice": ice, "liquid_rest": liquid_rest,
                  "ice_rest": ice_rest}
        self._phase_tables = {}
        for name, t in tables.items():
            if t is None:
                continue
            t = np.asarray(t, np.float32)
            if t.ndim != 2 or t.shape[1] != 4 or t.shape[0] < 2:
                raise ValueError("a phase table is (nodes, 4); build it "
                                 "with phase_table()")
            self._phase_tables[name] = t
        self._peak_share = float(peak_share)
        self._phase_buf = None

    def set_sky(self, radiance: np.ndarray) -> None:
        """The sky's radiance over the upper hemisphere, (rows, columns, 3).

        Row 0 is the horizon and the last row the zenith, evenly spaced in
        elevation. Column j is the azimuth (j + 0.5) / columns of a turn,
        measured from +y (north) toward +x (east).
        """
        sky = np.asarray(radiance, np.float64)
        if sky.ndim != 3 or sky.shape[2] != 3 or sky.shape[0] < 2:
            raise ValueError("the sky table is (rows >= 2, columns, 3)")
        if not np.all(np.isfinite(sky)) or np.any(sky < 0):
            raise ValueError("the sky table must be finite and non-negative")
        rows, cols, _ = sky.shape
        texels = np.zeros((rows, cols, 4), np.float16)
        texels[..., :3] = sky
        if not np.all(np.isfinite(texels)):
            raise ValueError("the sky table overflows half precision")
        self._sky_tex = self._texture((cols, rows, 1), "2d", "rgba16float",
                                      texels, cols * 8)

    # -- rendering ----------------------------------------------------------

    def _ocean_tile(self):
        """The ocean's wave normals, mips and all, as SoarRenderer loads
        them (its _load_surface_tile)."""
        if self._ocean_tex is not None:
            return self._ocean_tex
        import gzip
        import json
        wgpu = self.wgpu
        tile_dir = SURFACE_DIRS["ocean"]
        meta = json.loads((tile_dir / "meta.json").read_text())
        if meta.get("schema") != SURFACE_TILE_SCHEMAS["ocean"]:
            raise RuntimeError(
                f"{tile_dir}/meta.json is schema {meta.get('schema')!r}, not "
                f"{SURFACE_TILE_SCHEMAS['ocean']!r}")
        n, mips = int(meta["n"]), int(meta["mips"])
        fmt = meta.get("format", "rgba16float")
        texel_bytes = SURFACE_FORMAT_CHANNELS[fmt] * 2
        tex = self.device.create_texture(
            size=(n, n, 1), dimension="2d", format=fmt, mip_level_count=mips,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        for level, name in enumerate(surface_level_files(meta)):
            side = max(1, n >> level)
            raw = (tile_dir / name).read_bytes()
            if meta.get("compression") == "gzip":
                raw = gzip.decompress(raw)
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": level},
                decode_surface_level(raw, side, meta),
                {"bytes_per_row": side * texel_bytes, "rows_per_image": side},
                (side, side, 1))
        self._ocean_tex = tex
        return tex

    def _scene_group(self):
        """Group 0 as the tracer binds it: the uniform block, the field
        and the ice fraction, stand-ins for the rest."""
        return self.device.create_bind_group(
            layout=self._scene_layout, entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buf,
                                            "offset": 0,
                                            "size": UNIFORM_NBYTES}},
                {"binding": 1, "resource": self._vol_tex.create_view()},
                {"binding": 2, "resource": self._clamp_sampler},
                {"binding": 3, "resource": self._dummy_2d.create_view()},
                {"binding": 4, "resource": self._clamp_sampler},
                {"binding": 5, "resource": self._dummy_3d.create_view()},
                {"binding": 6, "resource": self._wrap_sampler},
                {"binding": 7, "resource": self._dummy_3d.create_view()},
                {"binding": 8, "resource": (self._ice_tex or self._dummy_3d
                                            ).create_view()},
            ])

    def ray_tau(self, state: SceneState, direction,
                reach_m: Optional[float] = None) -> np.ndarray:
        """The optical depth from the centre of every brick along the unit
        vector `direction` to the edge of the box, or over the first
        `reach_m` metres of that: (z, y, x) over the bricks. pt_guide's
        march, pointed anywhere."""
        if self._vol_tex is None:
            raise RuntimeError("call upload_volume() before ray_tau()")
        wgpu, d = self.wgpu, self.device
        dx, dy, dz = (float(v) for v in direction)
        view = ViewState(
            camera_position=list(state.bmin), azimuth=0.0, elevation=0.0,
            fov=40.0, output_size=(64, 64), render_size=(64, 64),
            sun_azimuth=math.degrees(math.atan2(dx, dy)),
            sun_elevation=math.degrees(math.asin(max(-1.0, min(1.0, dz)))))
        d.queue.write_buffer(self._uniform_buf, 0,
                             pack_uniforms(state, view).tobytes())
        box = np.asarray(state.bmax, np.float64) - np.asarray(state.bmin,
                                                              np.float64)
        params = np.zeros(PARAMS_NBYTES // 4, np.float32)
        ints = params.view(np.uint32)
        ints[0:3] = self._brick_dims
        params[4:7] = box / np.asarray(self._shape) * self._brick
        params[30] = GUIDE_STEP_VOXELS * (box / np.asarray(self._shape)).min()
        ints[31] = 1
        params[32] = 0.0 if reach_m is None else reach_m
        d.queue.write_buffer(self._params_buf, 0, params.tobytes())
        bx, by, bz = self._brick_dims
        count = bx * by * bz
        out = d.create_buffer(size=count * 4, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        group = d.create_bind_group(layout=self._guide_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._params_buf,
                                        "offset": 0, "size": PARAMS_NBYTES}},
            {"binding": 9, "resource": {"buffer": out, "offset": 0,
                                        "size": out.size}},
        ])
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._guide_pipeline)
        cp.set_bind_group(0, self._scene_group())
        cp.set_bind_group(1, self._empty_group)
        cp.set_bind_group(2, group)
        cp.dispatch_workgroups(min(math.ceil(count / WORKGROUP),
                                   GUIDE_ROW // WORKGROUP),
                               math.ceil(count / GUIDE_ROW), 1)
        cp.end()
        d.queue.submit([enc.finish()])
        tau = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(
            bz, by, bx).copy()
        out.destroy()
        return tau

    def _sun_tau(self, state, view, scene_group):
        """The sun's roulette's guide for this scene and sun, as a texture:
        per brick, the least optical depth toward the sun over its corners.

        The uniform block and the parameters must be on the device. Kept
        until the volume, the box or the sun changes.
        """
        key = (tuple(state.bmin), tuple(state.bmax), view.sun_azimuth,
               view.sun_elevation)
        if self._guide is not None and self._guide[0] == key:
            return self._guide[1]
        wgpu, d = self.wgpu, self.device
        bx, by, bz = self._brick_dims
        corners = (bx + 1) * (by + 1) * (bz + 1)
        out = d.create_buffer(size=corners * 4, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        group = d.create_bind_group(layout=self._guide_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._params_buf,
                                        "offset": 0, "size": PARAMS_NBYTES}},
            {"binding": 9, "resource": {"buffer": out, "offset": 0,
                                        "size": out.size}},
        ])
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._guide_pipeline)
        cp.set_bind_group(0, scene_group)
        cp.set_bind_group(1, self._empty_group)
        cp.set_bind_group(2, group)
        cp.dispatch_workgroups(min(math.ceil(corners / WORKGROUP),
                                   GUIDE_ROW // WORKGROUP),
                               math.ceil(corners / GUIDE_ROW), 1)
        cp.end()
        d.queue.submit([enc.finish()])
        # Corner (i, j, k) at i + nx (j + ny k): axes (k, j, i) = (z, y, x),
        # the order the brick textures are stored in.
        tau = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(
            bz + 1, by + 1, bx + 1)
        out.destroy()
        self.sun_tau_corners = tau               # (z, y, x) over the corners
        least = np.minimum.reduce([tau[k:k + bz, j:j + by, i:i + bx]
                                   for k in (0, 1) for j in (0, 1)
                                   for i in (0, 1)])
        # (x, y, z), as the majorants are held: z runs fastest in memory,
        # which is the texture's width.
        least = np.ascontiguousarray(least.transpose(2, 1, 0))
        self.sun_tau = least
        tex = self._texture((bz, by, bx), "3d", "r32float",
                            np.ascontiguousarray(least), bz * 4)
        self._guide = (key, tex)
        return tex

    def render(self, state: SceneState, view: ViewState, *, spp: int,
               sun_irradiance, albedo: float = 0.9999,
               sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG,
               shadow_roulette: float = 0.1, weight_roulette: float = 0.1,
               aim: float = 0.0, sun_roulette: float = 0.3,
               seed: int = 0, steps: int = 64, walk: int = 4,
               lanes: int = DEFAULT_LANES,
               sea_range_m: Optional[float] = None,
               sea_slope_variance: Optional[float] = None,
               air: Optional[dict] = None,
               time_limit_s: Optional[float] = None,
               progress=None) -> PathTraceResult:
        """Trace `spp` samples in every pixel of `view`.

        `sun_irradiance` is the sun's linear-RGB irradiance on a plane
        facing it, in the units of the sky table. `shadow_roulette` and
        `weight_roulette` are the thresholds of the shader's two roulettes
        (0 turns one off); neither changes the mean. `aim` is the share of
        scattered directions drawn about the sun and weighted to match
        (the scattering in pt_step says why); it changes the noise and not
        the mean. `sun_roulette` > 0 is the threshold of the sun's roulette
        (the top of pathtrace.wgsl): a scattering's shadow ray is walked
        with probability min(1, T / sun_roulette), T the guide's guess at
        its transmittance; it changes the noise and not the mean. `lanes`
        is the paths in flight at once, `steps` the rounds each takes in
        one dispatch and `walk` the tracker steps of a round; none changes
        a sample. `sea_range_m` is how far along
        a ray the sea reaches before it gives way to the sky's horizon
        (DEFAULT_SEA_RANGE_M). `sea_slope_variance` makes the sea water with
        waves (the top of pathtrace.wgsl): the total mean square slope of
        its surface, 0.029 for a wind of 5 m/s by Cox and Munk; without it
        the sea is matte. `air` puts the air in the scene and takes the
        sky table out (the top of pathtrace.wgsl); `sun_irradiance` is then
        the sun's above the atmosphere. Its keys: `rayleigh`, the molecules'
        extinction at z = 0 per colour channel (m^-1); `rayleigh_height`,
        its scale height (m); `haze`, the haze's extinction at z = 0
        (m^-1); `haze_height`; `haze_albedo`; `haze_g`; and, optionally,
        `haze_field`, an (nx, ny, nz) array over the box of the haze's
        extinction as a share, 0 to 1, of haze exp(-z / haze_height), which
        is then the most the haze can be. With `time_limit_s` the
        stepping stops there, and the result's `complete` says whether
        every pixel had its `spp`; `progress(samples_done, lanes_resting,
        seconds)` is called after each batch.
        """
        wgpu, d = self.wgpu, self.device
        for name, have in (("upload_volume", self._vol_tex),
                           ("set_phase", self._phase_tables.get("liquid")),
                           ("set_sky", self._sky_tex)):
            if have is None:
                raise RuntimeError(f"call {name}() before render()")
        if state.nested:
            raise NotImplementedError(
                "the path tracer renders one level: a nested scene is not "
                "built yet")
        if bool(state.periodic) != self.periodic:
            raise ValueError(
                f"the scene is {'' if state.periodic else 'not '}periodic "
                f"and this PathTracer was made with periodic="
                f"{self.periodic}")
        if spp < 1:
            raise ValueError(f"spp must be at least 1; got {spp}")
        mixed = self._ice_tex is not None
        if mixed and "ice" not in self._phase_tables:
            raise RuntimeError(
                "the field was uploaded with an ice fraction: set_phase() "
                "needs the ice table too")
        # The tables this field reads, in the shader's order: liquid, ice,
        # liquid's rest, ice's rest. Ice's are left out for a field with no
        # ice fraction to mix by.
        names = ["liquid"] + (["ice"] if mixed else [])
        if self._peak_share > 0:
            names += ["liquid_rest"] + (["ice_rest"] if mixed else [])
        nodes = {k: self._phase_tables[k].shape[0] for k in names}
        if self._phase_buf is None or self._phase_buf[0] != tuple(names):
            # The tables, then an index for each of the shader's four (rows
            # of zeros for one this field does not read).
            indexes = [phase_index(self._phase_tables[k]) if k in names
                       else np.zeros((PHASE_BINS, 4), np.float32)
                       for k in ("liquid", "ice", "liquid_rest", "ice_rest")]
            self._phase_buf = (tuple(names), d.create_buffer_with_data(
                data=np.concatenate([self._phase_tables[k] for k in names]
                                    + indexes).tobytes(),
                usage=wgpu.BufferUsage.STORAGE))
        phase_buf = self._phase_buf[1]
        w, h = (int(v) for v in view.render_size)
        box = np.asarray(state.bmax, np.float64) - np.asarray(state.bmin,
                                                              np.float64)
        brick_size = box / np.asarray(self._shape) * self._brick

        d.queue.write_buffer(self._uniform_buf, 0,
                             pack_uniforms(state, view).tobytes())
        pixels = w * h
        if pixels > MAX_ROUND_TICKETS:
            raise ValueError(f"an image of {pixels} pixels is more than one "
                             f"round's {MAX_ROUND_TICKETS} tickets")
        lanes = int(min(max(lanes, WORKGROUP), 65535 * WORKGROUP))
        params = np.zeros(PARAMS_NBYTES // 4, np.float32)
        ints = params.view(np.uint32)
        haze_tex = self._dummy_3d
        ints[0:3] = self._brick_dims
        ints[3] = steps
        params[4:7] = brick_size
        params[8:11] = np.asarray(sun_irradiance, np.float64)
        # 1 - cos(theta) as 2 sin^2(theta / 2): exact in double, and the
        # form the shader wants (PathParams.sun_one_minus_cos).
        params[11] = 2.0 * math.sin(0.5 * math.radians(sun_half_angle_deg)) ** 2
        params[12] = albedo
        params[13] = shadow_roulette
        ints[14] = seed
        ints[15] = nodes["liquid"]
        ints[16:18] = (w, h)
        params[18] = 1e-3 * brick_size.min()
        params[19] = weight_roulette
        ints[20] = nodes.get("ice", 0)
        ints[24] = nodes.get("liquid_rest", 0)
        ints[25] = nodes.get("ice_rest", 0)
        params[26] = self._peak_share
        params[27] = 1.0 - albedo * self._peak_share
        params[22] = (DEFAULT_SEA_RANGE_M if sea_range_m is None
                      else sea_range_m)
        if not 0.0 <= aim < 1.0:
            raise ValueError(f"aim is in [0, 1); got {aim}")
        params[23] = aim
        if walk < 1:
            raise ValueError(f"walk must be at least 1 step; got {walk}")
        if sun_roulette < 0:
            raise ValueError(f"sun_roulette is 0 or more; got {sun_roulette}")
        waves = sea_slope_variance is not None
        if waves and not 1e-4 <= sea_slope_variance <= 0.2:
            raise ValueError("sea_slope_variance is a mean square slope, "
                             f"0.0001 to 0.2; got {sea_slope_variance}")
        params[33] = sea_slope_variance if waves else 0.0
        # A pixel's angle at the picture's middle.
        params[34] = 2.0 * math.tan(0.5 * math.radians(view.fov)) / w
        if air is not None:
            if not state.ocean_enabled:
                raise ValueError("air needs the sea under it: without a "
                                 "surface a downward ray has no end")
            if air["rayleigh_height"] <= 0 or air["haze_height"] <= 0:
                raise ValueError("the air's scale heights are positive")
            params[36:39] = air["rayleigh"]
            params[39] = air["rayleigh_height"]
            params[40] = air["haze"]
            params[41] = air["haze_height"]
            params[42] = air["haze_albedo"]
            params[43] = air["haze_g"]
            # A test: the air lit as if no cloud shadowed it.
            params[35] = 1.0 if air.get("unshadowed") else 0.0
            share = air.get("haze_field")
            if share is not None:
                share = np.asarray(share, np.float32)
                if share.ndim != 3 or not (share.min() >= 0
                                           and share.max() <= 1):
                    raise ValueError("haze_field is (nx, ny, nz), 0 to 1")
                hx, hy, hz = share.shape
                haze_tex = self._texture(
                    (hz, hy, hx), "3d", "r16float",
                    np.ascontiguousarray(share.astype(np.float16)), hz * 2)
                params[44] = 1.0
        ints[28] = walk
        params[29] = sun_roulette
        params[30] = GUIDE_STEP_VOXELS * (box / np.asarray(self._shape)).min()

        rw = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
              | wgpu.BufferUsage.COPY_DST)
        # New buffers are zero, which is every lane at PT_NEW, an empty
        # film and the ticket counter at its start.
        # Two lane buffers: the one being stepped, and the one the lanes
        # in flight are packed into for the tail.
        lane_bufs = [d.create_buffer(size=lanes * LANE_NBYTES, usage=rw)
                     for _ in range(2)]
        film = d.create_buffer(size=pixels * PIXEL_WORDS * 4, usage=rw)
        status = d.create_buffer(size=STATUS_NBYTES, usage=rw)
        scene_group = d.create_bind_group(layout=self._scene_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._uniform_buf,
                                        "offset": 0, "size": UNIFORM_NBYTES}},
            {"binding": 1, "resource": self._vol_tex.create_view()},
            {"binding": 2, "resource": self._clamp_sampler},
            {"binding": 3, "resource": (self._ocean_tile() if waves
                                        else self._dummy_2d).create_view()},
            {"binding": 4, "resource": self._ocean_sampler},
            {"binding": 5, "resource": self._dummy_3d.create_view()},
            {"binding": 6, "resource": self._wrap_sampler},
            {"binding": 7, "resource": self._dummy_3d.create_view()},
            {"binding": 8, "resource": (self._ice_tex or self._dummy_3d
                                        ).create_view()},
        ])

        def whole(buf, size):
            return {"buffer": buf, "offset": 0, "size": size}
        sun_tau = self._dummy_3d
        if sun_roulette > 0:
            d.queue.write_buffer(self._params_buf, 0, params.tobytes())
            sun_tau = self._sun_tau(state, view, scene_group)
        sun_tau_view = sun_tau.create_view()
        path_groups = [d.create_bind_group(layout=self._path_layout, entries=[
            {"binding": 0, "resource": whole(self._params_buf, PARAMS_NBYTES)},
            {"binding": 1, "resource": self._majorant_tex.create_view()},
            {"binding": 2, "resource": whole(buf, buf.size)},
            {"binding": 3, "resource": whole(film, film.size)},
            {"binding": 4, "resource": whole(phase_buf, phase_buf.size)},
            {"binding": 5, "resource": self._sky_tex.create_view()},
            {"binding": 6, "resource": self._sky_sampler},
            {"binding": 7, "resource": whole(status, STATUS_NBYTES)},
            {"binding": 8, "resource": sun_tau_view},
            {"binding": 15, "resource": haze_tex.create_view()},
        ]) for buf in lane_bufs]
        # pack_groups[k] packs buffer k into the other one.
        pack_groups = [d.create_bind_group(layout=self._pack_layout, entries=[
            {"binding": 2, "resource": whole(lane_bufs[k], lane_bufs[k].size)},
            {"binding": 7, "resource": whole(status, STATUS_NBYTES)},
            {"binding": 10, "resource": whole(lane_bufs[1 - k],
                                              lane_bufs[1 - k].size)},
        ]) for k in range(2)]

        zero = np.zeros(1, np.uint32).tobytes()
        per_submit, dispatches, finished, total_steps = 1, 0, 0, 0
        stopped = False
        cur = 0                 # the lane buffer being stepped
        t_start = time.perf_counter()
        # Rounds: each gives every pixel the same number of samples, as
        # many as fit one ticket counter.
        base = 0
        while base < spp and not stopped:
            round_spp = min(spp - base, MAX_ROUND_TICKETS // pixels)
            tickets = pixels * round_spp
            ints[7] = tickets
            ints[21] = base
            d.queue.write_buffer(self._params_buf, 0, params.tobytes())
            if base:
                # Every lane is at rest (PT_DONE) and the counter is past
                # its end: both start again from zero. The film goes on.
                enc = d.create_command_encoder()
                enc.clear_buffer(lane_bufs[cur])
                enc.clear_buffer(status)
                d.queue.submit([enc.finish()])
            stepped = lanes         # the lanes being dispatched
            spare_lanes = 0         # see the packing below
            got = 0
            while got < tickets:
                t0 = time.perf_counter()
                enc = d.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self._pipeline)
                cp.set_bind_group(0, scene_group)
                cp.set_bind_group(1, self._empty_group)
                cp.set_bind_group(2, path_groups[cur])
                for _ in range(per_submit):
                    cp.dispatch_workgroups(math.ceil(stepped / WORKGROUP),
                                           1, 1)
                cp.end()
                d.queue.submit([enc.finish()])
                # Reading the status waits for the batch.
                (_next, resting, got, _, steps_low,
                 steps_high) = np.frombuffer(d.queue.read_buffer(status),
                                             np.uint32)
                got = int(got)
                round_steps = int(steps_low) + (int(steps_high) << 32)
                dispatches += per_submit
                took = time.perf_counter() - t0
                elapsed = time.perf_counter() - t_start
                if progress is not None:
                    progress(finished + got, int(resting), elapsed)
                if time_limit_s is not None and elapsed >= time_limit_s:
                    stopped = got < tickets
                    break
                per_submit = int(min(max(per_submit * SUBMIT_BUDGET_S
                                         / max(took, 1e-4), 1), 4096))
                # The tail: pack the lanes in flight into the other buffer
                # and step only those.
                flying = lanes + spare_lanes - int(resting)
                if (got < tickets and stepped > PACK_FLOOR
                        and flying <= PACK_SHARE * stepped):
                    d.queue.write_buffer(status, 12, zero)
                    enc = d.create_command_encoder()
                    enc.clear_buffer(lane_bufs[1 - cur])
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(self._pack_pipeline)
                    cp.set_bind_group(0, scene_group)
                    cp.set_bind_group(1, self._empty_group)
                    cp.set_bind_group(2, pack_groups[cur])
                    cp.dispatch_workgroups(math.ceil(stepped / WORKGROUP),
                                           1, 1)
                    cp.end()
                    d.queue.submit([enc.finish()])
                    packed = int(np.frombuffer(
                        d.queue.read_buffer(status), np.uint32)[3])
                    if packed != flying:
                        raise RuntimeError(
                            f"packed {packed} lanes where {flying} were in "
                            f"flight")
                    cur = 1 - cur
                    # The last workgroup's lanes past the packed ones are
                    # zero, PT_NEW: each finds the tickets gone and is
                    # counted as one more lane at rest.
                    stepped = math.ceil(packed / WORKGROUP) * WORKGROUP
                    spare_lanes += stepped - packed
            finished += got
            total_steps += round_steps
            base += round_spp
        seconds = time.perf_counter() - t_start

        words = np.frombuffer(d.queue.read_buffer(film), np.uint32)
        words = words.reshape(h, w, PIXEL_WORDS).astype(np.uint64)
        # A run that stopped short leaves its lanes for whoever asks why:
        # (lanes, 32) words, the shader's Lane struct.
        self.unfinished_lanes = None
        if stopped:
            self.unfinished_lanes = np.frombuffer(
                d.queue.read_buffer(lane_bufs[cur]),
                np.uint32).reshape(-1, 32).copy()
        for buf in (*lane_bufs, film, status):
            buf.destroy()

        def wide(k):
            """The 64-bit sum whose low word is word k."""
            return (words[..., k] + (words[..., k + 1] << np.uint64(32))
                    ).astype(np.float64)
        samples = words[..., 8].astype(np.uint32)
        n = samples.astype(np.float64)
        total = np.stack([wide(0), wide(2), wide(4)], axis=-1) / RADIANCE_UNITS
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n[..., None]
            lum = mean @ LUM
            var = np.maximum(wide(6) / SQUARE_UNITS / n - lum * lum,
                             0.0) * n / np.maximum(n - 1.0, 1.0)
            se = np.sqrt(var / n)
        return PathTraceResult(
            mean=mean, samples=samples, luminance_se=se,
            scatterings=wide(9), path_tentatives=wide(11),
            shadow_tentatives=wide(13),
            violations=int(words[..., 15].sum()),
            seconds=seconds, dispatches=dispatches, steps=total_steps,
            lanes=lanes,
            complete=bool(not stopped and finished == pixels * spp))
