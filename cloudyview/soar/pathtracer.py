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
from .uniforms import UNIFORM_NBYTES, SceneState, ViewState, pack_uniforms

# Bytes of the shader's Lane, Pixel and PathParams structs.
LANE_NBYTES = 128
PIXEL_NBYTES = 64
PARAMS_NBYTES = 96
# The film as numpy reads it: the Pixel struct, field for field.
PIXEL_DTYPE = np.dtype([
    ("total", "<f4", 3), ("samples", "<u4"),
    ("block", "<f4", 3), ("block_samples", "<u4"),
    ("sum_sq", "<f4"), ("scatterings", "<u4"),
    ("path_tentatives", "<u4"), ("shadow_tentatives", "<u4"),
    ("violations", "<u4"), ("spare", "<u4", 3)])
assert PIXEL_DTYPE.itemsize == PIXEL_NBYTES

# The shader's workgroup is 8 x 8 pixels.
WORKGROUP = 8
# How long one submitted batch of dispatches should take (s). macOS's GPU
# watchdog kills a command buffer that runs too long, and the status is read
# between batches.
SUBMIT_BUDGET_S = 0.25
# The sun's angular radius (degrees).
SUN_HALF_ANGLE_DEG = 0.2665
LUM = np.array((0.2126, 0.7152, 0.0722))


def brick_majorant(sigma: np.ndarray, brick: int) -> np.ndarray:
    """An upper bound of the trilinearly read field over each brick.

    `sigma` is (nx, ny, nz); the result is (ceil(nx / brick), ...). Brick k
    of an axis covers cell-edge coordinates [k brick, (k + 1) brick]. A
    trilinear read at a point there mixes the cells from k brick - 1 to
    (k + 1) brick inclusive, one cell beyond the brick's own on each side,
    so the bound is the maximum over the brick dilated by one cell. The
    shader's taper at the box edge only lowers a read. A maximum over a box
    is the maxima along each axis in turn.
    """
    out = sigma
    for axis in np.argsort(sigma.shape)[::-1]:
        a = np.moveaxis(out, axis, 0)
        n = a.shape[0]
        starts = np.arange(-(-n // brick)) * brick
        core = np.maximum.reduceat(a, starts, axis=0)
        before = a[np.maximum(starts - 1, 0)]
        after = a[np.minimum(starts + brick, n - 1)]
        out = np.moveaxis(np.maximum(core, np.maximum(before, after)),
                          0, axis)
    return out


def empty_reach(occupied: np.ndarray, cap: int = 32) -> np.ndarray:
    """For each empty brick, how many bricks beyond it are empty too.

    The result at an empty brick is the largest r <= cap such that every
    brick within r of it (in each axis: a cube of 2 r + 1 bricks a side) is
    empty, bricks outside the grid counting as empty. It is one less than
    the brick's chessboard distance to the nearest occupied brick, found by
    growing the occupied set one brick at a time; the growth of a cube is
    the growth along each axis in turn. Occupied bricks get 0.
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
    complete: bool              # every pixel reached its target


class PathTracer:
    """A device, the path tracer's module, and one uploaded scene."""

    def __init__(self, *, device=None):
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
            shader.assemble_pathtrace(), periodic=False, nested=False))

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
        ])
        self._pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                self._scene_layout, self._empty_layout, self._path_layout]),
            compute={"module": self._module, "entry_point": "pt_step"})

        self._uniform_buf = d.create_buffer(
            size=UNIFORM_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._params_buf = d.create_buffer(
            size=PARAMS_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        linear = {"mag_filter": "linear", "min_filter": "linear"}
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
        self._liquid_nodes = 0
        self._ice_nodes = 0
        self._sky_tex = None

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
        m = brick_majorant(half, brick).astype(np.float32)
        empty = m == 0
        m = np.nextafter(m * np.float32(1.0 + 1e-5), np.float32(np.inf))
        m[empty] = -empty_reach(~empty)[empty].astype(np.float32)
        self.empty_fraction = float(empty.mean())
        bx, by, bz = m.shape
        self._majorant_tex = self._texture(
            (bz, by, bx), "3d", "r32float", np.ascontiguousarray(m), bz * 4)
        self._brick = int(brick)
        self._shape = (nx, ny, nz)
        self._brick_dims = (bx, by, bz)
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
                  ice: Optional[np.ndarray] = None) -> None:
        """The phase functions: tables as phase_table() and its two
        relatives return them. `ice` is needed by a field uploaded with an
        ice fraction, and unused by any other."""
        tables = [np.asarray(liquid, np.float32)]
        if ice is not None:
            tables.append(np.asarray(ice, np.float32))
        for t in tables:
            if t.ndim != 2 or t.shape[1] != 4 or t.shape[0] < 2:
                raise ValueError("a phase table is (nodes, 4); build it "
                                 "with phase_table()")
        self._liquid_nodes = tables[0].shape[0]
        self._ice_nodes = 0 if ice is None else tables[1].shape[0]
        self._phase_buf = self.device.create_buffer_with_data(
            data=np.concatenate(tables).tobytes(),
            usage=self.wgpu.BufferUsage.STORAGE)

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

    def render(self, state: SceneState, view: ViewState, *, spp: int,
               sun_irradiance, albedo: float = 0.9999,
               sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG,
               shadow_roulette: float = 0.1, weight_roulette: float = 0.1,
               seed: int = 0, steps: int = 64,
               time_limit_s: Optional[float] = None,
               progress=None) -> PathTraceResult:
        """Trace `spp` samples in every pixel of `view`.

        `sun_irradiance` is the sun's linear-RGB irradiance on a plane
        facing it, in the units of the sky table. `shadow_roulette` and
        `weight_roulette` are the thresholds of the shader's two roulettes
        (0 turns one off); neither changes the mean. `steps` is the tracker
        steps per lane in one dispatch. With `time_limit_s` the stepping
        stops there, and the result's `complete` says whether every pixel
        had reached `spp`; `progress(samples_done, lanes_done, seconds)` is
        called after each batch.
        """
        wgpu, d = self.wgpu, self.device
        for name, have in (("upload_volume", self._vol_tex),
                           ("set_phase", self._phase_buf),
                           ("set_sky", self._sky_tex)):
            if have is None:
                raise RuntimeError(f"call {name}() before render()")
        if state.periodic or state.nested:
            raise NotImplementedError(
                "the path tracer renders one box: a periodic or a nested "
                "scene is not built yet")
        if spp < 1:
            raise ValueError(f"spp must be at least 1; got {spp}")
        if self._ice_tex is not None and not self._ice_nodes:
            raise RuntimeError(
                "the field was uploaded with an ice fraction: set_phase() "
                "needs the ice table too")
        w, h = (int(v) for v in view.render_size)
        box = np.asarray(state.bmax, np.float64) - np.asarray(state.bmin,
                                                              np.float64)
        brick_size = box / np.asarray(self._shape) * self._brick

        d.queue.write_buffer(self._uniform_buf, 0,
                             pack_uniforms(state, view).tobytes())
        params = np.zeros(PARAMS_NBYTES // 4, np.float32)
        ints = params.view(np.uint32)
        ints[0:3] = self._brick_dims
        ints[3] = steps
        params[4:7] = brick_size
        ints[7] = spp
        params[8:11] = np.asarray(sun_irradiance, np.float64)
        # 1 - cos(theta) as 2 sin^2(theta / 2): exact in double, and the
        # form the shader wants (PathParams.sun_one_minus_cos).
        params[11] = 2.0 * math.sin(0.5 * math.radians(sun_half_angle_deg)) ** 2
        params[12] = albedo
        params[13] = shadow_roulette
        ints[14] = seed
        ints[15] = self._liquid_nodes
        ints[16:18] = (w, h)
        params[18] = 1e-3 * brick_size.min()
        params[19] = weight_roulette
        # The ice table is read only where there is an ice fraction to mix
        # by.
        ints[20] = self._ice_nodes if self._ice_tex is not None else 0
        d.queue.write_buffer(self._params_buf, 0, params.tobytes())

        rw = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
              | wgpu.BufferUsage.COPY_DST)
        # New buffers are zero, which is every lane at PT_NEW with no
        # samples and an empty film.
        lanes = d.create_buffer(size=w * h * LANE_NBYTES, usage=rw)
        film = d.create_buffer(size=w * h * PIXEL_NBYTES, usage=rw)
        status = d.create_buffer(size=8, usage=rw)
        scene_group = d.create_bind_group(layout=self._scene_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._uniform_buf,
                                        "offset": 0, "size": UNIFORM_NBYTES}},
            {"binding": 1, "resource": self._vol_tex.create_view()},
            {"binding": 2, "resource": self._clamp_sampler},
            {"binding": 3, "resource": self._dummy_2d.create_view()},
            {"binding": 4, "resource": self._clamp_sampler},
            {"binding": 5, "resource": self._dummy_3d.create_view()},
            {"binding": 6, "resource": self._clamp_sampler},
            {"binding": 7, "resource": self._dummy_3d.create_view()},
            {"binding": 8, "resource": (self._ice_tex or self._dummy_3d
                                        ).create_view()},
        ])

        def whole(buf, size):
            return {"buffer": buf, "offset": 0, "size": size}
        path_group = d.create_bind_group(layout=self._path_layout, entries=[
            {"binding": 0, "resource": whole(self._params_buf, PARAMS_NBYTES)},
            {"binding": 1, "resource": self._majorant_tex.create_view()},
            {"binding": 2, "resource": whole(lanes, lanes.size)},
            {"binding": 3, "resource": whole(film, film.size)},
            {"binding": 4, "resource": whole(self._phase_buf,
                                             self._phase_buf.size)},
            {"binding": 5, "resource": self._sky_tex.create_view()},
            {"binding": 6, "resource": self._sky_sampler},
            {"binding": 7, "resource": whole(status, 8)},
        ])

        groups = (math.ceil(w / WORKGROUP), math.ceil(h / WORKGROUP))
        per_submit, dispatches, done = 1, 0, 0
        t_start = time.perf_counter()
        while done < w * h:
            t0 = time.perf_counter()
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self._pipeline)
            cp.set_bind_group(0, scene_group)
            cp.set_bind_group(1, self._empty_group)
            cp.set_bind_group(2, path_group)
            for _ in range(per_submit):
                cp.dispatch_workgroups(groups[0], groups[1], 1)
            cp.end()
            d.queue.submit([enc.finish()])
            # Reading the status waits for the batch.
            done, samples = np.frombuffer(d.queue.read_buffer(status),
                                          np.uint32)[:2]
            dispatches += per_submit
            took = time.perf_counter() - t0
            elapsed = time.perf_counter() - t_start
            if progress is not None:
                progress(int(samples), int(done), elapsed)
            if time_limit_s is not None and elapsed >= time_limit_s:
                break
            per_submit = int(min(max(per_submit * SUBMIT_BUDGET_S
                                     / max(took, 1e-4), 1), 4096))
        seconds = time.perf_counter() - t_start

        px = np.frombuffer(d.queue.read_buffer(film), PIXEL_DTYPE)
        px = px.reshape(h, w)
        for buf in (lanes, film, status):
            buf.destroy()
        n = px["samples"].astype(np.float64)
        total = px["total"].astype(np.float64) + px["block"].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n[..., None]
            lum = mean @ LUM
            var = np.maximum(px["sum_sq"].astype(np.float64) / n - lum * lum,
                             0.0) * n / np.maximum(n - 1.0, 1.0)
            se = np.sqrt(var / n)
        return PathTraceResult(
            mean=mean, samples=px["samples"].copy(), luminance_se=se,
            scatterings=px["scatterings"].copy(),
            path_tentatives=px["path_tentatives"].copy(),
            shadow_tentatives=px["shadow_tentatives"].copy(),
            violations=int(px["violations"].sum(dtype=np.int64)),
            seconds=seconds, dispatches=dispatches,
            complete=bool(done >= w * h))
