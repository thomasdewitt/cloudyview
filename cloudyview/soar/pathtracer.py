"""The path tracer's wgpu host: shader/pathtrace.wgsl on a device.

The shader file says what is traced and how. This host uploads what it reads
(the field and the majorant grid made from it, the phase tables, the air),
steps it until every pixel has its samples, and reads the sums back. It
takes a SceneState and a ViewState (uniforms.py), packed into the
same uniform block, so a view is the same view in both.

The result is radiance in W m^-2 sr^-1 um^-1 when the sun is given in
W m^-2 um^-1 (radiance.SUN_IRRADIANCE, the default).
"""

import math
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np

from .. import atmosphere, ice_share, levels, radiance, scattering
from . import shader
from . import fieldbricks
from .batches import BatchSize
from .bricks import BrickBuilder, brick_dims
from .surfaces import surface_tile_texture
from .uniforms import UNIFORM_NBYTES, SceneState, ViewState, pack_uniforms

# Bytes of the shader's Lane struct, and the film's words
# per pixel (PT_PIXEL_WORDS) with the units of its fixed-point sums.
LANE_NBYTES = 128
PIXEL_WORDS = 17
RADIANCE_UNITS = 2.0 ** 28
SQUARE_UNITS = 2.0 ** 30
# The shader's PathStatus: six counters, then the count of violations and
# the first one's PT_VIOLATION_WORDS words.
STATUS_WORDS = 7
VIOLATION_WORDS = 20
STATUS_NBYTES = 4 * (STATUS_WORDS + VIOLATION_WORDS)
# What those words are (pt_record_violation).
VIOLATION_FIELDS = ("x", "y", "z", "sigma", "majorant", "ox", "oy", "oz",
                    "dx", "dy", "dz", "t_before", "t", "t_exit",
                    "brick_z", "brick_y", "brick_x", "mode", "pixel", "depth")

# The shader's workgroup, in lanes.
WORKGROUP = 64
# Lanes when the caller does not say: paths in flight at once. More than
# the GPU has threads to run, so that it is never short of work, and few
# enough that their state (128 bytes each) is small.
DEFAULT_LANES = 1 << 20
# How far along a ray the sea reaches when the caller does not say (m). Far
# enough that what lies beyond it, a sliver under the horizon that the
# shader takes as leaving the scene, is under a thousandth of a radian from
# any cloud and behind an optical depth of air of 30 or more; near enough
# that a float32 position there still means something.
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
# The sea's unresolved slopes, by Cox and Munk (1954)'s fit for a clean
# surface: total mean square slope 0.003 + 0.00512 W, W the wind speed at
# 12.5 m (m/s). The wave tile already has the slopes of the lightest wind
# (SEA_TILE_SLOPE_VARIANCE, transport.wgsl's MC_SEA_TILE_VARIANCE), so the
# wind is at least the one whose slopes exceed it by the shader's least
# facet variance, and at most the strongest Cox and Munk measured.
COX_MUNK = (0.003, 0.00512)
SEA_TILE_SLOPE_VARIANCE = 0.0158
WIND_RANGE_M_S = ((SEA_TILE_SLOPE_VARIANCE + 1e-4 - 0.003) / 0.00512, 14.0)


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


def phase_rows(p) -> tuple:
    """One phase function as transport.wgsl reads it: (nodes, index).

    `p` is a scattering.PhaseFunction (three channels, linear in the cosine
    between its angles). nodes is (2 n, 4) float32: per node, (1 - mu, P per
    channel) then (its integral over the sphere from the first node per
    channel, 0), the function normalised in this reading. index is
    (2 PHASE_BINS, 4) float32: per bin, (angle bracket, red's bracket) then
    (green's, blue's), node numbers counted from the table's first. A
    bracket is a hair wider than its bin, so that the shader's float32
    arithmetic cannot put a value outside it.
    """
    x = np.asarray(p.one_minus_mu, np.float64)
    v = np.asarray(p.values, np.float64)
    if x.ndim != 1 or v.shape != (x.size, 3) or x.size < 2:
        raise ValueError("a phase function is two or more nodes, three "
                         "channels at each")
    if abs(x[0]) > 1e-12 or abs(x[-1] - 2.0) > 1e-9 or np.any(np.diff(x) <= 0):
        raise ValueError("a phase function's nodes rise from 1 - cos = 0 "
                         "(forward) to 2 (backward)")
    if np.any(v < 0) or not np.all(v.max(axis=0) > 0) or \
            not np.all(np.isfinite(v)):
        raise ValueError("phase function values are finite, non-negative "
                         "and not all zero in any channel")
    cells = 2.0 * math.pi * 0.5 * (v[1:] + v[:-1]) * np.diff(x)[:, None]
    total = cells.sum(axis=0)
    cdf = np.concatenate((np.zeros((1, 3)), np.cumsum(cells, axis=0) / total))
    cdf[-1] = 1.0
    nodes = np.zeros((2 * x.size, 4), np.float32)
    nodes[0::2, 0] = x
    nodes[0::2, 1:] = v / total
    nodes[1::2, :3] = cdf

    n, bins = x.size, PHASE_BINS
    edges = np.arange(bins + 1) / bins
    hair = 1e-6
    # The columns as the shader holds them, in float32.
    columns = [np.sqrt(0.5 * nodes[0::2, 0].astype(np.float64))] + [
        nodes[1::2, c].astype(np.float64) for c in range(3)]
    brackets = np.zeros((bins, 8), np.float32)
    for k, column in enumerate(columns):
        lo = np.searchsorted(column, edges[:-1] - hair, side="right") - 1
        hi = np.searchsorted(column, edges[1:] + hair, side="left")
        lo = np.clip(lo, 0, n - 2)
        brackets[:, 2 * k] = lo
        brackets[:, 2 * k + 1] = np.clip(hi, lo + 1, n - 1)
    return nodes, brackets.reshape(2 * bins, 4)


def phase_buffer(tables) -> np.ndarray:
    """transport.wgsl's mc_phase: a directory, then each table's nodes and
    index. `tables` is a list of scattering.PhaseFunction or None (absent),
    table k at place k. Returns (rows, 4) float32."""
    head = np.zeros((1 + len(tables), 4), np.uint32)
    head[0, 0] = len(tables)
    parts = []
    row = head.shape[0]
    for k, p in enumerate(tables):
        if p is None:
            continue
        nodes, index = phase_rows(p)
        head[1 + k, :3] = (row, nodes.shape[0] // 2, row + nodes.shape[0])
        parts += [nodes, index]
        row += nodes.shape[0] + index.shape[0]
    if row >= 1 << 24:
        raise ValueError("the phase tables are too long to number in "
                         "float32")
    return np.concatenate([head.view(np.float32)] + parts)


PHASE_PACKAGE_SCHEMA = "cloudyview-phase-package-2"


def phase_part(p, peak_share: float,
               sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG) -> tuple:
    """What a browser host needs of one phase function (the droplets', or a
    kind of crystal's) and cannot compute: (data, meta). data is float32
    rows, each table phase_rows' nodes then index: the function's own
    ("whole") and its rest at `peak_share`, which the tracer reads, and its
    average over a sun of `sun_half_angle_deg` ("disc",
    lightmarch.disc_averaged), which the march of witness reads in place of
    the first. meta says where each is, and carries the coalbedo and the
    asymmetry parameter. web/soar/pathtracer.js joins the droplets' part and
    the crystals' into a package, and the tables a program reads under a
    directory, as phase_buffer does, to the byte."""
    from .lightmarch import disc_averaged          # lightmarch imports this
    if not 0.0 < peak_share < 1.0:
        raise ValueError(f"a package's peak_share is in (0, 1); got "
                         f"{peak_share}")
    parts, tables, row = [], [], 0
    for name, function in (("whole", p), ("rest", p.without_peak(peak_share)),
                           ("disc", disc_averaged(p, sun_half_angle_deg))):
        nodes, index = phase_rows(function)
        parts += [nodes, index]
        tables.append({"name": name, "row": row,
                       "nodes": nodes.shape[0] // 2,
                       "rows": nodes.shape[0] + index.shape[0]})
        row += nodes.shape[0] + index.shape[0]
    data = np.concatenate(parts).astype(np.float32)
    meta = {"rows": int(data.shape[0]), "tables": tables,
            "coalbedo": [float(v) for v in p.coalbedo],
            "asymmetry": [float(v) for v in p.asymmetry]}
    return data, meta


def air_numbers(air: "atmosphere.Air") -> dict:
    """What the tracer's parameters take from an atmosphere.Air: plain
    numbers, which web/soar/pathtracer.js takes too. `haze_field` says
    whether the haze follows Air.haze_share()'s field."""
    if not isinstance(air, atmosphere.Air):
        raise TypeError(f"air is an atmosphere.Air; got {type(air).__name__}")
    most = float(air.haze_most())
    return {"rayleigh": [float(v) for v in air.rayleigh],
            "rayleigh_height": float(air.rayleigh_height),
            "haze_albedo": [float(v) for v in air.haze_albedo],
            "haze_most": most, "haze_height": float(air.haze_height),
            "haze_g": float(air.haze_g),
            "haze_field": air.haze_share() is not None and most > 0}


def brick_geometry(shape, bmin, bmax, brick: int, z_levels=None):
    """The bricks' sizes and the lengths that follow from them, as the
    shader takes them: (brick_size (3,), nudge, guide_step), metres.
    `z_levels` are the levels' heights where they are uneven (the shader
    compiled with UNEVEN_LEVELS), None where they are even: on uneven
    levels the bricks' heights differ, and the nudge and the guide's step
    follow the thinnest brick and the thinnest layer."""
    box = np.asarray(bmax, np.float64) - np.asarray(bmin, np.float64)
    voxel = box / np.asarray(shape, np.float64)
    brick_size = voxel * brick
    least_brick = brick_size.min()
    least_voxel = voxel.min()
    if z_levels is not None:
        count = int(brick_dims(shape, brick)[2])
        least_brick = min(brick_size[0], brick_size[1],
                          levels.brick_heights(z_levels, brick, count).min())
        least_voxel = min(voxel[0], voxel[1], levels.thinnest(z_levels))
    return brick_size, 1e-3 * least_brick, GUIDE_STEP_VOXELS * least_voxel


def params_layout():
    """Where PathParams' members sit (structs.Layout)."""
    return shader.program_struct("pathtrace", "PathParams")


def path_params(*, shape, bmin, bmax, brick: int, render_size, fov: float,
                liquid_coalbedo, ice_coalbedo, rain_coalbedo,
                peak_share: float, sea: bool,
                wind_speed, air: dict, sun_irradiance, escape_radiance,
                sun_half_angle_deg: float, shadow_roulette: float,
                weight_roulette: float, aim: float, sun_roulette: float,
                seed: int, steps: int, walk: int, sea_range_m,
                air_unshadowed: bool, z_levels=None):
    """The shader's PathParams for one render, but for the per-round
    tickets and sample_base, and the scale the radiances were divided by:
    (the block, scale). PathTracer.render says
    what each argument is; `air` is air_numbers'. `ice_coalbedo` None is a
    field without ice, whose ice slot holds the droplets', and so with
    `rain_coalbedo`. `z_levels` is
    brick_geometry's.
    web/soar/pathtracer.js's pathParams is the twin, pinned by test."""
    sun = np.asarray(sun_irradiance, np.float64)
    escape = np.asarray(escape_radiance, np.float64)
    if sun.shape != (3,) or escape.shape != (3,) or np.any(sun < 0) \
            or np.any(escape < 0):
        raise ValueError("sun_irradiance and escape_radiance are three "
                         "values each, 0 or more")
    # The film's sums are fixed point, with room for radiances of order one
    # (PT_RADIANCE_UNITS): the sun and what leaves the scene go to the shader
    # divided by the largest of them, and the sums come back multiplied by
    # it.
    scale = float(max(sun.max(), escape.max()))
    if scale == 0.0:
        scale = 1.0
    if not 0.0 <= aim < 1.0:
        raise ValueError(f"aim is in [0, 1); got {aim}")
    if walk < 1:
        raise ValueError(f"walk must be at least 1 step; got {walk}")
    if sun_roulette < 0:
        raise ValueError(f"sun_roulette is 0 or more; got {sun_roulette}")
    brick_size, nudge, guide_step = brick_geometry(shape, bmin, bmax, brick,
                                                   z_levels)
    w, h = (int(v) for v in render_size)
    liquid = np.asarray(liquid_coalbedo, np.float64)
    ice, rain = (liquid if c is None else np.asarray(c, np.float64)
                 for c in (ice_coalbedo, rain_coalbedo))
    v = {}
    v["brick_dims"] = brick_dims(shape, brick)
    v["steps"] = steps
    v["brick_size"] = brick_size
    v["sun_irradiance"] = sun / scale
    # 1 - cos(theta) as 2 sin^2(theta / 2): exact in double, and the form
    # the shader wants (PathParams.sun_one_minus_cos).
    v["sun_one_minus_cos"] = 2.0 * math.sin(0.5 * math.radians(sun_half_angle_deg)) ** 2
    v["liquid_albedo"] = 1.0 - liquid
    v["shadow_roulette"] = shadow_roulette
    v["ice_albedo"] = 1.0 - ice
    v["rain_albedo"] = 1.0 - rain
    v["seed"] = seed
    v["image_size"] = (w, h)
    v["nudge"] = nudge
    v["weight_roulette"] = weight_roulette
    v["sea_range"] = DEFAULT_SEA_RANGE_M if sea_range_m is None else sea_range_m
    v["aim"] = aim
    v["peak_share"] = peak_share
    # A shadow ray's optical depth is scaled by 1 - albedo * share. The
    # droplets' and the ice's albedos differ from 1 by a few parts in a million,
    # the rain's by two in ten thousand at most, so one albedo stands for all: the
    # droplets' mean.
    v["shadow_scale"] = 1.0 - (1.0 - (liquid[0] + liquid[1] + liquid[2]) / 3.0) \
        * peak_share
    v["walk"] = walk
    v["sun_roulette"] = sun_roulette
    v["guide_step"] = guide_step
    if sea:
        lo, hi = WIND_RANGE_M_S
        if wind_speed is None or not lo <= wind_speed <= hi:
            raise ValueError(
                f"the sea needs a wind speed from {lo:.2f} to {hi} m/s "
                f"(WIND_RANGE_M_S); got {wind_speed}")
        v["sea_alpha2"] = COX_MUNK[0] + COX_MUNK[1] * wind_speed
    # A pixel's angle at the picture's middle.
    v["pixel_angle"] = 2.0 * math.tan(0.5 * math.radians(fov)) / w
    v["rayleigh"] = air["rayleigh"]
    v["rayleigh_height"] = air["rayleigh_height"]
    v["haze_albedo"] = air["haze_albedo"]
    v["haze"] = air["haze_most"]
    v["escape"] = escape / scale
    v["haze_height"] = air["haze_height"]
    v["haze_g"] = air["haze_g"]
    v["haze_field"] = 1.0 if air["haze_field"] else 0.0
    v["air_unshadowed"] = 1.0 if air_unshadowed else 0.0
    v["brick_voxels"] = brick
    return params_layout().pack(**v), scale


def resolve_film(film: np.ndarray, scale: float) -> dict:
    """What a film's words, (..., PIXEL_WORDS) uint32 laid out as the top
    of pathtrace.wgsl says, hold: PathTraceResult's mean, samples,
    luminance_se, scatterings, path_tentatives, shadow_tentatives and
    violations, the radiance and its error times `scale`."""
    if film.shape[-1] != PIXEL_WORDS:
        was = (" (16 was the film before its squared luminance took three "
               "words)" if film.shape[-1] == 16 else "")
        raise ValueError(
            f"a film of {film.shape[-1]} words a pixel; this tracer's has "
            f"{PIXEL_WORDS}{was}")
    words = film.astype(np.uint64)

    def wide(k):
        """The 64-bit sum whose low word is word k."""
        return (words[..., k] + (words[..., k + 1] << np.uint64(32))
                ).astype(np.float64)
    samples = words[..., 9].astype(np.uint32)
    n = samples.astype(np.float64)
    total = np.stack([wide(0), wide(2), wide(4)], axis=-1) / RADIANCE_UNITS
    # The squares are 96 bits: the third word counts 2^64.
    squares = (wide(6) + words[..., 8].astype(np.float64) * 2.0 ** 64
               ) / SQUARE_UNITS
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / n[..., None]
        lum = mean @ LUM
        var = np.maximum(squares / n - lum * lum, 0.0) * n / np.maximum(
            n - 1.0, 1.0)
        se = np.sqrt(var / n)
    return dict(mean=mean * scale, samples=samples, luminance_se=se * scale,
                scatterings=wide(10), path_tentatives=wide(12),
                shadow_tentatives=wide(14),
                violations=int(words[..., 16].sum()))


@dataclass
class PathTraceResult:
    """One render: per-pixel means and what it took."""
    mean: np.ndarray            # (h, w, 3) float64, linear radiance
    samples: np.ndarray         # (h, w) finished samples
    # (h, w) the standard error of the mean luminance, from the film's sums
    # of the samples and of their squares. Over renders it is honest: on
    # TWP-ICE's default behold view, 16 seeds at 64, 256 and 4096 samples,
    # a pixel's scatter over the seeds over the rms of this error went as
    # an exact error's would with 16 seeds (median 0.96 to 0.99, 99th
    # percentile 1.41 to 1.45, worst of 14400 pixels 1.77 to 1.85), and the
    # picture's sum as one pixel's (0.95 to 1.26). One render's can be too
    # small where a rare bright path has not been drawn yet: 1.8 % of
    # pixels lay beyond three of their render's errors from the other
    # seeds' mean at 64 samples, 0.76 % at 256 and 0.37 % at 4096, where a
    # normal error puts 0.27 %.
    luminance_se: np.ndarray
    scatterings: np.ndarray     # (h, w) scattering events, all samples
    path_tentatives: np.ndarray     # (h, w) tentative collisions, path rays
    shadow_tentatives: np.ndarray   # (h, w) tentative collisions, shadow rays
    violations: int             # reads above their majorant; must be 0
    seconds: float              # wall time of the stepping
    dispatches: int
    steps: int                  # tracker steps, all lanes
    lanes: int
    complete: bool              # every pixel has all its samples
    # The first violation, by VIOLATION_FIELDS, if there was one.
    violation: Optional[dict] = None
    # The film's words, (h, w, PIXEL_WORDS) uint32: what the shader summed
    # (the top of pathtrace.wgsl), from which everything above is read.
    film: Optional[np.ndarray] = None


class Nest:
    """The finer field of a pair on the GPU, at binding 5: every voxel of it,
    in half precision, whose box lies inside the outer field's
    (PathTracer.upload_volume's `nest` and `box`)."""

    def __init__(self, device, nest, box, outer_shape, *, uneven: bool):
        """`uneven`: the outer field's levels are."""
        import wgpu                                    # local: GPU only on use
        sigma = np.asarray(nest.sigma)
        if sigma.ndim != 3:
            raise ValueError("the nest is (nx, ny, nz)")
        limit = device.limits.get("max-texture-dimension-3d", 2048)
        if max(sigma.shape) > limit:
            raise ValueError(
                "The nest's {}x{}x{} exceeds this device's 3D texture limit "
                "of {} on one axis.".format(*sigma.shape, limit))
        self.outer = tuple(tuple(float(v) for v in corner) for corner in box)
        self.bmin = tuple(float(v) for v in nest.bmin)
        self.bmax = tuple(float(v) for v in nest.bmax)
        self.voxel = tuple((b - a) / n for a, b, n in
                           zip(self.bmin, self.bmax, sigma.shape))
        if not min(self.voxel) > 0:
            raise ValueError("the nest's bmax must exceed its bmin on every "
                             "axis")
        self.outer_voxel = tuple((b - a) / n for a, b, n in
                                 zip(*self.outer, outer_shape))
        self.uneven = uneven or levels.uneven(nest.z)
        self.z = None
        if self.uneven:
            nz, lo, hi = sigma.shape[2], self.bmin[2], self.bmax[2]
            self.z = (levels.even_levels(nz, lo, hi) if nest.z is None else
                      levels.check_box(nest.z, lo, hi, nz))
        self.table = None                # its height table (PathTracer's)

        def check(slab):
            if not np.all(np.isfinite(slab)) or np.any(slab < 0):
                raise ValueError("the nest's extinction must be finite and "
                                 "non-negative in half precision")
        self.tex = device.create_texture(
            size=sigma.shape[::-1], dimension="3d", format="r16float",
            usage=(wgpu.TextureUsage.TEXTURE_BINDING
                   | wgpu.TextureUsage.COPY_DST))
        fieldbricks.write_r16(device, self.tex, sigma, on_slab=check)

    def boxes(self) -> dict:
        """What of a SceneState is the nest's."""
        return dict(nested=True, nest_bmin=list(self.bmin),
                    nest_bmax=list(self.bmax))

    def scene(self, tracer: "PathTracer") -> SimpleNamespace:
        """The pair as BrickBuilder reads it."""
        return SimpleNamespace(
            uneven=self.uneven, voxel=self.outer_voxel, nest_voxel=self.voxel,
            scene_layout=tracer._scene_layout, scene_group=tracer._scene_group)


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

        vis = wgpu.ShaderStage.COMPUTE
        tex3d = {"sample_type": "float", "view_dimension": "3d"}
        table = {"sample_type": "unfilterable-float", "view_dimension": "2d"}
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
            {"binding": 9, "visibility": vis, "texture": table},
            {"binding": 10, "visibility": vis, "texture": table},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}},
        ])
        # Group 1 is the march's per-frame targets; the tracer has none.
        self._empty_layout = d.create_bind_group_layout(entries=[])
        storage = {"type": "storage"}
        read_only = {"type": "read-only-storage"}
        self._path_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis, "buffer": read_only},
            {"binding": 2, "visibility": vis, "buffer": storage},
            {"binding": 3, "visibility": vis, "buffer": storage},
            {"binding": 4, "visibility": vis, "buffer": read_only},
            {"binding": 5, "visibility": vis, "texture": tex3d},
            {"binding": 7, "visibility": vis, "buffer": storage},
            {"binding": 8, "visibility": vis, "buffer": read_only},
        ])
        self._bricks = BrickBuilder(d, periodic=self.periodic)
        # pt_guide reads the scene and the parameters and writes one buffer.
        self._guide_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 9, "visibility": vis, "buffer": storage},
        ])
        # pt_guide_least reduces pt_guide's corners to one value a brick.
        self._least_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 9, "visibility": vis, "buffer": storage},
            {"binding": 11, "visibility": vis, "buffer": storage},
        ])
        # pt_pack moves lanes from one buffer to another and counts them.
        self._pack_layout = d.create_bind_group_layout(entries=[
            {"binding": 2, "visibility": vis, "buffer": storage},
            {"binding": 7, "visibility": vis, "buffer": storage},
            {"binding": 10, "visibility": vis, "buffer": storage},
        ])
        # The pipelines by the form a field is stored in (_pipelines_for),
        # and those of the field held, set with it.
        self._compiled = {}
        self._pipelines = None

        self._uniform_buf = d.create_buffer(
            size=UNIFORM_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._params_buf = d.create_buffer(
            size=params_layout().nbytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        linear = {"mag_filter": "linear", "min_filter": "linear"}
        # The field's sampler in a tiled domain (binding 6): the texture's
        # u is the field's z, which does not repeat.
        self._wrap_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="repeat",
            address_mode_w="repeat", mag_filter="linear", min_filter="linear")
        # The sea's wave tile and its sampler (bindings 3 and 4), read when
        # the scene has the sea.
        self._ocean_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat",
            mag_filter="linear", min_filter="linear", mipmap_filter="linear")
        self._ocean_tex = None
        self._clamp_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
            address_mode_w="clamp-to-edge", **linear)
        self._dummy_3d = self._texture((1, 1, 1), "3d", "r16float",
                                       np.zeros(1, np.float16), 2)
        self._dummy_2d = self._texture((1, 1, 1), "2d", "rgba16float",
                                       np.zeros(4, np.float16), 8)
        self._empty_group = d.create_bind_group(layout=self._empty_layout,
                                                entries=[])
        # A stand-in for a per-brick buffer the shader does not read.
        self._dummy_buf = d.create_buffer(
            size=16, usage=wgpu.BufferUsage.STORAGE)
        # Bindings 9 and 10, the levels' height tables: a stand-in for a
        # field on even levels.
        self._dummy_table = self._texture(
            (1, 1, 1), "2d", "rgba32float", np.zeros(4, np.float32), 16)
        self._level_z_tex = None
        self._z_levels = None           # where they are uneven
        self._nest = None               # the finer field inside it, if any
        self._store = None
        self._vol_tex = None
        self._majorant_buf = None
        self._brick = None
        self._shape = None
        self._shares_tex = None
        self._phase_buf = None
        self._scatterers = {}
        self._peak_share = 0.0
        self._guide = None

    def _pipelines_for(self, bricks: bool, uneven: bool,
                       nested: bool) -> dict:
        """The pipelines, by entry point, for a field stored as bricks or
        whole, on uneven levels or even ones, with a finer one inside it or
        without: switches of the module, so they are compiled with the first
        field of each form, and kept."""
        form = bricks, uneven, nested
        if form not in self._compiled:
            d = self.device
            module = d.create_shader_module(code=shader.specialize(
                shader.assemble("pathtrace"), periodic=self.periodic,
                nested=nested, uneven_levels=uneven,
                field_bricks=bricks))
            self._compiled[form] = {
                entry: d.create_compute_pipeline(
                    layout=d.create_pipeline_layout(bind_group_layouts=[
                        self._scene_layout, self._empty_layout, layout]),
                    compute={"module": module, "entry_point": entry})
                for entry, layout in (("pt_step", self._path_layout),
                                      ("pt_pack", self._pack_layout),
                                      ("pt_guide", self._guide_layout),
                                      ("pt_guide_least", self._least_layout))}
        return self._compiled[form]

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
                      rain_fraction: Optional[np.ndarray] = None,
                      z_levels=None, brick: int = 4, bricks=None,
                      nest=None, box=None) -> None:
        """Upload the (nx, ny, nz) extinction field (m^-1) and the majorant
        of every brick of `brick` cells a side.

        The majorants are taken from the field as the texture holds it, in
        half precision, so they bound what the shader reads. `ice_fraction`
        is the ice's share of the extinction, one value per block of voxels
        or per voxel, uint8 or a float in [0, 1] (ice_share.texels), and
        `rain_fraction` the rain's; what is neither scatters as droplets.
        They are stored in eight bits, the form
        the browser holds it in. `z_levels` are the heights of its levels
        (cloudyview/levels.py), None for even ones over the scene's box.

        `brick` is the majorant grid's. `bricks` is another matter: whether
        the field itself is stored as its bricks that hold cloud (True or
        False; by default fieldbricks.store_as_bricks' rule).

        `nest` is a finer field inside this one, or None: an object with
        `sigma`, `bmin`, `bmax` and `z` (its levels' heights or None), such
        as glimpse.NestedLevel. Where it lies it is read in place of this
        one, and scatters with this one's share of ice there. The majorants
        are of both, so they depend on where it lies: `box` is then this
        field's (bmin, bmax), and a scene rendered must have the same two
        boxes.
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
        # Every voxel in one texture, or the field's bricks that hold cloud
        # (fieldbricks.py): bindings 1 and 11, the block's field_dims, and the
        # module's FIELD_BRICKS. Its pipelines are compiled here, so that no
        # render's time holds a compile.
        self._store = fieldbricks.FieldStore(self.device, half,
                                             bricks=bricks)
        self._vol_tex = self._store.vol
        self._z_levels = (np.asarray(z_levels, np.float64)
                          if levels.uneven(z_levels) else None)
        if nest is not None and box is None:
            raise ValueError("a nest needs the box of the field it lies in")
        self._nest = None
        if nest is not None:
            self._nest = Nest(self.device, nest, box, (nx, ny, nz),
                              uneven=self._z_levels is not None)
            if self._nest.uneven and self._z_levels is None:
                # One switch says how both fields' heights are read.
                self._z_levels = levels.even_levels(nz, box[0][2], box[1][2])
        self._pipelines = self._pipelines_for(
            self._store.bricks, self._z_levels is not None, nest is not None)
        self._level_z_tex = None
        if self._z_levels is not None:
            self._level_z_tex = self._height_table(self._z_levels)
        self._brick = int(brick)
        self._shape = (nx, ny, nz)
        self._brick_dims = brick_dims((nx, ny, nz), brick)
        self._guide = None
        self._has = {"ice": ice_fraction is not None,
                     "rain": rain_fraction is not None}
        shares = ice_share.shares_texels(ice_fraction, rain_fraction,
                                         sigma.shape)
        self._shares_tex = (None if shares is None else
                            ice_share.upload_shares(self.device, shares))
        # The majorants, from the field as the shader reads it
        # (shader/bricks.wgsl; brick_majorant and empty_reach say the same).
        builder = self._bricks
        if self._nest is not None:
            self._nest.table = self._height_table(self._nest.z)
            self._write_boxes(box)
            builder = BrickBuilder(self.device, periodic=self.periodic,
                                   scene=self._nest.scene(self))
        self._majorant_buf = builder.build(self._store, brick)

    def _height_table(self, z):
        """A level's height table (levels.height_table) as bindings 9 and 10
        take it; the stand-in for None, even levels."""
        if z is None:
            return self._dummy_table
        table = levels.height_table(z)
        rows, width = table.shape[:2]
        return self._texture((width, rows, 1), "2d", "rgba32float",
                             table.tobytes(), width * 16)

    def _write_boxes(self, box) -> None:
        """The uniform block with the field's box and its nest's, which is
        all of it that the majorants are made by."""
        bmin, bmax = ([float(v) for v in corner] for corner in box)
        state = SceneState(bmin=bmin, bmax=bmax, periodic=self.periodic,
                           ocean_enabled=False, **self._nest.boxes())
        view = ViewState(camera_position=bmin, azimuth=0.0, elevation=0.0,
                         fov=40.0, output_size=(64, 64), render_size=(64, 64),
                         sun_azimuth=0.0, sun_elevation=90.0)
        self.device.queue.write_buffer(self._uniform_buf, 0, pack_uniforms(
            state, view, field=self._store.shape).tobytes())

    def set_phase(self, liquid: "scattering.PhaseFunction",
                  ice: Optional["scattering.PhaseFunction"] = None,
                  rain: Optional["scattering.PhaseFunction"] = None, *,
                  peak_share: float = 0.0) -> None:
        """What the cloud scatters with: the droplets' phase function and
        albedo, the ice crystals' and the rain's (scattering.liquid(),
        scattering.ice(...) and scattering.rain()). `ice` and `rain` are needed
        by a field uploaded with a share of them, and unused by any other.

        `peak_share` > 0 turns on the shader's treatment of the forward
        peak (the top of pathtrace.wgsl), with each function's peak holding
        that share of its energy in every channel (PhaseFunction
        .without_peak). 0, the default, follows the peak literally.
        """
        if not 0.0 <= peak_share < 1.0:
            raise ValueError(f"peak_share is in [0, 1); got {peak_share}")
        for name, p in (("liquid", liquid), ("ice", ice), ("rain", rain)):
            if p is not None and not isinstance(p, scattering.PhaseFunction):
                raise TypeError(f"{name} is a scattering.PhaseFunction; got "
                                f"{type(p).__name__}")
        if liquid is None:
            raise ValueError("the droplets' phase function is needed")
        self._scatterers = {"liquid": liquid, "ice": ice, "rain": rain}
        self._peak_share = float(peak_share)
        self._phase_buf = None

    # -- rendering ----------------------------------------------------------

    def _ocean_tile(self):
        """The ocean's wave slopes (surfaces.surface_tile_texture), loaded
        once."""
        if self._ocean_tex is None:
            self._ocean_tex = surface_tile_texture(self.device, self.wgpu,
                                                   "ocean")
        return self._ocean_tex

    def _scene_group(self, sea: bool = False):
        """Group 0 as the tracer binds it: the uniform block, the field and
        its nest, the kinds' shares, and with `sea` the sea's wave tile;
        stand-ins for the rest."""
        nest = self._nest
        return self.device.create_bind_group(
            layout=self._scene_layout, entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buf,
                                            "offset": 0,
                                            "size": UNIFORM_NBYTES}},
                {"binding": 1, "resource": self._vol_tex.create_view()},
                {"binding": 2, "resource": self._clamp_sampler},
                {"binding": 3, "resource": (self._ocean_tile() if sea
                                            else self._dummy_2d
                                            ).create_view()},
                {"binding": 4, "resource": self._ocean_sampler},
                {"binding": 5, "resource": (nest.tex if nest
                                            else self._dummy_3d
                                            ).create_view()},
                {"binding": 6, "resource": self._wrap_sampler},
                {"binding": 7, "resource": self._dummy_3d.create_view()},
                {"binding": 8, "resource": (self._shares_tex or self._dummy_3d
                                            ).create_view()},
                {"binding": 9, "resource": (self._level_z_tex
                                            or self._dummy_table
                                            ).create_view()},
                {"binding": 10, "resource": (nest.table if nest
                                             else self._dummy_table
                                             ).create_view()},
                {"binding": 11, "resource": self._store.index.create_view()},
            ])

    def _levels_in(self, state: SceneState):
        """The heights the shader's lengths follow (brick_geometry): the
        field's levels where they are uneven, checked against the scene's
        box, else None."""
        if self._z_levels is not None:
            levels.check_box(self._z_levels, state.bmin[2], state.bmax[2],
                             self._shape[2])
        return self._z_levels

    def _require_boxes(self, state: SceneState) -> None:
        """Raise unless the scene has the nest this field was uploaded with,
        or none, and both boxes where they were: the majorants are of both."""
        nest = self._nest
        if bool(state.nested) != (nest is not None):
            raise ValueError(
                f"the scene {'has' if state.nested else 'has not'} a nest, and "
                f"the field was uploaded {'with' if nest else 'without'} one")
        if nest is not None:
            asked = (state.bmin, state.bmax, state.nest_bmin, state.nest_bmax)
            held = (*nest.outer, nest.bmin, nest.bmax)
            if not all(np.allclose(a, b, rtol=0, atol=1e-6)
                       for a, b in zip(asked, held)):
                raise ValueError(
                    f"the field and its nest were uploaded for the boxes "
                    f"{held}; the scene has {asked}")

    def ray_tau(self, state: SceneState, direction,
                reach_m: Optional[float] = None) -> np.ndarray:
        """The optical depth from the centre of every brick along the unit
        vector `direction` to the edge of the box, or over the first
        `reach_m` metres of that: (z, y, x) over the bricks. pt_guide's
        march, pointed anywhere."""
        if self._vol_tex is None:
            raise RuntimeError("call upload_volume() before ray_tau()")
        self._require_boxes(state)
        wgpu, d = self.wgpu, self.device
        dx, dy, dz = (float(v) for v in direction)
        view = ViewState(
            camera_position=list(state.bmin), azimuth=0.0, elevation=0.0,
            fov=40.0, output_size=(64, 64), render_size=(64, 64),
            sun_azimuth=math.degrees(math.atan2(dx, dy)),
            sun_elevation=math.degrees(math.asin(max(-1.0, min(1.0, dz)))))
        d.queue.write_buffer(self._uniform_buf, 0,
                             pack_uniforms(
                                 state, view,
                                 field=self._store.shape).tobytes())
        z = self._levels_in(state)
        brick_size, _, guide_step = brick_geometry(
            self._shape, state.bmin, state.bmax, self._brick, z)
        params = params_layout().pack(
            brick_dims=self._brick_dims, brick_size=brick_size,
            brick_voxels=self._brick, guide_step=guide_step, guide_centres=1,
            guide_reach=0.0 if reach_m is None else reach_m)
        d.queue.write_buffer(self._params_buf, 0, params.tobytes())
        bx, by, bz = self._brick_dims
        count = bx * by * bz
        out = d.create_buffer(size=count * 4, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        group = d.create_bind_group(layout=self._guide_layout, entries=[
            {"binding": 0, "resource": {"buffer": self._params_buf,
                                        "offset": 0, "size": self._params_buf.size}},
            {"binding": 9, "resource": {"buffer": out, "offset": 0,
                                        "size": out.size}},
        ])
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._pipelines["pt_guide"])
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
        """The sun's roulette's guide for this scene and sun, as a buffer:
        per brick, the least optical depth toward the sun over its corners
        (pt_guide, then pt_guide_least).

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
        bricks = bx * by * bz
        out = d.create_buffer(size=corners * 4, usage=wgpu.BufferUsage.STORAGE)
        least = d.create_buffer(size=bricks * 4, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))

        def whole(buf):
            return {"buffer": buf, "offset": 0, "size": buf.size}
        params = whole(self._params_buf)
        guide_group = d.create_bind_group(layout=self._guide_layout, entries=[
            {"binding": 0, "resource": params},
            {"binding": 9, "resource": whole(out)}])
        least_group = d.create_bind_group(layout=self._least_layout, entries=[
            {"binding": 0, "resource": params},
            {"binding": 9, "resource": whole(out)},
            {"binding": 11, "resource": whole(least)}])
        enc = d.create_command_encoder()
        for pipeline, group, count in (
                (self._pipelines["pt_guide"], guide_group, corners),
                (self._pipelines["pt_guide_least"], least_group, bricks)):
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, scene_group)
            cp.set_bind_group(1, self._empty_group)
            cp.set_bind_group(2, group)
            cp.dispatch_workgroups(min(math.ceil(count / WORKGROUP),
                                       GUIDE_ROW // WORKGROUP),
                                   math.ceil(count / GUIDE_ROW), 1)
            cp.end()
        d.queue.submit([enc.finish()])
        out.destroy()
        self._guide = (key, least)
        return least

    def majorants(self) -> np.ndarray:
        """The majorant grid as the walk reads it, (bx, by, bz) float32: a
        majorant (m^-1), or minus the empty reach (shader/bricks.wgsl)."""
        if self._majorant_buf is None:
            raise RuntimeError("call upload_volume() before majorants()")
        return np.frombuffer(self.device.queue.read_buffer(
            self._majorant_buf), np.float32).reshape(self._brick_dims).copy()

    def render(self, state: SceneState, view: ViewState, *, spp: int,
               air: "atmosphere.Air",
               wind_speed: Optional[float] = None,
               sun_irradiance=radiance.SUN_IRRADIANCE,
               sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG,
               shadow_roulette: float = 0.1, weight_roulette: float = 0.1,
               aim: float = 0.0, sun_roulette: float = 0.3,
               seed: int = 0, steps: int = 64, walk: int = 4,
               lanes: int = DEFAULT_LANES,
               sea_range_m: Optional[float] = None,
               escape_radiance=(0.0, 0.0, 0.0),
               air_unshadowed: bool = False,
               time_limit_s: Optional[float] = None,
               progress=None) -> PathTraceResult:
        """Trace `spp` samples in every pixel of `view`.

        `air` is the atmosphere.Air around the cloud: always there, though
        atmosphere.Air.none() takes it out for a test. `wind_speed` (m/s)
        sets the slopes of the sea's unresolved waves (COX_MUNK), and is
        needed where the scene has the sea (state.ocean_enabled), within
        WIND_RANGE_M_S. `sun_irradiance` is the sun's above the atmosphere
        on a plane facing it, per channel; the radiance returned is in its
        units per steradian.

        `shadow_roulette` and `weight_roulette` are the thresholds of the
        shader's two roulettes (0 turns one off); neither changes the mean.
        `aim` is the share of scattered directions drawn about the sun and
        weighted to match (the scattering in pt_step says why); it changes
        the noise and not the mean. `sun_roulette` > 0 is the threshold of
        the sun's roulette (the top of pathtrace.wgsl): a scattering's
        shadow ray is walked with probability min(1, T / sun_roulette), T
        the guide's guess at its transmittance; it changes the noise and not
        the mean. `lanes` is the paths in flight at once, `steps` the rounds
        each takes in one dispatch and `walk` the tracker steps of a round;
        none changes a sample. `sea_range_m` is how far along a ray the sea
        reaches before the ray is taken to leave the scene
        (DEFAULT_SEA_RANGE_M).

        For tests: `escape_radiance` is what a ray finds where it leaves the
        scene, per channel (0, the truth, by default; 1 with no sun makes a
        furnace), and `air_unshadowed` lights the air as if no cloud stood
        between it and the sun.

        With `time_limit_s` the stepping stops there, and the result's
        `complete` says whether every pixel had its `spp`;
        `progress(samples_done, lanes_resting, seconds)` is called after
        each batch.
        """
        wgpu, d = self.wgpu, self.device
        for name, have in (("upload_volume", self._vol_tex),
                           ("set_phase", self._scatterers.get("liquid"))):
            if have is None:
                raise RuntimeError(f"call {name}() before render()")
        if not isinstance(air, atmosphere.Air):
            raise TypeError(f"air is an atmosphere.Air; got "
                            f"{type(air).__name__}")
        self._require_boxes(state)
        if bool(state.periodic) != self.periodic:
            raise ValueError(
                f"the scene is {'' if state.periodic else 'not '}periodic "
                f"and this PathTracer was made with periodic="
                f"{self.periodic}")
        z_levels = self._levels_in(state)
        if state.bmin[2] < state.ocean_z:
            raise ValueError(
                f"the cloud's box starts below the floor (z = "
                f"{state.ocean_z}): the shader takes everything under the "
                f"floor to be outside the scene")
        if spp < 1:
            raise ValueError(f"spp must be at least 1; got {spp}")
        for name, has in self._has.items():
            if has and self._scatterers[name] is None:
                raise RuntimeError(
                    f"the field was uploaded with a share of {name}: "
                    f"set_phase() needs the {name} too")
        # The tables this field reads, in the shader's order: the kinds'
        # (shader/ice.wgsl), then their rests. Those of a kind the field has
        # not are left out, and the rests without the peak treatment.
        liquid = self._scatterers["liquid"]
        ice, rain = (self._scatterers[name] if has else None
                     for name, has in self._has.items())
        kinds, share = (liquid, ice, rain), self._peak_share
        held = self._phase_buf
        if (held is None or held[1] != share
                or any(a is not b for a, b in zip(held[0], kinds))):
            tables = [*kinds, *(p.without_peak(share) if share > 0 and p
                                else None for p in kinds)]
            self._phase_buf = kinds, share, d.create_buffer_with_data(
                data=phase_buffer(tables).tobytes(),
                usage=wgpu.BufferUsage.STORAGE)
        phase_buf = self._phase_buf[2]
        w, h = (int(v) for v in view.render_size)
        d.queue.write_buffer(self._uniform_buf, 0,
                             pack_uniforms(
                                 state, view,
                                 field=self._store.shape).tobytes())
        pixels = w * h
        if pixels > MAX_ROUND_TICKETS:
            raise ValueError(f"an image of {pixels} pixels is more than one "
                             f"round's {MAX_ROUND_TICKETS} tickets")
        lanes = min(max(math.ceil(lanes / WORKGROUP), 1), 65535) * WORKGROUP
        # The film's sums are fixed point, with room for radiances of order
        # one (PT_RADIANCE_UNITS): the sun and what leaves the scene go to
        # the shader divided by the largest of them, and the sums come back
        # multiplied by it.
        params, scale = path_params(
            shape=self._shape, bmin=state.bmin, bmax=state.bmax,
            brick=self._brick, render_size=(w, h), fov=view.fov,
            liquid_coalbedo=liquid.coalbedo,
            ice_coalbedo=None if ice is None else ice.coalbedo,
            rain_coalbedo=None if rain is None else rain.coalbedo,
            peak_share=share, sea=bool(state.ocean_enabled),
            wind_speed=wind_speed, air=air_numbers(air),
            sun_irradiance=sun_irradiance, escape_radiance=escape_radiance,
            sun_half_angle_deg=sun_half_angle_deg,
            shadow_roulette=shadow_roulette, weight_roulette=weight_roulette,
            aim=aim, sun_roulette=sun_roulette, seed=seed, steps=steps,
            walk=walk, sea_range_m=sea_range_m,
            air_unshadowed=air_unshadowed, z_levels=z_levels)
        layout = params_layout()
        sea = bool(state.ocean_enabled)
        haze_tex = self._dummy_3d
        haze_share = air.haze_share()
        if layout.read(params, "haze_field") > 0.5:
            hx, hy, hz = haze_share.shape
            haze_tex = self._texture(
                (hz, hy, hx), "3d", "r16float",
                np.ascontiguousarray(haze_share.astype(np.float16)), hz * 2)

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
        scene_group = self._scene_group(sea)

        def whole(buf, size):
            return {"buffer": buf, "offset": 0, "size": size}
        sun_tau = self._dummy_buf
        if sun_roulette > 0:
            d.queue.write_buffer(self._params_buf, 0, params.tobytes())
            sun_tau = self._sun_tau(state, view, scene_group)
        path_groups = [d.create_bind_group(layout=self._path_layout, entries=[
            {"binding": 0, "resource": whole(self._params_buf, self._params_buf.size)},
            {"binding": 1, "resource": whole(self._majorant_buf,
                                             self._majorant_buf.size)},
            {"binding": 2, "resource": whole(buf, buf.size)},
            {"binding": 3, "resource": whole(film, film.size)},
            {"binding": 4, "resource": whole(phase_buf, phase_buf.size)},
            {"binding": 5, "resource": haze_tex.create_view()},
            {"binding": 7, "resource": whole(status, STATUS_NBYTES)},
            {"binding": 8, "resource": whole(sun_tau, sun_tau.size)},
        ]) for buf in lane_bufs]
        # pack_groups[k] packs buffer k into the other one.
        pack_groups = [d.create_bind_group(layout=self._pack_layout, entries=[
            {"binding": 2, "resource": whole(lane_bufs[k], lane_bufs[k].size)},
            {"binding": 7, "resource": whole(status, STATUS_NBYTES)},
            {"binding": 10, "resource": whole(lane_bufs[1 - k],
                                              lane_bufs[1 - k].size)},
        ]) for k in range(2)]

        zero = np.zeros(1, np.uint32).tobytes()
        batch = BatchSize(budget_s=SUBMIT_BUDGET_S, lanes_most=lanes,
                          workgroup=WORKGROUP, steps_most=steps)
        lanes_used, dispatches, finished, total_steps = 0, 0, 0, 0
        stopped = False
        violation = None        # the first one's words, if any
        cur = 0                 # the lane buffer being stepped
        t_start = time.perf_counter()
        # Rounds: each gives every pixel the same number of samples, as
        # many as fit one ticket counter.
        base = 0
        while base < spp and not stopped:
            round_spp = min(spp - base, MAX_ROUND_TICKETS // pixels)
            tickets = pixels * round_spp
            batch.begin_round()
            layout.write(params, tickets=tickets, sample_base=base,
                         steps=batch.steps)
            d.queue.write_buffer(self._params_buf, 0, params.tobytes())
            if base:
                # Every lane is at rest (PT_DONE) and the counter is past
                # its end: both start again from zero. The film goes on.
                enc = d.create_command_encoder()
                enc.clear_buffer(lane_bufs[cur])
                enc.clear_buffer(status)
                d.queue.submit([enc.finish()])
            begun = batch.lanes     # the lanes that have had a dispatch
            stepped = begun         # and those that get the next
            spare_lanes = 0         # see the packing below
            got = 0
            while got < tickets:
                t0 = time.perf_counter()
                enc = d.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self._pipelines["pt_step"])
                cp.set_bind_group(0, scene_group)
                cp.set_bind_group(1, self._empty_group)
                cp.set_bind_group(2, path_groups[cur])
                for _ in range(batch.dispatches):
                    cp.dispatch_workgroups(math.ceil(stepped / WORKGROUP),
                                           1, 1)
                cp.end()
                d.queue.submit([enc.finish()])
                # Reading the status waits for the batch.
                words = np.frombuffer(d.queue.read_buffer(status), np.uint32)
                (_next, resting, got, _, steps_low, steps_high,
                 found) = words[:STATUS_WORDS]
                if found and violation is None:
                    violation = dict(zip(VIOLATION_FIELDS, (
                        float(v) for v in words[STATUS_WORDS:].view(
                            np.float32))))
                got = int(got)
                round_steps = int(steps_low) + (int(steps_high) << 32)
                dispatches += batch.dispatches
                lanes_used = max(lanes_used, begun)
                took = time.perf_counter() - t0
                elapsed = time.perf_counter() - t_start
                if progress is not None:
                    progress(finished + got, int(resting), elapsed)
                if time_limit_s is not None and elapsed >= time_limit_s:
                    stopped = got < tickets
                    break
                batch.took(took, all_flying=resting == 0)
                if resting == 0:
                    begun = stepped = batch.lanes
                if batch.steps != layout.read(params, "steps"):
                    layout.write(params, steps=batch.steps)
                    d.queue.write_buffer(self._params_buf, 0,
                                         params.tobytes())
                # The tail: pack the lanes in flight into the other buffer
                # and step only those.
                flying = begun + spare_lanes - int(resting)
                if (got < tickets and stepped > PACK_FLOOR
                        and flying <= PACK_SHARE * stepped):
                    d.queue.write_buffer(status, 12, zero)
                    enc = d.create_command_encoder()
                    enc.clear_buffer(lane_bufs[1 - cur])
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(self._pipelines["pt_pack"])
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

        film_words = np.frombuffer(d.queue.read_buffer(film),
                                   np.uint32).reshape(h, w, PIXEL_WORDS).copy()
        # A run that stopped short leaves its lanes for whoever asks why:
        # (lanes, 32) words, the shader's Lane struct.
        self.unfinished_lanes = None
        if stopped:
            self.unfinished_lanes = np.frombuffer(
                d.queue.read_buffer(lane_bufs[cur]),
                np.uint32).reshape(-1, 32).copy()
        for buf in (*lane_bufs, film, status):
            buf.destroy()

        return PathTraceResult(
            **resolve_film(film_words, scale), seconds=seconds,
            dispatches=dispatches, steps=total_steps,
            lanes=lanes_used,
            complete=bool(not stopped and finished == pixels * spp),
            violation=violation, film=film_words)
