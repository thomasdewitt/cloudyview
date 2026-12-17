"""The heights of a field's levels, as the renderers read them.

Model levels are usually closer together near the ground than aloft. Every
renderer reads a field on its own levels at their own heights: level i is at
z[i], the field is linear in height between neighbouring levels, and the box
runs half a layer beyond the outermost levels. A height's data coordinate
along z, g (level i at g = i), is therefore piecewise linear in height, with
a kink at each inner level; beyond the outermost levels it goes on with
their spacing, so the box's faces are at g = -0.5 and g = n - 0.5. The 3D
textures hold the levels evenly in g.

Where the levels are evenly spaced (is_even) g is a straight line, and the
shaders compile without any of this (UNEVEN_LEVELS false). Otherwise the
hosts hand the shader height_table(z), which volume.wgsl's level_coord_z
and level_height read, and web/soar/levels.js builds the same table in the
browser (tests/app/test_levels_js.py holds the two together).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# Levels count as even when every one lies within this share of a layer of
# where an even grid between the outermost two would put it.
EVEN_TOLERANCE = 1e-3
# The most texels in a row of the table. Rows are added beyond it.
TABLE_WIDTH = 4096
# The table's bins per thinnest layer. At least two, so that a bin widened
# by half a bin on either side holds at most one inner level (see
# height_table); three leaves room for rounding.
BINS_PER_THINNEST = 3


def check_levels(z) -> np.ndarray:
    """`z` as float64 heights (m), refused unless they ascend strictly."""
    z = np.asarray(z, np.float64)
    if z.ndim != 1 or z.size < 2:
        raise ValueError(f"the levels are a list of two heights or more; got "
                         f"shape {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("the levels' heights must be finite")
    if np.any(np.diff(z) <= 0):
        raise ValueError("the levels' heights must ascend; flip the field "
                         "along z where they descend")
    return z


def box_z(z) -> Tuple[float, float]:
    """The box's bottom and top: half a layer beyond the outermost levels."""
    z = check_levels(z)
    return (float(z[0] - 0.5 * (z[1] - z[0])),
            float(z[-1] + 0.5 * (z[-1] - z[-2])))


def is_even(z) -> bool:
    """Whether the levels are evenly spaced, to EVEN_TOLERANCE of a layer."""
    z = check_levels(z)
    n = z.size
    step = (z[-1] - z[0]) / (n - 1)
    line = z[0] + step * np.arange(n)
    return bool(np.max(np.abs(z - line)) <= EVEN_TOLERANCE * step)


def even_levels(n: int, bottom: float, top: float) -> np.ndarray:
    """The heights of `n` even levels filling a box from `bottom` to `top`."""
    return bottom + (np.arange(n) + 0.5) * ((top - bottom) / n)


def uneven(z) -> bool:
    """Whether heights `z` (or None, for even levels) need a height table."""
    return z is not None and not is_even(z)


def check_box(z, bottom: float, top: float, n: int) -> np.ndarray:
    """`z`, checked as the heights of the `n` levels of a box from `bottom`
    to `top`: as many as the field has, with the box's faces half a layer
    beyond the outermost (to float32's rounding of the faces)."""
    z = check_levels(z)
    if z.size != n:
        raise ValueError(f"the field has {n} levels and {z.size} heights "
                         "were given")
    lo, hi = box_z(z)
    slack = 4 * np.finfo(np.float32).eps * max(abs(lo), abs(hi), 1.0)
    if abs(lo - bottom) > slack or abs(hi - top) > slack:
        raise ValueError(
            f"the box's z faces ({bottom}, {top}) are not half a layer beyond "
            f"the outermost levels, which puts them at ({lo}, {hi})")
    return z


def coord_z(z, heights) -> np.ndarray:
    """The data coordinate along z of each of `heights`: the definition the
    table encodes, in float64."""
    z = check_levels(z)
    h = np.asarray(heights, np.float64)
    i = np.clip(np.searchsorted(z, h, side="right") - 1, 0, z.size - 2)
    return i + (h - z[i]) / (z[i + 1] - z[i])


def height_at(z, g) -> np.ndarray:
    """The height of each data coordinate in `g`: coord_z inverted, in
    float64, going on beyond the outermost levels with their spacing."""
    z = check_levels(z)
    g = np.asarray(g, np.float64)
    i = np.clip(np.floor(g).astype(np.int64), 0, z.size - 2)
    return z[i] + (g - i) * (z[i + 1] - z[i])


def thinnest(z) -> float:
    """The least spacing of neighbouring levels (m)."""
    return float(np.min(np.diff(check_levels(z))))


def brick_heights(z, brick: int, count: int) -> np.ndarray:
    """The heights (m) of `count` bricks of `brick` levels each from the
    bottom of the box: brick k spans g = k * brick - 0.5 to (k + 1) * brick
    - 0.5, and the last may overhang the top (pathtrace.wgsl
    pt_brick_face_z)."""
    faces = height_at(z, np.arange(count + 1) * brick - 0.5)
    return np.diff(faces)


def height_table(z) -> np.ndarray:
    """What the shader reads for the levels at heights `z`: an rgba32float
    texture, (rows, width, 4) float32, as volume.wgsl's level_coord_z and
    level_height take it.

    All rows but the last cut the box's height into width * (rows - 1)
    equal bins, bin k at texel (k % width, k // width). A bin's texel is
    (z*, g*, slope below z*, slope above z*): g(h) = g* + (h - z*) times the
    slope on h's side of z* (levels per metre). z* is the one inner level
    within the bin widened by half a bin on either side, if there is one,
    with g* its index; otherwise it is the bin's middle and the two slopes
    are the same. The bins are a third of the thinnest layer at most, so the
    widened bin never holds two inner levels, and a height that rounding
    puts in the next bin is still read exactly.

    The last row's texel i is (z_i, z_{i+1} - z_i, z_i - z_{i-1}, 0), the
    outermost spacings standing in where a neighbour is missing: a data
    coordinate g with i = floor(g) clamped to [0, n - 1] is at height
    z_i + (g - i) times the second on or above level i, the third below it.
    """
    z = check_levels(z)
    n = z.size
    bottom, top = box_z(z)
    span = top - bottom
    thinnest = float(np.min(np.diff(z)))
    need = math.ceil(BINS_PER_THINNEST * span / thinnest)
    width = max(n, min(need, TABLE_WIDTH))
    rows = math.ceil(need / width)
    bins = width * rows
    step = span / bins
    slopes = 1.0 / np.diff(z)                  # segment i: z_i to z_{i+1}
    inner = z[1:-1]                            # the kinks, at levels 1..n-2

    k = np.arange(bins)
    lo = bottom + (k - 0.5) * step
    hi = bottom + (k + 1.5) * step
    first = np.searchsorted(inner, lo, side="left")
    past = np.searchsorted(inner, hi, side="right")
    if np.any(past - first > 1):
        raise AssertionError("a bin holds two levels; BINS_PER_THINNEST is "
                             "too small")
    table = np.zeros((rows + 1, width, 4), np.float64)
    fwd = table[:rows].reshape(-1, 4)
    kinked = past > first
    j = first[kinked] + 1                      # the level's own index
    fwd[kinked] = np.stack([z[j], j, slopes[j - 1], slopes[j]], axis=-1)
    plain = ~kinked
    middle = bottom + (k[plain] + 0.5) * step
    seg = np.clip(np.searchsorted(z, middle, side="right") - 1, 0, n - 2)
    fwd[plain] = np.stack([middle, coord_z(z, middle), slopes[seg],
                           slopes[seg]], axis=-1)

    up = np.append(np.diff(z), z[-1] - z[-2])
    down = np.insert(np.diff(z), 0, z[1] - z[0])
    table[rows, :n] = np.stack([z, up, down, np.zeros(n)], axis=-1)
    return table.astype(np.float32)


def table_coord_z(table: np.ndarray, bottom: float, top: float,
                  heights) -> np.ndarray:
    """volume.wgsl's reading of `table` at `heights`, in float32: for tests
    and for anyone checking a table by hand."""
    f = np.float32
    rows, width = table.shape[0] - 1, table.shape[1]
    bins = width * rows
    h = np.asarray(heights, f)
    at = (h - f(bottom)) / (f(top) - f(bottom)) * f(bins)
    k = np.clip(np.floor(at).astype(np.int64), 0, bins - 1)
    t = table[:rows].reshape(-1, 4)[k]
    slope = np.where(h < t[:, 0], t[:, 2], t[:, 3])
    return (t[:, 1] + (h - t[:, 0]) * slope).astype(f)
