"""The cloud phase functions, on the angle grids they are tabulated on.

Liquid: Bouthors (2008), Mie scattering by a cloud droplet distribution,
at 1801 angles 0.1 degrees apart. It comes in two parts, the forward
diffraction peak (`Mie0`, zero beyond 7.8 degrees) and the rest (`MiePF3`,
per colour channel). The function used here is half of each, each part
normalised over the sphere first: the weight behold has always given them,
and the one that puts the asymmetry parameter at 0.87, where Mie theory has
it for cloud droplets. (Added as the parts are stored, the peak would carry
17% and g would be 0.79.) The `*_normalized.txt` files hold the parts
backward angle first.

Ice: the general habit mixture of severely roughened crystals of Baum et
al., effective radius 30 um, at the database's own 498 angles (0.01 degrees
apart near forward). `IceP11.txt` holds the angles beside the values; g is
0.80.

Both are returned forward angle first, as (angles in degrees, values), for
one colour channel or in grey (luminance weights on the three). The values'
scale is arbitrary: a reader normalises.

Each function also comes as two parts, a forward peak that holds
PEAK_SHARE of its energy and the rest (liquid_rest, ice_rest), for a reader
that treats light scattered through the peak as not turned at all (the
path tracer's shadow rays). Liquid's parts are Bouthors' own. Ice's are cut
here: the rest is the function capped at the level that leaves the peak
that share, which is its value 6 degrees from forward.

A reader that wants a function evenly spaced in the scattering cosine
(Mitsuba's `tabphase`) takes it from cosine_table(), which says how the
forward peak survives the change of grid.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE_DIR = Path(__file__).resolve().parent / "Mie_tables"
LUMINANCE = np.array((0.2126, 0.7152, 0.0722))
LIQUID_PEAK_WEIGHT = 0.5
# The share of each function's energy in its forward peak, when it is taken
# in two parts. One number for both, so that a reader who needs it along a
# ray does not have to ask what phase the cloud is there.
PEAK_SHARE = LIQUID_PEAK_WEIGHT
CHANNELS = ("R", "G", "B", "gray")
# Nodes of a cosine_table: 2^16 intervals, the first of them 0.3 degrees of
# angle at the forward end.
COSINE_NODES = 65537


def _channel(rgb: np.ndarray, channel: str) -> np.ndarray:
    """One column of an (angles, 3) table, or its luminance."""
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}; got {channel!r}")
    if channel == "gray":
        return rgb @ LUMINANCE
    return rgb[:, "RGB".index(channel)]


def sphere_integral(angles_deg, values) -> float:
    """2 pi times the integral of values over the scattering cosine, with
    the values linear in the cosine between the tabulated angles."""
    mu = np.cos(np.radians(np.asarray(angles_deg, np.float64)))
    v = np.asarray(values, np.float64)
    return float(2.0 * np.pi * np.sum(0.5 * (v[1:] + v[:-1])
                                      * (mu[:-1] - mu[1:])))


def asymmetry(angles_deg, values) -> float:
    """The mean scattering cosine, g, under the same reading."""
    mu = np.cos(np.radians(np.asarray(angles_deg, np.float64)))
    v = np.asarray(values, np.float64)
    # The integral of (a linear function) x mu over each interval, exactly.
    dm = mu[:-1] - mu[1:]
    first = np.sum(dm * (v[:-1] * (2 * mu[:-1] + mu[1:])
                         + v[1:] * (mu[:-1] + 2 * mu[1:])) / 6.0)
    return float(2.0 * np.pi * first / sphere_integral(angles_deg, values))


@lru_cache(maxsize=None)
def liquid_phase(channel: str = "gray"):
    """(angles, values) of the liquid phase function, forward first. The
    peak is one table for every channel; the rest has three."""
    peak = np.loadtxt(TABLE_DIR / "Mie0_normalized.txt")[::-1]
    rest = _channel(np.loadtxt(TABLE_DIR / "MiePF3_normalized.txt")[::-1],
                    channel)
    if peak.shape != (1801,) or rest.shape != (1801,):
        raise ValueError("the liquid Mie tables are 1801 values, one per "
                         "0.1 degree; these are not")
    angles = 0.1 * np.arange(1801)
    w = LIQUID_PEAK_WEIGHT
    values = (w * peak / sphere_integral(angles, peak)
              + (1.0 - w) * rest / sphere_integral(angles, rest))
    return angles, values


@lru_cache(maxsize=None)
def ice_phase(channel: str = "gray"):
    """(angles, values) of the ice phase function, forward first."""
    table = np.loadtxt(TABLE_DIR / "IceP11.txt")
    angles = table[:, 0]
    if angles[0] != 0.0 or angles[-1] != 180.0 or np.any(np.diff(angles) <= 0):
        raise ValueError("IceP11.txt's angles must rise from 0 to 180 degrees")
    return angles, _channel(table[:, 1:4], channel)


@lru_cache(maxsize=None)
def liquid_rest(channel: str = "gray"):
    """(angles, values) of the liquid function without its forward peak:
    Bouthors' second table. With the peak it makes liquid_phase(), each
    carrying half."""
    rest = _channel(np.loadtxt(TABLE_DIR / "MiePF3_normalized.txt")[::-1],
                    channel)
    return 0.1 * np.arange(1801), rest


@lru_cache(maxsize=None)
def ice_rest(channel: str = "gray"):
    """(angles, values) of the ice function without its forward peak: the
    function capped at the level that leaves PEAK_SHARE of its energy above
    the cap. One angle is added, where the function crosses the cap."""
    angles, values = ice_phase(channel)
    x = 2.0 * np.sin(0.5 * np.radians(angles)) ** 2
    v = values / sphere_integral(angles, values)

    def capped(level):
        """The nodes with one added wherever the function crosses `level`,
        the function capped there, and the energy above the cap."""
        cross = np.nonzero((v[:-1] - level) * (v[1:] - level) < 0)[0]
        f = (v[cross] - level) / (v[cross] - v[cross + 1])
        xs = np.concatenate((x, x[cross] + f * (x[cross + 1] - x[cross])))
        vs = np.concatenate((v, np.full(cross.size, level)))
        order = np.argsort(xs, kind="stable")
        xs, vs = xs[order], vs[order]
        e = np.maximum(vs - level, 0.0)
        over = 2.0 * np.pi * np.sum(0.5 * (e[1:] + e[:-1]) * np.diff(xs))
        return xs, np.minimum(vs, level), over

    lo, hi = float(v.min()), float(v.max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if capped(mid)[2] > PEAK_SHARE:
            lo = mid
        else:
            hi = mid
    xs, rest, _ = capped(0.5 * (lo + hi))
    return np.degrees(2.0 * np.arcsin(np.sqrt(0.5 * xs))), rest


def cosine_table(angles_deg, values, nodes: int = COSINE_NODES) -> np.ndarray:
    """The function at `nodes` values evenly spaced in the scattering cosine
    from -1 (backward) to 1 (forward): the grid Mitsuba's `tabphase` reads,
    in the order it reads it.

    Each value is the function's mean over the node's own interval of
    cosine (half an interval at the two ends), not its value at the node.
    Read back as linear between nodes, the result has the original's
    integral exactly, and so the forward peak keeps its energy although a
    grid even in cosine cannot draw its shape: the peak is a fraction of a
    degree wide, and the first interval at the forward end is 0.3 degrees.
    """
    x = 2.0 * np.sin(0.5 * np.radians(np.asarray(angles_deg, np.float64))) ** 2
    v = np.asarray(values, np.float64)
    if abs(x[0]) > 1e-12 or abs(x[-1] - 2.0) > 1e-9 or np.any(np.diff(x) <= 0):
        raise ValueError("the angles must rise from 0 to 180 degrees")
    h = np.diff(x)
    whole = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * h)))

    def integral_to(at):
        """The integral of the function from x = 0 (forward) to `at`."""
        i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, x.size - 2)
        d = at - x[i]
        return whole[i] + v[i] * d + (v[i + 1] - v[i]) * d * d / (2.0 * h[i])

    step = 2.0 / (nodes - 1)
    centre = np.linspace(2.0, 0.0, nodes)          # backward first
    lo = np.clip(centre - 0.5 * step, 0.0, 2.0)
    hi = np.clip(centre + 0.5 * step, 0.0, 2.0)
    return (integral_to(hi) - integral_to(lo)) / (hi - lo)
