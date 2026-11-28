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

Both are returned forward angle first, in grey (luminance weights on the
colour channels), as (angles in degrees, values). The values' scale is
arbitrary: a reader normalises.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE_DIR = Path(__file__).resolve().parent / "Mie_tables"
LUMINANCE = np.array((0.2126, 0.7152, 0.0722))
LIQUID_PEAK_WEIGHT = 0.5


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
def liquid_phase():
    """(angles, values) of the liquid phase function, forward first."""
    peak = np.loadtxt(TABLE_DIR / "Mie0_normalized.txt")[::-1]
    rest = np.loadtxt(TABLE_DIR / "MiePF3_normalized.txt")[::-1] @ LUMINANCE
    if peak.shape != (1801,) or rest.shape != (1801,):
        raise ValueError("the liquid Mie tables are 1801 values, one per "
                         "0.1 degree; these are not")
    angles = 0.1 * np.arange(1801)
    w = LIQUID_PEAK_WEIGHT
    values = (w * peak / sphere_integral(angles, peak)
              + (1.0 - w) * rest / sphere_integral(angles, rest))
    return angles, values


@lru_cache(maxsize=None)
def ice_phase():
    """(angles, values) of the ice phase function, forward first."""
    table = np.loadtxt(TABLE_DIR / "IceP11.txt")
    angles = table[:, 0]
    if angles[0] != 0.0 or angles[-1] != 180.0 or np.any(np.diff(angles) <= 0):
        raise ValueError("IceP11.txt's angles must rise from 0 to 180 degrees")
    return angles, table[:, 1:4] @ LUMINANCE
