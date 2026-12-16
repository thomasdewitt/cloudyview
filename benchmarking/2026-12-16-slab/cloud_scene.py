"""The scene both renderers are given: real cloud, liquid scattering, the sun,
and nothing else (no air, no sea, black all round)."""

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SIZE = (64, 48)
FOV = 50.0
SUN = (150.0, 45.0)             # azimuth, elevation
VIEWS = {                       # position in km from the box's middle, bearing
    "outside": ((-9.0, -13.0, 4.0), 35.0, -8.0),
    "below": ((0.0, -2.0, -2.6), 10.0, 50.0),
}
MU_NODES = 20001                # tabphase wants even steps in the cosine


def direction(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array((np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)))
