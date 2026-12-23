"""What cloud droplets, rain and ice crystals do to light: phase functions and albedos.

    from cloudyview import scattering
    drops = scattering.liquid()
    rain = scattering.rain()                       # rainbow at 138 degrees
    ice = scattering.ice("column", "smooth")       # 22 degree halo

Each is a PhaseFunction: values per colour channel (red, green, blue, each a
band 0.05 um wide centred on 0.65, 0.55 and 0.45 um) at angles from forward to
backward, in sr^-1, integrating to 1 over the sphere. Between its angles a
function is linear in the cosine of the scattering angle; the renderers read
it so and the integrals here are taken so.

Liquid is Lorenz-Mie theory for droplets of effective radius 10 um, and rain the
same for the sizes of Marshall and Palmer (1948) at 600 um. Ice is the
database of Yang et al. (2013) and Bi and Yang (2017): nine crystal types at
three surface roughnesses, each with a size distribution of effective diameter
60 um, twice the effective radius that optical_depth.py takes for ice.
tools/make_phase_tables.py computes them, says how, and writes
phase_tables.npz.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parent / "phase_tables.npz"

# The crystal types and surface roughnesses, and the tables' names for them.
HABITS = {
    "column": "single_column",
    "hollow column": "hollow_column",
    "plate": "plate",
    "droxtal": "droxtal",
    "bullet rosette": "SBR",
    "hollow bullet rosette": "HBR",
    "8 columns": "8_columns",
    "5 plates": "5_plates",
    "10 plates": "10_plates",
}
ROUGHNESS = {"smooth": 0.0, "moderate": 0.03, "severe": 0.5}
DEFAULT_HABIT = "8 columns"
DEFAULT_ROUGHNESS = "moderate"

# The share of a function's energy in its forward peak, when it is taken in
# two parts (without_peak). One number for every function and channel, so that
# a shadow ray does not have to ask what it is passing through.
PEAK_SHARE = 0.5


@dataclass(frozen=True)
class PhaseFunction:
    """One phase function per colour channel."""
    angles_deg: np.ndarray      # (n,), rising from 0 to 180
    values: np.ndarray          # (n, 3), sr^-1
    coalbedo: np.ndarray        # (3,), one minus the single-scattering albedo

    @property
    def one_minus_mu(self) -> np.ndarray:
        """One minus the cosine of each angle, without cancellation."""
        return 2.0 * np.sin(0.5 * np.radians(self.angles_deg)) ** 2

    @property
    def asymmetry(self) -> np.ndarray:
        """The mean cosine of the scattering angle, g, per channel."""
        x, v = self.one_minus_mu, self.values
        h = np.diff(x)[:, None]
        a, b = x[:-1, None], x[1:, None]
        # int P (1 - mu) over each interval, exactly, P linear across it.
        mean_x = 2.0 * np.pi * np.sum(
            h * (v[:-1] * (2 * a + b) + v[1:] * (a + 2 * b)) / 6.0, axis=0)
        return 1.0 - mean_x

    def without_peak(self, share: float = PEAK_SHARE) -> "PhaseFunction":
        """The function with its forward peak cut off, normalised to 1.

        Each channel is capped at the level that leaves `share` of its energy
        above the cap. The angles where a channel crosses its cap are added,
        so the result has a few more angles than this.
        """
        if not 0.0 < share < 1.0:
            raise ValueError(f"share is in (0, 1); got {share}")
        x = self.one_minus_mu
        caps = [_cap(x, self.values[:, c], share) for c in range(3)]
        at = [x]
        for c, level in enumerate(caps):
            v = self.values[:, c]
            i = np.nonzero((v[:-1] - level) * (v[1:] - level) < 0)[0]
            at.append(x[i] + (v[i] - level) / (v[i] - v[i + 1])
                      * (x[i + 1] - x[i]))
        nodes = np.unique(np.concatenate(at))
        rest = np.stack([np.minimum(np.interp(nodes, x, self.values[:, c]),
                                    caps[c]) for c in range(3)], axis=1)
        rest /= sphere_integral(nodes, rest)
        return PhaseFunction(np.degrees(2.0 * np.arcsin(np.sqrt(0.5 * nodes))),
                             rest, self.coalbedo)


def sphere_integral(one_minus_mu, values) -> np.ndarray:
    """2 pi times the integral of values over the cosine, the values linear
    in it between nodes. `values` is (n,) or (n, channels)."""
    h = np.diff(np.asarray(one_minus_mu, np.float64))
    v = np.asarray(values, np.float64)
    return 2.0 * np.pi * np.tensordot(h, 0.5 * (v[1:] + v[:-1]), axes=(0, 0))


def _cap(x, v, share) -> float:
    """The level above which the function holds `share` of its energy."""
    def above(level):
        i = np.nonzero((v[:-1] - level) * (v[1:] - level) < 0)[0]
        cross = x[i] + (v[i] - level) / (v[i] - v[i + 1]) * (x[i + 1] - x[i])
        xs = np.sort(np.concatenate((x, cross)))
        return sphere_integral(xs, np.maximum(np.interp(xs, x, v) - level, 0.0))

    lo, hi = float(v.min()), float(v.max())
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if above(mid) > share else (lo, mid)
    return 0.5 * (lo + hi)


@lru_cache(maxsize=1)
def _tables() -> dict:
    with np.load(TABLES) as z:
        return {k: z[k] for k in z.files}


def _checked(angles, values, coalbedo) -> PhaseFunction:
    """In double precision, its integral exactly 1 in the table's reading."""
    angles = np.asarray(angles, np.float64)
    values = np.asarray(values, np.float64)
    x = 2.0 * np.sin(0.5 * np.radians(angles)) ** 2
    total = sphere_integral(x, values)
    if np.any(np.abs(total - 1.0) > 1e-5):
        raise ValueError(f"{TABLES.name}: a phase function integrates to "
                         f"{total}, not 1")
    return PhaseFunction(angles, values / total, np.asarray(coalbedo, float))


@lru_cache(maxsize=None)
def liquid() -> PhaseFunction:
    """Cloud droplets."""
    t = _tables()
    return _checked(t["liquid_angle_deg"], t["liquid_P"], t["liquid_coalbedo"])


@lru_cache(maxsize=None)
def rain() -> PhaseFunction:
    """Raindrops. One table serves every rain rate: with the size of the drops
    only the forward peak's width (all of it within a twentieth of a degree)
    and the bow's sharpness change."""
    t = _tables()
    return _checked(t["rain_angle_deg"], t["rain_P"], t["rain_coalbedo"])


@lru_cache(maxsize=None)
def ice(habit: str = DEFAULT_HABIT,
        roughness: str = DEFAULT_ROUGHNESS) -> PhaseFunction:
    """Ice crystals of one type (HABITS) and surface roughness (ROUGHNESS)."""
    if habit not in HABITS:
        raise ValueError(f"habit is one of {list(HABITS)}; got {habit!r}")
    if roughness not in ROUGHNESS:
        raise ValueError(f"roughness is one of {list(ROUGHNESS)}; "
                         f"got {roughness!r}")
    t = _tables()
    i = list(t["ice_habits"]).index(HABITS[habit])
    j = list(t["ice_roughness"]).index(ROUGHNESS[roughness])
    return _checked(t["ice_angle_deg"], t["ice_P"][i, j], t["ice_coalbedo"][i, j])
