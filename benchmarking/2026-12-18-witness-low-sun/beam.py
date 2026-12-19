#!/usr/bin/env python
"""How much of the sun's beam reaches a height through the renderers' air,
over a flat Earth (what they have) and over a round one.

    python benchmarking/2026-12-18-witness-low-sun/beam.py

The air mass is the integral of exp(-z / H) along the ray toward the sun over
that of the column above the same height. Flat: 1 / sin(elevation). Round:
the integral along a straight ray over a sphere, done numerically. Refraction
is left out: at 0.5 deg it bends the beam by about 0.4 deg and shortens the
path, so the real beam is brighter still (Kasten and Young's 1989 fit to the
refracted air, for the molecules from the ground, is printed beside it).
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                             # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.soar.pathtracer import air_numbers                 # noqa: E402

EARTH_M = 6.371e6
ELEVATIONS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)


def round_mass(z0, elevation, height, radius=EARTH_M):
    """Metres of air at z = 0's density along the ray from z0."""
    up = np.sin(np.radians(elevation))
    r0 = radius + z0
    # Out to 12 scale heights up, in steps even in the square root of s,
    # which resolves the start.
    top = z0 + 12.0 * height
    far = -r0 * up + np.sqrt((r0 * up) ** 2 + (radius + top) ** 2 - r0 ** 2)
    q = np.linspace(0.0, 1.0, 200001)
    s = far * q * q
    z = z0 + (2.0 * r0 * s * up + s * s) / (
        np.sqrt(r0 * r0 + 2.0 * r0 * s * up + s * s) + r0)
    return np.trapezoid(np.exp(-z / height) * 2.0 * far * q, q)


def flat_mass(z0, elevation, height):
    return height * np.exp(-z0 / height) / np.sin(np.radians(elevation))


def kasten_young(elevation):
    return 1.0 / (np.sin(np.radians(elevation))
                  + 0.50572 * (elevation + 6.07995) ** -1.6364)


def main():
    n = air_numbers(Air(haze_dry=sa.DEFAULT_HAZE,
                        relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY))
    ray, hr = np.asarray(n["rayleigh"]), n["rayleigh_height"]
    haze, hh = float(n["haze_most"]), n["haze_height"]
    print(f"vertical depth from the sea: molecules {ray * hr}, haze "
          f"{haze * hh:.4f}")
    # Against a case with a known answer: a ray straight up.
    assert abs(round_mass(0.0, 90.0, hr) / hr - 1.0) < 1e-4
    print("\nair mass from the sea: elevation, flat, round molecules, round "
          "haze, Kasten and Young")
    for e in ELEVATIONS:
        print(f"  {e:5.1f} {flat_mass(0, e, hr) / hr:7.1f} "
              f"{round_mass(0, e, hr) / hr:7.1f} "
              f"{round_mass(0, e, hh) / hh:7.1f} {kasten_young(e):7.1f}")
    print("\nthe beam's transmittance to a height (red, green, blue), flat "
          "then round, and the ratio of their means")
    for name, z in (("the sea", 0.0), ("dycoms, 850 m", 850.0),
                    ("congestus, 3.9 km", 3875.0), ("8 km", 8000.0),
                    ("stratified and TWP-ICE, 15 km", 15000.0)):
        print(f"  {name}")
        for e in ELEVATIONS[:5]:
            t = [np.exp(-ray * m(z, e, hr) - haze * m(z, e, hh))
                 for m in (flat_mass, round_mass)]
            print(f"    {e:4.1f}  " + "   ".join(
                " ".join(f"{v:8.1e}" for v in q) for q in t)
                + f"   {t[1].mean() / t[0].mean():8.1f}")


if __name__ == "__main__":
    main()
