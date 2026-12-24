"""The air around the cloud: molecules and haze, as behold traces them.

Both fill everything above the sea and thin exponentially with height above
z = 0. The sun shines on the top of this atmosphere, and whatever light a
picture shows has come down through it, scattered in it, or both.

The molecules scatter by Rayleigh's phase function and absorb nothing. Their
cross section per molecule, per colour channel, is Bodhaine et al. (1999)'s
from first principles: the refractive index of standard air by Peck and
Reeder (1972) with their CO2 correction, the depolarisation of N2 and O2 by
Bates (1984), and the Lorentz-Lorenz form of the cross section (their Eqs.
18 to 23). It is averaged over each band of radiance.BANDS_UM, 0.05 um wide.
The extinction at z = 0 is the cross section times the number density of
standard air (1013.25 hPa, 288.15 K); the scale height is the one that puts
the whole column of a standard sea-level pressure above z = 0 (Bodhaine's
Eq. 25): about 8.45 km. One exponential then has the right density at the
sea and the right optical depth from the sea to space; between them, at 10
km, it has 17% more air above than the US Standard Atmosphere.

    Bodhaine, B. A., N. B. Wood, E. G. Dutton, and J. R. Slusser, 1999: On
    Rayleigh optical depth calculations. J. Atmos. Oceanic Technol., 16,
    1854-1861.

The haze is the post's: extinction H_d (1 - RH)^-0.4 exp(-z / 1.5 km), H_d
that of dry haze at the ground, RH capped at 0.98, a Henyey-Greenstein phase
function with g = 0.7 (Andrews et al. 2006), and one extinction for every
channel. Its single-scattering albedo is per channel, from AERONET's
retrievals of oceanic aerosol at Lanai, Hawaii (Dubovik et al. 2002, Table
1: 0.98 at 440 nm, 0.97 at 670, 870 and 1020 nm, each +- 0.03), taken
linearly in wavelength to the bands' centres. The same retrievals give g =
0.75 at 440 nm and 0.71 at 670 nm, so the post's 0.7 is of a piece with
them.

    Dubovik, O., B. Holben, T. F. Eck, A. Smirnov, Y. J. Kaufman, M. D.
    King, D. Tanre, and I. Slutsker, 2002: Variability of absorption and
    optical properties of key aerosol types observed in worldwide
    locations. J. Atmos. Sci., 59, 590-608.

Relative humidity is the caller's to give: one number, or a field over the
cloud's box. A cloud field without water vapour has none of its own, and
nothing here supplies one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

import numpy as np

from .radiance import BANDS_UM

# The width of each colour band (um).
BAND_WIDTH_UM = 0.05

# --- the molecules (Bodhaine et al. 1999) -----------------------------------

# Avogadro's number (mol^-1), the molecules per cm^3 of standard air
# (1013.25 hPa, 288.15 K) and standard sea-level pressure (dyn cm^-2).
AVOGADRO = 6.0221367e23
STANDARD_DENSITY_CM3 = 2.546899e19
STANDARD_PRESSURE_DYN = 1013250.0
# CO2 in parts per million by volume: today's. Bodhaine's Table 3 is for
# 360; the difference changes the cross section by a part in ten thousand.
CO2_PPM = 420.0


def refractive_index(wavelength_um, co2_ppm: float = CO2_PPM):
    """The refractive index of standard dry air (n, not n - 1), by Peck and
    Reeder (1972) for 300 ppm CO2 and Bodhaine's Eq. 19 for the rest."""
    s = 1.0 / np.asarray(wavelength_um, np.float64) ** 2
    n300 = 1e-8 * (8060.51 + 2480990.0 / (132.274 - s)
                   + 17455.7 / (39.32957 - s))
    return 1.0 + n300 * (1.0 + 0.54 * (co2_ppm * 1e-6 - 0.0003))


def king_factor(wavelength_um, co2_ppm: float = CO2_PPM):
    """The depolarisation (King) factor of dry air: Bates (1984)'s for N2
    and O2, 1 for argon and 1.15 for CO2, weighted by volume (Bodhaine's
    Eq. 23)."""
    s = 1.0 / np.asarray(wavelength_um, np.float64) ** 2
    n2 = 1.034 + 3.17e-4 * s
    o2 = 1.096 + 1.385e-3 * s + 1.448e-4 * s * s
    co2 = co2_ppm * 1e-4                                    # percent
    return ((78.084 * n2 + 20.946 * o2 + 0.934 * 1.0 + co2 * 1.15)
            / (78.084 + 20.946 + 0.934 + co2))


def rayleigh_cross_section(wavelength_um, co2_ppm: float = CO2_PPM):
    """The scattering cross section of one molecule of dry air (cm^2),
    Bodhaine's Eq. 22."""
    lam = np.asarray(wavelength_um, np.float64) * 1e-4            # cm
    n2 = refractive_index(wavelength_um, co2_ppm) ** 2
    return (24.0 * math.pi ** 3 * (n2 - 1.0) ** 2
            / (lam ** 4 * STANDARD_DENSITY_CM3 ** 2 * (n2 + 2.0) ** 2)
            * king_factor(wavelength_um, co2_ppm))


def column_molecules(pressure_dyn: float = STANDARD_PRESSURE_DYN,
                     latitude_deg: float = 45.0,
                     co2_ppm: float = CO2_PPM) -> float:
    """Molecules per cm^2 in the column above sea level: P A / (m_a g),
    Bodhaine's Eq. 25, with g at the column's mass-weighted height (their
    Eqs. 10 and 11, z_c = 5517.56 m at sea level)."""
    c2 = math.cos(2.0 * math.radians(latitude_deg))
    g0 = 980.6160 * (1.0 - 0.0026373 * c2 + 0.0000059 * c2 * c2)
    zc = 5517.56
    g = (g0 - (3.085462e-4 + 2.27e-7 * c2) * zc
         + (7.254e-11 + 1.0e-13 * c2) * zc * zc
         - (1.517e-17 + 6.0e-20 * c2) * zc ** 3)
    ma = 15.0556 * co2_ppm * 1e-6 + 28.9595
    return pressure_dyn * AVOGADRO / (ma * g)


def band_cross_sections(bands_um=BANDS_UM, width_um: float = BAND_WIDTH_UM,
                        nodes: int = 201) -> np.ndarray:
    """The cross section averaged over each band (cm^2): the mean over
    `nodes` evenly spaced wavelengths, ends included, by the trapezoid
    rule."""
    out = []
    for centre in bands_um:
        lam = np.linspace(centre - 0.5 * width_um, centre + 0.5 * width_um,
                          nodes)
        sigma = rayleigh_cross_section(lam)
        out.append(float(np.sum(0.5 * (sigma[1:] + sigma[:-1]))
                         / (nodes - 1)))
    return np.asarray(out)


# The molecules' scale height (m): the column over the density at the sea.
RAYLEIGH_HEIGHT_M = column_molecules() / STANDARD_DENSITY_CM3 * 1e-2
# Their extinction at z = 0 per channel, red, green, blue (m^-1).
RAYLEIGH = tuple(float(v) for v in
                 band_cross_sections() * STANDARD_DENSITY_CM3 * 1e2)

# --- the haze ----------------------------------------------------------------

# The haze when none is given, in every renderer: H_d, the extinction of dry
# haze at the ground (m^-1), and the relative humidity of the whole
# atmosphere. Together, an optical depth from the ground to space of 0.06,
# and 1/e of the light left after 20 km along the ground. The browser app's
# is web/soar/behold.js DEFAULT_HAZE.
DEFAULT_HAZE = 2.02e-5
DEFAULT_RELATIVE_HUMIDITY = 0.8

HAZE_HEIGHT_M = 1500.0
HAZE_G = 0.7
# The exponent of the haze's growth with humidity, and the humidity it is
# capped at: (1 - RH)^-0.4 has no end at saturation.
HAZE_GROWTH = 0.4
RH_CAP = 0.98
# Dubovik et al. (2002), Lanai: (wavelength nm, albedo).
_LANAI = ((440.0, 0.98), (670.0, 0.97))
HAZE_ALBEDO = tuple(float(np.interp(1e3 * b, *zip(*_LANAI)))
                    for b in BANDS_UM)


def haze_growth(relative_humidity):
    """How much a dry haze's extinction is multiplied by at this relative
    humidity (0 to 1): (1 - min(RH, 0.98))^-0.4."""
    rh = np.asarray(relative_humidity, np.float64)
    if not np.all(np.isfinite(rh)) or np.any(rh < 0):
        raise ValueError("relative humidity is finite and not below 0")
    return (1.0 - np.minimum(rh, RH_CAP)) ** -HAZE_GROWTH


def e_folding_m(haze_dry: float, relative_humidity: float) -> float:
    """How far light goes along the ground in air of this dry haze and
    humidity before 1/e of it is left (m), in the green channel. 3.912 times
    it is the visibility, by Koschmieder's rule."""
    return 1.0 / (RAYLEIGH[1]
                  + haze_dry * float(haze_growth(relative_humidity)))


def saturation_vapour_pressure(temperature_k):
    """Saturation vapour pressure over liquid water (Pa), Bolton (1980)."""
    t = np.asarray(temperature_k, np.float64) - 273.15
    return 611.2 * np.exp(17.67 * t / (t + 243.5))


def relative_humidity(vapour_mixing_ratio, temperature_k, pressure_pa):
    """Relative humidity, q_v over its saturation value, from the vapour's
    mixing ratio (kg/kg), the temperature (K) and the pressure (Pa)."""
    es = saturation_vapour_pressure(temperature_k)
    p = np.asarray(pressure_pa, np.float64)
    return np.asarray(vapour_mixing_ratio, np.float64) / (
        0.622 * es / (p - es))


@dataclass(frozen=True)
class Air:
    """The air of one render.

    `haze_dry` is H_d, the extinction of dry haze at z = 0 (m^-1).
    `relative_humidity` is one number for the whole atmosphere, or an
    (nx, ny, nz) array over the cloud's box, cell centres as the extinction
    field's; outside the box the haze takes the box's nearest cell. The
    rest have the module's values and are for tests: Air.none() is no air
    at all.
    """
    haze_dry: float
    relative_humidity: Union[float, np.ndarray]
    rayleigh: tuple = RAYLEIGH
    rayleigh_height: float = RAYLEIGH_HEIGHT_M
    haze_height: float = HAZE_HEIGHT_M
    haze_albedo: tuple = HAZE_ALBEDO
    haze_g: float = HAZE_G

    def __post_init__(self):
        if not (math.isfinite(self.haze_dry) and self.haze_dry >= 0):
            raise ValueError(f"haze_dry is an extinction, 0 or more (m^-1); "
                             f"got {self.haze_dry}")
        if self.relative_humidity is None:
            raise ValueError("the relative humidity is needed: a number, or "
                             "a field over the box")
        rayleigh = np.asarray(self.rayleigh, np.float64)
        albedo = np.asarray(self.haze_albedo, np.float64)
        if rayleigh.shape != (3,) or np.any(rayleigh < 0):
            raise ValueError("rayleigh is three extinctions, 0 or more")
        if albedo.shape != (3,) or np.any(albedo < 0) or np.any(albedo > 1):
            raise ValueError("haze_albedo is three albedos in [0, 1]")
        if self.rayleigh_height <= 0 or self.haze_height <= 0:
            raise ValueError("the scale heights are positive")
        if not -1.0 < self.haze_g < 1.0:
            raise ValueError(f"haze_g is in (-1, 1); got {self.haze_g}")
        rh = np.asarray(self.relative_humidity)
        if rh.ndim not in (0, 3):
            raise ValueError("relative_humidity is a number or an (nx, ny, "
                             "nz) field")
        haze_growth(rh)                          # checks its values

    @classmethod
    def none(cls) -> "Air":
        """No molecules and no haze."""
        return cls(haze_dry=0.0, relative_humidity=0.0,
                   rayleigh=(0.0, 0.0, 0.0))

    def haze_most(self) -> float:
        """The haze's greatest extinction at z = 0 (m^-1): at the box's
        highest humidity, or at the one humidity given."""
        return float(self.haze_dry * haze_growth(
            np.max(self.relative_humidity)))

    def haze_share(self):
        """The haze's extinction as a share of haze_most() exp(-z / height),
        0 to 1: an (nx, ny, nz) array, or None where the humidity is one
        number and the share is 1 everywhere."""
        rh = np.asarray(self.relative_humidity, np.float64)
        if rh.ndim == 0:
            return None
        growth = haze_growth(rh)
        return growth / growth.max()
