"""The air behold traces (cloudyview/atmosphere.py)."""

import re

import numpy as np
import pytest

from cloudyview import atmosphere
from cloudyview.atmosphere import Air

# Bodhaine et al. (1999), Table 3, for 360 ppm CO2: wavelength (um), cross
# section (cm^2) and optical depth at sea level, 1013.25 hPa, 45 degrees N.
BODHAINE_TABLE_3 = ((0.44, 1.1273e-26, 0.24261), (0.45, 1.0274e-26, 0.22111),
                    (0.55, 4.5105e-27, 0.097069), (0.56, 4.1908e-27, 0.090188),
                    (0.65, 2.2856e-27, 0.049188))


@pytest.mark.parametrize("lam,sigma,tau", BODHAINE_TABLE_3)
def test_the_molecules_match_bodhaines_table(lam, sigma, tau):
    got = atmosphere.rayleigh_cross_section(lam, co2_ppm=360.0)
    assert got == pytest.approx(sigma, rel=5e-5)
    column = atmosphere.column_molecules(co2_ppm=360.0)
    assert got * column == pytest.approx(tau, rel=5e-5)


def test_the_air_holds_the_whole_column_above_the_sea():
    """One exponential with the sea's density and the column's optical
    depth: the extinction at z = 0 times the scale height is the cross
    section times the molecules in the column."""
    tau = np.asarray(atmosphere.RAYLEIGH) * atmosphere.RAYLEIGH_HEIGHT_M
    want = atmosphere.band_cross_sections() * atmosphere.column_molecules()
    np.testing.assert_allclose(tau, want, rtol=1e-12)
    assert 8300 < atmosphere.RAYLEIGH_HEIGHT_M < 8600
    # Blue is scattered most, and the bands' means sit a little above their
    # centres' values (sigma is convex in wavelength).
    assert atmosphere.RAYLEIGH[0] < atmosphere.RAYLEIGH[1] < atmosphere.RAYLEIGH[2]
    centre = atmosphere.rayleigh_cross_section(np.asarray(atmosphere.BANDS_UM))
    ratio = atmosphere.band_cross_sections() / centre
    assert np.all((ratio > 1.0) & (ratio < 1.02))


def test_the_haze_grows_with_humidity_up_to_its_cap():
    assert atmosphere.haze_growth(0.0) == 1.0
    assert atmosphere.haze_growth(0.5) == pytest.approx(0.5 ** -0.4)
    assert atmosphere.haze_growth(0.999) == atmosphere.haze_growth(0.98)
    with pytest.raises(ValueError):
        atmosphere.haze_growth(-0.1)


def test_the_haze_albedo_is_lanais_between_its_wavelengths():
    red, green, blue = atmosphere.HAZE_ALBEDO
    assert 0.97 < red < green < blue < 0.98


def test_humidity_is_never_assumed():
    with pytest.raises(TypeError):
        Air(haze_dry=1e-5)                      # noqa: the point of the test
    with pytest.raises(ValueError):
        Air(haze_dry=1e-5, relative_humidity=None)
    with pytest.raises(ValueError):
        Air(haze_dry=-1.0, relative_humidity=0.5)
    with pytest.raises(ValueError):
        Air(haze_dry=1e-5, relative_humidity=np.zeros((4, 4)))


def test_a_humidity_field_is_a_share_of_the_most_haze():
    rh = np.linspace(0.2, 0.9, 64).reshape(4, 4, 4)
    air = Air(haze_dry=2e-5, relative_humidity=rh)
    assert air.haze_most() == pytest.approx(2e-5 * (1 - 0.9) ** -0.4)
    share = air.haze_share()
    assert share.shape == rh.shape and share.max() == pytest.approx(1.0)
    np.testing.assert_allclose(air.haze_most() * share,
                               2e-5 * (1 - rh) ** -0.4, rtol=1e-12)
    assert Air(haze_dry=2e-5, relative_humidity=0.7).haze_share() is None


def test_the_relative_humidity_of_saturated_air_is_one():
    t, p = 290.0, 95000.0
    es = atmosphere.saturation_vapour_pressure(t)
    assert es == pytest.approx(1919.0, rel=2e-3)      # Bolton's at 16.85 C
    assert atmosphere.relative_humidity(0.622 * es / (p - es), t, p) == \
        pytest.approx(1.0)


def test_the_sea_tile_variance_is_one_number_everywhere():
    """The host's bound on the wind and the shader's facets both take the
    wave tile's slope variance from ocean.wgsl's last level, both layers."""
    from cloudyview.soar import pathtracer, shader
    text = (shader.SHADER_DIR / "transport.wgsl").read_text()
    ocean = (shader.SHADER_DIR / "ocean.wgsl").read_text()
    in_shader = float(re.search(
        r"MC_SEA_TILE_VARIANCE: f32 = ([0-9.e-]+);", text).group(1))
    last = re.search(r"default: \{ return vec2<f32>\(([0-9.]+), ([0-9.]+)\); \}",
                     ocean).groups()
    assert in_shader == pathtracer.SEA_TILE_SLOPE_VARIANCE
    # The short waves' and the long ones', each to six decimals.
    assert abs(sum(float(v) for v in last) - in_shader) < 1e-5
