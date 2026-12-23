"""Tests for optical depth calculation correctness."""

import numpy as np
import pytest

from cloudyview.optical_depth import (
    EC92_BAND1_A,
    EC92_BAND1_B,
    compute_extinction_field,
    ice_mass_extinction,
    liquid_mass_extinction,
    vertically_integrated_optical_depth,
    rain_extinction,
)


def test_optical_depth_linearity():
    """Optical depth should scale linearly with the number of uniform cloud layers.

    Uses 2, 4, and 6 z-levels (each with dz=0.1m at ~1000m altitude) so that
    rho_air is effectively constant across all cases. The effective vertical
    paths are then proportional to the number of levels, so tau should scale
    exactly 1:2:3.

    Note: a minimum of 2 z-levels is required by the implementation (np.diff).
    Each pair of levels at equal spacing contributes the same water path, so
    2/4/6 levels give 1x/2x/3x the optical depth.
    """
    lwc_val = 1.0   # g/kg, uniform
    dz = 0.1        # m, tiny so height range is negligible → constant rho_air
    base_z = 1000.0  # m

    taus = []
    for n_levels in [2, 4, 6]:
        z = base_z + np.arange(n_levels) * dz
        lwc = np.full((1, 1, n_levels), lwc_val, dtype=np.float64)
        tau = vertically_integrated_optical_depth(lwc, z)
        taus.append(float(tau[0, 0]))

    tau_1x, tau_2x, tau_3x = taus

    assert tau_1x > 0, "Optical depth should be positive for nonzero LWC"
    # rtol=1e-4: the internal float32 arithmetic introduces ~1e-5 relative error,
    # so we allow 1e-4 which still catches any real linearity violations.
    np.testing.assert_allclose(tau_2x, 2.0 * tau_1x, rtol=1e-4,
                               err_msg="2x layers should give 2x optical depth")
    np.testing.assert_allclose(tau_3x, 3.0 * tau_1x, rtol=1e-4,
                               err_msg="3x layers should give 3x optical depth")


def test_optical_depth_zero_padding_invariance():
    """Surrounding a cloud layer with zero-content levels should not change tau.

    Compares [0,0,0,1,0,0,0] vs [0,1,0] where the cloudy level is at the same
    height (1000m) with the same dz (50m) in both cases. Only the nonzero level
    contributes to the water path integral, so the results must be identical.
    """
    lwc_val = 1.0  # g/kg
    dz = 50.0      # m
    cloud_z = 1000.0  # m, height of the cloudy level in both cases

    # Long column: cloud at index 3, heights 850–1150m in 50m steps
    z_long = cloud_z + np.arange(-3, 4) * dz   # [850, 900, 950, 1000, 1050, 1100, 1150]
    lwc_long = np.zeros((1, 1, 7))
    lwc_long[0, 0, 3] = lwc_val  # cloud at index 3 → z=1000m, dz=50m

    # Short column: cloud at index 1, heights 950–1050m in 50m steps
    z_short = cloud_z + np.arange(-1, 2) * dz  # [950, 1000, 1050]
    lwc_short = np.zeros((1, 1, 3))
    lwc_short[0, 0, 1] = lwc_val  # cloud at index 1 → z=1000m, dz=50m

    tau_long = float(vertically_integrated_optical_depth(lwc_long, z_long)[0, 0])
    tau_short = float(vertically_integrated_optical_depth(lwc_short, z_short)[0, 0])

    assert tau_long > 0, "Optical depth should be positive for nonzero LWC"
    np.testing.assert_allclose(tau_long, tau_short, rtol=1e-4,
                               err_msg="Zero padding around cloud layer should not change tau")


def test_one_ice_coefficient_for_every_renderer():
    """peek's column integral and the volume sigma must agree on ice.

    They used to differ 1.55x: the column used Ebert & Curry band 1 and the
    volume conversion a geometric-optics sphere at bulk ice density. One
    coefficient now — Ebert & Curry — so integrating sigma over the column
    reproduces tau for an ice-only cloud (and a liquid-only one).
    """
    n = 4
    dz = 50.0
    z = 1000.0 + np.arange(n) * dz
    zeros = np.zeros((1, 1, n))
    ones = np.full((1, 1, n), 1.0)

    for lwc, iwc in ((ones, zeros), (zeros, ones), (ones, ones)):
        sigma = compute_extinction_field(lwc, z, re=10.0, iwc=iwc,
                                         re_ice=30.0)
        # Same cell-thickness rule the column integral uses.
        thickness = np.full(n, dz)
        tau_from_sigma = float((sigma[0, 0] * thickness).sum())
        tau = float(vertically_integrated_optical_depth(
            lwc, z, iwc=iwc)[0, 0])
        assert tau_from_sigma == pytest.approx(tau, rel=1e-4)

    assert float(ice_mass_extinction(30.0)) == pytest.approx(
        float(EC92_BAND1_A + EC92_BAND1_B / np.float32(30.0)))


def test_the_browser_and_the_demo_baker_use_the_same_coefficients():
    """The browser turns an uploaded file's cloud water into extinction and
    an ice fraction itself (web/soar/optical.js), and the demo baker writes
    the ice fraction of a baked demo. Both must use the coefficients
    compute_extinction_field uses, or the same field would be a different
    cloud in the browser than in glimpse: the browser kept the
    geometric-optics ice coefficient, 1.55 times smaller, after Python moved
    to Ebert & Curry."""
    import json
    import subprocess
    import sys
    from tests.conftest import REPO as repo
    script = ('import * as K from "%s"; import * as O from "%s";'
              "console.log(JSON.stringify([K.RE_LIQUID_UM, K.RE_ICE_UM,"
              " K.SIGMA_LIQUID_PREFACTOR, K.SIGMA_ICE_PREFACTOR,"
              " O.sigmaAt(0.3, 0, 0, 1.0), O.sigmaAt(0, 0.3, 0, 1.0),"
              " O.sigmaAt(0, 0, 0.3, 1.1), O.rainWaterGm3(O.rainExtinction(0.7))]));"
              % ((repo / "web/soar/constants.js").as_uri(),
                 (repo / "web/soar/optical.js").as_uri()))
    (re_liquid, re_ice, k_liquid, k_ice, sigma_liquid, sigma_ice, sigma_rain,
     rain_back) = json.loads(
        subprocess.run(["node", "--input-type=module", "-e", script],
                       capture_output=True, text=True, check=True).stdout)
    assert k_liquid == pytest.approx(float(liquid_mass_extinction(re_liquid)))
    assert k_ice == pytest.approx(float(ice_mass_extinction(re_ice)))
    assert sigma_liquid == pytest.approx(0.3 * k_liquid)
    assert sigma_ice == pytest.approx(0.3 * k_ice)
    assert sigma_rain == pytest.approx(float(rain_extinction(0.3 * 1.1)))
    assert rain_back == pytest.approx(0.7)

    sys.path.insert(0, str(repo / "tools"))
    import prebake_demos
    assert prebake_demos.SIGMA_LIQUID_PREFACTOR == pytest.approx(k_liquid)
    assert prebake_demos.SIGMA_ICE_PREFACTOR == pytest.approx(k_ice)


def test_behold_ice_fraction_is_extinction_weighted():
    """Equal masses of liquid and ice are NOT equal shares of the light.

    The phase-function blend weight must be ice's share of the extinction:
    with lwc = iwc, that is k_ice / (k_liq + k_ice) ~ 0.36 at the standard
    effective radii, not the 0.5 a mass weighting gives.
    """
    from cloudyview.scene import cloud as _cloud
    from cloudyview.field import CloudField
    from cloudyview.glimpse import _field_level

    n = 4
    coords = np.arange(n, dtype=np.float64) * 100.0
    field = CloudField(
        lwc=np.full((n, n, n), 1.0, dtype=np.float32),
        iwc=np.full((n, n, n), 1.0, dtype=np.float32),
        x=coords, y=coords, z=coords + 1000.0)

    ice_fraction = _cloud(field, _field_level(field, "single"), 0.8)[0].ice
    k_liq = float(liquid_mass_extinction(10.0))
    k_ice = float(ice_mass_extinction(30.0))
    expected = k_ice / (k_liq + k_ice)
    assert expected == pytest.approx(0.36, abs=0.01)
    # One value per 2 x 2 x 2 voxels, in eight bits (cloudyview/ice_share.py).
    assert ice_fraction.shape == (2, 2, 2) and ice_fraction.dtype == np.uint8
    np.testing.assert_allclose(ice_fraction / 255.0, expected,
                               atol=0.5 / 255 + 1e-9)


def test_rain_is_geometric_optics_at_marshall_and_palmers_size():
    from cloudyview.optical_depth import rain_effective_radius
    w = np.array([0.01, 0.1, 1.0, 5.0])                      # g/m^3
    np.testing.assert_allclose(rain_extinction(w),
                               liquid_mass_extinction(1.0) * w
                               / rain_effective_radius(w), rtol=1e-6)
    # The number of drops the sizes imply holds the water: n = N0 / L, each of
    # mean volume pi / L^3.
    slope = 1.5e6 / rain_effective_radius(w)                 # m^-1
    np.testing.assert_allclose(1e6 * np.pi * 8e6 / slope ** 4, w, rtol=1e-6)
    assert rain_extinction(0.0) == 0.0
