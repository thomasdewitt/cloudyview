"""The phase functions the Monte Carlo renderers read."""

import numpy as np
import pytest

from cloudyview import scattering

ALL = [scattering.liquid()] + [scattering.ice(h, r) for h in scattering.HABITS
                               for r in scattering.ROUGHNESS]


@pytest.mark.parametrize("p", ALL)
def test_each_integrates_to_one_and_so_does_its_rest(p):
    for q in (p, p.without_peak()):
        assert q.angles_deg[0] == 0 and q.angles_deg[-1] == pytest.approx(180)
        assert np.all(np.diff(q.angles_deg) > 0)
        assert np.all(q.values > 0)
        np.testing.assert_allclose(
            scattering.sphere_integral(q.one_minus_mu, q.values), 1, atol=1e-12)
    assert np.all(p.coalbedo >= 0) and np.all(p.coalbedo < 1e-5)


@pytest.mark.parametrize("p", ALL)
def test_the_rest_is_the_function_away_from_the_peak(p):
    """Beyond the cap the rest is the function over what the cap left."""
    share = scattering.PEAK_SHARE
    rest = p.without_peak(share)
    back = p.angles_deg > 30
    for c in range(3):
        there = np.interp(p.one_minus_mu, rest.one_minus_mu, rest.values[:, c])
        ratio = there[back] * (1 - share) / p.values[back, c]
        np.testing.assert_allclose(ratio, 1, rtol=1e-6)


def test_the_droplets_have_a_corona_and_a_cloudbow():
    p = scattering.liquid()
    a = p.angles_deg
    np.testing.assert_allclose(p.asymmetry, (0.8632, 0.8652, 0.8668), atol=2e-3)
    for c, ring in enumerate((2.9, 2.5, 2.0)):
        near = (a > ring - 0.5) & (a < ring + 0.5)
        assert a[near][np.argmax(p.values[near, c])] == pytest.approx(ring, abs=0.1)
        bow = (a > 125) & (a < 160)
        assert 141 < a[bow][np.argmax(p.values[bow, c])] < 143


def test_rain_has_a_rainbow():
    # The primary bow at 138 degrees, red outermost (nearest to forward), the
    # secondary outside it, and Alexander's dark band between them.
    p = scattering.rain()
    near = (p.angles_deg > 130) & (p.angles_deg < 145)
    red, green, blue = p.angles_deg[near][np.argmax(p.values[near], axis=0)]
    assert 137.4 < red < green < blue < 139.2
    at = lambda deg: np.interp(deg, p.angles_deg, p.values[:, 1])
    assert at(125.0) > 2.5 * at(134.0) and at(138.3) > 20 * at(134.0)


def test_smooth_columns_have_the_halo_and_rough_ones_do_not():
    def strength(p):
        a, v = p.angles_deg, p.values[:, 1]
        return v[(a > 21) & (a < 26)].max() / v[(a > 12) & (a < 21)].min()
    assert strength(scattering.ice("column", "smooth")) > 5
    assert strength(scattering.ice("column", "severe")) < 1.01


def test_an_unknown_crystal_is_refused():
    with pytest.raises(ValueError, match="habit"):
        scattering.ice("snowman")
    with pytest.raises(ValueError, match="roughness"):
        scattering.ice("plate", "0.03")
