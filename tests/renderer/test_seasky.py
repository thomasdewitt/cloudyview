"""The sea's sky (soar/seasky.py, shader/lightmarch/seasky.wgsl): the table
witness's march reads the sea's reflection from. A ray guided by it is a real
facet's in the mean, whatever is in the table; and the table alone, which soar
flies with, is the same picture to a few percent, under broken cloud and off
the edge of an open field, where it goes on past the field's own extent. The browser's twin is held to this host by
test_witness_browser.py."""

import numpy as np
import pytest

from cloudyview import atmosphere, scattering
from cloudyview.soar import lightbake as lbk
from cloudyview.soar import lightmarch as lmh
from cloudyview.soar import seasky

from tests.renderer.test_lightmarch import (SUN, device, gpu,  # noqa: F401
                                             ray_directions, view)

LUM = np.array([0.2126, 0.7152, 0.0722])
SUN_AZ, SUN_EL, WIND = 40.0, 30.0, 5.0


@pytest.fixture(scope="module", params=[True, False], ids=["tiled", "open"])
def march(request, device):
    """Broken cloud between 500 and 900 m over a sea in a light wind."""
    rng = np.random.default_rng(3)
    sigma = np.zeros((32, 32, 16), np.float32)
    for _ in range(10):
        x, y = rng.integers(0, 32, 2)
        i = np.arange(x, x + 6) % 32
        j = np.arange(y, y + 6) % 32
        sigma[np.ix_(i, j, np.arange(2, 12))] = 0.02
    field = lbk.FieldOnDevice(sigma, bmin=(0.0, 0.0, 500.0),
                              bmax=(3200.0, 3200.0, 1000.0),
                              periodic=request.param, ice_fraction=None,
                              device=device)
    baker = lbk.LightBaker(field)
    liquid = scattering.liquid()
    air = atmosphere.Air(
        haze_dry=0.2 / atmosphere.HAZE_HEIGHT_M
        / float(atmosphere.haze_growth(0.6)), relative_humidity=0.6)
    light = baker.bake(sun_azimuth=SUN_AZ, sun_elevation=SUN_EL,
                       sun_irradiance=SUN, liquid=liquid, air=air,
                       photons=1 << 16, rounds=2, wind_speed=WIND,
                       margin=None if request.param else 2000.0)
    return lmh.LightMarcher(baker, light, liquid=liquid)


def frames(march, sea, azimuth, seeds, sub=3):
    v = view((1600.0, 1600.0, 60.0), azimuth, -20.0, 60.0, (64, 48),
             SUN_AZ, SUN_EL)
    out = [march.render(v, seed=s, wind_speed=WIND, sun_disc=False, sub=sub,
                        sea=sea).radiance.astype(np.float64) @ LUM
           for s in seeds]
    rows, cols = np.mgrid[0:48, 0:64] + 0.5
    down = ray_directions(v, np.stack([cols, rows], axis=-1))[..., 2] < -0.01
    assert down.mean() > 0.6
    return np.array(out)[:, down]


@gpu
@pytest.mark.parametrize("azimuth", [SUN_AZ, SUN_AZ + 90.0, SUN_AZ + 180.0])
def test_a_guided_ray_is_a_real_facets_in_the_mean(march, azimuth):
    traced = frames(march, "traced", azimuth, range(24))
    guided = frames(march, "guided", azimuth, range(100, 124))
    a, b = traced.mean(axis=1), guided.mean(axis=1)
    error = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    assert abs(a.mean() - b.mean()) < 4.0 * error
    assert error < 2e-3 * a.mean()              # or that says nothing
    # And it is the quieter of the two: what the table is for.
    assert guided.std(axis=0).mean() < 0.7 * traced.std(axis=0).mean()


@gpu
@pytest.mark.parametrize("azimuth", [SUN_AZ, SUN_AZ + 90.0, SUN_AZ + 180.0])
def test_the_table_is_the_facets_picture_to_a_few_percent(march, azimuth):
    traced = frames(march, "traced", azimuth, range(24)).mean()
    table = frames(march, "table", azimuth, range(8)).mean()
    assert abs(table / traced - 1.0) < 0.03


@gpu
def test_the_last_azimuth_is_the_first(march):
    """The table wraps in azimuth by a column of its own, by the same rays."""
    if march.sea_sky is None:
        march.sea_sky = seasky.SeaSky(march)
    table = march.sea_sky.read()
    places = seasky.PLACES if march.field.periodic else seasky.OPEN_PLACES
    assert table.shape == (seasky.RINGS, seasky.AZIMUTHS + 1, places, places, 3)
    assert np.isfinite(table).all() and (table > 0).all()
    np.testing.assert_array_equal(table[:, -1], table[:, 0])
    assert (table[:, 1] != table[:, 0]).any()


@gpu
def test_a_name_that_is_no_mode_is_refused(march):
    with pytest.raises(ValueError, match="sea is one of"):
        frames(march, "mirror", 0.0, [0])
