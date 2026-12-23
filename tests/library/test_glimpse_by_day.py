"""glimpse by day (cloudyview/glimpse.py by_day): witness's march in a light
made without photons (soar/quicklight.py). Held to witness with a baked light;
which scenes take it; what it refuses; what it keeps between calls."""

import importlib

import numpy as np
import pytest

import cloudyview as cv
from cloudyview import held
from cloudyview.image import LUMINANCE, relative_radiance

G = importlib.import_module("cloudyview.glimpse")

SUN = dict(sun_azimuth=200.0, sun_elevation=40.0)
SIZE = (96, 64)
WATER = 0.1                     # g m^-3 at the cloud's middle: a depth of 40


def cloud(uneven=False):
    """A cumulus of 1.5 km with an ice top, in a 6.4 km box."""
    x = (np.arange(64) + 0.5) * 100.0
    z = np.cumsum(np.full(32, 100.0) * (np.linspace(0.6, 1.4, 32)
                                        if uneven else 1.0)) + 500.0
    r2 = (((x[:, None, None] - 3200) / 1500) ** 2
          + ((x[None, :, None] - 3200) / 1500) ** 2
          + ((z[None, None, :] - 2000) / 1000) ** 2)
    water = np.where(r2 < 1, WATER * (1 - r2), 0.0).astype(np.float32)
    ice = np.where(z > 2400, water, 0.0).astype(np.float32)
    return cv.CloudField(lwc=water - ice, iwc=ice, x=x, y=x.copy(), z=z)


@pytest.fixture(autouse=True)
def let_go():
    yield
    held.release()


@pytest.mark.gpu
@pytest.mark.parametrize("periodic, uneven", [(True, False), (False, True)])
def test_the_picture_is_witness_s_but_for_its_noise_and_error(periodic, uneven):
    field = cloud(uneven)
    light = cv.bake(field, photons=1 << 22, periodic=periodic, **SUN)
    for camera in (cv.Camera(azimuth=20, elevation=25),
                   cv.Camera(position=(0, -0.9, 0.9), azimuth=0,
                             elevation=-30)):
        full = relative_radiance(cv.witness(field, camera, light=light,
                                            size=SIZE))
        quick = cv.glimpse(field, camera, size=SIZE, periodic=periodic,
                           return_linear=True, **SUN)
        assert quick.shape == full.shape and np.all(np.isfinite(quick))
        a, b = full @ LUMINANCE, quick @ LUMINANCE
        # Pixel by pixel, where the sun's glitter on the sea is not the
        # brightest thing in either.
        dull = (a < 1.5) & (b < 1.5)
        assert dull.mean() > 0.9
        ratio = b[dull].mean() / a[dull].mean()
        assert 0.95 < ratio < 1.18, ratio
        off = np.abs(np.log(b[dull] / a[dull]))
        assert np.median(off) < 0.16, np.median(off)
        for channel in (0, 2):                      # against green
            tint = ((quick[dull][:, channel].mean()
                     / quick[dull][:, 1].mean())
                    / (full[dull][:, channel].mean()
                       / full[dull][:, 1].mean()))
            assert 0.95 < tint < 1.05, (channel, tint)


@pytest.mark.gpu
def test_a_second_view_keeps_the_light_and_a_new_sun_does_not():
    field = cloud()
    first = cv.glimpse(field, cv.Camera(azimuth=10), size=SIZE, **SUN)
    assert first.min() >= 0 and first.max() <= 1
    march = held._held.march
    assert march.light.made_by == "quick"
    cv.glimpse(field, cv.Camera(azimuth=80), size=SIZE, **SUN)
    assert held._held.march is march
    again = cv.glimpse(field, cv.Camera(azimuth=10), size=SIZE, **SUN)
    assert np.array_equal(first, again)
    cv.glimpse(field, size=SIZE, sun_azimuth=200.0, sun_elevation=30.0)
    assert held._held.march is not march
    # witness and glimpse share the field's copy.
    copy = held._held
    cv.bake(field, photons=1 << 18, **SUN)
    assert held._held is copy


@pytest.mark.gpu
def test_the_crystals_are_the_ice_s_alone():
    """Other crystals are another light and another picture, where there is
    ice: smooth ones have a halo about the sun and rough ones none."""
    field = cloud()
    sunward = cv.Camera(azimuth=200, elevation=25)
    def picture(field, **ice):
        return cv.glimpse(field, sunward, size=SIZE, return_linear=True,
                          **ice, **SUN)
    asked = picture(field)
    march = held._held.march
    assert march.light.ice == ("8 columns", "moderate")
    assert np.array_equal(asked, picture(field, ice_roughness="moderate"))
    assert held._held.march is march
    assert not np.array_equal(asked, picture(field, ice_roughness="severe"))
    assert held._held.march.light.ice == ("8 columns", "severe")
    assert not np.array_equal(asked, picture(field, ice_habit="plate"))
    water = cv.CloudField(lwc=field.lwc, x=field.x, y=field.y, z=field.z)
    assert np.array_equal(picture(water), picture(water, ice_habit="plate"))


@pytest.mark.parametrize("asked", [dict(ice_habit="plate"),
                                   dict(ice_roughness="smooth")])
def test_glimpse_s_own_march_refuses_crystals(asked):
    with pytest.raises(ValueError, match="knows no ice crystals"):
        cv.glimpse(cloud(), surface="city", city_offset=(0, 0), **asked)


def test_the_scenes_of_each_march():
    assert G.by_day("ocean", nested=False)
    assert not G.by_day("ocean", nested=True)
    assert not G.by_day("city", nested=False)


@pytest.mark.parametrize("asked, says", [
    (dict(lod=0.5), "^lod: only the march of the night city"),
    (dict(haze_height_dependent=True), "^haze_height_dependent: only"),
    (dict(city_offset=(0, 0), scene_time=3.0),
     "^city_offset, scene_time: only .* takes these"),
    (dict(sun_elevation=0.0), "above the horizon"),
    (dict(quality="ultra"), "unknown quality tier"),
])
def test_what_a_day_scene_refuses(asked, says):
    with pytest.raises(ValueError, match=says):
        cv.glimpse(cloud(), **asked)


@pytest.mark.gpu
def test_a_flight_by_day_is_glimpse_s_pictures_and_wets_its_lens():
    from cloudyview.track import TrackFrame, TrackSettings
    from cloudyview.trackframes import DayFrames
    field = cloud()
    camera = cv.Camera(position=(0.0, 0.0, 0.2), azimuth=30, elevation=10)
    s = TrackSettings(
        field_path=None, ice_path=None, liquid_var=None, ice_var=None,
        coarsen=None, size=SIZE, fps=30.0, quality="low", periodic=False,
        exposure=4.0, tone_map_gamma=G.DEFAULT_TONE_MAP_GAMMA,
        tone_map_white_point=G.DEFAULT_TONE_MAP_WHITE_POINT, contrast=1.0,
        haze=G.DEFAULT_HAZE, ice=("plate", "smooth"),
        haze_height_dependent=False, lod_strength=0.01,
        surface="ocean", city_tile_offset_m=None, lens_water=True, **SUN)
    frame = TrackFrame(t=0.0, position=camera.position, azimuth=30.0,
                       elevation=10.0, fov=camera.fov, surface_position=(0.0, 0.0),
                       scene_time=0.0)
    still = cv.glimpse(field, camera, size=SIZE, quality="low",
                       ice_habit="plate", ice_roughness="smooth", **SUN)
    draws = DayFrames(s, field, lens=True)
    assert np.array_equal(draws.draw(frame, 0, None, None), still)
    # The camera is in cloud: the lens is dry at first and wet after a while.
    dry = draws.draw(frame, 0, None, 0.0)
    assert np.abs(dry - still).max() < 1e-6
    wet = draws.draw(frame, 0, None, 30.0)
    assert np.abs(wet - still).max() > 0.01
