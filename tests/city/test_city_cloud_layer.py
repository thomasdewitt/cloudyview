"""The night city's cloud layer (shader/city/cloudlayer.wgsl) against the
march it stands in for.

At a stride of 1 every pixel has its own ray, and the picture must be the
march's, cloud, steam and city alike: that holds the two compositors
(fs_main's and fs_over_clouds') to each other. At the strides the app's lower
tiers fly, the picture is an approximation of the one frame; over many frames,
which march every pixel in turn, it must come near the march's.
"""

import numpy as np
import pytest

from tests.city.probe import city_renderer, require_city

SIZE = (240, 135)
# Three looks between the towers with cloud behind and before them, and one
# along a street, where the steam is.
VIEWS = {
    "north": dict(z=2500.0, azimuth=0.0, elevation=-25.0),
    "south": dict(z=2500.0, azimuth=180.0, elevation=-25.0),
    "west": dict(z=2500.0, azimuth=270.0, elevation=-25.0),
    "street": dict(z=6.0, azimuth=180.0, elevation=8.0),
}
CLOUDY = ("north", "south", "west")


@pytest.fixture(scope="module")
def city():
    require_city()
    return city_renderer()


def _picture(city, name, stride, frames):
    from cloudyview.soar.uniforms import ViewState
    r, state = city
    v = VIEWS[name]
    x, y = (0.5 * (a + b) for a, b in zip(state.bmin[:2], state.bmax[:2]))
    return r.render(state, ViewState(
        camera_position=[x, y, v["z"]], azimuth=v["azimuth"],
        elevation=v["elevation"], fov=80.0, output_size=SIZE,
        render_size=SIZE, exposure=4.0, sun_azimuth=310.0, sun_elevation=22.0,
        cloud_stride=stride), frames=frames)


def _rms(a, b):
    return 255 * float(np.sqrt(((a - b) ** 2).mean()))


@pytest.mark.parametrize("name", VIEWS)
def test_a_layer_of_every_pixel_is_the_march(city, name):
    march = _picture(city, name, 0, 2)
    layer = _picture(city, name, 1, 2)
    # A level of 255, but at the few pixels where the steam stands inside the
    # cloud: the layer knows the cloud's whole depth and not where along it.
    off = np.abs(layer - march).max(axis=-1)
    assert (off > 1 / 255).mean() < 2e-3
    assert _rms(layer, march) < 0.5


@pytest.mark.parametrize("stride", [2, 3])
def test_the_layer_comes_near_the_march(city, stride):
    for name in VIEWS:
        march = _picture(city, name, 0, 36)
        layer = _picture(city, name, stride, 36)
        assert abs(255 * (layer - march).mean()) < 0.5, name
        assert _rms(layer, march) < 4.0, name


def test_there_is_cloud_in_the_views(city):
    """That the above tests anything: a layer of no cloud at all, which is
    the picture without the field, is far from the march."""
    from tests.conftest import build_soar_level
    r, _ = city
    march = {n: _picture(city, n, 0, 2) for n in CLOUDY}
    sigma = build_soar_level().sigma
    r.upload_volume(np.zeros_like(sigma))
    try:
        for name in CLOUDY:
            assert _rms(_picture(city, name, 0, 2), march[name]) > 5.0, name
    finally:
        r.upload_volume(sigma)
