"""The clouds over the night city, marched for one pixel in every few
(shader/city/cloudlayer.wgsl), as the app's lower tiers fly them: one frame is
an approximation, and over many, which march every pixel in turn, the picture
must come near the one with a ray for every pixel.
"""

import numpy as np
import pytest

from cloudyview.soar.uniforms import ViewState
from tests.city.probe import CityProbe, clear_sky, require_city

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
    return CityProbe()


def _picture(city, name, stride, frames):
    v, held = VIEWS[name], city.held
    x, y = (0.5 * (a + b) for a, b in zip(held.bmin[:2], held.bmax[:2]))
    return city.render(ViewState(
        camera_position=[x, y, v["z"]], azimuth=v["azimuth"],
        elevation=v["elevation"], fov=80.0, output_size=SIZE,
        render_size=SIZE, exposure=4.0, sun_azimuth=310.0, sun_elevation=22.0,
        cloud_stride=stride), frames=frames)


def _rms(a, b):
    return 255 * float(np.sqrt(((a - b) ** 2).mean()))


@pytest.mark.parametrize("stride", [2, 3])
def test_the_strides_come_near_a_ray_for_every_pixel(city, stride):
    for name in VIEWS:
        every = _picture(city, name, 1, 36)
        layer = _picture(city, name, stride, 36)
        assert abs(255 * (layer - every).mean()) < 0.5, name
        assert _rms(layer, every) < 4.0, name


def test_there_is_cloud_in_the_views(city):
    """That the above tests anything: the picture without the field is far
    from the one with it."""
    clear = CityProbe(held=clear_sky())
    for name in CLOUDY:
        assert _rms(_picture(clear, name, 1, 2),
                    _picture(city, name, 1, 2)) > 5.0, name
