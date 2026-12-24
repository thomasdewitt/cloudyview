"""Radiance images, and the pictures made from them."""

import re

import numpy as np
import pytest

import cloudyview as cv
from cloudyview import image
from cloudyview.develop import cli
from cloudyview.radiance import SUN_IRRADIANCE
from tests.conftest import REPO


def _view(level=1.0, shape=(40, 60)):
    """A ramp across the picture, up to `level` of a sunlit white wall."""
    ramp = np.linspace(0, level, shape[1])[None, :, None]
    wall = np.asarray(SUN_IRRADIANCE) / np.pi
    return cv.RadianceImage(np.broadcast_to(ramp * wall, (*shape, 3)),
                            metadata={"renderer": "test", "sun": [120.0, 40.0]})


def test_a_saved_view_comes_back(tmp_path):
    view = _view()
    view.standard_error = np.ones(view.radiance.shape[:2], np.float32)
    back = cv.load_radiance(view.save(tmp_path / "view.npz"))
    np.testing.assert_array_equal(back.radiance, view.radiance)
    np.testing.assert_array_equal(back.standard_error, view.standard_error)
    assert back.metadata == view.metadata and back.size == (60, 40)


def test_what_is_not_a_radiance_image_is_refused(tmp_path):
    with pytest.raises(ValueError, match="height, width, 3"):
        cv.RadianceImage(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="non-finite"):
        cv.RadianceImage(np.full((2, 2, 3), np.nan))
    with pytest.raises(ValueError, match="npz"):
        _view().save(tmp_path / "view.png")
    np.savez(tmp_path / "other.npz", a=1)
    with pytest.raises(ValueError, match="not a saved radiance image"):
        cv.load_radiance(tmp_path / "other.npz")
    with pytest.raises(TypeError, match="RadianceImage"):
        cv.to_image(np.zeros((4, 4, 3)))


def test_the_suns_colour_is_white_and_exposure_brightens():
    view = _view()
    dark, bright = (cv.to_image(view, exposure=e) for e in (0.5, 2.0))
    np.testing.assert_allclose(bright[..., 0], bright[..., 2], atol=1e-6)
    assert np.all(bright[:, 1:] > dark[:, 1:])
    assert dark.min() == 0 and bright.max() <= 1


def test_the_automatic_exposure_makes_up_for_half_of_the_dark():
    lo, hi = image.AUTO_LIMITS
    exposure = image.auto_exposure(_view(1.0))
    assert lo < exposure < hi
    assert image.auto_exposure(_view(0.25)) == pytest.approx(2 * exposure)
    assert image.auto_exposure(_view(1e-4)) == hi
    # What saturates the camera counts no further.
    assert image.auto_exposure(_view(1e4)) == image.auto_exposure(_view(1e6)) == lo
    with pytest.raises(ValueError, match="no light"):
        image.auto_exposure(_view(0.0))


def test_the_camera_has_the_apps_constants():
    text = (REPO / "web" / "soar" / "constants.js").read_text()

    def value(name):
        return eval(re.search(rf"export const {name} = ([^;]+);", text).group(1))

    assert value("SATURATION") == image.SATURATION
    assert value("DEFAULT_TONE_MAP_WHITE_POINT") == image.DEFAULT_WHITE_POINT
    assert value("AUTO_EXPOSURE_KEY") == image.AUTO_KEY
    assert value("AUTO_EXPOSURE_DARKEST") == image.AUTO_DARKEST
    assert value("AUTO_EXPOSURE_METER_RAYS") == image.AUTO_CELLS
    assert value("AUTO_EXPOSURE_LIMITS") == list(image.AUTO_LIMITS)


def test_develop_makes_several_pictures_from_one_file(tmp_path, capsys):
    from PIL import Image
    path = _view().save(tmp_path / "view.npz")
    cli([str(path)])
    cli([str(path), "--exposure", "0.5", "-o", str(tmp_path / "dark.png")])
    default = np.asarray(Image.open(tmp_path / "view.png"))
    dark = np.asarray(Image.open(tmp_path / "dark.png"))
    assert default.shape == dark.shape == (40, 60, 3)
    assert default.mean() > dark.mean()
    assert "exposure 0.5" in capsys.readouterr().out
