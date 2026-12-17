"""The camera conventions the three renderers have to share.

A camera handed from soar to glimpse to behold is the same camera or the
hand-off is worthless: `fov` is horizontal, and relative height is measured
from the sea, not from the bottom of the data.
"""

import numpy as np
import pytest

from cloudyview.camera import Camera
from cloudyview.domain import compute_domain_geometry
from cloudyview.soar.uniforms import camera_world_origin


def _geometry(z_bottom: float, z_top: float, nz: int = 64):
    """Geometry for a domain whose data occupies z_bottom..z_top."""
    dz = (z_top - z_bottom) / nz
    z = z_bottom + dz * (np.arange(nz) + 0.5)
    x = y = 100.0 * (np.arange(32) + 0.5)
    return compute_domain_geometry(x, y, z, 32, 32, nz)


def test_domain_geometry_reports_absolute_cell_edges():
    geom = _geometry(1000.0, 5000.0)

    assert geom.z_bottom == pytest.approx(1000.0)
    assert geom.z_top == pytest.approx(5000.0)
    assert geom.height_z == pytest.approx(geom.z_top - geom.z_bottom)


def test_relative_height_is_measured_from_the_sea():
    """A field based at 1 km does not bring the sea up to its floor:
    rel_z = -0.99 is 25 m up under a field that reaches 5 km, wherever its
    own lowest level is. behold, glimpse and the app all place the camera
    with this one function."""
    for bottom in (0.0, 1000.0):
        position = camera_world_origin(
            (0.0, 0.0, -0.99), (0.0, 0.0, bottom), (3200.0, 3200.0, 5000.0))
        assert position[2] == pytest.approx(25.0)


def _wedge_half_angle_deg(fov: float, render_aspect: float) -> float:
    """Half-angle of peek's top-down camera wedge, in degrees."""
    from cloudyview.peek import _build_camera_overlay

    overlay = _build_camera_overlay(
        image_shape=(128, 128),
        camera_position=[0.0, 0.0, -0.9],
        camera_azimuth=0.0,
        camera_elevation=0.0,
        camera_fov=fov,
        render_aspect=render_aspect,
    )
    (lx, ly), (rx, ry) = overlay["fov_endpoints"]
    cx, cy = overlay["camera_xy"]
    left = np.array([lx - cx, ly - cy])
    right = np.array([rx - cx, ry - cy])
    cos = np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
    return 0.5 * float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))


@pytest.mark.parametrize("render_aspect", [1.0, 1.5, 0.75])
def test_fov_spans_the_width_whatever_the_aspect(render_aspect):
    """fov is horizontal, so the wedge is fov wide at any image shape.

    Under the old vertical reading this wedge widened with the aspect ratio.
    """
    assert _wedge_half_angle_deg(60.0, render_aspect) == pytest.approx(30.0,
                                                                      abs=1e-6)
