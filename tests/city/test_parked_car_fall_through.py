"""
A parked car is not hidden by the bounding box of the one in front of it.

The furniture draw sphere-traces a cell's parked cars one bounding box at a
time (streetlife cc_streetlife_near_trace): the nearest box the ray enters,
then, if the ray misses that car's hull inside its box, the next box along
the ray, up to cc_streetlife_NEAR_TRIES boxes. Until 2026-11-09 it tried
one: a ray that entered a car's box and missed the hull returned a miss, and
from a few metres up the ray to a parked car's lower body passes through the
box of the car parked in front of it, just over that car's roof. The body
vanished behind an invisible box face, its roof left floating ("it
looked as though there was an invisible object in front of the car"; flight
of dev 1853300).

This probes the furniture's trace (city_walk_furniture) over street views low
along the parking lanes, with the tree's try count and with an exhaustive one, and
requires the same hit on every pixel: NEAR_TRIES is enough on these views.
The negative control is the old single try, which must disagree with the
exhaustive trace on many pixels, or these views would not be holding
anything.

Skips without a real GPU adapter.
"""

import re

import numpy as np
import pytest

pytest.importorskip("wgpu")

from tests.city.probe import SHADER, CityProbe, require_city

# The furniture's trace, bounded by what stands in front of it as
# fs_city_furniture bounds it: (kind, t), t -1 on a miss.
PROBE = """
    let nh = city_walk_furniture(
        city_o, dir, select(CITY_TRACE_RANGE, chit.t, chit.hit));
    return vec4<f32>(f32(nh.kind), select(-1.0, nh.t, nh.hit), 0.0, 0.0);
"""
TRIES = "const cc_streetlife_NEAR_TRIES: i32 = {};"

# Tile frame, as test_city_props_mirror's VIEWS: x, y in metres from the tile
# origin, z in world metres; az, el, fov in degrees. The minor street at
# centreline x = 28080 parks cars along its kerb; these look along it.
VIEWS = {
    # Eye level, north up the street (test_city_props_mirror's street_eye).
    "street_eye": (28081.0, 51500.0, 2.2, 0.0, -2.0, 70.0),
    # A storey up, looking down the parking lane: the rays to each car's
    # lower body cross the box of the car in front just over its roof.
    "lane_storey": (28081.0, 51500.0, 5.0, 0.0, -8.0, 70.0),
    # Two storeys up, a little across the lane.
    "lane_high": (28078.0, 51490.0, 7.0, 8.0, -12.0, 60.0),
}
SIZE = (480, 270)


def _tries():
    m = re.search(r"^const cc_streetlife_NEAR_TRIES: i32 = (\d+);",
                  SHADER.read_text(), re.M)
    assert m, "cc_streetlife_NEAR_TRIES is gone from raymarch.wgsl"
    return int(m.group(1))


def _near_hits(tries):
    """{view: (kind, t)} of the near trace with `tries` boxes per cell."""
    from cloudyview.soar.uniforms import APP_LIGHT_MARCH_LOD_DEGREES, ViewState

    source = SHADER.read_text()
    const = TRIES.format(_tries())
    assert source.count(const) == 1
    city = CityProbe(source.replace(const, TRIES.format(tries)))
    off = city.state.city_tile_offset_m
    out = {}
    for name, (x, y, z, az, el, fov) in VIEWS.items():
        view = ViewState(
            camera_position=[x + off[0], y + off[1], z],
            azimuth=az, elevation=el, fov=fov,
            output_size=SIZE, render_size=SIZE,
            jitter=False, subpixel=False,
            sun_azimuth=310.0, sun_elevation=22.0, exposure=6.0,
            light_march_lod_degrees=APP_LIGHT_MARCH_LOD_DEGREES)
        a = city.run(view, PROBE).reshape(-1, 4)
        out[name] = (np.rint(a[:, 0]).astype(int), a[:, 1].copy())
    return out


def _is_car(kind, t):
    return (t >= 0.0) & (kind >= 102) & (kind < 106)


@pytest.fixture(scope="module")
def near_hits():
    require_city()
    return {n: _near_hits(n) for n in (_tries(), 64, 1)}


def test_a_car_behind_another_is_traced(near_hits):
    tree, full = near_hits[_tries()], near_hits[64]
    for name in VIEWS:
        (k0, t0), (k1, t1) = tree[name], full[name]
        cars = int(_is_car(k1, t1).sum())
        assert cars >= 500, f"{name}: only {cars} car pixels; the view moved"
        bad = (k0 != k1) | (np.abs(t0 - t1) > 1e-4 * np.maximum(t1, 1.0))
        assert not bad.any(), (
            f"{name}: {int(bad.sum())} pixels meet a different first car "
            f"with {_tries()} tries than with every box tried")


def test_one_try_loses_cars(near_hits):
    # The negative control: the old behaviour, one box per cell, must miss
    # cars the exhaustive trace finds on these views.
    one, full = near_hits[1], near_hits[64]
    lost = sum(int((_is_car(*full[n]) & ~_is_car(*one[n])).sum())
               for n in VIEWS)
    assert lost >= 200, f"one try lost only {lost} car pixels"
