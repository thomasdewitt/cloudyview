"""Lens water: the drops and what they do (shader/lens/water.wgsl), and a
picture seen through them (shader/lens/view.wgsl), as soar/lens.py drives them.

The air is a field of one extinction, so that how fast the lens wets is known.
"""

import math

import numpy as np
import pytest

from cloudyview.soar import fieldbricks, lens as L
from cloudyview.soar.uniforms import ViewState
from tests.conftest import soar_gpu_adapter

CLOUD = 0.0625           # m^-1: exact in half and single float
SHAPE, SIDE = (16, 16, 16), 1600.0
SIZE = (320, 180)
X, Y, R, V = range(4)    # struct Drop


def view(**other):
    return ViewState(**{**dict(
        camera_position=[0.5 * SIDE] * 3, azimuth=30.0, elevation=0.0, fov=70.0,
        output_size=SIZE, render_size=SIZE, sun_azimuth=210.0,
        sun_elevation=35.0), **other})


# Bright above and dark below, with an edge between them to see bent.
PICTURE = np.where(np.arange(SIZE[1])[:, None, None] < SIZE[1] // 2, 0.8, 0.1) \
    * np.ones((SIZE[1], SIZE[0], 3))


@pytest.fixture(scope="module")
def field():
    if soar_gpu_adapter() is None:
        pytest.skip("No GPU adapter available (a software rasterizer does "
                    "not count).")
    from cloudyview.soar.lightbake import FieldOnDevice
    return FieldOnDevice(np.zeros(SHAPE, np.float32), bmin=(0.0, 0.0, 0.0),
                         bmax=(SIDE,) * 3, periodic=True, bricks=False)


class Flight:
    """A new lens, and the air about it."""

    def __init__(self, field, sigma, **view_options):
        self.field, self.lens = field, L.Lens(field)
        self.view = view(**view_options)
        self.into(sigma)

    def into(self, sigma):
        fieldbricks.write_r16(self.field.device, self.field.vol_tex,
                              np.full(SHAPE, sigma, np.float32))
        return self

    def fly(self, seconds, dt=0.5):
        """The picture `seconds` on, in frames of `dt`."""
        for _ in range(round(seconds / dt)):
            seen = self.lens.through(PICTURE, self.view, dt)
        return seen

    @property
    def drops(self):
        return self.lens.state()

    @property
    def water(self):
        return float((self.drops[:, R].astype(np.float64) ** 3).sum())


@pytest.fixture(scope="module")
def soaked(field):
    """After 8 s of dense cloud: the drops, and the picture."""
    flight = Flight(field, CLOUD)
    seen = flight.fly(8.0)
    return flight.drops, seen


def test_the_frame_is_the_shader_s_struct():
    assert L.STEPS_PER_SECOND == 60 and "LENS_STEP: f32 = 1.0 / 60.0" in L.SOURCE
    assert L.DROPS == 32 * int(L._const("LENS_WORDS").rstrip("u"))
    assert set(L.FRAME.members) == {"aspect", "focal", "down", "pixel", "sun",
                                    "glint", "since"}


def test_the_clock_takes_whole_steps_and_loses_no_time():
    for rate in (24, 30, 59.94, 60, 144):
        clock = L.LensClock()
        steps = sum(clock.advance(1.0 / rate) for _ in range(1000))
        assert abs(steps / 60 + clock.since - 1000 / rate) < 1e-4, rate
    # A frame of two steps is always two.
    clock = L.LensClock()
    assert {clock.advance(1.0 / 30.0) for _ in range(5000)} == {2}


def test_a_dry_lens_draws_nothing(field):
    flight = Flight(field, 0.0)
    assert np.array_equal(flight.fly(1.0), PICTURE)
    assert len(flight.drops) == 0


def test_a_faint_tail_of_extinction_is_clear_air(field):
    # A field's clear air can carry a tiny positive extinction.
    flight = Flight(field, 1e-6)
    assert np.array_equal(flight.fly(2.0), PICTURE)


def test_cloud_wets_it_with_drops_of_many_sizes(soaked):
    drops, seen = soaked
    r = drops[:, R]
    assert len(drops) > 300
    assert np.percentile(r, 99) > 4 * np.median(r)
    covered = np.any(seen != PICTURE, axis=-1).mean()
    assert 0.03 < covered < 0.4, f"{covered:.3f} of the frame under water"
    assert np.all(np.isfinite(seen)) and seen.min() >= 0.0 and seen.max() <= 1.0


def test_rain_wets_it_as_cloud_of_as_much_water(field):
    from cloudyview.soar.lightbake import FieldOnDevice
    raining = FieldOnDevice(np.zeros(SHAPE, np.float32), bmin=(0.0, 0.0, 0.0),
                            bmax=(SIDE,) * 3, periodic=True, bricks=False,
                            rain_fraction=np.ones(SHAPE, np.float32))
    def soaked_by(air, sigma):
        flight = Flight(air, sigma)
        flight.fly(3.0)
        return flight
    rain = soaked_by(raining, 2.0**-10)
    cloud = soaked_by(field, 60 * 2.0**-10)
    assert len(rain.drops) == len(cloud.drops)
    assert rain.water == pytest.approx(cloud.water, rel=1e-3)
    assert len(rain.drops) > 5 * len(soaked_by(field, 2.0**-10).drops) > 0


def test_no_two_drops_lie_on_one_another(soaked):
    drops, _ = soaked
    # Any that touch become one. A few have only just met.
    at, r = drops[:, :2], drops[:, R]
    apart = np.linalg.norm(at[:, None] - at[None], axis=-1)
    inside = apart < 0.8 * np.maximum(r[:, None], r[None])
    np.fill_diagonal(inside, False)
    assert inside.any(axis=1).mean() < 0.03


def test_the_large_ones_run_and_the_small_ones_stay(soaked):
    drops, _ = soaked
    running = drops[:, V] > 0.01
    assert 3 <= running.sum() < 0.2 * len(drops)
    assert np.median(drops[running, R]) > 3 * np.median(drops[~running, R])


def test_two_that_meet_keep_their_water(field):
    # Two drops side by side, in clear air for one step: what is lost is what
    # dries, and there is one, with the volume of both, between them.
    flight = Flight(field, 0.0)
    drops = np.zeros((L.DROPS, 8), np.float32)
    drops[7, :3] = 0.0, 0.0, 0.010
    drops[900, :3] = 0.013, 0.0, 0.006
    flight.lens.device.queue.write_buffer(flight.lens.drops[0], 0, drops.tobytes())
    flight.fly(1 / 60, dt=1 / 60)
    (one,) = flight.drops
    volume = 0.010 ** 3 + 0.006 ** 3
    assert one[R] ** 3 == pytest.approx(volume, rel=0.01)
    assert one[X] == pytest.approx(0.013 * 0.006 ** 3 / volume, rel=1e-3)
    assert one[4] > 0.05                     # wider than high


def test_a_heavy_drop_runs_and_leaves_beads(field):
    flight = Flight(field, 0.0)
    drops = np.zeros((L.DROPS, 8), np.float32)
    drops[0, :3] = 0.1, -0.4, 0.025
    flight.lens.device.queue.write_buffer(flight.lens.drops[0], 0, drops.tobytes())
    before = flight.water
    flight.fly(1.0, dt=0.1)
    now = flight.drops
    head = now[np.argmax(now[:, R])]
    assert head[Y] > -0.3 and head[V] > 0
    beads = now[now[:, R] < 0.5 * head[R]]
    assert len(beads) >= 3 and np.all(beads[:, Y] < head[Y])
    assert flight.water < before


def test_drops_on_a_lens_that_looks_straight_down_stay(field):
    flight = Flight(field, 0.0, elevation=-90.0)
    drops = np.zeros((L.DROPS, 8), np.float32)
    drops[0, :3] = 0.1, -0.4, 0.025
    flight.lens.device.queue.write_buffer(flight.lens.drops[0], 0, drops.tobytes())
    flight.fly(1.0)
    (one,) = flight.drops
    assert abs(one[Y] + 0.4) < 1e-6


def test_out_of_the_cloud_it_clears(field):
    flight = Flight(field, CLOUD)
    flight.fly(8.0)
    wet = flight.water
    flight.into(0.0).fly(8.0)
    assert flight.water < 0.15 * wet
    seen = flight.fly(30.0, dt=1.0)
    assert len(flight.drops) == 0
    assert np.array_equal(seen, PICTURE)


def test_a_flight_s_drops_are_the_same_at_any_frame_rate(field):
    long, short = Flight(field, CLOUD), Flight(field, CLOUD)
    long.fly(4.0, dt=0.5)
    short.fly(4.0, dt=1 / 30)
    assert np.array_equal(long.drops, short.drops)


def test_a_zero_step_holds_the_lens_still(field):
    flight = Flight(field, CLOUD)
    seen = flight.fly(4.0)
    before = flight.drops
    for _ in range(3):
        again = flight.lens.through(PICTURE, flight.view, 0.0)
    assert np.array_equal(before, flight.drops)
    assert np.array_equal(seen, again)


def test_a_drop_shows_the_scene_upside_down(field):
    # One large drop over the picture's edge, with the sun behind the camera:
    # dark in its upper half, where the ray bends down, and bright below.
    flight = Flight(field, 0.0)
    drops = np.zeros((L.DROPS, 8), np.float32)
    drops[0, :3] = 0.0, 0.0, 0.2
    flight.lens.device.queue.write_buffer(flight.lens.drops[0], 0, drops.tobytes())
    seen = flight.lens.through(PICTURE, flight.view, 0.0)[..., 0]
    w, h = SIZE
    column = seen[:, w // 2]
    up, down = (column[int(h * (0.5 + s * 0.12))] for s in (-1, 1))
    assert up < 0.25 and down > 0.6


def test_a_step_back_in_time_is_refused(field):
    with pytest.raises(ValueError, match="dt"):
        Flight(field, 0.0).lens.through(PICTURE, view(), -0.1)
    with pytest.raises(ValueError, match="dt"):
        L.LensClock().advance(math.nan)
