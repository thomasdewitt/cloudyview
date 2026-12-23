"""Lens water: its state's step (shader/lenswater.wgsl), and a picture seen
through it (shader/lens.wgsl), as soar/lens.py drives them.

The wetness a replay draws must not depend on how its frames split the
time: the browser's video export and `soar TRACK.json` both step the state
with the resampled track's fixed dt, and the law is linear in the wetness,
so a step of any length is exact at constant extinction. These pin the GPU
state pass against a numpy reference of that law, on a field of uniform
extinction (so sigma at the camera is known exactly), and that a dry lens
changes nothing.
"""

import math
import re

import numpy as np
import pytest

from cloudyview.soar import fieldbricks, shader
from cloudyview.soar.uniforms import ViewState
from tests.conftest import soar_gpu_adapter

# The shader's lens-water constants (lenswater.wgsl).
L_WET, K_WET, K_DRY, K_DRY_CLEAR, DRY_FLOOR = 30.0, 0.6, 0.2, 0.6, 0.002
SIGMA = 0.0625           # m^-1: exact in half and single float


def reference_step(w, sigma, dt):
    """One step of dw/dt = K_WET f (1 - w) - k_dry (1 - f) w, exactly, with
    k_dry = K_DRY in cloud and K_DRY_CLEAR in clear air: where the first
    law's level is under DRY_FLOOR."""
    f = 1.0 - math.exp(-sigma * L_WET)
    w_first = K_WET * f / (K_WET * f + K_DRY * (1.0 - f))
    k_dry = K_DRY if w_first >= DRY_FLOOR else K_DRY_CLEAR
    a = K_WET * f + k_dry * (1.0 - f)
    w_star = K_WET * f / a
    w = w_star + (w - w_star) * math.exp(-a * dt)
    return 0.0 if (w < DRY_FLOOR and w_star < DRY_FLOOR) else w


SHAPE, SIDE = (16, 16, 16), 1600.0
VIEW = ViewState(camera_position=[0.5 * SIDE] * 3, azimuth=30.0, elevation=0.0,
                 fov=70.0, output_size=(64, 36), render_size=(64, 36),
                 sun_azimuth=310.0, sun_elevation=35.0)
# Something with edges to see through the lens.
PICTURE = np.random.default_rng(4).random((36, 64, 3)).astype(np.float32)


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

    def __init__(self, field, sigma):
        from cloudyview.soar.lens import Lens
        self.field, self.lens = field, Lens(field)
        self.into(sigma)

    def into(self, sigma):
        fieldbricks.write_r16(self.field.device, self.field.vol_tex,
                              np.full(SHAPE, sigma, np.float32))

    def step(self, dt):
        """The picture `dt` seconds on."""
        return self.lens.through(PICTURE, VIEW, dt)

    @property
    def state(self):
        """Wetness, the level it heads for, 0, 0."""
        return self.lens.state()


def test_wetness_follows_the_exact_law_through_a_cloud_and_out(field):
    flight = Flight(field, SIGMA)
    w = 0.0
    trace = []
    # In: 4 s of dense cloud at 20 fps; out: 6 s of clear air.
    for sigma, n in ((SIGMA, 80), (0.0, 120)):
        flight.into(sigma)
        for _ in range(n):
            flight.step(0.05)
            w = reference_step(w, sigma, 0.05)
            trace.append((float(flight.state[0]), w))
    got, want = np.array(trace).T
    assert np.max(np.abs(got - want)) < 2e-4, (
        f"GPU wetness strays from the law by {np.max(np.abs(got - want)):.2e}")
    # Wetted toward w* = 0.94 (the in-cloud law, K_DRY 0.2), then drained
    # out of cloud at K_DRY_CLEAR: 0.83 exp(-0.6/s * 6 s) = 0.023.
    assert want[79] > 0.8 and want[-1] < 0.03


@pytest.mark.parametrize("sigma", [SIGMA, SIGMA / 8.0, SIGMA / 64.0])
def test_in_cloud_the_law_is_the_first_one(field, sigma):
    # Only the drain in clear air got faster: in cloud, thin cloud included,
    # w* is the first law's K_WET f / (K_WET f + 0.2 (1 - f)).
    flight = Flight(field, sigma)
    flight.step(0.5)
    f = 1.0 - math.exp(-sigma * L_WET)
    w_star_first = 0.6 * f / (0.6 * f + 0.2 * (1.0 - f))
    assert abs(float(flight.state[1]) - w_star_first) < 1e-6


def test_out_of_cloud_the_lens_drains_at_three_times_the_rate(field):
    flight = Flight(field, SIGMA)
    flight.step(4.0)
    w0 = float(flight.state[0])
    flight.into(0.0)
    flight.step(2.0)
    w1 = float(flight.state[0])
    assert abs(w1 / w0 - math.exp(-3.0 * 0.2 * 2.0)) < 1e-4


def test_a_faint_tail_of_extinction_is_clear_air(field):
    # A field's clear air can carry a tiny positive extinction (the RCE
    # demo's tail): it drains at the clear rate, not the in-cloud one.
    flight = Flight(field, SIGMA)
    flight.step(4.0)
    w0 = float(flight.state[0])
    flight.into(1e-6)
    flight.step(2.0)
    w1, w_star = (float(v) for v in flight.state[:2])
    assert 0.0 < w_star < DRY_FLOOR
    ratio = (w1 - w_star) / (w0 - w_star)
    assert abs(ratio - math.exp(-K_DRY_CLEAR * 2.0)) < 1e-4


def test_one_long_step_equals_many_short_ones(field):
    long, short = Flight(field, SIGMA), Flight(field, SIGMA)
    long.step(1.0)
    for _ in range(10):
        short.step(0.1)
    one, ten = long.state, short.state
    assert abs(one[0] - ten[0]) < 2e-5
    assert abs(one[1] - ten[1]) < 1e-6                         # w*, the same
    assert np.array_equal(one[2:], np.zeros(2, np.float32))


def test_a_zero_step_holds_the_lens_still(field):
    flight = Flight(field, SIGMA)
    for _ in range(20):
        flight.step(0.1)
    before = flight.state
    for _ in range(5):
        flight.step(0.0)
    assert np.array_equal(before, flight.state)


def test_a_dry_lens_draws_nothing(field):
    flight = Flight(field, 0.0)
    seen = flight.step(0.5)                               # clear air: dry
    assert flight.state[0] == 0.0
    assert np.array_equal(seen, PICTURE)


def test_a_wet_lens_draws_drops(field):
    flight = Flight(field, SIGMA)
    for _ in range(40):
        seen = flight.step(0.1)
    changed = np.any(seen != PICTURE, axis=-1).mean()
    assert 0.02 < changed < 0.6, f"{changed:.3f} of the frame under water"


def test_a_step_back_in_time_is_refused(field):
    with pytest.raises(ValueError, match="dt"):
        Flight(field, 0.0).step(-0.1)


def test_only_the_lens_state_pass_reads_the_lens_dt():
    """u.lens_dt is written for the state pass alone, and left over in the
    uniform block for the passes after it: no other program reads it."""
    reads = {name: len(re.findall(r"\bu\.lens_dt\b", re.sub(
                r"//[^\n]*", "", shader.assemble(name))))
             for name in ("lensstate", "lightmarch", "city", "citymarch",
                          "pathtrace")}
    assert reads.pop("lensstate") >= 1
    assert not any(reads.values()), reads
