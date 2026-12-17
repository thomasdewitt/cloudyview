"""cloudyview.levels: the heights of a field's levels, and the table the
shaders read them from."""

import numpy as np
import pytest

from cloudyview import levels


def grids():
    """Level heights as models space them, and some that are not."""
    rng = np.random.default_rng(3)
    out = {
        "geometric": 20.0 * np.cumsum(1.03 ** np.arange(120)),
        "dales": np.cumsum(np.r_[20.0, np.linspace(40.0, 200.0, 90)]),
        "one_thin": np.cumsum(np.r_[5000.0, 1.0, np.full(30, 600.0)]),
        "high": 30000.0 + np.cumsum(rng.uniform(5.0, 300.0, 200)),
        "two": np.array([100.0, 350.0]),
        "even": 25.0 + 50.0 * np.arange(64),
    }
    for k in range(20):
        out[f"random{k}"] = np.cumsum(rng.uniform(1.0, 400.0,
                                                  rng.integers(2, 300)))
    return out


@pytest.mark.parametrize("name", sorted(grids()))
def test_the_table_reads_each_height_exactly(name):
    """The shader's reading (table_coord_z, float32) against the definition
    (coord_z, float64), at every level, at the box's faces, and at many
    heights between: within a few float32 roundings of the heights."""
    z = grids()[name]
    table = levels.height_table(z)
    bottom, top = levels.box_z(z)
    rng = np.random.default_rng(1)
    h = np.concatenate([z, [bottom, top],
                        rng.uniform(bottom, top, 20000)])
    got = levels.table_coord_z(table, bottom, top, h)
    want = levels.coord_z(z, h)
    # A float32 height is off by up to half an ulp of itself; in levels, that
    # is the ulp over the layer it is in.
    ulp = np.spacing(np.float32(np.max(np.abs(h)))).astype(np.float64)
    tolerance = 4 * ulp / np.diff(z).min() + 1e-5
    assert np.max(np.abs(got - want)) < tolerance
    faces = levels.table_coord_z(table, bottom, top, [bottom, top])
    np.testing.assert_allclose(faces, [-0.5, z.size - 0.5], atol=tolerance)


@pytest.mark.parametrize("name", sorted(grids()))
def test_the_last_row_turns_levels_back_into_heights(name):
    """volume.wgsl level_height: the last row's texel i, read as the shader
    reads it, is height_at."""
    z = grids()[name]
    table = levels.height_table(z).astype(np.float64)
    last = table[-1]
    g = np.linspace(-0.5, z.size - 0.5, 5001)
    i = np.clip(np.floor(g), 0, z.size - 1).astype(int)
    f = g - i
    t = last[i]
    got = t[:, 0] + f * np.where(f < 0, t[:, 2], t[:, 1])
    want = levels.height_at(z, g)
    assert np.max(np.abs(got - want)) < 1e-6 * max(1.0, np.abs(z).max())
    np.testing.assert_allclose(levels.height_at(z, [-0.5, z.size - 0.5]),
                               levels.box_z(z), rtol=1e-12)


def test_height_at_undoes_coord_z():
    z = grids()["dales"]
    bottom, top = levels.box_z(z)
    h = np.linspace(bottom, top, 999)
    np.testing.assert_allclose(levels.height_at(z, levels.coord_z(z, h)), h,
                               rtol=1e-12)


def test_the_table_is_no_wider_than_a_texture():
    """Rows are added past TABLE_WIDTH, and the width is never under the
    level count (the last row holds every level)."""
    z = grids()["one_thin"]
    table = levels.height_table(z)
    assert table.shape[1] <= levels.TABLE_WIDTH and table.shape[0] > 2
    assert table.dtype == np.float32
    z = 10.0 * np.arange(5000) + 5.0
    assert levels.height_table(z).shape[1] == 5000


def test_bricks_are_groups_of_levels():
    z = grids()["dales"]
    count = -(-z.size // 4)
    heights = levels.brick_heights(z, 4, count)
    faces = levels.height_at(z, np.arange(count + 1) * 4 - 0.5)
    np.testing.assert_allclose(heights, np.diff(faces))
    bottom, top = levels.box_z(z)
    assert faces[0] == pytest.approx(bottom)
    assert faces[-1] >= top
    assert np.all(heights > 0)
    assert levels.thinnest(z) == np.diff(z).min()


def test_even_is_even_to_a_thousandth_of_a_layer():
    even = 25.0 + 50.0 * np.arange(64)
    assert levels.is_even(even)
    # float32's rounding of an even grid far up is still even.
    assert levels.is_even(np.float32(30000.0 + 50.0 * np.arange(64)))
    nudged = even.copy()
    nudged[10] += 0.04
    assert levels.is_even(nudged)
    nudged[10] += 0.02
    assert not levels.is_even(nudged)


@pytest.mark.parametrize("z, message", [
    ([1.0], "two heights or more"),
    ([1.0, np.nan], "finite"),
    ([1.0, 1.0, 2.0], "ascend"),
    ([3.0, 2.0, 1.0], "ascend"),
])
def test_levels_that_are_no_levels_are_refused(z, message):
    with pytest.raises(ValueError, match=message):
        levels.check_levels(z)


def test_a_box_is_checked_against_its_levels():
    z = np.array([525.0, 575.0, 650.0, 800.0])
    bottom, top = levels.box_z(z)
    assert (bottom, top) == (500.0, 875.0)
    np.testing.assert_array_equal(levels.check_box(z, bottom, top, 4), z)
    # float32's faces pass.
    levels.check_box(z, float(np.float32(bottom)), float(np.float32(top)), 4)
    with pytest.raises(ValueError, match="4 levels and 3 heights"):
        levels.check_box(z[:3], bottom, top, 4)
    with pytest.raises(ValueError, match="half a layer"):
        levels.check_box(z, bottom - 25.0, top, 4)
    with pytest.raises(ValueError, match="half a layer"):
        levels.check_box(z, bottom, 900.0, 4)


def test_even_levels_fill_their_box():
    z = levels.even_levels(16, 100.0, 900.0)
    assert levels.is_even(z)
    assert levels.box_z(z) == pytest.approx((100.0, 900.0))
