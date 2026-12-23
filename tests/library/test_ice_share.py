"""The ice's share per block (cloudyview/ice_share.py): what a block holds,
the partial blocks of an odd axis, and the fill of the empty blocks."""

import numpy as np
import pytest

from cloudyview import ice_share as ish


def test_a_block_holds_its_ice_extinction_over_its_total():
    """Not the mean of the eight shares: one dense ice voxel among seven
    thin liquid ones makes the block nearly all ice."""
    sigma = np.full((2, 2, 2), 1e-4)
    ice = np.zeros((2, 2, 2))
    sigma[0, 0, 0] = ice[0, 0, 0] = 1e-2
    q = ish.ice_share(sigma, ice)
    assert q.shape == (1, 1, 1) and q.dtype == np.uint8
    f = 1e-2 / (1e-2 + 7e-4)
    assert q[0, 0, 0] == np.floor(255 * f + 0.5)
    assert q[0, 0, 0] > 255 / 8 * 7


def test_odd_axes_end_in_partial_blocks():
    rng = np.random.default_rng(1)
    sigma = rng.uniform(0.5, 1.0, (5, 3, 7))
    ice = sigma * rng.uniform(0, 1, sigma.shape)
    q = ish.ice_share(sigma, ice)
    assert q.shape == ish.coarse_shape(sigma.shape) == (3, 2, 4)
    for b in np.ndindex(q.shape):
        at = tuple(slice(2 * i, 2 * i + 2) for i in b)
        f = ice[at].sum() / sigma[at].sum()
        assert abs(int(q[b]) - 255 * f) <= 0.5 + 1e-9


def test_the_sums_are_the_same_slab_by_slab():
    rng = np.random.default_rng(2)
    sigma = rng.uniform(0, 1, (13, 6, 5)) * (rng.uniform(size=(13, 6, 5)) > 0.5)
    ice = sigma * rng.uniform(0, 1, sigma.shape)
    whole = ish.block_sums(lambda a, b: (sigma[a:b], ice[a:b]), sigma.shape)
    slabs = ish.block_sums(lambda a, b: (sigma[a:b], ice[a:b]), sigma.shape,
                           slab_voxels=1)
    for w, s in zip(whole, slabs):
        np.testing.assert_allclose(w, s, rtol=1e-15, atol=0)


def _blocks(values):
    """A field of 2 x 2 x 2 blocks: `values` holds each block's share, NaN
    for an empty block."""
    values = np.asarray(values, dtype=float)
    full = np.isfinite(values)
    sigma = np.repeat(np.repeat(np.repeat(full.astype(float), 2, 0), 2, 1),
                      2, 2)
    f = np.repeat(np.repeat(np.repeat(np.where(full, values, 0), 2, 0), 2, 1),
                  2, 2)
    return sigma, sigma * f


def test_an_all_ice_cloud_is_all_ice_to_its_edge():
    v = np.full((7, 7, 5), np.nan)
    v[2:5, 2:5, 1:4] = 1.0
    q = ish.ice_share(*_blocks(v))
    near = np.zeros(v.shape, bool)
    near[1:6, 1:6, 0:5] = True
    assert np.all(q[near] == 255)
    assert np.all(q[~near] == 0)


def test_a_face_before_an_edge_before_a_corner_and_ties_rounded():
    v = np.full((5, 5, 5), np.nan)
    v[2, 2, 3] = 0.2            # a face of (2, 2, 2)
    v[3, 3, 2] = 0.9            # an edge of it
    v[1, 1, 1] = 0.6            # a corner of it
    q = ish.ice_share(*_blocks(v))
    assert q[2, 2, 2] == np.floor(0.2 * 255 + 0.5)
    v[2, 2, 3] = np.nan
    v[1, 1, 2] = 0.5            # a second edge
    q = ish.ice_share(*_blocks(v))
    a, b = np.floor(0.9 * 255 + 0.5), np.floor(0.5 * 255 + 0.5)
    assert q[2, 2, 2] == (a + b + 1) // 2
    v[3, 3, 2] = v[1, 1, 2] = np.nan
    q = ish.ice_share(*_blocks(v))
    assert q[2, 2, 2] == np.floor(0.6 * 255 + 0.5)


def test_the_lateral_wrap_only_where_nothing_inside_is_near():
    v = np.full((6, 4, 3), np.nan)
    v[0, 1, 1] = 1.0
    v[2, 1, 1] = 0.0
    q = ish.ice_share(*_blocks(v))
    # Across the seam from the ice, with no cloud near inside: the ice's.
    assert q[5, 1, 1] == 255
    # Beside the ice inside the array, and beside the liquid too: a tie of
    # faces, so the mean, and the seam brings nothing more.
    assert q[1, 1, 1] == 128
    # z does not wrap.
    v = np.full((4, 4, 4), np.nan)
    v[1, 1, 0] = 1.0
    q = ish.ice_share(*_blocks(v))
    assert q[1, 1, 3] == 0 and q[1, 1, 1] == 255


@pytest.mark.parametrize("bad", ["negative", "nan", "ice above total",
                                 "shape"])
def test_bad_input_is_refused(bad):
    sigma = np.ones((4, 4, 4))
    ice = 0.5 * sigma
    if bad == "negative":
        sigma[1, 1, 1] = -1
    elif bad == "nan":
        ice[0, 0, 0] = np.nan
    elif bad == "ice above total":
        ice[2, 2, 2] = 1.5
    else:
        ice = ice[:, :, :3]
    with pytest.raises(ValueError):
        ish.ice_share(sigma, ice)


def test_the_ice_and_the_rain_are_summed_together_and_fit_in_the_whole():
    """Each part's sums are what it has alone; and two shares that round up
    past the whole between them (127.5 and 127.5 of 255) are held as 255."""
    rng = np.random.default_rng(4)
    sigma = rng.uniform(0.1, 1, (6, 4, 5))
    ice = sigma * rng.uniform(0, 0.5, sigma.shape)
    rain = sigma * rng.uniform(0, 0.5, sigma.shape)
    total, i, r = ish.block_sums(
        lambda a, b: (sigma[a:b], ice[a:b], rain[a:b]), sigma.shape)
    for part, summed in ((ice, i), (rain, r)):
        alone = ish.block_sums(lambda a, b: (sigma[a:b], part[a:b]),
                               sigma.shape)
        np.testing.assert_array_equal(summed, alone[1])
    half = ish.share_of_sums(np.ones((2, 2, 2)), np.full((2, 2, 2), 0.5))
    assert half[0, 0, 0] == 128
    both = ish.shares_texels(half, half, (4, 4, 4))
    assert both.shape == (2, 2, 2, 2)
    assert both[0, 0, 0].tolist() == [128, 127]
    assert ish.shares_texels(None, half, (4, 4, 4))[..., 0].max() == 0
    assert ish.shares_texels(None, None, (4, 4, 4)) is None
    np.testing.assert_array_equal(ish.shares_texels(half, None, (4, 4, 4)),
                                  half)
