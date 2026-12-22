"""fieldbricks.pack against the field it packs: every voxel, and every
voxel's upper neighbour along each axis as a trilinear read finds it inside
the voxel's own brick."""
import numpy as np
import pytest

from cloudyview.soar import fieldbricks as fb


def _field(shape, seed):
    rng = np.random.default_rng(seed)
    s = np.zeros(shape, np.float16)
    for _ in range(5):
        c = [int(rng.integers(0, n)) for n in shape]
        box = tuple(slice(max(0, k - 4), k + 4) for k in c)
        s[box] = rng.random(s[box].shape).astype(np.float16) + 0.1
    # The corners, where the wrap and the last level are read.
    s[0, 0, 0] = 0.7
    s[-1, -1, -1] = 0.9
    return s


@pytest.mark.parametrize("shape", [(48, 33, 21), (64, 48, 17), (32, 32, 32),
                                   (20, 70, 40), (7, 70, 60)])
def test_bricks_hold_the_field(shape):
    s = _field(shape, sum(shape))
    used = fb.occupancy(s)
    assert 0 < used.mean() < 1
    atlas, index = fb.pack(s, used)
    assert (index != fb.EMPTY).sum() == used.sum()
    v = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"),
                 -1).reshape(-1, 3)
    assert np.array_equal(fb.read(atlas, index, v), s.reshape(-1))
    assert np.array_equal(fb.unpack(atlas, index, shape), s)
    stored = used[tuple((v // fb.BRICK_VOXELS).T)]
    for axis in range(3):
        step = np.zeros(3, np.int64)
        step[axis] = 1
        partner = v + step
        n = shape[axis]
        # x and y go round; z repeats its last level.
        partner[:, axis] = (partner[:, axis] % n if axis < 2
                            else np.minimum(partner[:, axis], n - 1))
        want = s[tuple(partner.T)]
        got = fb.read(atlas, index, v, step)
        assert np.array_equal(got[stored], want[stored])
        # A brick that is not stored has nothing in its extra voxels either.
        assert not want[~stored].any()


def test_occupancy_hands_over_the_field_in_order():
    s = _field((40, 33, 21), 3)
    slabs = []
    fb.occupancy(s, slabs.append)
    assert np.array_equal(np.concatenate(slabs, axis=0), s)


def test_the_rule_is_the_share_of_bricks_used():
    assert fb.store_as_bricks(0.0)
    assert fb.store_as_bricks(fb.BRICKS_USED_MAX)
    assert not fb.store_as_bricks(np.nextafter(fb.BRICKS_USED_MAX, 1.0))
    assert not fb.store_as_bricks(1.0)


def test_a_field_with_no_extinction_has_no_bricks():
    s = np.zeros((32, 40, 20), np.float16)
    atlas, index = fb.pack(s, fb.occupancy(s))
    assert atlas.shape == (17, 17, 17) and not atlas.any()
    assert index.shape == (2, 3, 2) and (index == fb.EMPTY).all()
    assert np.array_equal(fb.unpack(atlas, index, s.shape), s)


def test_unpack_refuses_an_index_of_another_field():
    s = _field((48, 33, 21), 2)
    atlas, index = fb.pack(s, fb.occupancy(s))
    with pytest.raises(ValueError, match="not that of a field"):
        fb.unpack(atlas, index, (64, 33, 21))
