"""How far a ray may hop from each brick, by octant (bricks.wgsl's br_hop_*):
the GPU's codes against their definition, counted in numpy."""

import numpy as np
import pytest

from cloudyview.soar import bricks


@pytest.fixture(scope="module")
def device():
    wgpu = pytest.importorskip("wgpu")
    return wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()


def codes(cloud: np.ndarray, periodic: bool) -> np.ndarray:
    """Each brick's eight codes in a u32, by counting the bricks with cloud in
    every cube of every side: off the grid there is none, but around a tiled
    side."""
    pad = max(bricks.HOP_SIDES)
    around = np.pad(cloud, ((pad, pad), (pad, pad), (0, 0)),
                    mode="wrap" if periodic else "constant")
    around = np.pad(around, ((0, 0), (0, 0), (pad, pad)))
    counts = np.pad(around.astype(np.int64), ((1, 0),) * 3)
    for axis in range(3):
        counts = counts.cumsum(axis)
    at = np.stack(np.meshgrid(*map(np.arange, cloud.shape),
                              indexing="ij")) + pad
    out = np.zeros(cloud.shape, np.uint32)
    for octant in range(8):
        code = np.zeros(cloud.shape, np.uint32)
        empty = np.ones(cloud.shape, bool)
        for k, side in enumerate(bricks.HOP_SIDES, 1):
            low = np.stack([at[a] if octant >> a & 1 else at[a] + 1 - side
                            for a in range(3)])
            held = sum((-1) ** (3 - i - j - m)
                       * counts[low[0] + i * side, low[1] + j * side,
                                low[2] + m * side]
                       for i in (0, 1) for j in (0, 1) for m in (0, 1))
            empty &= held == 0
            code[empty] = k
        out |= code << np.uint32(4 * octant)
    return out


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dims, share", [
    ((12, 10, 9), 0.05), ((40, 37, 15), 0.003), ((4, 6, 5), 0.1),
    ((7, 5, 6), 0.0)])
def test_the_codes_are_the_largest_empty_cubes(device, dims, share, periodic):
    import wgpu
    cloud = np.random.default_rng(3).random(dims) < share
    majorants = np.where(cloud, 0.02, -1.0).astype(np.float32)
    buf = device.create_buffer_with_data(data=majorants,
                                         usage=wgpu.BufferUsage.STORAGE)
    builder = bricks.BrickBuilder(device, periodic=periodic)
    # In submits of 128 bricks, and in one.
    for reads in (27 * 128, bricks.SUBMIT_READS):
        tex = builder.hops(buf, dims, submit_reads=reads)
        row = 256 * -(-dims[2] * 4 // 256)
        raw = device.queue.read_texture(
            {"texture": tex}, {"bytes_per_row": row, "rows_per_image": dims[1]},
            dims[::-1])
        ours = np.frombuffer(raw, np.uint32).reshape(dims[0], dims[1], -1)
        np.testing.assert_array_equal(ours[:, :, :dims[2]],
                                      codes(cloud, periodic))
