"""The outer field on the GPU: one texture of every voxel, or only its
bricks that hold cloud.

A cloud field is mostly clear air. Cut into bricks of BRICK_VOXELS voxels a
side, a field of scattered cumulus has cloud in a fifth to a third of its
bricks, and the rest need not be stored. shader/fieldbricks.wgsl says how a
stored brick lies in the atlas and how it is read; this module makes the
atlas and the index from a field, chooses between the two forms by one rule
(store_as_bricks), and holds the result on a device (FieldStore) for the
hosts: bindings 1 and 11 of group 0, and row 21 of the uniform block.

web/soar/fieldbricks.js is the browser's twin.
"""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Voxels along a brick's side: fieldbricks.wgsl FIELD_BRICK_VOXELS.
BRICK_VOXELS = 16
# The index's entry for a brick that is not stored: FIELD_BRICK_EMPTY.
EMPTY = 0xFFFFFFFF
# A brick's place in the atlas is three 10-bit counts of bricks.
ATLAS_BRICKS_MAX = 1023

# The rule. A field is stored as bricks when no more than this share of its
# bricks hold any extinction. A stored brick is (17 / 16)^3 = 1.2 of its own
# voxels, and a read through the index costs more than a read of the one
# texture wherever the brick is stored, so bricks pay only where enough of
# them are empty. At a half, bricks take at most 60 % of the whole field's
# memory. Measured (benchmarking/2026-12-17-field-bricks/results.md): under
# about 30 % stored a frame is mostly the faster through bricks; from 35 to
# 50 % it is from a quarter faster to 40 % slower by the view; over 60 %
# slower nearly everywhere. No real field between 36 and 85 % has tried it.
BRICKS_USED_MAX = 0.5


def store_as_bricks(used_share: float) -> bool:
    """Whether a field with this share of its bricks holding extinction is
    stored as bricks (else as one texture of every voxel)."""
    return used_share <= BRICKS_USED_MAX


def brick_counts(shape) -> tuple:
    """Bricks along each axis of a field of `shape` voxels: the last brick
    of an axis may reach past the field."""
    return tuple(-(-int(n) // BRICK_VOXELS) for n in shape)


def _layer(sigma: np.ndarray, bx: int) -> np.ndarray:
    """Brick layer `bx` along x with every brick's extra voxel: float16,
    (17, by * 16 + 1, bz * 16 + 1). Beyond the field's last voxel x and y
    start again from voxel 0 and z repeats its last level, whether or not
    the field tiles: a field that does not is never read there (the
    shader holds its coordinate to the outermost voxel centres)."""
    nx, ny, nz = sigma.shape
    _, by, bz = brick_counts(sigma.shape)
    b = BRICK_VOXELS
    ix = np.arange(bx * b, bx * b + b + 1) % nx
    own = min(b + 1, nx - bx * b)
    layer = np.empty((b + 1, by * b + 1, bz * b + 1), np.float16)
    layer[:own, :ny, :nz] = sigma[bx * b:bx * b + own]
    if own < b + 1:
        layer[own:, :ny, :nz] = sigma[ix[own:]]
    layer[:, :, nz:] = layer[:, :, nz - 1:nz]
    layer[:, ny:] = layer[:, np.arange(ny, by * b + 1) % ny]
    return layer


def _in_order(work, items):
    """work(item) of each of `items`, made on several threads and given in
    their order, a few ahead of the caller. (NumPy lets go of the interpreter
    while it copies and compares.)"""
    threads = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(threads) as pool:
        ahead = deque()
        for item in items:
            ahead.append(pool.submit(work, item))
            if len(ahead) > threads:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


def _windows(layer: np.ndarray) -> np.ndarray:
    """The layer's bricks as (by, bz, 17, 17, 17) views of it."""
    b = BRICK_VOXELS
    side = b + 1
    return np.lib.stride_tricks.sliding_window_view(
        layer, (side, side, side))[0, ::b, ::b]


def occupancy(sigma: np.ndarray, on_slab=None) -> np.ndarray:
    """Which bricks of `sigma` (nx, ny, nz) hold any extinction, their extra
    voxels counted: bool, (bx, by, bz).

    `on_slab`, if given, is called with each brick layer's own voxels in
    order, float16 (16 or fewer, ny, nz): the field as it is stored, a slab
    at a time, for a caller that checks or hashes it."""
    nx, ny, nz = sigma.shape
    counts = brick_counts(sigma.shape)
    used = np.zeros(counts, bool)
    b = BRICK_VOXELS

    def one(bx):
        layer = _layer(sigma, bx)
        return layer, (_windows(layer) > 0).any(axis=(2, 3, 4))
    for bx, (layer, holds) in enumerate(_in_order(one, range(counts[0]))):
        if on_slab is not None:
            on_slab(layer[:min(b, nx - bx * b), :ny, :nz])
        used[bx] = holds
    return used


def atlas_counts(count: int) -> tuple:
    """Bricks along each axis of the atlas that holds `count` of them:
    as near a cube as holds them."""
    ax = 1
    while ax ** 3 < count:
        ax += 1
    return ax, ax, -(-count // (ax * ax))


def pack(sigma: np.ndarray, used: np.ndarray, texture_limit: int = 2048):
    """(atlas, index) of `sigma` (nx, ny, nz) for the bricks `used`
    (occupancy's).

    `atlas` is float16 in the field's axis order, (ax, ay, az) bricks of 17
    voxels a side; brick number s of the stored bricks, counted through
    `used` in C order, is at ((s // (ay az)), (s // az) % ay, s % az).
    `index` is uint32, (bx, by, bz): EMPTY, or that place as
    x | y << 10 | z << 20.
    """
    side = BRICK_VOXELS + 1
    count = int(used.sum())
    # A field with no extinction anywhere stores no brick; the atlas is one
    # brick of zeros that no index entry names, since a texture has a size.
    ax, ay, az = atlas_counts(max(count, 1))
    if max(ax, ay, az) * side > texture_limit or max(ax, ay, az) > ATLAS_BRICKS_MAX:
        raise ValueError(
            f"{count} bricks need an atlas of {ax * side} x {ay * side} x "
            f"{az * side} voxels, past this device's 3D texture limit of "
            f"{texture_limit} on an axis")
    atlas = np.zeros((ax * side, ay * side, az * side), np.float16)
    slot = 0
    rows = np.flatnonzero(used.any(axis=(1, 2)))
    for bx, layer in zip(rows, _in_order(lambda bx: _layer(sigma, bx), rows)):
        for brick in _windows(layer)[used[bx]]:
            x, y, z = slot // (ay * az), (slot // az) % ay, slot % az
            atlas[x * side:(x + 1) * side, y * side:(y + 1) * side,
                  z * side:(z + 1) * side] = brick
            slot += 1
    slots = np.arange(count, dtype=np.uint32)
    index = np.full(used.shape, EMPTY, np.uint32)
    index[used] = ((slots // (ay * az)) | (((slots // az) % ay) << 10)
                   | ((slots % az) << 20))
    return atlas, index


def read(atlas: np.ndarray, index: np.ndarray, voxels: np.ndarray,
         offset=(0, 0, 0)) -> np.ndarray:
    """The values at whole voxels (k, 3) read through the bricks as the
    shader finds them, `offset` (0 or 1 an axis) further on inside each
    voxel's own brick: its extra voxels with 1."""
    b, side = BRICK_VOXELS, BRICK_VOXELS + 1
    brick = voxels // b
    entry = index[brick[:, 0], brick[:, 1], brick[:, 2]]
    stored = entry != EMPTY
    place = np.stack([entry & 1023, (entry >> 10) & 1023,
                      (entry >> 20) & 1023], axis=1).astype(np.int64)
    a = place * side + (voxels - brick * b) + np.asarray(offset)
    out = np.zeros(len(voxels), np.float16)
    out[stored] = atlas[a[stored, 0], a[stored, 1], a[stored, 2]]
    return out


def unpack(atlas: np.ndarray, index: np.ndarray, shape) -> np.ndarray:
    """The field (nx, ny, nz) = `shape` that `atlas` and `index` hold
    (pack's), float16: for a tool that reads a field stored as bricks back
    from a file."""
    b = BRICK_VOXELS
    shape = tuple(int(v) for v in shape)
    if index.shape != brick_counts(shape):
        raise ValueError(f"an index of {index.shape} bricks is not that of a "
                         f"field of {shape} voxels")
    out = np.zeros(shape, np.float16)
    for bx, by, bz in np.argwhere(index != EMPTY):
        e = int(index[bx, by, bz])
        x, y, z = ((e & 1023) * (b + 1), ((e >> 10) & 1023) * (b + 1),
                   ((e >> 20) & 1023) * (b + 1))
        own = out[bx * b:(bx + 1) * b, by * b:(by + 1) * b,
                  bz * b:(bz + 1) * b]
        own[...] = atlas[x:x + own.shape[0], y:y + own.shape[1],
                         z:z + own.shape[2]]
    return out


def write_r16(device, tex, array: np.ndarray, texels: int = 1 << 24,
              on_slab=None) -> None:
    """Write (nx, ny, nz) `array` into r16float `tex` (nz, ny, nx), a slab
    of x at a time: the half-precision copy is a slab's, never the whole
    field's, and each slab is submitted before the next is made. `on_slab` is
    shown each."""
    nx, ny, nz = array.shape
    step = max(1, texels // max(1, ny * nz))
    for i0 in range(0, nx, step):
        slab = np.ascontiguousarray(array[i0:i0 + step], dtype=np.float16)
        if on_slab is not None:
            on_slab(slab)
        device.queue.write_texture(
            {"texture": tex, "origin": (0, 0, i0)}, slab,
            {"bytes_per_row": nz * 2, "rows_per_image": ny},
            (nz, ny, slab.shape[0]))
        device.queue.submit([])


class FieldStore:
    """A field (nx, ny, nz) on a device, as the shader reads the outer
    level: `vol` (binding 1), `index` (binding 11), `shape` (field_dims of the
    block) and `bricks`, whether it is stored as its bricks that hold cloud
    (the switch FIELD_BRICKS of every module that samples it).

    The form is store_as_bricks' choice from the field's occupancy unless
    `bricks` says (True or False: for a test, or to time one form against
    the other). `on_slab` is occupancy's.
    """

    def __init__(self, device, sigma: np.ndarray, *, bricks=None,
                 on_slab=None):
        import wgpu                                    # local: GPU only on use
        sigma = np.asarray(sigma)
        if sigma.ndim != 3:
            raise ValueError("the extinction field is (nx, ny, nz)")
        self.shape = nx, ny, nz = tuple(int(v) for v in sigma.shape)
        limit = device.limits.get("max-texture-dimension-3d", 2048)
        if max(self.shape) > limit:
            raise ValueError(f"Volume {nx}x{ny}x{nz} exceeds this device's "
                             f"3D texture limit of {limit} on one axis.")
        used = occupancy(sigma, on_slab)
        self.bricks_used = float(used.mean())
        self.bricks = (store_as_bricks(self.bricks_used) if bricks is None
                       else bool(bricks))
        usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
        index = np.full((1, 1, 1), EMPTY, np.uint32)
        if self.bricks:
            held, index = pack(sigma, used, limit)
        else:
            held = sigma
        hx, hy, hz = held.shape
        self.vol = device.create_texture(
            size=(hz, hy, hx), dimension="3d", format="r16float", usage=usage)
        write_r16(device, self.vol, held)
        ix, iy, iz = index.shape
        self.index = device.create_texture(
            size=(iz, iy, ix), dimension="3d", format="r32uint", usage=usage)
        device.queue.write_texture(
            {"texture": self.index}, np.ascontiguousarray(index),
            {"bytes_per_row": iz * 4, "rows_per_image": iy}, (iz, iy, ix))
        # What the field holds on the card, in bytes.
        self.nbytes = held.size * 2 + index.size * 4

    def destroy(self) -> None:
        self.vol.destroy()
        self.index.destroy()
