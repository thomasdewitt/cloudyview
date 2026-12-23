"""The ice's and the rain's shares of the extinction, as the renderers hold them.

One value of each per block of 2 x 2 x 2 voxels of the field, in eight bits
(r8unorm on the GPU, or rg8unorm where there is rain; the rest is droplets).
The extinction stays at the field's resolution; only
the share is coarse. It is the largest thing held beside the extinction: in
the page, witness keeps it whenever a demo has one, and on utah-convection
the full-resolution share was 1980 MiB of the page's 7195.

A block's value is its ice's (or rain's) extinction over its total, the sums
over its voxels, not the mean of their eight shares: a voxel with a trace of
cloud would otherwise count as much as the densest one beside it. Blocks start
at the array's origin; an axis of odd length ends in a partial block, whose
sums are over the voxels it has.

The renderers read the share trilinearly (ice.wgsl kinds_at), and only
where there is cloud. A block with no extinction would hold 0, all droplets,
and a read at the edge of a cloud would blend toward it: the edge of an
all-ice cloud would read as partly liquid. (The full-resolution file did
exactly this, writing 0 in every empty voxel.) So an empty block takes the
share of the nearest of the 26 blocks around it that have extinction: a face
neighbour before an edge one, an edge one before a corner one, and the
rounded mean where several are equally near. One block of reach is enough. A
trilinear read touches the values whose centres lie within one block of the
point along each axis, and the renderers ask for the share only where the
extinction, itself read trilinearly at the field's voxels, is positive, so
within one voxel (half a block) of a voxel with cloud, whose block's centre
is within a quarter block of it. Every value such a read touches is therefore
less than two blocks from a block with cloud along every axis: in it, or
next to it.

Neighbours are looked for inside the array first, and across the lateral wrap
only for a block that has none inside, so that a bounded field is never
tinted from its opposite face while a periodic field's cloud at one face
still reaches the empty blocks across the seam. Whether a field is periodic
is not known here (the browser lets it be switched in flight), and this rule
needs no answer. A block with no neighbour that has cloud keeps 0; nothing
reads it.

web/soar/iceshare.js is the same arithmetic, for a file dropped on the
browser; tests/app/test_ice_share_parity.py holds the two equal, value for
value.
"""

import itertools
from typing import Callable, Optional, Tuple

import numpy as np

# Voxels per value along each axis.
VOXELS_PER_VALUE = 2

# The eight-bit scale: a share f is stored as floor(255 f + 0.5).
QUANT = 255

# The 26 neighbours by how near they are: faces (1), edges (2), corners (3).
_RINGS = [[o for o in itertools.product((-1, 0, 1), repeat=3)
           if sum(map(abs, o)) == k] for k in (1, 2, 3)]

# Field voxels in one slab of the block sums: two float64 arrays of 256 MiB.
_SLAB_VOXELS = 1 << 25


def coarse_shape(shape, per: int = VOXELS_PER_VALUE) -> tuple:
    """The share's (x, y, z) shape for a field of `shape`: ceil(n / per)."""
    return tuple(-(-int(n) // per) for n in shape)


def block_sums(read: Callable[[int, int], Tuple[np.ndarray, ...]],
               shape, per: int = VOXELS_PER_VALUE,
               slab_voxels: int = _SLAB_VOXELS):
    """Each block's total extinction and a part's (the ice's), or several
    parts' (the ice's and the rain's), in float64.

    `read(i0, i1)` gives the extinction and the parts' extinction of the
    field's x planes i0 to i1 (any float type, the same shape), so a field
    too large to hold twice in float64 is summed a slab at a time. Slabs
    start at multiples of `per`, so each block is summed within one slab.
    """
    nx, ny, nz = (int(n) for n in shape)
    cx, cy, cz = coarse_shape(shape, per)
    sums = None
    step = per * max(1, slab_voxels // max(1, ny * nz * per))
    for i0 in range(0, nx, step):
        i1 = min(i0 + step, nx)
        given = [np.asarray(a, dtype=np.float64) for a in read(i0, i1)]
        if sums is None:
            sums = [np.zeros((cx, cy, cz)) for _ in given]
        names = ("extinction", "ice extinction", "rain extinction")
        for name, a in zip(names, given):
            if a.shape != (i1 - i0, ny, nz):
                raise ValueError(f"x planes {i0}..{i1} of the {name} are "
                                 f"{a.shape}, not {(i1 - i0, ny, nz)}")
            if not np.all(np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"the {name} must be finite and non-negative "
                                 f"(x planes {i0}..{i1})")
        for name, a in zip(names[1:], given[1:]):
            if np.any(a > given[0]):
                raise ValueError(f"the {name} exceeds the total in x planes "
                                 f"{i0}..{i1}")
        pad = ((0, -(i1 - i0) % per), (0, -ny % per), (0, -nz % per))
        b0, b1 = i0 // per, -(-i1 // per)
        for out, a in zip(sums, given):
            a = np.pad(a, pad)
            out[b0:b1] = a.reshape(b1 - b0, per, cy, per, cz, per).sum(
                axis=(1, 3, 5))
    return tuple(sums)


def share_of_sums(total: np.ndarray, part: np.ndarray) -> np.ndarray:
    """A part's eight-bit share of each block from its sums, the empty blocks
    filled from their neighbours (the head of the file)."""
    if total.shape != part.shape:
        raise ValueError(f"the sums disagree in shape: {total.shape} and "
                         f"{part.shape}")
    full = total > 0
    f = np.divide(part, total, out=np.zeros(total.shape), where=full)
    q = np.floor(np.clip(f, 0.0, 1.0) * QUANT + 0.5).astype(np.uint8)
    return _fill(q, full)


def ice_share(sigma: np.ndarray, sigma_ice: np.ndarray,
              per: int = VOXELS_PER_VALUE) -> np.ndarray:
    """The share as the renderers hold it, uint8 of coarse_shape(sigma.shape),
    from the field's extinction and the ice's part of it."""
    sigma = np.asarray(sigma)
    sigma_ice = np.asarray(sigma_ice)
    if sigma.ndim != 3 or sigma_ice.shape != sigma.shape:
        raise ValueError(f"the extinction and the ice's are one (x, y, z) "
                         f"shape; got {sigma.shape} and {sigma_ice.shape}")
    return share_of_sums(*block_sums(
        lambda i0, i1: (sigma[i0:i1], sigma_ice[i0:i1]), sigma.shape, per))


def _fill(q: np.ndarray, full: np.ndarray) -> np.ndarray:
    out = q.copy()
    todo = ~full
    value = np.where(full, q, 0).astype(np.uint16)
    have = full.astype(np.uint8)
    for wrap in (False, True):
        if wrap:
            def pad(a):
                return np.pad(np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="wrap"),
                              ((0, 0), (0, 0), (1, 1)))
        else:
            def pad(a):
                return np.pad(a, 1)
        v, h = pad(value), pad(have)
        for ring in _RINGS:
            s = np.zeros(q.shape, np.uint16)
            n = np.zeros(q.shape, np.uint8)
            for o in ring:
                at = tuple(slice(1 + d, 1 + d + m) for d, m in zip(o, q.shape))
                s += v[at]
                n += h[at]
            take = todo & (n > 0)
            out[take] = (s[take] + n[take] // 2) // n[take]
            todo &= ~take
    return out


def shares_texels(ice: Optional[np.ndarray], rain: Optional[np.ndarray],
                  field_shape) -> Optional[np.ndarray]:
    """What the GPU holds of the two shares: None without either, the ice's
    texels without rain, and with it both side by side, (x, y, z, 2). The rain's
    is cut where rounding took the two past the whole."""
    if rain is None:
        return None if ice is None else texels(ice, field_shape)
    rain = texels(rain, field_shape)
    ice = np.zeros_like(rain) if ice is None else texels(ice, field_shape)
    if ice.shape != rain.shape:
        raise ValueError(f"the ice's share is {ice.shape} and the rain's "
                         f"{rain.shape}")
    return np.stack([ice, np.minimum(rain, QUANT - ice)], axis=-1)


def upload_shares(device, texel: np.ndarray, on_slab=None):
    """shares_texels' array as the texture the shaders read (uniforms.wgsl
    kind_shares); `on_slab` is shown each part as it goes."""
    import wgpu                                        # local: GPU only on use
    nx, ny, nz = texel.shape[:3]
    channels = texel.shape[3] if texel.ndim == 4 else 1
    texture = device.create_texture(
        size=(nz, ny, nx), dimension="3d",
        format="rg8unorm" if channels == 2 else "r8unorm",
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    step = max(1, (1 << 24) // max(1, ny * nz * channels))
    for i0 in range(0, nx, step):
        slab = np.ascontiguousarray(texel[i0:i0 + step])
        if on_slab is not None:
            on_slab(slab)
        device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, i0)}, slab,
            {"bytes_per_row": nz * channels, "rows_per_image": ny},
            (nz, ny, slab.shape[0]))
    return texture


def texels(share: np.ndarray, field_shape) -> np.ndarray:
    """A share as the GPU holds it, for a field of `field_shape`: uint8,
    one value per block (coarse_shape) or, for comparison, one per voxel.

    A uint8 array is taken as it is (ice_share's own, or a demo's file); a
    float one is a share in [0, 1], rounded to the nearest of 255 steps.
    """
    a = np.asarray(share)
    field_shape = tuple(int(n) for n in field_shape)
    if a.shape not in (field_shape, coarse_shape(field_shape)):
        raise ValueError(
            f"an ice share for a {field_shape} field is "
            f"{coarse_shape(field_shape)} (one value per "
            f"{VOXELS_PER_VALUE}^3 voxels) or {field_shape}; got {a.shape}")
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"an ice share is uint8 or a float in [0, 1]; got "
                         f"{a.dtype}")
    out = np.empty(a.shape, np.uint8)
    # A slab at a time: a float copy of a whole per-voxel share is 8 GB on
    # utah-convection.
    step = max(1, _SLAB_VOXELS // max(1, a.shape[1] * a.shape[2]))
    for i0 in range(0, a.shape[0], step):
        part = a[i0:i0 + step].astype(np.float32)
        if not (np.all(np.isfinite(part)) and part.min() >= 0
                and part.max() <= 1):
            raise ValueError("an ice share lies in [0, 1]")
        out[i0:i0 + step] = np.rint(part * np.float32(QUANT))
    return out
