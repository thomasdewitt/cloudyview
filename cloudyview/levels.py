"""Uneven vertical levels, put onto even ones.

Model levels are usually closer together near the ground than aloft, and a 3D
texture has only evenly spaced cells. Stored as they come, the levels are
drawn at the wrong heights: hundreds of metres off in a typical large-eddy
simulation.

Each level here is a layer between the midpoints to its neighbours, and each
new cell holds the average of the layers it covers, weighted by how much of it
each one fills. A column's optical depth is therefore the same before and
after, to rounding.
"""

import math

import numpy as np

# Spacings that agree this closely are taken as even.
EVEN_TOLERANCE = 1e-3


def layer_edges(z, bottom: float, top: float) -> np.ndarray:
    """The edges of the layers around ascending level heights `z`."""
    z = np.asarray(z, np.float64)
    edges = np.concatenate([[bottom], 0.5 * (z[1:] + z[:-1]), [top]])
    if np.any(np.diff(edges) <= 0):
        raise ValueError("the levels must ascend, inside the box they are in")
    return edges


def even_weights(edges):
    """The (new, old) matrix that takes values on the layers between `edges`
    to even cells as fine as the thinnest layer; None if they are even."""
    edges = np.asarray(edges, np.float64)
    thickness = np.diff(edges)
    if np.ptp(thickness) <= EVEN_TOLERANCE * thickness.mean():
        return None
    height = edges[-1] - edges[0]
    n = math.ceil(height / thickness.min() - 1e-9)
    new = edges[0] + height * np.arange(n + 1) / n
    overlap = (np.minimum(new[1:, None], edges[None, 1:])
               - np.maximum(new[:-1, None], edges[None, :-1]))
    return np.maximum(overlap, 0.0) * (n / height)


def to_even(values, weights) -> np.ndarray:
    """`values` (nx, ny, old) on the new cells, one x slab at a time."""
    if weights is None:
        return values
    weights = weights.T.astype(np.float32)
    out = np.empty(values.shape[:2] + (weights.shape[1],), np.float32)
    for i in range(values.shape[0]):
        np.matmul(np.asarray(values[i], np.float32), weights, out=out[i])
    return out
