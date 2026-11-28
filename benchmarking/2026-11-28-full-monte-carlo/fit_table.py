#!/usr/bin/env python
"""march_fit.py's fitted functions as the table soar's shader reads.

    uv run python benchmarking/2026-11-28-full-monte-carlo/fit_table.py FIT_JSON

Writes cloudyview/soar/shader/fit_table.json: for an n x n grid of optical
depths (march_fit.py's bins: one for below 0.02, 48 even in the logarithm
from 0.02 to 300, one for above), four numbers per cell (i, j):

    0  the sun's scalar flux at depth-to-sun i, depth-straight-down j
    1  the sky's at depth-straight-up i, depth-straight-down j
    2  the sun's at depth-to-sun i, whatever the depth down
    3  the sky's at depth-straight-up i, whatever the depth down

in units of the sun's irradiance on a plane facing it (the sky's at the
sun's luminance). A cell the fitted scene never visited takes the value of
the nearest one it did, and the two-variable tables are then smoothed over
3 x 3 cells, their means being of few cells each at the edges.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cloudyview import phase                                      # noqa: E402


def filled(table):
    """Empty cells (exactly 0) given their nearest visited cell's value."""
    empty = table == 0
    if not empty.any():
        return table
    at = ndimage.distance_transform_edt(empty, return_distances=False,
                                        return_indices=True)
    return table[tuple(at)]


def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    n = len(fit["bins"])
    f2 = ndimage.uniform_filter(filled(np.array(fit["f_sun_2d"]).reshape(n, n)), 3,
                                mode="nearest")
    g2 = ndimage.uniform_filter(filled(np.array(fit["g_sky_2d"]).reshape(n, n)), 3,
                                mode="nearest")
    f1 = filled(np.array(fit["f_sun"]))
    g1 = filled(np.array(fit["g_sky"]))
    table = np.zeros((n, n, 4))
    table[..., 0], table[..., 1] = f2, g2
    table[..., 2], table[..., 3] = f1[:, None], g1[:, None]
    out = {
        "from": f"{fit['demo']}, sun {fit['sun_elevation']} degrees up",
        "n": n, "tau_first": fit["bins"][1], "tau_last": 300.0,
        # The camera ray's extinction, as a share of the field's:
        # 1 - albedo x the liquid phase function's mean cosine.
        "view_scale": 1.0 - 0.9999 * phase.asymmetry(*phase.liquid_phase()),
        "table": [round(float(v), 6) for v in table.ravel()],
    }
    path = REPO / "cloudyview/soar/shader/fit_table.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}: {n} x {n}, sun flux {f2.min():.3g} to {f2.max():.3g}, "
          f"sky {g2.min():.3g} to {g2.max():.3g}, view scale "
          f"{out['view_scale']:.4f}")


if __name__ == "__main__":
    main()
