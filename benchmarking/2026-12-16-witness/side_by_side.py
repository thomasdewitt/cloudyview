#!/usr/bin/env python
"""The tracer and witness side by side, for looking at before the scores.

    uv run --extra dev python benchmarking/2026-12-16-witness/side_by_side.py \\
        --tracer DIR --score DIR --grid 1000 --out FIGURE.png [--title demo]

--tracer holds score_air.py's tracer_VIEW.npz, --score its
witness_VIEW_RUN_gGRID.npy (RUN tiled, or an open field's margin), and
--also, if given, another score_air run's witness to set beside it, under
--also-title (with the sea: one whose light was baked over a black floor).
One row a view (opening, under), each at one exposure: the app's automatic exposure (image.auto_exposure) on the
tracer's picture. score_air renders with a sun of irradiance 1 in each
channel, so both are scaled by the sun's (radiance.SUN_IRRADIANCE) first,
which leaves their colour and their brightness against each other as they
are.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview import image                                       # noqa: E402
from cloudyview.radiance import SUN_IRRADIANCE, RadianceImage      # noqa: E402


def radiance(a):
    return RadianceImage(radiance=(np.asarray(a, np.float64)
                                   * np.asarray(SUN_IRRADIANCE)
                                   ).astype(np.float32))


def witness_file(score, view, grid):
    """score_air's witness picture of `view` in `score`: the one run at
    this air grid."""
    found = [f for f in sorted(score.glob(f"witness_{view}_*_g{grid:.0f}.npy"))]
    if len(found) != 1:
        raise SystemExit(f"{score}: {len(found)} witness pictures of {view} "
                         f"at a {grid:.0f} m grid: {[f.name for f in found]}")
    return found[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tracer", type=Path, required=True)
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--grid", type=float, default=1000.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--view", nargs="*", default=["opening", "under"])
    ap.add_argument("--score-title", default=None)
    ap.add_argument("--also", type=Path, default=None)
    ap.add_argument("--also-title", default="witness, another run")
    args = ap.parse_args()
    cols = 2 if args.also is None else 3
    fig, axes = plt.subplots(len(args.view), cols,
                             figsize=(3.6 * cols, 1.95 * len(args.view)),
                             constrained_layout=True, squeeze=False)
    for row, view in enumerate(args.view):
        z = np.load(args.tracer / f"tracer_{view}.npz")
        tracer = radiance(z["mean"])
        witness = radiance(np.load(witness_file(args.score, view, args.grid)))
        exposure = image.auto_exposure(tracer)
        panels = [(tracer, f"path tracer, {int(z['spp'])} samples"),
                  (witness, args.score_title
                   or f"witness, {args.grid:.0f} m air grid")]
        if args.also is not None:
            panels.append((radiance(np.load(witness_file(
                args.also, view, args.grid))), args.also_title))
        for col, (pic, name) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image.to_image(pic, exposure=exposure))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name} ({view}, exposure {exposure:.2f})", fontsize=7)
    fig.suptitle(f"{args.title}: the same views and exposure", fontsize=8)
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
