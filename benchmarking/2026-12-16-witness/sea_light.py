#!/usr/bin/env python
"""What the sea adds, and what witness's black-floored bake leaves out of it.

    uv run --extra dev python benchmarking/2026-12-16-witness/sea_light.py \\
        --demo dycoms --sea DIR --black DIR [--black-tracer DIR]

DIR are score_air.py directories of the same demo and views: --sea scored
with --wind (the sea in the tracer and in witness's march), --black without
(a black floor in both); --black-tracer holds the black run's tracer
pictures, and its tracer_scatter.json, when they are not in --black. Each
tracer needs its tracer_scatter.json (tracer_scatter.py), whose scatter
over seeds is the tracer's noise.

Per view and kind of pixel (score_air.KINDS, from the march's depth in
--sea, and "cloud looking up", the cloud's pixels whose rays go up, which
see its base), per channel:

  - the tracer with the sea over the tracer with the black floor: the light
    the sea adds, which for the cloud is what witness's bake leaves out;
  - witness with the sea over the tracer with it, and witness over the
    tracer with the black floor in both, as score_air.py scores them.

Each ratio of sums is given with its noise from the two tracers' scatter
over seeds (added in quadrature).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_air as sa                                         # noqa: E402
from cloudyview.soar.uniforms import camera_basis              # noqa: E402

GRID = "g1000"


def masks_of(view, depth, shade):
    _, masks = sa.kinds(view, depth, shade)
    up = sa.ray_dirs(view)[..., 2] > 0
    masks["cloud looking up"] = masks["cloud"] & up
    return masks


def noise(scatter: dict, view: str, kind: str) -> np.ndarray:
    """The tracer's relative noise in a kind's sum, per channel: its scatter
    over seeds; the cloud's for the cloud looking up."""
    entry = scatter[view].get(kind) or scatter[view].get("cloud")
    return np.asarray(entry["seeds_rel_rgb"], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--sea", type=Path, required=True)
    ap.add_argument("--black", type=Path, required=True)
    ap.add_argument("--black-tracer", type=Path, default=None)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    args = ap.parse_args()
    black_tracer = args.black_tracer or args.black
    numbers = json.loads((args.sea / "numbers.json").read_text())
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    periodic = numbers["periodic"]
    scatter_sea = json.loads((args.sea / "tracer_scatter.json").read_text())
    black_scatter = args.black / "tracer_scatter.json"
    if not black_scatter.exists():
        black_scatter = black_tracer / "tracer_scatter.json"
    scatter_black = json.loads(black_scatter.read_text())
    out = {"demo": args.demo, "wind": numbers["wind"], "views": {}}
    for name in numbers["views"]:
        view = sa.view_of(name, spec, sigma, bmin, bmax,
                          numbers["views"][name]["size"][0])
        d = sa.ray_dirs(view).reshape(-1, 3)
        cam = np.asarray(view.camera_position, np.float64)
        down = d[:, 2] < 0
        hit = cam[None] + (-cam[2] / np.where(down, d[:, 2], -1.0))[:, None] \
            * d
        shade = np.full(len(d), np.nan)
        toward = camera_basis(view.sun_azimuth, view.sun_elevation)[0]
        shade[down] = sa.sun_depth(sigma, bmin, bmax, periodic, hit[down],
                                   np.asarray(toward, np.float64))
        shade = shade.reshape(view.output_size[1], view.output_size[0])
        depth = np.load(args.sea / f"depth_{name}.npy")
        masks = masks_of(view, depth, shade)
        t_sea = np.load(args.sea / f"tracer_{name}.npz")["mean"]
        t_black = np.load(black_tracer / f"tracer_{name}.npz")["mean"]
        # The bake's run: tiled, or the open field's one margin.
        found = sorted(args.sea.glob(f"witness_{name}_*_{GRID}.npy"))
        if len(found) != 1:
            raise SystemExit(f"{args.sea}: not one witness_{name}_*_{GRID}"
                             f".npy but {len(found)}")
        tag = found[0].stem[len(f"witness_{name}_"):]
        w_sea = np.load(args.sea / f"witness_{name}_{tag}.npy")
        w_black = np.load(args.black / f"witness_{name}_{tag}.npy")
        rows = {}
        print(f"{args.demo} {name} (witness {tag}):")
        for kind, m in masks.items():
            if m.sum() <= 50:
                continue
            s_sea, s_black = t_sea[m].sum(axis=0), t_black[m].sum(axis=0)
            n_sea = noise(scatter_sea, name, kind)
            n_black = noise(scatter_black, name, kind)
            both = np.sqrt(n_sea ** 2 + n_black ** 2)
            rows[kind] = {
                "share": float(m.mean()),
                "tracer_sea_over_black": (s_sea / s_black).tolist(),
                "noise": both.tolist(),
                "witness_over_tracer_sea": (w_sea[m].sum(axis=0)
                                            / s_sea).tolist(),
                "witness_over_tracer_black": (w_black[m].sum(axis=0)
                                              / s_black).tolist(),
                "tracer_noise_sea": n_sea.tolist()}
            r = rows[kind]
            print(f"  {kind:17s} {m.mean():6.1%}: tracer sea/black rgb "
                  + " ".join(f"{v:.4f}" for v in r["tracer_sea_over_black"])
                  + " (+- " + " ".join(f"{v:.4f}" for v in both)
                  + "); witness/tracer, sea rgb "
                  + " ".join(f"{v:.4f}" for v in r["witness_over_tracer_sea"])
                  + ", black rgb "
                  + " ".join(f"{v:.4f}"
                             for v in r["witness_over_tracer_black"]),
                  flush=True)
        out["views"][name] = rows
    (args.sea / "sea_light.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
