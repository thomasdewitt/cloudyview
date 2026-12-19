"""Draw demos of uneven levels with their levels' heights and without.

    uv run python benchmarking/2026-12-18-draft-demos/level_stills.py \
        --set DIR --out DIR [--only id ...]

Each picture is the demo's own still (its camera, sun and look) from the
set's files, by glimpse, once as volume.z_levels puts the levels and once on
even levels, as an app draws a demo whose meta.json has no heights.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

import prebake_demos as bake                                   # noqa: E402
from cloudyview import levels                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("--set", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in bake.DEMOS:
        folder = args.set / spec["id"]
        meta = json.loads((folder / "meta.json").read_text())
        z = meta["volume"].get("z_levels")
        if (args.only and spec["id"] not in args.only) or not levels.uneven(z):
            continue
        level, still = bake.baked_level(spec, folder), meta["still"]
        w, h = still["size"]
        pair = [np.asarray(bake.march(
            spec, subject, position=still["camera"]["position"],
            azimuth=still["camera"]["azimuth"],
            elevation=still["camera"]["elevation"],
            fov=still["camera"]["fov"],
            size=(args.width, round(args.width * h / w)), accumulate=32,
            look=still["look"]))
            for subject in (dataclasses.replace(level, z=None), level)]
        pair = [p if p.dtype == np.uint8 else np.uint8(
            np.clip(p, 0, 1) * 255 + 0.5) for p in pair]
        moved = np.abs(pair[0].astype(int) - pair[1]).max(-1)
        print(f"{spec['id']}: mean change {moved.mean():.1f} of 255, "
              f"{100 * (moved > 10).mean():.0f} % of pixels by more than 10")
        Image.fromarray(np.concatenate(pair, 1)).save(
            args.out / f"{spec['id']}.png")


if __name__ == "__main__":
    main()
