#!/usr/bin/env python
"""A forward Monte Carlo tally as the offline light cache soar reads.

    uv run python benchmarking/2026-11-28-full-monte-carlo/offline_cache.py \\
        --demo congestus --fluence DIR [--tally congestus-periodic] \\
        [--out web/soar/demos/congestus]

THE A/B BRANCH (ab-fitted-lighting). Reads tools/behold_fluence.py's tally
of a demo field (branch behold-majorants) and writes, beside the demo's
volume, light_mc.bin and light_mc.json: two half-precision numbers per cell
of 4 voxels, stored like the volume (x slowest, z fastest),

    0  the sun's scalar flux without its direct beam: the tally's total
       less the beam's mean over the cell. The march adds the beam itself
       from its own cache, which is finer.
    1  the sky's scalar flux,

both in units of the sun's irradiance on a plane facing it (the sky's at
the sun's luminance). The tally is for the sun the demo opens with, with
no sea; --tally names it where its files are not named for the demo (a
field tallied both open-sided and wrapped). light_mc.json says which it
was.
"""

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--fluence", type=Path, required=True)
    ap.add_argument("--tally", default=None,
                    help="the tally's name in --fluence, if not the demo's")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or REPO / "web/soar/demos" / args.demo
    F, demo = args.fluence, args.tally or args.demo
    meta = json.loads((F / f"{demo}_meta.json").read_text())
    volume = json.loads((out / "meta.json").read_text())
    shape = volume["volume"]["shape_xyz"]
    total = np.load(F / f"{demo}_flux_bands.npy").sum(axis=0,
                                                       dtype=np.float64)
    beam = np.load(F / f"{demo}_band0_beam.npy").astype(np.float64)
    sky = np.load(F / f"{demo}_sky_flux.npy").astype(np.float64)
    cells = total.shape[::-1]                                   # (x, y, z)
    if tuple(-(-n // 4) for n in shape) != cells:
        raise SystemExit(f"the tally's cells {cells} are not the demo's "
                         f"{shape} voxels in fours")
    want = (volume["sun"]["azimuth"], volume["sun"]["elevation"])
    if tuple(meta["sun_azimuth_elevation"]) != want:
        raise SystemExit(f"the tally's sun {meta['sun_azimuth_elevation']} "
                         f"is not the demo's {want}")
    light = np.stack([np.maximum(total - beam, 0.0), np.maximum(sky, 0.0)],
                     axis=-1)                                   # (z, y, x, 2)
    half = np.ascontiguousarray(light.transpose(2, 1, 0, 3)
                                .astype(np.float16))
    (out / "light_mc.bin").write_bytes(half.tobytes())
    info = {
        "file": "light_mc.bin", "format": "rg16float",
        "cells_xyz": list(cells), "cell_voxels": 4,
        # A position's fraction of the box times this is its coordinate in
        # the texture: the last cell of an axis may overhang the box.
        "scale_xyz": [n / (c * 4) for n, c in zip(shape, cells)],
        "sun": volume["sun"], "periodic": bool(meta.get("periodic", False)),
        "sea": False, "tally": demo, "tally_commit": meta.get("commit"),
    }
    (out / "light_mc.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {out / 'light_mc.bin'} from {demo} (periodic "
          f"{info['periodic']}): {cells}, {half.nbytes / 1e6:.0f} MB; "
          f"diffuse sun flux up to {light[..., 0].max():.2f}, "
          f"sky up to {light[..., 1].max():.2f}")


if __name__ == "__main__":
    main()
