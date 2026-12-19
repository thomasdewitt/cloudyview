#!/usr/bin/env python
"""colour.py's pictures side by side, as the app shows them.

    python benchmarking/2026-12-18-glimpse-colour/colour_sheet.py OUT.png \\
        FILE.npz:VIEW ... --kinds glimpse half horizon witness

glimpse's trials take glimpse's own exposure.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from colour_tables import exposure, image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--kinds", nargs="+", required=True)
    args = ap.parse_args()
    rows = []
    for cell in args.cells:
        path, view = cell.rsplit(":", 1)
        z = np.load(path)
        own = exposure(z[f"{view}|glimpse"])
        rows.append(np.concatenate([
            image.tone_map(a, exposure(a) if k in ("witness", "tracer")
                           else own)
            for k in args.kinds for a in (z[f"{view}|{k}"],)], axis=1))
    wide = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, wide - r.shape[1]), (0, 0)))
            for r in rows]
    im = Image.fromarray((np.concatenate(rows) * 255 + 0.5).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for i, k in enumerate(args.kinds):
        draw.text((i * wide // len(args.kinds) + 6, 4), k, fill=(255, 255, 0))
    im.save(args.out)


if __name__ == "__main__":
    main()
