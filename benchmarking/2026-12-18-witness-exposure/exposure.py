#!/usr/bin/env python
"""What witness's daylight pictures look like at the exposure the automatic
one gives them (never above 4), and at the one that would put their
highlights where its rule aims.

    python benchmarking/2026-12-18-glimpse-colour/colour.py --demo DEMO \\
        --elevation OWN_SUN --out DIR          (the renders, per demo)
    python benchmarking/2026-12-18-witness-exposure/exposure.py \\
        DIR/*.npz [--view opening] [--sheet OUT.png]

The rule (image.auto_exposure, the app's): the mean luminance of the
brightest 1 % of the pixels, put at 0.9 of the white point of 15. Above 4 it
gives 4; below, it goes half way there, in stops. "Wanted" is all the way
there with no limit. "As glimpse" is the exposure at which witness's sunlit
thick cloud has the displayed luminance of glimpse's.

Per picture: the exposure; the displayed luminance (0 to 1) of the picture,
of sunlit thick, shaded and thin cloud and of the clear sky above 5 deg
(colour_tables.py's classes); the sky's B/G; the share of pixels shown above
0.95; and the spread (5th to 95th percentile) over the cloud deeper than 5.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-18-glimpse-colour"))
from colour_tables import LUM, exposure, image, masks              # noqa: E402

CLOUD = ("sunlit thick", "shaded", "thin")
SKY = ("sky 5-15", "sky 15-40", "sky 40-90")


def wanted(a):
    y = np.sort((a @ LUM).ravel())
    top = y[int(image.AUTO_HIGHLIGHT_RANK * y.size):].mean()
    return image.AUTO_HIGHLIGHT_FRACTION * image.DEFAULT_WHITE_POINT / top


def matching(a, mask, luminance):
    """The exposure at which `a` over `mask` is shown at `luminance`."""
    lo, hi = -4.0, 10.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        low = (image.tone_map(a[mask], 2.0 ** mid) @ LUM).mean() < luminance
        lo, hi = (mid, hi) if low else (lo, mid)
    return 2.0 ** (0.5 * (lo + hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--view", nargs="+", default=["opening"])
    ap.add_argument("--sheet", type=Path)
    args = ap.parse_args()
    rows = []
    for path in args.files:
        z = np.load(path)
        for view in args.view:
            m = masks(z, view, 30e3)
            sky = np.any([m[c] for c in SKY], axis=0)
            thick = m["sunlit thick"] | m["shaded"]
            g, w, t = (z[f"{view}|{k}"].astype(np.float64)
                       for k in ("glimpse", "witness", "tracer"))
            tiles = [("glimpse", g, exposure(g)),
                     ("witness now", w, exposure(w)),
                     ("tracer now", t, exposure(t))]
            lit = m["sunlit thick"]
            if lit.sum() > 200:
                shown = (image.tone_map(g[lit], exposure(g)) @ LUM).mean()
                tiles.append(("witness as glimpse", w,
                              matching(w, lit, shown)))
            else:
                tiles.append(("witness as glimpse", w, None))
            tiles += [("witness wanted", w, wanted(w)),
                      ("tracer wanted", t, wanted(t))]
            print(f"\n{path.stem} {view}; glimpse would want "
                  f"{wanted(g):.1f}\n{'':20s}exposure  all   sunlit shaded "
                  "thin   sky    sky B/G  >0.95  spread")
            row = []
            for name, a, e in tiles:
                if e is None:
                    row.append(np.zeros_like(a))
                    print(f"{name:20s}no sunlit thick cloud")
                    continue
                p = image.tone_map(a, e)
                y = p @ LUM
                mean = [y[m[c]].mean() if m[c].sum() > 200 else np.nan
                        for c in CLOUD]
                s = p[sky].mean(0) if sky.sum() > 200 else np.full(3, np.nan)
                lo, hi = (np.percentile(y[thick], (5, 95))
                          if thick.sum() > 200 else (np.nan, np.nan))
                print(f"{name:20s}{e:7.1f}   {y.mean():.2f}   "
                      + "   ".join(f"{v:.2f}" for v in (*mean, s @ LUM))
                      + f"   {s[2] / s[1]:.2f}     {np.mean(y > 0.95):.2f}"
                      f"   {hi - lo:.2f}")
                row.append(p)
            rows.append(np.concatenate(row, axis=1))
    if args.sheet:
        im = Image.fromarray((np.concatenate(rows) * 255 + 0.5)
                             .astype(np.uint8))
        draw = ImageDraw.Draw(im)
        for i, (name, *_) in enumerate(tiles):
            draw.text((i * im.width // len(tiles) + 6, 4), name,
                      fill=(255, 255, 0))
        im.save(args.sheet)


if __name__ == "__main__":
    main()
