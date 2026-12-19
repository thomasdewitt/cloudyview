#!/usr/bin/env python
"""low_sun.py's pictures as numbers, and a sheet of them.

    python benchmarking/2026-12-18-witness-low-sun/tables.py DIR/*.npz \\
        [--sheet OUT.png]

For each picture: the exposure that would put its highlights in place (at 0.9
of the white point), the one the app's automatic exposure takes (it answers
half way, in stops, and never passes 4), and one that goes on past 4 in a dark
scene: 4 times (wanted / DARK) where more than DARK is wanted. By day witness's
pictures want 10 to 110 (45 views of congestus, dycoms and stratified at 20,
45 and 70 deg), so that rule leaves them as they are. Beside each, the mean of
the displayed picture, 0 to 1.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cloudyview import image                                       # noqa: E402
from cloudyview.radiance import RadianceImage                      # noqa: E402

LUM = np.asarray(image.LUMINANCE)
DARK = 100.0
COLUMNS = (("glimpse", 0.5, "app", "glimpse, 0.5 deg"),
           ("witness-flat", 0.5, "app", "witness now, 0.5 deg"),
           ("witness-round", 0.5, "app", "round air"),
           ("witness-flat", 0.5, "dark", "exposure past 4"),
           ("witness-round", 0.5, "dark", "round air and exposure past 4"),
           ("witness-flat", 3.0, "app", "witness now, 3 deg"),
           ("witness-round", 3.0, "dark", "both, 3 deg"))


def relative(a):
    return image.relative_radiance(RadianceImage(radiance=a))


def exposures(rel):
    """(wanted, the app's, the one that goes on past 4)."""
    y = np.sort((rel @ LUM).ravel())
    top = y[int(image.AUTO_HIGHLIGHT_RANK * y.size):].mean()
    full = image.AUTO_HIGHLIGHT_FRACTION * image.DEFAULT_WHITE_POINT / top
    lo, hi = image.AUTO_LIMITS
    app = hi if full >= hi else max(
        lo, hi * (full / hi) ** image.AUTO_RESPONSE)
    return full, app, app * max(1.0, full / DARK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--sheet", type=Path, default=None)
    args = ap.parse_args()
    rows = []
    for f in args.files:
        z = np.load(f)
        print(f"\n{f.stem}: mean light of the picture (a sunlit white wall is "
              "1), exposure wanted / the app's / going on past 4, displayed "
              "mean at the app's / at that")
        for k in z.files:
            if k == "sun_irradiance":
                continue
            kind, e = k.split("_")
            if kind == "glimpse":
                shown = image.tone_map(z[k], 4.0)
                print(f"  {kind:13s} {e:>4s}  displayed mean at 4: "
                      f"{shown.mean():.3f}")
                continue
            rel = relative(z[k])
            full, app, dark = exposures(rel)
            c = rel.reshape(-1, 3).mean(axis=0)
            print(f"  {kind:13s} {e:>4s}  {rel.reshape(-1, 3).mean(0) @ LUM:9.2e}"
                  f" (r/b {c[0] / c[2]:5.1f})  {full:9.1f} {app:5.2f} "
                  f"{dark:8.1f}   {image.tone_map(rel, app).mean():.3f} "
                  f"{image.tone_map(rel, dark).mean():.3f}")
        for e in ("0.5", "3"):
            for air in ("flat", "round"):
                if f"witness-{air}_{e}" not in z.files:
                    continue
                w, t = z[f"witness-{air}_{e}"], z[f"{air}_{e}"]
                # The sun's own few pixels apart: one tells of the disc.
                rest = (t @ LUM < np.quantile(t @ LUM, 0.995)) & (
                    w @ LUM < np.quantile(w @ LUM, 0.995))
                print(f"  witness over the tracer, {air} air, {e} deg, per "
                      f"channel: {np.round(w[rest].sum(0) / t[rest].sum(0), 3)}"
                      f"; brightest pixel {relative(w).max():.3g} and "
                      f"{relative(t).max():.3g}")
        tiles = []
        for kind, e, how, _ in COLUMNS:
            a = z[f"{kind}_{e:g}"]
            if kind == "glimpse":
                tiles.append(image.tone_map(a, 4.0))
                continue
            rel = relative(a)
            _, app, dark = exposures(rel)
            tiles.append(image.tone_map(rel, app if how == "app" else dark))
        rows.append(np.concatenate(tiles, axis=1))
    if args.sheet:
        from PIL import Image, ImageDraw
        im = Image.fromarray((np.concatenate(rows) * 255 + 0.5)
                             .astype(np.uint8))
        d = ImageDraw.Draw(im)
        w = rows[0].shape[1] // len(COLUMNS)
        for i, (*_, title) in enumerate(COLUMNS):
            d.text((i * w + 6, 4), title, fill=(255, 255, 0))
        im.save(args.sheet)


if __name__ == "__main__":
    main()
