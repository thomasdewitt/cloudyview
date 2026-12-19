#!/usr/bin/env python
"""colour.py's pictures as tables: R/G and B/G, as displayed, of sunlit thick
cloud, shaded cloud, thin cloud, the clear sky and the sea.

    python benchmarking/2026-12-18-glimpse-colour/colour_tables.py \\
        DIR/*.npz [--far 30] [--linear] [--by-file]

Each picture goes through the app's tone map and gamma at the exposure the
app's automatic one gives that picture. A class's colour is the ratio of its
channels' mean displayed values, over the pixels of every view of a file;
with several files, the median over them. --linear takes the light itself in
place of the displayed values. A white cloud is 1, 1.

Classes, by the cloud along the pixel's ray (its depth, and its depth toward
the sun weighted by what is seen): sunlit thick, deeper than 5 and less than 3
toward the sun; shaded, deeper than 5 and more than 15; thin, 0.3 to 2. Cloud
farther than --far km is left out. Sky, by its elevation; sea, by the angle
below the horizon; both with no cloud before them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cloudyview import image                                       # noqa: E402

LUM = np.asarray(image.LUMINANCE)
CLASSES = ("sunlit thick", "shaded", "thin", "sky 0-5", "sky 5-15",
           "sky 15-40", "sky 40-90", "sea 0-5", "sea 5-30", "sea 30-90")


def exposure(a):
    """The app's automatic exposure for the linear picture `a`."""
    y = np.sort((a @ LUM).ravel())
    top = y[int(image.AUTO_HIGHLIGHT_RANK * y.size):].mean()
    full = image.AUTO_HIGHLIGHT_FRACTION * image.DEFAULT_WHITE_POINT / top
    lo, hi = image.AUTO_LIMITS
    return hi if full >= hi else max(lo, hi * (full / hi)
                                     ** image.AUTO_RESPONSE)


def masks(z, view, far_m):
    through, toward, distance = np.moveaxis(z[f"{view}|depths"], -1, 0)
    depth = -np.log(np.maximum(through, 1e-9))
    el = np.degrees(np.arcsin(np.clip(z[f"{view}|dir_z"], -1, 1)))
    near = distance < far_m
    clear = depth < 0.005
    out = {"sunlit thick": near & (depth > 5) & (toward < 3),
           "shaded": near & (depth > 5) & (toward > 15),
           "thin": near & (depth > 0.3) & (depth < 2)}
    for name in CLASSES[3:]:
        kind, span = name.split()
        lo, hi = (float(v) for v in span.split("-"))
        e = el if kind == "sky" else -el
        out[name] = clear & (e > lo) & (e <= hi)
    return out


def colours(path, far_m, linear):
    """{renderer: {class: (R/G, B/G, luminance, pixels)}} of one file."""
    z = np.load(path)
    views = sorted({k.split("|")[0] for k in z.files})
    kinds = [k.split("|")[1] for k in z.files
             if k.startswith(views[0] + "|")
             and k.split("|")[1] not in ("depths", "dir_z")]
    sums = {k: {c: np.zeros(4) for c in CLASSES} for k in kinds}
    for v in views:
        m = masks(z, v, far_m)
        e = exposure(z[f"{v}|glimpse"])
        for k in kinds:
            a = z[f"{v}|{k}"].astype(np.float64)
            # A variant of glimpse keeps glimpse's exposure.
            own = exposure(a) if k in ("witness", "tracer") else e
            shown = a if linear else image.tone_map(a, own)
            for c, mask in m.items():
                sums[k][c] += (*shown[mask].sum(0), mask.sum())
    return {k: {c: (s[0] / s[1], s[2] / s[1], s[:3] @ LUM / s[3], s[3])
                if s[3] > 200 else (np.nan,) * 3 + (s[3],)
                for c, s in per.items()} for k, per in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--far", type=float, default=30.0)
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--by-file", action="store_true")
    args = ap.parse_args()
    all_ = {f.stem: colours(f, args.far * 1e3, args.linear)
            for f in args.files}
    kinds = list(next(iter(all_.values())))

    def table(title, files):
        print(f"\n{title}: R/G B/G (luminance)")
        print(f"{'':14s}" + "".join(f"{k:>19s}" for k in kinds))
        for c in CLASSES:
            row = []
            for k in kinds:
                v = np.array([all_[f][k][c][:3] for f in files])
                v = v[np.isfinite(v[:, 0])]
                row.append(f"{'-':>19s}" if not len(v) else
                           "   {:.3f} {:.3f} {:.2f}".format(
                               *np.median(v, axis=0)))
            print(f"{c:14s}" + "".join(row))
    if args.by_file:
        for f in all_:
            table(f, [f])
    table(f"median over {len(all_)} files", list(all_))
    print("\nfarthest from witness's and mean distance from it, over the "
          "files (R/G and B/G together)")
    for c in CLASSES[:3]:
        row = []
        for k in kinds:
            off = np.array([np.abs(np.subtract(all_[f][k][c][:2],
                                               all_[f]["witness"][c][:2]))
                            for f in all_]).ravel()
            off = off[np.isfinite(off)]
            row.append(f"{'-':>19s}" if not len(off) else
                       f"      {off.max():.3f} {off.mean():.3f} ")
        print(f"{c:14s}" + "".join(row))


if __name__ == "__main__":
    main()
