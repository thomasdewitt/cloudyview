"""What stop.mjs's frames say about a stop: noise, speckles and jumps.

    uv run python benchmarking/2026-12-21-overnight/stop.py DIR [DIR ...] [--sheet OUT.png]

Per frame, over the picture and in 8-bit levels of luma:
  noise   rms of the frame less the reference, both less their 5 x 5 mean:
          the grain and the speckles, whatever is wrong at a larger scale
  peak    the 99.9th percentile of that difference's size
  specks  pixels per 10 000 whose difference is over 12 levels
  change  rms of the frame less the one before it, the same way: what flickers
  mean    the frame's mean less the reference's
`--sheet` lays out a crop of each frame asked for, as it is shown.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

LUMA = np.array([0.2126, 0.7152, 0.0722])


def load(d):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    w, h = meta["crop"][2:]
    frames = np.fromfile(d / "frames.u8", np.uint8).reshape(-1, h, w, 4)[..., :3]
    ref = np.fromfile(d / "ref.u8", np.uint8).reshape(h, w, 4)[..., :3]
    return meta, frames, ref


def fine(x):
    return x - uniform_filter(x, 5, mode="nearest")


def table(meta, frames, ref, rows=None):
    y = (frames @ LUMA).astype(np.float64)
    r = ref @ LUMA
    if rows is not None:
        y, r = y[:, rows[0]:rows[1]], r[rows[0]:rows[1]]
    out = []
    for i, f in enumerate(y):
        d = fine(f - r)
        s = meta["states"][i]
        row = dict(k=s["k"], scale=s["scale"], accum=s["accum"],
                   noise=np.sqrt((d ** 2).mean()),
                   peak=np.percentile(np.abs(d), 99.9),
                   specks=1e4 * (np.abs(d) > 12).mean(),
                   mean=(f - r).mean(),
                   change=np.nan if i == 0 else
                   np.sqrt((fine(f - y[i - 1]) ** 2).mean()))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--sheet")
    ap.add_argument("--rows", type=int, nargs=2)
    ap.add_argument("--at", type=int, nargs="*", default=[0, 1, 2, 4, 8, 16, 32])
    ap.add_argument("--cut", type=int, nargs=4, help="x y w h of the crop shown")
    ap.add_argument("--zoom", type=int, default=1)
    a = ap.parse_args()
    strips = []
    for d in a.dirs:
        meta, frames, ref = load(d)
        print(f"{d}: {meta['demo']} {meta['kind']} {meta['tier']} "
              f"{meta['size']} {meta['fps']} fps {meta['sets']}")
        print("    k scale  n   noise    peak  specks  change    mean")
        for r in table(meta, frames, ref, a.rows):
            if r["k"] <= 12 or r["k"] % 4 == 0:
                print(f"{r['k']:5d} {r['scale']:5.2f} {r['accum']:2d} {r['noise']:7.2f} "
                      f"{r['peak']:7.1f} {r['specks']:7.1f} {r['change']:7.2f} "
                      f"{r['mean']:7.2f}")
        ks = [s["k"] for s in meta["states"]]
        x, y, w, h = a.cut or (0, 0, ref.shape[1], ref.shape[0])
        cells = [frames[ks.index(k)] for k in a.at if k in ks] + [ref]
        cells = [np.repeat(np.repeat(c[y:y + h, x:x + w], a.zoom, 0), a.zoom, 1)
                 for c in cells]
        strips.append(np.concatenate(cells, 1))
    if a.sheet:
        from PIL import Image
        Image.fromarray(np.concatenate(strips, 0)).save(a.sheet)


if __name__ == "__main__":
    main()
