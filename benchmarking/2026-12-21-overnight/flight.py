"""How far flight.mjs's frames are from the picture they stand for.

    uv run python benchmarking/2026-12-21-overnight/flight.py DIR [DIR ...]
        [--rows Y0 Y1] [--sheet OUT.png --cut X Y W H [--zoom N]]

For the last frame of each flight, in 8-bit levels of luma, against the same
view held at High:
  rms     of the whole difference
  mean    of the difference
  detail  how much of the held picture's fine detail (it less its 5 x 5 mean)
          the frame has: 1 all of it, less where it is soft or out of place
  grain   rms of what fine detail the frame has besides: noise, and detail out
          of place
  seen    the grain as an eye a little back sees it: blurred by a Gaussian of
          a pixel's width first
  change  rms of the fine part of what changed since the frame before
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from stop import LUMA, fine


def measures(frames, ref):
    y, r = (frames @ LUMA).astype(np.float64), (ref @ LUMA).astype(np.float64)
    f, d = y[-1], fine(r)
    g = fine(f)
    detail = (g * d).sum() / (d * d).sum()
    return dict(rms=np.sqrt(((f - r) ** 2).mean()), mean=(f - r).mean(), detail=detail,
                grain=np.sqrt(((g - detail * d) ** 2).mean()),
                seen=np.sqrt((gaussian_filter(g - detail * d, 1.0) ** 2).mean()),
                change=np.sqrt((fine(f - y[-2]) ** 2).mean()) if len(y) > 1 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--rows", type=int, nargs=2)
    ap.add_argument("--sheet")
    ap.add_argument("--cut", type=int, nargs=4)
    ap.add_argument("--zoom", type=int, default=1)
    a = ap.parse_args()
    strips = []
    for d in a.dirs:
        meta = json.loads((d / "meta.json").read_text())
        w, h = meta["crop"][2:]
        ref = np.fromfile(d / "ref.u8", np.uint8).reshape(h, w, 4)[..., :3]
        print(f"{d}: {meta['demo']} {meta['kind']} at {meta['speed']:g} m/s, "
              f"yaw {meta['yaw']:g}, {meta['fps']} fps")
        print(f"{'':14}{'tier':8} scale    rms   mean detail  grain  seen change  sets")
        x0, y0, cw, ch = a.cut or (0, 0, w, h)
        cells = []
        for f in meta["flights"]:
            frames = np.fromfile(d / f"{f['name']}.u8", np.uint8).reshape(-1, h, w, 4)[..., :3]
            y = slice(*a.rows) if a.rows else slice(None)
            m = measures(frames[:, y], ref[y])
            print(f"{f['name']:14}{f['tier']:8} {f['scale']:5.3f} {m['rms']:6.2f} {m['mean']:6.2f} "
                  f"{m['detail']:6.2f} {m['grain']:6.2f} {m['seen']:5.2f} {m['change']:6.2f}  {f['sets']}")
            cells.append(frames[-1])
        cells.append(ref)
        strips.append(np.concatenate(
            [np.repeat(np.repeat(c[y0:y0 + ch, x0:x0 + cw], a.zoom, 0), a.zoom, 1)
             for c in cells], 1))
    if a.sheet:
        from PIL import Image
        Image.fromarray(np.concatenate(strips, 0)).save(a.sheet)


if __name__ == "__main__":
    main()
