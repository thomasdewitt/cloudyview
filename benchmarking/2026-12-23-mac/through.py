"""Scores through.mjs's pictures of how much light gets through: each march's
against the fine one's, all as shares of 1.

    python benchmarking/2026-12-23-mac/through.py DIR [PICTURE.png]

  mean     the mean difference over the pixels with any cloud: + is thinner
  rms      the size of the difference a pixel, with what the frames' own noise
           makes of it (`again`, the fine march on other frames) taken out
  wide     the same after averaging 8 x 8 pixels: what is left of it where bright
           and dark no longer cancel within a cloud's width
  cover    the change in the share of pixels that let less than half through

The picture: for each view the fine march's, then Low's error before and now,
red thinner and blue more opaque, full colour at .2.
"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
h, w = json.loads((d / "size.json").read_text())
load = lambda stem, name: np.fromfile(d / f"{stem}-{name}.f32", "f4").reshape(h, w).astype("f8")
wide = lambda a: a[:h // 8 * 8, :w // 8 * 8].reshape(h // 8, 8, w // 8, 8).mean((1, 3))
rms = lambda a: float(np.sqrt((a ** 2).mean()))
rows = []
print(f"{'':24}{'march':12}{'mean':>9}{'rms':>8}{'wide':>8}{'cover':>9}")
for f in sorted(d.glob("*-ref.f32")):
    stem = f.name[:-len("-ref.f32")]
    ref, again = load(stem, "ref"), load(stem, "again")
    fine = (ref + again) / 2
    cloudy = fine < 0.995
    noise, noise_wide = rms((again - ref)[cloudy]), rms(wide(again - ref))
    maps = {}
    for name in ("low-was", "low", "minimal-was", "minimal"):
        e = maps[name] = load(stem, name) - fine
        # `ref` and `again` differ by both their noises, `e` by one and a half.
        left = lambda x, n: np.sqrt(max(x ** 2 - 0.75 * n ** 2, 0.0))
        print(f"{stem:24}{name:12}{e[cloudy].mean():+9.4f}{left(rms(e[cloudy]), noise):8.4f}"
              f"{left(rms(wide(e)), noise_wide):8.4f}{((fine + e) < .5).mean() - (fine < .5).mean():+9.4f}")
    colour = lambda e: np.stack([np.clip(1 + np.minimum(e, 0) / .2, 0, 1),
                                 np.clip(1 - np.abs(e) / .2, 0, 1),
                                 np.clip(1 - np.maximum(e, 0) / .2, 0, 1)], -1)
    rows.append(np.concatenate([np.repeat(fine[..., None], 3, -1), colour(maps["low-was"]),
                                colour(maps["low"])], 1))
if len(sys.argv) > 2:
    from PIL import Image
    Image.fromarray((np.concatenate(rows) * 255).astype("u1")).save(sys.argv[2])
