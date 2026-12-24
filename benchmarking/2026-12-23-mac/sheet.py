"""Crops of looks.sh's frames side by side: sheet.py OUT.png DEMO X Y W H NAME..."""
import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
out, demo, x, y, w, h, *names = sys.argv[1:]
x, y, w, h = map(int, (x, y, w, h))
d = Path("temp/mac-2026-12-23/looks") / demo
W, H = json.loads((d / "meta.json").read_text())["size"]
cells = []
for n in names:
    a = np.fromfile(d / f"{n}.u8", np.uint8).reshape(-1, H, W, 4)[-1, ..., :3]
    c = Image.fromarray(a[y:y + h, x:x + w]).resize((2 * w, 2 * h), Image.NEAREST)
    ImageDraw.Draw(c).text((8, 6), n, fill=(255, 40, 40))
    cells.append(np.asarray(c))
gap = np.full((2 * h, 8, 3), 255, np.uint8)
Image.fromarray(np.concatenate([p for c in cells for p in (c, gap)][:-1], 1)).save(out)
