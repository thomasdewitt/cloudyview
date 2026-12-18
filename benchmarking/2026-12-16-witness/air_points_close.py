#!/usr/bin/env python
"""From air_floor_points.py's points: the excess they predict for the floor's
pixels, and the random points sorted by whether their own line ahead is
clear down to the floor. CPU only."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                         # noqa: E402
from cloudyview.soar.lightbake import LUM                      # noqa: E402

lum = np.asarray(LUM, np.float64)
sigma, share, bmin, bmax, periodic, spec, step = sa.load(
    "congestus", Path.home() / "code-and-data/cloudyview/data/demos", even=True)
lo, hi = np.asarray(bmin), np.asarray(bmax)
shape, vox = np.array(sigma.shape), (hi - lo) / np.array(sigma.shape)
bh, hz, hm = 9.518e-05, 1500.0, 8449.369
bm = float(np.array([5.850e-06, 1.157e-05, 2.646e-05]) @ lum)
om = float(np.array([0.97086957, 0.97521739, 0.97956522]) @ lum)


def depth_ahead(p, d):
    n = int(math.ceil(p[2] / -d[2] / (0.5 * vox.min())))
    t = (np.arange(n) + 0.5) / n * p[2] / -d[2]
    q = np.asarray(p) + t[:, None] * d
    i = np.floor((q - lo) / vox).astype(int)
    i[:, :2] %= shape[:2]
    inside = (i[:, 2] >= 0) & (i[:, 2] < shape[2])
    i = np.clip(i, 0, shape - 1)
    return float(np.where(inside, sigma[i[:, 0], i[:, 1], i[:, 2]], 0).sum()
                 * p[2] / -d[2] / n)


def ratio(a, b):
    a, b = np.asarray(a), np.asarray(b)
    r = a.sum() / b.sum()
    return f"{r:.3f} +- {math.sqrt(((a - r * b) ** 2).sum()) / b.sum():.3f}"


for where in sys.argv[1:]:
    j = json.loads((Path(where) / "points.json").read_text())
    view = sa.view_of(j["view"], spec, sigma, bmin, bmax, 480)
    cam = np.asarray(view.camera_position, float)
    R = {w: [r for r in j["rows"] if r["set"] == w]
         for w in ("seen", "anywhere")}
    # The heights are drawn as the haze's extinction; the molecules' light is
    # weighted to theirs, both by the air's transmittance to the camera.
    part = {}
    for w, rows in R.items():
        z = np.array([r["z"] for r in rows])
        gr = np.array([r["flux_grid"] / r["flux_profile"] for r in rows])
        up = (bh * hz * (np.exp(-z / hz) - np.exp(-cam[2] / hz))
              + bm * hm * (np.exp(-z / hm) - np.exp(-cam[2] / hm)))
        tr = np.exp(-up / math.sin(math.radians(60.0)))
        h, m = (np.array([r[k] for r in rows]) for k in ("haze", "molecules"))
        wm = bm * np.exp(-z / hm) / np.exp(-z / hz) * tr
        wh = bh * om * tr
        t = h[:, 0] * wh + m[:, 0] * wm
        f = h[:, 1] * gr * wh + m[:, 1] * gr * wm
        part[w] = (f, t)
        print(f"{j['view']} {w:8s}: the air's multiply scattered light, "
              f"witness/tracer {ratio(f, t)}; haze's share of the tracer's "
              f"{(h[:, 0] * wh).sum() / t.sum():.2f}")
    if True:
        ds = sa.ray_dirs(view).reshape(-1, 3)
        # the directions were drawn with the points' generator: redo it
        rng = np.random.default_rng(5)
        n, dirs = len(R["seen"]), []
        while len(dirs) < n:
            d = ds[rng.integers(len(ds))]
            if depth_ahead(cam, d) > 0:
                continue
            rng.random()
            dirs.append(d)
        # check: the seen point lies on the ray
        off = 0.0
        for r, d in zip(R["seen"], dirs):
            p = cam + d * (cam[2] - r["z"]) / -d[2]
            q = lo[:2] + np.mod(p[:2] - lo[:2], (hi - lo)[:2])
            off = max(off, float(np.abs(q - np.array(r["p"][:2])).max()))
        print(f"   directions recovered to {off:.2g} m")
        tau = np.array([depth_ahead(r["p"], d)
                        for r, d in zip(R["anywhere"], dirs)])
        f, t = part["anywhere"]
        for word, k in (("clear ahead", tau == 0), ("cloud ahead", tau > 0)):
            if k.sum() > 2:
                print(f"   anywhere, {word}: {k.sum()} points, "
                      f"{ratio(f[k], t[k])}")
