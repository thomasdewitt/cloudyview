"""uv run python compare.py OURS.npz MITSUBA.npz"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for name in b.files:
    m = b[name]
    sm = m.mean((1, 2)).std(ddof=1) / len(m) ** 0.5
    for peak in ("0.0", "0.5"):
        o = a[f"{name}_{peak}"]
        so = o.mean((1, 2)).std(ddof=1) / len(o) ** 0.5
        r = m.mean() / o.mean() - 1
        x, y = o.mean(0).ravel(), m.mean(0).ravel()
        k = {n: round(float(np.corrcoef(o.mean(0).ravel(), q.ravel())[0, 1]), 4)
             for n, q in (("as is", m.mean(0)), ("mirrored", m.mean(0)[:, ::-1]))}
        print(f"{name:8s} peak {peak}: ours {o.mean():.6f} +- {so / o.mean():.2%}, "
              f"Mitsuba {m.mean():.6f} +- {sm / m.mean():.2%}, "
              f"Mitsuba / ours - 1 = {r:+.2%}; correlation {k}")

# By blocks of 8 x 8 pixels that hold light: how far apart, in their noise.
for name in b.files:
    def blocks(q):
        n, h, w = q.shape
        return q.reshape(n, h // 8, 8, w // 8, 8).mean((2, 4))
    o, m = blocks(a[f"{name}_0.0"]), blocks(b[name])
    lit = o.mean(0) > 0.02 * o.mean(0).max()
    se = np.hypot(*(q.std(0, ddof=1) / len(q) ** 0.5 for q in (o, m)))
    z = ((m.mean(0) - o.mean(0)) / se)[lit]
    r = (m.mean(0) / np.where(lit, o.mean(0), 1))[lit] - 1
    print(f"{name:8s} {lit.sum()} blocks: Mitsuba / ours - 1 from {r.min():+.2%} "
          f"to {r.max():+.2%}, rms {np.mean(z ** 2) ** 0.5:.2f} standard errors")
