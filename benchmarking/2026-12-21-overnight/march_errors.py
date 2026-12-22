"""march_lab.py's pictures against one of its arms, by what a pixel sees.

    march_errors.py PICS REF ARM [ARM ...]

Pixels are air (over the horizon, no cloud in front), sea (under it, the
same) or cloud (optical depth over .05), by the reference arm; those that see
the sun's own disc, through air or cloud, are in none. For each:
the mean's error in percent (red, green, blue); the difference of the two
pictures, RMS in 8-bit levels as tier_error.py shows a picture, and how much of
it their noise makes by their frames' own scatter; and one frame's noise in the
same levels, with its ratio to the reference arm's. (The noise is not taken
out of the RMS by two halves of the seeds: a pixel's places under two seeds
differ by one number for the whole picture, lightmarch/draws.wgsl, so that two
frames can follow each other by up to .7, either way, and the halves are not
independent. Over many seeds it averages out.) Last, the cloud's optical depth
(counted up to 1) against the reference's.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "2026-12-18-witness-perf"))
import tier_error as te                                         # noqa: E402

LEAST_PIXELS = 200


def main():
    pics, ref, *arms = sys.argv[1:]
    if not arms:
        sys.exit(__doc__)
    for path in sorted(Path(pics).glob(f"*_{ref}.npz")):
        stem = path.stem[:-len(ref) - 1]
        R = dict(np.load(path))
        sun, r = R["sun"], R["mean"].astype(np.float64)
        exposure = te.exposure_for(r * np.pi / sun)

        def show(x):
            return te.levels(np.maximum(x, 0).astype(np.float64), sun, exposure)
        eps = 1e-3 * r + 1e-12
        slope = (show(r + eps) - show(r - eps)) / (2 * eps)
        h, w = r.shape[:2]
        focal = 0.5 * w / np.tan(np.radians(50))
        e = np.radians(float(R["elevation"]))
        rise = np.sin(e) * focal + np.cos(e) * (0.5 * h - np.arange(h) - 0.5)
        up = np.repeat(rise[:, None] > 0, w, axis=1)
        clear = R["depth"] < 0.02
        # Pixels with some of the sun's own disc are left out of the air and the
        # cloud: brighter than anything the sun lights can be, a few of them
        # hold most of the air's light, and how many rays met the disc is what
        # such a mean would tell.
        disc = (r > sun).any(axis=-1)
        kinds = {"air": clear & up & ~disc, "sea": clear & ~up,
                 "cloud": (R["depth"] > 0.05) & ~disc}
        for arm in arms:
            X = dict(np.load(path.with_name(f"{stem}_{arm}.npz")))
            x = X["mean"].astype(np.float64)
            out = []
            for kind, at in kinds.items():
                if at.sum() < LEAST_PIXELS:
                    continue
                mean = (x[at].sum(axis=0) / r[at].sum(axis=0) - 1) * 100
                rms = np.sqrt(np.mean((show(x) - show(r))[at] ** 2))
                left = np.sqrt(np.mean(((X["var"] / X["n"] + R["var"] / R["n"])
                                        * slope ** 2)[at]))
                noise, noise_ref = (np.sqrt(np.mean((v * slope ** 2)[at]))
                                    for v in (X["var"], R["var"]))
                out.append(f"{kind} " + " ".join(f"{c:+.2f}" for c in mean)
                           + f" rms {rms:.2f} of which noise {left:.2f}"
                           f", a frame's noise {noise:.2f}"
                           f" ({noise / noise_ref:.2f})")
            depth = (np.minimum(X["depth"], 1).sum()
                     / max(np.minimum(R["depth"], 1).sum(), 1e-9) - 1) * 100
            print(f"{stem:32s} {arm:8s} " + " | ".join(out)
                  + f" | depth {depth:+.3f}%")


if __name__ == "__main__":
    main()
