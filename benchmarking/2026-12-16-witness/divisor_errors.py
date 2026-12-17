"""The grid of the optical depth toward the sun at divisors 2 and 4 against
divisor 1, no near march, over the sea (5 m/s) with step_tiers.py's light:
the opening and under views at --width, 4 rays, one seed for all three (so
the noise mostly cancels): the share of cloud pixels (optical depth over 1)
off by more than 2 and 5 %, the 99th percentile of the difference there,
and the cloud's sum.

    divisor_errors.py --demo utah-convection --light DIR/light.npz
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                          # noqa: E402
from cloudyview import scattering                               # noqa: E402
from cloudyview.soar.lightbake import (LUM, BakedLight,         # noqa: E402
                                       FieldOnDevice, LightBaker)
from cloudyview.soar.lightmarch import LightMarcher             # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--light", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--width", type=int, default=480)
    args = ap.parse_args()
    sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    views = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in ("opening", "under")}
    baker = LightBaker(FieldOnDevice(sigma, bmin=bmin, bmax=bmax,
                                     periodic=periodic, ice_fraction=share))
    del sigma
    light = BakedLight.load(args.light)
    got = {}
    for d in (1, 2, 4):
        m = LightMarcher(baker, light, liquid=scattering.liquid(),
                         ice=None if share is None else scattering.ice(),
                         tau_divisor=d)
        for n, v in views.items():
            got[n, d] = m.render(v, sub=2, near_voxels=0.0, seed=0,
                                 wind_speed=5.0)
        del m
        gc.collect()
    for n in views:
        ref = got[n, 1]
        cloud = ref.depth > 1.0
        b = ref.radiance.astype(np.float64) @ LUM
        for d in (2, 4):
            a = got[n, d].radiance.astype(np.float64) @ LUM
            rel = np.abs(a[cloud] / np.maximum(b[cloud], 1e-30) - 1)
            print(f"{args.demo} {n}, divisor {d} against 1: cloud px >2% "
                  f"{np.mean(rel > 0.02):.3%}, >5% {np.mean(rel > 0.05):.3%}, "
                  f"p99 {np.percentile(rel, 99):.2%}; cloud sum "
                  f"{a[cloud].sum() / b[cloud].sum():.5f}", flush=True)


if __name__ == "__main__":
    main()
