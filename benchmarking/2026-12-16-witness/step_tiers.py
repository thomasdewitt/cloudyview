"""The march's step, for the tiers: the error and the cost of steps of 1,
1.5 and 2 voxels against 0.5 (the still's), with no near march, over the
sea at 5 m/s with the ray on at 4 times the step (flight's).

--phase errors: one light per demo (67 million photons, 1 km grid), baked
and saved in --out; the opening and under views at --width, one ray a
pixel, the mean of --seeds renders per step (the same seeds for every
step, so that the difference is the step's); against step 0.5, over cloud
pixels (optical depth over 1) and over all: the share off by more than 2
and 5 %, the 99th percentile of the size of the difference, the sums.

--phase times --step S: in a process of its own (several settings timed
in one process are slower than each alone, 2026-12-17), the light saved by
the errors phase, both views at 1920 wide, one ray: the median and
quartiles of 15 renders after 20.

--main is the checkout whose data/demos holds the fields (not in git).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import (LUM, BakedLight,        # noqa: E402
                                       FieldOnDevice, LightBaker)
from cloudyview.soar.lightmarch import LightMarcher            # noqa: E402

WIND = 5.0
STEPS = (0.5, 1.0, 1.5, 2.0)
ON = 4.0


def against(a, b, depth):
    """a's luminance against b's (the reference), over cloud and all."""
    out = {}
    for kind, mask in (("cloud", depth > 1.0),
                       ("all", np.ones(depth.shape, bool))):
        rel = np.abs(a[mask] / np.maximum(b[mask], 1e-30) - 1)
        out[kind] = {"over_2pc": float(np.mean(rel > 0.02)),
                     "over_5pc": float(np.mean(rel > 0.05)),
                     "p99": float(np.quantile(rel, 0.99)),
                     "sum": float(a[mask].sum() / b[mask].sum())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--phase", choices=("errors", "times"), required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--step", type=float, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
        args.demo, args.main / "data" / "demos", even=args.even)
    sun = spec["sun"]
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    path = args.out / "light.npz"
    if args.phase == "errors":
        margin = None if periodic else bmax[2] / np.tan(
            np.radians(sun["elevation"]))
        light = baker.bake(
            sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
            sun_irradiance=sa.E, liquid=liquid, ice=ice,
            air=Air(haze_dry=sa.DEFAULT_HAZE,
                    relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
            margin=margin, photons=1 << 26, seed=0, wind_speed=WIND)
        light.save(path)
    else:
        light = BakedLight.load(path)
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    width = args.width if args.phase == "errors" else 1920
    views = {name: sa.view_of(name, spec, sigma, bmin, bmax, width)
             for name in ("opening", "under")}
    numbers = args.out / f"numbers_{args.phase}.json"
    out = json.loads(numbers.read_text()) if numbers.exists() else {}

    def render(view, step, seed):
        return m.render(view, sub=1, step_voxels=step, near_voxels=0.0,
                        seed=seed, wind_speed=WIND, on_step_voxels=ON * step)

    if args.phase == "errors":
        for name, view in views.items():
            means, depth = {}, None
            for step in STEPS:
                acc = 0.0
                for s in range(args.seeds):
                    r = render(view, step, s)
                    acc = acc + r.radiance.astype(np.float64) @ LUM
                    if depth is None:
                        depth = r.depth
                means[step] = acc / args.seeds
            for step in STEPS[1:]:
                key = f"{name}, step {step:g}"
                out[key] = against(means[step], means[STEPS[0]], depth)
                numbers.write_text(json.dumps(out, indent=1))
                c = out[key]["cloud"]
                print(f"  {args.demo} {key}: cloud off by over 2 % "
                      f"{100 * c['over_2pc']:.2f} %, over 5 % "
                      f"{100 * c['over_5pc']:.2f} %, p99 {c['p99']:.4f}, "
                      f"sum {c['sum']:.4f}; all sum "
                      f"{out[key]['all']['sum']:.4f}", flush=True)
    else:
        for name, view in views.items():
            for k in range(20):
                render(view, args.step, k)
            t = np.array([render(view, args.step, 20 + k).seconds
                          for k in range(15)]) * 1e3
            key = f"{name}, step {args.step:g}"
            out[key] = [float(np.median(t)), float(np.quantile(t, 0.25)),
                        float(np.quantile(t, 0.75))]
            numbers.write_text(json.dumps(out, indent=1))
            print(f"  {args.demo} {key}: {out[key][0]:.1f} ms "
                  f"({out[key][1]:.1f}-{out[key][2]:.1f})", flush=True)


if __name__ == "__main__":
    main()
