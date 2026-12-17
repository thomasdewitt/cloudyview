"""The march's step, for the tiers: the error and the cost of steps of 1,
1.5 and 2 voxels against 0.5 (the still's), with no near march, over the
sea at 5 m/s with the ray on at 4 times the step (flight's).

--phase errors: one light per demo (67 million photons, 1 km grid), baked
and saved in --out; the opening and under views at --width, one ray a
pixel, the mean of --seeds renders per step (the same seeds for every
step, so that the difference is the step's); against step 0.5, by class of
pixel: cloud (optical depth along the camera's leg over 1), thin (0.05 to
1), edge (over 0.05 with a neighbour of 0.05 or less), ice (0.05 to 3,
at least half of it the ice's: the same light marched through the ice's
share of the extinction alone, demos with ice only; past 3 the march's
cutoff can stop one march and not the other) and all: the share off
by more than 2 and 5 %, the 99th percentile of the size of the difference,
the sums. Beside each, the noise: step 0.5's first half of the seeds
against its second, the same measures; and each step's noise in one frame
by class (the median over its pixels of the seeds' standard deviation over
their mean). The means and depths are saved (steps_VIEW.npz).

--phase times --step S: in a process of its own (several settings timed
in one process are slower than each alone, 2026-12-17), the light saved by
the errors phase, both views at 1920 wide, one ray: the median and
quartiles of 15 renders after 20.

--main is the checkout whose data/demos holds the fields (not in git).
"""

import argparse
import gc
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
THIN = 0.05


def classes(depth, ice_depth):
    """The masks of the pixel classes (the head of the file)."""
    seen = depth > THIN
    clear = np.pad(~seen, 1, constant_values=False)
    near_clear = np.zeros_like(seen)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_clear |= clear[1 + dy:1 + dy + seen.shape[0],
                                1 + dx:1 + dx + seen.shape[1]]
    out = {"cloud": depth > 1.0, "thin": seen & (depth <= 1.0),
           "edge": seen & near_clear}
    if ice_depth is not None:
        out["ice"] = seen & (depth <= 3.0) & (ice_depth >= 0.5 * depth)
    out["all"] = np.ones(depth.shape, bool)
    return out


def against(a, b, masks):
    """a's luminance against b's (the reference), by class."""
    out = {}
    for kind, mask in masks.items():
        if not mask.any():
            continue
        rel = np.abs(a[mask] / np.maximum(b[mask], 1e-30) - 1)
        out[kind] = {"over_2pc": float(np.mean(rel > 0.02)),
                     "over_5pc": float(np.mean(rel > 0.05)),
                     "p99": float(np.quantile(rel, 0.99)),
                     "sum": float(a[mask].sum() / b[mask].sum()),
                     "pixels": int(mask.sum())}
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
    width = args.width if args.phase == "errors" else 1920
    views = {name: sa.view_of(name, spec, sigma, bmin, bmax, width)
             for name in ("opening", "under")}
    margin = None if periodic else bmax[2] / np.tan(
        np.radians(sun["elevation"]))
    bake = dict(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice,
        air=Air(haze_dry=sa.DEFAULT_HAZE,
                relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
        margin=margin, seed=0, wind_speed=WIND)
    ice_depths = {}
    if args.phase == "errors" and share is not None:
        # The ice's share of the extinction alone, for the depth of ice
        # along each camera ray: a light of its own (a march takes only the
        # light of its field), small, as only the depth is read. First, and
        # let go before the field itself is loaded: the largest demos'
        # fields do not fit on the card twice.
        icy_baker = LightBaker(FieldOnDevice(
            sigma * share, bmin=bmin, bmax=bmax, periodic=periodic,
            ice_fraction=np.ones_like(share)))
        icy = LightMarcher(icy_baker, icy_baker.bake(photons=1 << 20, **bake),
                           liquid=liquid, ice=ice)
        for name, view in views.items():
            ice_depths[name] = icy.render(
                view, sub=1, step_voxels=STEPS[0], near_voxels=0.0, seed=0,
                wind_speed=WIND).depth
        del icy, icy_baker
        gc.collect()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    baker = LightBaker(field)
    path = args.out / "light.npz"
    if args.phase == "errors":
        light = baker.bake(photons=1 << 26, **bake)
        light.save(path)
    else:
        light = BakedLight.load(path)
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    numbers = args.out / f"numbers_{args.phase}.json"
    out = json.loads(numbers.read_text()) if numbers.exists() else {}

    def render(view, step, seed):
        return m.render(view, sub=1, step_voxels=step, near_voxels=0.0,
                        seed=seed, wind_speed=WIND, on_step_voxels=ON * step)

    if args.phase == "errors":
        for name, view in views.items():
            means, halves, depth, spread = {}, None, None, {}
            for step in STEPS:
                acc = []
                for s in range(args.seeds):
                    r = render(view, step, s)
                    acc.append(r.radiance.astype(np.float64) @ LUM)
                    if depth is None:
                        depth = r.depth
                means[step] = np.mean(acc, axis=0)
                spread[step] = (np.std(acc, axis=0, ddof=1)
                                / np.maximum(means[step], 1e-30))
                if halves is None:
                    h = args.seeds // 2
                    halves = (np.mean(acc[:h], axis=0),
                              np.mean(acc[h:], axis=0))
            ice_depth = ice_depths.get(name)
            masks = classes(depth, ice_depth)
            np.savez(args.out / f"steps_{name}.npz", depth=depth,
                     **({} if ice_depth is None else {"ice_depth": ice_depth}),
                     **{f"step {k:g}": v for k, v in means.items()})
            out[f"{name}, noise"] = against(halves[0], halves[1], masks)
            out[f"{name}, frame noise"] = {
                f"step {k:g}": {kind: float(np.median(v[m]))
                                for kind, m in masks.items() if m.any()}
                for k, v in spread.items()}
            print(f"  {args.demo} {name}, one frame's noise (median): "
                  + "; ".join(f"step {k:g}: " + ", ".join(
                      f"{kind} {v:.3f}" for kind, v in d.items())
                      for k, d in zip(STEPS, out[f"{name}, frame noise"]
                                      .values())), flush=True)
            for step in STEPS[1:]:
                key = f"{name}, step {step:g}"
                out[key] = against(means[step], means[STEPS[0]], masks)
                numbers.write_text(json.dumps(out, indent=1))
            for key in [f"{name}, noise"] + [f"{name}, step {k:g}"
                                             for k in STEPS[1:]]:
                print(f"  {args.demo} {key}: " + "; ".join(
                    f"{kind} ({v['pixels']}) >2% {100 * v['over_2pc']:.2f} %,"
                    f" p99 {v['p99']:.4f}, sum {v['sum']:.4f}"
                    for kind, v in out[key].items()), flush=True)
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
