"""The ray on from the sea at coarser steps, and the water's body lit from
the bake's light (lm_meet_sea), against the march as it was.

Views from 300 m over the sea at 5 m/s, toward the sun: congestus at 10,
30 and 85 degrees down, DYCOMS at 30 (--views), in one light per demo,
baked once and saved by --phase reference, so that every checkout marches
the same light.

--phase reference (run from the checkout before the change): per view the
mean and the scatter over --seeds renders at --width, one ray a pixel and
no near march (the app's High), and the frame time at --time-size.

--phase settings (from the checkout with the change): the same for each
--on-step (the ray on's step over the camera ray's: 1 is today's step).
On 2026-12-17 it also swept the ray on's cutoff (3 and 10 times the
camera ray's), a setting since taken out: it darkened the sea. Per setting and view,
over the sea's pixels (camera rays going down): against the reference's
mean and against this checkout's first setting's, a pixel's luminance
(median and 99th percentile of the size of the difference) and the sum; a
pixel's scatter over the seeds as a fraction of its mean (median and 99th
percentile: the noise of one frame); and the frame time, the median (and
quartiles) of --repeats renders at --time-size, the settings of a view
timed in turn round after round, so that a drift in the card's speed
falls on all alike. The pixels that
see no sea (no ray through them goes down) must equal the reference's
within SAME (the sea's code is all the change): not to the bit, because a
process's renders of one view change by up to about 1e-3 in some pixels
after some 60 renders, at b7c5655 too (found 2026-12-17, cause unknown).

--main is the checkout whose data/demos holds the fields (not in git).
"""

import argparse
import json
import math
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
from cloudyview.soar.lightmarch import STEP_VOXELS, LightMarcher  # noqa: E402
from cloudyview.soar.uniforms import ViewState                  # noqa: E402

WIND = 5.0
SAME = 2e-3
VIEWS = {"congestus": (10.0, 30.0, 85.0), "dycoms": (30.0,)}


def view(centre, sun, down, size):
    return ViewState(camera_position=centre, azimuth=sun["azimuth"],
                     elevation=-down, fov=60.0, output_size=size,
                     render_size=size, sun_azimuth=sun["azimuth"],
                     sun_elevation=sun["elevation"])


def q(x):
    return {"median": float(np.median(x)), "p99": float(np.quantile(x, 0.99))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--phase", choices=("reference", "settings"),
                    required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--demos", nargs="+", default=list(VIEWS))
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--time-size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--on-step", type=float, nargs="+",
                    default=[1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--photons", type=int, default=1 << 26)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    numbers = args.out / f"numbers_{args.phase}.json"
    out = json.loads(numbers.read_text()) if numbers.exists() else {}

    for demo in args.demos:
        sigma, share, bmin, bmax, periodic, spec, step = sa.load(
            demo, args.main / "data" / "demos")
        sun = spec["sun"]
        liquid = scattering.liquid()
        ice = None if share is None else scattering.ice()
        field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                              ice_fraction=share)
        del sigma
        baker = LightBaker(field)
        path = args.out / f"light_{demo}.npz"
        if args.phase == "reference":
            margin = None if periodic else bmax[2] / math.tan(
                math.radians(sun["elevation"]))
            light = baker.bake(
                sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
                sun_irradiance=sa.E, liquid=liquid, ice=ice,
                air=Air(haze_dry=sa.DEFAULT_HAZE,
                        relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
                margin=margin, photons=args.photons, seed=0, wind_speed=WIND)
            light.save(path)
        else:
            light = BakedLight.load(path)
        m = LightMarcher(baker, light, liquid=liquid, ice=ice)
        centre = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 300.0]
        w = args.width
        settings = ([None] if args.phase == "reference" else
                    list(args.on_step))
        for down in VIEWS[demo]:
            name = f"{demo} {down:.0f} down"
            small = view(centre, sun, down, (w, w * 9 // 16))
            big = view(centre, sun, down, tuple(args.time_size))
            # A pixel sees the sea if its centre's ray goes down, or the
            # next row's does: its jittered rays reach its lower edge.
            going_down = sa.ray_dirs(small)[..., 2] < 0
            sea = going_down | np.concatenate(
                [going_down[1:], going_down[-1:]], axis=0)
            ref = (np.load(args.out / f"reference {name}.npz")
                   if args.phase == "settings" else None)
            first = None
            rows = {}
            for setting in settings:
                kw = dict(sub=1, near_voxels=0.0, wind_speed=WIND)
                if setting is not None:
                    kw["on_step_voxels"] = setting * STEP_VOXELS
                stack = np.stack([m.render(small, seed=s, **kw).radiance
                                  for s in range(args.seeds)]).astype(
                    np.float64)
                lum = stack @ LUM
                mean, noise = lum.mean(axis=0), lum.std(axis=0, ddof=1)
                row = {"noise": q((noise / np.maximum(mean, 1e-30))[sea])}
                if ref is None:
                    np.savez(args.out / f"reference {name}.npz", mean=mean,
                             noise=noise)
                    key = name
                else:
                    r = ref["mean"]
                    worst = float(np.abs(mean / np.maximum(r, 1e-30)
                                         - 1.0)[~sea].max()) \
                        if (~sea).any() else 0.0
                    row["no_sea_largest_difference"] = worst
                    if worst > SAME:
                        rows = np.nonzero((mean != r) & ~sea)[0]
                        raise SystemExit(
                            f"{name}, {setting}: pixels without the sea "
                            f"differ from the reference's by up to "
                            f"{worst:.2e}, rows {np.unique(rows)[:20]}")
                    first = mean if first is None else first
                    for what, base in (("reference", r), ("first", first)):
                        row[f"against_{what}"] = q(np.abs(
                            mean / np.maximum(base, 1e-30) - 1.0)[sea])
                        row[f"sum_{what}"] = float(mean[sea].sum()
                                                   / base[sea].sum())
                    # The reference's own noise in that comparison.
                    row["reference_noise_of_mean"] = q(
                        (ref["noise"] / np.maximum(r, 1e-30))[sea]
                        / math.sqrt(args.seeds))
                    key = f"{name}, ray on step x{setting:g}"
                rows[key] = (row, kw)
            # The times: every setting once to warm, then round after
            # round, each round starting one setting further on.
            times = {key: [] for key in rows}
            keys = list(rows)
            for key in keys:
                m.render(big, **rows[key][1])
            for k in range(args.repeats):
                for j in range(len(keys)):
                    key = keys[(j + k) % len(keys)]
                    times[key].append(m.render(big, seed=k + 1,
                                               **rows[key][1]).seconds)
            for key, (row, kw) in rows.items():
                t = np.array(times[key]) * 1e3
                row["frame_ms"] = float(np.median(t))
                row["frame_ms_quartiles"] = [float(np.quantile(t, 0.25)),
                                             float(np.quantile(t, 0.75))]
                out[key] = row
                numbers.write_text(json.dumps(out, indent=1))
                line = (f"  {key}: {row['frame_ms']:.1f} ms "
                        f"({row['frame_ms_quartiles'][0]:.1f}-"
                        f"{row['frame_ms_quartiles'][1]:.1f}); noise of a "
                        f"frame {row['noise']['median']:.3f} / "
                        f"{row['noise']['p99']:.3f}")
                if ref is not None:
                    a, f = row["against_reference"], row["against_first"]
                    line += (f"; against the march as it was {a['median']:.4f}"
                             f" / {a['p99']:.4f}, sum "
                             f"{row['sum_reference']:.4f}; against x1 "
                             f"{f['median']:.4f} / {f['p99']:.4f}, sum "
                             f"{row['sum_first']:.4f}")
                print(line, flush=True)
        del m, light, baker, field


if __name__ == "__main__":
    main()
