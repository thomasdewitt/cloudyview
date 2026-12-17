#!/usr/bin/env python
"""The path tracer's noise in score_air.py's sums, from its scatter over
seeds.

    uv run --extra dev python benchmarking/2026-12-16-witness/tracer_scatter.py \\
        --demo dycoms --score DIR [--seeds 8] [--spp 2048] [--view opening under]

Until 5dbeab3 the film's own standard error was too small: pt_deposit
capped each sample's squared luminance, so a path that brought back more
than that added less to the error than to the mean. Since then it is right
over many renders, but one render's can still be too small where a rare
bright path has not been drawn yet, and tracer images saved before it carry
the old error. So each view is rendered
--seeds times with different seeds, as score_air.py renders its tracer
(same view, air, phase functions, 480 wide by default), and each kind of
pixel's sum (score_air.KINDS, masked as score_air masks it, with the
witness depth it saved in DIR) is taken per render. Reported per kind and
channel: the scatter of one render's sum over the seeds, as a fraction of
the mean, scaled to the score's tracer (its spp, in DIR) as 1 / sqrt(spp);
beside it the film's figure for the same render, score_air's "in sum".
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                             # noqa: E402
from cloudyview import scattering                                  # noqa: E402
from cloudyview.atmosphere import Air                              # noqa: E402
from cloudyview.soar.pathtracer import PathTracer                  # noqa: E402
from cloudyview.soar.uniforms import SceneState, camera_basis      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--score", type=Path, required=True,
                    help="a score_air.py directory: its depth_VIEW.npy and "
                         "the spp of its tracer_VIEW.npz")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--view", nargs="*", default=["opening", "under"])
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--wind", type=float, default=None,
                    help="m/s: the floor is the sea (score_air.py --wind)")
    args = ap.parse_args()

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    periodic = periodic and not args.open
    air = Air(haze_dry=sa.DEFAULT_HAZE,
              relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    pt = PathTracer(periodic=periodic)
    pt.upload_volume(sigma, ice_fraction=share)
    pt.set_phase(liquid, ice, peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                       periodic=periodic,
                       ocean_enabled=args.wind is not None)
    out = {}
    for name in args.view:
        view = sa.view_of(name, spec, sigma, bmin, bmax, args.width)
        d = sa.ray_dirs(view).reshape(-1, 3)
        cam = np.asarray(view.camera_position, np.float64)
        down = d[:, 2] < 0
        hit = cam[None] + (-cam[2] / np.where(down, d[:, 2], -1.0))[:, None] * d
        shade = np.full(len(d), np.nan)
        toward = camera_basis(view.sun_azimuth, view.sun_elevation)[0]
        shade[down] = sa.sun_depth(sigma, bmin, bmax, periodic, hit[down],
                                   np.asarray(toward, np.float64))
        shade = shade.reshape(view.output_size[1], view.output_size[0])
        depth = np.load(args.score / f"depth_{name}.npy")
        _, masks = sa.kinds(view, depth, shade)
        score_spp = int(np.load(args.score / f"tracer_{name}.npz")["spp"])
        sums = {k: [] for k in sa.KINDS}
        film = {k: [] for k in sa.KINDS}
        for seed in range(1, args.seeds + 1):
            r = pt.render(state, view, spp=args.spp, air=air,
                          sun_irradiance=sa.E, seed=seed,
                          wind_speed=args.wind)
            if not r.complete or r.violations:
                raise SystemExit(f"the tracer did not finish cleanly: "
                                 f"{r.violations} violations")
            for k in sa.KINDS:
                m = masks[k]
                if m.sum() > 50:
                    sums[k].append(r.mean[m].sum(axis=0))
                    lum = r.mean[m] @ sa.LUM
                    film[k].append(math.sqrt(float(np.sum(
                        r.luminance_se[m] ** 2))) / float(lum.sum()))
        scale = math.sqrt(args.spp / score_spp)
        out[name] = {}
        print(f"{args.demo} {name}: {args.seeds} seeds of {args.spp} spp, "
              f"scaled to the score's {score_spp}", flush=True)
        for k in sa.KINDS:
            if not sums[k]:
                continue
            s = np.asarray(sums[k], np.float64)
            rel = s.std(axis=0, ddof=1) / s.mean(axis=0) * scale
            f = float(np.mean(film[k])) * scale
            out[name][k] = {"seeds_rel_rgb": rel.tolist(), "film_rel": f,
                            "share": float(masks[k].mean())}
            print(f"  {k:15s} {masks[k].mean():6.1%}: seeds rgb "
                  + " ".join(f"{v:.4f}" for v in rel)
                  + f", film {f:.4f}", flush=True)
    (args.score / "tracer_scatter.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
