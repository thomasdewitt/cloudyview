#!/usr/bin/env python
"""Hold glimpse against itself over a change that should not move its pixels.

The golden images (tests/renderer/test_soar_glimpse_renders.py) compare 8-bit
PNGs with a tolerance, so they cannot tell a 3 percent exposure nudge from a
sampling difference. This keeps a fixed set of views as raw radiance and
compares them exactly. Save the views before the change, in this checkout or
another, and hold the tree against them after it:

    uv run python tools/soar_shader_ab.py --save /tmp/ab
    uv run python tools/soar_shader_ab.py --against /tmp/ab

The settings of a --save run are written beside its views (run.json), and an
--against run under others is refused.

What to cover. `--scene city` renders the night city's views under its moon,
`--scene nested` puts a finer field inside the outer one, `--tier` takes the
steps of a quality tier, and `--periodic off` covers a field that does not
repeat. A claim that nothing moved should hold over all of them.

Reading a result. Zero is zero. A difference near 1e-4 of the radiance on a
handful of channels is one half-float step, and does not have to mean the two
shaders compute different things: they are two compilations, and the driver
may contract `a + b * c` into a fused multiply-add in one and not the other.
Anything larger is a real difference and should be explained.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

import cloudyview as cv                                     # noqa: E402
from cloudyview.glimpse import render_day, render_night     # noqa: E402
from cloudyview.held import held_for                        # noqa: E402
from cloudyview.scene import view_of                        # noqa: E402
from cloudyview.soar.tiers import QUALITY_PRESETS           # noqa: E402
from cloudyview.soar.uniforms import SceneState             # noqa: E402
from night_city_harness import (                            # noqa: E402
    CITY_VIEWS, DEFAULT_FIELD, MOON_AZIMUTH, MOON_ELEVATION, view_at)
from tests.conftest import SOAR_VIEWS                       # noqa: E402

# Views the reference set does not cover, for the failures that live off it.
EXTRA_VIEWS = {
    # Down a wrap axis from just inside the east face: crosses the periodic
    # seam every domain width.
    "wrap_seam": {"camera_position": [0.95, 0.0, -0.9], "azimuth": 90,
                  "elevation": 0, "fov": 90},
    # Outside the domain, looking down: with --periodic off most of its rays
    # miss the box, which is its own path.
    "repro": {"camera_position": [1.25, 1.25, 1.2], "azimuth": 225,
              "elevation": -35, "fov": 95},
}


def nest_in(field):
    """(outer, nest): `field` at a quarter of its resolution, and its middle
    as it is."""
    def part(xs, ys, coarsen):
        def crop(a):
            if np.ndim(a) != 3:
                return a
            a = np.asarray(a)[xs, ys]
            nx, ny = (n // coarsen * coarsen for n in a.shape[:2])
            return a[:nx, :ny].reshape(nx // coarsen, coarsen, ny // coarsen,
                                       coarsen, -1).mean((1, 3))

        def axis(v, s):
            v = np.asarray(v)[s]
            return v[:len(v) // coarsen * coarsen].reshape(-1, coarsen).mean(1)
        values = {f.name: crop(getattr(field, f.name))
                  for f in dataclasses.fields(field)}
        values.update(x=axis(field.x, xs), y=axis(field.y, ys))
        return cv.CloudField(**values)
    nx, ny = field.lwc.shape[:2]
    return (part(slice(None), slice(None), 4),
            part(slice(nx // 4, 3 * nx // 4), slice(ny // 4, 3 * ny // 4), 1))


def views_of(scene, held, size):
    """{name: ViewState} of a scene."""
    if scene == "city":
        return {name: view_at(v, held, size, MOON_AZIMUTH, MOON_ELEVATION)
                for name, v in CITY_VIEWS.items()}
    return {name: view_of(
        cv.Camera(position=v["camera_position"], azimuth=v["azimuth"],
                  elevation=v["elevation"], fov=v.get("fov", 70)),
        held.bmin, held.bmax, size, v.get("sun_azimuth", 20.0),
        v.get("sun_elevation", 55.0))
        for name, v in {**SOAR_VIEWS, **EXTRA_VIEWS}.items()}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--save", type=Path, metavar="DIR",
                      help="write each view's radiance (float32 .npy) here")
    what.add_argument("--against", type=Path, metavar="DIR",
                      help="hold this tree against a saved set")
    ap.add_argument("--scene", default="day", choices=("day", "city", "nested"))
    ap.add_argument("--tier", default="high", choices=sorted(QUALITY_PRESETS))
    ap.add_argument("--periodic", default="on", choices=("on", "off"))
    ap.add_argument("--field", type=Path, default=REPO / DEFAULT_FIELD,
                    help="NetCDF field (default: %(default)s). A change that "
                         "depends on the cloud should be tried on the fields "
                         "where it does.")
    ap.add_argument("--size", type=int, nargs=2, default=(400, 225))
    ap.add_argument("--samples", type=int, default=1,
                    help="samples a pixel (default: %(default)s)")
    ap.add_argument("--views", nargs="+", default=None, metavar="NAME")
    args = ap.parse_args()

    run = {"scene": args.scene, "tier": args.tier, "periodic": args.periodic,
           "field": args.field.name, "size": list(args.size),
           "samples": args.samples}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        (args.save / "run.json").write_text(json.dumps(run, indent=1))
    else:
        saved = json.loads((args.against / "run.json").read_text())
        if saved != run:
            ap.error(f"{args.against} was rendered under {saved}; this run is "
                     f"{run}.")

    field, nest = cv.load(str(args.field)), None
    if args.scene == "nested":
        field, nest = nest_in(field)
    held = held_for(field, args.periodic == "on", False, nest)
    views = views_of(args.scene, held, args.size)
    unknown = set(args.views or ()) - set(views)
    if unknown:
        ap.error(f"unknown views {sorted(unknown)}; have {sorted(views)}")

    print(f"{'view':22s} {'max |diff|':>12s} {'channels':>10s} {'fraction':>10s}"
          if args.against else f"saved to {args.save}:")
    worst = 0.0
    for name in args.views or views:
        if args.scene == "city":
            got = render_night(held, views[name], quality=args.tier,
                               city_offset=SceneState.city_tile_offset_m,
                               frames=args.samples, linear=True)
        else:
            got = render_day(held, views[name], quality=args.tier,
                             rays=args.samples)
        got = got.astype(np.float32)
        if args.save:
            np.save(args.save / f"{name}.npy", got)
            print(f"  {name}")
            continue
        d = np.abs(got - np.load(args.against / f"{name}.npy"))
        n = int((d > 0).sum())
        worst = max(worst, float(d.max()))
        print(f"{name:22s} {d.max():12.4g} {n:10d} {n / d.size:10.6f}")
    if args.against:
        print(f"\nworst = {worst:.6g}"
              + ("   (exactly identical)" if worst == 0.0 else ""))


if __name__ == "__main__":
    main()
