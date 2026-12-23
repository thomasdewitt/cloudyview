#!/usr/bin/env python
"""Render the night city from a terminal, a few named views at a time.

The loop for working on the city's look: glimpse's own renderer
(cloudyview.glimpse.render_night) at the views below or at a camera of one's
own, off a real cloud field, written as PNGs with what each one cost. It
asserts nothing about an image.

    uv run python tools/night_city_harness.py
    uv run python tools/night_city_harness.py --views street --frames 48
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cloudyview as cv                                     # noqa: E402
from cloudyview.glimpse import (DEFAULT_HAZE, DEFAULT_QUALITY,  # noqa: E402
                                render_night)
from cloudyview.held import held_for                        # noqa: E402
from cloudyview.soar.tiers import QUALITY_PRESETS           # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      camera_world_origin)

DEFAULT_FIELD = "data/TWPICE_subvolume_256x256_5km.nc"

MOON_AZIMUTH = 310.0
MOON_ELEVATION = 22.0
NIGHT_EXPOSURE = 6.0

# camera xy as a fraction of the domain box, z in metres above the ground. The
# TWP-ICE subvolume is about 5.1 km square, so 0.5 is roughly 2.6 km in from
# either edge.
CITY_VIEWS = {
    "aerial":  {"xy": (0.50, 0.50), "z": 3300.0, "elevation": -28.0,
                "azimuth": 45.0,  "fov": 65.0},
    "base":    {"xy": (0.35, 0.35), "z": 900.0,  "elevation": -8.0,
                "azimuth": 30.0,  "fov": 70.0},
    # A canyon 2.5 km east of the megatower district, looking back at it.
    "street":  {"xy": (0.60, 0.50), "z": 60.0,   "elevation": 25.0,
                "azimuth": 265.0, "fov": 80.0},
    "horizon": {"xy": (0.80, 0.72), "z": 1600.0, "elevation": -4.0,
                "azimuth": 227.0, "fov": 68.0},
    # Toward the moon: the crescent over the skyline.
    "moonrise": {"xy": (0.73, 0.42), "z": 600.0, "elevation": 20.0,
                 "azimuth": 300.0, "fov": 55.0},
    # From above the cloud tops, straight at the moon: nothing between the
    # camera and the crescent, so this view judges the disc itself.
    "moon_check": {"xy": (0.50, 0.50), "z": 4900.0, "elevation": 38.0,
                   "azimuth": 310.0, "fov": 50.0},
}


def view_at(v, held, size, moon_azimuth, moon_elevation, **look) -> ViewState:
    """The view `v`, one of CITY_VIEWS or one with its "world" metres in place
    of "xy" and "z", over the field `held`."""
    lo, hi = held.bmin, held.bmax
    position = v.get("world") or [*(lo[i] + v["xy"][i] * (hi[i] - lo[i])
                                    for i in range(2)), v["z"]]
    return ViewState(
        camera_position=[float(p) for p in position], azimuth=v["azimuth"],
        elevation=v["elevation"], fov=v["fov"], output_size=tuple(size),
        render_size=tuple(size), sun_azimuth=moon_azimuth,
        sun_elevation=moon_elevation, **look)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Render soar's night-city views to PNG.")
    parser.add_argument("--field", type=Path, default=REPO / DEFAULT_FIELD,
                        help="NetCDF cloud field (default: %(default)s)")
    parser.add_argument("--outdir", type=Path, required=True,
                        help="where the PNGs go")
    parser.add_argument("--quality", default=DEFAULT_QUALITY,
                        choices=sorted(QUALITY_PRESETS))
    parser.add_argument("--frames", type=int, default=None,
                        help="samples a pixel (default: the tier's)")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540),
                        metavar=("WIDTH", "HEIGHT"))
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--views", nargs="+", default=list(CITY_VIEWS),
                        choices=list(CITY_VIEWS), metavar="NAME",
                        help=f"some of {', '.join(CITY_VIEWS)} (default: all)")
    camera.add_argument("--camera", nargs=6, type=float,
                        metavar=("X", "Y", "Z", "AZ", "EL", "FOV"),
                        help="one view of one's own, in world metres and "
                             "degrees")
    camera.add_argument("--relative-camera", nargs=6, type=float,
                        metavar=("RX", "RY", "RZ", "AZ", "EL", "FOV"),
                        help="--camera in the app's relative coordinates, "
                             "which a still's metadata and a demo's meta.json "
                             "record: x and y in [-1, 1] across the box, z in "
                             "[-1, 1] from the ground to its top")
    camera.add_argument("--city-camera", nargs=6, type=float,
                        metavar=("CX", "CY", "Z", "AZ", "EL", "FOV"),
                        help="--camera in the city tile's frame, metres from "
                             "the tile's origin, which a still's metadata "
                             "records under `city`: the same street whatever "
                             "field stands over the tile. Give the offset the "
                             "still was taken with")
    parser.add_argument("--city-offset", nargs=2, type=float,
                        default=SceneState.city_tile_offset_m,
                        metavar=("X", "Y"),
                        help="where the city tile sits in world metres "
                             "(default: %(default)s; cyberpunk mode flies "
                             "8100 -44190)")
    parser.add_argument("--exposure", type=float, default=NIGHT_EXPOSURE)
    parser.add_argument("--gamma", type=float, default=ViewState.tone_map_gamma)
    parser.add_argument("--white-point", type=float,
                        default=ViewState.tone_map_white_point)
    parser.add_argument("--contrast", type=float, default=ViewState.contrast)
    parser.add_argument("--moon", nargs=2, type=float, metavar=("AZ", "EL"),
                        default=[MOON_AZIMUTH, MOON_ELEVATION],
                        help="where the moon is (default: %(default)s)")
    parser.add_argument("--time", type=float, default=0.0,
                        help="the scene clock in seconds, which the city's "
                             "steam goes by")
    parser.add_argument("--haze", type=float, default=DEFAULT_HAZE,
                        help="glimpse's (default: %(default)s)")
    args = parser.parse_args(argv)

    held = held_for(cv.load(str(args.field)), True, False)
    offset = args.city_offset
    own = args.camera or args.relative_camera or args.city_camera
    views = {name: CITY_VIEWS[name] for name in args.views}
    if own:
        *at, az, el, fov = own
        if args.relative_camera:
            at = [float(p) for p in camera_world_origin(at, held.bmin, held.bmax)]
        elif args.city_camera:
            # The inverse of the shader's city_fold_xy, not folded into the
            # cloud's box: a domain is no whole number of tiles, so that would
            # be another district.
            cx, cy, z = at
            x = cx + offset[0]
            y = cy + offset[1]
            at = [x, y, z]
        views = {"camera": {"world": at, "azimuth": az, "elevation": el,
                            "fov": fov}}
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, v in views.items():
        view = view_at(v, held, args.size, *args.moon, exposure=args.exposure,
                       tone_map_gamma=args.gamma,
                       tone_map_white_point=args.white_point,
                       contrast=args.contrast, scene_time=args.time)
        t0 = time.perf_counter()
        picture = render_night(held, view, city_offset=offset, haze=args.haze,
                               quality=args.quality, frames=args.frames)
        out = args.outdir / f"{name}.png"
        cv.save_image(picture, str(out))
        print(f"{name:<12} {time.perf_counter() - t0:6.2f} s  mean "
              f"{picture.mean():.4f}  max {picture.max():.4f}  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
