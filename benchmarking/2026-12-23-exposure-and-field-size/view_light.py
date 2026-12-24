"""The light the automatic exposure was fitted on: glimpse's, linear, of demos
under six suns from six cameras each.

    uv run --extra dev python benchmarking/2026-12-23-exposure-and-field-size/view_light.py \
        OUTDIR dycoms stratified twpice ...
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from cloudyview.glimpse import render_day                   # noqa: E402
from cloudyview.held import Held                            # noqa: E402
from cloudyview.soar.uniforms import ViewState              # noqa: E402
from demo_light import demo_field                           # noqa: E402

SIZE = (320, 180)


def views(floor, top):
    """name: height (m), azimuth from the sun's, elevation."""
    return {
        "ground-toward": (50, 0, 15), "ground-away": (50, 180, 15),
        "under": (50, 90, 40), "mid-away": ((floor + top) / 2, 180, 0),
        "above-side": (top + 500, 90, -12), "above-toward": (top + 500, 0, -10),
    }


def main(outdir, *demos):
    for demo in demos:
        f = demo_field(REPO / "web/soar/demos" / demo)
        lo, hi = f["bmin"], f["bmax"]
        held = Held(None, f["periodic"], False, volume=(
            f["sigma"], f["ice_fraction"], lo, hi, f["z_levels"]))
        middle = [(lo[i] + hi[i]) / 2 for i in range(2)]
        azimuth = f["meta"]["sun"]["azimuth"]
        light = {}
        for sun in (90, 60, 35, 15, 6, 2):
            for name, (z, turn, elevation) in views(lo[2], hi[2]).items():
                light[f"{sun}/{name}"] = render_day(held, ViewState(
                    camera_position=[*middle, z], azimuth=(azimuth + turn) % 360,
                    elevation=elevation, fov=100.0, output_size=SIZE,
                    render_size=SIZE, sun_azimuth=azimuth,
                    sun_elevation=float(sun)), quality="medium",
                    rays=4).astype(np.float32)
        np.savez(Path(outdir) / f"{demo}.npz", **light)


if __name__ == "__main__":
    main(*sys.argv[1:])
