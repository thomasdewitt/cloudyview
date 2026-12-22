"""How long witness's bake takes on the demo fields, and how two versions of it
compare (bake.md).

    uv run --extra dev python bake_time.py [--photons N] [--save DIR] demo...
    uv run --extra dev python bake_time.py --compare DIR_A DIR_B demo...

The first bakes each demo's field at its own sun and prints the walk's time
and the whole bake's. With --save the lights go to DIR, for the second: run it
once on each version of the code. On the second card of this machine, with
VK_LOADER_DRIVERS_SELECT='radeon*' and WGPU_BACKEND_TYPE=Vulkan.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO)]

from cloudyview.soar.lightbake import LUM, BakedLight  # noqa: E402

DEMOS = REPO / "web" / "soar" / "demos"


def bake(names, photons, save):
    import demo_light
    from cloudyview.witness import bake_volume
    print(f"{'':16s} walk (s)  M photons/s  rounds a photon  whole bake (s)")
    for name in names:
        sun = json.loads((DEMOS / name / "meta.json").read_text())["sun"]
        field = demo_light.demo_field(DEMOS / name)
        field.pop("meta")
        t = time.perf_counter()
        light = bake_volume(**field, sun_azimuth=sun["azimuth"],
                            sun_elevation=sun["elevation"], photons=photons)
        whole = time.perf_counter() - t
        s = light.stats["sun"]
        print(f"{name:16s} {s['seconds']:8.2f}  {photons / s['seconds'] / 1e6:11.2f}"
              f"  {s['events'] / photons:15.1f}  {whole:14.1f}", flush=True)
        if save:
            save.mkdir(parents=True, exist_ok=True)
            light.save(save / f"{name}.npz")


def compare(a, b, names):
    """b against a: the sum of each part of the light, and the differences in
    units of the two bakes' own noise (rms 1 for two bakes of one light)."""
    for name in names:
        p, q = (BakedLight.load(d / f"{name}.npz") for d in (a, b))
        print(name)
        for part, old, new, old_se, new_se in (
                ("cells", p.sun, q.sun, p.sun_se, q.sun_se),
                ("grid", p.air_grid, q.air_grid, p.air_grid_se, q.air_grid_se),
                ("profile", p.profile, q.profile, p.profile_se, q.profile_se)):
            x, y = old @ LUM, new @ LUM
            noise = np.hypot(old_se, new_se)
            ok = np.isfinite(x) & np.isfinite(y) & (noise > 0)
            z = (y[ok] - x[ok]) / noise[ok]
            total = y[ok].sum(dtype=np.float64) / x[ok].sum(dtype=np.float64)
            print(f"  {part:8s} sum {total - 1:+.1e}  z rms "
                  f"{np.sqrt(np.mean(z ** 2)):.2f}  noise, new over old "
                  f"{np.sqrt(np.mean(new_se[ok] ** 2) / np.mean(old_se[ok] ** 2)):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("demos", nargs="+")
    ap.add_argument("--photons", type=int, default=10_000_000)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare, a.demos)
    else:
        bake(a.demos, a.photons, a.save)
