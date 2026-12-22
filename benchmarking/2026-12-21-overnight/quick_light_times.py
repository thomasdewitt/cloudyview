"""How long the quick light takes to make, and each kind of its passes.

    uv run --extra dev python benchmarking/2026-12-21-overnight/quick_light_times.py \
        --demos DIR [--demo dycoms ...] [--passes]

Per demo, the median of --repeats lights after the first: the light, and all
of it with the grid of the depth toward the sun it is made from, at a texel a
cell (a first light in the app) and at half resolution (cv.glimpse). With
--passes every pass is run by itself, and its kind's time is given over what
its `cost` says (soar/quicklight.py _passes): the jobs are sized by those
costs, so on one card the ratio should be about the same for every kind. Alone
on the card; the Radeon with VK_LOADER_DRIVERS_SELECT='radeon*'
WGPU_BACKEND_TYPE=Vulkan.
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import quick_light_score as score
from cloudyview.soar.quicklight import QuickLight


def one_by_one(spent):
    """QuickLight._run with a job for every pass, its time put in `spent`."""
    whole = QuickLight._run

    def run(self, passes, *args):
        whole(self, passes, *args)     # what a first use costs is not counted
        for p in passes:
            t0 = time.perf_counter()
            whole(self, [p], *args)
            spent[p.entry].append((1000 * (time.perf_counter() - t0), p.cost))
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--demo", nargs="*", default=["dycoms"])
    p.add_argument("--passes", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    for demo in a.demo:
        f = score.demo_light.demo_field(a.demos / demo)
        h = score.held(f)
        sun, (elevation, haze) = f["meta"]["sun"]["azimuth"], score.CASES["A"]

        def light(turn, divisor):
            t0 = time.perf_counter()
            march = h.quick_march(sun_azimuth=sun + turn, sun_elevation=elevation,
                                  haze=haze, tau_divisor=divisor)
            return march.light.stats["sun"]["seconds"], time.perf_counter() - t0
        light(1, 4)
        for divisor in (4, 2):
            made, whole = np.median([light(2 + k, divisor) for k in range(a.repeats)], axis=0)
            print(f"{demo:24s} 1/{divisor} grid: light {made:.2f} s, all {whole:.2f} s", flush=True)
        if a.passes:
            spent, kept = defaultdict(list), QuickLight._run
            QuickLight._run = one_by_one(spent)
            light(9, 4)
            QuickLight._run = kept
            for entry, runs in spent.items():
                ms, cost = np.array(runs).T
                print(f"  {entry:15s} {len(ms):4d} x {np.median(ms):7.2f} ms (most {ms.max():7.2f})"
                      f"  ms / cost {ms.sum() / cost.sum():.3f}", flush=True)


if __name__ == "__main__":
    main()
