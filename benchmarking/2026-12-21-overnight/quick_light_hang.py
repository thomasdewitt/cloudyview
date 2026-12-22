"""Make the quick light over and over until the card hangs, or for --seconds.

Whole lights, the sun turned a little from one to the next, or with --loop one
light and then only the named passes of it again and again, which finds a pass
that hangs much sooner (quick-light.md, "What hung the card").

    uv run --extra dev python benchmarking/2026-12-21-overnight/quick_light_hang.py \\
        --demos web/soar/demos --demo congestus --seconds 25 --loop ql_grid

A job that has not ended in 5 s counts as hung, and the program stops at once,
which frees the card. Exit code 3. The kernel log then has an NVRM Xid 109.
Nothing else that matters should be running on the card.
"""

import argparse
import os
import time
from pathlib import Path

import quick_light_score as score
from cloudyview.soar import lightbake
from cloudyview.soar.quicklight import QuickLight

HUNG_S = 5.0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--demo", default="congestus")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--loop", nargs="*", default=[], metavar="PASS")
    a = p.parse_args()
    f = score.demo_light.demo_field(a.demos / a.demo)
    held = score.held(f)
    elevation, haze = score.CASES["A"]
    whole, state = QuickLight._run, dict(lights=0, rounds=0, since=None)

    def run(self, passes, *args):
        whole(self, passes, *args)
        if not (a.loop and state["lights"]):
            return
        some = [q for q in passes if q.entry in a.loop]
        if not some:
            raise SystemExit(f"no pass is named {a.loop}")
        state["since"] = time.perf_counter()
        while time.perf_counter() - state["since"] < a.seconds:
            whole(self, some, *args)
            state["rounds"] += 1
    QuickLight._run = run

    def told(what):
        print(f"{a.demo} {' '.join(a.loop) or 'whole lights'}: {what} after "
              f"{state['lights']} lights, {state['rounds']} rounds, "
              f"{time.perf_counter() - state['since']:.1f} s", flush=True)

    state["since"] = time.perf_counter()
    while time.perf_counter() - state["since"] < a.seconds:
        try:
            held.quick_march(
                sun_azimuth=f["meta"]["sun"]["azimuth"] + 0.7 * state["lights"],
                sun_elevation=elevation, haze=haze, tau_divisor=2)
        except RuntimeError as e:
            told(f"HUNG ({e})")
            os._exit(3)                     # not by way of the lost device
        state["lights"] += 1
        lightbake.WAIT_LIMIT_S = HUNG_S     # the first has programs to build
    told("no hang")


if __name__ == "__main__":
    main()
