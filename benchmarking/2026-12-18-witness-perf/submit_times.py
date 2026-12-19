#!/usr/bin/env python
"""How long each submit of a run of tier_profile.py takes on the card.

    python submit_times.py [--over SECONDS] -- <tier_profile.py's arguments>

Every queue.submit of the Python host is followed here by a wait for the
card to finish it, and the time from the submit to the end of the wait is
put down under the function of cloudyview/soar that made the submit. A
driver resets the device under a job of some 2 s (results.md, the top), so
the column to read is the longest submit of each function. The waits make
the run slower than it is and the times are a submit's own: nothing else
is on the queue while it runs.

A submit that loses the device ends the run with wgpu's error; the last
line printed before it (--live) names the submit.
"""
import argparse
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--over", type=float, default=0.25,
                    help="print each submit longer than this as it ends, s")
    ap.add_argument("--live", action="store_true",
                    help="print every submit as it begins")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

    import wgpu
    import wgpu.backends.wgpu_native as native

    import tier_profile
    from cloudyview.soar import lightbake

    inner = native.GPUQueue.submit
    fences = {}
    main_thread = threading.main_thread()
    times = defaultdict(list)
    t0 = time.perf_counter()

    def caller() -> str:
        f = sys._getframe(2)
        first = None
        while f is not None:
            name = f.f_code.co_filename
            here = f"{Path(name).name}: {f.f_code.co_name}"
            if "/cloudyview/soar/" in name:
                return here
            if first is None and "/wgpu/" not in name:
                first = here
            f = f.f_back
        return first

    def submit(self, buffers):
        # The host's own reads are made on a thread of their own
        # (lightbake.read_waiting) and are the waits, not the work.
        if threading.current_thread() is not main_thread:
            return inner(self, buffers)
        who = caller()
        if args.live:
            print("%8.2f  %s begins" % (time.perf_counter() - t0, who),
                  file=sys.stderr, flush=True)
        device = self._device
        if id(device) not in fences:
            fences[id(device)] = device.create_buffer(
                size=4, usage=wgpu.BufferUsage.COPY_SRC)
        t = time.perf_counter()
        out = inner(self, buffers)
        lightbake.read_waiting(self, fences[id(device)])
        took = time.perf_counter() - t
        times[who].append(took)
        if took > args.over:
            print("%8.2f  %s: %.3f s" % (time.perf_counter() - t0, who, took),
                  file=sys.stderr, flush=True)
        return out

    native.GPUQueue.submit = submit
    sys.argv = [str(HERE / "tier_profile.py"), *rest]
    try:
        tier_profile.main()
    finally:
        print("\n%-44s %7s %9s %9s %9s" % ("submits of", "count", "longest",
                                           "median", "total"))
        for who, ts in sorted(times.items(), key=lambda kv: -max(kv[1])):
            ts = sorted(ts)
            print("%-44s %7d %8.3fs %8.3fs %8.2fs"
                  % (who, len(ts), ts[-1], ts[len(ts) // 2], sum(ts)))


if __name__ == "__main__":
    main()
