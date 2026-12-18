"""Replay auto quality's governor over witness's frames along a flight
(flight_frames.mjs), as it is and with a step-down rule that is not built.

The clock goes frame by frame. A frame's rAF delta is the tier's measured
frame at the camera's place plus a presentation cost, and never under one
vsync at 60 Hz: `delta = max(1000/60, frame + present_ms)`. The camera
moves as camera.js `move` does, `speed * min(delta, 0.1 s)`, along the
flight's line. The governor is viewer/autotier.js `_governorFrame`:

- windows of at least GOVERNOR_MIN_FRAMES deltas and GOVERNOR_MIN_SECONDS,
  after AUTO_TIER_WARMUP_FRAMES_CADENCE frames, reset after every verdict;
- a window holds when its median is at most AUTO_TIER_CADENCE_HOLD_MS;
- holding climbs a rung, on trial; a trial that breaks steps back, and the
  refused rung waits GOVERNOR_RETRY_COOLDOWN_MS (refused for good after two
  strikes).

The step-down rule, as Marigold put it: a median over STEP_DOWN_MS in two
windows running steps down a rung. "plain" leaves the climb rule as it
is; "strike" counts the step-down as a failed trial of the rung left.

A sequence strings flights together, `water:20,opening:20,...` (seconds of
each, the camera back at each flight's start when it begins): a flight
that changes views, at the cost of a jump at each change where a hand
would turn. A flight longer than its line repeats the line.

    uv run python governor_replay.py FRAMES.json [--present-ms 0]
        [--seconds 30] [--sequence water:20,opening:20]
"""

import argparse
import json
import math

# viewer/autotier.js and constants.js, 2026-12-17.
TIERS = ["minimal", "low", "medium", "high"]
WARMUP = 2
MIN_FRAMES = 30
MIN_SECONDS = 1.5
HOLD_MS = 1000 / 30 * 1.25
COOLDOWN_S = 60.0
VSYNC_MS = 1000 / 60
STEP_DOWN_MS = 50.0


def replay(flights, sequence, spacing_m, speed, start, rule, present_ms):
    """Tier changes over a `sequence` of (flight, seconds), from tier
    `start`; `rule` is None (the governor as it is), "plain" or "strike"."""
    bounds = []
    end = 0.0
    for name, secs in sequence:
        bounds.append((end, end + secs, name))
        end += secs
    seconds = end
    seg = 0
    t, s = 0.0, 0.0
    tier = start
    trial_from = None
    refused_until, refusals = {}, {}
    window, frame, started = [], 0, 0.0
    over = 0                     # windows running with the median over STEP_DOWN_MS
    events, deltas = [], []
    while t < seconds:
        while t >= bounds[seg][1]:
            seg += 1
            s = 0.0
        series = flights[bounds[seg][2]]["tiers"][tier]
        i = int(round(s / spacing_m)) % len(series)
        delta = max(VSYNC_MS, series[i] + present_ms)
        deltas.append((t, tier, delta))
        t += delta / 1000
        s += speed * min(delta / 1000, 0.1)
        frame += 1
        if frame <= WARMUP:
            continue
        if not window:
            started = t
        window.append(delta)
        if len(window) < MIN_FRAMES or t - started < MIN_SECONDS:
            continue
        median = sorted(window)[len(window) // 2]
        at = TIERS.index(tier)
        holds = median <= HOLD_MS
        moved = None
        if not holds and trial_from:
            refusals[tier] = refusals.get(tier, 0) + 1
            refused_until[tier] = math.inf if refusals[tier] >= 2 else t + COOLDOWN_S
            moved = (tier, trial_from, "trial broke")
            tier, trial_from = trial_from, None
            over = 0
        elif holds:
            trial_from = None
            nxt = TIERS[at + 1] if at < len(TIERS) - 1 else None
            if nxt and refused_until.get(nxt, 0) <= t:
                moved = (tier, nxt, "held: trial")
                trial_from, tier = tier, nxt
            over = 0
        elif rule:
            over = over + 1 if median > STEP_DOWN_MS else 0
            if over >= 2 and at > 0:
                if rule == "strike":
                    refusals[tier] = refusals.get(tier, 0) + 1
                    refused_until[tier] = (math.inf if refusals[tier] >= 2
                                           else t + COOLDOWN_S)
                moved = (tier, TIERS[at - 1], "stepped down")
                tier = TIERS[at - 1]
                over = 0
        if moved:
            events.append((round(t, 2), round(median, 1), *moved))
        window, frame = [], 0
    return events, deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--present-ms", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--sequence", default=None)
    args = ap.parse_args()
    data = json.load(open(args.frames))
    if args.sequence:
        runs = {args.sequence: [(n, float(x)) for n, x in
                                (part.split(":") for part in args.sequence.split(","))]}
    else:
        runs = {name: [(name, args.seconds)] for name in data["flights"]}
    for label, sequence in runs.items():
        print(f"\n{label}, {args.seconds if not args.sequence else ''} "
              f"{data['size'][0]}x{data['size'][1]}, present {args.present_ms} ms:")
        for rule in (None, "plain", "strike"):
            events, deltas = replay(data["flights"], sequence, data["spacing_m"],
                                    data["speed"], "high", rule, args.present_ms)
            share = {}
            for _, tier, d in deltas:
                share[tier] = share.get(tier, 0) + d
            total = sum(share.values())
            print(f"  {rule or 'as it is'}: {len(events)} moves; time at "
                  + ", ".join(f"{k} {100 * v / total:.0f} %" for k, v in share.items()))
            for e in events:
                print(f"    {e[0]:6.2f} s  median {e[1]:5.1f} ms  {e[2]} -> {e[3]} ({e[4]})")


if __name__ == "__main__":
    main()
