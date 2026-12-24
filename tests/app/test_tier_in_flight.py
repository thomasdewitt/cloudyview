"""The automatic quality tier where a tier turns out slower than expected
(viewer/autotier.js): the start-up probe leaves one it climbed to that misses
the rate, the governor ends a trial that misses it badly within a few frames,
and it leaves a tier that misses it in flight: for the one below, or under
witness at the cheapest by saying so, which in a mode that picks the renderer
gives the field to glimpse (viewer/witnessing.js refuseWitness)."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    globalThis.location = { search: "" };
    const K = await import("SOAR/constants.js");
    const { autotier } = await import("SOAR/viewer/autotier.js");
    const { loop } = await import("SOAR/viewer/loop.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    console.info = () => {};
    const ORDER = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const RATE = K.AUTO_TIER_CADENCE_HOLD_MS;
    const BEAT = 1000 / 60;
    let now = 0;
    performance.now = () => now;

    // A viewer drawing with `kind`, its tiers settled or not.
    const viewer = (kind, tier = "minimal") => ({
      ...autotier, _autoTier: true, qualityTier: tier, tierMeasured: {},
      canvas: {}, _disposed: false, scene: { city: false },
      ui: { notice() {}, allows: () => true },
      _applyTierDefaults() {}, flyRendererPicked() {}, _wake() {},
      renderer: { witnessActive: kind === "witness", qualityTier: tier,
                  rendererKind: kind, screen: {}, cardShared: false,
                  witnessFrameMs: () => null,
                  setQualityTier(t) { this.qualityTier = t; }, keepTier() {} } });

    const out = { order: ORDER, probe: {} };

    // glimpse's probe on a card where Minimal and Low are `dear` times as long
    // without the coarse copies of the field, which are made once a tier that
    // reads them is kept: the tiers drawn, and what was kept with what in hand.
    const copied = (ms, dear) => {
      const v = viewer("glimpse"), kept = [];
      let held = false;
      const timers = [];
      const timeout = globalThis.setTimeout;
      globalThis.setTimeout = (f) => { timers.push(f); return 1; };
      Object.assign(v.renderer, { farCopied: true, keepTier() {
        held = ["minimal", "low"].includes(this.qualityTier);
        kept.push([this.qualityTier, held]); } });
      v._beginAutoTier();
      v._probe.clock = "queue";
      const run = () => { for (let i = 0; i < 200 && v._probe; i++) {
        const t = v.renderer.qualityTier;
        v._probeFrame(ms[t] * (!held && t in { minimal: 1, low: 1 } ? dear : 1)); } };
      run();
      const first = v.qualityTier;
      for (const f of timers.splice(0)) { f(); if (v._probe) v._probe.clock = "queue"; run(); }
      globalThis.setTimeout = timeout;
      return { first, flown: v.qualityTier, kept, measured: v.tierMeasured.glimpse };
    };
    out.copied = {
      // DYCOMS on an M1 at 2560 x 1426, and a card thirty times as fast.
      m1: copied({ minimal: 4.4, low: 14.3, medium: 106, high: 500 }, 1.86),
      fast: copied({ minimal: 0.15, low: 0.48, medium: 3.5, high: 15 }, 1.86) };

    // Every tier under `slow` 1 ms, and `slow` twice what the rate allows.
    for (const kind of ["glimpse", "witness"]) {
      for (const clock of ["queue", "cadence"]) {
        for (const slow of ORDER.slice(1)) {
          const v = viewer(kind), drawn = ["minimal"];
          v._beginAutoTier();
          v._probe.clock = clock;
          v._confirmed = true;      // the verdict as it is, with no second look
          for (let i = 0; i < 200 && v._probe; i++) {
            const tier = v.renderer.qualityTier;
            const ms = tier === slow ? 2 * RATE : 1;
            v._probeFrame(clock === "cadence" ? Math.max(BEAT, ms) : ms);
            if (drawn.at(-1) !== v.renderer.qualityTier) drawn.push(v.renderer.qualityTier);
          }
          out.probe[`${kind} ${clock} ${slow}`] = {
            drawn, flown: v.qualityTier, measured: v.tierMeasured[kind] };
        }
      }
    }

    // A flight with the governor, as the loop feeds it: frames of `ms` each
    // (by tier, where that is a table; by the seconds since the tier was last
    // changed, where an entry is a function) for `seconds`, in flight or not (a
    // held view, a pause). The tiers flown and when witness was refused, in
    // seconds since the start.
    const flight = (stretches, { kind = "witness", tier = "minimal", auto = true } = {}) => {
      const v = viewer(kind, tier);
      const refused = [], tiers = [[0, tier]];
      v.refuseWitness = function (why) {
        refused.push({ at: (now - from) / 1000, why });
        return witnessing.refuseWitness.call(this, why);
      };
      const from = now;
      v._autoTier = auto;
      // The tier above refused already: what is flown is `tier`.
      const arm = () => {
        v._armGovernor();
        if (v._governor) v._governor.refusedUntil[ORDER[ORDER.indexOf(tier) + 1]] = Infinity;
      };
      arm();
      for (const { ms, seconds = 0, still = false, field = false } of stretches) {
        if (field) { v.tierMeasured = {}; arm(); continue; }
        const until = now + seconds * 1000;
        do {
          const of = ms[v.qualityTier] ?? ms;
          const took = typeof of === "function"
            ? of((now - from) / 1000 - tiers.at(-1)[0]) : of;
          now += took;
          if (still) v._governorReset(); else v._governorFrame(took);
          if (v.qualityTier !== tiers.at(-1)[1]) {
            tiers.push([(now - from) / 1000, v.qualityTier]);
          }
        } while (now < until);
      }
      const holds = Object.getOwnPropertyDescriptor(witnessing, "witnessHoldsRate").get.call(v);
      return { refused, holds, flown: v.qualityTier, tiers,
               never: v._governor?.refusedUntil.low === Infinity };
    };
    const SLOW = 1.5 * K.WITNESS_HOLDS_RATE_MS, FINE = 0.8 * K.WITNESS_HOLDS_RATE_MS;
    const many = (n, ...stretches) => Array.from({ length: n }, () => stretches).flat();
    out.seconds = K.WITNESS_MISSES_RATE_SECONDS;
    out.miss = {
      steady: flight([{ ms: SLOW, seconds: 60 }]),
      crawling: flight([{ ms: 8 * K.WITNESS_HOLDS_RATE_MS, seconds: 60 }]),
      nextField: flight([{ ms: SLOW, seconds: 20 }, { field: true }, { ms: SLOW, seconds: 20 }]),
      // 4 s at a time, with what comes between.
      stops: flight(many(3, { ms: SLOW, seconds: 4 }, { ms: 300, seconds: 5, still: true })),
      eased: flight(many(20, { ms: SLOW, seconds: 4 }, { ms: FINE, seconds: 4 })),
      // Never long enough in flight.
      once: flight([{ ms: SLOW, seconds: 4 }, { ms: FINE, seconds: 60 }]),
      held: flight(many(50, { ms: FINE, seconds: 2 }, { ms: 400, seconds: 8, still: true })),
      glances: flight(many(50, { ms: SLOW, seconds: 1 }, { ms: 30, seconds: 1, still: true })),
      stall: flight(many(30, { ms: FINE, seconds: 4 }, { ms: 5000 })),
      // Over what the probe's frame must be under for witness to be given,
      // and under the line it is refused at.
      between: flight([{ ms: 0.98 * K.WITNESS_HOLDS_RATE_MS, seconds: 60 }]),
      // Away for an hour in the middle of a slow window.
      away: flight([{ ms: SLOW, seconds: 5 }, { ms: 3600e3 }, { ms: SLOW, seconds: 1.5 }]),
      // Not the governor's to say.
      glimpse: flight([{ ms: SLOW, seconds: 60 }], { kind: "glimpse" }),
      above: flight([{ ms: 0.98 * RATE, seconds: 60 }], { tier: "low" }),
      byHand: flight([{ ms: SLOW, seconds: 60 }], { auto: false }),
    };

    // Low on a card that holds it in one view and is far from it in another,
    // where Minimal is good in both.
    const LIGHT = { minimal: 17, low: 35 };
    const HEAVY = { minimal: 17, low: 1.8 * K.GOVERNOR_BAD_MISS * RATE };
    const CRAWL = { minimal: 17, low: 6 * K.GOVERNOR_BAD_MISS * RATE };
    const low = { tier: "low" };
    out.cooldown = K.GOVERNOR_RETRY_COOLDOWN_MS / 1000;
    out.down = {
      dips: flight([...many(3, { ms: LIGHT, seconds: 90 }, { ms: HEAVY, seconds: 12 }),
                    { ms: LIGHT, seconds: 90 }], low),
      lasting: flight([{ ms: HEAVY, seconds: 400 }], low),
      crawling: flight([{ ms: CRAWL, seconds: 20 }], low),
      // Medium far from the rate, and Low too; and Medium alone.
      twice: flight([{ ms: { ...HEAVY, medium: 400 }, seconds: 20 }], { tier: "medium" }),
      once: flight([{ ms: { ...LIGHT, medium: 400 }, seconds: 20 }], { tier: "medium" }),
      passing: flight([{ ms: HEAVY, seconds: 5 }, { ms: LIGHT, seconds: 60 }], low),
      // Over the rate by less than a trial is ended early for.
      byLittle: flight([{ ms: { minimal: 17, low: 1.05 * RATE }, seconds: 20 }], low),
      // Low held first, then refuted for as long as it is asked.
      heldThenLasting: flight([{ ms: LIGHT, seconds: 20 }, { ms: HEAVY, seconds: 900 },
                               { ms: LIGHT, seconds: 600 }], low),
      heldThenHours: flight([{ ms: LIGHT, seconds: 20 }, { ms: HEAVY, seconds: 3600 }], low),
      // Back for a while between two such views.
      glimpse: flight([{ ms: { minimal: SLOW, low: 2 * SLOW }, seconds: 20 }],
                      { ...low, kind: "glimpse" }),
      heldAgain: flight([{ ms: LIGHT, seconds: 20 }, { ms: HEAVY, seconds: 300 },
                         { ms: LIGHT, seconds: 300 }, { ms: HEAVY, seconds: 200 }], low),
    };
    // Low good for so many seconds each time it is flown, and then just over
    // the limit.
    const goodFor = (seconds) => flight([{ seconds: 1300,
      ms: { minimal: 17, low: (since) => since < seconds ? 35 : 1.05 * RATE } }], low);
    out.line = { on: goodFor(8), lasting: goodFor(20) };
    // What a tier that has held is marked by, which lifts its refusal.
    out.held = Object.fromEntries(["glimpse", "witness"].map((kind) => {
      const v = viewer(kind, "low");
      v._armGovernor();
      for (let i = 0; i < 400; i++) { now += 30; v._governorFrame(30); }
      return [kind, Object.keys(v._governor.held)];
    }));

    // The same at Low through the page's own frame loop, which is what keeps
    // from the governor all that is no flight. What the loop needs besides is
    // stood in for, and draws nothing.
    globalThis.window = { devicePixelRatio: 1 };
    const looping = (kind, tier) => {
      const v = { ...loop, ...viewer(kind, tier),
        stop: false, _raf: null, _loopGeneration: 0, _lastSignature: null, _probe: null,
        _confirmTimer: null, frameIndex: 0, sceneTime: 0, recorder: {}, scene: {},
        camera: { at: 0, position: [0, 0, 0], constrain() {}, signature() { return `${this.at}`; },
                  move(dt) { if (!v.still) this.at += dt; } },
        canvas: { clientWidth: 8, clientHeight: 8 },
        context: { getCurrentTexture: () => ({ createView() {} }) },
        // The card finishes every frame at once (test_frames_out.py has one that does not).
        _countFrameOut() {},
        _aeTick() {}, _iceTick() {} };
      v.ui.drawStats = () => {};
      Object.assign(v.renderer, { witness: {}, setCameraMoving() {}, holdTick() {},
                                  presentLast() {},
                                  drawFrame: async () => {
                                    if (v._preparingGlimpse) out.preparing.drawn += 1;
                                    return true; } });
      return v;
    };
    const looped = async (stretches) => {
      let asked = null;
      globalThis.requestAnimationFrame = (f) => { asked = f; return 1; };
      globalThis.cancelAnimationFrame = () => { asked = null; };
      const v = looping("witness", "low");
      v._armGovernor();
      v._governor.refusedUntil.medium = Infinity;
      v._startLoop();
      const drawn = ["low"];
      for (const { ms, seconds = 0, still = false, capturing = false, filling = false,
                   preparing = false } of stretches) {
        Object.assign(v, { still, _capturing: capturing, _preparingGlimpse: preparing ? {} : null });
        v.renderer.cardShared = filling;
        const until = now + seconds * 1000;
        do {
          now += ms[v.qualityTier] ?? ms;
          await asked();
          if (drawn.at(-1) !== v.qualityTier) drawn.push(v.qualityTier);
        } while (now < until);
      }
      return drawn;
    };
    out.preparing = { drawn: 0 };
    out.looped = {
      flown: await looped([{ ms: HEAVY, seconds: 20 }]),
      held: await looped(many(5, { ms: LIGHT, seconds: 2 }, { ms: HEAVY, seconds: 12, still: true })),
      filling: await looped([{ ms: HEAVY, seconds: 20, filling: true }]),
      preparing: await looped([{ ms: HEAVY, seconds: 20, preparing: true }]),
      capture: await looped([{ ms: LIGHT, seconds: 4 }, { ms: HEAVY, seconds: 60, capturing: true },
                             { ms: LIGHT, seconds: 4 }]),
      captureInHeavy: await looped([{ ms: HEAVY, seconds: 4 }, { ms: HEAVY, seconds: 60, capturing: true },
                                    { ms: HEAVY, seconds: 0.5 }]),
      away: await looped([{ ms: HEAVY, seconds: 4 }, { ms: 3600e3 }, { ms: HEAVY, seconds: 0.5 }]),
    };

    // The probe's clock at the start of a flight: the card at work of the app's
    // for `busy` frames, each wait for its queue 40 ms, and none once it is idle.
    const clocked = async (busy) => {
      let asked = null, waits = 0;
      globalThis.requestAnimationFrame = (f) => { asked = f; return 1; };
      const v = looping("witness", "minimal");
      v.device = { queue: { async onSubmittedWorkDone() {
        waits += 1;
        if (v.renderer.cardShared) now += 40; } } };
      v._beginAutoTier();
      v.renderer.cardShared = true;
      v._startLoop();
      for (let i = 0; i < busy; i++) { now += BEAT; await asked(); }
      const meanwhile = { waits, clock: v._probe.clock, tier: v.renderer.qualityTier };
      v.renderer.cardShared = false;
      now += BEAT;
      await asked();
      return { meanwhile, clock: v._probe.clock };
    };
    out.clocked = await clocked(20);

    // A minute at Minimal on the beat, its frame `card` ms on the card by a
    // clock that reads the queue or one that does not; every tier holds.
    const climbs = (card, clock = "queue", kind = "witness") => {
      const v = viewer(kind);
      v._probeClockVerdict = { clock, overheadMs: 0 };
      v.renderer.witnessFrameMs = () => (v.qualityTier === "minimal" ? card : card && 1000);
      v._armGovernor();
      for (let i = 0; i < 3600; i++) { now += BEAT; v._governorFrame(BEAT); }
      return v.qualityTier;
    };
    const FITS = K.AUTO_TIER_TARGET_MS / K.WITNESS_COST_RATIO_TO_NEXT.minimal;
    out.worth = {
      room: climbs(0.95 * FITS), none: climbs(1.05 * FITS), untimed: climbs(null),
      noClock: climbs(1.05 * FITS, "cadence"),
    };

    // Low on trial from Minimal, its frames as given, the last one again for
    // as long as it takes: the frames to the verdict, and the verdict.
    const trial = (kind, frames) => {
      const v = viewer(kind, "low");
      v._armGovernor();
      v._governor.trialFrom = "minimal";
      let n = 0;
      while (v._governor.trialFrom && n < 1000) {
        const ms = frames[Math.min(n, frames.length - 1)];
        n += 1;
        now += ms;
        v._governorFrame(ms);
      }
      return { n, flown: v.qualityTier, strikes: v._governor.refusals.low ?? 0 };
    };
    const BAD = K.GOVERNOR_BAD_MISS * RATE;
    out.bad = { frames: K.GOVERNOR_BAD_MISS_FRAMES, warmup: K.GOVERNOR_WARMUP_FRAMES,
                full: K.GOVERNOR_MIN_FRAMES };
    out.trial = {};
    for (const kind of ["glimpse", "witness"]) {
      out.trial[kind] = {
        badly: trial(kind, [1.1 * BAD]),
        byLittle: trial(kind, [0.9 * BAD]),
        // Good for a while, then bad.
        turned: trial(kind, [...Array(20).fill(30), 1.1 * BAD]),
        // One frame short of enough, then good ones.
        hitch: trial(kind, [30, 30, ...Array(K.GOVERNOR_BAD_MISS_FRAMES - 1).fill(1.1 * BAD), 30]),
      };
    }
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def js():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_governor_tries_only_what_the_cards_own_time_allows(js):
    """A frame on the beat may fill it or a tenth of it. Where the card's time
    is read, a tier it says will miss the rate is never flown; where it is
    not, the trial decides, as before."""
    assert js["worth"] == {"room": "low", "none": "minimal",
                           "untimed": "high", "noClock": "high"}


def test_only_a_tier_that_is_kept_has_the_far_copies_and_is_judged_with_them(js):
    """Judged without its coarse copies of the field, Minimal on an M1 says
    that Low would miss the rate. It is kept, they are made, and the second look
    is a look at what is flown: Low. A card that never keeps a tier that reads
    them is never told to make any."""
    m1, fast = js["copied"]["m1"], js["copied"]["fast"]
    assert m1["first"] == "minimal" and m1["flown"] == "low"
    assert m1["kept"] == [["minimal", True], ["low", True]]
    assert m1["measured"]["ms"] == pytest.approx(14.3)
    assert m1["measured"]["farCopied"] is True
    assert fast["flown"] == "high" and fast["kept"] == [["high", False]]


def test_the_probes_clock_is_tried_on_an_idle_card(js):
    """Glimpse's light goes on being made once the flight is open, and a wait
    for the queue is then a wait for that: the clock is chosen after it."""
    got = js["clocked"]
    assert got["meanwhile"] == {"waits": 0, "clock": None, "tier": "minimal"}
    assert got["clock"] == "queue"


@pytest.mark.parametrize("slow", ["low", "medium", "high"])
@pytest.mark.parametrize("clock", ["queue", "cadence"])
@pytest.mark.parametrize("kind", ["glimpse", "witness"])
def test_the_probe_leaves_a_tier_that_misses_the_rate(js, kind, clock, slow):
    """A climb on the queue's clock rests on a prediction, from ratios that
    were measured on other cards and fields, and can land on a tier that is
    far over the rate. Nothing later puts that right: the governor steps back
    from its own climbs only. So the probe goes back to the tier below, which
    held, and says what that one measured."""
    order = js["order"]
    below = order[order.index(slow) - 1]
    got = js["probe"][f"{kind} {clock} {slow}"]
    assert got["drawn"] == order[:order.index(slow) + 1] + [below]
    assert got["flown"] == below
    assert got["measured"]["tier"] == below and got["measured"]["clock"] == clock
    assert got["measured"]["ms"] == pytest.approx(1 if clock == "queue" else 1000 / 60)


def test_witness_that_stays_too_slow_is_refused_once(js):
    """At the cheapest tier, after so many seconds of flight over the rate
    (up to one window of it more, 3 s at the most here), and then not again
    on the field: the answer stays no. The next field starts afresh."""
    for flown in ("steady", "crawling"):
        got = js["miss"][flown]
        assert len(got["refused"]) == 1 and got["holds"] is False, flown
    assert js["seconds"] <= js["miss"]["steady"]["refused"][0]["at"] <= js["seconds"] + 3
    assert "ms a frame in flight" in js["miss"]["steady"]["refused"][0]["why"]
    # 30 frames of a third of a second are a window of 10 s.
    assert js["miss"]["crawling"]["refused"][0]["at"] <= 11
    assert len(js["miss"]["nextField"]["refused"]) == 2


def test_a_stop_does_not_excuse_a_slow_flight(js):
    """What is flown over the rate adds up over the stops between, and the
    stops themselves, whose frames climb the hold ladder and are long on
    purpose, count for nothing. A window that held the rate wipes it out."""
    assert len(js["miss"]["stops"]["refused"]) == 1
    assert js["miss"]["eased"]["refused"] == []


@pytest.mark.parametrize("flown", ["once", "held", "glances", "stall", "between", "away"])
def test_what_is_no_slow_flight_refuses_nothing(js, flown):
    """One slow passage; held views; moves too short to judge; a frame of
    5 s now and then; a flight just inside the rate, which witness would not
    be given for; an hour away in the middle of a slow window."""
    assert js["miss"][flown]["refused"] == []


@pytest.mark.parametrize("flown", ["glimpse", "above", "byHand"])
def test_nothing_else_is_refused_or_left(js, flown):
    """glimpse has nothing below the cheapest. Above it a tier just inside the
    rate is kept, and one picked by hand has no governor."""
    assert js["miss"][flown]["refused"] == []
    assert len(js["miss"][flown]["tiers"]) == 1


def test_a_tier_left_in_a_heavy_view_comes_back(js):
    """witness at a tier far from the rate steps down one after so many
    seconds of it, and the tier is tried again once the cooldown has passed
    and kept where it holds, after the third dip as after the first: it held
    most of the flight."""
    moves = js["down"]["dips"]["tiers"][1:]
    assert [tier for _, tier in moves] == ["minimal", "low"] * 3
    for (left, _), (back, _), began in zip(moves[::2], moves[1::2], (90, 192, 294)):
        assert js["seconds"] - 1 <= left - began <= js["seconds"] + 3
        assert js["cooldown"] <= back - left <= js["cooldown"] + 3
    assert not js["down"]["dips"]["never"]
    assert js["down"]["dips"]["refused"] == []


def test_a_tier_is_left_at_the_limit_a_trial_must_hold(js):
    """Not at the trial's early end, twice that: a tier over the rate by a
    twentieth would fail its trial, so it is not flown on either."""
    (_, _), (left, tier) = js["down"]["byLittle"]["tiers"]
    assert tier == "minimal" and left <= js["seconds"] + 3


def waits(got, low="low"):
    """Seconds from each time `low` was left to the next time it was tried."""
    moves = got["tiers"][1:]
    return [back - left for (left, down), (back, up) in zip(moves[::2], moves[1::2])
            if up == low]


def test_a_tier_that_held_waits_in_a_heavy_view_and_comes_back(js):
    """After 20 s of holding the rate, 15 min of a view that Low is far from
    the rate in: it is tried again after the cooldown, and then after 1, 2, 4
    and 8 of them, each failed trial doubling the wait. The last finds the
    view light again, and Low stays."""
    got, wait = js["down"]["heldThenLasting"], js["cooldown"]
    assert got["flown"] == "low" and not got["never"] and got["refused"] == []
    assert waits(got) == pytest.approx([wait, wait, 2 * wait, 4 * wait, 8 * wait], abs=3)


def test_the_wait_grows_to_eight_cooldowns_and_no_more(js):
    got = waits(js["down"]["heldThenHours"])
    assert len(got) >= 8
    assert got[4:] == pytest.approx([8 * js["cooldown"]] * len(got[4:]), abs=3)


def test_a_trial_that_holds_starts_the_waits_over(js):
    """The second heavy view is met with the first wait, not with the one the
    first view had come to."""
    got = js["down"]["heldAgain"]
    assert waits(got)[:4] == pytest.approx([js["cooldown"] * n for n in (1, 1, 2, 4)], abs=3)
    assert waits(got)[4:6] == pytest.approx([js["cooldown"]] * 2, abs=3)


def stays(got, low="low"):
    """Seconds each climb onto `low` lasted."""
    moves = got["tiers"][1:]
    return [left - up for (up, tier), (left, _) in zip(moves[1::2], moves[2::2]) if tier == low]


def test_a_tier_on_the_limit_is_tried_less_and_less(js):
    """It holds its trial and misses soon after, as High does in the replayed
    cruise where its median is just over the limit: up for 16 s at most. That
    was a climb a minute for as long as the flight went on. The first time it
    is left it was the probe's tier, and no climb has failed."""
    got, wait = js["line"]["on"], js["cooldown"]
    assert all(13 < stay < 18 for stay in stays(got))
    assert waits(got) == pytest.approx([wait, wait, 2 * wait, 4 * wait, 8 * wait], abs=3)
    assert not got["never"] and got["refused"] == []


def test_a_tier_up_for_longer_than_that_comes_back_each_minute(js):
    """28 s at a time, the least of the stays that were of use in the replays:
    no climb of these has failed, however many there are."""
    got = js["line"]["lasting"]
    assert all(25 < stay < 29 for stay in stays(got))
    assert len(waits(got)) >= 12
    assert waits(got) == pytest.approx([js["cooldown"]] * len(waits(got)), abs=3)


def test_a_tier_that_has_held_the_rate_is_marked(js):
    assert "low" in js["held"]["glimpse"] and "low" in js["held"]["witness"]


def test_glimpse_steps_down_but_refuses_no_renderer(js):
    """At a tier too slow it leaves for the one below, and at the cheapest it
    flies on: there is no other renderer to leave for."""
    got = js["down"]["glimpse"]
    assert got["tiers"][1][1] == "minimal"
    assert got["flown"] == "minimal" and got["refused"] == []


def test_a_heavy_view_that_lasts_ends_by_the_trials(js):
    """Where the tier has never held the rate on this field: stepped down
    from once, then two trials that fail, and it is refused for the field."""
    got = js["down"]["lasting"]
    assert [tier for _, tier in got["tiers"]] == ["low"] + ["minimal", "low"] * 2 + ["minimal"]
    assert got["never"] and got["tiers"][-1][0] < 3 * js["cooldown"]
    assert got["refused"] == [], "Minimal holds the rate there"


def test_it_steps_down_one_tier_at_a_time(js):
    assert [tier for _, tier in js["down"]["once"]["tiers"]] == ["medium", "low"]
    assert [tier for _, tier in js["down"]["twice"]["tiers"]] == ["medium", "low", "minimal"]


def test_frames_of_half_a_second_do_not_take_a_whole_window(js):
    """30 frames of them would be a quarter of a minute."""
    (_, _), (left, tier) = js["down"]["crawling"]["tiers"]
    assert tier == "minimal" and left <= js["seconds"] + 2


def test_a_heavy_view_flown_through_leaves_no_tier(js):
    assert js["down"]["passing"]["tiers"] == [[0, "low"]]


def test_witness_draws_while_glimpse_s_light_is_made(js):
    """Every frame of the 20 s, at 150 ms each."""
    assert js["preparing"]["drawn"] >= 100


@pytest.mark.parametrize("what", ["held", "filling", "preparing", "capture", "captureInHeavy", "away"])
def test_what_is_no_flight_leaves_no_tier(js, what):
    """A held view, whose ladder's frames are long on purpose; frames that
    share the card with witness's grid being filled, or with glimpse's light
    being made for the change to it; a capture a minute long,
    from a light view and in the middle of a heavy one; and an hour away from
    the tab in a heavy view. The same frames flown are left."""
    assert js["looped"]["flown"] == ["low", "minimal"]
    assert js["looped"][what] == ["low"]


@pytest.mark.parametrize("kind", ["glimpse", "witness"])
def test_a_trial_that_misses_badly_ends_early(js, kind):
    """So many frames in a row each far over the rate's limit are answer
    enough; a tier that misses by less is flown the whole window, as before.
    Either way it is stepped back from, with a strike."""
    bad, got = js["bad"], js["trial"][kind]
    back = {"flown": "minimal", "strikes": 1}
    assert got["badly"] == {"n": bad["warmup"] + bad["frames"], **back}
    assert got["byLittle"] == {"n": bad["warmup"] + bad["full"], **back}
    assert got["turned"] == {"n": 20 + bad["frames"], **back}


@pytest.mark.parametrize("kind", ["glimpse", "witness"])
def test_a_hitch_does_not_end_a_trial(js, kind):
    """A few bad frames among good ones: Low has held, and the climb goes on."""
    assert js["trial"][kind]["hitch"]["strikes"] == 0
    assert js["trial"][kind]["hitch"]["flown"] == "high"


def test_a_tier_picked_keeps_the_exposure_the_meter_found():
    """Back at the default the picture is too bright until it is metered again.
    One set by hand is an Advanced setting, which a preset resets; and Minimal
    has no meter, so it takes the default."""
    script = """
      globalThis.location = { search: "" };
      const K = await import("SOAR/constants.js");
      const { settings } = await import("SOAR/viewer/settings.js");
      const { exposure } = await import("SOAR/viewer/exposure.js");
      const out = { normal: K.DEFAULT_EXPOSURE };
      const pick = (tier, auto, byHand) => {
        const v = { renderer: { setQualityTier() {}, resetAccumulation() {} }, exposure: 2.5,
                    _byHand: new Set(byHand), _wake() {} };
        for (const m of [settings, exposure]) {
          Object.defineProperties(v, Object.getOwnPropertyDescriptors(m));
        }
        v._applyTierDefaults = () => {};
        v.autoExposure = auto;
        v.setQualityTier(tier);
        return v.exposure;
      };
      out.metered = pick("high", true, ["haze"]);
      out.hand = pick("high", false, ["autoExposure"]);
      out.minimal = pick("minimal", true, []);
      console.log(JSON.stringify(out));
    """.replace("SOAR", SOAR.as_uri())
    ran = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    got = json.loads(ran.stdout)
    assert got == {"normal": got["normal"], "metered": 2.5,
                   "hand": got["normal"], "minimal": got["normal"]}
