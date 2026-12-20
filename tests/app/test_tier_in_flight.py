"""The automatic quality tier where a tier turns out slower than expected
(viewer/autotier.js): the start-up probe leaves one it climbed to that misses
the rate, the governor ends a trial that misses it badly within a few frames,
and it says where witness misses it at the cheapest tier
in flight, which in a mode that picks the renderer gives the field to glimpse
(viewer/witnessing.js refuseWitness)."""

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
      canvas: {}, _disposed: false,
      ui: { notice() {}, allows: () => true },
      _applyTierDefaults() {}, flyRendererPicked() {}, _wake() {},
      renderer: { witnessActive: kind === "witness", rendererKind: kind, qualityTier: tier,
                  setQualityTier(t) { this.qualityTier = t; } } });

    const out = { order: ORDER, probe: {} };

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
    // for `seconds`, in flight or not (a held view, a pause). When witness
    // was refused, in seconds since the start, and how often.
    const flight = (stretches, { kind = "witness", tier = "minimal", auto = true } = {}) => {
      const v = viewer(kind, tier);
      const refused = [];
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
          now += ms;
          if (still) v._governorReset(); else v._governorFrame(ms);
        } while (now < until);
      }
      const holds = Object.getOwnPropertyDescriptor(witnessing, "witnessHoldsRate").get.call(v);
      return { refused, holds, flown: v.qualityTier };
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
      // Away for an hour in the middle of a slow window.
      away: flight([{ ms: SLOW, seconds: 5 }, { ms: 3600e3 }, { ms: SLOW, seconds: 1.5 }]),
      // Not the governor's to say.
      glimpse: flight([{ ms: SLOW, seconds: 60 }], { kind: "glimpse" }),
      above: flight([{ ms: SLOW, seconds: 60 }], { tier: "low" }),
      byHand: flight([{ ms: SLOW, seconds: 60 }], { auto: false }),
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
    out.bad = { frames: K.GOVERNOR_BAD_MISS_FRAMES, warmup: K.AUTO_TIER_WARMUP_FRAMES_CADENCE,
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


@pytest.mark.parametrize("flown", ["once", "held", "glances", "stall", "away"])
def test_what_is_no_slow_flight_refuses_nothing(js, flown):
    """One slow passage; held views; moves too short to judge; a frame of
    5 s now and then; an hour away in the middle of a slow window."""
    assert js["miss"][flown]["refused"] == []


@pytest.mark.parametrize("flown", ["glimpse", "above", "byHand"])
def test_only_witness_at_the_cheapest_tier_is_refused(js, flown):
    """glimpse has nothing below it. A tier above the cheapest is not left by
    this, and a tier picked by hand has no governor."""
    assert js["miss"][flown]["refused"] == []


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
