"""No tier the app tries by itself may hold the card near 2 s.

A driver resets the card under a job that has run that long, and the page is
lost (benchmarking/2026-12-18-witness-perf/results.md). So each climb, the
probe's on either clock and the governor's in flight, needs the tier below,
as measured, to put the next one under WITNESS_TRY_MAX_MS at the most it can
cost; and the held view's ladder reckons its rungs the same way.
"""

import json
import math
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

# The Radeon 610M in Chrome, DYCOMS, the tiers as they were on 2026-12-20
# (Minimal at an eighth with a distance step of 1.8 degrees, Low at 0.35 with
# 1.2): ms a frame
# (benchmarking/2026-12-18-witness-perf/results.md, "The tier block").
STEPPED_MINIMAL = 19
STEPPED_LOW = 133
# A card half again as slow at that Minimal: still on the beat, and a Low at
# 0.35 without a distance step can cost it 1.3 s (WITNESS_LOD_SAVES).
SLOW_MINIMAL = 28

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    globalThis.location = { search: "" };
    const K = await import("SOAR/constants.js");
    const { autotier } = await import("SOAR/viewer/autotier.js");
    const { Renderer } = await import("SOAR/renderer.js");
    console.info = () => {};
    const setLod = (lod) => {
      for (const [tier, degrees] of Object.entries(lod)) {
        K.QUALITY_PRESETS[tier].witness.lodDegrees = degrees;
      }
    };
    // A card whose frame at each tier takes COST[tier] ms: every tier drawn.
    const viewer = (kind, cost) => {
      const drawn = [];
      const v = {
        ...autotier, _autoTier: true, qualityTier: "minimal", tierMeasured: {}, drawn,
        canvas: {}, _confirmed: true, _disposed: false, scene: { city: false }, ui: { notice() {}, allows: () => true },
        _applyTierDefaults() {}, flyRendererPicked() {}, _wake() {}, refuseWitness() {},
        renderer: { witnessActive: kind === "witness", rendererKind: kind, qualityTier: "minimal",
                    screen: {},
                    setQualityTier(t) { this.qualityTier = t; }, keepTier() {} },
      };
      v.frame = (feed) => { const t = v.renderer.qualityTier;
                            if (drawn.at(-1) !== t) drawn.push(t);
                            feed.call(v, Math.max(v.beat ?? 0, cost[t])); };
      return v;
    };
    const probe = (clock, kind, cost) => {
      const v = viewer(kind, cost);
      v.beat = clock === "cadence" ? 1000 / 60 : 0;
      v._beginAutoTier();
      v._probe.clock = clock;
      for (let i = 0; i < 100 && v._probe; i++) v.frame(v._probeFrame);
      return { drawn: v.drawn, settled: v.qualityTier, ended: v._probe === null };
    };
    // The cadence clock as a browser gives it that lets `ahead` frames wait
    // for the card: a frame starts on the screen's beat, or when the one
    // `ahead` before it is done; what is read is the time since the last.
    const queued = (ahead, cost) => {
      const v = viewer("witness", cost);
      v._beginAutoTier();
      v._probe.clock = "cadence";
      const done = [];
      let at = 0;
      for (let i = 0; i < 200 && v._probe; i++) {
        const tier = v.renderer.qualityTier;
        if (v.drawn.at(-1) !== tier) v.drawn.push(tier);
        const start = Math.max(at + 1000 / 60, done[i - ahead] ?? 0);
        done.push(Math.max(start, done[i - 1] ?? 0) + cost[tier]);
        v._probeFrame(start - at);
        at = start;
      }
      return { drawn: v.drawn, settled: v.qualityTier, ended: v._probe === null };
    };
    const governor = (kind, cost) => {
      const v = viewer(kind, cost);
      v.beat = 1000 / 60;
      v._armGovernor();
      let now = 0;
      const real = performance.now;
      performance.now = () => now;
      for (let i = 0; i < 1000; i++) { now += 50; v.frame(v._governorFrame); }
      performance.now = real;
      return { drawn: v.drawn, settled: v.qualityTier };
    };
    const ladder = (tier, city = false, kind = city ? "glimpse" : "witness") => {
      const r = Object.create(Renderer.prototype);
      r._rendererKind = kind;
      r.witness = {};
      r.scene = { city, shape: [640, 640, 140] };
      r.reproject = { on: true };
      r.qualityTier = tier;
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = r._tierHoldScale(tier);
      r._buildHoldLadder();
      return r._holdLadder.map((rung) => rung.costRatio);
    };
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const ratios = (farCopied = false) => Object.fromEntries(order.slice(1).map(
      (t, i) => [t, K.witnessTierCostAtMost(order[i], t, farCopied)]));
    const out = { max: K.WITNESS_TRY_MAX_MS, holdMax: K.HOLD_MAX_FRAME_MS, order,
                  saves: K.WITNESS_LOD_SAVES, farSaves: K.WITNESS_FAR_SAVES,
                  copied: ratios(true), worth: K.FAR_COPIED_COST_RATIO_TO_NEXT,
                  copiedLadders: Object.fromEntries(["minimal", "low"].map(
                    (t) => [t, ladder(t, false, "glimpse")])),
                  shipped: ratios(), shippedLadder: ladder("minimal"),
                  city: K.CITY_COST_RATIO_TO_NEXT,
                  cityLadders: order.map((tier) => ladder(tier, true)) };
    const all = (kind, cost) => ({ queue: probe("queue", kind, cost),
                                   cadence: probe("cadence", kind, cost),
                                   governor: governor(kind, cost) });
    // The tiers without a distance step, Minimal at a fifth and Low at 0.35,
    // as they were until 2026-12-20, on the Radeon 610M in Chrome, DYCOMS: ms a
    // frame, Medium and High by the work.
    const shippedLod = Object.fromEntries(order.map(
      (t) => [t, K.QUALITY_PRESETS[t].witness.lodDegrees]));
    const shippedScale = K.QUALITY_PRESETS.minimal.witness.renderScale;
    const shippedLow = K.QUALITY_PRESETS.low.witness.renderScale;
    setLod({ minimal: 0, low: 0 });
    out.plainLadder = ladder("minimal");
    out.lowLadder = (setLod(shippedLod), ladder("low"));
    setLod({ minimal: 0, low: 0 });
    K.QUALITY_PRESETS.minimal.witness.renderScale = 0.2;
    K.QUALITY_PRESETS.low.witness.renderScale = 0.35;
    const radeon = { minimal: 343, low: 1351, medium: 3970, high: 11000 };
    const fast = { minimal: 1, low: 2, medium: 3, high: 6 };
    out.radeon = all("witness", radeon);
    out.queued = Object.fromEntries([1, 2, 3, 4, 5, 6, 7].map(
      (ahead) => [ahead, { radeon: queued(ahead, radeon), fast: queued(ahead, fast) }]));
    // Minimal alone with its distance step and at its eighth, under the
    // target, below a Low that is still 1351.
    K.QUALITY_PRESETS.minimal.witness.renderScale = shippedScale;
    setLod({ minimal: shippedLod.minimal });
    const stepped = { ...radeon, minimal: STEPPED_MINIMAL };
    out.lonely = all("witness", { ...radeon, minimal: SLOW_MINIMAL });
    out.lonelyLadder = ladder("minimal");
    // Low with its own too: STEPPED_LOW ms, tried, and stepped back from.
    setLod(shippedLod);
    K.QUALITY_PRESETS.low.witness.renderScale = shippedLow;
    out.both = all("witness", { ...stepped, low: STEPPED_LOW });
    out.fast = all("witness", fast);
    setLod({ minimal: 0.45 });
    try { ratios(); } catch (err) { out.unmeasured = err.message; }
    console.log(JSON.stringify(out));
"""

CLIMBS = ["queue", "cadence", "governor"]


@pytest.fixture(scope="module")
def js():
    run = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS.replace("SOAR", SOAR.as_uri())
            .replace("STEPPED_MINIMAL", str(STEPPED_MINIMAL))
            .replace("STEPPED_LOW", str(STEPPED_LOW))
            .replace("SLOW_MINIMAL", str(SLOW_MINIMAL))],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("climb", CLIMBS)
def test_a_weak_card_stays_at_the_bottom(js, climb):
    assert js["radeon"][climb]["drawn"] == ["minimal"]


@pytest.mark.parametrize("climb", CLIMBS)
def test_a_tier_on_the_beat_does_not_lead_to_one_near_the_limit(js, climb):
    """Minimal with its distance step is under the target (28 ms, 36 frames
    a second), and a Low above it without one is 1.35 s."""
    assert js["lonely"][climb]["drawn"] == ["minimal"]
    assert js["lonely"][climb]["settled"] == "minimal"


@pytest.mark.parametrize("climb", ["cadence", "governor"])
def test_a_tier_that_is_only_too_slow_is_tried_and_left(js, climb):
    assert "low" in js["both"][climb]["drawn"]
    assert js["both"][climb]["settled"] == "minimal"


@pytest.mark.parametrize("climb", CLIMBS)
def test_a_fast_card_climbs_to_the_top(js, climb):
    assert js["fast"][climb]["drawn"] == js["order"]
    assert js["fast"][climb]["settled"] == "high"


@pytest.mark.parametrize("ahead", range(1, 8))
def test_frames_waiting_for_the_card_do_not_make_it_look_fast(js, ahead):
    """Until the queue is full the frames start on the beat, whatever the
    card takes over them."""
    queued = js["queued"][str(ahead)]
    assert queued["radeon"] == {"drawn": ["minimal"], "settled": "minimal", "ended": True}
    assert queued["fast"]["settled"] == "high"


def test_no_step_of_the_tiers_as_they_are_is_too_dear_for_every_card(js):
    """The cadence clock reads no less than the screen's interval: a step
    between two tiers, or between two rungs of a held view, dearer than its
    limit at that interval would be refused on every card. This says no
    more than that: a card is held to its own measured frame, and a rung is
    reckoned from the frame on the rung below it."""
    for tier, ratio in [*js["shipped"].items(), *js["copied"].items(),
                        *js["city"].items()]:
        assert 1000 / 60 * ratio <= js["max"], tier
    for ratio in [*js["shippedLadder"], *js["lowLadder"],
                  *js["copiedLadders"]["minimal"], *js["copiedLadders"]["low"],
                  *(r for rungs in js["cityLadders"] for r in rungs)]:
        assert 1000 / 60 * ratio <= js["holdMax"]


def test_a_held_view_counts_the_distance_step(js):
    """Held, Minimal ends sampled as High is, without the distance step it
    flew with, and the ladder counts what that step saved: its rungs
    together are that many times the ladder of a Minimal that flew without
    one. On a card of that Radeon's speed then the rung without it is past the
    cap, at the most it can cost, so the held view settles on the one below,
    with the short distance step."""
    plain, stepped = js["plainLadder"], js["shippedLadder"]
    # Each begins at the flight, sharpens, drops the step (by way of a short
    # one, or nothing, where there was none) and ends with the sea's real
    # facets.
    assert (len(plain), len(stepped)) == (4, 5)
    assert stepped == js["lonelyLadder"]
    assert math.prod(stepped) == pytest.approx(js["saves"]["1.8"] * math.prod(plain))
    assert STEPPED_MINIMAL * math.prod(stepped[:3]) <= js["holdMax"]
    assert STEPPED_MINIMAL * math.prod(stepped[:4]) > js["holdMax"]


def test_a_view_held_from_far_copies_counts_what_they_saved(js):
    """glimpse's Low and Minimal fly longer steps through coarse copies of the
    field, and a held view does without both: its ladder counts both. And no
    step up between tiers is taken to cost less than it was found to."""
    whole = {t: js["copiedLadders"][t] for t in ("minimal", "low")}
    lod, far = js["saves"]["2.4"], js["farSaves"]
    # The scale, the step, the copies, the air's cells and the sea's facets.
    rest = math.prod(js["shippedLadder"]) / js["saves"]["1.8"]
    assert math.prod(whole["minimal"]) == pytest.approx(rest * lod * far["0.6"])
    assert max(whole["low"]) >= lod * far["0.4"] / js["saves"]["0.6"]
    below = dict(zip(js["order"][1:], js["order"]))
    for tier, most in js["copied"].items():
        assert most >= js["worth"][below[tier]] or tier == "high", tier


def test_an_angle_nobody_has_timed_is_refused(js):
    assert "0.45 degrees" in js["unmeasured"]
