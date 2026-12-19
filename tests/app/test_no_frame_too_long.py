"""No tier the app tries by itself under witness may hold the card near 2 s.

A driver resets the card under a job that has run that long, and the page is
lost (benchmarking/2026-12-18-witness-perf/results.md). So each climb, the
probe's on either clock and the governor's in flight, needs the tier below,
as measured, to put the next one under WITNESS_TRY_MAX_MS at the most it can
cost; and the held view's ladder reckons its rungs the same way.
"""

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
        canvas: {}, _confirmed: true, _disposed: false, ui: { notice() {}, allows: () => true },
        _applyTierDefaults() {}, flyRendererPicked() {}, _wake() {},
        renderer: { witnessActive: kind === "witness", rendererKind: kind, qualityTier: "minimal",
                    setQualityTier(t) { this.qualityTier = t; } },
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
    const ladder = (tier) => {
      const r = Object.create(Renderer.prototype);
      r._rendererKind = "witness";
      r.qualityTier = tier;
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = K.QUALITY_PRESETS[tier].holdRenderScale;
      r._buildHoldLadder();
      return r._holdLadder.map((rung) => rung.costRatio);
    };
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const ratios = () => Object.fromEntries(order.slice(1).map(
      (t, i) => [t, K.witnessTierCostAtMost(order[i], t)]));
    const out = { max: K.WITNESS_TRY_MAX_MS, holdMax: K.HOLD_MAX_FRAME_MS, order,
                  shipped: ratios(), shippedLadder: ladder("minimal") };
    const all = (kind, cost) => ({ queue: probe("queue", kind, cost),
                                   cadence: probe("cadence", kind, cost),
                                   governor: governor(kind, cost) });
    // The Radeon 610M, Chrome, DYCOMS: ms a frame, Medium and High by the work.
    const radeon = { minimal: 343, low: 1351, medium: 3970, high: 11000 };
    const fast = { minimal: 1, low: 2, medium: 3, high: 6 };
    out.radeon = all("witness", radeon);
    out.fast = all("witness", fast);
    out.queued = Object.fromEntries([1, 2, 3, 4, 5, 6, 7].map(
      (ahead) => [ahead, { radeon: queued(ahead, radeon), fast: queued(ahead, fast) }]));
    // Minimal alone with the distance step: 35 ms, on the beat, below a Low
    // that is still 1351.
    setLod({ minimal: 1.2 });
    const stepped = { ...radeon, minimal: 35 };
    out.lonely = all("witness", stepped);
    out.lonelyLadder = ladder("minimal");
    // The same card and tiers under glimpse: no limit, as before.
    out.glimpse = probe("cadence", "glimpse", { ...stepped, low: 100 });
    // Low with it too: 83 ms, tried, and stepped back from.
    setLod({ low: 1.2 });
    out.both = all("witness", { ...stepped, low: 83 });
    setLod({ minimal: 0.45 });
    try { ratios(); } catch (err) { out.unmeasured = err.message; }
    console.log(JSON.stringify(out));
"""

CLIMBS = ["queue", "cadence", "governor"]


@pytest.fixture(scope="module")
def js():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("climb", CLIMBS)
def test_a_weak_card_stays_at_the_bottom(js, climb):
    assert js["radeon"][climb]["drawn"] == ["minimal"]


@pytest.mark.parametrize("climb", CLIMBS)
def test_a_tier_on_the_beat_does_not_lead_to_one_near_the_limit(js, climb):
    """Minimal holds 30 frames a second, and the Low above it is 1.35 s."""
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


def test_glimpse_climbs_as_before(js):
    assert js["glimpse"] == {"drawn": ["minimal", "low"], "settled": "minimal", "ended": True}


def test_the_tiers_as_they_are_never_stop_a_card_that_holds_60(js):
    """The cadence clock reads no less than the screen's interval: a step
    between two tiers dearer than this would keep every card below it."""
    for tier, ratio in js["shipped"].items():
        assert 1000 / 60 * ratio <= js["max"], tier
    for ratio in js["shippedLadder"]:
        assert 1000 / 60 * ratio <= js["holdMax"]


def test_a_held_view_counts_the_distance_step(js):
    """Held, Minimal samples as High does: without the distance step."""
    plain, stepped = js["shippedLadder"][-1], js["lonelyLadder"][-1]
    assert stepped == pytest.approx(16.3 * plain)
    assert 35 * stepped > js["holdMax"]


def test_an_angle_nobody_has_timed_is_refused(js):
    assert "0.45 degrees" in js["unmeasured"]
