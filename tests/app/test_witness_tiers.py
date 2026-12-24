"""witness's tiers (constants.js QUALITY_PRESETS[tier].witness), the grid
of the depth toward the sun each asks of a field (witnessGridDivisor), the
hold ladder and the marches a frame under witness (renderer.js), and the
auto tier's gate by witness's own costs: as decided 2026-12-17 from
Cirrus's study (benchmarking/2026-12-16-witness/results.md, "Witness's
tiers"), measured in the app by
benchmarking/2026-12-17-browser-lighting/tier_frames.mjs."""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

TIERS = ["minimal", "low", "medium", "high"]
# The decided table: render scale, step, ray on, the distance step's angle in
# degrees, the air's cells, grid rule; no near march in any. Each tier at half
# the scale of the one above it (2026-12-21,
# benchmarking/2026-12-21-overnight/sea-and-tiers.md, "The tiers"), with longer
# steps far off and longer cells of the air below High (2026-12-22,
# benchmarking/2026-12-22-lighter-flight/results.md).
DECIDED = {
    "high": (1.0, 1.0, 4.0, 0.3, 0.05, 500, "fit"),
    "medium": (0.5, 1.0, 4.0, 0.6, 0.2, 1500, "half"),
    "low": (0.25, 1.0, 4.0, 1.2, 0.5, 1500, "half"),
    "minimal": (0.125, 1.0, 4.0, 1.8, 0.5, 1500, "small"),
}
# What glimpse flies in their place by day where far cloud is read from coarse
# copies of the field (2026-12-23, benchmarking/2026-12-23-mac/results.md):
# render scale, the distance step, how wide a texel of them may look, both in
# degrees, and the history's scale.
FAR_COPIED = {"low": (0.3, 2.4, 0.4, 0.65), "minimal": (0.125, 2.4, 0.6, 0.375)}
# Settings of "Render scale, still" (the hold scale) a ladder is built for.
HOLDS = [0.1, 0.125, 0.2, 0.25, 0.275, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]
# The demos' fields (voxels a side, as their meta.json gives them).
FIELDS = {
    "DYCOMS": (640, 640, 140),
    "TWP-ICE": (1024, 1024, 206),
    "stratified": (1024, 1024, 300),
    "congestus": (2048, 2048, 385),
    "Utah": (2048, 2048, 495),
}

_JS = textwrap.dedent("""
    import * as K from "%(constants)s";
    import { Renderer } from "%(renderer)s";
    import { escalateQualityTier } from "%(uniforms)s";
    import { MARCH_SETTINGS } from "%(lightmarch)s";

    const INPUT = %(input)s;
    // The real builder under witness: no device, no screen.
    function underWitness(tier, hold = K.QUALITY_PRESETS[tier].holdRenderScale) {
      const r = Object.create(Renderer.prototype);
      r._rendererKind = "witness";
      Object.assign(r, { scene: {}, witness: {} });
      r.qualityTier = tier;
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = hold;
      r._buildHoldLadder();
      return { scale: r._flightRenderScale, ladder: r._holdLadder };
    }
    const divisors = Object.fromEntries(Object.entries(INPUT.fields).map(([name, shape]) => [
      name, Object.fromEntries(INPUT.tiers.map((t) => [
        t, K.witnessGridDivisor(K.QUALITY_PRESETS[t].witness.grid,
                                shape.reduce((a, n) => a * n, 1))]))]));
    const refused = [["fine", 1000], ["fit", 0], ["fit", 2.5]].map(([rule, voxels]) => {
      try { K.witnessGridDivisor(rule, voxels); return null; } catch (err) { return err.message; }
    });
    process.stdout.write(JSON.stringify({
      marchSettings: MARCH_SETTINGS,
      witness: Object.fromEntries(INPUT.tiers.map((t) => [t, K.QUALITY_PRESETS[t].witness])),
      flown: Object.fromEntries([true, false].map((copied) => [copied, Object.fromEntries(
        INPUT.tiers.map((t) => [t, K.tierFlown(t, copied)]))])),
      presets: K.QUALITY_PRESETS,
      still: K.WITNESS_STILL, held: K.WITNESS_HELD, near: K.WITNESS_STILL_NEAR, nearDefault: K.DEFAULT_WITNESS_STILL_NEAR,
      divisors, refused,
      built: Object.fromEntries(INPUT.tiers.map((t) => [t, underWitness(t)])),
      ratios: K.WITNESS_COST_RATIO_TO_NEXT, saves: K.WITNESS_LOD_SAVES,
      seaSaves: K.WITNESS_SEA_SAVES, airSaves: K.WITNESS_AIR_SAVES,
      holdMax: K.HOLD_MAX_FRAME_MS,
      sliders: Object.fromEntries(INPUT.tiers.map((t) => [t, INPUT.holds.map(
        (hold) => ({ hold, flight: K.QUALITY_PRESETS[t].witness.renderScale,
                     ladder: underWitness(t, hold).ladder }))])),
      climbs: INPUT.climbs.map(([tier, ms]) => escalateQualityTier(tier, ms, K.WITNESS_COST_RATIO_TO_NEXT)),
    }));
""")


@pytest.fixture(scope="module")
def js():
    # DYCOMS's opening view, the whole frame at 3840 x 2160 (four times its
    # ms at 1920 x 1080, benchmarking/2026-12-22-lighter-flight/results.md):
    # Minimal, Low and Medium on an RTX 5080; Minimal and Low at 1920 x 1080 on
    # an integrated Radeon; High.
    climbs = [["minimal", 0.72], ["low", 1.7], ["medium", 5.0], ["minimal", 5.6],
              ["low", 17.3], ["high", 1.0]]
    src = _JS % {"constants": (SOAR / "constants.js").as_posix(),
                 "renderer": (SOAR / "renderer.js").as_posix(),
                 "uniforms": (SOAR / "uniforms.js").as_posix(),
                 "lightmarch": (SOAR / "lightmarch.js").as_posix(),
                 "input": json.dumps({"tiers": TIERS, "fields": FIELDS, "climbs": climbs,
                                      "holds": HOLDS})}
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_the_tiers_are_the_decided_ones(js):
    for tier, (scale, step, on, lod, dtau, dz, grid) in DECIDED.items():
        assert js["witness"][tier] == {
            "renderScale": scale, "stepVoxels": step,
            "onStepVoxels": on, "nearVoxels": 0, "lodDegrees": lod,
            "closeAt": 3e-3, "airDtau": dtau, "airDz": dz, "grid": grid,
            "sea": "table", "farDegrees": 0}, tier


def test_only_glimpses_lower_tiers_read_the_far_copies(js):
    """Where far cloud is may be blurred at glimpse's Low and Minimal and
    nowhere else: no tier as witness flies it, no held view, no still."""
    for tier in TIERS:
        plain, copied = js["flown"]["false"][tier], js["flown"]["true"][tier]
        assert plain["witness"] == js["witness"][tier], tier
        if tier not in FAR_COPIED:
            assert copied == plain, tier
            continue
        scale, lod, far, history = FAR_COPIED[tier]
        assert copied["historyScale"] == history, tier
        assert copied["witness"] == {**plain["witness"], "renderScale": scale,
                                     "lodDegrees": lod, "farDegrees": far}, tier
        assert {**copied, "witness": 0, "historyScale": 0} \
            == {**plain, "witness": 0, "historyScale": 0}, tier
    assert js["held"]["farDegrees"] == js["still"]["farDegrees"] == 0


def test_every_tier_names_every_setting_of_the_march(js):
    """A tier's witness block is the march's settings (lightmarch.js
    MARCH_SETTINGS, which witnessscreen.js hands to the march by that list)
    and renderScale and grid, no more and no fewer: a setting missing
    from one tier fails here, not first in a browser."""
    assert js["marchSettings"] == ["stepVoxels", "nearVoxels", "onStepVoxels",
                                   "lodDegrees", "closeAt", "airDtau",
                                   "airDz", "sea", "farDegrees"]
    want = sorted(js["marchSettings"] + ["renderScale", "grid"])
    for tier in TIERS:
        assert sorted(js["witness"][tier]) == want, tier
    assert sorted(js["still"]) == want


def test_the_field_decides_the_grid_as_the_study_says(js):
    """DYCOMS, TWP-ICE and stratified take the full grid at High, congestus
    and Utah the half; Medium and Low take the half everywhere, and Minimal a
    quarter on congestus and Utah only."""
    big = {"congestus", "Utah"}
    for name in FIELDS:
        got = js["divisors"][name]
        assert got["high"] == (2 if name in big else 1), name
        assert got["medium"] == got["low"] == 2, name
        assert got["minimal"] == (4 if name in big else 2), name
    assert all(m and "witness's grid" in m for m in js["refused"])


def test_under_witness_a_tier_flies_at_its_own_scale(js):
    for tier, (scale, *_rest) in DECIDED.items():
        built = js["built"][tier]
        assert built["scale"] == scale, tier
        assert built["ladder"][0]["scale"] == scale, tier
        assert built["ladder"][0]["witness"] == js["witness"][tier], tier


def test_a_held_view_keeps_the_tiers_grid(js):
    """The hold ladder samples as its rungs say, on the tier's own grid: a
    held view is not worth filling the grid again for. A rung is sharper
    than the one below it, or as sharp with a shorter distance step or with
    real facets on the sea, one of the three at a time, and is priced at the
    most it can cost over the one below: the pixels, the steps, what the
    distance step and the longer cells of the air it drops saved, and what the
    sea's table did."""
    saves, air = js["saves"], js["airSaves"]
    for tier in TIERS:
        rungs = js["built"][tier]["ladder"]
        assert all(r["witness"]["grid"] == js["witness"][tier]["grid"] for r in rungs), tier
        for below, rung in zip(rungs, rungs[1:]):
            lod, lod_below = (r["witness"]["lodDegrees"] for r in (rung, below))
            facets = rung["witness"]["sea"] != below["witness"]["sea"]
            assert [rung["scale"] > below["scale"], lod < lod_below,
                    facets].count(True) == 1, tier
            assert not facets or (below["witness"]["sea"], rung["witness"]["sea"]) \
                == ("table", "guided"), tier
            want = ((rung["scale"] / below["scale"]) ** 2
                    * below["witness"]["stepVoxels"] / rung["witness"]["stepVoxels"]
                    * saves[str(lod_below)] / saves[str(lod)]
                    * air[str(below["witness"]["airDtau"])]
                    / air[str(rung["witness"]["airDtau"])]
                    * (js["seaSaves"] if facets else 1.0))
            assert rung["costRatio"] == pytest.approx(want, rel=1e-12), tier


def test_a_held_view_drops_the_distance_step_last(js):
    """Every tier flies with a distance step, and what is held ends without.
    The ladder first sharpens to the hold scale with the tier's own sampling
    and then drops the step at that scale, a long one by way of a short one, so
    a card that cannot afford the last rung settles on a picture sharper than
    it flew, which keeps a distance step. Last of all the sea's reflection goes from its table to
    real facets. High, held at the scale it flies at, has the last two."""
    shape = {tier: [(r["scale"], r["witness"]["lodDegrees"], r["witness"]["sea"])
                    for r in js["built"][tier]["ladder"]] for tier in TIERS}
    assert shape["minimal"] == [(0.125, 1.8, "table"), (0.25, 1.8, "table"),
                                (0.25, 0.6, "table"), (0.25, 0, "table"),
                                (0.25, 0, "guided")]
    assert shape["low"] == [(0.25, 1.2, "table"), (0.5, 1.2, "table"),
                            (0.5, 0.6, "table"), (0.5, 0, "table"),
                            (0.5, 0, "guided")]
    assert shape["medium"] == [(0.5, 0.6, "table"), (1.0, 0.6, "table"),
                               (1.0, 0, "table"), (1.0, 0, "guided")]
    assert shape["high"] == [(1.0, 0.3, "table"), (1.0, 0, "table"),
                             (1.0, 0, "guided")]


def test_a_still_is_a_held_view_at_half_the_step(js):
    assert js["held"] == {**js["witness"]["high"], "lodDegrees": 0, "sea": "guided"}
    assert js["still"] == {**js["held"], "stepVoxels": 0.5, "onStepVoxels": 0.5}
    assert js["near"] == [0, 4, 16] and js["nearDefault"] == 0


def test_the_auto_tier_climbs_by_witness_s_own_costs(js):
    """The table as constants.js says it was got. On DYCOMS's opening at
    3840 x 2160 on an RTX 5080 the gate climbs from Minimal (0.72 ms) and from
    Low (1.7 ms; Medium predicted at 7.5, timed 5.0) and stops at Medium (High
    predicted at 27.5, timed 26.3, over the 25 ms gate); an integrated Radeon
    at 1920 x 1080 climbs from Minimal (5.6 ms; Low predicted at 18.5, timed
    17.3) and stops at Low."""
    assert js["ratios"] == {"minimal": 3.3, "low": 4.4, "medium": 5.5}
    assert js["climbs"] == ["low", "medium", None, "low", None, None]


_FILL_JS = textwrap.dedent("""
    import { WitnessScreen } from "%s";

    // A screen over a stand-in marcher whose fills at `fails` throw.
    function screen(fails) {
      const w = Object.create(WitnessScreen.prototype);
      w.calls = [];
      w.marcher = {
        tauDivisor: 2,
        async setTauDivisor(d) {
          w.calls.push(d);
          await null;
          if (d === fails) throw new Error("out of memory (stand-in)");
          this.tauDivisor = d;
          return true;
        },
      };
      w._bindGrid = () => { w.bound = (w.bound ?? 0) + 1; };
      Object.assign(w, { scene: { readBy: (work) => work },
                         _gridWanted: 2, _gridRun: null, _gridFailed: null,
                         _destroyed: false });
      return w;
    }
    const out = {};
    // A fill that fails: said once, the grid kept, not tried again.
    const a = screen(1);
    out.firstFill = await a._wantGrid(1).then(() => "done", (e) => e.message);
    out.again = a._wantGrid(1);
    out.filling = a.gridFilling;
    out.calls = [...a.calls];
    out.kept = a.tauDivisor;
    // Another divisor is still tried, and fills.
    out.other = await a._wantGrid(4).then(() => "done", (e) => e.message);
    out.after = [a.tauDivisor, [...a.calls], a.bound];
    // Asked for one while another fills: the last asked is what is drawn.
    const b = screen(null);
    const run = b._wantGrid(1);
    out.during = b.gridFilling;
    b._wantGrid(4);
    await run;
    out.last = [b.tauDivisor, b.calls, b.gridFilling];
    // High on stratified's field, its full grid asked for without the
    // fill (the auto tier's choice in flight): not filled; then
    // asked again with it.
    const c = screen(null);
    c.voxels = 1024 * 1024 * 300;
    const high = { stepVoxels: 1, nearVoxels: 0, onStepVoxels: 4, lodDegrees: 0, closeAt: 3e-3, airDtau: 0.1, airDz: 500, sea: "table", farDegrees: 0, grid: "fit" };
    c.setSettings(high, { fillGrid: false });
    out.held = [c.gridFilling, c.tauDivisor, [...c.calls]];
    c.setSettings(high);
    out.releasing = [c.gridFilling, c.gridWanted];
    await c.gridReady;
    out.released = [c.tauDivisor, c.gridWanted, [...c.calls]];
    process.stdout.write(JSON.stringify(out));
""")


def test_a_grid_that_fails_to_fill_is_kept_and_not_tried_again():
    src = _FILL_JS % (SOAR / "witnessscreen.js").as_posix()
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    assert got["firstFill"] == "out of memory (stand-in)"
    assert got["again"] is None and got["filling"] is False
    assert got["calls"] == [1] and got["kept"] == 2
    assert got["other"] == "done" and got["after"] == [4, [1, 4], 1]
    assert got["during"] is True
    assert got["last"] == [4, [1, 4], False]
    assert got["held"] == [False, 2, []]
    assert got["releasing"] == [True, 1]
    assert got["released"] == [1, None, [1]]


_LEFT_JS = textwrap.dedent("""
    import { WitnessScreen } from "SOAR/witnessscreen.js";
    import { LightMarcher } from "SOAR/lightmarch.js";
    import { Renderer } from "SOAR/renderer.js";
    import { QUALITY_PRESETS, WITNESS_STILL } from "SOAR/constants.js";

    // The real marcher's setTauDivisor over a stand-in for its slabs: ten,
    // each waiting for a step of the test's. `grids` are those made and not
    // given back, `drawn` the one in use.
    function screen(divisor) {
      const marcher = Object.create(LightMarcher.prototype);
      const log = { slabs: [], grids: new Set(), steps: [] };
      const grid = (d) => {
        const g = { divisor: d, destroy() { log.grids.delete(g); } };
        log.grids.add(g);
        return g;
      };
      const none = () => ({ destroy() {} });
      Object.assign(marcher, {
        device: { queue: { onSubmittedWorkDone: async () => {} } },
        geom: { cellVoxels: 4 }, tauDivisor: divisor,
        tauTex: grid(divisor), evenTex: none(),
        async _sunTau(d, { onProgress }) {
          const g = grid(d);
          for (let x = 1; x <= 10; x++) {
            await new Promise((resolve) => log.steps.push(resolve));
            log.slabs.push(d);
            try { onProgress(x / 10); } catch (err) { g.destroy(); throw err; }
          }
          return g;
        },
        async _evenLight() { return none(); },
      });
      const w = Object.create(WitnessScreen.prototype);
      w._bindGrid = () => { w.drawn = marcher.tauTex; };
      w._bindGrid();
      Object.assign(w, { marcher, voxels: 640 * 640 * 200, field: { shape: [640, 640, 200] },
                         scene: { readBy: (work) => work },
                         _gridWanted: divisor, _gridRun: null,
                         _gridFailed: null, _destroyed: false });
      return { w, log };
    }
    const turn = () => new Promise((resolve) => setTimeout(resolve, 0));
    const step = async (log, n = 1) => {
      for (let i = 0; i < n; i++) { await turn(); log.steps.shift()?.(); await turn(); }
    };
    const state = ({ w, log }) => ({
      slabs: log.slabs.length, divisors: [...new Set(log.slabs)],
      drawn: w.drawn.divisor, inUse: w.marcher.tauTex === w.drawn && log.grids.has(w.drawn),
      held: log.grids.size, filling: w.gridFilling, failed: w._gridFailed });
    const out = {};

    { // The grid in hand wanted again after three slabs of another.
      const s = screen(2);
      s.w._wantGrid(1);
      await step(s.log, 3);
      s.w._wantGrid(2);
      await step(s.log, 3);
      out.back = state(s);
    }
    { // A third one wanted: it is filled next, the second never finished.
      const s = screen(2);
      const run = s.w._wantGrid(1);
      await step(s.log, 3);
      s.w._wantGrid(4);
      await step(s.log, 20);
      await run;
      out.third = state(s);
    }
    { // Let go and asked for again between two slabs: the fill goes on.
      const s = screen(2);
      s.w._wantGrid(1);
      await step(s.log, 3);
      s.w._wantGrid(2);
      s.w._wantGrid(1);
      await step(s.log, 20);
      out.again = state(s);
    }
    { // Left, and the same asked for later: from the beginning.
      const s = screen(2);
      s.w._wantGrid(1);
      await step(s.log, 3);
      s.w._wantGrid(2);
      await step(s.log, 1);
      s.w._wantGrid(1);
      await step(s.log, 20);
      out.later = state(s);
    }
    { // The app's own tiers, down and up again in a fill (the governor, the
      // camera moving): they hold the grid, and the fill goes on.
      const s = screen(2);
      const { high, medium } = QUALITY_PRESETS;
      s.w.setSettings(high.witness);
      await step(s.log, 3);
      for (const tier of [medium, high, medium, high]) {
        s.w.setSettings(tier.witness, { fillGrid: false });
        await step(s.log, 1);
      }
      await step(s.log, 20);
      out.governed = state(s);
    }

    // A still from a flight at Minimal, whose grid is the half: cancelled in
    // the fill of the full one.
    const still = async (cancelAfter) => {
      const s = screen(2);
      const r = Object.create(Renderer.prototype);
      Object.assign(r, { scene: {}, _rendererKind: "witness", witness: s.w,
        _witnessGridHeld: false, _cameraMoving: false,
        parkedSppOverride: null, _offline: null });
      for (const name of ["prefetchPipelines", "_resetAccumulation", "resetAccumulation",
                          "_watchWitnessGrid", "_checkWitnessCapped"]) r[name] = () => {};
      r.setQualityTier("minimal");
      const before = { tier: r.qualityTier, scale: r.flightRenderScale,
                       key: s.w.settingsKey };
      const abort = new AbortController();
      let ended = null;
      const reason = new Error("cancelled");
      r.beginOffline("high", { witness: WITNESS_STILL, signal: abort.signal }).then(
        () => { ended = "ready"; }, (err) => { ended = err === reason ? "cancelled" : err.stack; });
      await step(s.log, cancelAfter);
      if (cancelAfter < 10) {
        abort.abort(reason);
        await turn();
      }
      const at = { ended, slabs: s.log.slabs.length, offline: r._offline !== null,
                   live: r.qualityTier === before.tier && r.flightRenderScale === before.scale
                         && s.w.settingsKey === before.key };
      await step(s.log, 20);
      return { at, after: state(s) };
    };
    out.cancelled = await still(3);
    out.finished = await still(10);
    // A video from a flight at Minimal: no settings given, the tier's own.
    const video = async () => {
      const s = screen(2);
      const r = Object.create(Renderer.prototype);
      Object.assign(r, { scene: {}, _rendererKind: "witness", witness: s.w,
        _witnessGridHeld: false, _cameraMoving: false,
        parkedSppOverride: null, _offline: null });
      for (const name of ["prefetchPipelines", "_resetAccumulation", "resetAccumulation",
                          "_watchWitnessGrid", "_checkWitnessCapped"]) r[name] = () => {};
      r.setQualityTier("minimal");
      const flown = { ...s.w.settings };
      let ended = null;
      r.beginOffline("minimal").then(() => { ended = "ready"; },
                                     (err) => { ended = err.stack; });
      await step(s.log, 20);
      const captured = { ...s.w.settings };
      r.endOffline();
      return { ended, flown, captured, back: { ...s.w.settings } };
    };
    out.video = await video();
    process.stdout.write(JSON.stringify(out));
""")


def test_a_grid_no_longer_wanted_is_left_at_its_next_slab():
    """The grid's fill is ten slabs here. The one in use is never touched by
    a fill that is left, and the half-filled one is given back. A tier the
    app picks holds the grid, so it never starts a fill over."""
    src = _LEFT_JS.replace("SOAR", SOAR.as_posix())
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    kept = {"drawn": 2, "inUse": True, "held": 1, "filling": False, "failed": None}
    assert got["back"] == {"slabs": 4, "divisors": [1], **kept}
    assert got["third"] == {**kept, "slabs": 14, "divisors": [1, 4], "drawn": 4}
    assert got["again"] == {**kept, "slabs": 10, "divisors": [1], "drawn": 1}
    assert got["later"] == {**kept, "slabs": 14, "divisors": [1], "drawn": 1}
    assert got["governed"] == {**kept, "slabs": 10, "divisors": [1], "drawn": 1}
    # The still ends at the Cancel, not at the slab, with the flight's own
    # settings back; the fill ends with the slab in flight.
    assert got["cancelled"]["at"] == {"ended": "cancelled", "slabs": 3,
                                      "offline": False, "live": True}
    assert got["cancelled"]["after"] == {"slabs": 4, "divisors": [1], **kept}
    assert got["finished"]["at"]["ended"] == "ready"
    assert got["finished"]["after"] == {**kept, "slabs": 10, "divisors": [1],
                                        "drawn": 1}


_HELD_JS = textwrap.dedent("""
    import { Renderer } from "%s";

    // The renderer's tier changes over a stand-in witness screen that
    // records what each setSettings asked: the grid rule, and whether to
    // fill it.
    const r = Object.create(Renderer.prototype);
    Object.assign(r, { scene: {}, _rendererKind: "witness", _witnessGridHeld: false,
                       _cameraMoving: true, qualityTier: "low" });
    r.prefetchPipelines = () => {};
    r._resetAccumulation = () => {};
    r._watchWitnessGrid = () => {};
    const asked = [];
    r.witness = { setSettings(s, o = {}) { asked.push([s.grid, o.fillGrid ?? true]); return false; } };
    const step = () => [asked.at(-1), r.witnessGridHeld];
    const out = {};
    r.setQualityTier("high", null, { holdGrid: true });     // the governor
    out.app = step();
    r.setRenderScale(0.5);                                   // a slider meanwhile
    out.slider = step();
    r.releaseWitnessGrid();                                  // the camera still
    out.released = step();
    r.setQualityTier("low", null, { holdGrid: true });
    r.setQualityTier("high");                                // picked by hand
    out.hand = step();
    process.stdout.write(JSON.stringify(out));
""")


def test_a_tier_the_app_picks_keeps_the_grid_until_released():
    """The auto tier's choice keeps witness's grid until the viewer lets
    it be filled (the camera still); a tier picked by hand fills at once."""
    src = _HELD_JS % (SOAR / "renderer.js").as_posix()
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    assert got["app"] == [["fit", False], True]
    assert got["slider"] == [["fit", False], True]
    assert got["released"] == [["fit", True], False]
    assert got["hand"] == [["fit", True], False]


_PLAN_JS = textwrap.dedent("""
    import { tauSlabPlanes, GRID_FILL_SLAB_S, GRID_FILL_PLAN_S, GRID_FILL_JOB_S,
             TAU_SLAB_BYTES } from "%s";

    const INPUT = %s;
    // A fill of `cx` planes of `cy` x `cz` texels at `perPlane` seconds of
    // the card's own time each, the slabs sized by tauSlabPlanes, with
    // `waitS` of frames queued ahead of every slab.
    function fill({ cx, cy, cz, perPlane, waitS, planS }) {
      const pitch = Math.ceil(cz * 2 / 256) * 256;
      const cap = Math.max(1, Math.min(cx, Math.floor(TAU_SLAB_BYTES / (pitch * cy))));
      let t = 0, x0 = 0, planes = 1, slabs = 0, biggest = 0, grew = 0;
      while (x0 < cx) {
        const n = Math.min(planes, cap, cx - x0);
        t += waitS + perPlane * n;
        x0 += n;
        slabs += 1;
        biggest = Math.max(biggest, n);
        planes = tauSlabPlanes({ n, ownS: perPlane * n, waitS, rest: cx - x0,
                                 elapsedS: t, slabS: GRID_FILL_SLAB_S, planS });
        grew = Math.max(grew, planes / n);
      }
      return { seconds: t, slabs, biggest, cap, grew };
    }
    process.stdout.write(JSON.stringify({
      slabS: GRID_FILL_SLAB_S, planS: GRID_FILL_PLAN_S, jobS: GRID_FILL_JOB_S,
      runs: INPUT.map((c) => ({ ...c, ...fill({ ...c, planS: c.planS ?? GRID_FILL_PLAN_S }) })),
    }));
""")


def test_the_fill_ends_in_its_time_whatever_the_frames_cost():
    """stratified's full grid (1024 planes of 1024 x 300) at 3 and 6 ms a
    plane of the card's own time, behind frames of nothing to 400 ms a
    slab: done within the plan's 8 s and one more wait, unless what a slab
    may hold is the limit: its buffer (85 planes) or a quarter second of
    its own time (83 and 41 planes), so 13 and 25 slabs at the least, and
    three more for its growth from one plane (1, 4, 16, 64). Within the
    10 s deadline for frames of up to 133 ms a slab. With the time to
    spare, a slab is 12 ms of its own time whatever the frames cost: the
    frames are not counted as its cost."""
    runs = [{"cx": 1024, "cy": 1024, "cz": 300, "perPlane": c, "waitS": w}
            for c in (0.003, 0.006) for w in (0.0, 0.0167, 0.066, 0.133, 0.4)]
    runs += [{"cx": 1024, "cy": 1024, "cz": 300, "perPlane": 0.003, "waitS": w,
              "planS": 1000.0} for w in (0.0, 0.066)]
    src = _PLAN_JS % ((SOAR / "lightmarch.js").as_posix(), json.dumps(runs))
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    assert got["slabS"] == 0.012 and got["planS"] == 8
    for run in got["runs"]:
        assert run["cap"] == 85
        if run.get("planS") == 1000.0:
            assert run["biggest"] == 4, run       # 12 ms of 3 ms planes
            continue
        own, wait = run["perPlane"] * run["cx"], run["waitS"]
        holds = min(run["cap"], int(got["jobS"] / run["perPlane"]))
        assert run["biggest"] <= holds, run
        buffer_bound = own + (-(-run["cx"] // holds) + 4) * wait
        assert run["seconds"] <= max(got["planS"] + wait, buffer_bound) + 1e-9, run
        if wait <= 0.133:
            assert run["seconds"] <= 10.0, run


_SEA_FILL_JS = textwrap.dedent("""
    import { WitnessScreen } from "%(soar)s/witnessscreen.js";
    import { tauSlabPlanes, GRID_FILL_PLAN_S } from "%(soar)s/lightmarch.js";

    let asked = null;
    WitnessScreen.prototype._fillSea.call({
      windSpeed: 5, _bindGrid() {}, scene: { readBy: (work) => work },
      marcher: { async fillSeaSky(settings, options) { asked = options; } } });
    // 528 planes at 23 ms of the card's own time each, frames of 10 ms coming
    // in on a 60 Hz beat and waiting for whatever job is before them.
    const longest = (options) => {
      let t = 0, z = 0, planes = 1, waitS = 0, most = 0;
      while (z < 528) {
        const n = Math.min(planes, 528 - z), ownS = 0.023 * n;
        t += waitS + ownS;
        z += n;
        most = Math.max(most, ownS);
        planes = tauSlabPlanes({ n, ownS, waitS, rest: 528 - z, elapsedS: t, ...options });
        waitS = 0.010 * Math.ceil((waitS + ownS) * 60);
      }
      return most;
    };
    process.stdout.write(JSON.stringify({
      sea: longest({ slabS: asked.slabS, planS: asked.planS }),
      planned: longest({ slabS: asked.slabS, planS: GRID_FILL_PLAN_S }) }));
""")


def test_the_seas_table_is_filled_in_small_jobs_whatever_it_takes():
    """What the sea reflects over congestus on an integrated Radeon, 23 ms a
    plane where it is dearest: no job is over a plane, where a plan of 8 s that
    the card cannot keep came to jobs of some quarter second, and a flight begun
    at once froze at each."""
    src = _SEA_FILL_JS % {"soar": SOAR.as_posix()}
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    assert got["sea"] == pytest.approx(0.023)
    assert got["planned"] > 0.2


_UNSEEN_JS = textwrap.dedent("""
    import { tauSlabPlanes, GRID_FILL_SLAB_S } from "%s";
    // The sea's table, 528 planes, behind `aheadS` of other work a slab, by a
    // browser that finds both done at once whenever `together(slab)`.
    const fill = (perPlane, aheadS, together) => {
      let z = 0, planes = 1, longest = 0, t = 0, slabs = 0;
      while (z < 528) {
        const n = Math.min(planes, 528 - z), own = perPlane * n;
        z += n; slabs += 1; t += aheadS + own;
        longest = Math.max(longest, own);
        const seen = together(slabs) ? 0 : own;
        planes = tauSlabPlanes({ n, ownS: seen, waitS: aheadS + own - seen, rest: 528 - z,
                                 elapsedS: t, slabS: GRID_FILL_SLAB_S });
      }
      return { longest, slabs };
    };
    process.stdout.write(JSON.stringify({
      always: [0, 0.05, 0.2].map((s) => fill(0.012, s, () => true)),
      often: [0, 0.05, 0.2].map((s) => fill(0.012, s, (i) => i %% 4 !== 0)),
      quick: fill(0.00002, 0.004, () => true) }));
""")


def test_a_slab_done_with_the_work_before_it_is_not_taken_for_free():
    """The browser may report a slab and what was queued ahead of it at one
    moment, which reads as a slab that took no time. Its planes still cost what
    they do (12 ms each here, a Radeon 610M's): none may come near the 2 s at
    which a driver takes the device, and a quick card is still quick."""
    src = _UNSEEN_JS % (SOAR / "lightmarch.js").as_posix()
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    for run in got["always"] + got["often"]:
        assert run["longest"] <= 0.5, run
    assert got["quick"]["slabs"] < 12


@pytest.mark.parametrize("wait", [0.0, 0.0005, 0.0167, 0.4])
def test_a_card_that_cannot_keep_the_plan_gets_no_slab_longer_than_a_job(wait):
    """DYCOMS's full grid in Chrome on an integrated Radeon, as measured:
    640 planes of 640 x 140 at 23 ms a plane, 14.7 s of the card's own
    time, which no slabs fit into 8 s. No slab is then over a quarter
    second of its own time (the rule before asked for all the rest in one,
    204 planes with the buffer's cap, 4.7 s, and the driver ended it at 2),
    and none is over four times the one before. The same at 60 ms a plane,
    and where one plane alone is over the quarter second. With frames
    ahead of each slab the slabs are as big as that allows; with none
    there is nothing to gain and a slab stays at its 12 ms, here one
    plane."""
    runs = [{"cx": 640, "cy": 640, "cz": 140, "perPlane": c, "waitS": wait}
            for c in (0.023, 0.060, 0.4)]
    src = _PLAN_JS % ((SOAR / "lightmarch.js").as_posix(), json.dumps(runs))
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    got = json.loads(proc.stdout)
    assert got["jobS"] == 0.25
    for run in got["runs"]:
        assert run["cap"] == 204
        most = max(1, int(got["jobS"] / run["perPlane"]))
        assert run["biggest"] == (most if wait > 0 else 1), run
        assert run["grew"] <= 4.0, run


def test_a_capture_is_marched_without_the_distance_step():
    """Minimal flies with a distance step (lodDegrees). A video saved from
    it, a capture that gives no settings of its own, is marched with the
    tier's other settings and the same step at every distance, and the
    flight has its own back afterwards; a still's settings
    (WITNESS_STILL) have none."""
    src = _LEFT_JS.replace("SOAR", SOAR.as_posix())
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    video = json.loads(proc.stdout)["video"]
    assert video["ended"] == "ready"
    assert video["flown"]["lodDegrees"] == 1.8
    assert video["captured"] == {**video["flown"], "lodDegrees": 0, "sea": "guided"}
    assert video["back"] == video["flown"]


def test_a_card_on_the_beat_gets_the_still_it_asked_for(js):
    """Whatever "Render scale, still" is set to, a card whose every frame is
    on a 60 Hz beat (the least the hold's clock can read) climbs the whole
    ladder: it settles at the scale asked for, sampled without a distance
    step and with real facets on the sea. So no rung may sharpen the picture
    and drop the step at once; and with a hold scale no sharper than the
    flight's the picture is held as sharp as it flew, and ends the same."""
    for tier in TIERS:
        for case in js["sliders"][tier]:
            rungs, where = case["ladder"], (tier, case["hold"])
            for rung in rungs[1:]:
                assert 1000 / 60 * rung["costRatio"] <= js["holdMax"], where
            assert rungs[-1]["scale"] == max(case["hold"], case["flight"]), where
            assert rungs[-1]["witness"] == {
                **js["held"], "grid": js["witness"][tier]["grid"]}, where
