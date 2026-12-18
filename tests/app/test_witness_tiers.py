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

TIERS = ["minimal", "low", "medium", "high", "max"]
# The decided table: render scale, rays a pixel, step, ray on, grid rule;
# no near march in any.
DECIDED = {
    "max": (1.0, 4, 0.5, 0.5, "fit"),
    "high": (1.0, 1, 1.0, 4.0, "fit"),
    "medium": (0.6, 1, 1.0, 4.0, "fit"),
    "low": (0.35, 1, 1.0, 4.0, "half"),
    "minimal": (0.2, 1, 1.5, 6.0, "small"),
}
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

    const INPUT = %(input)s;
    // The real builder under witness: no device, no screen.
    function underWitness(tier) {
      const r = Object.create(Renderer.prototype);
      r._rendererKind = "witness";
      r.qualityTier = tier;
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = K.QUALITY_PRESETS[tier].holdRenderScale;
      r._buildHoldLadder();
      return { scale: r._flightRenderScale, spp: r.sppPerFrame, ladder: r._holdLadder };
    }
    const divisors = Object.fromEntries(Object.entries(INPUT.fields).map(([name, shape]) => [
      name, Object.fromEntries(INPUT.tiers.map((t) => [
        t, K.witnessGridDivisor(K.QUALITY_PRESETS[t].witness.grid,
                                shape.reduce((a, n) => a * n, 1))]))]));
    const refused = [["fine", 1000], ["fit", 0], ["fit", 2.5]].map(([rule, voxels]) => {
      try { K.witnessGridDivisor(rule, voxels); return null; } catch (err) { return err.message; }
    });
    process.stdout.write(JSON.stringify({
      witness: Object.fromEntries(INPUT.tiers.map((t) => [t, K.QUALITY_PRESETS[t].witness])),
      still: K.WITNESS_STILL, near: K.WITNESS_STILL_NEAR, nearDefault: K.DEFAULT_WITNESS_STILL_NEAR,
      divisors, refused,
      built: Object.fromEntries(INPUT.tiers.map((t) => [t, underWitness(t)])),
      ratios: K.WITNESS_COST_RATIO_TO_NEXT,
      climbs: INPUT.climbs.map(([tier, ms]) => escalateQualityTier(tier, ms, K.WITNESS_COST_RATIO_TO_NEXT)),
      glimpseClimb: escalateQualityTier("minimal", 6.5),
    }));
""")


@pytest.fixture(scope="module")
def js():
    # DYCOMS's opening view, the app's whole frame at 1920 x 1080 on an
    # RTX 5080 (tier_frames.mjs, 2026-12-17): Minimal 6.5 ms, Low 15.1.
    climbs = [["minimal", 6.5], ["low", 15.1], ["minimal", 7.6], ["high", 1.0]]
    src = _JS % {"constants": (SOAR / "constants.js").as_posix(),
                 "renderer": (SOAR / "renderer.js").as_posix(),
                 "uniforms": (SOAR / "uniforms.js").as_posix(),
                 "input": json.dumps({"tiers": TIERS, "fields": FIELDS, "climbs": climbs})}
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_the_tiers_are_the_decided_ones(js):
    for tier, (scale, rays, step, on, grid) in DECIDED.items():
        assert js["witness"][tier] == {
            "renderScale": scale, "rays": rays, "stepVoxels": step,
            "onStepVoxels": on, "nearVoxels": 0, "grid": grid}, tier


def test_the_field_decides_the_grid_as_the_study_says(js):
    """DYCOMS, TWP-ICE and stratified take the full grid in the top three
    tiers, congestus and Utah the half; Low takes the half everywhere, and
    Minimal a quarter on congestus and Utah only."""
    big = {"congestus", "Utah"}
    for name in FIELDS:
        got = js["divisors"][name]
        top = 2 if name in big else 1
        assert [got[t] for t in ("max", "high", "medium")] == [top] * 3, name
        assert got["low"] == 2, name
        assert got["minimal"] == (4 if name in big else 2), name
    assert all(m and "witness's grid" in m for m in js["refused"])


def test_under_witness_a_tier_flies_at_its_own_scale_and_rays(js):
    for tier, (scale, rays, *_rest) in DECIDED.items():
        built = js["built"][tier]
        assert built["scale"] == scale, tier
        assert built["spp"] == rays, tier
        assert built["ladder"][0]["scale"] == scale, tier
        assert built["ladder"][0]["witness"] == js["witness"][tier], tier


def test_a_held_view_keeps_the_tiers_grid(js):
    """The hold ladder samples as its rungs say, on the tier's own grid: a
    held view is not worth filling the grid again for."""
    for tier in TIERS:
        rungs = js["built"][tier]["ladder"]
        assert all(r["witness"]["grid"] == js["witness"][tier]["grid"] for r in rungs), tier
        scales = [r["scale"] for r in rungs]
        assert scales == sorted(scales) and len(set(scales)) == len(scales), tier
        for below, rung in zip(rungs, rungs[1:]):
            want = ((rung["scale"] / below["scale"]) ** 2
                    * below["witness"]["stepVoxels"] / rung["witness"]["stepVoxels"])
            assert rung["costRatio"] == pytest.approx(want, rel=1e-12), tier


def test_the_still_is_max_with_its_near_march_to_choose(js):
    assert js["still"] == js["witness"]["max"]
    assert js["near"] == [0, 4, 16] and js["nearDefault"] == 0


def test_the_auto_tier_climbs_by_witness_s_own_costs(js):
    """Each ratio the largest measured from one tier to the next in nine
    views, rounded up; the gate climbs from DYCOMS's opening at Minimal
    (6.5 ms) and stops at Low (15.1 ms, Medium predicted at 42). By
    glimpse's ratios the same 6.5 ms would not climb (4.0 x 6.5 = 26 ms,
    over the 25 ms gate): the renderer drawing picks the table."""
    assert js["ratios"] == {"minimal": 3.7, "low": 2.8, "medium": 2.5}
    assert js["climbs"] == ["low", None, None, None]
    assert js["glimpseClimb"] is None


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
          if (d === fails) throw new Error("out of memory (stand-in)");
          this.tauDivisor = d;
          return true;
        },
      };
      w._bindGrid = () => { w.bound = (w.bound ?? 0) + 1; };
      Object.assign(w, { _gridWanted: 2, _gridRun: null, _gridFailed: null,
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
