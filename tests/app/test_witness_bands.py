"""A witness sample's march in bands (web/soar/bands.js,
renderer/witnessbands.js).

A driver ends a job that has run two seconds, so a sample's march goes to
the card as bands, each a submit of its own. What no card is needed to
check is the shape of what is submitted: every row of the picture in one
band and no other, a band's rows spread over the whole picture, the first
band clearing the sample and the rest loading it, the sizes that follow
from a cost, and what an offline render is told and how it is stopped.
That the bands of a picture are the picture drawn whole, to the bit, is
tests/renderer/test_witness_browser.py's, on a card.

Skips only without node.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (SOAR / "bands.js").exists(),
    reason="needs node and web/soar/bands.js")


def node(script):
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


# -- the bands themselves ----------------------------------------------------

_BANDS = textwrap.dedent("""
    import * as B from "%s";
    const out = { constants: { budget: B.BAND_BUDGET_S, first: B.FIRST_BAND_PIXELS,
                               growth: B.BAND_GROWTH, keep: B.COST_KEEP } };
    // How often each row is drawn, for several heights and band sizes.
    out.counts = [];
    for (const h of [1, 2, 3, 216, 217, 1080]) {
      const order = B.pairOrder(h);
      for (const n of [1, 3, 7, 64, order.length]) {
        const seen = new Array(h).fill(0);
        let sorted = true;
        for (let from = 0; from < order.length; from += n) {
          const runs = B.bandRuns(order, from, Math.min(n, order.length - from), h);
          for (let k = 0; k < runs.length; k++) {
            if (k > 0 && runs[k].y <= runs[k - 1].y + runs[k - 1].rows) sorted = false;
            for (let y = runs[k].y; y < runs[k].y + runs[k].rows; y++) seen[y]++;
          }
        }
        out.counts.push({ h, n, pairs: order.length, sorted,
                          least: Math.min(...seen), most: Math.max(...seen) });
      }
    }
    // The spread of a band: of the sixteenths of a 1080-row picture, how
    // many a band of 16 pairs touches, from every start.
    const order = B.pairOrder(1080);
    out.spread = [];
    for (let from = 0; from + 16 <= order.length; from++) {
      const parts = new Set(B.bandRuns(order, from, 16, 1080)
        .map((r) => Math.floor(r.y * 16 / 1080)));
      out.spread.push(parts.size);
    }
    out.whole = B.bandRuns(order, 0, order.length, 1080);
    out.pairs = {
      unmeasured384: B.bandPairs(384, null),
      unmeasured1920: B.bandPairs(1920, null),
      unmeasured4096: B.bandPairs(4096, null),
      fits: B.bandPairs(384, B.BAND_BUDGET_S / (384 * 2 * 10)),
      dear: B.bandPairs(384, 1.0),
      free: B.bandPairs(384, 0),
    };
    out.next = {
      quick: B.nextBandPairs({ pairs: 3, seconds: 1e-4 }),
      atBudget: B.nextBandPairs({ pairs: 8, seconds: B.BAND_BUDGET_S }),
      slow: B.nextBandPairs({ pairs: 8, seconds: 4 * B.BAND_BUDGET_S }),
      floor: B.nextBandPairs({ pairs: 1, seconds: 30 }),
    };
    out.held = { none: B.heldCost(2, null), more: B.heldCost(3, 2),
                 less: B.heldCost(1, 2) };
    out.refused = [];
    for (const call of [() => B.pairOrder(0), () => B.pairOrder(2.5),
                        () => B.bandRuns(order, 0, 0, 1080),
                        () => B.bandRuns(order, 530, 20, 1080),
                        () => B.bandPairs(0, null), () => B.bandPairs(384, -1),
                        () => B.bandPairs(384, NaN)]) {
      try { call(); out.refused.push(false); } catch { out.refused.push(true); }
    }
    process.stdout.write(JSON.stringify(out));
""") % (SOAR / "bands.js").as_posix()


@pytest.fixture(scope="module")
def bands():
    return node(_BANDS)


def test_every_row_is_in_one_band_and_no_other(bands):
    for c in bands["counts"]:
        assert c["pairs"] == -(-c["h"] // 2), c
        assert (c["least"], c["most"]) == (1, 1), c
        assert c["sorted"], c


def test_a_band_is_spread_over_the_picture(bands):
    """16 pairs of a 1080-row picture, from any start, reach into at least
    half of its sixteenths (a strip would reach into one)."""
    assert min(bands["spread"]) >= 8, min(bands["spread"])


def test_the_whole_picture_is_one_run(bands):
    assert bands["whole"] == [{"y": 0, "rows": 1080}]


def test_a_band_with_nothing_measured_is_a_fixed_few_pixels(bands):
    first = bands["constants"]["first"]
    p = bands["pairs"]
    assert p["unmeasured384"] == first // (2 * 384)
    assert p["unmeasured384"] * 2 * 384 <= first
    # Never under a pair of rows, however wide the picture.
    assert p["unmeasured1920"] == 1 and p["unmeasured4096"] == 1


def test_a_band_is_what_fits_the_budget(bands):
    p = bands["pairs"]
    assert p["fits"] in (9, 10)          # ten pairs to the budget, rounded down
    assert p["dear"] == 1                # the floor: one pair of rows
    assert p["free"] >= 540              # a march too quick to time: one band


def test_the_next_band_grows_by_no_more_than_its_factor(bands):
    n = bands["next"]
    assert n["quick"] == 3 * bands["constants"]["growth"]
    assert n["atBudget"] == 8
    assert n["slow"] == 2
    assert n["floor"] == 1


def test_the_dearest_cost_is_kept_and_lets_go_slowly(bands):
    h = bands["held"]
    assert h["none"] == 2 and h["more"] == 3
    assert h["less"] == pytest.approx(2 * bands["constants"]["keep"])
    assert 0.9 < bands["constants"]["keep"] < 1.0


def test_what_is_not_a_picture_or_a_cost_is_refused(bands):
    assert all(bands["refused"]), bands["refused"]


# -- the renderer's sample ---------------------------------------------------

_JS = textwrap.dedent("""
    import { Renderer } from "%s";
    import * as K from "%s";
    import * as B from "%s";

    const W = 1024, H = 64;                // a pair of rows is 2048 pixels
    const log = [];
    // The card: a submit takes `pixelS` a pixel of its bands, and the clock
    // moves when the queue is waited for.
    let clock = 0, owed = 0, pixelS = 0, failWait = null;
    globalThis.performance = { now: () => clock };
    const texture = (label) => ({ label, createView: () => ({ of: label }) });
    const device = {
      limits: { maxTextureDimension2D: 8192 },
      queue: {
        writeBuffer() {},
        submit(buffers) {
          for (const b of buffers) owed += b.pixels * pixelS * 1000;
          log.push({ submit: buffers.map((b) => b.passes) });
        },
        onSubmittedWorkDone() {
          clock += owed; owed = 0;
          log.push({ waited: true });
          if (failWait) { const err = failWait; failWait = null; return Promise.reject(err); }
          return Promise.resolve();
        },
      },
      createCommandEncoder: () => {
        const enc = { passes: [], pixels: 0 };
        return {
          enc,
          beginRenderPass: ({ colorAttachments }) => {
            enc.passes.push(colorAttachments[0].view.of);
            return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
          },
          finish: () => enc,
        };
      },
      createBindGroup: () => ({}),
    };
    const targets = { w: W, h: H, sample: texture("sample"),
                      accumA: texture("accumA"), accumB: texture("accumB"),
                      accumBindGroups: [{}, {}] };

    function stub() {
      const r = Object.create(Renderer.prototype);
      r.device = device;
      r.scene = { bmin: [0, 0, 0], bmax: [1000, 1000, 1000], minVoxelM: 100,
                  shape: [100, 100, 100], store: { bricks: false } };
      r.periodic = false;
      r.qualityTier = "high";
      r._flightRenderScale = 1.0;
      r._cameraMoving = false;
      r._holdLadder = null; r._holdRung = 0; r._holdCapped = false;
      r._holdMode = K.DEFAULT_HOLD_MODE;
      r.renderScale = null; r.stepFactor = null; r.lightStepFactor = null;
      r._resetAccumulation();
      r._applyEffectiveQuality();
      r.motionBlendAlpha = K.DEFAULT_MOTION_BLEND_ALPHA;
      r.motionResetTranslationM = 50.0;
      r.reproject = { on: false };
      r._history = null;
      r._accumWeights = new Float32Array(4);
      r.uniformBuf = { label: "uniform" };
      r.accumUniformBuf = { label: "accum" };
      r.accumPipeline = {};
      r._queueFences = [];
      r._targetsFor = async () => { r._targets = targets; return targets; };
      r._blitPipeline = () => ({});
      r._encodeBlit = () => {};
      r.water = { startRead() {} };
      const state = () => ({
        bmin: r.scene.bmin, bmax: r.scene.bmax,
        periodic: false, oceanZ: 0, oceanReflectance: K.DEFAULT_OCEAN_REFLECTANCE,
        oceanFifDx: 1, oceanTileExtent: 1, oceanEnabled: false, oceanMaxLod: 0,
        fieldShape: [10, 10, 10] });
      // witness's screen, at the seams a frame uses.
      r._rendererKind = "witness";
      r.witness = {
        settingsKey: "s", tauDivisor: 1, farRead: false, frames: 0,
        frameUniformBuf: { label: "witness-frame" },
        pipeline: () => ({}), under: (v) => v, litFor: () => true, prepare() {},
        sceneState: state,
        takeCapped: async () => ({}),
        encode(encoder, colorAttachments, pipeline, { band = null } = {}) {
          const runs = band ? band.runs : [{ y: 0, rows: H }];
          const rows = runs.reduce((n, run) => n + run.rows, 0);
          encoder.enc.pixels += rows * (band ? band.width : W);
          encoder.enc.passes.push("witness");
          log.push({ band: runs, whole: band === null, rows,
                     loadOp: colorAttachments[0].loadOp,
                     view: colorAttachments[0].view.of });
        },
      };
      return r;
    }

    const camera = { position: [0, 0, 500], azimuth: 0, elevation: 0, fov: 60 };
    const view = (frameIndex) =>
      ({ camera, frameIndex, sunAzimuth: 20, sunElevation: 55 });
    const live = (r, frameIndex, options = {}) => r.drawFrame(
      { of: "canvas" }, "rgba8unorm", [W, H], view(frameIndex),
      { deltaSeconds: 1 / 60, waitForPipeline: false, ...options });
    const offline = (r, frameIndex, options = {}) => r.drawFrame(
      { of: "canvas" }, "rgba8unorm", [W, H], view(frameIndex),
      { deltaSeconds: 1 / 60, ...options });
    const probed = async (r) => { while (r._witnessProbe) await r._witnessProbe; };
    const taken = () => { const l = log.slice(); log.length = 0; return l; };
    const cost = (r) => r._witnessCost ? r._witnessCost.perPixelS : null;
    const out = { pairs: H / 2, firstPairs: B.bandPairs(W, null) };
    // A card on which a pair of rows takes an eighth of the budget.
    const SLOW = B.BAND_BUDGET_S / 8 / (2 * W);

    // The live loop on a card too quick to time.
    {
      const r = stub();
      pixelS = 0;
      out.quickFirst = await live(r, 0);
      await probed(r);
      out.quickProbe = taken();
      out.quickCost = cost(r);
      out.quickSecond = await live(r, 1);
      await null;
      out.quickFrame = taken();
    }

    // The live loop on the slow card; then another grid, which is not
    // measured; then a report asked of it.
    {
      const r = stub();
      pixelS = SLOW;
      out.slowFirst = await live(r, 0);
      await probed(r);
      out.slowProbe = taken();
      out.slowCost = cost(r) / SLOW;
      out.slowSecond = await live(r, 1);
      out.slowFrame = taken();
      // A frame submitted while the card still owes a second of other work.
      owed += 1000;
      await live(r, 2);
      await null; await null;
      out.behindCost = cost(r) / SLOW;
      taken();
      r.witness.tauDivisor = 2;
      out.otherGrid = await live(r, 2);
      await probed(r);
      // What went to the card meanwhile: the probe's bands, nothing averaged.
      out.otherGridSubmits = taken().filter((e) => "submit" in e).map((e) => e.submit);
      out.otherGridAfter = await live(r, 3);
      taken();
      try { await live(r, 4, { onBand() {} }); out.liveOnBand = "drawn"; }
      catch (err) { out.liveOnBand = err.message; }
      taken();
    }

    // Settings changed while the cost is being found: nothing is measured,
    // and the frame that asks next starts again.
    {
      const r = stub();
      pixelS = SLOW;
      await live(r, 0);
      r.witness.settingsKey = "t";
      await probed(r);
      out.changedCost = cost(r);
      taken();
      out.changedNext = await live(r, 1);
      await probed(r);
      out.changedKey = r._witnessCost.key;
      taken();
    }

    // Settings changed and changed back while the cost is being found (a
    // held view's rung taken and left): the key is the same, but the screen
    // has forgotten the block it wrote, as the real one does at any change,
    // and refuses to draw without it. The probe writes it again and ends
    // with a cost; no frame throws.
    {
      const r = stub();
      let written = false;
      const encode = r.witness.encode;
      r.witness.prepare = () => { written = true; };
      r.witness.encode = (...args) => {
        if (!written) throw new Error("witness's parameters are not written: prepare first");
        return encode(...args);
      };
      pixelS = SLOW;
      await live(r, 0);
      written = false;
      await probed(r);
      out.thereAndBackCost = cost(r) !== null;
      try { out.thereAndBackNext = await live(r, 1); }
      catch (err) { out.thereAndBackNext = err.message; }
      await probed(r);
      taken();
    }

    // The card fails while the cost is being found: the next frame says so,
    // once, and the one after starts again.
    {
      const r = stub();
      pixelS = SLOW;
      failWait = new Error("the card is gone");
      out.failedFirst = await live(r, 0);
      await probed(r);
      try { await live(r, 1); out.failed = "drawn"; }
      catch (err) { out.failed = err.message; }
      out.failedThen = await live(r, 2);
      await probed(r);
      out.failedDrawn = await live(r, 3);
      taken();
    }

    // An offline render on the slow card: the cost is waited for, then
    // every sample is in bands, reported.
    {
      const r = stub();
      r.boundedQueue = true;
      pixelS = SLOW;
      const reports = [];
      out.offlineDrawn = await offline(r, 0, { onBand: (b) => reports.push(b) });
      await null;
      out.offlineFirst = taken();
      out.offlineReports = reports.slice();
    }

    // Stopped: after the second band of a sample, and before a sample.
    {
      const r = stub();
      r.boundedQueue = true;
      pixelS = SLOW;
      r._witnessCost = { screen: r.witness, key: "s|1|false", perPixelS: SLOW };
      const stop = new AbortController();
      const why = new DOMException("the still was cancelled", "AbortError");
      let bands = 0;
      const count = r.accumCount;
      try {
        await offline(r, 0, { signal: stop.signal,
                              onBand: () => { if (++bands === 2) stop.abort(why); } });
        out.stopped = "drawn";
      } catch (err) {
        out.stopped = { same: err === why, name: err.name };
      }
      out.stoppedLog = taken();
      out.stoppedAveraged = r.accumCount !== count;
      try { await offline(r, 1, { signal: stop.signal }); out.stoppedBefore = "drawn"; }
      catch (err) { out.stoppedBefore = { same: err === why }; }
      out.stoppedBeforeLog = taken();
    }

    // A held view with a history: the same light twice, a finer grid of it,
    // another light, that light again, and one more in flight. What the history
    // held as the frame began, and how much of the picture is the frame's own.
    {
      const r = stub();
      pixelS = 0;
      r.reproject = { on: true, jitterScale: 1, bridgeFrames: 16 };
      r._history = { valid: true, parked: true };
      const seen = [];
      r.historySize = () => [W, H];
      r._ensureGuideTarget = (made) => { made.guide = texture("guide"); };
      r._reprojectionPlan = () => {
        seen.push([r._history.valid]);
        r._history.valid = true;
        return r._history;
      };
      r._encodeResolve = () => texture("history");
      const own = r._bridgeWeight.bind(r);
      r._bridgeWeight = (...args) => {
        const share = own(...args);
        seen.at(-1).push(share);
        return share;
      };
      r._encodeBridge = () => {};
      for (const [n, lightKey, grid] of [[0, "a", 2], [1, "a", 2], [2, "a", 1],
                                         [3, "b", 1], [4, "b", 1], [5, "c", 1]]) {
        r._cameraMoving = n === 5;
        r.witness.lightKey = lightKey;
        r.witness.tauDivisor = grid;
        while (!await live(r, n)) await probed(r);
      }
      out.relit = seen.slice();
      // And with the history let go outright, as at the first frame of a flight.
      r._cameraMoving = false;
      r.resetAccumulation();
      while (!await live(r, 6)) await probed(r);
      out.letGo = seen.at(-1);
      taken();
    }

    process.stdout.write(JSON.stringify(out));
""") % ((SOAR / "renderer.js").as_posix(), (SOAR / "constants.js").as_posix(),
        (SOAR / "bands.js").as_posix())


@pytest.fixture(scope="module")
def frames():
    return node(_JS)


def band_entries(entries):
    return [e for e in entries if "band" in e]


def submits(entries):
    return [e["submit"] for e in entries if "submit" in e]


def kinds(entries):
    return ["band" if "band" in e else "submit" if "submit" in e else "waited"
            for e in entries]


def one_sample(entries):
    """What every sample's bands must be: the sample's target, every row
    once, the first band clearing and the rest loading."""
    bands = band_entries(entries)
    assert all(b["view"] == "sample" for b in bands)
    seen = [0] * 64
    for b in bands:
        for run in b["band"]:
            for y in range(run["y"], run["y"] + run["rows"]):
                seen[y] += 1
    assert seen == [1] * 64
    assert [b["loadOp"] for b in bands] == ["clear"] + ["load"] * (len(bands) - 1)
    return bands


def test_with_nothing_measured_a_live_frame_is_not_drawn(frames):
    """It resolves false, as for a pipeline still compiling, and what the
    march costs is found off the frame: bands from the smallest, each waited
    for, each at most four times the last, none of them averaged or shown."""
    for name in ("quick", "slow"):
        assert frames[f"{name}First"] is False
        entries = frames[f"{name}Probe"]
        assert all(s == [["witness"]] for s in submits(entries)), name
        # The queue is waited for first, then band, submit, wait.
        assert kinds(entries)[:4] == ["waited", "band", "submit", "waited"], name
        sizes = [b["rows"] // 2 for b in band_entries(entries)]
        assert sizes[0] == frames["firstPairs"] == 1
        assert all(b <= 4 * a for a, b in zip(sizes, sizes[1:])), sizes
    # A card too quick to time is asked for the whole picture's pairs ...
    quick = [b["rows"] // 2 for b in band_entries(frames["quickProbe"])]
    assert quick == [1, 4, 16, 11] and frames["quickCost"] == 0
    # ... and a slow one only until a band says what fills the budget.
    slow = [b["rows"] // 2 for b in band_entries(frames["slowProbe"])]
    assert slow == [1, 4]
    assert frames["slowCost"] == pytest.approx(1.0)


def test_a_march_that_fits_one_band_is_the_one_pass_it_was(frames):
    assert frames["quickSecond"] is True
    bands = one_sample(frames["quickFrame"])
    assert len(bands) == 1 and bands[0]["whole"]
    assert len(submits(frames["quickFrame"])) == 1


def test_a_live_sample_is_cut_by_what_its_march_costs(frames):
    assert frames["slowSecond"] is True
    entries = frames["slowFrame"]
    bands = one_sample(entries)
    assert len(bands) == 4                      # eight pairs of 32 to a band
    assert all(b["rows"] == 16 for b in bands)
    # A band's rows are not a strip.
    assert all(len(b["band"]) > 1 for b in bands)
    # Each band a submit of its own; the last with the sample's other passes.
    subs = submits(entries)
    assert len(subs) == 4
    assert all(s == [["witness"]] for s in subs[:-1])
    assert subs[-1][0][0] == "witness" and len(subs[-1][0]) > 1


def test_the_live_loop_waits_for_nothing_inside_a_frame(frames):
    """The queue is asked twice when its work is done, before the sample's
    first band and after its last submit, for the march's time on the card;
    neither is waited for by the frame."""
    entries = frames["slowFrame"]
    waits = [k for k, e in enumerate(entries) if "waited" in e]
    first_band = min(k for k, e in enumerate(entries) if "band" in e)
    last_submit = max(k for k, e in enumerate(entries) if "submit" in e)
    assert len(waits) == 2 and waits[0] < first_band and waits[1] > last_submit


def test_a_march_is_timed_from_when_the_card_reaches_it(frames):
    """A frame submitted behind a second of other work is not a second
    dearer."""
    assert frames["behindCost"] == pytest.approx(1.0)


def test_other_settings_or_another_grid_are_not_measured(frames):
    assert frames["otherGrid"] is False
    assert frames["otherGridSubmits"] == [[["witness"]]] * 2
    assert frames["otherGridAfter"] is True


def test_settings_changed_under_the_probe_leave_nothing_measured(frames):
    assert frames["changedCost"] is None
    assert frames["changedNext"] is False
    assert frames["changedKey"] == "t|1|false"


def test_settings_changed_and_back_under_the_probe_do_not_stop_the_page(frames):
    """Seen once in five loads of Utah on an integrated Radeon: "Rendering
    stopped. witness's parameters are not written: prepare first"."""
    assert frames["thereAndBackCost"] is True
    assert frames["thereAndBackNext"] is True


def test_a_probe_that_failed_is_thrown_by_the_next_frame_once(frames):
    assert frames["failedFirst"] is False
    assert frames["failed"] == "the card is gone"
    assert frames["failedThen"] is False
    assert frames["failedDrawn"] is True


def test_the_live_loop_takes_no_report_and_no_signal(frames):
    assert "offline" in frames["liveOnBand"]


def test_an_offline_sample_waits_for_its_cost_and_reports_its_rows(frames):
    assert frames["offlineDrawn"] is True
    entries = frames["offlineFirst"]
    # The probe's two bands, then the sample's four.
    probe = band_entries(entries)[:2]
    assert [b["rows"] // 2 for b in probe] == [1, 4]
    sample = [e for e in entries if e not in probe]
    assert len(one_sample(sample)) == 4
    assert frames["offlineReports"] == [
        {"done": 16, "total": 64}, {"done": 32, "total": 64},
        {"done": 48, "total": 64}, {"done": 64, "total": 64}]


def test_a_stopped_sample_rejects_with_the_signals_reason(frames):
    assert frames["stopped"] == {"same": True, "name": "AbortError"}
    entries = frames["stoppedLog"]
    # Two bands went to the card and nothing after them: no third band, no
    # average, nothing shown.
    assert len(band_entries(entries)) == 2
    assert submits(entries) == [[["witness"]], [["witness"]]]
    assert frames["stoppedAveraged"] is False
    assert frames["stoppedBefore"] == {"same": True}
    assert band_entries(frames["stoppedBeforeLog"]) == []
    assert submits(frames["stoppedBeforeLog"]) == []


def test_another_light_ends_the_history_and_a_finer_grid_does_not(frames):
    """Another sun's picture carried in shows through the new one as outlines;
    without anything carried in, one raw sample would be on screen alone."""
    sixteenth = 1 / 16
    assert frames["relit"] == [[True, sixteenth], [True, 2 * sixteenth],
                               [True, sixteenth],
                               [False, sixteenth], [True, 2 * sixteenth],
                               [False, sixteenth]]


def test_a_held_view_with_no_history_is_not_its_one_raw_sample(frames):
    """The first frame of a flight, or of witness: the history begins with it,
    and that is most of the picture until the view's own average is there."""
    assert frames["letGo"] == [False, 1 / 16]
