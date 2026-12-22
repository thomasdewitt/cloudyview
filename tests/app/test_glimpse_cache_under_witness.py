"""What glimpse draws with, its quick light by day or the stored sun shadows
of its own march (the cache of the depth toward the sun, soar-light-tau), is
let go while witness draws, and made again before glimpse's first frame on the
way back (viewer/witnessing.js _showGlimpse; renderer/lightcache.js
releaseGlimpse), with witness's frames going on meanwhile. Decided 2026-12-17
for the shadows: the cache is 992 MiB on Utah's field,
and its own work 0.4 to 0.6 s on an RTX 5080
(benchmarking/2026-12-17-browser-lighting/results.md). On an integrated
Radeon it is 15 s, for which the picture stood still until 2026-12-20."""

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


def _node(src):
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


_RENDERER_JS = textwrap.dedent("""
    import { Renderer } from "%s";

    const destroyed = [];
    const r = Object.create(Renderer.prototype);
    const tex = { label: "soar-light-tau", destroy: () => destroyed.push("tau") };
    Object.assign(r, {
      device: { queue: { onSubmittedWorkDone: () => Promise.resolve() } },
      _rendererKind: "witness", _lightTauTex: tex,
      _lightCacheDims: { cx: 4, cy: 4, cz: 4 }, _lightBake: null,
      _lightCacheReady: true, witness: {}, quick: null, scene: { nested: true },
    });
    let groups = 0;
    r.refreshBindGroup = () => { groups += 1; };
    r._applyEffectiveQuality = () => {};
    r._resetAccumulation = () => {};
    r.releaseLightCache();
    await Promise.resolve();
    const out = { held: r.lightCacheHeld, ready: r.lightCacheReady, groups,
                  destroyed: [...destroyed] };
    try { r.setRendererKind("glimpse"); out.glimpse = "drawn"; }
    catch (err) { out.glimpse = err.message; }
    out.kind = r.rendererKind;
    process.stdout.write(JSON.stringify(out));
""")


def test_letting_the_cache_go_puts_the_march_on_the_stand_in():
    got = _node(_RENDERER_JS % (SOAR / "renderer.js").as_posix())
    assert got["held"] is False and got["ready"] is False
    assert got["groups"] == 1, "the march's group must drop the texture"
    assert got["destroyed"] == ["tau"]
    # glimpse's own march cannot draw on the stand-in: it reads the cache.
    assert "let go while witness drew" in got["glimpse"]
    assert got["kind"] == "witness"


_VIEWER_JS = textwrap.dedent("""
    import { witnessing } from "%s";

    globalThis.location = { search: "" };
    // By DAY glimpse draws with its quick light, else with its own march.
    const DAY = %s;
    function viewer({ failBake = false, during = () => {} } = {}) {
      const log = [];
      const self = Object.create(witnessing);
      const r = {
        _kind: "witness", held: false,
        get rendererKind() { return this._kind; },
        get witnessActive() { return this._kind === "witness"; },
        glimpseIsQuick: DAY, lightBakePending: false,
        get glimpseReady() { return this.held; },
        device: { queue: { onSubmittedWorkDone: async () => log.push("done on the card") } },
        async allocateLightCache() { this.held = true; log.push("allocate"); },
        startLightBake() { this.lightBakePending = true; log.push("bake"); },
        async finishLightBake() { log.push("finish at once"); },
        async lightGlimpse(view, { onProgress }) {
          log.push("light");
          await this.shared(onProgress);
          this.held = true;
          log.push("lit");
        },
        async shareLightBake({ onProgress }) {
          await this.shared(onProgress);
          this.lightBakePending = false;
          log.push("shared");
        },
        async shared(onProgress) {
          if (failBake) throw new Error("no pipeline");
          for (const share of [0.252, 0.254, 0.5, 1]) {
            await null;
            during(self, share);
            onProgress(share);
          }
        },
        releaseGlimpse() { this.lightBakePending = false; this.held = false; log.push("release"); },
        setRendererKind(kind) { this._kind = kind; log.push(`draw ${kind}`); },
      };
      Object.assign(self, {
        scene: {}, renderer: r, iceModeOn: false, _capturing: false,
        _preparingGlimpse: null, disableIceMode() {}, _autoTier: true,
        ui: { say: (m) => log.push(`say ${m}`) },
        _viewKwargs: () => ({}), _beginAutoTier: () => log.push("probe"),
        _wake: () => {},
      });
      return { self, log };
    }
    const out = {};
    {
      const { self, log } = viewer();
      await self._showGlimpse();
      out.back = { log: [...log], held: self.renderer.glimpseReady,
                   preparing: self._preparingGlimpse !== null };
      log.length = 0;
      self._showRenderer("witness");
      out.away = { log, held: self.renderer.glimpseReady };
    }
    {
      const { self, log } = viewer({ failBake: true });
      try { await self._showGlimpse(); out.failed = "drawn"; }
      catch (err) { out.failed = err.message; }
      out.failedState = { log, kind: self.renderer.rendererKind,
                          held: self.renderer.glimpseReady,
                          preparing: self._preparingGlimpse !== null };
    }
    {
      // A still owns the card: nothing to share it with, and its own words.
      const { self, log } = viewer();
      self._capturing = true;
      await self._prepareGlimpse();
      out.still = log;
    }
    {
      // Asked for twice, the second while the first fill is on its way.
      const { self, log } = viewer();
      const first = self._showGlimpse();
      const early = self.renderer.rendererKind;
      await Promise.all([first, self._showGlimpse()]);
      out.twice = { log, early };
    }
    for (const at of ["filling", "filled"]) {
      // A still begun while the shadows are made, over before they are or
      // after: it lets them go as it ends, witness being what is flown.
      let asked = false, end;
      const still = (v) => {
        asked = true;
        v._capturing = true;
        v._capture = { ended: new Promise((resolve) => { end = resolve; }) };
        v._wake = () => {};
      };
      const over = (v, log) => {
        v.renderer.releaseGlimpse();
        v._capturing = false;
        v._capture = null;
        log.push("still over");
        end();
      };
      const { self, log } = viewer({ during: (v, share) => {
        if (!asked && share > 0.3) still(v);
        if (at === "filling" && share === 1 && v._capture) over(v, log);
      } });
      const shown = self._showGlimpse();
      if (at === "filled") {
        await new Promise((ok) => setTimeout(ok, 20));
        log.push(`${self.renderer.rendererKind} under the still`);
        over(self, log);
      }
      await shown;
      out[`still ${at}`] = { log, held: self.renderer.glimpseReady };
    }
    for (const [name, other] of [["left", false], ["leftByOne", true]]) {
      // No longer wanted by who asked, a quarter of the way; and by one of two.
      let wanted = true;
      const { self, log } = viewer({ during: (_, share) => { wanted = share < 0.3; } });
      const asks = [self._showGlimpse(() => wanted)];
      if (other) asks.push(self._showGlimpse());
      await Promise.all(asks);
      out[name] = { log, kind: self.renderer.rendererKind, held: self.renderer.glimpseReady,
                    preparing: self._preparingGlimpse !== null };
    }
    {
      // Another field meanwhile, which holds a cache of its own.
      const { self, log } = viewer({ during: (v, share) => { if (share > 0.3) v.scene = {}; } });
      await self._showGlimpse();
      out.nextField = { log, held: self.renderer.glimpseReady };
    }
    process.stdout.write(JSON.stringify(out));
""")


def _viewer(day):
    return _node(_VIEWER_JS % ((SOAR / "viewer" / "witnessing.js").as_posix(),
                               json.dumps(day)))


@pytest.fixture(scope="module")
def day():
    return _viewer(True)


@pytest.fixture(scope="module")
def viewer():
    return _viewer(False)


def test_by_day_glimpse_is_lit_before_its_first_frame(day):
    """Its quick light, made while witness draws; none is held till it is
    whole, and one nobody wants any more is not held at all."""
    assert day["back"]["log"] == [
        "say Preparing Glimpse…", "light",
        "say Preparing Glimpse… (25%)",
        "say Preparing Glimpse… (50%)",
        "say Preparing Glimpse…",
        "lit", "done on the card", "draw glimpse", "probe"]
    assert day["away"]["log"] == ["draw witness", "release", "probe"]
    assert day["still"] == ["light", "lit", "done on the card"]
    assert day["twice"]["log"].count("light") == 1
    assert day["left"]["kind"] == "witness" and "lit" not in day["left"]["log"]
    assert day["leftByOne"]["kind"] == "glimpse"
    assert day["failed"] == "no pipeline"
    assert day["failedState"]["kind"] == "witness" and not day["failedState"]["held"]
    for at in ("filling", "filled"):
        got = day[f"still {at}"]
        assert got["log"].index("still over") < got["log"].index("draw glimpse")
        assert got["held"] is True


def test_back_to_glimpse_fills_the_cache_before_the_first_frame(viewer):
    back = viewer["back"]
    assert back["log"] == [
        "say Preparing Glimpse…",
        "allocate", "bake",
        "say Preparing Glimpse… (25%)",
        "say Preparing Glimpse… (50%)",
        "say Preparing Glimpse…",
        "shared", "done on the card", "draw glimpse", "probe"]
    assert back["held"] is True and back["preparing"] is False


def test_witness_lets_the_cache_go_after_it_is_drawing(viewer):
    away = viewer["away"]
    assert away["log"] == ["draw witness", "release", "probe"]
    assert away["held"] is False


def test_a_cache_that_cannot_be_filled_leaves_witness_drawing_without_it(viewer):
    assert viewer["failed"] == "no pipeline"
    state = viewer["failedState"]
    assert state["kind"] == "witness"
    assert state["held"] is False and state["preparing"] is False
    assert "release" in state["log"] and "draw glimpse" not in state["log"]


def test_a_still_fills_the_cache_at_once_and_says_nothing(viewer):
    assert viewer["still"] == ["allocate", "bake", "finish at once", "done on the card"]


def test_a_second_ask_waits_for_the_first_fill(viewer):
    """glimpse is not drawn on a part-filled cache, nor shown twice."""
    log = viewer["twice"]["log"]
    assert viewer["twice"]["early"] == "witness"
    assert log.count("allocate") == log.count("bake") == 1
    assert log.count("draw glimpse") == 1 and log.index("shared") < log.index("draw glimpse")


@pytest.mark.parametrize("at", ["filling", "filled"])
def test_a_still_meanwhile_is_waited_for_and_the_cache_made_again(viewer, at):
    """The still has the renderer until it ends, and the change comes after
    it, on shadows that are there."""
    got = viewer[f"still {at}"]
    log = got["log"]
    assert log.count("allocate") == 2 and log.count("draw glimpse") == 1
    assert log.index("still over") < log.index("draw glimpse")
    assert "glimpse under the still" not in log
    assert got["held"] is True


def test_a_fill_nobody_wants_any_more_is_left(viewer):
    """A visitor back in a mode with the choice, or with ice detection off
    again, keeps witness; where another still waits for glimpse, it comes."""
    left = viewer["left"]
    assert left["kind"] == "witness" and left["held"] is False
    assert left["preparing"] is False
    assert "shared" not in left["log"] and "(50%)" not in "".join(left["log"])
    both = viewer["leftByOne"]
    assert both["kind"] == "glimpse" and both["held"] is True
    assert both["log"].count("draw glimpse") == 1
    assert both["log"].count("allocate") == 1, "one fill, not begun again"


def test_a_fill_left_for_another_field_touches_nothing_of_its(viewer):
    assert viewer["nextField"]["held"] is True
    assert not {"release", "draw glimpse"} & set(viewer["nextField"]["log"])


_SHARE_JS = textwrap.dedent("""
    import { Renderer } from "%s";
    import { LIGHT_CACHE_SHARE } from "%s";

    // A card that does its work in order: each lot of planes takes planeS a
    // plane, and the viewer has a frame of frameS queued ahead of every lot.
    const CX = 1024;
    async function fill({ planeS, frameS }) {
      let now = 0, busy = 0;
      performance.now = () => now;
      const told = [];
      const pump = () => setImmediate(() => {
        told.sort((a, b) => a.at - b.at);
        const next = told.shift();
        if (!next) return;
        now = Math.max(now, next.at);
        next.resolve();
        pump();
      });
      const lots = [], shares = [];
      const r = Object.create(Renderer.prototype);
      Object.assign(r, {
        device: { queue: { onSubmittedWorkDone: () => {
          if (busy <= now) busy = now + 1000 * frameS;
          return new Promise((resolve) => { told.push({ at: busy, resolve }); pump(); });
        } } },
        _lightBake: { next: 0, cx: CX },
        bakePipelinePending: () => null,
        stepLightBake(planes) {
          const b = this._lightBake, n = Math.min(planes, b.cx - b.next);
          lots.push(n);
          busy += 1000 * planeS * n;
          b.next += n;
          if (b.next >= b.cx) this._lightBake = null;
        },
      });
      await r.shareLightBake({ onProgress: (share) => shares.push(share) });
      return { seconds: now / 1000, longest: Math.max(...lots) * planeS, lots: lots.length,
               planes: lots.reduce((a, b) => a + b, 0), shares };
    }
    process.stdout.write(JSON.stringify({ share: LIGHT_CACHE_SHARE, fills: {
      radeon: await fill({ planeS: 15 / CX, frameS: 0.05 }),
      fast: await fill({ planeS: 0.6 / CX, frameS: 0.015 }),
      idle: await fill({ planeS: 15 / CX, frameS: 0 }),
      slowest: await fill({ planeS: 60 / CX, frameS: 0.6 }),
    } }));
""")


@pytest.fixture(scope="module")
def share():
    return _node(_SHARE_JS % ((SOAR / "renderer.js").as_posix(),
                              (SOAR / "constants.js").as_posix()))


def test_the_fill_takes_its_share_of_the_card_and_no_more(share):
    """Utah on an integrated Radeon, 15 s of planes against frames of 50 ms:
    no lot longer than LIGHT_CACHE_SHARE frames, so the frames go on, and the
    whole is done in the time that share gives it. A card with 0.6 s of it is
    done in little over a second."""
    fills, times = share["fills"], share["share"]
    assert 0.8 * times * 0.05 <= fills["radeon"]["longest"] <= times * 0.05
    assert fills["radeon"]["seconds"] == pytest.approx(15 * (1 + 1 / times), rel=0.15)
    assert fills["fast"]["seconds"] <= 1.5


def test_the_fill_keeps_its_jobs_short(share):
    """With no frames ahead (a paused view), and with frames of 0.6 s."""
    fills = share["fills"]
    assert fills["idle"]["longest"] <= 0.03
    assert fills["idle"]["seconds"] == pytest.approx(15, rel=0.05)
    assert fills["slowest"]["longest"] <= 0.3


def test_the_fill_is_whole_and_says_how_far_it_is(share):
    for run in share["fills"].values():
        assert run["planes"] == 1024
        assert run["shares"] == sorted(run["shares"]) and run["shares"][-1] == 1
        assert len(run["shares"]) == run["lots"]
