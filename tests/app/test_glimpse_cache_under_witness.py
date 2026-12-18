"""glimpse's stored sun shadows (the cache of the depth toward the sun,
soar-light-tau) are let go while witness draws, and made again at once,
before glimpse's first frame, on the way back (viewer/witnessing.js
_showGlimpse; renderer.js releaseLightCache). Decided 2026-12-17: the
cache is 992 MiB on Utah's field, and its own work 0.4 to 0.6 s
(benchmarking/2026-12-17-browser-lighting/results.md)."""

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
      _lightCacheReady: true, witness: {},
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
    # glimpse cannot be drawn on the stand-in: every march reads the cache.
    assert "let go while witness drew" in got["glimpse"]
    assert got["kind"] == "witness"


_VIEWER_JS = textwrap.dedent("""
    import { witnessing } from "%s";

    function viewer({ failBake = false } = {}) {
      const log = [];
      const self = Object.create(witnessing);
      const r = {
        _kind: "witness", held: false,
        get rendererKind() { return this._kind; },
        get witnessActive() { return this._kind === "witness"; },
        get lightCacheHeld() { return this.held; },
        device: { queue: { onSubmittedWorkDone: async () => log.push("done on the card") } },
        async allocateLightCache() { this.held = true; log.push("allocate"); },
        startLightBake() { log.push(`bake, frames held ${self._preparingGlimpse}`); },
        async finishLightBake() {
          if (failBake) throw new Error("no pipeline");
          log.push("finish");
        },
        releaseLightCache() { this.held = false; log.push("release"); },
        setRendererKind(kind) { this._kind = kind; log.push(`draw ${kind}`); },
      };
      Object.assign(self, {
        scene: {}, renderer: r, iceModeOn: false, _capturing: false,
        _preparingGlimpse: false,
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
      out.back = { log: [...log], held: self.renderer.lightCacheHeld,
                   preparing: self._preparingGlimpse };
      log.length = 0;
      self._showRenderer("witness");
      out.away = { log, held: self.renderer.lightCacheHeld };
    }
    {
      const { self, log } = viewer({ failBake: true });
      try { await self._showGlimpse(); out.failed = "drawn"; }
      catch (err) { out.failed = err.message; }
      out.failedState = { log, kind: self.renderer.rendererKind,
                          held: self.renderer.lightCacheHeld,
                          preparing: self._preparingGlimpse };
    }
    process.stdout.write(JSON.stringify(out));
""")


@pytest.fixture(scope="module")
def viewer():
    return _node(_VIEWER_JS % (SOAR / "viewer" / "witnessing.js").as_posix())


def test_back_to_glimpse_fills_the_cache_before_the_first_frame(viewer):
    back = viewer["back"]
    assert back["log"] == [
        "say Preparing glimpse's stored sun shadows…",
        "allocate", "bake, frames held true", "finish", "done on the card",
        "draw glimpse", "probe"]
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
