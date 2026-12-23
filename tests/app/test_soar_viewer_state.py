"""The Viewer's state across a load and a nest removal, under node.

Two groups, each under the docstring of the file it was merged from: a
setting the UI drives while a field is still loading, and the light made
again when a nest is removed. Both drive Viewer.prototype methods against
stubs; no GPU, no DOM.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO


# =============================================================================
# Merged from test_soar_load_panels
#
# Settings the UI drives while a field is still loading.
#
# Opening a local file asks questions — which group, which units — and those
# questions are menu panels. So the UI raises panels during a window in which
# _releaseField has already nulled the renderer and the new one does not exist
# yet, and anything a panel drives on its way up meets a half-built viewer.
#
# The Quality panel's live preview is driven exactly that way (UI.open and
# UI.close both sync it), and it went straight at the renderer. Loading a
# multi-group file therefore died with "can't access property setHoldMode,
# this.renderer is null", which the app reported as "Could not open this
# field" — a nesting fix from the same morning looked like it had broken file
# loading, when what had broken was the panel machinery underneath it. Demos
# never showed it: a demo asks no questions, so no panel goes up mid-load.
#
# The fix is not a skipped call. The mode is remembered on the viewer and
# applied to whichever renderer appears, so it survives the gap rather than
# depending on an argument about which panels can be open while a field loads.
# That is what these pin, on the real prototype method against stubs — no GPU
# and no DOM are involved in either half.
#
# Skips only without node.
# =============================================================================


VIEWER_JS = REPO / "web" / "soar" / "viewer.js"

_NEEDS_NODE_AND_VIEWER = pytest.mark.skipif(
    shutil.which("node") is None or not VIEWER_JS.exists(),
    reason="needs node and web/soar/viewer.js")


_PANELS_JS = textwrap.dedent("""
    import { Viewer } from "%s";
    import * as K from "%s";

    // The half-built viewer of a load in progress: no renderer, and the
    // wake machinery present because setHoldMode ends by calling it.
    const halfBuilt = () => {
      const v = Object.create(Viewer.prototype);
      v.renderer = null;
      v._holdMode = K.DEFAULT_HOLD_MODE;
      v._sleeping = false;
      v.stop = false;
      v._disposed = false;
      v._marchPending = false;
      return v;
    };

    const out = {};

    // 1. What a load-time panel does, which used to throw.
    const loading = halfBuilt();
    try {
      loading.setHoldMode("live");
      out.duringLoad = { threw: false, remembered: loading._holdMode };
    } catch (err) {
      out.duringLoad = { threw: true, message: String(err.message || err) };
    }

    // 2. And the value a renderer is handed is defined even on a viewer
    // whose constructor never ran — the field and the getter's default say
    // the same thing, so no build order can feed it undefined.
    out.defaultOnABareObject = Object.create(Viewer.prototype).holdMode;

    // 3. The renderer that turns up afterwards is told, not left behind.
    const applied = [];
    loading.renderer = { setHoldMode: (m) => applied.push(m) };
    loading.setHoldMode(loading._holdMode);
    out.appliedAfterwards = applied;

    // 4. With a renderer present it still forwards, and still remembers.
    const flying = halfBuilt();
    const seen = [];
    flying.renderer = { setHoldMode: (m) => seen.push(m) };
    flying.setHoldMode("still");
    out.whileFlying = { forwarded: seen, remembered: flying._holdMode };

    process.stdout.write(JSON.stringify(out));
""") % (VIEWER_JS.as_posix(),
        (REPO / "web" / "soar" / "constants.js").as_posix())


@pytest.fixture(scope="module")
def result():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _PANELS_JS],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


@_NEEDS_NODE_AND_VIEWER
def test_a_panel_may_set_the_hold_mode_with_no_renderer_present(result):
    during = result["duringLoad"]
    assert during["threw"] is False, during.get("message")
    assert during["remembered"] == "live"


@_NEEDS_NODE_AND_VIEWER
def test_the_mode_survives_the_gap_and_reaches_the_next_renderer(result):
    """Remembered, not skipped: the setting outlives the load."""
    assert result["appliedAfterwards"] == ["live"]


@_NEEDS_NODE_AND_VIEWER
def test_the_mode_handed_to_a_new_renderer_is_never_undefined(result):
    """setHoldMode throws on an unknown mode, so an uninitialised field here
    would fail every load rather than only the ones that ask questions."""
    assert result["defaultOnABareObject"] == "still"


@_NEEDS_NODE_AND_VIEWER
def test_a_renderer_that_is_present_is_still_told_directly(result):
    flying = result["whileFlying"]
    assert flying["forwarded"] == ["still"]
    assert flying["remembered"] == "still"


# =============================================================================
# A nest removed.
#
# The light in hand carries the nest's shadows and its share of the volume, so
# the field is lit again without it, and the nest's texture goes only once that
# light draws. Where it cannot be made the nest stays, and the menu's row with
# it. What witness has lit and behold's tracer are of the field with the nest,
# and go with it. Driven under node against a stub viewer.
# =============================================================================


_NEEDS_NODE = pytest.mark.skipif(shutil.which("node") is None,
                                 reason="needs node")

_REMOVAL_JS = textwrap.dedent("""
    import { Viewer } from "%s";
    const run = async ({ nest = { texture: { destroy() {} } }, fits = true, left = false, witness = false } = {}) => {
      const calls = [];
      const scene = {
        nest, detachNest() { const n = this.nest; this.nest = null; return n; },
        readersDone: async () => {}, computedLights: ["lit with it"] };
      const self = {
        scene,
        async _showGlimpse() {
          calls.push(`glimpse ${scene.nest ? "with" : "without"} it`);
          if (!fits) throw new Error("no room");
          this.renderer.witnessActive = false;
        },
        _glimpseLightEvent: (err) => calls.push(err.message),
        _dropBeholdTracer: async () => { calls.push("tracer gone"); },
        device: { queue: { onSubmittedWorkDone: async () => {} } },
        renderer: {
          quickFits: true, witnessActive: witness,
          setWitness: (w) => calls.push(`witness ${w}`),
          async refit() {
            calls.push(`lit ${scene.nest ? "with" : "without"} it`);
            this.quickFits = fits;
            if (left) self.scene = {};
          },
        },
        ui: { panel: "main", say: (words) => calls.push(words),
              open: () => calls.push(`menu ${scene.nest ? "with" : "without"} it`) },
      };
      if (nest) nest.texture.destroy = () => calls.push("texture gone");
      await Viewer.prototype.removeNest.call(self);
      await new Promise((resolve) => setTimeout(resolve, 0));
      return witness ? { calls, lights: self.scene.computedLights,
                         kept: scene.nest !== null } : calls;
    };
    process.stdout.write(JSON.stringify({
      removed: await run(), none: await run({ nest: null }),
      unlit: await run({ fits: false }), left: await run({ left: true }),
      witness: await run({ witness: true }),
      witnessStays: await run({ witness: true, fits: false }) }));
""") % (REPO / "web" / "soar" / "viewer.js").as_posix()


@pytest.fixture(scope="module")
def calls():
    proc = subprocess.run(["node", "--input-type=module", "-e", _REMOVAL_JS],
                          capture_output=True, text=True, cwd=REPO,
                          env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


@_NEEDS_NODE
def test_a_nest_goes_once_the_light_without_it_draws(calls):
    c = calls["removed"]
    assert c[:2] == ["menu without it", "lit without it"]
    assert "texture gone" in c[2:] and "Nested field removed." in c[2:]


@_NEEDS_NODE
def test_a_nest_stays_where_the_field_could_not_be_lit_without_it(calls):
    assert calls["unlit"] == ["menu without it", "lit without it", "menu with it"]


@_NEEDS_NODE
def test_a_nest_of_a_field_left_meanwhile_still_gives_its_texture_back(calls):
    assert calls["left"] == ["menu without it", "lit without it", "texture gone"]


@_NEEDS_NODE
def test_with_no_nest_nothing_is_lit_again(calls):
    assert calls["none"] == ["menu without it"]


@_NEEDS_NODE
def test_what_was_made_with_the_nest_goes_with_it(calls):
    """Witness draws a light of the field with the nest, so glimpse takes over;
    the lightings computed and behold's tracer go before the texture does."""
    c = calls["witness"]["calls"]
    assert c[:4] == ["menu without it", "glimpse without it", "witness null", "tracer gone"]
    assert "texture gone" in c[4:]
    assert calls["witness"]["lights"] == [] and not calls["witness"]["kept"]


@_NEEDS_NODE
def test_witness_draws_on_where_glimpse_cannot_light_what_is_left(calls):
    stays = calls["witnessStays"]
    assert stays["calls"] == ["menu without it", "glimpse without it", "no room",
                              "menu with it"]
    assert stays["kept"] and stays["lights"] == ["lit with it"]
