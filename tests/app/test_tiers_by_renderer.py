"""Max is witness's alone: what a menu offers glimpse stops at High, and a
choice of Max made under witness is High wherever glimpse draws and Max again
where witness does. Under node, with the viewer's own methods."""

import json
import subprocess

import pytest

from tests.conftest import REPO

_JS = """
const K = await import("SOAR/constants.js");
const { Viewer } = await import("SOAR/viewer.js");
const flight = (kind) => Object.assign(Object.create(Viewer.prototype), {
  _byHand: new Set(["haze"]), _captureVideoTier: null, _tierChosen: null,
  _autoTier: true, qualityTier: "medium", probes: 0,
  renderer: { rendererKind: kind, qualityTier: "medium", parkedSppOverride: null,
              setQualityTier(t) { this.qualityTier = t; }, releaseGlimpse() {},
              get glimpseReady() { return true; },
              setRendererKind(k) { this.rendererKind = k; } },
  ui: { panel: null, open() {} }, disableIceMode() {}, _wake() {},
  _applyTierDefaults(t) { this.defaults = t; }, _resetQualityOverrides() {},
  _beginAutoTier() { this.probes++; },
});
const v = flight("witness");
v.setQualityTier("max");
const at = () => [v.renderer.rendererKind, v.qualityTier, v.renderer.qualityTier];
const seen = [at()];
v._captureVideoTier = "max";
const video = [v.captureVideoTier];
v._showRenderer("glimpse"); seen.push(at()); video.push(v.captureVideoTier);
const custom = [v.capturePresetTier("custom")];
v._showRenderer("witness"); seen.push(at());
custom.push(v.capturePresetTier("custom"), v.capturePresetTier("custom", "witness"));
const opens = [v._startingQualityTier(), v.qualityTier];
const auto = flight("witness");
auto._showRenderer("glimpse");
let unknown = null;
try { K.tierFor("glimpse", "ultra"); } catch (e) { unknown = e.message; }
console.log(JSON.stringify({ glimpse: K.tiersFor("glimpse"),
  witness: K.tiersFor("witness"), seen, video, custom, opens,
  hand: [...v._byHand], probes: [v.probes, auto.probes], unknown }));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e",
         _JS.replace("SOAR", (REPO / "web" / "soar").as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_glimpses_menus_stop_at_high(out):
    assert out["glimpse"] == ["high", "medium", "low", "minimal"]
    assert out["witness"] == ["max", "high", "medium", "low", "minimal"]
    assert "ultra" in out["unknown"]


def test_max_chosen_under_witness_is_high_under_glimpse_and_max_again(out):
    assert out["seen"] == [["witness", "max", "max"], ["glimpse", "high", "high"],
                           ["witness", "max", "max"]]
    assert out["hand"] == ["haze"]          # what was set by hand stays set
    assert out["probes"] == [0, 1]          # only the app's own choice is measured


def test_a_video_and_a_custom_still_have_a_tier_their_renderer_has(out):
    assert out["video"] == ["max", "high"]
    assert out["custom"] == ["high", "high", "max"]


def test_the_next_field_opens_with_glimpse(out):
    assert out["opens"] == ["high", "high"]
