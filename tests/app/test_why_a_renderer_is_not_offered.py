"""The render panel (panels/capture.js): which renderers it offers and why
witness is not one of them where it cannot draw the view (viewer/capturing.js
witnessStillWhyNot), which of its two buttons it has, and its counts, typed as
powers of two.

Thomas, 2026-12-20, of a greyed witness: 'This tooltip should be "Photon
density field not yet computed for Witness. Compute it in the Lighting model
panel."' Of a case whose ready-made lighting is not loaded yet: "This should
allow the user to use witness directly. it just loads before running the
still." Of Render in terminal in basic and cyberpunk: "These can just have the
button not show up", and "Diddo for witness". 2026-12-22, of the samples: "let's
have it show as 2^{text box} = N, for both samples rays per pixel". 2026-12-23,
of the ice crystals: "I think Id like to be able to choose the roughness and
habit in the Advanced on the still and sun panels."
"""

import json
import shutil
import subprocess

import pytest

from tests.app.test_lighting_screen import _DOM
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = _DOM + """
    Object.assign(Node.prototype, {
      isConnected: true,
      replaceChildren(...nodes) { this.children = nodes; },
      getContext: () => ({ clearRect() {}, putImageData() {} }),
    });
    globalThis.location = { search: "" };
    const { UI } = await import("SOAR/ui.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    const { capturing } = await import("SOAR/viewer/capturing.js");
    const { developing, unsetCamera } = await import("SOAR/viewer/developing.js");
    const { settings } = await import("SOAR/viewer/settings.js");
    const { beholding } = await import("SOAR/viewer/beholding.js");
    const methods = Object.defineProperties({}, Object.assign({},
      ...[witnessing, sunscreen, capturing, settings, developing, beholding].map(Object.getOwnPropertyDescriptors)));
    const { DEFAULT_CRYSTALS, kindOf } = await import("SOAR/crystals.js");
    const SUN = { azimuth: 65, elevation: 45.5 };
    const show = ({ mode = "research", witness = null, lights = 1, scene = {}, flown = "glimpse",
                    made = null,
                    ...over } = {}) => {
      const menu = new Node("div");
      const app = Object.create(methods);
      Object.defineProperty(app, "sceneLightings",
                            { value: Array.from({ length: lights }, () => ({ sun: SUN, ice: made })) });
      const ui = Object.assign(Object.create(UI.prototype), { app, menu, mode, panel: "capture",
                                                      open() {} });
      Object.assign(app, { ui, captureRenderer: null, captureStillTier: "high",
        witnessStillRays: 4, witnessStillNear: 0, captureOverlays: true,
        captureSize: [1280, 720], imageCamera: unsetCamera(), exposure: 2,
        toneMapWhitePoint: 15, toneMapGamma: 1.66, contrast: 1, beholdSpp: 1024,
        scene: { shape: [64, 64, 64], periodicDefault: true, hasIce: false, ...scene },
        crystals: DEFAULT_CRYSTALS, captureCrystals: null,
        sunAzimuth: 65, sunElevation: 45.5, haze: 0.04,
        beholdHazeKm: 160, beholdWind: 5,
        device: { limits: { maxStorageBufferBindingSize: 2 ** 31 } },
        renderer: { rendererKind: flown, periodic: true, witness,
                    glimpseIsQuick: !scene.nested } }, over);
      if (app.beholdRun) app.beholdRun.scene = app.scene;
      ui._panel_capture();
      const buttons = menu.all("button");
      const chips = (names) => buttons.filter((b) => names.includes(b.textContent));
      return {
        renderers: chips(["Glimpse", "Witness", "Behold"]).map(
          (b) => [b.textContent, b.classList.contains("on"), b.dataset.tip ?? null]),
        labels: menu.all("h3").map((h) => h.textContent),
        powers: menu.all("input").filter((i) => i.type === "number")
          .map((i) => [Number(i.value), Number(i.max)]),
        crystals: menu.all("div").filter((d) => d.className === "choice-row")
          .filter((d) => d.children[0].textContent.startsWith("Ice "))
          .map((d) => (d.all("option").find((o) => o.selected) ??
                       d.all("button").find((b) => b.classList.contains("on"))).textContent),
        picks: (name) => {
          menu.all("button").find((b) => b.textContent === name).click();
          return [app.captureCrystals, app.crystals.roughness, app.witnessStillWhyNot()];
        },
        locked: menu.all("fieldset")[0].disabled,
        types: (value) => {
          const box = menu.all("input").find((i) => i.type === "number");
          box.value = value;
          box.on.input();
          return [app.witnessStillRays, menu.all("span").map((s) => s.textContent)
            .find((words) => /^= |^0 to/.test(words))];
        },
        notes: menu.all("div").filter((d) => /^row (note|warn)$/.test(d.className))
          .map((d) => d.textContent),
        render: buttons.filter((b) => b.className.includes("item") &&
                                      /^(Render in|Stop)/.test(b.children[0]?.textContent))
          .map((b) => [b.children[0].textContent, Boolean(b.disabled)]) };
    };
    const lit = { periodic: true, sunAzimuth: 65, sunElevation: 45.5, lightingIndex: 0,
                  light: { ice: null } };
    const computed = { ...lit, sunElevation: 20, lightingIndex: null };
    const icy = { hasIce: true };
    const litIce = { ...lit, light: { ice: kindOf(DEFAULT_CRYSTALS) } };
    const icyGlimpse = show({ scene: icy, made: DEFAULT_CRYSTALS, witness: litIce });
    const typing = show({ captureRenderer: "witness" });
    console.log(JSON.stringify({
      typed: ["5", "", "1.5", "11", "0"].map(typing.types),
      held: show({ witness: lit }),
      ready: show(),
      unlit: show({ lights: 0 }),
      movedSun: show({ sunElevation: 10, witness: lit }),
      // The one held is for another sun, and the ready-made one for this.
      computedElsewhere: show({ witness: computed }),
      icy: { ...icyGlimpse, picked: ["Smooth", "Moderate"].map(icyGlimpse.picks) },
      icyWitness: show({ scene: icy, made: DEFAULT_CRYSTALS, captureRenderer: "witness" }),
      icyBehold: show({ scene: icy, captureRenderer: "behold" }),
      icyNest: show({ scene: { ...icy, nested: true } }),
      nest: show({ scene: { nested: true } }),
      unlitBasic: show({ lights: 0, mode: "basic" }),
      witness: show({ captureRenderer: "witness" }),
      chosen: show({ captureRenderer: "witness", lights: 0 }),
      rendering: show({ captureRenderer: "behold", beholdRun: { kind: "behold",
        size: [64, 36], status: "running", meter: true, exposure: 4 } }),
    }));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


TIP = ("Photon density field not yet computed for Witness. "
       "Compute it in the Lighting model panel.")


def tip(case):
    return dict((name, tip) for name, _, tip in case["renderers"])["Witness"]


def test_witness_is_offered_where_a_lighting_is_held_or_ready_made(out):
    assert tip(out["held"]) is None and tip(out["ready"]) is None


def test_witness_is_greyed_with_the_reason(out):
    assert tip(out["computedElsewhere"]) is None
    for name in ("unlit", "movedSun"):
        assert tip(out[name]) == TIP, name
    # Basic mode's menu has no such panel.
    assert tip(out["unlitBasic"]) == "Photon density field not yet computed for Witness."
    assert "nest" in tip(out["nest"])


def test_the_settings_are_a_running_renders(out):
    assert out["rendering"]["locked"] and not out["ready"]["locked"]
    assert out["rendering"]["render"] == [["Stop", False]]


def test_the_two_buttons(out):
    here, there = ["Render in browser", False], ["Render in terminal", False]
    assert out["ready"]["render"] == [here, there]
    assert out["unlitBasic"]["render"] == [here]
    assert out["witness"]["render"] == [here]
    # Witness chosen, and its light gone since: the reason is on the panel.
    assert out["chosen"]["render"] == [["Render in browser", True]]
    assert TIP in out["chosen"]["notes"]


def test_the_labels_and_the_rays(out):
    assert out["ready"]["labels"] == ["Renderer", "Size", "Quality"]
    assert out["witness"]["labels"] == ["Renderer", "Size", "Rays per pixel",
                                        "March toward the sun"]
    assert out["witness"]["powers"] == [[2, 10]]
    assert out["witness"]["notes"][0].startswith("Loads its lighting first. ")


def test_a_power_typed_is_the_count_and_anything_else_is_not(out):
    assert out["typed"] == [[32, "= 32"], [32, "0 to 10"], [32, "0 to 10"],
                            [32, "0 to 10"], [1, "= 1"]]


def test_the_ice_crystals_are_the_stills_own_choice(out):
    """In every renderer's Advanced where the field has ice, but over a nest,
    whose march knows none. The view's until one is chosen, which is the
    image's alone; and a lighting of other crystals does not light it."""
    for name in ("icy", "icyWitness", "icyBehold"):
        assert out[name]["crystals"] == ["8 columns", "Moderate"], name
    assert out["icyNest"]["crystals"] == [] and out["ready"]["crystals"] == []
    smooth, moderate = out["icy"]["picked"]
    assert smooth == [{"habit": "8 columns", "roughness": "smooth"}, "moderate", TIP]
    assert moderate == [None, "moderate", None]
