"""The render panel (panels/capture.js): which renderers it offers and why
witness is not one of them where it cannot draw the view (viewer/capturing.js
witnessStillWhyNot), and which of its two buttons it has.

Thomas, 2026-12-20, of a greyed witness: 'This tooltip should be "Photon
density field not yet computed for Witness. Compute it in the Lighting model
panel."' Of a case whose ready-made lighting is not loaded yet: "This should
allow the user to use witness directly. it just loads before running the
still." Of Render in terminal in basic and cyberpunk: "These can just have the
button not show up", and "Diddo for witness".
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
    globalThis.location = { search: "" };
    const { UI } = await import("SOAR/ui.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    const { capturing } = await import("SOAR/viewer/capturing.js");
    const methods = Object.defineProperties({}, Object.assign({},
      ...[witnessing, sunscreen, capturing].map(Object.getOwnPropertyDescriptors)));
    const SUN = { azimuth: 65, elevation: 45.5 };
    const show = ({ mode = "research", witness = null, lights = 1, scene = {}, flown = "glimpse",
                    ...over } = {}) => {
      const menu = new Node("div");
      const app = Object.create(methods);
      Object.defineProperty(app, "sceneLightings",
                            { value: Array.from({ length: lights }, () => ({ sun: SUN })) });
      const ui = Object.assign(Object.create(UI.prototype), { app, menu, mode, open() {} });
      Object.assign(app, { ui, captureRenderer: null, captureStillTier: "high",
        witnessStillRays: 4, witnessStillNear: 0, captureOverlays: true,
        captureSize: [1280, 720],
        scene: { shape: [64, 64, 64], periodicDefault: true, ...scene },
        sunAzimuth: 65, sunElevation: 45.5,
        renderer: { rendererKind: flown, periodic: true, witness } }, over);
      ui._panel_capture();
      const buttons = menu.all("button");
      const chips = (names) => buttons.filter((b) => names.includes(b.textContent));
      return {
        renderers: chips(["Glimpse", "Witness", "Behold"]).map(
          (b) => [b.textContent, b.classList.contains("on"), b.dataset.tip ?? null]),
        labels: menu.all("h3").map((h) => h.textContent),
        rays: buttons.filter((b) => ["1", "4"].includes(b.textContent)).map((b) => b.textContent),
        notes: menu.all("div").filter((d) => /^row (note|warn)$/.test(d.className))
          .map((d) => d.textContent),
        render: buttons.filter((b) => b.className.includes("item") &&
                                      b.children[0]?.textContent.startsWith("Render in"))
          .map((b) => [b.children[0].textContent, Boolean(b.disabled)]) };
    };
    const lit = { periodic: true, sunAzimuth: 65, sunElevation: 45.5, lightingIndex: 0 };
    const computed = { ...lit, sunElevation: 20, lightingIndex: null };
    console.log(JSON.stringify({
      held: show({ witness: lit }),
      ready: show(),
      unlit: show({ lights: 0 }),
      movedSun: show({ sunElevation: 10, witness: lit }),
      // The ready-made one is for this sun; the one held took a wait.
      computedElsewhere: show({ witness: computed }),
      nest: show({ scene: { nested: true } }),
      unlitBasic: show({ lights: 0, mode: "basic" }),
      witness: show({ captureRenderer: "witness" }),
      chosen: show({ captureRenderer: "witness", lights: 0 }),
      rendering: show({ beholdRun: { status: "running" } }),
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
    for name in ("unlit", "movedSun", "computedElsewhere"):
        assert tip(out[name]) == TIP, name
    # Basic mode's menu has no such panel.
    assert tip(out["unlitBasic"]) == "Photon density field not yet computed for Witness."
    assert "nest" in tip(out["nest"])
    assert [t for _, _, t in out["rendering"]["renderers"]] == ["Behold is rendering"] * 2 + [None]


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
    assert out["witness"]["labels"] == ["Renderer", "Size", "Rays per pixel"]
    assert out["witness"]["rays"] == ["1", "4"]
    assert out["witness"]["notes"][0].startswith("Loads its ready-made lighting first. ")
