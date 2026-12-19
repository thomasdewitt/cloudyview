"""Where witness is not to be had, the panel says why in its own words: the
still panel where it greys witness (viewer/capturing.js witnessStillWhyNot;
a tip alone needs a mouse over it), and the terminal panel under witness,
which offers the other two renderers' commands only."""

import json
import shutil
import subprocess

import pytest

from tests.app.test_lighting_model_row import _DOM
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = _DOM + """
    const { UI } = await import("SOAR/ui.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { capturing } = await import("SOAR/viewer/capturing.js");
    const words = (menu) => menu.all("div")
      .filter((d) => d.className === "row note").map((d) => d.textContent);
    const panel = (name, app) => {
      const menu = new Node("div");
      UI.prototype[name].call({ app, menu, open() {}, _header: () => new Node("h2"),
                                _backButton: () => new Node("button"),
                                _captureWitness() {} });
      return { said: words(menu),
               greyed: menu.all("button").filter((b) => b.disabled)
                           .map((b) => b.textContent) };
    };
    const viewer = (over, witness) => Object.assign(
      Object.create(Object.defineProperties({}, {
        ...Object.getOwnPropertyDescriptors(witnessing),
        ...Object.getOwnPropertyDescriptors(capturing) })), {
        scene: {}, captureRenderer: null, captureStillTier: "high",
        sunAzimuth: 65, sunElevation: 45.5, ui: { allows: () => true },
        renderer: { rendererKind: "glimpse", periodic: true, witness } }, over);
    const lit = { periodic: true, sunAzimuth: 65, sunElevation: 45.5 };
    const still = (over, witness) => panel("_panel_capture", viewer(over, witness));
    const terminal = (witnessActive) => panel("_panel_terminal",
      { renderer: { witnessActive }, terminalRenderer: "glimpse", scene: {},
        glimpseCommand: () => "glimpse" });
    const out = {
      lit: still({}, lit),
      unlit: still({}, null),
      nest: still({ scene: { nested: true } }, null),
      movedSun: still({ sunElevation: 10 }, lit),
      unlitBasic: still({ ui: { allows: () => false } }, null),
      chosen: still({ captureRenderer: "witness" }, null),
      rendering: still({ beholdRun: { status: "running" } }, null),
      terminal: { glimpse: terminal(false).said, witness: terminal(true).said },
    };
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_still_panel_says_why_witness_is_greyed(out):
    assert out["lit"] == {"said": [], "greyed": []}
    for name in ("unlit", "nest", "movedSun"):
        assert out[name]["greyed"] == ["witness"], name
        (said,) = out[name]["said"]
        assert said.startswith("No witness still: "), name
        assert said.endswith(".") and not said.endswith(".."), said
    # The menu's row is named in a mode that has it.
    assert "Lighting model in the menu" in out["unlit"]["said"][0]
    assert "menu" not in out["unlitBasic"]["said"][0]
    assert "nest" in out["nest"]["said"][0]
    assert "elevation 10.0°" in out["movedSun"]["said"][0]
    # Save says it where witness is the choice, and behold's run greys all.
    assert out["chosen"]["said"] == out["rendering"]["said"] == []


def test_the_terminal_panel_says_there_is_no_command_for_witness(out):
    assert not any("witness" in line for line in out["terminal"]["glimpse"])
    assert any("no command for this view as witness draws it" in line
               for line in out["terminal"]["witness"])
