"""The pause menu's "Lighting model" row: glimpse or witness, in research
mode only, and the one switch between them (viewer/witnessing.js
toggleRenderer). And the keys, none of which switches, and all of which the
first-flight tutorial refuses, since they would take the reader elsewhere.

Asked for by Thomas on 2026-12-18: 'a clear "lighting model" toggle directly
in the main esc menu (research mode only)', and then "I think i dont want
G."."""

import json
import re
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

# As much of a document as the menu's rows are built from.
_DOM = """
    class Node {
      constructor(tag) {
        Object.assign(this, { tag, children: [], dataset: {}, style: {},
                              className: "", textContent: "", on: {} });
        const has = new Set();
        this.classList = { contains: (c) => has.has(c), add: (c) => has.add(c),
          toggle: (c, on) => (on ? has.add(c) : has.delete(c)) };
      }
      append(...nodes) { this.children.push(...nodes); }
      setAttribute() {}
      addEventListener(type, f) { this.on[type] = f; }
      click() { this.on.click(); }
      get firstChild() { return this.children[0]; }
      all(tag) {
        return this.children.flatMap((c) => c instanceof Node
          ? [...(c.tag === tag ? [c] : []), ...c.all(tag)] : []);
      }
    }
    globalThis.document = { createElement: (tag) => new Node(tag) };
"""

_JS = _DOM + """
    const { UI } = await import("SOAR/ui.js");
    const { MODES } = await import("SOAR/panels/modes.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { input } = await import("SOAR/viewer/input.js");
    globalThis.HTMLElement = class {};

    const OLD = { hasIce: true, iceFileOutdated: true };
    const NEST = { nested: true };
    const CITY = { city: true };
    const cases = {
      lit: {}, flyingWitness: { kind: "witness" }, unlit: { lightings: [] },
      old: { scene: OLD }, nest: { scene: NEST }, city: { scene: CITY },
    };
    const out = { rows: {}, modes: {}, refused: {} };
    for (const [name, c] of Object.entries(cases)) {
      // What the row does, on a viewer of its own each time.
      const run = async (act) => {
        const said = [], did = [];
        const viewer = Object.assign(
          Object.create(Object.defineProperties(
            {}, Object.getOwnPropertyDescriptors(witnessing))), {
            scene: c.scene ?? {}, iceModeOn: false,
            renderer: { rendererKind: c.kind ?? "glimpse", periodic: true,
                        witness: { periodic: true, sunAzimuth: 65, sunElevation: 45.5 } },
            ui: { say: (message) => said.push(message) },
            openSunScreen: () => did.push("sun screen"),
            async setRenderer(kind) {
              did.push(kind);
              this.renderer.rendererKind = kind;
            },
          });
        if (c.lightings) {
          viewer.renderer.witness = null;
          Object.defineProperty(viewer, "sceneLightings", { value: c.lightings });
        }
        const row = UI.prototype._lightingModelRow.call({ app: viewer });
        const buttons = row.all("button");
        const notes = row.all("span").filter((s) => s.className === "note");
        const drawn = { label: row.all("span")[0].textContent,
          choices: buttons.map((b) => b.textContent),
          on: buttons.filter((b) => b.classList.contains("on")).map((b) => b.textContent),
          note: notes[0].textContent };
        act(viewer, buttons);
        await new Promise((resolve) => setTimeout(resolve, 0));
        return { drawn, said, did };
      };
      const other = (v, buttons) => buttons.find(
        (b) => b.textContent !== v.renderer.rendererKind);
      const same = (v, buttons) => buttons.find(
        (b) => b.textContent === v.renderer.rendererKind);
      out.rows[name] = {
        picked: await run((v, b) => other(v, b).click()),
        current: await run((v, b) => same(v, b).click()),
      };
    }
    for (const mode of Object.keys(MODES)) {
      out.modes[mode] = UI.prototype.allows.call({ mode }, "lightingModel");
    }

    // The menu is drawn again when the picture changes hands, whoever asked.
    out.reopened = ["main", "quality", "witnessSun", null].map((panel) => {
      const opened = [];
      witnessing._showRenderer.call({
        iceModeOn: false, renderer: { setRendererKind() {}, releaseLightCache() {} },
        ui: { panel, open: (name) => opened.push(name) },
        _beginAutoTier() {}, _wake() {} }, "witness");
      return opened;
    });

    // The sun screen picking witness opens, with no lighting held and with one.
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    out.sunScreen = {};
    for (const [name, witness, tiled] of [["first", null, true],
                                          ["held", { periodic: true }, true],
                                          ["retiled", { periodic: true }, false]]) {
      const app = Object.create(Object.defineProperties({}, {
        ...Object.getOwnPropertyDescriptors(witnessing),
        ...Object.getOwnPropertyDescriptors(sunscreen) }));
      Object.assign(app, { scene: { bmax: [1e4, 1e4, 1e4], periodicDefault: true },
        renderer: { periodic: tiled, witness: witness && { ...witness, light: null } },
        sunAzimuth: 180, sunElevation: 45, sunZenith: 45, sunCompass: "S",
        lightingPhotons: 10_000_000 });
      const before = { kind: witness ? "witness" : "glimpse", azimuth: 180,
                       elevation: 45, periodic: true };
      const words = (computing, panel) => {
        app._sunScreen = { before, hazeDry: 5e-5, error: null, computing };
        const ui = Object.create(UI.prototype);
        Object.assign(ui, { app, menu: new Node("div"), panel });
        ui[`_panel_${panel}`]();
        const cancel = ui.menu.all("button").find(
          (b) => b.children[0]?.textContent === "Cancel");
        return { title: ui.menu.all("p")[0].textContent,
                 cancel: cancel.children[1].textContent };
      };
      out.sunScreen[name] = {
        choosing: words(null, "witnessSun"),
        computing: words({ stage: "Computing photon density", share: null,
          recipe: { sunElevation: 45, sunAzimuth: 180, photons: 1e7,
                    air: { haze_dry: 5e-5 } } }, "witnessComputing") };
    }

    // Every key the flight answers is refused while the tutorial runs.
    const answered = [...input._onKeyDown.toString().matchAll(/case "([^"]+)"/g)]
      .map((m) => m[1]);
    for (const key of answered) {
      let refused = 0;
      input._onKeyDown.call({ _wake() {},
        tutorial: { active: true, asksFor: () => false, refuse: () => { refused += 1; } },
        ui: { isOpen: true } },
        { key, preventDefault() {}, target: null });
      out.refused[key] = refused;
    }
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def got():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_posix())],
        capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout)


def test_the_row_offers_the_two_and_shows_the_one_drawing(got):
    for name, case in got["rows"].items():
        drawn = case["picked"]["drawn"]
        assert drawn["label"] == "Lighting model"
        assert drawn["choices"] == ["glimpse", "witness"]
        assert drawn["on"] == ["witness" if name == "flyingWitness" else "glimpse"]
        assert drawn["note"]


def test_picking_the_other_switches_and_says_so(got):
    lit, flying = (got["rows"][k]["picked"] for k in ("lit", "flyingWitness"))
    assert lit["did"] == ["witness"]
    assert lit["said"] == ["witness, lit by the sun at azimuth 65°, elevation 45.5°."]
    assert flying["did"] == ["glimpse"] and flying["said"] == ["glimpse draws."]
    assert got["rows"]["unlit"]["picked"]["did"] == ["sun screen"]
    for name in ("old", "nest", "city"):
        assert got["rows"][name]["picked"]["did"] == []
        [said] = got["rows"][name]["picked"]["said"]
        # The row's own note gives the same reason before it is picked.
        assert said == "Not switched to witness: " + got["rows"][name]["picked"]["drawn"]["note"]


def test_picking_the_one_drawing_does_nothing(got):
    for name, case in got["rows"].items():
        assert case["current"]["did"] == [] and case["current"]["said"] == [], name


def test_research_mode_alone_has_it(got):
    assert got["modes"] == {"research": True, "basic": False, "cyberpunk": False}


def test_the_pause_menu_is_drawn_again_when_the_picture_changes_hands(got):
    assert got["reopened"] == [["main"], [], [], []]


def test_the_sun_screen_names_only_a_lighting_there_is(got):
    """Opened for witness's first lighting, it has no sun to change and no
    lighting to put back."""
    first, held, retiled = (got["sunScreen"][k] for k in ("first", "held", "retiled"))
    assert first["choosing"] == {"title": "Choose a sun", "cancel": "Back to glimpse"}
    assert first["computing"]["cancel"] == "Back to glimpse"
    assert held["choosing"] == {"title": "Change the sun",
                                "cancel": "Back to the sun and the lighting you had"}
    assert held["computing"]["cancel"] == held["choosing"]["cancel"]
    assert retiled["choosing"] == {
        "title": "Change the sun",
        "cancel": "Back to the sun, the tiling and the lighting you had"}


def test_the_tutorial_refuses_every_key_the_flight_answers(got):
    assert {"i", "k", "p", "F12"} <= set(got["refused"])
    assert all(n == 1 for n in got["refused"].values()), got["refused"]


def test_no_key_switches_and_nothing_says_one_does(got):
    assert "g" not in got["refused"], "the flight answers G again"
    named = [f"{path.relative_to(SOAR)}: {line.strip()}"
             for path in sorted([*SOAR.glob("*.js"), *SOAR.glob("viewer/*.js"),
                                 *SOAR.glob("*.html")])
             for line in path.read_text().splitlines() if re.search(r"\bG\b", line)]
    assert named == []
