"""The lighting screen (panels/light.js): glimpse or witness, in research
mode only, and the one way a hand changes it (viewer/witnessing.js
pickRenderer); what its way out says; and the picture staying witness's until
something is chosen that witness cannot draw (viewer/sunscreen.js). And the
keys, none of which switches, and all of which the first-flight tutorial
refuses, since they would take the reader elsewhere.

Asked for by Thomas on 2026-12-21: 'one button, "Lighting model & time of
day" ... That goes to the bake screen, with either all controls shown
(witness), or just sun positioning (glimpse).' On 2026-12-18, of a key for
it: "I think i dont want G."."""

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
    globalThis.location = { search: "" };
    const { UI } = await import("SOAR/ui.js");
    const { MODES } = await import("SOAR/panels/modes.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    const { settings } = await import("SOAR/viewer/settings.js");
    const { ice } = await import("SOAR/viewer/ice.js");
    const { input } = await import("SOAR/viewer/input.js");
    globalThis.HTMLElement = class {};
    console.error = () => {};
    const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
    const methods = Object.defineProperties({}, Object.assign({},
      ...[witnessing, sunscreen, settings, ice].map(Object.getOwnPropertyDescriptors)));
    const light = { air: { haze_dry: 5e-5, relative_humidity: 0.8 } };

    // A viewer over a case, with the UI's own panels on a document of stubs.
    // `slow` holds glimpse back until `ready` is called.
    const viewer = ({ kind = "glimpse", scene = {}, lit = true, tiled = true,
                      slow = false, mode = "research" } = {}) => {
      const log = [];
      let ready = () => {};
      const app = Object.create(methods);
      const ui = Object.assign(Object.create(UI.prototype), {
        app, mode, panel: null, menu: new Node("div"),
        say: (message) => log.push(`say ${message}`),
        open(panel) {
          this._leaving(panel);
          this.panel = panel;
          log.push(`open ${panel}`);
          this.menu = new Node("div");
          this[`_panel_${panel}`]?.();
        } });
      ui._panel_main = () => {};
      Object.defineProperty(app, "sceneLightings",
                            { value: lit ? [{ sun: { azimuth: 65, elevation: 45.5 } }] : [] });
      Object.assign(app, {
        ui, iceModeOn: false, _iceRequest: 0, paused: true, camera: { constrain() {} },
        scene: { bmax: [1e4, 1e4, 1e4], periodicDefault: true, ...scene },
        sunAzimuth: 65, sunElevation: 45.5, haze: 1, lightingPhotons: 10_000_000,
        _wake() {}, _viewKwargs: () => ({}), _autoTier: true, _beginAutoTier() {},
        _syncIceReadout() {},
        renderer: { rendererKind: kind, periodic: tiled,
          get witnessActive() { return this.rendererKind === "witness"; },
          witness: lit ? { periodic: true, sunAzimuth: 65, sunElevation: 45.5, light } : null,
          resetAccumulation() {}, rebakeLightCache() {}, releaseGlimpse() {},
          glimpseReady: true, glimpseIsQuick: false, releaseLightCache() {},
          lightCacheHeld: true,
          setPeriodic(on) { this.periodic = on; },
          setRendererKind(to) { this.rendererKind = to; log.push(`draw ${to}`); } },
        async _prepareGlimpse(wanted) {
          if (slow) await new Promise((resolve) => { ready = resolve; });
        } });
      const words = () => ({
        title: ui.menu.all("p")[0]?.textContent,
        choices: ui.menu.all("div").find((d) => d.classList.contains("model"))
          ?.all("button").map((b) => [b.textContent, b.classList.contains("on"),
                                      b.dataset.tip ?? null]) ?? null,
        out: ui.menu.all("button").filter((b) => ["Cancel", "Back"].includes(
          b.children[0]?.textContent)).map((b) => b.children.map((c) => c.textContent)),
        notes: ui.menu.all("div").filter((d) => d.className === "row note")
          .map((d) => d.textContent).filter((text) => text) });
      const pick = async (name) => {
        ui.menu.all("button").find((b) => b.textContent === name).click();
        await settle();
        await settle();
      };
      return { app, ui, log, words, pick, ready: async () => { ready(); await settle(); } };
    };
    const now = ({ app, ui, log, words }) => ({ panel: ui.panel, ...words(),
      kind: app.renderer.rendererKind, sun: [app.sunAzimuth, app.sunElevation],
      aimed: app.aimedSun, tiled: app.renderer.periodic, screen: app.sunScreen !== null,
      log: log.splice(0) });
    const out = { modes: {}, refused: {} };

    for (const mode of Object.keys(MODES)) {
      const v = viewer({ mode });
      v.ui.openLight();
      out.modes[mode] = now(v);
    }
    for (const [name, scene] of [["old", { hasIce: true, iceFileOutdated: true }],
                                 ["nest", { nested: true }], ["city", { city: true }]]) {
      const v = viewer({ scene });
      v.ui.openLight();
      v.log.length = 0;
      await v.app.pickRenderer("witness");          // greyed: only a tool asks
      out[name] = { ...now(v), why: v.app.witnessUnavailable };
    }
    { // From glimpse to witness and back, on the screen.
      const v = viewer();
      v.ui.openLight();
      v.log.length = 0;
      await v.pick("Glimpse");
      out.same = now(v);
      await v.pick("Witness");
      out.toWitness = now(v);
      await v.pick("Witness");
      out.sameWitness = now(v);
      await v.pick("Glimpse");
      out.toGlimpse = now(v);
    }
    { // A lighting there is none of: the screen that computes one, over glimpse.
      const v = viewer({ lit: false });
      v.ui.openLight();
      v.app.setSun({ zenith: 20 });
      v.log.length = 0;
      await v.pick("Witness");
      out.unlit = now(v);
      v.app.setSun({ zenith: 70 });
      v.ui.refreshSunScreen();
      out.unlitAimed = now(v);
      v.ui.open("main");
      out.unlitLeft = now(v);
    }
    { // Opened over witness: witness draws on until the sun is moved.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      out.opened = now(v);
      v.app.setSun({ zenith: 70 });
      v.ui.refreshSunScreen();
      out.aimed = now(v);
      await v.ready();
      out.shown = now(v);
      v.ui.open("main");
      out.cancelled = now(v);
    }
    { // Left before glimpse's picture has come.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      v.ui.open("main");
      await v.ready();
      out.leftEarly = now(v);
    }
    { // Glimpse picked with another sun aimed: it keeps that sun.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      const picked = v.pick("Glimpse");
      await v.ready();
      await picked;
      out.kept = now(v);
    }
    { // The tiling switch: glimpse draws the other tiling before the screen is up.
      const v = viewer({ kind: "witness", slow: true });
      v.app.togglePeriodic();
      out.retiling = now(v);
      await v.ready();
      out.retiled = now(v);
      v.ui.open("main");
      out.retiledBack = now(v);
    }
    { // No sun is moved under witness with the screen shut.
      const v = viewer({ kind: "witness" });
      try { v.app.setSun({ zenith: 10 }); out.shut = "moved"; } catch (err) { out.shut = err.message; }
    }

    // The menu is drawn again when the picture changes hands, whoever asked.
    out.reopened = ["main", "quality", "witnessSun", "sun", null].map((panel) => {
      const opened = [];
      witnessing._showRenderer.call({
        disableIceMode() {}, renderer: { setRendererKind() {}, releaseGlimpse() {} },
        ui: { panel, open: (name) => opened.push(name), openLight: () => opened.push("light") },
        _autoTier: true, _beginAutoTier() {}, _wake() {} }, "witness");
      return opened;
    });

    // The way out of the computing panel.
    out.computing = {};
    for (const [name, lit, tiled] of [["first", false, true], ["held", true, true],
                                      ["retiled", true, false]]) {
      const v = viewer({ lit, tiled });
      v.app._sunScreen = {
        before: { kind: lit ? "witness" : "glimpse", azimuth: 65, elevation: 45.5,
                  periodic: true, hazeDry: 5e-5 },
        aim: null, hazeDry: 5e-5, error: null, computing: {
          stage: "Computing photon density", share: null,
          recipe: { sunElevation: 45, sunAzimuth: 180, photons: 1e7, air: light.air } } };
      Object.assign(v.ui, { panel: "witnessComputing" })._panel_witnessComputing();
      out.computing[name] = v.words().out;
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


def test_the_choice_is_on_the_screen_in_research_alone(got):
    modes = got["modes"]
    assert modes["research"]["choices"] == [["Glimpse", True, None], ["Witness", False, None]]
    assert modes["research"]["title"] == "Lighting model & time of day"
    for mode in ("basic", "cyberpunk"):
        assert modes[mode]["choices"] is None
        assert modes[mode]["title"] == "Time of day"
        assert modes[mode]["panel"] == "sun"


def test_witness_is_greyed_with_the_reason_where_it_cannot_draw(got):
    for name in ("old", "nest", "city"):
        case = got[name]
        assert case["choices"][1] == ["Witness", False, case["why"]], name
        assert case["log"] == [f"say Could not switch to Witness: {case['why']}"], name
        assert case["kind"] == "glimpse" and not case["screen"], name


def test_picking_the_other_switches_and_says_so(got):
    assert got["same"]["log"] == got["sameWitness"]["log"] == []
    there, back = got["toWitness"], got["toGlimpse"]
    assert there["panel"] == "witnessSun" and there["kind"] == "witness"
    assert there["choices"] == [["Glimpse", False, None], ["Witness", True, None]]
    assert there["log"] == ["draw witness", "open witnessSun",
                            "say Lighting model set to Witness."]
    assert back["panel"] == "sun" and back["kind"] == "glimpse" and not back["screen"]
    assert back["log"] == ["draw glimpse", "say Lighting model set to Glimpse.", "open sun"]


def test_witness_without_a_lighting_is_the_screen_that_computes_one(got):
    unlit = got["unlit"]
    assert unlit["log"] == ["open witnessSun"] and unlit["kind"] == "glimpse"
    assert unlit["notes"][0] == "The picture is Glimpse's, to aim the sun by."
    assert unlit["out"] == [["Back", ""]], "nothing to put back yet"
    aimed = got["unlitAimed"]
    assert aimed["sun"] == [65, 20] and aimed["out"] == [["Cancel", "Back to Glimpse"]]
    left = got["unlitLeft"]
    assert left["sun"] == [65, 70], "the sun of the flight, not of the screen"
    assert left["log"] == ["open main"] and not left["screen"]


def test_witness_draws_on_until_its_sun_is_moved(got):
    opened, aimed, shown, back = (got[k] for k in ("opened", "aimed", "shown", "cancelled"))
    assert opened["kind"] == "witness" and opened["log"] == ["open witnessSun"]
    assert opened["out"] == [["Back", ""]]
    assert not any("Glimpse's" in note for note in opened["notes"][:1])
    # Aimed, and not yet to be seen: witness never draws another sun.
    assert aimed["kind"] == "witness" and aimed["sun"] == [65, 45.5]
    assert aimed["aimed"] == {"azimuth": 65, "elevation": 20}
    assert aimed["out"] == [["Cancel", "Back to the sun and the lighting you had"]]
    assert shown["kind"] == "glimpse" and shown["sun"] == [65, 20]
    assert shown["notes"][0] == "The picture is Glimpse's, to aim the sun by."
    assert back["kind"] == "witness" and back["sun"] == [65, 45.5]
    early = got["leftEarly"]
    assert early["kind"] == "witness" and early["sun"] == [65, 45.5]
    assert "draw glimpse" not in early["log"]


def test_glimpse_keeps_the_sun_aimed(got):
    kept = got["kept"]
    assert kept["kind"] == "glimpse" and kept["sun"] == [65, 20] and not kept["screen"]
    assert kept["log"][-2:] == ["say Lighting model set to Glimpse.", "open sun"]


def test_the_tiling_switch_under_witness_opens_the_screen_on_glimpse(got):
    assert got["retiling"]["kind"] == "witness" and got["retiling"]["panel"] is None
    there = got["retiled"]
    assert there["panel"] == "witnessSun" and there["kind"] == "glimpse" and not there["tiled"]
    assert there["out"] == [
        ["Cancel", "Back to the sun, the tiling and the lighting you had"]]
    assert any("needs its own photon density" in note for note in there["notes"])
    back = got["retiledBack"]
    assert back["kind"] == "witness" and back["tiled"]


def test_no_sun_is_moved_under_witness(got):
    assert "lit by its lighting's sun" in got["shut"]


def test_the_pause_menu_is_drawn_again_when_the_picture_changes_hands(got):
    assert got["reopened"] == [["main"], [], [], ["light"], []]


def test_the_way_out_names_only_a_lighting_there_is(got):
    """Opened for witness's first lighting, there is none to put back."""
    assert got["computing"] == {
        "first": [["Cancel", "Back to Glimpse"]],
        "held": [["Cancel", "Back to the sun and the lighting you had"]],
        "retiled": [["Cancel", "Back to the sun, the tiling and the lighting you had"]]}


def test_the_tutorial_refuses_every_key_the_flight_answers(got):
    assert {"i", "p", "F12"} <= set(got["refused"])
    assert all(n == 1 for n in got["refused"].values()), got["refused"]


def test_no_key_switches_and_nothing_says_one_does(got):
    assert "g" not in got["refused"], "the flight answers G again"
    named = [f"{path.relative_to(SOAR)}: {line.strip()}"
             for path in sorted([*SOAR.glob("*.js"), *SOAR.glob("viewer/*.js"),
                                 *SOAR.glob("*.html")])
             for line in path.read_text().splitlines() if re.search(r"\bG\b", line)]
    assert named == []
