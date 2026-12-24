"""The lighting screen (panels/light.js, viewer/sunscreen.js), in research mode
only: it says which model draws, and is the one place a hand changes it; the
picture stays witness's until something is chosen that witness cannot draw;
and what leaving it keeps. And the keys, none of which switches, and all of
which the first-flight tutorial refuses, since they would take the reader
elsewhere.

Asked for by Thomas on 2026-12-22: 'On the top bar, there could be a
"Currently rendered with {Glimpse,Witness}" ... Sun location takes up the left
half and is in same place. Witness/Glimpse buttons should be stacked buttons
on top of right pane, and this is the one that says "Compute photon density and
render using Witness" or "Render using Glimpse".' On 2026-12-18, of a key for
the switch: "I think i dont want G."."""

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
      replaceChildren(...nodes) { this.children = nodes; }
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
    const { witnessAir } = await import("SOAR/lightbake.js");
    const { kmOfHaze } = await import("SOAR/hazescale.js");
    const { DEFAULT_CRYSTALS, kindOf } = await import("SOAR/crystals.js");
    const light = { air: witnessAir({ hazeDry: 5e-5, relativeHumidity: 0.8 }),
                    levelDz: 125, levels: 320, rounds: 4, seed: 3, ice: null,
                    sunIrradiance: [1500, 1800, 1900] };

    // glimpse's light, held where glimpse draws.
    const lightOf = (kind) => (kind === "glimpse" ? {} : null);

    // A viewer over a case, with the UI's own panels on a document of stubs.
    // `slow` holds glimpse back until `ready` is called.
    const viewer = ({ kind = "glimpse", scene = {}, lit = true, tiled = true,
                      slow = false, mode = "research", computed = false } = {}) => {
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
                            { value: lit ? [{ sun: { azimuth: 65, elevation: 45.5 },
                                              ice: scene.hasIce ? DEFAULT_CRYSTALS : null }] : [] });
      Object.assign(app, {
        ui, iceModeOn: false, _iceRequest: 0, paused: true, camera: { constrain() {} },
        scene: { bmax: [1e4, 1e4, 1e4], periodicDefault: true, hasIce: false, ...scene },
        crystals: DEFAULT_CRYSTALS,
        setHaze(haze) { log.push(`haze ${Math.round(kmOfHaze(haze))}`); },
        sunAzimuth: 65, sunElevation: 45.5, haze: 1, lightingPhotons: 10_000_000,
        _wake() {}, _viewKwargs: () => ({}), _autoTier: true, _beginAutoTier() {},
        _syncIceReadout() {},
        renderer: { rendererKind: kind, periodic: tiled,
          get witnessActive() { return this.rendererKind === "witness"; },
          witness: lit ? { periodic: true, sunAzimuth: 65, sunElevation: 45.5,
                           light: { ...light, ice: scene.hasIce ? kindOf(DEFAULT_CRYSTALS) : null },
                           lightingIndex: computed ? null : 0 } : null,
          setWitness(screen) { this.witness = screen; }, async prepareScreen() {},
          resetAccumulation() {}, quick: lightOf(kind), setQuick(quick) { this.quick = quick; },
          setPeriodic(on) { this.periodic = on; },
          setRendererKind(to) { this.rendererKind = to; log.push(`draw ${to}`); } },
        async _prepareGlimpse(wanted) {
          if (slow) await new Promise((resolve) => { ready = resolve; });
          this.renderer.setQuick(lightOf("glimpse"));
        } });
      const inside = (name) => ui.menu.all("div").find((d) => d.className === name);
      const words = () => ({
        title: ui.menu.all("p")[0]?.textContent,
        drawn: ui.menu.all("span").filter((s) => s.className === "light-now")
          .map((s) => s.textContent + s.children[0].textContent)[0] ?? null,
        // The two ways to draw it: what each says, what more, and whether it is grey.
        models: inside("models")?.all("button").map((b) => [
          b.children[0].textContent, b.children[1]?.textContent ?? "", Boolean(b.disabled)]) ?? null,
        suns: inside("sun-ready")?.all("button").map((b) => [
          b.textContent, b.classList.contains("on")]) ?? null,
        out: inside("sun-foot")?.all("button").map(
          (b) => b.children.map((c) => c.textContent).join("|"))[0] ?? null,
        crystals: ui.menu.all("div").filter((d) => d.className === "choice-row")
          .filter((d) => d.children[0].textContent.startsWith("Ice "))
          .map((d) => (d.all("option").find((o) => o.selected) ??
                       d.all("button").find((b) => b.classList.contains("on"))).textContent),
        sliders: ui.menu.all("label").map((l) => l.children[0]),
        notes: ui.menu.all("div").filter((d) => d.className === "row note")
          .map((d) => d.textContent).filter((text) => text) });
      const pick = async (name) => {
        ui.menu.all("button").find((b) => (b.children[0]?.textContent ?? b.textContent)
          .startsWith(name)).click();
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
    {
      const v = viewer({ scene: { city: true } });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      out.city = { ...now(v), why: v.app.witnessUnavailable };
    }
    out.nestDrawn = viewer({ scene: { nested: true } }).app.witnessUnavailable;
    { // Over glimpse, to the sun there is a lighting of, and back to glimpse.
      const v = viewer();
      v.ui.openLight();
      out.glimpse = now(v);
      v.app.setSun({ zenith: 20 });
      await v.pick("44.5° zenith");
      out.toWitness = now(v);
      await v.pick("44.5° zenith");
      out.sameWitness = now(v);
      await v.pick("Render using Glimpse");
      out.toGlimpse = now(v);
    }
    { // The ones computed here are suns there is a lighting of, too.
      const made = (sunAzimuth, sunElevation, periodic = true, photons = 1e6) => ({
        ...light, sunAzimuth, sunElevation, periodic, photons,
        flux: new Uint16Array(3), grid: new Uint16Array(3) });
      const v = viewer({ kind: "witness", computed: true });
      const { app } = v;
      const keep = (l) => app._keepLight(app.scene, l);
      keep(made(65, 20));
      const last = made(65, 20, true, 1e7);
      keep(last);
      app.renderer.witness.light = last;
      app.renderer.witness.sunElevation = app.sunElevation = 20;
      v.ui.openLight();
      out.computed = now(v);
      await v.pick("Render using Glimpse");
      v.app.setSun({ zenith: 30 });
      await v.pick("70° zenith");
      out.computedAgain = now(v);
      // One where the case has its own, one of the other tiling, one a degree
      // of azimuth off.
      keep(made(65, 45.5));
      keep(made(65, 10, false));
      keep(made(66, 20));
      v.ui.openLight();
      out.computedMore = { ...now(v), kept: app.scene.computedLights.map((l) => l.photons) };
    }
    { // The ice crystals: with others, no lighting of the case's is offered,
      // glimpse draws in them, and they stay; a lighting brings its own.
      const v = viewer({ kind: "witness", scene: { hasIce: true } });
      const { app } = v;
      const kinds = () => ({ ...now(v), own: app.crystals.roughness,
                             asked: app.sunScreen && app.sunScreenRecipe().crystals });
      v.ui.openLight();
      const opened = kinds();
      await v.pick("Smooth");
      const smooth = kinds();
      app._keepLight(app.scene, { ...light, sunAzimuth: 65, sunElevation: 45.5, periodic: true,
        photons: 1e6, ice: ["8 columns", "smooth"] });
      v.ui.open("main");
      const left = kinds();
      v.ui.openLight();
      const again = kinds();
      await v.pick("Moderate");
      await v.pick("44.5° zenith");
      out.crystals = { opened, smooth, left, again, taken: kinds() };
    }
    { // Over glimpse, and left: the sun and the haze stay as chosen.
      const v = viewer({ lit: false });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      v.app.setSunScreenHazeKm(20);
      v.ui.refreshSunScreen();
      out.unlit = now(v);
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
      out.left = now(v);
    }
    { // Left before glimpse's picture has come.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      v.ui.open("main");
      await v.ready();
      out.leftEarly = now(v);
    }
    { // The sun witness has, picked before glimpse's picture has come.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      await v.pick("44.5° zenith");
      await v.ready();
      out.takenBack = now(v);
    }
    { // Glimpse picked with another sun aimed: it keeps that sun.
      const v = viewer({ kind: "witness", slow: true });
      v.ui.openLight();
      v.app.setSun({ zenith: 70 });
      const picked = v.pick("Render using Glimpse");
      await v.ready();
      await picked;
      out.kept = now(v);
      v.ui.open("main");
      out.keptLeft = now(v);
    }
    { // The tiling switch: glimpse draws the other tiling before the screen is up.
      const v = viewer({ kind: "witness", slow: true });
      v.app.togglePeriodic();
      out.retiling = now(v);
      await v.ready();
      out.retiled = now(v);
      v.ui.open("main");
      out.retiledLeft = now(v);
    }
    { // No sun is moved under witness with the screen shut.
      const v = viewer({ kind: "witness" });
      try { v.app.setSun({ zenith: 10 }); out.shut = "moved"; } catch (err) { out.shut = err.message; }
    }

    // The menu is drawn again when the picture changes hands, whoever asked.
    out.reopened = ["main", "quality", "lighting", "sun", null].map((panel) => {
      const opened = [];
      witnessing._showRenderer.call({
        renderer: { setRendererKind() {}, setQuick() {} },
        ui: { panel, open: (name) => opened.push(name), openLight: () => opened.push("light") },
        _autoTier: true, _beginAutoTier() {}, _wake() {} }, "witness");
      return opened;
    });

    { // The ways out of the computing panel: its Cancel, Esc, and leaving.
      const computing = () => {
        const v = viewer({ kind: "witness" });
        v.ui.openLight();
        const abort = new AbortController();
        v.app._sunScreen.computing = {
          abort, stage: "Computing photon density", share: null,
          recipe: { sunElevation: 45, sunAzimuth: 180, photons: 1e7, air: light.air } };
        v.app.setSun({ zenith: 70 });
        v.ui.open("witnessComputing");
        v.log.length = 0;
        return { v, abort };
      };
      out.computing = {};
      for (const [name, leave] of Object.entries({
        cancel: (v) => v.pick("Cancel"), esc: async (v) => { v.ui.back(); await settle(); },
        leave: async (v) => { v.ui.open("main"); await settle(); } })) {
        const { v, abort } = computing();
        const { out: label } = v.words();
        await leave(v);
        out.computing[name] = { label, ...now(v), stopped: abort.signal.aborted };
      }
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


COMPUTE = "Compute photon density and render using Witness"
GLIMPSE = "Render using Glimpse"


def test_the_choice_is_on_the_screen_in_research_alone(got):
    modes = got["modes"]
    assert modes["research"]["panel"] == "lighting"
    assert modes["research"]["title"] == "Lighting model & time of day"
    assert [m[0] for m in modes["research"]["models"]] == [COMPUTE, GLIMPSE]
    for mode in ("basic", "cyberpunk"):
        assert modes[mode]["models"] is None and modes[mode]["drawn"] is None
        assert modes[mode]["title"] == "Time of day"
        assert modes[mode]["panel"] == "sun"


def test_witness_is_greyed_with_the_reason_where_it_cannot_draw(got):
    case = got["city"]
    assert case["models"] == [[COMPUTE, case["why"], True], [GLIMPSE, "", True]]
    assert case["sliders"] == ["Solar zenith", "Solar azimuth", "Haze length scale"]
    assert case["sun"] == [65, 20] and not case["screen"]
    assert got["nestDrawn"] is None


def test_the_screen_says_what_draws_and_offers_the_rest(got):
    over = got["glimpse"]
    assert over["drawn"] == "Currently rendered with Glimpse"
    assert over["models"] == [[COMPUTE, "", False], [GLIMPSE, "", True]]
    assert over["suns"] == [["44.5° zenith, 65° azimuth (NE)", False]]
    assert over["sliders"] == ["Solar zenith", "Solar azimuth", "Haze length scale"]
    assert over["out"] == "Back"
    there, back = got["toWitness"], got["toGlimpse"]
    assert there["panel"] == "lighting" and there["kind"] == "witness"
    assert there["drawn"] == "Currently rendered with Witness"
    assert there["sun"] == [65, 45.5], "the sun is the lighting's"
    assert there["models"] == [[COMPUTE, "", False], [GLIMPSE, "", False]]
    assert there["suns"] == [["44.5° zenith, 65° azimuth (NE)", True]]
    assert there["log"] == ["draw witness", "open lighting",
                            "say Lighting model set to Witness."]
    assert got["sameWitness"]["log"] == [], "drawn with already"
    assert back["panel"] == "lighting" and back["kind"] == "glimpse"
    assert back["log"] == ["draw glimpse", "say Lighting model set to Glimpse."]


def test_a_lighting_computed_here_is_a_precomputed_sun(got):
    """Beside the case's own, and lit again without computing."""
    assert got["computed"]["suns"] == [["44.5° zenith, 65° azimuth (NE)", False],
                                       ["70° zenith, 65° azimuth (NE)", True]]
    again = got["computedAgain"]
    assert again["kind"] == "witness" and again["sun"] == [65, 20]
    # Each sun once, however often it was computed: its last.
    more = got["computedMore"]
    assert [s[0] for s in more["suns"]] == [
        "44.5° zenith, 65° azimuth (NE)", "70° zenith, 65° azimuth (NE)",
        "70° zenith, 66° azimuth (NE)"]
    assert more["kept"] == [1e7, 1e6, 1e6, 1e6]
    assert again["log"][-3:] == ["draw witness", "open lighting",
                                 "say Lighting model set to Witness."]


def test_the_ice_crystals_are_chosen_here(got):
    c = got["crystals"]
    chip = "44.5° zenith, 65° azimuth (NE)"
    assert c["opened"]["crystals"] == ["8 columns", "Moderate"]
    assert c["opened"]["suns"] == [[chip, True]] and c["opened"]["kind"] == "witness"
    assert c["smooth"]["crystals"] == ["8 columns", "Smooth"]
    assert c["smooth"]["kind"] == "glimpse" and c["smooth"]["suns"] is None
    assert c["smooth"]["asked"] == {"habit": "8 columns", "roughness": "smooth"}
    assert c["left"]["own"] == "smooth" and c["left"]["kind"] == "glimpse"
    # The one computed with them, and the case's own once its are chosen.
    assert c["again"]["crystals"] == ["8 columns", "Smooth"]
    assert c["again"]["suns"] == [[chip, False]]
    assert c["taken"]["kind"] == "witness" and c["taken"]["own"] == "moderate"
    assert c["taken"]["suns"] == [[chip, True]]
    # A field with none has nothing to choose.
    assert got["glimpse"]["crystals"] == []


def test_what_is_chosen_over_glimpse_stays(got):
    unlit = got["unlit"]
    assert unlit["kind"] == "glimpse" and unlit["suns"] is None
    assert unlit["models"] == [[COMPUTE, "", False], [GLIMPSE, "", True]]
    assert unlit["out"] == "Back"
    left = got["unlitLeft"]
    assert left["sun"] == [65, 20] and not left["screen"]
    assert left["log"] == ["haze 20", "open main"]


def test_witness_draws_on_until_its_sun_is_moved(got):
    opened, aimed, shown, left = (got[k] for k in ("opened", "aimed", "shown", "left"))
    assert opened["kind"] == "witness" and opened["log"] == ["open lighting"]
    assert opened["drawn"] == "Currently rendered with Witness" and opened["out"] == "Back"
    # Aimed, and not yet to be seen: witness never draws another sun.
    assert aimed["kind"] == "witness" and aimed["sun"] == [65, 45.5]
    assert aimed["drawn"] == "Currently rendered with Witness"
    assert aimed["aimed"] == {"azimuth": 65, "elevation": 20}
    assert shown["kind"] == "glimpse" and shown["sun"] == [65, 20]
    assert shown["drawn"] == "Currently rendered with Glimpse"
    assert shown["models"] == [[COMPUTE, "", False], [GLIMPSE, "", True]]
    assert shown["out"] == "Back"
    assert shown["suns"] == [["44.5° zenith, 65° azimuth (NE)", False]]
    # Left, the picture stays as it is.
    assert left["kind"] == "glimpse" and left["sun"] == [65, 20] and not left["screen"]
    for name in ("leftEarly", "takenBack"):
        early = got[name]
        assert early["kind"] == "witness" and early["sun"] == [65, 45.5], name
        assert "draw glimpse" not in early["log"], name


def test_glimpse_keeps_the_sun_aimed(got):
    kept, left = got["kept"], got["keptLeft"]
    assert kept["kind"] == "glimpse" and kept["sun"] == [65, 20]
    assert kept["models"][1] == [GLIMPSE, "", True] and kept["out"] == "Back"
    assert kept["log"][-1] == "say Lighting model set to Glimpse."
    assert left["kind"] == "glimpse" and left["sun"] == [65, 20]


def test_the_tiling_switch_under_witness_opens_the_screen_on_glimpse(got):
    assert got["retiling"]["kind"] == "witness" and got["retiling"]["panel"] is None
    there = got["retiled"]
    assert there["panel"] == "lighting" and there["kind"] == "glimpse" and not there["tiled"]
    assert there["out"] == "Back" and there["suns"] is None
    assert any("needs its own photon density" in note for note in there["notes"])
    left = got["retiledLeft"]
    assert left["kind"] == "glimpse" and not left["tiled"]


def test_no_sun_is_moved_under_witness(got):
    assert "lit by its lighting's sun" in got["shut"]


def test_the_pause_menu_is_drawn_again_when_the_picture_changes_hands(got):
    assert got["reopened"] == [["main"], [], [], ["light"], []]


def test_computing_can_be_cancelled(got):
    """Cancel and Esc go back to the panel, with the sun aimed; leaving for
    the menu keeps what draws, which is witness."""
    ways = got["computing"]
    assert all(w["stopped"] and w["label"] == "Cancel" for w in ways.values())
    for name in ("cancel", "esc"):
        assert ways[name]["panel"] == "lighting" and ways[name]["screen"], name
        assert ways[name]["kind"] == "glimpse" and ways[name]["sun"] == [65, 20], name
    assert ways["leave"]["panel"] == "main" and not ways["leave"]["screen"]
    assert ways["leave"]["kind"] == "witness" and ways["leave"]["sun"] == [65, 45.5]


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
