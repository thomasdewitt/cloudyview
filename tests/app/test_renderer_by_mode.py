"""Which renderer a visitor flies who is not offered the choice, and the suns
they may pick (viewer/witnessing.js rendererFor, rendererPicked,
takeReadyMade; the Time of day row, panels/pause.js, and _panel_readySuns).

Thomas, 2026-12-18: "Basic mode gets witness if it is performant enough,
otherwise glimpse." and "Only ready made suns for basic."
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
    const { MODES } = await import("SOAR/panels/modes.js");
    const { witnessing, rendererFor } = await import("SOAR/viewer/witnessing.js");
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    const { ice } = await import("SOAR/viewer/ice.js");
    const K = await import("SOAR/constants.js");
    console.error = () => {};

    const EAST = { azimuth: 100, elevation: 51.5 }, GOLDEN = { azimuth: 255, elevation: 6 };
    // A viewer in `mode`: `suns` its case's ready-made lightings, `held` the
    // one witness holds (null: one computed here), `kind` drawing, `rate` the
    // answer of witnessHoldsRate ("measured": its own, from tierMeasured).
    const viewer = (mode, { suns = [EAST], kind = "glimpse", held = 0, rate = null,
                            scene = {}, periodic = true } = {}) => {
      const log = [];
      const v = Object.create(Object.defineProperties({}, {
        ...Object.getOwnPropertyDescriptors(witnessing),
        ...Object.getOwnPropertyDescriptors(sunscreen),
        ...Object.getOwnPropertyDescriptors(ice) }));
      const ui = Object.assign(Object.create(UI.prototype), {
        mode, app: v, menu: new Node("div"), panel: "main",
        say: (m) => log.push(`say ${m}`), open: (p) => log.push(`open ${p}`) });
      Object.defineProperty(v, "sceneLightings", { value: suns.map((sun) => ({ sun })) });
      if (rate !== "measured") Object.defineProperty(v, "witnessHoldsRate", { value: rate });
      Object.assign(v, { ui, scene: { periodicDefault: true, ...scene }, iceModeOn: false,
        sunAzimuth: suns[0]?.azimuth ?? 0, sunElevation: suns[0]?.elevation ?? 45,
        _iceRequest: 0, _syncIceReadout() {}, _wake() {},
        renderer: { rendererKind: kind, witnessActive: kind === "witness", periodic,
                    witness: kind === "witness"
                      ? { periodic, lightingIndex: held } : null },
        async _holdWitness() {},
        async setRenderer(to) {
          log.push(`draw ${to}`);
          this.renderer.rendererKind = to;
          this.renderer.witnessActive = to === "witness";
        },
        async _showGlimpse(wanted) { if (wanted()) await this.setRenderer("glimpse"); } });
      return { v, ui, log };
    };
    const out = { rule: {}, picked: {}, rows: {} };
    // The frame witness must be under at the cheapest tier to be given.
    const GIVEN = K.WITNESS_GIVEN_UNDER_SHARE * K.WITNESS_HOLDS_RATE_MS;
    out.given = { share: K.WITNESS_GIVEN_UNDER_SHARE, ms: GIVEN, line: K.WITNESS_HOLDS_RATE_MS };
    out.tried = K.WITNESS_TRIED_UNDER_GLIMPSE_MS;
    for (const lighting of [true, false]) {
      for (const holdsRate of [true, false, null]) {
        out.rule[`${lighting} ${holdsRate}`] = rendererFor({ lighting, holdsRate });
      }
    }
    // What the tier probe found on this field, and the answer from it.
    const holds = (tierMeasured) => Object.getOwnPropertyDescriptor(
      witnessing, "witnessHoldsRate").get.call({ tierMeasured });
    out.holds = {
      nothing: [holds(undefined), holds({})],
      // Above the cheapest tier whatever the frame; at it, by the line
      // witness must hold in flight (K.WITNESS_TRIED_UNDER_GLIMPSE_MS).
      glimpse: [["low", 90], ["minimal", 30], ["minimal", 0.99 * K.WITNESS_HOLDS_RATE_MS],
                ["minimal", 1.01 * K.WITNESS_HOLDS_RATE_MS], ["minimal", 55],
                ["minimal", 66]].map(
        ([tier, ms]) => holds({ glimpse: { tier, ms } })),
      // The last two are above the cheapest tier, or the rate's own line.
      witness: [["minimal", 19], ["minimal", 33.4], ["minimal", 0.99 * GIVEN],
                ["minimal", 1.01 * GIVEN], ["minimal", K.WITNESS_HOLDS_RATE_MS],
                ["minimal", 49], ["low", 30], ["low", K.WITNESS_HOLDS_RATE_MS]].map(
        ([tier, ms]) => holds({ witness: { tier, ms } })),
      // witness's own measurement is the answer, whatever glimpse's was.
      both: [holds({ glimpse: { tier: "high", ms: 5 }, witness: { tier: "minimal", ms: 49 } }),
             holds({ glimpse: { tier: "minimal", ms: 90 }, witness: { tier: "minimal", ms: 30 } })],
    };
    // Refused by something other than the probe: kept for the field.
    {
      const flown = [];
      const v = { tierMeasured: { witness: { tier: "high", ms: 5 } },
                  flyRendererPicked() { flown.push(holds(this.tierMeasured)); } };
      const info = console.info;
      console.info = () => {};
      witnessing.refuseWitness.call(v, "under the rate at the cheapest tier");
      console.info = info;
      let unsaid = null;
      try { witnessing.refuseWitness.call(v, ""); } catch (err) { unsaid = err.message; }
      out.refused = { flown, after: holds(v.tierMeasured), nextField: holds({}), unsaid };
    }
    const picked = (mode, over, search = "") => {
      globalThis.location = { search };
      const got = viewer(mode, over).v.rendererPicked;
      globalThis.location = { search: "" };
      return got;
    };
    for (const mode of Object.keys(MODES)) {
      out.picked[mode] = {
        fast: picked(mode, { rate: true }), slow: picked(mode, { rate: false }),
        unmeasured: picked(mode, {}), unlit: picked(mode, { rate: true, suns: [] }),
        retiled: picked(mode, { rate: true, periodic: false }),
        nest: picked(mode, { rate: true, scene: { nested: true } }),
        address: picked(mode, {}, "?renderer=witness"),
      };
    }

    out.address = {
      lit: picked("basic", {}, "?renderer=witness"),
      unlit: picked("basic", { suns: [] }, "?renderer=witness"),
      computed: picked("basic", { suns: [], kind: "witness", held: null },
                       "?renderer=witness"),
      glimpse: picked("basic", { rate: true }, "?renderer=glimpse"),
    };

    // The tier probe's last word: the pick is asked again, where it is the
    // page's own.
    const { autotier } = await import("SOAR/viewer/autotier.js");
    console.info = () => {};
    const settled = (search, tier) => {
      const { v, ui } = viewer("basic", {});
      v.renderer.keepTier = () => {};
      let asked = 0;
      ui.notice = () => {};
      Object.assign(v, autotier, { tierMeasured: {}, canvas: {}, _confirmed: false,
        _autoTier: true, _applyTierDefaults() {}, flyRendererPicked() { asked += 1; } });
      globalThis.location = { search };
      v._settleAutoTier(tier, 10, "queue");
      globalThis.location = { search: "" };
      clearTimeout(v._confirmTimer);
      return asked;
    };
    out.settled = { own: settled("", "high"), low: settled("", "minimal"),
                    address: settled("?renderer=witness", "high") };
    // The same last word with the pick itself behind it: witness drawing in
    // `mode`, its probe settled at `tier` with a frame of `ms`.
    const read = async (mode, tier, ms, search = "") => {
      const { v, ui, log } = viewer(mode, { kind: "witness", rate: "measured" });
      v.renderer.keepTier = () => {};
      ui.notice = () => {};
      Object.assign(v, autotier, { canvas: {}, _confirmed: true, _autoTier: true,
        _applyTierDefaults() {}, tierMeasured: { glimpse: { tier: "low", ms: 20 } } });
      globalThis.location = { search };
      v._settleAutoTier(tier, ms, "queue");
      await new Promise((resolve) => setTimeout(resolve, 0));
      globalThis.location = { search: "" };
      return [v.renderer.rendererKind, log.filter((line) => line.startsWith("say"))];
    };
    const between = (GIVEN + K.WITNESS_HOLDS_RATE_MS) / 2;
    out.read = {
      roomy: await read("basic", "minimal", 0.99 * GIVEN),
      between: await read("basic", "minimal", between),
      betweenAbove: await read("basic", "low", between),
      betweenAsked: await read("basic", "minimal", between, "?renderer=witness"),
      betweenResearch: await read("research", "minimal", between),
      over: await read("basic", "minimal", 1.2 * K.WITNESS_HOLDS_RATE_MS),
    };

    // Coming to basic in flight, from a research flight of either kind.
    const come = async (over, withIce = false) => {
      const { v, ui, log } = viewer("research", { ...over });
      globalThis.localStorage = { setItem() {} };
      if (withIce) {
        v.iceModeOn = true;
      }
      ui.setMode("basic");
      await new Promise((resolve) => setTimeout(resolve, 0));
      return { kind: v.renderer.rendererKind, log };
    };
    out.come = { witnessSlow: await come({ kind: "witness" }),
                 glimpseSlow: await come({}),
                 glimpseFast: await come({ rate: true }),
                 ice: await come({}, true),
                 iceFast: await come({ rate: true }, true) };
    // Something happens while witness's lighting loads for basic.
    const meanwhile = async (act) => {
      const { v, ui, log } = viewer("research", { rate: true });
      let loaded;
      v._holdWitness = () => new Promise((resolve) => { loaded = resolve; });
      ui.setMode("basic");
      act(v, ui);
      loaded();
      await new Promise((resolve) => setTimeout(resolve, 0));
      return { kind: v.renderer.rendererKind, log };
    };
    out.meanwhile = { nothing: await meanwhile(() => {}),
                      back: await meanwhile((v, ui) => ui.setMode("research")),
                      field: await meanwhile((v) => { v.scene = {}; }) };

    // The Time of day row.
    const row = (mode, over) => {
      const { v, ui, log } = viewer(mode, over);
      ui.openLight = () => log.push("the lighting screen");
      const at = UI.prototype._sunRow.call(ui);
      at.on.click?.();
      return { words: at.children.map((c) => c.textContent), log };
    };
    out.rows = { glimpse: row("basic", {}),
                 one: row("basic", { kind: "witness" }),
                 two: row("basic", { kind: "witness", suns: [EAST, GOLDEN] }),
                 computed: row("basic", { kind: "witness", held: null }),
                 research: row("research", { kind: "witness" }) };

    // Picking another ready-made sun.
    {
      const { v, ui, log } = viewer("basic", { kind: "witness", suns: [EAST, GOLDEN] });
      ui.panel = "readySuns";
      UI.prototype._panel_readySuns.call(Object.assign(ui, {
        _header: () => new Node("h2"), _backButton: () => new Node("button") }));
      const items = ui.menu.all("button").filter((b) => b.children.length);
      out.suns = items.map((b) => [...b.children.map((c) => c.textContent),
                                   Boolean(b.disabled)]);
      out.controls = ui.menu.all("input").length;
      v._readyMadeScreen = async (scene, index) => ({ lightingIndex: index, periodic: true,
        sunAzimuth: 255, sunElevation: 6, light: { ice: ["plate", "smooth"] },
        destroy: () => log.push("destroyed") });
      v._holdScreen = async (screen) => {
        log.push(`hold ${screen.lightingIndex} at ${v.sunAzimuth} ${v.sunElevation}, ` +
                 `its ice ${v.crystals.roughness}`);
        v.renderer.witness = screen;
      };
      items[1].click();
      items[1].click();               // once is enough
      await new Promise((resolve) => setTimeout(resolve, 0));
      out.took = [...log];
      // Glimpse took over while it loaded: let go.
      log.length = 0;
      const loading = v.takeReadyMade(0);
      v.renderer.witnessActive = false;
      await loading;
      out.late = [...log];
    }
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_rule(out):
    """witness for a ready-made lighting on a machine known to hold the rate,
    and for nothing less."""
    assert {k for k, kind in out["rule"].items() if kind == "witness"} == {"true true"}
    assert set(out["rule"].values()) == {"glimpse", "witness"}


def test_the_rate_is_what_the_tier_probe_found(out):
    """Nothing measured is not a yes. With glimpse alone measured, witness
    is worth trying where glimpse settled above its cheapest tier or holds
    the rate there itself, by the line witness must hold in flight (a
    Radeon 610M's 55 ms on the largest demo is not tried: witness takes 45
    there). Once witness has been flown its own measurement is the
    answer: above the cheapest tier, or with room under 24 frames a second
    there, whatever glimpse was measured at."""
    assert out["holds"]["nothing"] == [None, None]
    # Tried where glimpse's own start-up frame holds the rate, and no
    # slower: at 55 and 66 ms (once tried, to twice the target) it is not.
    assert out["tried"] == out["given"]["line"]
    assert out["holds"]["glimpse"] == [True, True, True, False, False, False]
    assert out["holds"]["witness"] == [True, True, True, False, False, False, True, True]
    assert out["holds"]["both"] == [False, True]


def test_witness_is_given_with_room_under_the_line_it_is_refused_at(out):
    """In a mode that picks. Utah on an integrated Radeon reads 40.5 to 44.6
    ms over four loads, about the 41.7 the governor refuses witness at in
    flight: given there, it was flown for 8 s and taken away. Every one of
    the four is glimpse's now, and the 33.3 ms of a 30 Hz beat is witness's."""
    given = out["given"]
    assert 34.0 < given["ms"] < 40.5 / 1.1 < given["line"]
    drawn = {name: kind for name, (kind, _) in out["read"].items()}
    assert drawn["roomy"] == "witness"
    assert drawn["between"] == drawn["over"] == "glimpse"
    assert out["read"]["between"][1] == ["say Lighting model set to Glimpse."]


def test_the_room_is_asked_at_the_cheapest_tier_and_by_the_page_alone(out):
    """From a tier above there is one to step down to. In research, and where
    the address asks for witness, nobody asked the page."""
    for name in ("betweenAbove", "betweenResearch", "betweenAsked"):
        assert out["read"][name] == ["witness", []], name


def test_witness_can_be_refused_for_a_field(out):
    """What the probe cannot see (a flight under the rate at the cheapest
    tier) refuses witness by refuseWitness: the answer is no from then on,
    the renderer is picked again at once, and the next field starts with
    nothing measured."""
    assert out["refused"]["flown"] == [False]
    assert out["refused"]["after"] is False
    assert out["refused"]["nextField"] is None
    assert "say why" in out["refused"]["unsaid"]


def test_a_mode_without_the_row_is_picked_for(out):
    assert set(out["picked"].pop("research").values()) == {None}
    for mode, got in out["picked"].items():
        assert got.pop("fast") == "witness", mode
        assert got.pop("address") == "witness", f"{mode}: ?renderer= holds"
        assert got.pop("nest") == "witness", f"{mode}: a nest is no matter"
        assert set(got.values()) == {"glimpse"}, (mode, got)


def test_coming_to_basic_in_flight(out):
    come = out["come"]
    assert come["witnessSlow"]["kind"] == "glimpse"
    assert come["witnessSlow"]["log"] == ["draw glimpse",
                                          "say Lighting model set to Glimpse."]
    assert come["glimpseSlow"] == {"kind": "glimpse", "log": []}
    assert come["glimpseFast"]["kind"] == "witness"
    # Ice detection goes off with the mode, unsaid.
    assert come["ice"] == {"kind": "glimpse", "log": []}
    assert come["iceFast"]["kind"] == "witness"


def test_a_visitor_gone_before_witness_has_loaded_is_not_moved(out):
    """Back in research, where the choice is theirs, or on another field."""
    assert out["meanwhile"]["nothing"] == {
        "kind": "witness", "log": ["draw witness", "say Lighting model set to Witness."]}
    for gone in ("back", "field"):
        assert out["meanwhile"][gone] == {"kind": "glimpse", "log": []}, gone


def test_time_of_day_in_basic(out):
    """Under witness, the ready-made suns alone; with no other to pick, the
    row says the sun and is nothing to press."""
    rows = out["rows"]
    assert rows["glimpse"]["log"] == ["the lighting screen"]
    assert rows["one"] == {"words": ["Time of day", "Current: 39° zenith, sun to the E"],
                           "log": []}
    assert rows["two"]["log"] == ["open readySuns"]
    assert rows["computed"]["log"] == ["open readySuns"], "the ready-made one is another"
    assert rows["research"] == {
        "words": ["Lighting model & time of day",
                  "Current: Witness, 39° zenith, sun to the E"],
        "log": ["the lighting screen"]}


def test_picking_a_ready_made_sun(out):
    assert out["controls"] == 0, "no slider, no haze, no photons"
    assert out["suns"] == [["39° zenith, sun to the E", "The sun now", True],
                           ["Golden hour", "Loads its light", False]]
    assert out["took"] == ["hold 1 at 255 6, its ice smooth", "open readySuns"]
    assert out["late"] == ["destroyed"]


def test_the_address_gets_witness_only_where_it_can_fly(out):
    """Why not was said when the field loaded: not tried again after."""
    assert out["address"] == {"lit": "witness", "unlit": "glimpse",
                              "computed": "witness", "glimpse": "glimpse"}


def test_the_probe_s_last_word_asks_the_page_s_own_pick_again(out):
    assert out["settled"] == {"own": 1, "low": 0, "address": 0}
