"""What the sun screen says of a lighting's wait (viewer/sunscreen.js,
lightingtimes.js, panels/light.js): the whole of it, at the sun it was timed
under, from this visit or one before, or by another field's times before this
one has any; and a bar of its own for the part after the photons.

On congestus the photons took 7 s at midday and at sunset alike, and the
preparing after them 1 s and 53 s: the estimate said "about 7 s" of a minute's
wait, and nothing moved during it."""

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
    const { sunscreen } = await import("SOAR/viewer/sunscreen.js");
    const kept = new Map();
    globalThis.localStorage = { getItem: (k) => kept.get(k) ?? null,
                                setItem: (k, v) => kept.set(k, v) };
    const run = (sunElevation, photons, seconds, walkSeconds) =>
      ({ sunElevation, photons, seconds, walkSeconds });
    const device = (vendor) => ({ adapterInfo: { vendor, architecture: "" } });
    const field = (nx, vendor = "a") => (
      { shape: [nx, 100, 100], bmax: [1000, 1000, 1000], device: device(vendor) });
    const FIELD = field(100);
    // The times of `runs` of `of`, kept by a visit before this one.
    const T = await import("SOAR/lightingtimes.js");
    const keep = (runs, of = FIELD) => runs.forEach((r) => T.keepRun(of, r));
    const panel = (sunElevation, scene = FIELD) => {
      const app = Object.assign(Object.create(Object.defineProperties(
        {}, Object.getOwnPropertyDescriptors(sunscreen))), {
          scene, sceneLightings: [],
          renderer: { periodic: true, witness: null }, lightingPhotons: 10_000_000,
          sunAzimuth: 65, sunElevation,
          setSun({ zenith }) { this.sunElevation = 90 - zenith; } });
      app._sunScreen = { before: { kind: "glimpse", azimuth: 65, elevation: 45,
                                   periodic: true },
                         hazeDry: 5e-5, error: null, computing: null };
      const ui = Object.assign(Object.create(UI.prototype),
                               { app, menu: new Node("div"), panel: "lighting", mode: "research" });
      ui._panel_lighting();
      const says = () => ui.menu.all("div").map((d) => d.textContent)
        .find((t) => /^On this machine|^Time estimates/.test(t));
      // The zenith slider, dragged: the panel is not drawn again.
      const drag = (zenith) => {
        const slider = ui.menu.all("input")[0];
        slider.value = zenith;
        slider.on.input();
        return says();
      };
      // The line as it is, and what its height is kept for.
      const room = () => ui.menu.all("div").filter((d) => d.className === "row note unseen")
        .map((d) => d.textContent.length);
      return { says, drag, room };
    };
    const out = { untimed: panel(51).says() };
    keep([run(51, 10_000_000, 8.1, 7.0)]);
    out.same = panel(51).says();
    out.lower = panel(51).drag(86);
    // Twice the voxels: the photons' part as it was, the rest doubled.
    out.another = panel(20, field(200)).says();
    out.otherCard = panel(51, field(100, "b")).says();
    keep([run(4, 10_000_000, 59.2, 6.6)]);
    out.sunset = panel(51).drag(84);
    keep([run(4, 10_000_000, 59.2, 6.6)], field(300));
    out.higher = panel(4, field(300)).drag(30);
    out.stored = JSON.parse(kept.get("soar.lightingTimes")).map((e) => e.runs.length);
    keep([run(30, 100_000_000, 171.2, 60.6)], field(300));
    const swept = panel(51, field(300));
    out.swept = Array.from({ length: 90 }, (_, zenith) => (
      [swept.drag(zenith).length, Math.max(...swept.room())]));
    const bar = (stage, share) => {
      const c = { stage: { textContent: "" }, bar: { firstChild: { style: {} } } };
      UI.prototype.refreshSunScreen.call({ panel: "witnessComputing", _sunProgress: c,
        app: { sunScreen: { computing: { stage, share } } } });
      return [c.stage.textContent, c.bar.firstChild.style.width];
    };
    out.bars = [bar("Computing photon density", 0.5), bar("Preparing the lighting…", null),
                bar("Preparing the lighting…", 0.25)];
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_the_estimate_is_of_the_whole_wait(out):
    assert out["untimed"].startswith("Time estimates appear here")
    assert out["same"].startswith("On this machine: 1 million at most 8 s · 10 million about 8 s")
    assert "lower sun" not in out["same"]


def test_the_estimate_names_the_sun_it_was_timed_under(out):
    """And follows the sun as a slider moves it."""
    lower = out["lower"]
    assert lower.startswith("On this machine with the sun at 51°: ")
    assert "10 million about 8 s" in lower
    assert lower.endswith("A lower sun can take longer.")
    higher = out["higher"]
    assert higher.startswith("On this machine with the sun at 4°: ")
    assert "10 million about 59 s" in higher and "lower sun" not in higher
    # Of the suns timed, the nearest in height.
    assert "sun at 4°: " in out["sunset"] and "10 million about 59 s" in out["sunset"]


def test_the_line_keeps_the_height_of_its_longest_words(out):
    """The sliders are over it in a panel that stands on the window's foot: a
    line that wrapped under one sun and not the next moved them."""
    said = [length for length, _ in out["swept"]]
    assert min(said) < max(said) and all(length <= room for length, room in out["swept"])


def test_a_field_not_timed_yet_goes_by_the_one_nearest_in_size(out):
    assert out["another"] == ("On this machine: 1 million roughly 9 s · 10 million "
                              "roughly 9 s · 100 million roughly 72 s.")
    # Another card's times say nothing of this one's.
    assert out["otherCard"] == out["untimed"]
    assert out["stored"] == [2, 1]


def test_the_preparing_has_a_bar_of_its_own(out):
    assert out["bars"] == [["Computing photon density — 50%", "50%"],
                           ["Preparing the lighting…", "0%"],
                           ["Preparing the lighting — 25%", "25%"]]
