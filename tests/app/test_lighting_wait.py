"""What the sun screen says of a lighting's wait (viewer/sunscreen.js, ui.js
_panel_witnessSun and refreshSunScreen): the whole of it, at the sun it was
timed under, and a bar of its own for the part after the photons.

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
    const run = (sunElevation, photons, seconds, walkSeconds) =>
      ({ sunElevation, photons, seconds, walkSeconds });
    const panel = (lightingRuns, sunElevation) => {
      const app = Object.assign(Object.create(Object.defineProperties(
        {}, Object.getOwnPropertyDescriptors(sunscreen))), {
          scene: { bmax: [1, 1, 1], lightingRuns }, sceneLightings: [],
          renderer: { periodic: true, witness: null }, lightingPhotons: 10_000_000,
          sunAzimuth: 65, sunElevation, sunZenith: 90 - sunElevation, sunCompass: "E",
          setSun({ zenith }) { this.sunZenith = zenith; this.sunElevation = 90 - zenith; } });
      app._sunScreen = { before: { kind: "glimpse", azimuth: 65, elevation: 45,
                                   periodic: true },
                         hazeDry: 5e-5, error: null, computing: null };
      const ui = Object.assign(Object.create(UI.prototype),
                               { app, menu: new Node("div"), panel: "witnessSun", mode: "research" });
      ui._panel_witnessSun();
      const says = () => ({
        note: ui.menu.all("div").map((d) => d.textContent)
          .find((t) => /^On this machine|^More photons/.test(t)),
        compute: ui.menu.all("button").find(
          (b) => b.children[0]?.textContent.startsWith("Compute")).children[1].textContent });
      // The zenith slider, dragged: the panel is not drawn again.
      const drag = (zenith) => {
        const slider = ui.menu.all("input")[0];
        slider.value = zenith;
        slider.on.input();
        return says();
      };
      return { says, drag };
    };
    const midday = [run(51, 10_000_000, 8.1, 7.0)];
    const both = [...midday, run(4, 10_000_000, 59.2, 6.6)];
    const out = {
      untimed: panel([], 51).says(), same: panel(midday, 51).says(),
      lower: panel(midday, 51).drag(86), higher: panel([both[1]], 4).drag(30),
      sunset: panel(both, 51).drag(84),
    };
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
    assert out["untimed"]["note"].startswith("More photons, less noise")
    assert out["untimed"]["compute"] == "10,000,000 photons"
    assert out["same"]["compute"] == "10,000,000 photons, about 8 s"
    assert out["same"]["note"].startswith("On this machine: 1 million at most 8 s")
    assert "lower sun" not in out["same"]["note"]


def test_the_estimate_names_the_sun_it_was_timed_under(out):
    """And follows the sun as a slider moves it."""
    lower = out["lower"]
    assert lower["compute"] == "10,000,000 photons, about 8 s with the sun at 51°"
    assert lower["note"].startswith("On this machine with the sun at 51°: ")
    assert lower["note"].endswith("A lower sun can take longer.")
    higher = out["higher"]
    assert higher["compute"] == "10,000,000 photons, about 59 s with the sun at 4°"
    assert "lower sun" not in higher["note"]
    # Of the suns timed, the nearest in height.
    assert out["sunset"]["compute"] == "10,000,000 photons, about 59 s with the sun at 4°"


def test_the_preparing_has_a_bar_of_its_own(out):
    assert out["bars"] == [["Computing photon density — 50%", "50%"],
                           ["Preparing the lighting…", "0%"],
                           ["Preparing the lighting — 25%", "25%"]]
