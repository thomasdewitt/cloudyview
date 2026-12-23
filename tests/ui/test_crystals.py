"""The ice crystals, chosen on the lighting screen for the flight and on the
render panel for its image alone."""

import json
import shlex

import pytest
from PIL import Image

from tests.ui.soar import WORK_S
from tests.ui.test_captures import render, save


@pytest.fixture
def tab(shared, demos):
    return shared(demos.lit_icy)


def advanced(tab):
    """The open panel's Advanced fold, open."""
    fold = tab.page.locator("#menu details.advanced").first
    if not fold.evaluate("(d) => d.open"):
        fold.locator("summary").click()
    return tab


def held(tab):
    return tab.js("soar.renderer.witness.light.ice")


def test_other_crystals_need_their_own_light(tab):
    tab.draw_with("witness")
    assert held(tab) == ["8 columns", "moderate"]
    advanced(tab.lighting_screen()).pick("Smooth")
    tab.until("!soar.renderer.witnessActive", "glimpse's picture in them", WORK_S)
    assert "Precomputed" not in tab.words()
    tab.pick("1 M")
    tab.mark()
    tab.button("Compute photon density and render using Witness", exact=True).click()
    tab.hear("Witness photon density finished.", WORK_S)
    assert tab.drawn_by == "witness" and held(tab) == ["8 columns", "smooth"]
    # The fold is as it was left, and says the crystals drawn.
    assert tab.lit("#menu details.advanced") == ["Smooth"]
    habit = tab.page.locator("#menu details.advanced select")
    assert habit.input_value() == "8 columns"
    habit.select_option("plate")
    tab.until("!soar.renderer.witnessActive", "glimpse's picture in them", WORK_S)
    assert tab.js("soar._viewKwargs().crystals") == {"habit": "plate", "roughness": "smooth"}
    habit.select_option("8 columns")
    tab.pick("Moderate")
    assert tab.take("witness").js("soar.crystals.roughness") == "moderate"
    assert held(tab) == ["8 columns", "moderate"]


def picture(tab):
    """What the render panel's image says made it, saved."""
    file = save(tab, "Download")
    return json.loads(Image.open(file.path()).text["cloudyview.render_metadata"])


@pytest.mark.parametrize("kind", ["witness", "glimpse", "behold"])
def test_a_still_in_other_crystals_leaves_the_flights(tab, kind):
    tab.draw_with("witness").resume()
    tab.press("p")
    tab.pick(kind.capitalize())
    tab.pick("1280 x 720")
    advanced(tab).pick("Smooth")
    if kind == "behold":
        tab.page.get_by_label("Samples per pixel, as a power of 2").fill("2")
        tab.button("Render in browser").click()
        tab.until("soar.beholdRun?.status === 'done'", "the picture", WORK_S)
    else:
        render(tab)
    assert tab.drawn_by == "witness" and held(tab) == ["8 columns", "moderate"]
    assert tab.js("soar.crystals.roughness") == "moderate"
    made = picture(tab)
    assert made["render"]["ice"] == ["8 columns", "smooth"]
    if kind != "witness":              # which has no command
        words = shlex.split(made["reproduction_command"])
        at = words.index("--ice-habit")
        assert words[at:at + 4] == ["--ice-habit", "8 columns", "--ice-roughness", "smooth"]
    advanced(tab).pick("Moderate")
    assert tab.js("soar.captureCrystals") is None
    if kind == "behold":
        tab.js("soar.releaseBehold()")
    tab.resume()
