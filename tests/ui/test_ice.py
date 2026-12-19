"""Ice detection: on, off, lent by witness, and where there is none."""

import pytest

from tests.ui.soar import WORK_S

ON = "Ice detection on — liquid burns red, ice glows cyan."


@pytest.fixture
def icy(shared, demos):
    tab = shared(demos.lit_icy)
    if tab.js("soar.iceModeOn"):                 # left on by a test that failed
        tab.resume().press("i")
    return tab


def ice_on(tab):
    tab.press("i")
    said = tab.hear(ON, WORK_S)
    assert tab.js("soar.iceModeOn && soar.renderer.iceMode")
    return said


def test_on_and_off_by_the_key_and_by_the_row(icy):
    tab = icy.draw_with("glimpse").resume()
    ice_on(tab)
    tab.press("i")
    tab.hear("Ice detection off.")
    tab.menu().row("ice").click()
    tab.until("""document.querySelector('#menu [data-menu-key="ice"]')
                 .innerText.includes("Ice detection: on")""", "the row to say so", WORK_S)
    tab.row("ice").click()
    tab.until("!soar.iceModeOn", "it to go off")


def test_basic_mode_has_none_and_ends_it(icy):
    tab = icy.draw_with("glimpse").resume()
    ice_on(tab)
    tab.menu().row("mode").locator("button", has_text="basic").click()
    assert not tab.js("soar.iceModeOn || soar.renderer.iceMode")
    tab.row("mode").locator("button", has_text="research").click()
    assert "Ice detection: off" in tab.row("ice").inner_text()


def test_witness_lends_the_picture_and_takes_it_back(icy):
    tab = icy.draw_with("witness").resume()
    assert "witness comes back when it goes off" in ice_on(tab)
    assert tab.drawn_by == "glimpse"
    tab.press("i")
    tab.hear("Ice detection off. Back to witness.")
    tab.until("soar.renderer.witnessActive", "witness back", WORK_S)

    ice_on(tab.resume())
    tab.mark()
    tab.menu().lighting_model("witness").click()
    tab.hear("Ice detection is off: glimpse draws it.", WORK_S)
    assert tab.drawn_by == "witness" and not tab.js("soar.iceModeOn")


def test_a_field_without_ice_says_so(shared, demos):
    tab = shared(demos.iceless).resume()
    note = tab.js("soar.scene.iceNote")
    assert note and tab.menu().row("ice").is_disabled()
    assert note in tab.row("ice").inner_text()
    tab.resume().press("i")
    tab.hear(note)
