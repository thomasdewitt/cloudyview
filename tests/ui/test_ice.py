"""Ice detection: on, off, under either march, and where there is none."""

import pytest

from tests.ui.soar import WORK_S


@pytest.fixture
def icy(shared, demos):
    tab = shared(demos.lit_icy)
    if tab.js("soar.iceModeOn"):                 # left on by a test that failed
        tab.resume().press("i")
    return tab


def test_on_and_off_by_the_key_and_by_the_row(icy):
    tab = icy.draw_with("glimpse").resume()
    tab.ice_on()
    tab.press("i")
    tab.hear("Ice detection off.")
    tab.menu().row("ice").click()
    tab.until("""document.querySelector('#menu [data-menu-key="ice"]')
                 .getAttribute("aria-checked") === "true" """, "the row to say so", WORK_S)
    assert "False color to show ice phase fraction" in tab.row("ice").inner_text()
    tab.row("ice").click()
    tab.until("!soar.iceModeOn", "it to go off")


def test_basic_mode_has_none_and_ends_it(icy):
    tab = icy.draw_with("glimpse").resume()
    tab.ice_on()
    tab.menu().row("mode").locator("button", has_text="basic").click()
    assert not tab.js("soar.iceModeOn || soar.renderer.iceMode")
    tab.row("mode").locator("button", has_text="research").click()
    assert tab.row("ice").get_attribute("aria-checked") == "false"


def test_it_stays_from_one_march_to_the_other(icy):
    """Both marches read the ice, so either draws its colours: going from one
    to the other leaves them on, and the row works under each."""
    tab = icy.draw_with("glimpse").resume()
    tab.ice_on()
    for march in ("witness", "glimpse"):
        tab.draw_with(march)
        assert tab.js("soar.iceModeOn && soar.renderer.iceMode")
        assert tab.row("ice").is_enabled()
        assert tab.row("ice").get_attribute("aria-checked") == "true"
    tab.row("ice").click()
    tab.until("!soar.iceModeOn", "it to go off")


def test_a_field_without_ice_says_so(shared, demos):
    tab = shared(demos.iceless).resume()
    note = tab.js("soar.scene.iceNote")
    assert note and tab.menu().row("ice").is_disabled()
    assert note in tab.row("ice").inner_text()
    tab.resume().press("i")
    tab.hear(note)
