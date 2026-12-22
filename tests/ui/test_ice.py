"""Ice detection: on, off, greyed under witness, and where there is none."""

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


def test_it_is_glimpses(icy):
    """Going to witness ends it, and under witness its row is greyed."""
    tab = icy.draw_with("glimpse").resume()
    tab.ice_on()
    tab.draw_with("witness")
    assert not tab.js("soar.iceModeOn || soar.renderer.iceMode")
    assert tab.row("ice").is_disabled()
    assert "Requires Glimpse lighting model" in tab.row("ice").inner_text()
    tab.resume().press("i")
    tab.hear("Ice detection requires the Glimpse lighting model.")
    assert tab.drawn_by == "witness" and not tab.js("soar.iceModeOn")
    assert tab.draw_with("glimpse").row("ice").is_enabled()


def test_a_field_without_ice_says_so(shared, demos):
    tab = shared(demos.iceless).resume()
    note = tab.js("soar.scene.iceNote")
    assert note and tab.menu().row("ice").is_disabled()
    assert note in tab.row("ice").inner_text()
    tab.resume().press("i")
    tab.hear(note)


def test_the_quality_panel_offers_what_the_march_drawing_reads(icy):
    """Witness's march, which draws glimpse by day too, has no level of detail
    and no haze but one that thins with height; ice detection is glimpse's own
    march, which has both. Witness's haze is its lighting's, and only said."""
    def advanced(tab):
        tab.open("quality", "quality")
        if "Contrast" not in tab.words():
            tab.button("Advanced").click()
        words = tab.words()
        return (tab.page.locator("#menu .row", has_text="Haze").locator("input").count() == 1,
                "Haze (height dependent" in words, "Level of detail" in words)

    tab = icy.draw_with("glimpse").resume()
    assert advanced(tab) == (True, False, False)
    tab.slide("Haze", 0.0)
    assert "86.4 km" in tab.words()                       # the molecules' own
    tab.pick("Auto")
    assert "32.7 km" in tab.words()                       # the default
    tab.resume().ice_on()
    assert advanced(tab) == (True, True, True)
    tab.resume().press("i")
    tab.draw_with("witness")
    assert advanced(tab) == (False, False, False)
    air = tab.js("(({ rayleigh, haze }) => ({ rayleigh, haze }))(soar.renderer.witness.light.air)")
    km = 1e-3 / (air["rayleigh"][1] + air["haze"])
    assert f"Haze: {km:.1f} km, part of this lighting." in tab.words()
    tab.button("Advanced").click()
