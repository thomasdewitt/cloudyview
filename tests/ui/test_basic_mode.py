"""Basic mode: the page picks the renderer, and under witness the suns are the
case's ready-made ones (viewer/witnessing.js rendererFor, ui.js _sunRow)."""

import pytest

from tests.ui.soar import WORK_S


def test_the_visitor_is_offered_no_renderer_and_no_tier(shared, demos):
    tab = shared(demos.lit, "basic").resume()
    assert tab.drawn_by == "glimpse"
    words = tab.menu().words()
    assert "Lighting model" not in words and "Quality" not in words
    tab.open("sun", "sun").slide("Solar zenith", 50)
    assert tab.sun[1] == 40


def test_the_quality_message_does_not_point_at_a_row_that_is_not_there(tab, demos):
    tab.fly(demos.small, "basic")
    line = tab.hear("uality", 30)
    assert "in the menu" not in line


def test_witness_with_one_lighting_states_its_sun(tab, demos):
    tab.fly(demos.lit, "basic", "&renderer=witness")
    tab.until("soar.renderer.witnessActive", "witness", WORK_S)
    row = tab.menu().row("sun")
    assert "Time of day" in row.inner_text() and "Current:" in row.inner_text()
    assert row.evaluate("(row) => row.tagName !== 'BUTTON' && !row.querySelector('button, input')")


@pytest.fixture
def two_lightings(tab, demos):
    """The lit demo, its one lighting listed twice."""
    tab.relit(demos.lit, demos.meta[demos.lit], 2)
    return tab.fly(demos.lit, "basic", "&renderer=witness")


def test_witness_with_two_offers_them_and_nothing_else(two_lightings, demos):
    tab = two_lightings
    sun = demos.meta[demos.lit]["lights"][0]["sun"]
    tab.until("soar.renderer.witnessActive", "witness", WORK_S)
    tab.open("sun", "readySuns")
    rows = tab.page.locator("#menu button.item")
    assert rows.count() == 3                      # the two and Back
    assert tab.page.locator("#menu input").count() == 0
    assert rows.nth(0).is_disabled() and "The sun now" in rows.nth(0).inner_text()
    rows.nth(1).click()
    tab.hear(f"The sun is at azimuth {sun['azimuth']:g}°, "
             f"elevation {sun['elevation']:g}°.", WORK_S)
    assert tab.js("soar.renderer.witness.lightingIndex") == 1
    assert rows.nth(1).is_disabled() and rows.nth(0).is_enabled()


def test_coming_from_witness_in_research_the_page_picks_again(shared, demos):
    tab = shared(demos.lit).draw_with("witness")
    tab.row("mode").locator("button", has_text="basic").click()
    tab.hear("This mode is drawn by glimpse.", WORK_S)
    assert tab.drawn_by == "glimpse"
