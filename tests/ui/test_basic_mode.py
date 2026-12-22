"""Basic mode: the page picks the renderer, witness where this machine holds the
rate with it and glimpse otherwise, and under witness the suns are the case's
ready-made ones (viewer/witnessing.js rendererFor, witnessHoldsRate;
panels/pause.js _sunRow)."""

import time

import pytest

from tests.ui.soar import WORK_S


def test_the_visitor_is_offered_no_renderer_and_no_tier(shared, demos):
    # glimpse, for the sun it can move.
    tab = shared(demos.lit, "basic", "&renderer=glimpse").resume()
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
    tab.until("soar.renderer.witness.lightingIndex === 1", "the other lighting", WORK_S)
    assert tab.sun == [sun["azimuth"], sun["elevation"]]
    tab.until("document.querySelectorAll('#menu button.item')[1].disabled", "its row to say so")
    assert rows.nth(0).is_enabled()


# Whether the machine holds the rate with witness, given here in place of what
# this one measures: ANSWER, an expression of the page's tierMeasured.
HOLDS = """
let viewer;
Object.defineProperty(window, "soar", { configurable: true, get: () => viewer, set(v) {
  viewer = v;
  Object.defineProperty(v, "witnessHoldsRate", { get() {
    const { glimpse, witness } = this.tierMeasured;
    return ANSWER;
  } });
} });
"""


@pytest.mark.parametrize("says, flown", [("true", "witness"), ("false", "glimpse")])
def test_the_page_picks_again_when_the_probe_has_settled(tab, demos, says, flown):
    """Yes once glimpse has been probed, and what `says` after witness has."""
    tab.page.add_init_script(HOLDS.replace(
        "ANSWER", f"witness ? {says} : glimpse ? true : null"))
    tab.fly(demos.lit, "basic")
    tab.hear("Lighting model set to Witness.", WORK_S)
    tab.until("soar.tierMeasured.witness && !soar._probe && soar._confirmTimer === null",
              "witness to be probed in its turn", WORK_S)
    if flown == "glimpse":
        tab.hear("Lighting model set to Glimpse.", WORK_S)
    tab.settled()
    time.sleep(3.0)                              # and that is the end of it
    assert tab.drawn_by == flown
    assert sum("Lighting model set to" in line for line in tab.said()) == \
        (1 if flown == "witness" else 2)


def test_the_sun_panel_gives_way_when_witness_comes(tab, demos):
    """Its sliders are for glimpse's sun."""
    tab.page.add_init_script(HOLDS.replace("ANSWER", "window.__holds ?? null"))
    tab.fly(demos.lit, "basic").open("sun", "sun")
    tab.js("() => { window.__holds = true; return soar.flyRendererPicked(); }")
    assert tab.drawn_by == "witness" and tab.panel == "main"


def to_mode(tab, name):
    tab.menu().row("mode").locator("button", has_text=name).click()


@pytest.mark.parametrize("chosen, ms, flown", [
    ("witness", 60, "glimpse"), ("witness", 38, "glimpse"), ("witness", 30, "witness"),
    ("glimpse", 30, "witness")])
def test_coming_from_research_the_page_picks_again(shared, demos, chosen, ms, flown):
    """For itself, by what witness measured on this field, whichever of the
    two the visitor was flying by choice. 38 ms holds the rate and has no
    room under it (K.WITNESS_GIVEN_UNDER_SHARE)."""
    tab = shared(demos.lit)
    to_mode(tab, "research")                     # where the test before left it
    tab.draw_with(chosen).mark()
    tab.js("(ms) => { soar.tierMeasured.witness = { tier: 'minimal', ms }; }", ms)
    to_mode(tab, "basic")
    if flown != chosen:
        tab.hear(f"Lighting model set to {flown.capitalize()}.", WORK_S)
    tab.settled()
    assert tab.drawn_by == flown
    assert sum("Lighting model set to" in line for line in tab.said()) == (flown != chosen)


def test_back_in_research_before_witness_has_come(shared, demos):
    """Basic's pick takes a moment to load. A visitor who is back in research
    by then flies what they chose there."""
    tab = shared(demos.lit, own="back")
    tab.draw_with("glimpse").mark()
    tab.js("soar.tierMeasured.witness = { tier: 'minimal', ms: 30 }")
    to_mode(tab, "basic")
    to_mode(tab, "research")
    tab.until("!soar._witnessLoading", "the lighting to have loaded", WORK_S)
    time.sleep(1.0)
    assert tab.drawn_by == "glimpse"
    assert not any("Lighting model set to" in line for line in tab.said())


@pytest.fixture
def slow_flight(shared, demos):
    """Under witness in research, W held, every frame made to take as long as
    it is told: what a heavy view is to a card that held the rate where the
    flight began."""
    tab = shared(demos.lit)
    to_mode(tab, "research")
    tab.draw_with("witness")
    tab.js("""() => {
        const r = soar.renderer, draw = r.drawFrame;
        window.__wait = 0;
        r.drawFrame = async function (...args) {
          if (window.__wait) await new Promise((done) => setTimeout(done, window.__wait));
          return draw.apply(this, args);
        };
    }""")

    def fly(tier, wait):
        """From `tier`, as settled on, with the rate held so far."""
        tab.js("""([tier, wait]) => {
            soar.qualityTier = tier;
            soar.renderer.setQualityTier(tier);
            soar.tierMeasured = { witness: { tier: "minimal", ms: 30 } };
            soar._armGovernor();
            window.__wait = wait;
        }""", [tier, wait])
        tab.mark()
        tab.page.keyboard.down("w")
        return tab
    yield tab, fly
    tab.page.keyboard.up("w")
    tab.js("() => { window.__wait = 0; delete soar.renderer.drawFrame; }")


def test_witness_that_turns_out_too_slow_in_flight_gives_way(slow_flight):
    """The probe saw the opening view only. Once, for the rest of the field,
    and with the line every change of renderer has."""
    tab, fly = slow_flight
    to_mode(tab, "basic")
    tab.resume()
    fly("minimal", 60)
    tab.hear("Lighting model set to Glimpse.", 30)
    tab.js("window.__wait = 0")                  # fast again, and it stays
    tab.settled()
    time.sleep(3.0)
    assert tab.drawn_by == "glimpse"
    assert sum("Lighting model set to" in line for line in tab.said()) == 1


def test_in_research_the_visitor_chose(slow_flight):
    """There a slow witness stays; on coming to basic it is known."""
    tab, fly = slow_flight
    tab.resume()
    fly("minimal", 60)
    tab.until("soar.tierMeasured.witnessRefused", "the governor's word", 30)
    time.sleep(1.0)
    assert tab.drawn_by == "witness"
    tab.page.keyboard.up("w")
    tab.js("window.__wait = 0")
    to_mode(tab, "basic")
    tab.hear("Lighting model set to Glimpse.", WORK_S)
