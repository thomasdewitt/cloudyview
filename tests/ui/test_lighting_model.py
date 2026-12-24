"""The lighting screen: glimpse or witness, a precomputed sun, a small
computation from start to end, and Cancel at each stage of one."""

import re

import pytest

from tests.ui.soar import WORK_S


@pytest.fixture
def lit(shared, demos):
    """A flight of a case with a lighting of its own, drawn by glimpse."""
    return shared(demos.lit).draw_with("glimpse").resume()


@pytest.fixture
def unlit(shared, demos):
    """A flight of a case without one; what one test computes the next has,
    so the tests of this case follow one another."""
    return shared(demos.lit_icy, lights=0)


def compute(tab, photons="1 M"):
    tab.pick(photons)
    tab.button("Compute photon density and render using Witness", exact=True).click()
    assert tab.panel == "witnessComputing"


def test_the_screen_switches_and_says_so(lit, demos):
    sun = demos.meta[demos.lit]["lights"][0]["sun"]
    lit.lighting_screen()
    assert "Currently rendered with Glimpse" in lit.words()
    assert not lit.button("Render using Glimpse").is_enabled(), "it draws already"
    lit.take("witness").hear("Lighting model set to Witness.")
    assert lit.sun == [sun["azimuth"], sun["elevation"]]
    assert "Currently rendered with Witness" in lit.words()
    assert len(lit.lit("#menu .sun-ready")) == 1
    assert "Current: Witness, " in lit.menu().row("sun").inner_text()
    lit.lighting_screen().take("glimpse").hear("Lighting model set to Glimpse.")
    assert "Currently rendered with Glimpse" in lit.words()
    assert "Current: Glimpse, " in lit.menu().row("sun").inner_text()


def test_under_witness_the_capture_panel_says_what_is_witnesss(lit):
    lit.draw_with("witness").open("capture", "capture")
    assert lit.button("Render in browser").is_visible()
    assert not lit.button("Render in terminal").is_visible(), "witness has no command"
    lit.pick("Glimpse")
    assert lit.button("Render in terminal").is_visible()
    lit.pick("Witness")


def aim(tab, zenith):
    """Move the sun on witness's screen, and wait for glimpse's picture of it."""
    tab.slide("Solar zenith", zenith)
    tab.until("!soar.renderer.witnessActive", "the preview", WORK_S)
    assert tab.sun[1] == 90 - zenith and "rendered with Glimpse" in tab.words()


def test_leaving_keeps_what_is_drawn(lit):
    sun = lit.draw_with("witness").sun
    lit.lighting_screen()
    assert lit.drawn_by == "witness" and "rendered with Witness" in lit.words()
    lit.button("Back").click()
    assert lit.panel == "main" and lit.drawn_by == "witness"

    aim(lit.lighting_screen(), 70)
    assert not lit.button("Render using Glimpse").is_enabled(), "it draws already"
    lit.button("Back").click()
    assert lit.panel == "main" and lit.sun[1] == 20 and lit.drawn_by == "glimpse"

    assert lit.lighting_screen().take("witness").sun == sun


def test_witness_back_while_a_frame_waits_for_the_card(lit):
    """A frame held where it waits for its targets while witness is given back
    with its own sun."""
    sun = lit.draw_with("witness").sun
    aim(lit.lighting_screen(), 60)
    lit.settled()
    lit.js("""() => {
      const r = soar.renderer, real = r._ensureCityTargets;
      window.__held = false;
      r._ensureCityTargets = async function (targets, stride) {
        await real.call(this, targets, stride);
        if (__held) return;
        window.__held = true;
        await new Promise((go) => { window.__go = () => {
          r._ensureCityTargets = real; go(); }; });
      };
    }""")
    lit.slide("Solar zenith", 70)
    lit.until("window.__held", "the frame to wait", 30)
    assert lit.take("witness").sun == sun
    frame = lit.js("window.__go(); soar.frameIndex")
    lit.until(f"soar.frameIndex > {frame} + 2 || soar.stop", "frames to go on")
    assert not lit.js("soar.stop"), lit.page.locator("#loading").inner_text()


def test_the_exposure_follows_the_light_and_not_the_tier(lit):
    """A field opens exposed as its view asks; a low sun is exposed for longer;
    and Minimal is metered as every tier is."""
    lit.draw_with("glimpse")
    lit.open("quality", "quality")
    assert "Haze" not in lit.words()
    lit.pick("Minimal")
    assert lit.js("soar.autoExposure")
    aim(lit.lighting_screen(), 30)
    glided = "soar._aeSettled && !soar.renderer._meterBusy"
    lit.until(glided, "the exposure")
    high = lit.js("soar.exposure")
    lit.slide("Solar zenith", 84)
    lit.until(f"soar.exposure > 1.2 * {high} && {glided}", "more exposure")
    assert high > 4
    lit.slide("Solar zenith", 30)
    lit.until(f"soar.exposure < 1.1 * {high} && {glided}", "less exposure")
    lit.button("Back").click()
    lit.resume()


def test_another_tiling_needs_its_own_light(lit):
    tiled = lit.draw_with("witness").js("soar.renderer.periodic")
    lit.row("periodic").click()
    lit.until("soar.ui.panel === 'lighting'", "the lighting screen", 60)
    assert lit.js("soar.renderer.periodic") != tiled
    assert "this tiling needs its own photon density" in lit.words()
    assert "Precomputed" not in lit.words()
    lit.button("Back").click()
    assert lit.js("soar.renderer.periodic") != tiled and lit.drawn_by == "glimpse"
    lit.row("periodic").click()
    assert "Precomputed" in lit.lighting_screen().words()
    lit.take("witness")


def test_over_glimpse_what_is_chosen_stays(unlit):
    unlit.lighting_screen()
    assert "Precomputed" not in unlit.words()
    assert "Time estimates appear here" in unlit.words()
    unlit.slide("Solar zenith", 30)
    unlit.slide("Haze length scale", 0.7)
    haze = unlit.js("soar._viewKwargs().haze")
    unlit.button("Back").click()
    assert unlit.panel == "main" and unlit.sun[1] == 60 and unlit.drawn_by == "glimpse"
    assert unlit.js("soar._viewKwargs().haze") == pytest.approx(haze, rel=1e-6)


def test_cancel_while_computing_goes_back_to_the_panel(unlit):
    unlit.lighting_screen().slide("Solar zenith", 50)
    sun = unlit.sun
    compute(unlit, "100 M")
    unlit.until("""/photon density — [1-9]/.test(document.getElementById("menu").innerText)""",
                "the photons to be counted", WORK_S)
    unlit.button("Cancel").click()
    assert unlit.panel == "lighting" and unlit.sun == sun and unlit.drawn_by == "glimpse"
    assert not unlit.js("soar.renderer.witness"), "no lighting was kept"


def test_a_small_computation_flies_witness(unlit):
    unlit.lighting_screen().slide("Solar zenith", 40)
    # Every stage the panel shows on the way, as it shows it.
    unlit.js("""() => {
      window.__stages = [];
      const look = () => {
        const line = soar.ui.panel === "witnessComputing"
          ? document.querySelector("#menu .progress-bar")?.previousSibling.textContent : null;
        if (line && line !== __stages.at(-1)) __stages.push(line);
      };
      new MutationObserver(look).observe(document.getElementById("menu"),
        { subtree: true, childList: true, characterData: true });
    }""")
    compute(unlit)
    assert "For the sun at elevation 50.0°" in unlit.words()
    unlit.hear("Witness photon density finished.", WORK_S)
    assert unlit.drawn_by == "witness" and unlit.panel == "lighting"
    assert unlit.sun[1] == 50 and len(unlit.lit("#menu .sun-ready")) == 1
    stages = unlit.js("window.__stages")
    assert any(re.match(r"Computing photon density — \d+%", s) for s in stages), stages
    assert any(re.match(r"Preparing .* — \d+%", s) for s in stages), stages


def test_then_the_wait_is_known_and_named_for_its_sun(unlit):
    assert unlit.js("localStorage.getItem('soar.lightingTimes')"), \
        "the computation before this test"
    unlit.draw_with("witness").lighting_screen()      # the sun computed is on it
    assert re.search(r"On this machine: 1 million (about|up to|under) ", unlit.words())
    # Computed again, a sun is on the panel once, the one before kept beside it.
    suns = unlit.page.locator("#menu .sun-ready button")
    assert suns.count() == 1
    for zenith, count in ((40, 1), (45, 2)):
        unlit.slide("Solar zenith", zenith)
        unlit.mark()
        compute(unlit)
        unlit.hear("Witness photon density finished.", WORK_S)
        assert suns.count() == count
    suns.first.click()
    unlit.until("soar.sunElevation === 50 && soar.renderer.witnessActive",
                "the first sun's light again", WORK_S)
    unlit.slide("Solar zenith", 80)
    assert re.search("On this machine with the sun at (50|45)°:", unlit.words())
    assert "A lower sun can take longer." in unlit.words()
    # What it says of the sun does not move the sliders as it wraps.
    slider = unlit.page.locator("#menu .row").filter(has_text="Solar zenith")
    tops = set()
    for zenith in range(0, 90, 5):
        unlit.slide("Solar zenith", zenith)
        tops.add(slider.bounding_box()["y"])
    assert len(tops) == 1, tops
    unlit.button("Back").click()


def test_cancel_while_preparing_makes_no_light(unlit):
    aim(unlit.draw_with("witness").lighting_screen(), 85)
    suns = unlit.page.locator("#menu .sun-ready button").count()
    # Pressed by the page at the first line of the preparing, which on a
    # fast card is over before a test could press it.
    unlit.js("""() => {
      const watch = new MutationObserver(() => {
        const menu = document.getElementById("menu");
        if (soar.ui.panel !== "witnessComputing" || !/Preparing/.test(menu.innerText)) return;
        watch.disconnect();
        [...menu.querySelectorAll("button")].find((b) => b.innerText.startsWith("Cancel")).click();
      });
      watch.observe(document.getElementById("menu"),
        { subtree: true, childList: true, characterData: true });
    }""")
    unlit.mark()
    compute(unlit)
    unlit.until("soar.ui.panel === 'lighting'", "the Cancel", WORK_S)
    assert unlit.sun[1] == 5 and unlit.drawn_by == "glimpse"
    assert unlit.page.locator("#menu .sun-ready button").count() == suns
    assert not any("photon density finished" in line for line in unlit.said())
