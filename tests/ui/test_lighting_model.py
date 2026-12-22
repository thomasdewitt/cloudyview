"""The lighting screen: glimpse or witness, a ready-made lighting, a small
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
    tab.button("Compute photon density for this sun").click()
    assert tab.panel == "witnessComputing"


def test_the_screen_switches_and_says_so(lit, demos):
    sun = demos.meta[demos.lit]["lights"][0]["sun"]
    lit.lighting_screen()
    assert "Photons" not in lit.words(), "glimpse has the sun alone"
    lit.lighting_model("witness").click()
    lit.hear("Lighting model set to Witness.", WORK_S)
    assert lit.drawn_by == "witness" and lit.sun == [sun["azimuth"], sun["elevation"]]
    assert lit.panel == "witnessSun" and "Photons" in lit.words()
    assert "Current: Witness, " in lit.menu().row("sun").inner_text()
    lit.lighting_screen().lighting_model("glimpse").click()
    lit.hear("Lighting model set to Glimpse.", WORK_S)
    assert lit.drawn_by == "glimpse" and lit.panel == "sun"
    assert "Current: Glimpse, " in lit.menu().row("sun").inner_text()


def test_under_witness_the_panels_say_what_is_witnesss(lit):
    lit.draw_with("witness").open("quality", "quality")
    assert "Depth toward the sun:" in lit.words()
    lit.open("capture", "capture")
    assert lit.button("Render in browser").is_visible()
    assert not lit.button("Render in terminal").is_visible(), "witness has no command"
    lit.pick("Glimpse")
    assert lit.button("Render in terminal").is_visible()
    lit.pick("Witness")


PREVIEW = "The picture is Glimpse's, to aim the sun by."


def aim(tab, zenith):
    """Move the sun on witness's screen, and wait for glimpse's picture of it."""
    tab.slide("Solar zenith", zenith)
    tab.until("!soar.renderer.witnessActive", "the preview", WORK_S)
    assert tab.sun[1] == 90 - zenith and PREVIEW in tab.words()


def test_time_of_day_under_witness_and_cancel(lit):
    sun = lit.draw_with("witness").sun
    lit.lighting_screen()
    assert lit.drawn_by == "witness" and PREVIEW not in lit.words()
    lit.button("Back").click()
    assert lit.panel == "main" and lit.drawn_by == "witness"

    aim(lit.lighting_screen(), 70)
    assert "Back to the sun and the lighting you had" in lit.words()
    lit.button("Cancel").click()
    assert lit.panel == "main" and lit.sun == sun and lit.drawn_by == "witness"

    aim(lit.lighting_screen(), 70)
    lit.page.locator("#menu .sun-ready button").first.click()
    lit.until("soar.renderer.witnessActive", "the ready-made lighting", WORK_S)
    assert lit.sun == sun


def test_glimpse_from_witness_keeps_the_sun_aimed(lit):
    aim(lit.draw_with("witness").lighting_screen(), 70)
    lit.lighting_model("glimpse").click()
    lit.until("soar.ui.panel === 'sun'", "glimpse's screen", WORK_S)
    assert lit.drawn_by == "glimpse" and lit.sun[1] == 20


@pytest.mark.parametrize("which", ["frame", "meter"])
def test_cancel_while_a_frame_waits_for_the_card(lit, which):
    """A frame, or the exposure meter, held where it waits for its targets
    while Cancel gives witness back with its own sun."""
    sun = lit.draw_with("witness").sun
    aim(lit.lighting_screen(), 60)
    lit.settled()
    # On whatever tier the card settled at: Minimal, a busy card's, has no meter.
    lit.js("soar.setAutoExposure(true)")
    lit.js("""(which) => {
      const r = soar.renderer, real = r._ensureSurfaceTarget;
      window.__held = false;
      r._ensureSurfaceTarget = async function (targets) {
        await real.call(this, targets);
        if (__held || (targets === this._meterTargets) !== (which === "meter")) return;
        window.__held = true;
        await new Promise((go) => { window.__go = () => {
          r._ensureSurfaceTarget = real; go(); }; });
      };
    }""", which)
    lit.slide("Solar zenith", 70)
    # Each slide marches again, and the meter reads what is marched.
    lit.until("window.__held", f"the {which} to wait", 30)
    lit.button("Cancel").click()
    assert lit.drawn_by == "witness" and lit.sun == sun
    frame = lit.js("window.__go(); soar.frameIndex")
    lit.until(f"soar.frameIndex > {frame} + 2 || soar.stop", "frames to go on")
    assert not lit.js("soar.stop"), lit.page.locator("#loading").inner_text()


def test_another_tiling_needs_its_own_light(lit):
    tiled = lit.draw_with("witness").js("soar.renderer.periodic")
    lit.row("periodic").click()
    lit.until("soar.ui.panel === 'witnessSun'", "the sun screen", 60)
    assert lit.js("soar.renderer.periodic") != tiled
    assert "this tiling needs its own photon density" in lit.words()
    assert "Ready-made" not in lit.words()
    lit.button("Cancel").click()
    assert lit.js("soar.renderer.periodic") == tiled and lit.drawn_by == "witness"


def test_witness_without_a_lighting_is_the_screen_that_computes_one(unlit):
    sun = unlit.sun
    unlit.lighting_screen().lighting_model("witness").click()
    assert unlit.panel == "witnessSun" and unlit.drawn_by == "glimpse"
    assert PREVIEW in unlit.words()
    assert "a million suits a laptop" in unlit.words()
    unlit.slide("Solar zenith", 30)
    unlit.slide("Dry haze at the ground", 8)
    unlit.button("Cancel").click()
    assert unlit.panel == "main" and unlit.sun == sun and unlit.drawn_by == "glimpse"


def test_cancel_while_computing_leaves_all_as_it_was(unlit):
    sun = unlit.sun
    unlit.lighting_screen().lighting_model("witness").click()
    unlit.slide("Solar zenith", 50)
    compute(unlit, "100 M")
    unlit.until("""/photon density — [1-9]/.test(document.getElementById("menu").innerText)""",
                "the photons to be counted", WORK_S)
    unlit.button("Cancel").click()
    assert unlit.panel == "main" and unlit.sun == sun and unlit.drawn_by == "glimpse"
    assert not unlit.js("soar.renderer.witness"), "no lighting was kept"


def test_a_small_computation_flies_witness(unlit):
    unlit.lighting_screen().lighting_model("witness").click()
    unlit.slide("Solar zenith", 40)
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
    assert unlit.drawn_by == "witness" and unlit.panel == "main"
    assert unlit.sun[1] == 50
    stages = unlit.js("window.__stages")
    assert any(re.match(r"Computing photon density — \d+%", s) for s in stages), stages
    assert any(re.match(r"Preparing .* — \d+%", s) for s in stages), stages


def test_then_the_wait_is_known_and_named_for_its_sun(unlit):
    assert unlit.js("soar.scene.lightingRuns?.length"), "the computation before this test"
    unlit.draw_with("witness").lighting_screen()
    assert re.search(r"On this machine: 1 million (about|up to|under) ", unlit.words())
    unlit.slide("Solar zenith", 80)
    assert "On this machine with the sun at 50°:" in unlit.words()
    assert "A lower sun can take longer." in unlit.words()
    unlit.button("Cancel").click()


def test_cancel_while_preparing_gives_the_old_light_back(unlit):
    sun = unlit.draw_with("witness").sun
    aim(unlit.lighting_screen(), 85)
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
    unlit.until("soar.ui.panel === 'main'", "the Cancel", WORK_S)
    assert unlit.sun == sun and unlit.drawn_by == "witness"
    assert not any("photon density finished" in line for line in unlit.said())
