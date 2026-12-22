"""The pause menu in research mode: each row does its thing, each panel opens,
works and closes. Witness's sun screen, stills, recording and ice detection
have files of their own."""

import pytest

from tests.ui.soar import ROWS


@pytest.fixture
def tab(shared, demos):
    return shared(demos.small).resume()


PANELS = {
    "sun": ("sun", "Solar zenith"),
    "quality": ("quality", "Advanced"),
    "capture": ("capture", "Render in browser"),
    "controls": ("controls", "Strafe"),
}


@pytest.mark.parametrize("row", PANELS)
def test_a_panel_opens_and_goes_back(tab, row):
    panel, words = PANELS[row]
    tab.open(row, panel)
    assert words in tab.words()
    tab.button("Back").click()
    assert tab.panel == "main"
    tab.open(row, panel)
    tab.escape()
    assert tab.panel == "main"
    tab.escape()
    assert tab.panel is None and not tab.js("soar.paused")


def test_a_choice_keeps_the_keyboards_place(tab):
    """A choice builds the panel again; the next Tab goes on from it."""
    tab.open("capture", "capture")
    tab.button("1280 x 720").focus()
    tab.page.keyboard.press("Enter")
    assert "1280 x 720" in tab.lit()
    assert tab.js("document.activeElement.textContent") == "1280 x 720"
    tab.page.keyboard.press("Tab")
    assert tab.js("document.activeElement.textContent") == "2K"


def test_resume_goes_on(tab):
    tab.menu().button("Resume").click()
    tab.until("!soar.ui.isOpen && !soar.paused", "the flight to go on")


def test_the_sun_moves_by_preset_and_by_slider(tab):
    tab.open("sun", "sun")
    presets = [b for b in tab.page.locator("#menu .segmented:not(.mode, .model) button").all()]
    suns = []
    for preset in range(len(presets)):
        tab.page.locator("#menu .segmented:not(.mode, .model) button").nth(preset).click()
        suns.append(tuple(tab.sun))
        assert len(tab.lit()) == 1
    assert len(set(suns)) == len(presets) > 1
    name = tab.lit()[0]
    assert f"Current: Glimpse, {name.lower()}" in tab.menu().row("sun").inner_text()

    tab.open("sun", "sun").slide("Solar zenith", 40)
    tab.slide("Solar azimuth", 200)
    assert tab.sun == [200, 50]
    assert "Zenith 40.0°" in tab.words()
    assert "Current: Glimpse, 40° zenith, sun to the S" in tab.menu().row("sun").inner_text()
    tab.settled()


def test_quality_by_tier_by_hand_and_back_to_auto(tab):
    tab.open("quality", "quality")
    for tier in ("Minimal", "Low", "Medium"):
        tab.pick(tier)
        assert tab.lit()[0] == tier
        assert tab.js("soar.qualityTier") == tier.lower()
        assert not tab.js("soar.autoTier")
    assert tab.menu().row("quality").inner_text().endswith("Medium")

    tab.open("quality", "quality").button("Advanced").click()
    tab.slide("Tone-map gamma", 1.2)
    assert tab.lit()[0] == "Custom" and tab.js("soar.qualityCustom")
    tab.pick("Low")
    assert tab.lit()[0] == "Low" and not tab.js("soar.qualityCustom")
    tab.pick("Auto")
    assert tab.js("soar.autoTier")
    tab.button("Advanced").click()
    tab.settled()


@pytest.mark.parametrize("row, state, words", [
    ("lensWater", "soar.lensWater", "Lens water"),
    ("periodic", "soar.renderer.periodic", "Periodic domain"),
])
def test_a_switch_flips_and_flips_back(tab, row, state, words):
    tab.menu()
    was = tab.js(state)
    for now in (not was, was):
        tab.row(row).click()
        tab.until(f"{state} === {str(now).lower()}", f"{words} to flip")
        assert tab.row(row).get_attribute("aria-checked") == str(now).lower()
        assert tab.row(row).inner_text().startswith(words)


def test_the_field_of_view(tab):
    tab.menu().slide("Field of view", 60)
    assert tab.js("soar.camera.fov") == 60
    assert "60°" in tab.row("fov").inner_text()


def test_the_terminal_command_is_copied_as_shown(tab):
    """And it is for the size and the settings of the panel it came from."""
    for renderer in ("Glimpse", "Behold"):
        tab.open("capture", "capture").pick(renderer)
        tab.pick("1280 x 720")
        tab.button("Render in terminal").click()
        tab.until("soar.ui.panel === 'terminal'", "the command", 60)
        tab.button("Copy the command").click()
        tab.hear("Copied to the clipboard.")
        tab.mark()
        command = tab.js("navigator.clipboard.readText()")
        assert command.startswith(renderer.lower()) and command in tab.words()
        assert "--size 1280 720" in command
        tab.button("Back").click()
        assert tab.panel == "capture"
    tab.pick("Glimpse")
    tab.pick("Window")


def test_the_mode_changes_in_flight(tab):
    tab.menu().row("mode").locator("button", has_text="basic").click()
    assert tab.rows() == ROWS["basic"]
    tab.row("mode").locator("button", has_text="research").click()
    assert tab.rows() == ROWS["research"]
    night = tab.row("mode").locator("button", has_text="cyberpunk")
    assert night.is_disabled() and "start page" in night.get_attribute("data-tip")


def test_the_controls_panel_names_keys_that_work(tab):
    words = tab.open("controls", "controls").words()
    labels = tab.page.locator("#menu .row label").all_inner_texts()
    assert "G" not in labels and "K" not in labels
    for key in ("W / S", "Space", "Scroll"):
        assert key in labels, words
