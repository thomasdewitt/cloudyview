"""The flight's keys and the mouse."""

import re
import time

import pytest


@pytest.fixture
def tab(shared, demos):
    return shared(demos.small).resume()


def test_the_flight_keys_fly(tab):
    tab.js("soar.camera.elevation = 0")
    tab.hold(" ", 1.5)                           # off the sea's floor
    for key, axis, sign in (("Shift", 2, -1), ("c", 2, -1), (" ", 2, 1)):
        start = tab.at
        tab.hold(key, 0.4)
        assert sign * (tab.at[axis] - start[axis]) > 0, key
    for key in "wasd":
        start = tab.at
        tab.hold(key, 0.4)
        assert tab.at[:2] != start[:2], key


def test_the_mouse_looks_the_wheel_sets_the_speed_and_escape_pauses(tab):
    tab.page.mouse.click(800, 400)
    tab.until("soar.captured", "the pointer to be taken")
    look = tab.js("[soar.camera.azimuth, soar.camera.elevation]")
    # Headless Chrome's first move under the lock carries no movement.
    tab.page.mouse.move(850, 420)
    tab.page.mouse.move(900, 440)
    tab.until(f"soar.camera.azimuth !== {look[0]}", "the view to turn")
    speed = tab.js("soar.camera.speed")
    tab.page.mouse.wheel(0, -300)
    tab.until(f"soar.camera.speed !== {speed}", "the speed to change")
    tab.press("Tab")
    tab.until("!soar.captured", "Tab to let the pointer go")
    assert not tab.js("soar.paused")
    tab.escape()
    assert tab.panel == "main"


def test_m_b_and_the_readout_cycle(tab):
    modes = []
    for _ in range(3):
        tab.press("m")
        modes.append(tab.js("soar.minimapMode"))
    assert sorted(modes) == ["corner", "full", "off"]
    tab.hear("The minimap is fullscreen. Click to travel, or press M to close it.")
    flyers = []
    for _ in range(3):
        tab.press("b")
        flyers.append(tab.js("soar.flyerLabel"))
    assert len(set(flyers)) == 3 and "off" in flyers
    for key in ("F3", "`"):
        tab.press(key)
        tab.page.locator("#stats", has_text="fps").wait_for()
        tab.press(key)
        tab.page.locator("#stats").wait_for(state="hidden")


def test_the_browsers_own_shortcuts_are_not_flight_keys(tab):
    """Ctrl+R reloads and records nothing, Ctrl+Shift+I reads no ice. Sent as
    events, so that the browser does not act on them as well."""
    state = """[soar.minimapMode, soar.flyerLabel, soar.zenOn, soar.iceModeOn,
                soar.recorder.recording, soar.ui.panel, soar.camera.keys.size]"""
    before = tab.js(state)
    for held in ("ctrlKey", "metaKey", "altKey"):
        for key in ("b", "m", "z", "i", "r", "p", "c", "w", "`"):
            tab.js("""([key, held]) => document.dispatchEvent(new KeyboardEvent(
              "keydown", { key, [held]: true, bubbles: true, cancelable: true }))""", [key, held])
            assert tab.js(state) == before, (held, key)


def test_space_after_a_click_climbs_and_presses_nothing(new_tab, demos):
    """The button last clicked keeps the focus, and Space presses the button
    that has it: a demo's on the start page, Fullscreen in flight."""
    tab = new_tab()
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()
    tab.js("window.flight = soar")
    height = tab.at[2]
    tab.hold(" ", 0.4)
    assert tab.at[2] > height
    tab.page.locator("#toolbar button", has_text="Fullscreen").click()
    tab.until("document.fullscreenElement", "fullscreen")
    tab.hold(" ", 0.4)
    time.sleep(0.3)
    assert tab.js("Boolean(document.fullscreenElement) && soar === window.flight"
                  " && document.getElementById('loading').hidden")
    tab.escape()
    for _ in range(3):
        tab.press("Tab")
        assert not tab.js("document.getElementById('landing').contains(document.activeElement)")
    assert tab.errors == []
    tab.page.context.close()


def test_f_is_fullscreen_and_back(tab):
    tab.press("f")
    tab.until("document.fullscreenElement", "fullscreen")
    tab.press("f")
    tab.until("!document.fullscreenElement", "the window back")


def test_z_flies_itself_and_gives_the_flight_back(tab):
    tab.press("z")
    tab.hear("Zen mode. Z or Esc to leave.")
    start = tab.at
    time.sleep(1.0)
    assert tab.at != start
    tab.press("z")
    assert not tab.js("soar.zenOn") and tab.panel is None
    tab.press("z")
    assert tab.js("soar.zenOn")
    tab.escape()
    assert not tab.js("soar.zenOn") and tab.panel == "main"
    assert tab.js("""!(document.querySelector("#toast.show")?.textContent ?? "")
                     .startsWith("Zen mode")"""), "zen's line is still up"


def test_p_opens_the_still_panel(tab):
    tab.press("p")
    assert tab.panel == "capture"


def test_g_and_k_are_no_keys(tab):
    tab.press("g")
    tab.press("k")
    time.sleep(0.3)
    assert tab.said() == [] and tab.panel is None and tab.drawn_by == "glimpse"


def test_research_keys_do_nothing_in_basic(tab):
    tab.menu().row("mode").locator("button", has_text="basic").click()
    tab.resume()
    try:
        tab.press("i")
        time.sleep(0.5)
        assert not tab.js("soar.iceModeOn")
        # Basic picks its renderer by itself, and may be saying so.
        assert not [line for line in tab.said() if re.search(r"\bice\b", line, re.I)]
    finally:
        tab.menu().row("mode").locator("button", has_text="research").click()
