"""The flight's keys and the mouse."""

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
    tab.hear("Minimap fullscreen")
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


def test_p_opens_the_still_panel(tab):
    tab.press("p")
    assert tab.panel == "capture"


def test_k_is_the_stored_sun_shadows(tab):
    on = tab.js("soar.lightCacheOn")
    tab.press("k")
    assert tab.js("soar.lightCacheOn") != on
    tab.hear("tored sun shadows")
    tab.settled()
    tab.press("k")
    assert tab.js("soar.lightCacheOn") == on
    tab.settled()


def test_g_is_no_key(tab):
    tab.press("g")
    time.sleep(0.3)
    assert tab.said() == [] and tab.panel is None and tab.drawn_by == "glimpse"


def test_research_keys_do_nothing_in_basic(tab):
    tab.menu().row("mode").locator("button", has_text="basic").click()
    tab.resume()
    try:
        on = tab.js("soar.lightCacheOn")
        tab.press("k")
        tab.press("i")
        time.sleep(0.5)
        assert tab.js("soar.lightCacheOn") == on and not tab.js("soar.iceModeOn")
        assert tab.said() == []
    finally:
        tab.menu().row("mode").locator("button", has_text="research").click()
