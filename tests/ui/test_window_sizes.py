"""Three window sizes: every panel can be read and left, and a message does not
lie over a docked panel's controls."""

import pytest

SIZES = {"small laptop": (1024, 640), "desktop": (1600, 1000), "large": (2560, 1440)}
PANELS = [None, "sun", "quality", "capture", "terminal", "controls"]


@pytest.fixture(scope="module")
def flown(new_tab, demos):
    tab = new_tab()
    tab.fly(demos.lit)
    yield tab
    tab.page.context.close()


@pytest.fixture(params=SIZES)
def tab(flown, request):
    width, height = SIZES[request.param]
    flown.page.set_viewport_size({"width": width, "height": height})
    flown.until(f"innerWidth === {width} && innerHeight === {height}", "the window")
    return flown


def box(tab, selector):
    b = tab.page.locator(selector).bounding_box()
    return b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]


def in_window(tab, where):
    """The menu is in the window, and what it cannot show at once it scrolls."""
    width, height = tab.page.viewport_size["width"], tab.page.viewport_size["height"]
    x0, y0, x1, y1 = box(tab, "#menu")
    assert x0 >= 0 and y0 >= 0 and x1 <= width and y1 <= height, (where, (x0, y0, x1, y1))
    over = tab.js("""(() => { const m = document.getElementById("menu");
      return { wide: m.scrollWidth - m.clientWidth, tall: m.scrollHeight - m.clientHeight,
               scrolls: /auto|scroll/.test(getComputedStyle(m).overflowY) }; })()""")
    assert over["wide"] <= 0, (where, over)
    assert over["tall"] <= 0 or over["scrolls"], (where, over)


def apart(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


@pytest.mark.parametrize("row", PANELS)
def test_a_panel_fits(tab, row):
    tab.menu()
    if row:
        tab.open(row, row)
    in_window(tab, row or "main")
    tab.js("soar.ui.say('A message of some length, as the app says them, to see where it lies.', 5)")
    tab.until("document.getElementById('toast').classList.contains('show')", "the message")
    if tab.js("document.getElementById('menu').classList.contains('dock-bottom')"):
        tab.until("document.getElementById('toast').getAnimations().length === 0", "it to rest")
        assert apart(box(tab, "#toast"), box(tab, "#menu")), "the message lies over the panel"


def test_the_sun_screen_fits(tab):
    tab.draw_with("witness").open("sun", "witnessSun")
    in_window(tab, "the sun screen")
    assert tab.button("Compute photon density").is_visible()
    tab.button("Cancel").click()
    tab.until("soar.renderer.witnessActive", "witness back")


def test_the_start_page_fits(new_tab, request):
    for name, (width, height) in SIZES.items():
        tab = new_tab({"width": width, "height": height})
        tab.visit("research")
        tab.page.wait_for_selector("#rail button")
        x0, _, x1, _ = box(tab, "#mode-toggle")
        assert x0 >= 0 and x1 <= width, name
        assert tab.js("document.documentElement.scrollWidth <= innerWidth"), name
        tab.page.context.close()
