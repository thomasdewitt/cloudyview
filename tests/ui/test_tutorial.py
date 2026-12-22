"""The tutorial from its first prompt to its last, as a new visitor does it:
by doing what each prompt asks."""

import time

import pytest


def prompt(tab):
    return tab.js("soar.tutorial.step?.text ?? null")


def follow(tab, doing, what):
    """Do what the prompt asks, and see it give way to the next one."""
    before = prompt(tab)
    doing()
    tab.until(f"(soar.tutorial.step?.text ?? null) !== {before!r}".replace("None", "null"),
              f"the prompt {before!r} to clear by {what}", 20)


@pytest.fixture
def visitor(new_tab, demos, request):
    tab = new_tab()
    tab.fly(getattr(request, "param", lambda d: d.small)(demos), "basic", tutorial=True)
    tab.until("soar.tutorial?.active", "the tutorial", 60)
    yield tab
    errors = tab.errors
    tab.page.context.close()
    assert errors == []


def press_through(tab):
    """The OK steps that are left, each with what it points at."""
    seen = []
    while tab.js("soar.tutorial.active"):
        seen.append(tab.js("soar.tutorial.step.menuKey"))
        tab.until("!document.querySelector('.tutorial-spot').hidden", "the spotlight", 10)
        follow(tab, lambda: tab.page.locator(".tutorial-ok").click(), "OK")
        assert len(seen) < 20
    return seen


def test_from_end_to_end(visitor):
    tab = visitor
    page = tab.page
    assert "Click once" in prompt(tab)
    follow(tab, lambda: page.mouse.click(800, 300), "a click")
    follow(tab, lambda: tab.hold("w", 0.3), "W")
    follow(tab, lambda: tab.hold(" ", 0.3), "Space")
    follow(tab, lambda: tab.hold("Shift", 0.3), "Shift")
    assert page.locator(".tutorial-spot-label").inner_text() == "Speed is displayed here"
    follow(tab, lambda: page.mouse.wheel(0, -200), "the wheel")
    follow(tab, lambda: tab.press("z"), "Z")
    follow(tab, tab.escape, "Escape")
    assert tab.panel == "main"

    # The menu is inert while it is being shown.
    tab.row("controls").click(force=True)
    assert tab.panel == "main" and page.locator(".tutorial-note").is_visible()
    assert press_through(tab) == ["capture", "sun", "controls", "mode"]
    assert tab.js("localStorage.getItem('soar.tutorialDone')")

    # Research mode's own, the first time it is chosen.
    tab.row("mode").locator("button", has_text="research").click()
    tab.until("soar.tutorial.active", "research mode's tutorial")
    assert press_through(tab) == ["quality", "open", "capture", "ice", "periodic", "leave"]

    page.reload()
    tab.loaded()
    time.sleep(1.0)
    assert not tab.js("soar.tutorial?.active")


def fly_through(tab):
    """The flight's prompts, up to the one for zen."""
    page = tab.page
    follow(tab, lambda: page.mouse.click(400, 200), "a click")
    follow(tab, lambda: tab.hold("w", 0.3), "W")
    follow(tab, lambda: tab.hold(" ", 0.3), "Space")
    follow(tab, lambda: tab.hold("Shift", 0.3), "Shift")
    follow(tab, lambda: page.mouse.wheel(0, -200), "the wheel")
    assert "zen" in prompt(tab)


def test_the_row_pointed_at_is_in_view_in_a_small_window(visitor):
    visitor.page.set_viewport_size({"width": 760, "height": 480})
    fly_through(visitor)
    follow(visitor, lambda: visitor.press("z"), "Z")
    follow(visitor, visitor.escape, "Escape")
    while visitor.js("soar.tutorial.active"):
        time.sleep(0.2)
        menu, spot, box = (visitor.page.locator(s).bounding_box()
                           for s in ("#menu", ".tutorial-spot", ".tutorial-box"))
        end = lambda r: r["y"] + r["height"]
        assert menu["y"] <= spot["y"] and end(spot) <= end(menu) + 6    # its ring
        assert end(menu) <= box["y"] and end(box) <= 480
        follow(visitor, lambda: visitor.page.locator(".tutorial-ok").click(), "OK")


def lit_and_not_periodic(demos):
    return demos.smallest("a lighting and no periodic domain", lambda m:
                          m.get("lights") and not m.get("periodic"))


@pytest.mark.parametrize("visitor", [lit_and_not_periodic], indirect=True, ids=["not-periodic"])
def test_zen_refused_does_not_stop_it(visitor):
    """Under a witness lighting for a field that is not periodic, zen says
    that it cannot; the prompt asked for the key."""
    visitor.until("soar.renderer.witnessActive", "witness", 60)
    assert not visitor.js("soar.renderer.periodic")
    fly_through(visitor)
    follow(visitor, lambda: visitor.press("z"), "Z")
    visitor.hear("Zen mode needs a periodic domain")
    assert "Hit Esc" in prompt(visitor) and not visitor.js("soar.zenOn")


def test_a_shortcut_is_refused_while_it_runs(visitor):
    first = prompt(visitor)
    visitor.press("p")
    assert visitor.panel is None and prompt(visitor) == first
    assert visitor.page.locator(".tutorial-note").is_visible()


def test_skip_ends_it_for_good_and_the_menu_replays_it(visitor):
    visitor.page.locator("button", has_text="Skip tutorial").click()
    assert not visitor.js("soar.tutorial.active")
    assert visitor.js("localStorage.getItem('soar.tutorialResearchDone')")
    visitor.menu().row("tutorial").click()
    visitor.until("soar.tutorial.active", "the replay")
    assert "Click once" in prompt(visitor)
