"""The start page: its three modes, its ways in, and the way back to it."""

import re

import pytest


def mode(tab):
    return tab.page.locator('#mode-toggle [aria-checked="true"]').text_content()


def choices(tab):
    return tab.page.locator(".hero .own:visible").all_inner_texts()


def test_a_new_visitor_gets_basic_mode(tab, base):
    tab.page.goto(f"{base}/soar/")
    tab.page.wait_for_selector("#fly-less:visible")
    assert mode(tab) == "Basic mode"
    assert [c.split("\n")[0] for c in choices(tab)] == [
        "Fly less detailed clouds", "Fly more detailed clouds"]
    assert not tab.page.locator("#rail").is_visible()


def test_the_mode_picked_is_kept(tab):
    tab.visit("basic")
    for name in ("Research mode", "Cyberpunk mode", "Basic mode", "Research mode"):
        tab.page.locator("#mode-toggle button", has_text=name).click()
        assert mode(tab) == name
    tab.page.reload()
    assert mode(tab) == "Research mode"


def test_research_mode_lists_every_demo(tab, demos):
    tab.visit("research")
    tab.page.wait_for_selector("#rail button")
    assert tab.page.locator("#rail button").count() == len(demos.ids)
    assert "Render your own 3D cloud volume" in choices(tab)


def test_the_page_says_what_it_will_draw_with(tab):
    tab.visit("basic")
    # "warn" where the adapter's textures are the least WebGPU promises.
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    assert re.match(r"WebGPU is available on .+ Fields up to [\d,]+",
                    tab.page.locator("#capability").inner_text().replace("\n", " "))


def test_no_adapter_at_first_is_asked_for_again(tab):
    """A browser just started, or whose GPU process starts anew, has none for
    the first request; the page took that for the machine's last word."""
    tab.page.add_init_script("""{
      const ask = GPU.prototype.requestAdapter;
      window.__asked = 0;
      GPU.prototype.requestAdapter = function (...of) {
        return ++window.__asked < 3 ? Promise.resolve(null) : ask.apply(this, of); };
    }""")
    tab.visit("basic")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    assert tab.js("window.__asked") >= 3


def test_a_demo_on_the_list_flies(tab, demos):
    tab.visit("research")
    tab.page.wait_for_selector("#rail button")
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()
    assert tab.js("soar.scene.demoMeta.id") == demos.small


@pytest.mark.parametrize("name, ground", [("basic", "ocean"), ("cyberpunk", "city")])
def test_the_button_flies_the_less_detailed_clouds(tab, name, ground):
    tab.visit(name)
    tab.page.locator("#fly-less:enabled").click()
    tab.loaded()
    assert tab.js("soar.ui.mode") == name
    assert tab.js("Boolean(soar.scene.city)") == (ground == "city")
    tab.open("capture", "capture")
    assert tab.button("Behold").is_disabled() == (ground == "city")


def test_back_to_the_start_page(tab, demos):
    tab.fly(demos.small, "basic")
    tab.menu().row("leave").click()
    tab.page.wait_for_url("**/soar/")            # without the ?demo that flew it
    tab.page.wait_for_selector("#viewer", state="hidden")
    assert choices(tab)
