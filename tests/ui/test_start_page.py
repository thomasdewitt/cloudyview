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
    assert mode(tab) == "basic mode"
    assert [c.split("\n")[0] for c in choices(tab)] == [
        "Fly less detailed clouds", "Fly more detailed clouds"]
    assert not tab.page.locator("#rail").is_visible()


def test_the_mode_picked_is_kept(tab):
    tab.visit("basic")
    for name in ("research mode", "cyberpunk mode", "basic mode", "research mode"):
        tab.page.locator("#mode-toggle button", has_text=name).click()
        assert mode(tab) == name
    tab.page.reload()
    assert mode(tab) == "research mode"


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


def test_back_to_the_start_page(tab, demos):
    tab.fly(demos.small, "basic")
    tab.page.evaluate("history.replaceState(null, '', location.pathname)")
    tab.menu().row("leave").click()
    tab.page.wait_for_selector("#viewer", state="hidden")
    assert choices(tab)
