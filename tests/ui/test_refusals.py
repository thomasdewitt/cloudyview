"""What the app will not do, and the sentence it says instead. Each is a way
in, or a press, that a visitor can come to."""

import pytest

NO_GPU = 'Object.defineProperty(Navigator.prototype, "gpu", { get: () => undefined });'


def failure(tab, seconds=60):
    """The failure panel's words."""
    tab.until("document.getElementById('loading').classList.contains('failed')"
              " && !document.getElementById('loading').hidden", "the failure panel", seconds)
    tab.expect_error("^console: ")
    return tab.page.locator("#loading-failure").inner_text()


def back(tab):
    tab.page.locator("#failure-back").click()
    assert not tab.page.locator("#loading").is_visible()
    assert tab.page.locator("#landing").is_visible()


def test_without_webgpu_the_page_says_so_and_so_does_a_press(tab):
    tab.page.add_init_script(NO_GPU)
    tab.visit("basic")
    tab.page.wait_for_selector("#capability.bad")
    assert "WebGPU" in tab.page.locator("#capability").inner_text()
    tab.page.locator("#fly-less").click()
    words = failure(tab)
    assert "Soar needs WebGPU with a working GPU adapter." in words
    back(tab)


@pytest.mark.parametrize("query, reason", [
    ("?demo=no-such-demo", r"\?demo=no-such-demo: no such demo\. The index has "),
    ("?surface=ocean", r"\?surface needs \?demo"),
    ("?demo&surface=desert", r"\?surface=desert: expected 'ocean'"),
])
def test_an_address_with_nothing_behind_it(tab, query, reason):
    tab.visit("research", query)
    tab.page.wait_for_selector("#mode-toggle button")
    tab.until("document.querySelector('#rail button')", "the list")
    tab.expect_error(reason)


def test_a_renderer_that_is_none(tab, demos):
    tab.visit("research", f"?demo={demos.small}&renderer=raster")
    assert "raster" in failure(tab)


def test_a_file_that_is_not_netcdf(tab, tmp_path):
    wrong = tmp_path / "notes.nc"
    wrong.write_text("not a cloud")
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#file-input").set_input_files(wrong)
    assert "Could not open this field." in failure(tab)
    back(tab)


def test_a_demo_whose_file_is_gone_then_one_that_is_there(tab, demos):
    """After a failed load the next one starts from nothing."""
    name = demos.field_file(demos.small)
    tab.page.route(f"**/{demos.small}/{name}*", lambda route: route.fulfill(status=404))
    tab.visit("research", f"?demo={demos.small}")
    assert "Could not open this field." in failure(tab)
    tab.errors.clear()                           # the 404 itself
    tab.page.unroute_all()
    back(tab)
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()


def test_the_list_cannot_be_had(tab):
    tab.page.route("**/demos/index.json", lambda route: route.fulfill(status=404))
    tab.visit("research")
    tab.page.wait_for_selector("#rail .rail-loading:has-text('could not be loaded')")
    tab.errors.clear()                           # the 404 itself
    assert "Opening your own file still works." in tab.page.locator("#rail").inner_text()


def test_witness_asked_for_on_a_case_with_no_light(tab, demos):
    tab.relit(demos.lit, demos.meta[demos.lit], 0)
    tab.fly(demos.lit, "research", "&renderer=witness")
    said = tab.hear("Flying glimpse:", 30)
    assert "Lighting model in the menu computes one." in said
    assert tab.drawn_by == "glimpse"
    tab.press("p")
    button = tab.button("witness", exact=True)
    assert button.is_disabled() and button.get_attribute("data-tip")


def test_witness_asked_for_on_a_case_it_cannot_draw(tab, demos):
    meta = demos.meta[demos.icy]
    older = {k: v for k, v in meta["ice"].items()      # as scene.js tells one
             if k not in ("shape_xyz", "voxels_per_value")}
    tab.described(demos.icy, {**meta, "ice": older})
    tab.fly(demos.icy, "research", "&renderer=witness")
    why = "witness needs this demo's ice file, which is in an older format."
    assert why in tab.hear("Flying glimpse: witness cannot draw this case.", 30)
    assert why in tab.menu().row("lightingModel").inner_text()
    tab.mark()
    tab.lighting_model("witness").click()
    assert why in tab.hear("Not switched to witness:")
    assert tab.drawn_by == "glimpse"


def test_witness_asked_for_in_basic_points_at_no_row(tab, demos):
    tab.relit(demos.lit, demos.meta[demos.lit], 0)
    tab.fly(demos.lit, "basic", "&renderer=witness")
    assert "in the menu" not in tab.hear("Flying glimpse:", 30)
    tab.settled()
    assert not any("Not switched" in line for line in tab.said()), "asked once is enough"
