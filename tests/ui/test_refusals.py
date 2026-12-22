"""What the app will not do, and the sentence it says instead. Each is a way
in, or a press, that a visitor can come to."""

import time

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
    words = failure(tab)
    assert "Could not open this field." in words
    assert "notes.nc is not a netCDF file." in words
    back(tab)


@pytest.mark.parametrize("way", ["button", "Escape"])
def test_a_load_can_be_cancelled(tab, demos, way):
    """Hundreds of megabytes, on a slow line: back at the start page, and the
    next one loads."""
    name = demos.field_file(demos.small)
    tab.page.route(f"**/{demos.small}/{name}*", lambda route: None)   # never comes
    tab.visit("research", f"?demo={demos.small}")
    cancel = tab.page.locator("#loading-cancel")
    cancel.wait_for()
    cancel.click() if way == "button" else tab.page.keyboard.press("Escape")
    tab.page.wait_for_url("**/soar/")            # without the ?demo
    tab.page.wait_for_selector("#rail button")
    assert tab.page.locator("#landing").is_visible()
    tab.page.unroute_all()
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()


def test_the_graphics_card_lost_in_flight(new_tab, own_chrome, demos):
    """A driver reset, or the card taken away: the page says that, not what
    failed because of it, and the next flight starts."""
    tab = new_tab(browser=own_chrome).fly(demos.small)
    own_chrome.new_browser_cdp_session().send("Browser.crashGpuProcess")
    failure(tab)
    time.sleep(1)                                # for whatever fails after it
    words = tab.page.locator("#loading-failure").inner_text()
    assert "The graphics card stopped." in words and "Reload the page" in words
    back(tab)
    tab.page.locator("#rail button").nth(demos.ids.index(demos.small)).click()
    tab.loaded()


def test_a_card_that_does_not_answer(tab, demos):
    """It hangs, and the browser has not said so, or never will: a message
    after ten seconds, which goes if the card answers, and the way to reload."""
    tab.fly(demos.small)
    silence = """(() => { const queue = soar.device.queue, answers = [];
        const wait = queue.onSubmittedWorkDone.bind(queue);
        queue.onSubmittedWorkDone = () => new Promise((done) => answers.push(done));
        window.__answer = () => { queue.onSubmittedWorkDone = wait;
                                  for (const done of answers) done(); }; })()"""
    tab.js(silence)
    assert "The graphics card does not answer." in failure(tab)
    assert not tab.page.locator("#failure-back").is_visible()
    tab.js("window.__answer()")
    tab.until("document.getElementById('loading').hidden", "the message to go")
    before = tab.js("soar.frameIndex")
    tab.hold("w", 0.5)
    assert tab.js("soar.frameIndex") > before

    tab.js(silence)
    failure(tab)
    tab.errors.clear()                           # the message is logged as well
    tab.page.locator("#failure-reload").click()
    tab.page.wait_for_url("**/soar/")            # without the ?demo
    tab.page.wait_for_selector("#rail button")
    assert tab.page.locator("#landing").is_visible()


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
    tab.hear("Lighting model set to Glimpse (no precomputed Witness photon density "
             "field exists).", 30)
    assert tab.drawn_by == "glimpse"
    tab.press("p")
    button = tab.button("Witness", exact=True)
    assert button.is_disabled() and button.get_attribute("data-tip")


def test_witness_asked_for_on_a_case_it_cannot_draw(tab, demos):
    meta = demos.meta[demos.icy]
    older = {k: v for k, v in meta["ice"].items()      # as scene.js tells one
             if k not in ("shape_xyz", "voxels_per_value")}
    tab.described(demos.icy, {**meta, "ice": older})
    tab.fly(demos.icy, "research", "&renderer=witness")
    why = "Witness needs this demo's ice file, which is in an older format."
    assert why in tab.hear("Lighting model set to Glimpse.", 30)
    greyed = tab.lighting_screen().lighting_model("witness")
    assert greyed.is_disabled() and why in greyed.get_attribute("data-tip")
    assert tab.drawn_by == "glimpse"


def test_witness_asked_for_in_basic_points_at_no_row(tab, demos):
    tab.relit(demos.lit, demos.meta[demos.lit], 0)
    tab.fly(demos.lit, "basic", "&renderer=witness")
    tab.settled()
    time.sleep(1.0)
    assert tab.drawn_by == "glimpse"
    assert not any("Witness" in line for line in tab.said()), "nothing said of it in basic"
