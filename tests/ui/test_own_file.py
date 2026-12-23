"""A visitor's own netCDF file: the question it leaves open, the flight, and
behold's path-traced still of it. The file is the TWP-ICE subvolume in data/."""

import re
import time

import pytest

from tests.conftest import DATA_DIR
from tests.ui.soar import LOAD_S, WORK_S
from tests.ui.test_captures import png_size

FILE = DATA_DIR / "TWPICE_subvolume_128x128_5km.nc"


def answer(tab):
    """This file has liquid water and no ice, which it does not say: the one
    question is which variable is ice."""
    tab.until("window.soar?.ui?.panel === 'variable'", "the question", LOAD_S)
    assert "Which variable is ice?" in tab.words()
    tab.button("No ice").click()
    tab.loaded()
    assert tab.js("soar.scene.sourceName") == FILE.name


@pytest.fixture(scope="module")
def opened(new_tab):
    assert FILE.is_file(), f"{FILE} is not there"
    tab = new_tab()
    # The browser's own file window cannot be driven, so the menu's row takes
    # the way of the browsers without it, a file input.
    tab.page.add_init_script("delete window.showOpenFilePicker")
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#file-input").set_input_files(FILE)
    answer(tab)
    yield tab
    errors = tab.errors
    tab.page.context.close()
    assert errors == []


def test_back_from_the_question_is_the_start_page(tab):
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#file-input").set_input_files(FILE)
    tab.until("window.soar?.ui?.panel === 'variable'", "the question", LOAD_S)
    tab.button("Back").click()
    tab.until("document.getElementById('viewer').hidden", "the start page")


def test_it_flies_and_its_command_names_it(opened):
    opened.open("capture", "capture").button("Render in terminal").click()
    opened.until("soar.ui.panel === 'terminal'", "the command", 60)
    assert re.search(rf"glimpse \S*{re.escape(FILE.name)}", opened.words())


def test_another_file_from_the_menu(opened):
    """Opened from a finished picture, whose loop sleeps: nothing may wake it
    while there is no field to draw."""
    opened.menu()
    with opened.page.expect_file_chooser() as chooser:
        opened.row("open").click()
    opened.js("window.__old = soar.scene")
    opened.until("soar._sleeping", "the picture to be finished", WORK_S)
    chooser.value.set_files(FILE)
    answer(opened)
    assert opened.js("soar.scene !== window.__old")


def drop(tab, path):
    """Drop `path` on the flight, as a file manager would. True where the page
    takes it: a drop left to the browser opens the file in the page's place."""
    tab.js("""document.body.append(Object.assign(document.createElement("input"),
                                              { type: "file", id: "dropped" }))""")
    tab.page.locator("#dropped").set_input_files(path)
    return tab.js("""() => {
      const held = new DataTransfer(), input = document.getElementById("dropped");
      held.items.add(input.files[0]);
      input.remove();
      return ["dragover", "drop"].map((type) => {
        const e = new DragEvent(type, { dataTransfer: held, bubbles: true, cancelable: true });
        soar.canvas.dispatchEvent(e);
        return e.defaultPrevented;
      });
    }""") == [True, True]


def test_a_file_dropped_on_the_flight(opened):
    opened.js("window.__old = soar.scene")
    if opened.panel:
        opened.js("soar.resume({ capture: false })")
    assert drop(opened, FILE)
    answer(opened)
    assert opened.js("soar.scene !== window.__old")


def test_a_wrong_file_dropped_on_the_flight(opened, tmp_path):
    """Said, and the flight goes on."""
    wrong = tmp_path / "notes.nc"
    wrong.write_text("not a cloud")
    opened.js("window.__old = soar.scene")
    if opened.panel:
        opened.js("soar.resume({ capture: false })")
    assert drop(opened, wrong)
    opened.hear("notes.nc is not a netCDF file.")
    assert opened.js("soar.scene === window.__old && !soar.paused")


def test_a_file_dropped_where_none_is_opened(tab, demos):
    """In the basic flight, which has no row for it: said, and it flies on."""
    tab.fly(demos.small, "basic")
    tab.js("window.__old = soar.scene")
    assert drop(tab, FILE)
    tab.hear("Research mode opens files.")
    assert tab.js("soar.scene === window.__old && !soar.paused")


def leaving_asks(tab):
    """The picture is not saved yet: every way out asks first, and staying
    finds it still there."""
    asked = []
    def stay(dialog):
        asked.append(dialog.type)
        dialog.dismiss()
    tab.page.on("dialog", stay)
    for way, kind in (("open", "confirm"), ("leave", "beforeunload")):
        tab.menu().row(way).click()
        end = time.monotonic() + 10
        while kind not in asked and time.monotonic() < end:
            tab.page.wait_for_timeout(50)
        assert asked[-1:] == [kind], way
    assert drop(tab, FILE) and asked[-1] == "confirm" and len(asked) == 3
    tab.page.remove_listener("dialog", stay)
    assert tab.js("Boolean(soar.beholdRun.picture) && !soar._disposed")
    tab.open("capture", "capture")


def test_a_behold_still_stopped_resumed_and_saved(opened):
    tab = opened
    tab.resume()
    tab.page.set_viewport_size({"width": 1600, "height": 1000})
    tab.press("p")
    tab.pick("Behold")
    tab.pick("1280 x 720")
    tab.page.get_by_label("Samples per pixel, as a power of 2").fill("6")
    tab.button("Render in browser").click()
    tab.until("soar.beholdRun?.picture", "the first round", WORK_S)
    if tab.js("soar.beholdRun.status") == "running":
        tab.button("Stop").click()
        tab.until("soar.beholdRun.status !== 'running'", "the stop", WORK_S)
        assert "Stopped at" in tab.words()
        tab.button("Resume").click()
    tab.until("soar.beholdRun.status === 'done'", "the rest of the samples", WORK_S)
    leaving_asks(tab)
    with tab.page.expect_download(timeout=60_000) as download:
        tab.button("Download").click()
    assert re.fullmatch(r"cloudyview_behold_.*\.png", download.value.suggested_filename)
    assert png_size(download.value.path()) == (1280, 720)
    tab.hear("Behold picture")
