"""A visitor's own netCDF file: the question it leaves open, the flight, and
behold's path-traced still of it. The file is the TWP-ICE subvolume in data/."""

import re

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


def test_a_behold_still_stopped_resumed_and_saved(opened):
    tab = opened
    tab.resume()
    tab.page.set_viewport_size({"width": 1600, "height": 1000})
    tab.press("p")
    tab.pick("Behold")
    tab.pick("1280 x 720")
    tab.pick("64")
    tab.button("Render in browser").click()
    tab.until("soar.beholdRun?.picture", "the first round", WORK_S)
    if tab.js("soar.beholdRun.status") == "running":
        tab.button("Stop").click()
        tab.until("soar.beholdRun.status !== 'running'", "the stop", WORK_S)
        assert "Stopped at" in tab.words()
        tab.button("Resume").click()
    tab.until("soar.beholdRun.status === 'done'", "the rest of the samples", WORK_S)
    with tab.page.expect_download(timeout=60_000) as download:
        tab.button("Save the picture").click()
    assert re.fullmatch(r"cloudyview_behold_.*\.png", download.value.suggested_filename)
    assert png_size(download.value.path()) == (1280, 720)
    tab.hear("Behold picture")
