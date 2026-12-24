"""A visitor's own netCDF file: the question it leaves open, the flight, and
behold's path-traced still of it. The file is the TWP-ICE subvolume in data/."""

import re
import time

import netCDF4
import pytest

from tests.conftest import DATA_DIR
from tests.ui.soar import LOAD_S, WORK_S
from tests.ui.test_captures import png_size

FILE = DATA_DIR / "TWPICE_subvolume_128x128_5km.nc"


@pytest.fixture(scope="module")
def nested_file(tmp_path_factory):
    """The subvolume at a quarter of its resolution, and its middle as it is,
    as the two groups of one file."""
    path = tmp_path_factory.mktemp("nested") / "nested.nc"
    with netCDF4.Dataset(FILE) as whole, netCDF4.Dataset(path, "w") as made:
        for name, part, every in (("outer", slice(None), 4), ("inner", slice(32, 96), 1)):
            def thinned(a, axis):
                """`part` of axis `axis`, in means of `every`."""
                a = a[(slice(None),) * axis + (part,)]
                shape = a.shape
                return a.reshape(shape[:axis] + (-1, every) + shape[axis + 1:]).mean(axis + 1)

            group = made.createGroup(name)
            for axis in "xyz":
                values = whole[axis][:]
                values = values if axis == "z" else thinned(values, 0)
                group.createDimension(axis, values.size)
                kept = group.createVariable(axis, "f8", (axis,))
                kept.units, kept[:] = "m", values
            cloud = group.createVariable("QC", "f4", ("x", "y", "z"))
            cloud.units, cloud[:] = "g/kg", thinned(thinned(whole["QC"][0], 0), 1)
    return path


def answer(tab, settle=True):
    """This file has liquid water and no ice, which it does not say: the one
    question is which variable is ice. `settle`: until its start is over, not
    only until it flies."""
    tab.until("window.soar?.ui?.panel === 'variable'", "the question", LOAD_S)
    assert "Which variable is ice?" in tab.words()
    tab.button("No ice").click()
    if settle:
        tab.loaded()
    else:
        tab.until("document.getElementById('loading').hidden && !soar.paused",
                  "the field to fly", LOAD_S)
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


def test_a_file_dropped_while_the_light_is_in_the_making(opened):
    """A field's better light is made behind its first frames. Another file dropped
    meanwhile waits for the job that is about to be sent, and the page goes on.
    That job waits for the word that its memory was had, which is made slow here,
    so that the drop always comes before it."""
    opened.js("""(() => {
      const prompt = GPUDevice.prototype.popErrorScope;
      GPUDevice.prototype.popErrorScope = async function () {
        const said = await prompt.call(this);
        await new Promise((go) => setTimeout(go, 100));
        return said;
      };
      window.__prompt = () => { GPUDevice.prototype.popErrorScope = prompt; };
    })()""")
    try:
        for field in range(3):
            if field:                            # the one open has it already
                opened.until("soar.renderer.quick.gridFilling",
                             "the better light to be begun", WORK_S)
            assert drop(opened, FILE)
            answer(opened, settle=field == 2)
    finally:
        opened.js("window.__prompt()")
    assert opened.errors == []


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


def open_nested(new_tab, nested_file):
    """The nested file flown, both its fields asked for."""
    tab = new_tab()
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#file-input").set_input_files(nested_file)
    tab.until("window.soar?.ui?.panel === 'groups'", "the question of the groups", LOAD_S)
    tab.page.locator("#menu button", has_text="outer").filter(has_text="inner").click()
    tab.until("window.soar?.ui?.panel === 'variable'", "the question", LOAD_S)
    tab.button("No ice").click()
    tab.loaded()
    return tab


def test_a_field_with_a_finer_one_in_it(new_tab, nested_file):
    """Both are asked for, and drawn by glimpse, by witness once it has lit them,
    and by behold. The finer one can be taken away under any of the three, and
    the flight goes on in glimpse's light of what is left."""
    tab = open_nested(new_tab, nested_file)
    assert tab.js("soar.scene.nested && soar.renderer.screen.field.nested")
    assert tab.js("soar.witnessUnavailable") is None
    assert "4× finer" in tab.menu().row("open").inner_text()

    picture = """async () => {
      await soar.renderImage();
      const { data } = soar.still.picture;
      return data.reduce((sum, v) => sum + v, 0) / data.length;
    }"""
    both = tab.js(picture)
    tab.open("capture", "capture").button("Render in terminal").click()
    tab.until("soar.ui.panel === 'terminal'", "the command", 60)
    assert "--nest-group" in tab.words() and "inner" in tab.words()

    def traced():
        """The mean of behold's picture of the view, and its terminal command."""
        tab.open("capture", "capture").pick("Behold")
        tab.page.get_by_label("Samples per pixel, as a power of 2").fill("4")
        tab.button("Render in browser").click()
        tab.until("soar.beholdRun?.status === 'done'", "behold's picture", WORK_S)
        mean = tab.js("""(() => { const { data } = soar.beholdRun.picture;
                         return data.reduce((sum, v) => sum + v, 0) / data.length; })()""")
        tab.button("Render in terminal").click()
        tab.until("soar.ui.panel === 'terminal'", "the command")
        return mean, tab.words()

    both_traced, command = traced()
    assert command.count("behold") == 1 and "--group outer" in command.replace("/", "")
    assert "--nest-group" in command and "inner" in command

    tab.lighting_screen().pick("1 M")
    tab.button("Compute photon density and render using Witness", exact=True).click()
    tab.until("soar.renderer.witnessActive && soar.ui.panel === 'lighting'",
              "witness to draw", WORK_S)
    assert tab.js("soar.renderer.witness.field.nested && soar.scene.computedLights.length") == 1

    tab.menu().row("removeNest").click()
    tab.until("!soar.scene.nested && !soar.renderer.screen.field.nested"
              " && !soar.renderer.witness", "the finer field to go", WORK_S)
    tab.settled()
    assert tab.drawn_by == "glimpse" and tab.js("soar.scene.computedLights.length") == 0
    tab.open("capture", "capture").pick("Glimpse")
    assert abs(tab.js(picture) - both) > 0.01
    outer_traced, command = traced()
    assert abs(outer_traced - both_traced) > 0.01 and "--nest-group" not in command
    errors = tab.errors
    tab.page.context.close()
    assert errors == []


@pytest.mark.parametrize("flown_on", [False, True], ids=["kept", "let go"])
def test_the_finer_field_goes_under_a_behold_run(new_tab, nested_file, flown_on):
    """The run ends. Its picture, of the field with the finer one, stays until
    the flight goes on, and is not carried on with; one already let go of is
    not seen again."""
    tab = open_nested(new_tab, nested_file)
    tab.press("p")
    tab.pick("Behold")
    tab.page.get_by_label("Samples per pixel, as a power of 2").fill("12")
    tab.button("Render in browser").click()
    tab.until("soar.beholdRun?.picture", "the first picture", WORK_S)

    def fly_on():
        tab.page.once("dialog", lambda dialog: dialog.accept())
        tab.button("Back").click()
        tab.button("Resume").click()
        assert not tab.js("soar.paused")

    if flown_on:
        fly_on()
    else:
        tab.button("Back").click()
    assert tab.js("soar.beholdShown === null") == flown_on
    tab.menu().row("removeNest").click()
    tab.hear("Nested field removed.", WORK_S)
    assert tab.js("!soar.scene.nested && !soar._capturing && !soar._beholdTracerFor")
    tab.open("capture", "capture")
    if not flown_on:
        assert tab.js("soar.beholdShown.status") == "stopped"
        assert tab.page.locator("#menu .render-picture.empty").count() == 0
        done = tab.js("soar.beholdRun.done")
        tab.button("Resume").click()
        tab.hear("This picture is of the field with its nest")
        assert tab.js("soar.beholdRun.done") == done and not tab.js("soar._capturing")
        fly_on()
        tab.until("soar.beholdRun === null", "the run to go")
        tab.press("p")
    assert tab.js("soar.beholdRun") is None
    assert tab.page.locator("#menu .render-picture.empty").count() == 1
    assert tab.button("Render in browser").is_enabled()
    errors = tab.errors
    tab.page.context.close()
    assert errors == []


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
