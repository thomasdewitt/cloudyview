"""Stills, a recorded flight, its video and its file."""

import json
import re
import struct
import time

import pytest

from tests.ui.soar import WORK_S


@pytest.fixture
def tab(shared, demos):
    return shared(demos.lit).draw_with("glimpse").resume()


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def save(tab, button, seconds=WORK_S):
    """Press `button` and give the file it downloads."""
    with tab.page.expect_download(timeout=seconds * 1000) as download:
        tab.button(button).click()
    return download.value


def still(tab, kind):
    tab.press("p")
    tab.pick(kind)
    tab.pick("1280 x 720")
    file = save(tab, "Save a still")
    assert re.fullmatch(r"cloudyview_soar.*\.png", file.suggested_filename)
    assert png_size(file.path()) == (1280, 720)
    tab.hear(f"Saved a 1280x720 {kind} still.", 30)


def record(tab, seconds=1.0):
    tab.press("r")
    tab.hear("Recording the flight path.")
    assert tab.js("soar.recorder.recording")
    tab.hold("w", seconds)
    tab.press("r")
    assert tab.panel == "track"


@pytest.mark.parametrize("kind", ["glimpse", "witness"])
def test_a_still_and_r_after_it(tab, kind):
    if kind == "witness":
        tab.draw_with("witness").resume()
    still(tab, kind)
    assert tab.drawn_by == kind
    # The still leaves the flight paused with no panel up; R flies on.
    tab.mark()
    record(tab)
    assert re.search(r"[1-9]\d* samples over \d", tab.words())
    tab.button("Discard it").click()
    assert tab.panel == "main"


def test_a_witness_still_from_a_glimpse_flight(tab):
    tab.draw_with("witness").draw_with("glimpse").resume()
    still(tab, "witness")
    assert tab.drawn_by == "glimpse"


@pytest.mark.parametrize("flown, kind, how", [
    ("glimpse", "glimpse", "Cancel"), ("glimpse", "witness", "Escape"),
    ("witness", "glimpse", "Escape"), ("witness", "witness", "Cancel")])
def test_a_cancelled_still_is_not_saved(tab, flown, kind, how):
    """And the flight is given back as it was. Meanwhile a click does not fly
    on, and no key opens the menu or changes what is drawn."""
    if "witness" in (flown, kind):
        tab.draw_with("witness").draw_with(flown).resume()
    saved = []

    def on_download(file):
        saved.append(file.suggested_filename)

    tab.page.on("download", on_download)
    tab.press("p")
    tab.pick(kind)
    tab.pick("4K")
    if kind == "witness":
        tab.pick("1,024")
    tab.button("Save a still").click()
    tab.until("""parseFloat(document.querySelector(
                   "#viewer-progress .bar span").style.width) > 0""",
              "the still's first samples", WORK_S)
    assert tab.page.locator("#hint").is_hidden()
    tab.page.locator("#view").click(position={"x": 40, "y": 300})
    for key in "pik":
        tab.press(key)
    assert tab.js("soar._capture !== null && !soar.captured && soar.paused")
    assert tab.panel is None and not tab.js("soar.iceModeOn")
    if how == "Cancel":
        tab.page.locator("#viewer-progress button").click()
    else:
        tab.press("Escape")
    tab.hear("Still cancelled; nothing was saved.", 60)
    assert tab.js("soar._capture === null && !soar._capturing")
    assert tab.panel is None and tab.drawn_by == flown
    assert tab.page.locator("#viewer-progress").is_hidden()
    assert tab.page.locator("#hint").is_visible()
    still(tab, "glimpse")
    tab.page.remove_listener("download", on_download)
    assert len(saved) == 1, "the cancelled still gave a file"


def test_a_recording_stops_short_of_a_track(tab):
    tab.js("""() => { for (let i = 0; i < 2; i++) document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "r", bubbles: true })); }""")
    tab.hear("Too short to be a track")
    assert tab.panel is None


def small_video(tab):
    tab.slide("Frame rate", 12)
    tab.pick("1280 x 720")
    tab.pick("Minimal")


def test_a_video_of_the_flight(tab):
    record(tab)
    small_video(tab)
    frames = int(re.search(r"which becomes (\d+) frames at 12 fps", tab.words())[1])
    file = save(tab, "Render it to video")
    assert re.fullmatch(r"cloudyview_soar.*\.(mp4|webm)", file.suggested_filename)
    assert file.path().stat().st_size > 1000
    tab.hear(f"Saved {frames} frames", 30)


def test_escape_cancels_a_video(tab):
    record(tab, 2.0)
    tab.slide("Frame rate", 120)
    tab.pick("2K")
    tab.button("Render it to video").click()
    tab.until("""/^Frame [1-9]/.test(document.getElementById("viewer-progress").innerText)""",
              "the first frame", WORK_S)
    tab.press("Escape")
    tab.hear("Video cancelled; nothing was saved.", 60)
    assert not tab.js("soar._capturing") and tab.panel is None


def test_the_track_is_saved(tab):
    record(tab)
    file = save(tab, "Save the track")
    assert file.suggested_filename.endswith(".json")
    track = json.loads(file.path().read_text())
    count = int(re.search(r"Saved (\d+) samples\.", tab.hear("Saved "))[1])
    assert len(track["samples"]) == count >= 2
    time.sleep(0.1)
    assert tab.panel == "main"
