"""Stills, a recorded flight, its video and its file."""

import json
import re
import struct
import time

import numpy as np
import pytest
from PIL import Image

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
    tab.pick(kind.capitalize())
    tab.pick("1280 x 720")
    render(tab)
    file = save(tab, "Download")
    assert re.fullmatch(r"cloudyview_soar.*\.png", file.suggested_filename)
    assert png_size(file.path()) == (1280, 720)
    tab.hear(f"Saved a 1280x720 {kind.capitalize()} picture.", 30)
    return file


def render(tab):
    """Press the panel's render button and wait for the picture on it."""
    tab.js("() => { window.__before = soar.still; }")
    tab.button("Render in browser").click()
    tab.until("soar.still !== window.__before && soar.still?.status === 'done' && !soar._capturing",
              "the picture", WORK_S)
    assert tab.panel == "capture" and tab.button("Download").is_visible()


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
    # Kept with the panel until it is saved, then let go with the menu.
    tab.resume()
    assert tab.js("soar.still === null")
    tab.mark()
    record(tab)
    assert re.search(r"[1-9]\d* samples over \d", tab.words())
    # Left by Escape it is kept, and the menu has the way back to it.
    tab.escape()
    assert tab.panel == "main"
    tab.row("track").click()
    assert tab.panel == "track"
    tab.button("Discard it").click()
    assert tab.panel == "main" and tab.row("track").count() == 0


def test_a_witness_still_from_a_glimpse_flight(shared, demos):
    """Its lighting is loaded first where witness has not been flown yet."""
    tab = shared(demos.lit, own="still").resume()
    assert tab.drawn_by == "glimpse" and not tab.js("soar.renderer.witness")
    still(tab, "witness")
    assert tab.drawn_by == "glimpse" and tab.js("soar.renderer.witness.lightingIndex") == 0
    still(tab, "witness")


def test_no_witness_still_under_another_sun(shared, demos):
    tab = shared(demos.lit, own="still").lighting_screen()
    tab.slide("Solar zenith", 60)
    tab.open("capture", "capture")
    greyed = tab.button("Witness", exact=True)
    assert greyed.is_disabled() and greyed.get_attribute("data-tip") == (
        "Photon density field not yet computed for Witness. "
        "Compute it in the Lighting model panel.")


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
    tab.pick(kind.capitalize())
    tab.pick("4K")
    tab.button("Render in browser").click()
    tab.until("parseFloat(document.querySelector('.render-bar span').style.width) > 0",
              "the still's first samples", WORK_S)
    assert tab.page.locator("#hint").is_hidden()
    assert not tab.button("Back").is_enabled() and not tab.button("Glimpse").is_enabled()
    tab.page.locator("#view").click(position={"x": 40, "y": 300})
    for key in "pik":
        tab.press(key)
    assert tab.js("soar._capture !== null && !soar.captured && soar.paused")
    assert tab.panel == "capture" and not tab.js("soar.iceModeOn")
    if how == "Cancel":
        tab.button("Cancel").click()
    else:
        tab.press("Escape")
    tab.hear("Render cancelled.", 60)
    assert tab.js("soar._capture === null && !soar._capturing && soar.still === null")
    assert tab.panel == "capture" and tab.drawn_by == flown
    assert tab.button("Render in browser").is_enabled()
    tab.resume()
    still(tab, "glimpse")
    tab.page.remove_listener("download", on_download)
    assert len(saved) == 1, "the cancelled still gave a file"


# The picture on the panel: the mean of its three colours.
SHOWN = """() => { const c = document.querySelector("#menu .render-picture");
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
  return sum / (3 * d.length / 4); }"""


def shown(tab):
    """The picture's mean level, once it is made at the camera as it is set."""
    tab.until("soar.shownImage.picture && !soar.shownImage.developing", "the picture", 30)
    return tab.js(SHOWN)


def test_the_camera_is_set_on_a_picture_made(tab):
    """The light is not rendered again for it, the flight's own camera stays as
    it is, and the file holds the picture as it is set."""
    tab.press("p")
    tab.pick("Glimpse")
    tab.pick("1280 x 720")
    render(tab)
    flight = tab.js("[soar.exposure, soar.toneMapWhitePoint, soar.contrast, soar.toneMapGamma]")
    metered = tab.js("soar.panelCamera")
    assert metered["auto"]
    made = shown(tab)
    tab.slide("Exposure", metered["exposure"] / 2)
    assert not tab.js("soar.panelCamera.auto")
    dark = shown(tab)
    assert dark < 0.9 * made
    tab.slide("Tone-map gamma", 3)
    assert shown(tab) > dark
    tab.slide("Contrast", 0.5)
    tab.slide("White point", 40)
    set_ = shown(tab)
    picture = np.asarray(Image.open(save(tab, "Download").path()).convert("RGB"))
    assert abs(picture.mean() - set_) < 0.01
    # And back: the same picture as at first.
    tab.slide("Tone-map gamma", flight[3])
    tab.slide("Contrast", flight[2])
    tab.slide("White point", flight[1])
    tab.page.locator("#menu").get_by_label("Auto exposure").click()
    assert abs(shown(tab) - made) < 0.01
    assert flight == tab.js(
        "[soar.exposure, soar.toneMapWhitePoint, soar.contrast, soar.toneMapGamma]")


def test_the_panel_over_the_whole_window(tab):
    tab.press("p")
    tab.pick("Glimpse")
    tab.pick("1280 x 720")
    render(tab)
    picture = tab.page.locator("#menu .render-picture")
    small = picture.bounding_box()
    window = tab.page.viewport_size
    ways = ((picture.click, picture.click),
            (tab.page.get_by_text("Full screen").click, lambda: tab.press("Escape")))
    for enter, leave in ways:
        enter()
        menu, large = tab.page.locator("#menu").bounding_box(), picture.bounding_box()
        assert (menu["width"], menu["height"]) == (window["width"], window["height"])
        assert large["width"] > 1.5 * small["width"]
        before = shown(tab)
        tab.slide("Exposure", 9)
        assert shown(tab) > before
        tab.page.locator("#menu").get_by_label("Auto exposure").click()
        assert tab.button("Download").is_visible() and tab.button("Back").is_visible()
        leave()
        assert picture.bounding_box() == small and tab.panel == "capture"
    picture.click()
    tab.resume()
    # And it opens again in its corner.
    tab.press("p")
    assert picture.bounding_box()["width"] == small["width"]


def test_the_panel_left_opens_again_on_no_picture(tab):
    tab.press("p")
    tab.pick("Glimpse")
    tab.pick("1280 x 720")
    flown = tab.js("soar.panelCamera")
    for leave in (tab.resume, tab.menu):
        render(tab)
        tab.slide("Exposure", 2)
        leave()
        assert tab.js("soar.still") is None
        tab.press("p") if tab.panel is None else tab.open("capture", "capture")
        assert tab.page.locator("#menu .render-picture.empty").count() == 1
        assert not tab.button("Download").is_visible()
        # Its size is as it was, and the camera the flight's again.
        assert "1280 x 720" in tab.lit()
        assert tab.js("soar.panelCamera")["auto"]
        assert tab.js("soar.panelCamera")["whitePoint"] == flown["whitePoint"]


def test_a_behold_picture_not_saved_is_asked_about(tab):
    """It takes minutes, so it is there from the pause menu, and flying on
    asks before it goes."""
    tab.press("p")
    tab.pick("Behold")
    tab.pick("1280 x 720")
    tab.page.get_by_label("Samples per pixel, as a power of 2").fill("12")
    tab.button("Render in browser").click()
    tab.until("soar.beholdRun?.picture", "the first picture", WORK_S)
    tab.button("Back").click()
    assert tab.panel == "main"
    tab.open("capture", "capture")
    assert "of 4096 samples per pixel" in tab.words()
    asked = []

    def answer(yes):
        def on(dialog):
            asked.append(dialog.message)
            dialog.accept() if yes else dialog.dismiss()
        tab.page.once("dialog", on)

    answer(False)
    tab.button("Back").click()
    tab.button("Resume").click()
    assert asked == ["The Behold picture has not been saved. Fly on without it?"]
    assert tab.panel == "main" and tab.js("soar.paused && !soar.beholdRun.gone")
    answer(True)
    tab.button("Resume").click()
    assert len(asked) == 2 and not tab.js("soar.paused") and not tab.js("soar.beholdShown")
    tab.until("!soar._capturing && soar.beholdRun === null", "the batch in flight to end")
    tab.press("p")
    assert tab.page.locator("#menu .render-picture.empty").count() == 1
    assert tab.button("Render in browser").is_enabled()


def test_behold_shows_its_picture_early_and_is_stopped_and_resumed(tab):
    tab.press("p")
    tab.pick("Behold")
    tab.pick("1280 x 720")
    box = tab.page.get_by_label("Samples per pixel, as a power of 2")
    box.fill("8")
    assert "= 256" in tab.words()
    tab.button("Render in browser").click()
    tab.until("soar.beholdRun?.picture", "the first picture", WORK_S)
    assert tab.js("soar.beholdRun.done") <= 5
    first = shown(tab)
    tab.slide("Contrast", 0.6)
    assert shown(tab) != first
    tab.button("Stop").click()
    tab.until("soar.beholdRun.status === 'stopped'", "the stop", WORK_S)
    done = tab.js("soar.beholdRun.done")
    assert 0 < done < 256 and f"Stopped at {done} of 256" in tab.words()
    assert tab.button("Render in browser").is_enabled()
    tab.button("Resume").click()
    tab.until("soar.beholdRun.status === 'done'", "the rest", WORK_S)
    assert "Done: 256 samples per pixel." in tab.words()
    save(tab, "Download")
    tab.hear("Saved a 1280x720 Behold picture, 256 samples per pixel.", 30)
    assert not tab.js("soar.beholdUnsaved")
    tab.slide("Contrast", 1)
    assert tab.js("soar.beholdUnsaved")
    tab.js("soar.imageCamera.contrast = null")
    tab.js("soar.releaseBehold()")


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
    assert tab.menu().row("track").is_visible(), "the recording went with the video"


def test_the_track_is_saved(tab):
    record(tab)
    file = save(tab, "Save the track")
    assert file.suggested_filename.endswith(".json")
    track = json.loads(file.path().read_text())
    count = int(re.search(r"\((\d+) samples\)", tab.hear("Track saved "))[1])
    assert len(track["samples"]) == count >= 2
    time.sleep(0.1)
    assert tab.panel == "main"


# Last, on a flight of their own: the module holds one open at a time.

@pytest.fixture
def coarse(shared, demos):
    """A flight under witness at Minimal, on the half grid of the depth toward
    the sun, where a still and High take the full one."""
    tab = shared(demos.lit, own="coarse").draw_with("witness")
    tab.open("quality", "quality").button("Minimal").click()
    tab.resume()
    assert tab.js("[soar.qualityTier, soar._autoTier]") == ["minimal", False]
    tab.until(HALF_GRID, "Minimal's grid", WORK_S)
    return tab


HALF_GRID = """!soar.renderer.witness.gridFilling
               && soar.renderer.witness.tauDivisor === 2"""


def test_a_still_cancelled_before_its_first_sample(coarse):
    """While witness's grid is filled for it. It ends there and then, the
    flight keeps its own grid, and the next still is the one made before it,
    as two with nothing between them are: nothing is drawn from what the fill
    had got to."""
    tab = coarse
    tab.js("soar.captureOverlays = false")      # the bird flies on in between

    tab.press("p")
    tab.pick("Witness")
    tab.pick("1280 x 720")
    assert tab.js("soar.witnessStillRays") == 4

    def whole():
        # The samples' seeds follow the flight's count of frames.
        tab.js("async () => { soar.frameIndex = 0; await soar.renderImage(); }")
        picture = np.asarray(Image.open(save(tab, "Download").path()))
        tab.until(HALF_GRID, "the flight's grid again", WORK_S)
        tab.mark()
        return picture

    before = whole()
    assert before.std() > 1, "a picture of one colour proves nothing"
    np.testing.assert_array_equal(whole(), before, "two stills of one view")
    ended = tab.js("""async () => {
        const w = soar.renderer.witness;
        const still = soar.renderImage();
        while (!w.gridFilling) await new Promise((r) => setTimeout(r, 0));
        const wanted = w.gridWanted;
        soar.cancelCapture();
        await still;
        return { wanted, grid: w.tauDivisor, capture: soar._capture };
    }""")
    assert ended == {"wanted": 1, "grid": 2, "capture": None}
    tab.hear("Render cancelled.")
    tab.until(HALF_GRID, "the fill to be left", WORK_S)
    after = whole()
    tab.js("soar.captureOverlays = true")
    np.testing.assert_array_equal(after, before, "a still after a cancelled one")


def test_a_witness_video_is_drawn_on_its_own_tiers_grid(coarse):
    """High's, from its first frame, where the flight's is Minimal's."""
    tab = coarse
    record(tab)
    tab.slide("Frame rate", 12)
    tab.pick("1280 x 720")
    tab.pick("High")
    tab.js("""() => {
        const r = soar.renderer, draw = r.drawFrame;
        window.__grids = [];
        r.drawFrame = async function (...args) {
          const drawn = await draw.apply(this, args);
          if (this._offline) window.__grids.push(this.witness.tauDivisor);
          return drawn;
        };
    }""")
    save(tab, "Render it to video")
    tab.js("delete soar.renderer.drawFrame")
    grids = tab.js("window.__grids")
    assert grids and set(grids) == {1}, f"frames on the flight's grid: {grids.count(2)}"
