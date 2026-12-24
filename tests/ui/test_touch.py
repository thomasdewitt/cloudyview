"""Flying by touch, on a phone: a tab with a finger and no mouse. Chrome's own
touch emulation gives the page real touches (pointer events of type "touch"),
several at once where a flight needs two thumbs."""

import re
import time

import pytest

from tests.ui.soar import Soar
from tests.ui.test_tutorial import follow, press_through, prompt
from tests.ui.test_window_sizes import apart, box, in_window

UPRIGHT, SIDEWAYS = (390, 844), (844, 390)


class Phone(Soar):
    """A tab on a phone. `fingers` are the touches on the glass."""

    def __init__(self, page, base):
        super().__init__(page, base)
        self.cdp = page.context.new_cdp_session(page)
        self.fingers = {}

    def _send(self, kind, fingers=None):
        self.cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [
            {"x": x, "y": y, "id": i} for i, (x, y) in (fingers or self.fingers).items()]})

    def down(self, finger, x, y):
        self.fingers[finger] = (x, y)
        self._send("touchStart")

    def slide_to(self, finger, x, y, steps=8):
        x0, y0 = self.fingers[finger]
        for i in range(1, steps + 1):
            self.fingers[finger] = (x0 + (x - x0) * i / steps, y0 + (y - y0) * i / steps)
            self._send("touchMove")
            time.sleep(0.016)

    def up(self, finger):
        # An end names the fingers that lift; the others stay down.
        self._send("touchEnd", {finger: self.fingers.pop(finger)})

    def swipe(self, x0, y0, x1, y1):
        self.down(0, x0, y0)
        self.slide_to(0, x1, y1)
        self.up(0)

    def middle(self, selector):
        b = self.page.locator(selector).bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def hold_down(self, selector, seconds=0.3):
        self.down(0, *self.middle(selector))
        time.sleep(seconds)
        self.up(0)

    def push_stick(self, right, ahead, seconds=0.3, finger=0):
        x, y = self.middle("#touch .stick")
        self.down(finger, x, y)
        self.slide_to(finger, x + 62 * right, y - 62 * ahead, steps=3)
        time.sleep(seconds)
        self.up(finger)

    def chip(self, words):
        return self.page.locator("#toolbar button", has_text=words)

    def tap(self, where, then, what):
        """Tap a place or a button, and wait for what it does: a panel's rows go
        by the click, which Chrome makes some time after the finger has gone."""
        if isinstance(where, tuple):
            self.page.touchscreen.tap(*where)
        else:
            where.tap()
        self.until(then, what, 5)

    @property
    def look(self):
        return self.js("[soar.camera.azimuth, soar.camera.elevation]")

    def turn(self, size):
        width, height = size
        self.page.set_viewport_size({"width": width, "height": height})
        self.until(f"innerWidth === {width} && soar.canvas.clientWidth === {width}",
                   "the phone to be turned")


@pytest.fixture(scope="module")
def new_phone(chrome, base):
    """A phone of its own for each visitor. `before` is a script the page runs
    first."""
    opened = []

    def make(size=UPRIGHT, before=None):
        context = chrome.new_context(
            viewport={"width": size[0], "height": size[1]}, device_scale_factor=2,
            is_mobile=True, has_touch=True)
        context.route(re.compile(r"^https?://(?!127\.0\.0\.1)"),
                      lambda route: route.fulfill(status=200, content_type="text/css", body=""))
        if before:
            context.add_init_script(before)
        phone = Phone(context.new_page(), base)
        opened.append(phone)
        return phone
    yield make
    for phone in opened:
        phone.page.context.close()


@pytest.fixture(scope="module")
def flown(new_phone, demos):
    return new_phone().fly(demos.small)


@pytest.fixture
def phone(flown):
    """The module's flight, flying, upright, with nothing on it left over."""
    flown.turn(UPRIGHT)
    flown.js("""(() => { soar.endZen(); soar.minimapMode = "corner";
      if (soar.paused) soar.resume(); soar.camera.reset(); soar._wake("test"); })()""")
    flown.errors.clear()
    flown.mark()
    yield flown
    assert not flown.fingers and flown.js(
        "!soar.camera.keys.size && !soar.camera.stick.some(Boolean)"), "a control is still held"
    assert flown.errors == []


def test_a_drag_looks_and_leaves_the_flight_where_it_is(phone):
    (az, el), at = phone.look, phone.at
    phone.swipe(300, 400, 200, 430)
    az1, el1 = phone.look
    assert (az1 - az) % 360 == pytest.approx(360 - 25, abs=0.5)      # 100 px at 0.25 degrees
    assert el1 - el == pytest.approx(-7.5, abs=0.5)
    assert phone.at == at
    assert phone.js("[scrollX, scrollY, visualViewport.scale]") == [0, 0, 1]


def test_the_stick_flies_and_farther_out_is_faster(phone):
    def went(ahead):
        phone.js("soar.camera.reset()")
        x0, y0, z0 = phone.at
        phone.push_stick(0, ahead, 0.5)
        x1, y1, z1 = phone.at
        assert z1 == z0
        return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    half, full = went(0.5), went(1.0)
    assert 0 < 1.4 * half < full
    after = phone.at
    time.sleep(0.3)
    assert phone.at == after, "it flies on with the stick let go"


def test_two_thumbs_at_once(phone):
    """The stick held, and a finger of the other hand looking and then climbing."""
    at, (az, _) = phone.at, phone.look
    x, y = phone.middle("#touch .stick")
    phone.down(0, x, y)
    phone.slide_to(0, x, y - 60, steps=3)
    phone.down(1, 300, 400)
    phone.slide_to(1, 250, 400)
    phone.up(1)
    phone.down(1, *phone.middle('#touch [aria-label="Fly up"]'))
    time.sleep(0.3)
    phone.up(1)
    phone.up(0)
    assert phone.look[0] != az and phone.at[2] > at[2] and phone.at[:2] != at[:2]


def test_the_buttons_climb_descend_and_change_the_speed(phone):
    z = phone.at[2]
    phone.hold_down('#touch [aria-label="Fly up"]')
    top = phone.at[2]
    phone.hold_down('#touch [aria-label="Fly down"]', 0.15)
    assert z < phone.at[2] < top
    speed = phone.js("soar.camera.speed")
    phone.hold_down('#touch [aria-label="Slower"]', 0.05)
    assert phone.js("soar.camera.speed") == pytest.approx(speed / 1.25)
    phone.hold_down('#touch [aria-label="Slower"]', 0.8)
    slow = phone.js("soar.camera.speed")
    assert slow < speed / 1.25 ** 3, "held, it goes on"
    phone.until(f"document.querySelector('#touch .pace').textContent === '{slow:.0f} m/s'",
                "the speed on the pad")


def test_a_tap_on_the_picture_never_asks_for_the_mouse(phone):
    phone.js("""window.__locks = 0; document.addEventListener("pointerlockerror",
                () => window.__locks++)""")
    phone.page.touchscreen.tap(195, 420)
    time.sleep(0.5)
    assert phone.js("!soar.captured && !soar.paused && window.__locks === 0")
    assert not any("Click" in line for line in phone.said())


def test_the_menu_and_back(phone):
    phone.tap(phone.chip("Menu"), "soar.ui.panel === 'main' && soar.paused", "the menu")
    assert not phone.page.locator("#touch").is_visible()
    phone.tap(phone.page.locator("#menu .resume"), "!soar.paused && !soar.ui.isOpen",
              "the flight to go on")
    assert phone.page.locator("#touch").is_visible()


def hold_the_stick(phone):
    x, y = phone.middle("#touch .stick")
    phone.down(0, x, y)
    phone.slide_to(0, x, y - 60, steps=3)


def tap_beside(phone, selector):
    """A tap of the other hand, the stick held."""
    phone.down(1, *phone.middle(selector))
    phone.up(1)


def test_the_buttons_answer_with_the_stick_held(phone):
    """A browser makes no click of a finger beside another. The stick is let go
    of by what it opens, and flies again after."""
    hold_the_stick(phone)
    tap_beside(phone, "#toolbar button:has-text('Menu')")
    phone.until("soar.ui.panel === 'main'", "the menu", 5)
    assert phone.js("soar.camera.stick") == [0, 0]
    phone.up(0)
    phone.js("soar.resume()")

    hold_the_stick(phone)
    tap_beside(phone, "#toolbar button:has-text('Zen')")
    phone.until("soar.zenOn", "zen", 5)
    phone.up(0)
    phone.tap((60, 34), "!soar.zenOn", "the first tap to end zen")
    # Where the tap was, the menu's button is now: the tap is not that one's too.
    time.sleep(0.5)
    assert phone.panel is None and not phone.js("soar.paused")

    at = phone.at
    phone.push_stick(0, 1)
    assert phone.at[:2] != at[:2]


def test_a_finger_that_slides_off_a_button_does_not_press_it(phone):
    phone.down(0, *phone.middle("#toolbar button:has-text('Menu')"))
    phone.slide_to(0, 195, 420)
    phone.up(0)
    time.sleep(0.4)
    assert phone.panel is None


def test_zen_and_a_tap_out_of_it(phone):
    phone.tap(phone.chip("Zen"), "soar.zenOn", "zen")
    assert "Tap to leave" in phone.hear("Zen mode")
    assert not phone.page.locator("#touch").is_visible()
    at = phone.at
    time.sleep(0.4)
    assert phone.at != at
    phone.tap((195, 420), "!soar.zenOn", "zen to end")
    assert phone.page.locator("#touch").is_visible()


def test_the_map_opens_travels_and_closes_by_taps(phone):
    rect = lambda: phone.js("""(() => { const k = soar.canvas.clientWidth / soar.canvas.width;
      return soar.minimap._rect.map((v) => v * k); })()""")
    x, y, w, h = corner = rect()
    phone.tap((x + w / 2, y + h / 2), "soar.minimapMode === 'full'", "the map to open")
    assert "Tap it to travel" in phone.hear("The minimap is fullscreen")
    phone.until(f"soar.minimap._rect[2] * soar.canvas.clientWidth / soar.canvas.width > {w * 1.5}",
                "the map to be drawn large")
    at, (x, y, w, h) = phone.at, rect()
    assert (x, y, w, h) != corner
    phone.tap((x + w / 4, y + h / 4), f"soar.camera.position[0] !== {at[0]}", "the travel")
    assert phone.at[:2] != at[:2] and phone.js("soar.minimapMode") == "full"
    phone.tap((x + w / 2, y + h + 30), "soar.minimapMode === 'corner'", "the map to close")


def test_what_only_keys_did_is_in_the_controls_panel(phone):
    phone.tap(phone.chip("Menu"), "soar.ui.panel === 'main'", "the menu")
    phone.tap(phone.row("controls"), "soar.ui.panel === 'controls'", "the controls")
    assert "WASD" not in phone.words() and "Stick" in phone.words()
    phone.tap(phone.button("Minimap"), "soar.minimapMode === 'off'", "the map to go")
    assert "Off" in phone.button("Minimap").inner_text()
    flyer = phone.js("soar.flyerLabel")
    phone.tap(phone.button("Flyer"), f"soar.flyerLabel !== '{flyer}'", "another flyer")
    assert phone.panel == "controls"
    phone.tap(phone.button("Stats overlay"), "soar.ui.statsMode === 'full'", "the overlay")
    phone.tap(phone.button("Stats overlay"), "soar.ui.statsMode === 'off'", "it to go")
    phone.tap(phone.button("Record the flight"), "soar.recorder.recording && !soar.paused",
              "the recording")
    assert "Tap Stop recording" in phone.hear("Recording the flight path")
    phone.push_stick(0, 1, 0.5)
    phone.tap(phone.chip("Stop recording"), "soar.ui.panel === 'track'",
              "the recorded track's panel")
    assert phone.js("soar.flownTrack.samples.length") > 5
    assert not phone.chip("Stop recording").is_visible()


@pytest.mark.parametrize("size", [UPRIGHT, SIDEWAYS, (320, 568)], ids=["upright", "sideways", "small"])
def test_everything_is_on_the_screen_and_apart(phone, size):
    phone.turn(size)
    phone.js("soar._wake('test'); soar.ui.say('A message of some length, as the app says them, "
             "to see where it lies.', 5)")
    phone.until("document.getElementById('toast').getAnimations().length === 0", "it to rest")
    phone.until("""Math.abs(soar.minimap._size[0] / soar.minimap._size[1]
                           - innerWidth / innerHeight) < 0.02""", "the map at this size")
    x, y, w, h = phone.js("""(() => { const k = soar.canvas.clientWidth / soar.canvas.width;
      return soar.minimap._rect.map((v) => v * k); })()""")
    parts = {name: box(phone, sel) for name, sel in {
        "stick": "#touch .stick", "pad": "#touch .pad", "toolbar": "#toolbar",
        "message": "#toast"}.items()} | {"map": (x, y, x + w, y + h)}
    for name, (x0, y0, x1, y1) in parts.items():
        assert x0 >= 0 and y0 >= 0 and x1 <= size[0] and y1 <= size[1], name
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert apart(parts[a], parts[b]), (a, b)


@pytest.mark.parametrize("size", [UPRIGHT, SIDEWAYS], ids=["upright", "sideways"])
@pytest.mark.parametrize("row", [None, "sun", "quality", "capture", "controls"])
def test_a_panel_fits(phone, row, size):
    phone.turn(size)
    phone.tap(phone.chip("Menu"), "soar.ui.panel === 'main'", "the menu")
    if row:
        phone.tap(phone.row(row), f"soar.ui.panel === '{'lighting' if row == 'sun' else row}'",
                  "the panel")
    in_window(phone, row or "main")
    # Upright, a slider has the line under its words to itself.
    least = 0.75 * phone.page.locator("#menu").bounding_box()["width"] if size == UPRIGHT else 90
    for slider in phone.page.locator("#menu .row:not(.tight) > input[type=range]:visible").all():
        assert slider.bounding_box()["width"] > least


def test_a_swipe_scrolls_the_panel_and_not_the_page_under_it(phone):
    phone.turn(SIDEWAYS)
    assert phone.js("document.getElementById('landing').scrollHeight") > SIDEWAYS[1], (
        "nothing under the flight to scroll")
    phone.tap(phone.chip("Menu"), "soar.ui.panel === 'main'", "the menu")
    phone.tap(phone.row("controls"), "soar.ui.panel === 'controls'", "the controls")
    for _ in range(6):
        phone.swipe(420, 320, 420, 80)
    phone.until("(m => m.scrollTop > 0 && m.scrollTop + m.clientHeight >= m.scrollHeight - 1)"
                "(document.getElementById('menu'))", "the panel's end")
    assert phone.js("[scrollX, scrollY]") == [0, 0]


def test_a_mouse_takes_the_flight_back_and_a_finger_takes_it_again(phone):
    """A laptop with a touch screen has both."""
    phone.page.mouse.click(195, 420)
    phone.until("!soar.touch && soar.captured", "the mouse to be taken")
    assert not phone.page.locator("#touch").is_visible()
    phone.tap((195, 420), "soar.touch && !soar.captured", "touch again")
    time.sleep(0.5)
    assert phone.js("!soar.paused") and phone.page.locator("#touch").is_visible()


@pytest.mark.parametrize("size", [(1600, 1000), (1000, 430), (500, 800)])
def test_a_computer_sees_none_of_it(new_tab, demos, size):
    """With a mouse the app is as it was, in a window as low or as narrow as a
    phone too."""
    tab = new_tab({"width": size[0], "height": size[1]})
    tab.visit("research")
    tab.page.wait_for_selector("#rail button")
    columns = tab.js("getComputedStyle(document.querySelector('.frame')).gridTemplateColumns")
    assert len(columns.split()) == (1 if size[0] <= 820 else 2)
    tab.fly(demos.small)
    assert not tab.js("soar.touch") and not tab.page.locator("#touch").is_visible()
    assert tab.page.locator("#toolbar button:visible").all_inner_texts() == ["⛶ Fullscreen"]
    tab.menu().open("capture", "capture")
    assert "press R while flying" in tab.words()
    wraps = tab.page.eval_on_selector_all(
        "#menu .row:has(> input[type=range])", "(all) => all.map((r) => getComputedStyle(r).flexWrap)")
    assert wraps and set(wraps) == {"nowrap"}
    assert tab.errors == []
    tab.page.context.close()


# --- a new visitor -------------------------------------------------------------

def test_the_start_page_on_a_phone(new_phone):
    for size in (UPRIGHT, SIDEWAYS):
        phone = new_phone(size)
        phone.visit("basic")
        phone.page.wait_for_selector("#capability.good, #capability.warn")
        assert "keyboard" not in phone.page.locator("#capability").inner_text()
        phone.until("document.getElementById('fly-more').disabled", "the large field to be refused")
        assert "Too large for a phone" in phone.page.locator("#fly-more-warn").inner_text()
        assert phone.page.locator("#fly-less").is_enabled()
        assert phone.js("document.documentElement.scrollWidth <= innerWidth")
        phone.page.locator("#capability").scroll_into_view_if_needed()
        _, y0, _, y1 = box(phone, "#capability")
        assert y0 >= 0 and y1 <= size[1] + 1, "the page's foot cannot be scrolled to"
        assert phone.errors == []


def test_the_tutorial_from_end_to_end(new_phone, demos):
    phone = new_phone()
    phone.fly(demos.small, "basic", tutorial=True)
    phone.until("soar.tutorial?.active", "the tutorial", 60)
    # A button the walkthrough has not come to is refused, as its key is.
    first = prompt(phone)
    phone.tap(phone.chip("Menu"), "!document.querySelector('.tutorial-note').hidden", "'not yet'")
    assert phone.panel is None and prompt(phone) == first

    follow(phone, lambda: phone.swipe(200, 250, 250, 250), "a drag")
    follow(phone, lambda: phone.push_stick(0, 1), "the stick")
    follow(phone, lambda: phone.hold_down('#touch [aria-label="Fly up"]'), "up")
    follow(phone, lambda: phone.hold_down('#touch [aria-label="Fly down"]'), "down")
    follow(phone, lambda: phone.hold_down('#touch [aria-label="Faster"]', 0.05), "faster")
    follow(phone, lambda: phone.chip("Zen").tap(), "Zen")
    assert phone.js("soar.zenOn")
    follow(phone, lambda: phone.page.touchscreen.tap(60, 420), "a tap")
    assert not phone.js("soar.zenOn")
    follow(phone, lambda: phone.chip("Menu").tap(), "Menu")
    assert press_through(phone) == ["capture", "sun", "controls", "mode"]
    assert phone.js("localStorage.getItem('soar.tutorialDone')") and phone.errors == []


def test_an_iphone_has_no_fullscreen_and_no_pointer_lock(new_phone, demos):
    """Safari on an iPhone has neither: the button is not there, and zen flies
    in the window."""
    phone = new_phone(before="""
      delete Element.prototype.requestFullscreen;
      delete Element.prototype.requestPointerLock;
      Object.defineProperty(Document.prototype, "fullscreenEnabled", { value: undefined });""")
    phone.fly(demos.small)
    assert not phone.chip("Fullscreen").is_visible()
    phone.tap(phone.chip("Zen"), "soar.zenOn", "zen")
    at = phone.at
    time.sleep(0.4)
    assert phone.at != at
    phone.tap((195, 420), "!soar.zenOn", "zen to end")
    phone.swipe(300, 400, 200, 400)
    assert phone.js("soar.touch && !soar.paused") and phone.errors == []
