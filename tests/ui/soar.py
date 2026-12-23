"""Soar in a tab, driven as a visitor drives it: real clicks, real keys, and
the app's own state and words read back (window.soar, #menu, #toast)."""

import json
import re
import time

# The menu's rows by mode (panels/modes.js MODES), in the order they are drawn.
ROWS = {
    "research": ["mode", "sun", "quality", "ice", "lensWater",
                 "periodic", "open", "capture", "controls", "tutorial", "fov", "leave"],
    "basic": ["mode", "sun", "lensWater", "capture", "controls", "tutorial", "leave"],
}
ROWS["cyberpunk"] = ROWS["basic"]

# Seconds. A big demo is a gigabyte of textures to fill.
LOAD_S = 240
WORK_S = 180

# Every line #toast is given, as it is given, in window.__said: one said
# twice is there twice.
_LISTEN = """
(() => {
  window.__said = [];
  new MutationObserver((records) => {
    const toast = document.getElementById("toast");
    if (toast?.classList.contains("show") && records.some((r) => r.target === toast)) {
      window.__said.push(toast.textContent);
    }
  }).observe(document, { subtree: true, childList: true });
})();
"""


class Soar:
    """One tab. `errors` is what the page threw, logged as an error or could
    not fetch; a test that provokes one takes it with expect_error."""

    def __init__(self, page, base):
        self.page = page
        self.base = base
        self.errors = []
        page.on("pageerror", lambda err: self.errors.append(f"threw: {err.stack or err}"))
        page.on("console", lambda m: m.type == "error" and
                self.errors.append(f"console: {m.text}"))
        page.on("response", lambda r: r.status >= 400 and
                self.errors.append(f"HTTP {r.status}: {r.url}"))
        page.add_init_script(_LISTEN)

    # --- getting there -------------------------------------------------------

    def relit(self, demo, meta, lights):
        """Have `demo` answer with its ready-made lighting listed `lights`
        times: none, or more than the one a case has."""
        self.described(demo, {**meta, "lights": meta["lights"][:1] * lights})

    def described(self, demo, meta):
        """Have `demo` answer with `meta` for its meta.json."""
        self.page.route(f"**/{demo}/meta.json", lambda route: route.fulfill(json=meta))

    def visit(self, mode, query="", tutorial=False):
        """The start page in `mode`, as a visitor who has (or has not) seen
        the tutorial. The mode is put there before the first load only, so
        that one picked on the page stays picked."""
        done = "" if tutorial else (
            'localStorage.setItem("soar.tutorialDone", "1");'
            'localStorage.setItem("soar.tutorialResearchDone", "1");')
        self.page.add_init_script(
            'if (localStorage.getItem("soar.mode") === null) {'
            f'localStorage.setItem("soar.mode", {json.dumps(mode)}); {done} }}')
        self.page.goto(f"{self.base}/soar/{query}")

    def fly(self, demo, mode="research", query="", tutorial=False):
        """A flight of `demo`, loaded, with nothing left to settle."""
        self.visit(mode, f"?demo={demo}{query}", tutorial)
        self.loaded()
        return self

    def loaded(self):
        """Flying, and the start settled: pipelines, shadows, the quality."""
        self.until("""document.getElementById("loading").hidden
                      && window.soar?.scene && soar.renderer && !soar.paused""",
                   "the field to load", LOAD_S)
        self.settled()

    def settled(self):
        """Wait until the app has finished what a load, or a change of renderer
        or sun, starts by itself: the speed probe has given its last word (a
        low first one is looked at again a second later, and `_probe` is null
        in between), the light is the view's own, and no pipeline is compiling.

        Not waited for: what that last word starts in its turn. Where the page
        picks witness then, its lighting loads and it is probed anew; wait for
        `drawn_by` and call this again. Nor witness's grid, nor lines still to
        be said (`hear`)."""
        self.until("""!soar._probe && soar._confirmTimer === null
                      && soar.renderer.litFor(soar._viewKwargs())
                      && !soar.renderer.compiling""",
                   "the flight to settle", LOAD_S)

    # --- asking --------------------------------------------------------------

    def js(self, expression, arg=None):
        return self.page.evaluate(expression, arg)

    def until(self, condition, what, seconds=15):
        """Wait for a JavaScript condition; what the app was saying is in the
        failure."""
        end = time.monotonic() + seconds
        while not self.js(f"Boolean({condition})"):
            assert time.monotonic() < end, (
                f"waited {seconds} s for {what}. Said: {self.said()[-5:]}; "
                f"loading: {self.js('document.getElementById(`loading`).innerText')!r}; "
                f"errors: {self.errors}")
            time.sleep(0.05)

    @property
    def panel(self):
        return self.js("soar.ui.panel")

    @property
    def drawn_by(self):
        return self.js("soar.renderer.rendererKind")

    @property
    def sun(self):
        return self.js("[soar.sunAzimuth, soar.sunElevation]")

    @property
    def at(self):
        return self.js("[...soar.camera.position]")

    def said(self):
        return self.js("window.__said")

    def mark(self):
        """Forget what was said: the next hear is about what comes now."""
        self.js("window.__said.length = 0")

    def hear(self, text, seconds=15):
        """Wait for a line holding `text`, and return it."""
        self.until(f"window.__said.some((line) => line.includes({json.dumps(text)}))",
                   f"the line {text!r}", seconds)
        return next(line for line in self.said() if text in line)

    def expect_error(self, pattern):
        """Take one error the test meant to cause."""
        found = next((e for e in self.errors if re.search(pattern, e)), None)
        assert found, f"no error like {pattern!r}: {self.errors}"
        self.errors = [e for e in self.errors if not re.search(pattern, e)]
        return found

    # --- doing ---------------------------------------------------------------

    def ice_on(self):
        """Ice detection, by its key: what the app says when it is on."""
        self.press("i")
        self.until("""soar.iceModeOn || window.__said.some((line) =>
                        line.includes("could not be read"))""",
                   "the ice fraction to be read", WORK_S)
        assert self.js("soar.iceModeOn && soar.renderer.iceMode"), self.said()[-3:]
        return self.hear("Ice detection on: liquid is red, ice is cyan")

    def press(self, key):
        self.page.keyboard.press(key)

    def hold(self, key, seconds):
        self.page.keyboard.down(key)
        time.sleep(seconds)
        self.page.keyboard.up(key)

    def escape(self):
        # The app takes one Escape in 350 ms, and none for 400 ms after the
        # pointer is let go (viewer/input.js).
        time.sleep(0.45)
        self.press("Escape")

    def menu(self):
        """The pause menu, from wherever the flight is."""
        for _ in range(4):
            if self.panel == "main":
                return self
            self.escape()
        raise AssertionError(f"Escape does not lead to the menu: {self.panel}")

    def resume(self):
        """Back to the flight by the key, which leaves the mouse free, with
        what was said on the way forgotten."""
        self.menu()
        self.escape()
        self.until("!soar.ui.isOpen && !soar.paused", "the flight to go on")
        self.mark()
        return self

    def rows(self):
        return self.page.eval_on_selector_all(
            "#menu [data-menu-key]", "(rows) => rows.map((r) => r.dataset.menuKey)")

    def row(self, key):
        return self.page.locator(f'#menu [data-menu-key="{key}"]')

    def button(self, name, exact=False):
        """A button of the open panel by the start of its words (a row's note
        follows its name)."""
        words = re.escape(name)
        return self.page.locator("#menu button:visible").filter(
            has_text=re.compile(f"^{words}$" if exact else f"^{words}")).first

    def pick(self, name):
        """A choice in a row of choices: the button that says exactly `name`."""
        self.button(name, exact=True).click()

    def lit(self, within="#menu"):
        """The choices that are on, in the open panel or a part of it."""
        return self.page.eval_on_selector_all(
            f"{within} .segmented:not(.mode) button.on",
            "(all) => all.map((b) => b.textContent)")

    def open(self, key, panel):
        """A row of the pause menu that opens `panel`."""
        self.menu().row(key).click()
        self.until(f"soar.ui.panel === {json.dumps(panel)}", f"the {panel} panel", 60)
        return self

    def slide(self, label, value):
        """Drag the slider whose row says `label` to `value`."""
        slider = self.page.locator("#menu .row").filter(has_text=label).locator(
            "input[type=range]").first
        slider.evaluate("""(input, v) => { input.value = v;
                           input.dispatchEvent(new Event("input", { bubbles: true })); }""",
                        value)

    def words(self):
        """The open panel's text."""
        return self.page.locator("#menu").inner_text()

    def lighting_screen(self):
        """The lighting screen, from the pause menu's row."""
        return self.open("sun", "lighting")

    def precomputed_sun(self):
        """The lighting screen's first sun there is a lighting of."""
        return self.page.locator("#menu .sun-ready button").first

    def take(self, kind):
        """On the lighting screen, have `kind` draw, witness under the first
        precomputed sun, and wait until the screen is over it."""
        (self.precomputed_sun() if kind == "witness"
         else self.button("Render using Glimpse")).click()
        self.until(f"""soar.renderer.rendererKind === {json.dumps(kind)}
                       && soar.ui.panel === "lighting" && !soar.sunScreen?.preview""",
                   f"{kind} to draw", WORK_S)
        return self

    def draw_with(self, kind):
        """`kind` drawing, by the lighting screen, and back in the menu."""
        if self.drawn_by != kind:
            self.lighting_screen().take(kind)
        self.menu().settled()
        return self
