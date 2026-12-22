"""The browser suite: soar's interface in a real Chrome on the graphics card.

    uv run --extra dev --with playwright==1.61.0 python -m pytest tests/ui

It serves this checkout's web/ itself, and the demo set in web/soar/demos or,
where SOAR_DEMOS names another folder, that one; both are only ever read. (Not
an option of pytest's: it takes a folder after an option it does not know yet
for tests to run, and then runs them out of that folder's checkout.) What it
asserts is state and words; pictures are the golden images' business.

It needs Playwright, its Chromium (once: uv run --with playwright==1.61.0
playwright install chromium) and a graphics card that Chromium can use. Where
one of them is missing the run stops and says which: nothing here is skipped
for it. The demo set needs a case with a ready-made lighting, one with that and
ice, and one without ice; tests that want one a set lacks fail and say so. The
run ends with what each demo of the set lacks, also where every test passed:
the app copes with an outdated file, and its visitors go without.

A test ends when its last line has run, and what the app does a second later is
then seen by nobody: an error it logs included. So a test of what does not
happen ("says nothing more", "stays with glimpse") first waits for
Soar.settled(), which says what it covers. Until 2026-12-18 that left out the
probe's second look, and full runs passed over an error that came right after.

The suite is left out of a plain `pytest tests/`, which says so
(tests/conftest.py).
"""

import functools
import http.server
import json
import os
import re
import threading
from pathlib import Path

import pytest

from tests.ui.soar import Soar
from tools.dev_server import NoCacheHandler

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
except ImportError:
    pytest.exit("tests/ui needs Playwright: uv run --extra dev --with playwright==1.61.0 "
                "python -m pytest tests/ui", returncode=2)

REPO = Path(__file__).resolve().parents[2]
DEMOS = Path(os.environ.get("SOAR_DEMOS", REPO / "web/soar/demos")).resolve()
WINDOW = {"width": 1600, "height": 1000}

# Chrome's own WebGPU on this platform's driver. Without the last two, on
# Linux, it answers with a software rasterizer, which is refused below.
CHROME = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan"]


# --- the demo set -------------------------------------------------------------

class Demos:
    """A demo set's index and each demo's meta.json, and the demos a test
    wants by what they are rather than by name."""

    def __init__(self, root):
        self.root = root
        index = self.root / "index.json"
        if not index.is_file():
            pytest.exit(f"tests/ui needs a demo set, and {self.root} is none (no "
                        "index.json): name one in SOAR_DEMOS", returncode=2)
        self.ids = [demo["id"] for group in json.loads(index.read_text())["groups"]
                    for demo in group["demos"]]
        self.meta = {i: json.loads((self.root / i / "meta.json").read_text())
                     for i in self.ids}
        self.bytes = {i: sum(f.stat().st_size for f in (self.root / i).iterdir())
                      for i in self.ids}

    def smallest(self, what, wanted):
        """The smallest demo whose meta.json `wanted` accepts; there must be
        one, or the test has nothing to run on."""
        found = [i for i in self.ids if wanted(self.meta[i])]
        if not found:
            pytest.fail(f"the demo set lacks a case with {what}, which this test "
                        f"flies: {self.root}")
        return min(found, key=self.bytes.get)

    small = property(lambda s: s.smallest("a field", lambda m: True))
    lit = property(lambda s: s.smallest("a ready-made lighting", lambda m: m.get("lights")))
    lit_icy = property(lambda s: s.smallest(
        "ice and a ready-made lighting", lambda m: ice_is_read(m) and m.get("lights")))
    icy = property(lambda s: s.smallest("ice", lambda m: m.get("ice")))
    iceless = property(lambda s: s.smallest("no ice", lambda m: not m.get("ice")))

    def field_file(self, i):
        """The file demo `i`'s field is in: whole, or its bricks."""
        volume = self.meta[i]["volume"]
        return volume["bricks"]["file"] if "bricks" in volume else volume["file"]

    def lacks(self):
        """What visitors of each demo go without, by its meta.json."""
        found = {}
        for i, meta in self.meta.items():
            lines = []
            if meta.get("ice") and not ice_is_read(meta):
                lines.append("its ice file is in the older format: no ice detection, and "
                             "no witness")
            if not meta.get("lights"):
                lines.append("no ready-made lighting")
            if lines:
                found[i] = "; ".join(lines)
        return found


def ice_is_read(meta):
    """Whether the demo has an ice file the app reads: the older format says
    nothing of its voxels (web/soar/scene.js iceNote)."""
    return "voxels_per_value" in (meta.get("ice") or {})


@functools.lru_cache
def _demos():
    return Demos(DEMOS)


def pytest_terminal_summary(terminalreporter):
    lacks = _demos().lacks()
    if lacks:
        terminalreporter.section("what the demo set lacks")
        terminalreporter.write_line(str(DEMOS))
        for demo, what in lacks.items():
            terminalreporter.write_line(f"  {demo}: {what}")


def pytest_generate_tests(metafunc):
    """A test that takes `each_demo` runs on every demo of the set."""
    if "each_demo" in metafunc.fixturenames:
        metafunc.parametrize("each_demo", _demos().ids)


@pytest.fixture(scope="session")
def demos():
    return _demos()


# --- the browser --------------------------------------------------------------

@pytest.fixture(scope="session")
def base(demos):
    """This checkout's web/ on a port of its own, with the demo set."""
    class Handler(NoCacheHandler):
        def log_message(self, *args):
            pass
    Handler.demos = str(demos.root)
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(REPO / "web")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(scope="session")
def chrome(base):
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chromium", headless=True, args=CHROME)
        except PlaywrightError as err:
            pytest.exit("tests/ui cannot start Playwright's Chromium (once: uv run --with "
                        "playwright==1.61.0 playwright install chromium): "
                        + err.message.splitlines()[0], returncode=2)
        page = browser.new_page()
        page.goto(f"{base}/soar/style.css")
        # A Chrome just started can answer the first requests with nothing.
        info = page.evaluate("""async () => {
          for (let i = 0; i < 6; i++) {
            const a = await navigator.gpu?.requestAdapter();
            if (a) return { fallback: a.info.isFallbackAdapter ?? false,
              name: [a.info.vendor, a.info.architecture, a.info.description].join(" ") };
            await new Promise((r) => setTimeout(r, 1000));
          }
          return null; }""")
        page.close()
        if info is None or info["fallback"] or re.search(
                "swiftshader|llvmpipe|lavapipe|softpipe", info["name"], re.I):
            browser.close()
            pytest.exit("tests/ui needs a graphics card: this Chromium offers WebGPU on "
                        f"{info['name'] if info else 'nothing'}", returncode=2)
        yield browser
        browser.close()


@pytest.fixture
def own_chrome(chrome):
    """A second Chrome, for a test that breaks the one it runs in."""
    browser = chrome.browser_type.launch(channel="chromium", headless=True, args=CHROME)
    yield browser
    browser.close()


@pytest.fixture(scope="session")
def new_tab(chrome, base):
    """Opens a tab with storage of its own (a new visitor), at a window size.
    The start page's web font is answered with nothing, so that the suite
    needs no network. In a `browser` of the test's own where it gives one."""
    def make(window=None, browser=chrome):
        context = browser.new_context(viewport=window or WINDOW, accept_downloads=True)
        context.grant_permissions(["clipboard-read", "clipboard-write"], origin=base)
        context.route(re.compile(r"^https?://(?!127\.0\.0\.1)"),
                      lambda route: route.fulfill(status=200, content_type="text/css", body=""))
        return Soar(context.new_page(), base)
    return make


def _close(soar):
    """Close a tab; a page that asks before it is left is left all the same."""
    soar.page.context.close()


@pytest.fixture
def tab(new_tab):
    """A new visitor's tab, for one test. Anything it threw or logged as an
    error, and the test did not expect, fails the test."""
    soar = new_tab()
    yield soar
    errors = soar.errors
    _close(soar)
    assert errors == [], "the page threw or logged errors"


@pytest.fixture(scope="module")
def flights(new_tab, demos):
    """The flights a module shares, each loaded once: flights(demo, mode,
    query, lights), with the demo's ready-made lighting listed `lights` times
    where that is given. `own` is the name of a flight that others do not get,
    for a test that needs a fresh one or leaves it changed. At most one is
    open, as a visitor has one, so that the card holds one field at a time."""
    held = {}

    def get(demo, mode="research", query="", lights=None, own=None):
        key = (demo, mode, query, lights, own)
        if key not in held:
            for soar in held.values():
                _close(soar)
            held.clear()
            soar = new_tab()
            if lights is not None:
                soar.relit(demo, demos.meta[demo], lights)
            held[key] = soar.fly(demo, mode, query)
        return held[key]
    yield get
    for soar in held.values():
        _close(soar)


@pytest.fixture
def shared(flights):
    """flights, with the same rule on errors as tab for each test."""
    used = []

    def get(*args, **kwargs):
        soar = flights(*args, **kwargs)
        soar.errors.clear()
        soar.mark()
        used.append(soar)
        return soar
    yield get
    for soar in used:
        assert soar.errors == [], "the page threw or logged errors"
