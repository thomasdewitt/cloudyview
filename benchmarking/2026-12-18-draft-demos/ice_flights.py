"""Turn ice detection on in every demo of a set that has ice.

    SOAR_DEMOS=DIR uv run --extra dev --with playwright==1.61.0 python \
        benchmarking/2026-12-18-draft-demos/ice_flights.py --out DIR

The browser suite asks every demo whether its ice row can be pressed, and
presses it on one. This presses I on each, waits for the app to say it is on
and for its renderer to draw it, and saves the app's own still before and
after (a screenshot of the page leaves the WebGPU canvas black).
"""

import argparse
import functools
import http.server
import os
import sys
import threading
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--repo", type=Path, help="the checkout whose web/ is served",
                default=Path(__file__).resolve().parents[2])
args = ap.parse_args()
sys.path.insert(0, str(args.repo))

from playwright.sync_api import sync_playwright                # noqa: E402

from tests.ui.conftest import CHROME, Demos                    # noqa: E402
from tests.ui.soar import WORK_S, Soar                         # noqa: E402
from tools.dev_server import NoCacheHandler                    # noqa: E402

demos = Demos(Path(os.environ["SOAR_DEMOS"]).resolve())


class Handler(NoCacheHandler):
    demos = str(demos.root)

    def log_message(self, *args):
        pass


def still(tab, path):
    tab.press("p")
    if tab.button("glimpse", exact=True).count():
        tab.pick("glimpse")
    tab.pick("1280 x 720")
    with tab.page.expect_download(timeout=WORK_S * 1000) as download:
        tab.button("Save a still").click()
    download.value.save_as(path)
    tab.resume()


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
    Handler, directory=str(args.repo / "web")))
threading.Thread(target=server.serve_forever, daemon=True).start()
args.out.mkdir(parents=True, exist_ok=True)
bad = 0
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chromium", headless=True, args=CHROME)
    # A Chrome just started can answer the first requests with nothing
    # (tests/ui/conftest.py).
    page = browser.new_page()
    page.goto(f"http://127.0.0.1:{server.server_address[1]}/soar/style.css")
    while not page.evaluate("navigator.gpu.requestAdapter().then(Boolean)"):
        page.wait_for_timeout(1000)
    page.close()
    for demo in demos.ids:
        if not demos.meta[demo].get("ice"):
            print(f"{demo}: no ice", flush=True)
            continue
        tab = Soar(browser.new_context(viewport={
            "width": 960, "height": 540}).new_page(),
            f"http://127.0.0.1:{server.server_address[1]}")
        tab.page.route("**/fonts.googleapis.com/**", lambda r: r.fulfill(
            status=200, content_type="text/css", body=""))
        try:
            tab.fly(demo)
            still(tab, args.out / f"{demo}-off.png")
            tab.press("i")
            tab.hear("Ice detection on", WORK_S)
            on = tab.js("soar.iceModeOn && soar.renderer.iceMode")
            still(tab, args.out / f"{demo}-on.png")
            on = on and tab.js("soar.iceModeOn && soar.renderer.iceMode")
            print(f"{demo}: on {bool(on)}, drawn by {tab.drawn_by}, errors "
                  f"{tab.errors}", flush=True)
            bad += not on or bool(tab.errors)
        except Exception as err:
            bad += 1
            print(f"{demo}: FAILED {err}; errors {tab.errors}", flush=True)
        tab.page.context.close()
    browser.close()
server.shutdown()
print(f"{bad} demos with something wrong")
sys.exit(bool(bad))
