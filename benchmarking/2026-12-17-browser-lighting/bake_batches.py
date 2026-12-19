"""Compute a lighting in the app, in headless Chrome, and time each batch of
its photon walk.

    [VK_LOADER_DRIVERS_SELECT='radeon*'] SOAR_DEMOS=DIR \\
        uv run --extra dev --with playwright==1.61.0 python \\
        benchmarking/2026-12-17-browser-lighting/bake_batches.py \\
        --repo CHECKOUT [--photons 1000000] demo ...

Prints, per demo, the batches' times (the wait for the card included), whether
the device was lost and what the app said. `--repo` is the checkout whose web/
is served, so an older commit's can be timed beside this one's."""

import argparse
import functools
import http.server
import os
import sys
import threading
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("demos", nargs="+")
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--photons", type=int, default=1_000_000)
ap.add_argument("--wait", type=int, default=600)
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from playwright.sync_api import sync_playwright                # noqa: E402

from tests.ui.conftest import CHROME                           # noqa: E402
from tests.ui.soar import Soar                                 # noqa: E402
from tools.dev_server import NoCacheHandler                    # noqa: E402


class Handler(NoCacheHandler):
    demos = str(Path(os.environ["SOAR_DEMOS"]).resolve())

    def log_message(self, *a):
        pass


HOOK = """async (photons) => {
  const LB = await import("/soar/lightbake.js");
  const times = window.__batches = [];
  window.__end = null;
  soar.device.lost.then((i) => { window.__lost = i.message || i.reason || "lost"; });
  const bake = LB.LightBaker.prototype.bake;
  LB.LightBaker.prototype.bake = function (opts) {
    let last = performance.now();
    const onProgress = (p) => {
      const now = performance.now();
      times.push([p.round, (now - last) / 1000, p.photons]);
      last = now;
      opts.onProgress?.(p);
    };
    return bake.call(this, { ...opts, photons: photons ?? opts.photons, onProgress });
  };
  soar.openSunScreen();
  soar.computeSunLighting().then(
    () => { window.__end = soar.sunScreen?.error ?? "done"; },
    (e) => { window.__end = "threw: " + e.message; });
}"""

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
    Handler, directory=str(args.repo / "web")))
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chromium", headless=True, args=CHROME)
    page = browser.new_page()
    page.goto(base + "/soar/style.css")
    for _ in range(20):
        if page.evaluate("navigator.gpu.requestAdapter().then(Boolean)"):
            break
        page.wait_for_timeout(1000)
    print("adapter:", page.evaluate(
        "navigator.gpu.requestAdapter({powerPreference: 'high-performance'})"
        ".then(a => `${a.info.vendor} ${a.info.architecture} ${a.info.description}`)"), flush=True)
    page.close()
    for demo in args.demos:
        tab = Soar(browser.new_context(viewport={"width": 640, "height": 360}).new_page(), base)
        tab.page.route("**/fonts.googleapis.com/**", lambda r: r.fulfill(
            status=200, content_type="text/css", body=""))
        try:
            tab.fly(demo, "research")
            tab.page.evaluate(HOOK, args.photons)
            tab.until("window.__end !== null || window.__lost", "the lighting", args.wait)
            tab.page.wait_for_timeout(1500)
        except Exception as err:
            print(f"{demo}: {str(err)[:400]}")
        got = tab.js("({ batches: window.__batches, end: window.__end, lost: window.__lost ?? null,"
                     " stats: soar.lastLighting?.stats ?? null })")
        b = got["batches"] or []
        secs = [s for _, s, _ in b]
        rounds = {}
        for r, s, _ in b:
            rounds.setdefault(r, []).append(round(s, 3))
        print(f"{demo}: {len(b)} batches, longest {max(secs, default=0):.3f} s, "
              f"walk {sum(secs):.1f} s; end: {got['end']}; lost: {got['lost']}")
        for r in list(rounds)[:3] + list(rounds)[-1:]:
            print(f"   round {r}: {rounds[r][:14]}")
        if got["stats"]:
            print("   ", {k: got["stats"][k] for k in ("lanes", "dispatches", "events", "cut", "violations")})
        print("    errors:", [e[:200] for e in tab.errors][:4], flush=True)
        tab.page.context.close()
    browser.close()
server.shutdown()
