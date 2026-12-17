"""Development server for web/ with caching disabled.

Browsers heuristically cache modules served by plain http.server, so after
an edit a hard reload is needed — and a mixed old/new ES-module graph fails
with confusing missing-export errors. This serves every response with
Cache-Control: no-store, so a plain reload always gets the working tree.

--demos DIR serves DIR at /soar/demos/ in place of web/soar/demos: a demo set
of one's own (a scratch copy with a lighting in its meta.json, say) flown
without touching the site's.

Usage: python3 tools/dev_server.py [port] [--demos DIR]   (default 8765)
"""
import argparse
import http.server
import os
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
DEMOS_URL = "/soar/demos/"


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    # A folder served at DEMOS_URL in place of web/soar/demos, or None.
    demos = None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if self.demos is not None and clean.startswith(DEMOS_URL):
            # The rest of the path, made safe as the base class makes any
            # path (rooted at self.directory), then re-rooted at the demos.
            rest = super().translate_path("/" + clean[len(DEMOS_URL):])
            return os.path.join(self.demos, os.path.relpath(rest, self.directory))
        return super().translate_path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("port", nargs="?", type=int, default=8765)
    parser.add_argument("--demos", type=Path, default=None,
                        help="serve this folder at /soar/demos/")
    args = parser.parse_args()
    if args.demos is not None and not (args.demos / "index.json").is_file():
        parser.error(f"{args.demos} has no index.json: not a demo set")

    class Handler(NoCacheHandler):
        demos = None if args.demos is None else str(args.demos.resolve())

    server = http.server.ThreadingHTTPServer(
        ("", args.port),
        lambda *a, **kw: Handler(*a, directory=str(WEB), **kw))
    print(f"serving {WEB} on http://localhost:{args.port}/soar/ (no-store)")
    if Handler.demos is not None:
        print(f"  with {Handler.demos} at {DEMOS_URL}")
    server.serve_forever()


if __name__ == "__main__":
    main()
