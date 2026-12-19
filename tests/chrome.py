"""The Chrome that the tests of the browser's own code drive, by its DevTools
port, through node tools under tools/: what they need to run, and what is
said when it is missing.

Those tests are what holds the browser's renderers to Python's, and they
cannot run without a Chrome started by hand (tools/tint_check.mjs gives the
command; CLOUDYVIEW_CDP_PORT names the port, default 9333). Without one they
skip, and the run ends by saying how many did and why (tests/conftest.py), so
that "passed" is not read as "compared". With CLOUDYVIEW_REQUIRE_BROWSER=1
they fail instead.
"""

import os
import shutil
import subprocess
import urllib.request

import pytest

from tests.conftest import BROWSER_NOT_RUN, REPO, soar_gpu_adapter

CDP_PORT = os.environ.get("CLOUDYVIEW_CDP_PORT", "9333")


def _not_run(why):
    """Skip, or fail where the browser is required."""
    required = os.environ.get("CLOUDYVIEW_REQUIRE_BROWSER", "0")
    if required not in ("0", "1"):
        raise ValueError(
            f"CLOUDYVIEW_REQUIRE_BROWSER is 0 or 1, not {required!r}")
    if required == "1":
        pytest.fail(BROWSER_NOT_RUN + why, pytrace=False)
    pytest.skip(BROWSER_NOT_RUN + why)


def needed(*, gpu=False):
    """Go on only with node and a Chrome that answers, and with `gpu` only
    where wgpu has a real adapter too, to make Python's side with."""
    if shutil.which("node") is None:
        _not_run("no node")
    try:
        urllib.request.urlopen(
            f"http://127.0.0.1:{CDP_PORT}/json/version", timeout=1).read()
    except OSError:
        _not_run(f"no Chrome on port {CDP_PORT} (tools/tint_check.mjs gives "
                 "the command)")
    if gpu and soar_gpu_adapter() is None:
        _not_run("no real GPU adapter for Python's side")


def run_tool(name, *args, timeout):
    """Run tools/`name` on this checkout's web/ in that Chrome, and return
    the finished process, its exit status 0. The tools exit with 2 where the
    browser itself could not run (no hardware WebGPU adapter)."""
    proc = subprocess.run(
        ["node", str(REPO / "tools" / name), "--web", str(REPO / "web"),
         "--cdp", CDP_PORT, *map(str, args)],
        capture_output=True, text=True, timeout=timeout)
    if proc.returncode == 2:
        _not_run(f"{name} could not run: "
                 + (proc.stderr or proc.stdout).strip()[-400:])
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-3000:]
    return proc
