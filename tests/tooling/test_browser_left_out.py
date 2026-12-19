"""A run that had no Chrome to hold the browser to Python with says so at its
end, and fails where the browser is required (tests/chrome.py)."""

import os
import socket
import subprocess
import sys

import pytest

from tests.conftest import REPO

# Needs no GPU before it asks for the Chrome.
ONE_FILE = "tests/renderer/test_ice_share_browser.py"


def run_without_chrome(required):
    with socket.socket() as s:      # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "CLOUDYVIEW_CDP_PORT": str(port),
           "CLOUDYVIEW_REQUIRE_BROWSER": required}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", ONE_FILE], cwd=REPO, env=env,
        capture_output=True, text=True, timeout=120)


def test_a_run_without_chrome_ends_by_saying_what_it_left_out():
    proc = run_without_chrome("0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line, = [x for x in proc.stdout.splitlines() if "did not run" in x]
    count = int(line.split()[0])
    assert count > 1 and f"{count} skipped" in proc.stdout
    assert "no Chrome on port" in line or "no node" in line
    assert "CLOUDYVIEW_REQUIRE_BROWSER=1" in line


def test_a_required_browser_that_is_missing_fails_the_run():
    proc = run_without_chrome("1")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "skipped" not in proc.stdout and "passed" not in proc.stdout
    assert "the browser was not run: " in proc.stdout


@pytest.mark.parametrize("value", ["yes", ""])
def test_a_value_that_says_neither_is_refused(value):
    proc = run_without_chrome(value)
    assert proc.returncode == 1
    assert "CLOUDYVIEW_REQUIRE_BROWSER is 0 or 1" in proc.stdout
