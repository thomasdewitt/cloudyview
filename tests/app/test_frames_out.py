"""The flight gives the card no frame while two are unfinished (viewer/loop.js).
A slow card was given one at every beat of the screen and fell ever further
behind: it showed the flight of long before, and the app's question whether it
still answers waited behind all its frames, so it was called dead."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    const K = await import("SOAR/constants.js");
    const { loop } = await import("SOAR/viewer/loop.js");
    let beat = null;
    globalThis.requestAnimationFrame = (f) => { beat = f; return 1; };
    globalThis.cancelAnimationFrame = () => {};
    const waits = [];
    const settled = () => new Promise((r) => setTimeout(r));
    // What a frame past the limit first does is move the camera: it stops there.
    let begun = 0;
    const viewer = { ...loop, stop: false, _disposed: false, _raf: null,
      _loopGeneration: 0, _framesOut: 0, _lastTime: 0, paused: false,
      camera: { move() { begun += 1; throw new Error("begun"); } },
      device: { queue: { onSubmittedWorkDone: () => new Promise(
        (yes, no) => waits.push({ yes, no })) } } };
    const drawsAt = async () => {
      const n = begun;
      beat = null;
      await viewer._frame(0).catch((e) => { if (e.message !== "begun") throw e; });
      return { draws: begun > n, asksAgain: beat !== null };
    };
    const out = { limit: K.LIVE_FRAMES_OUT_MAX };
    out.none = await drawsAt();
    viewer._countFrameOut();
    out.one = await drawsAt();
    viewer._countFrameOut();
    viewer._lastTime = 7;
    out.two = await drawsAt();
    out.clockKept = viewer._lastTime === 7;
    waits.shift().yes(); await settled();
    out.finished = await drawsAt();
    waits.shift().no(new Error("refused")); await settled();
    out.left = viewer._framesOut;
    console.log(JSON.stringify(out));
"""


def test_no_frame_is_drawn_while_two_are_out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    draws, waits = ({"draws": True, "asksAgain": False},
                    {"draws": False, "asksAgain": True})
    assert got["limit"] == 2
    assert got["none"] == got["one"] == got["finished"] == draws
    assert got["two"] == waits, "a third frame was given to a card two behind"
    assert got["clockKept"], "the wait is part of what the next frame took"
    assert got["left"] == 0, "a refused wait is over too"
