"""R after a still (viewer/capturing.js toggleTrackRecording). A still
leaves the flight paused with no panel up, where the keys reach the flight
but nothing moves: a recording started there showed its mark, recorded
nothing, and ended in "Too short to be a track". R now flies on first."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    const { capturing } = await import("SOAR/viewer/capturing.js");
    const { input } = await import("SOAR/viewer/input.js");
    const { TrackRecorder } = await import("SOAR/track.js");
    const out = {};
    for (const [name, paused, capturingNow] of [["afterStill", true, false],
                                                ["flying", false, false],
                                                ["duringStill", true, true]]) {
      const said = [];
      let asked = 0;
      const viewer = {
        recorder: new TrackRecorder(), paused, _capturing: capturingNow,
        minimapMode: "corner", renderer: { water: { reset() {} } },
        camera: { keys: new Set() }, captured: false,
        canvas: { requestPointerLock: () => { asked += 1; } },
        ui: { isOpen: false, close() {}, say: (m) => said.push(m) },
        _syncChrome() {}, _wake() {}, resume: input.resume, _flyOn: input._flyOn,
        _mayDropPicture: () => true, leaveImage() {},
        _requestCapture: input._requestCapture,
        toggleTrackRecording: capturing.toggleTrackRecording,
        _onKeyDown: input._onKeyDown,
      };
      viewer._onKeyDown({ key: "r", preventDefault() {} });
      out[name] = { paused: viewer.paused, recording: viewer.recorder.recording,
                    asked, said };
    }
    console.log(JSON.stringify(out));
"""


def test_r_flies_on_before_it_records():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    after = out["afterStill"]
    assert after["paused"] is False and after["recording"] is True
    assert after["asked"] == 1, "flying on takes the mouse, as Resume does"
    assert after["said"][-1].startswith("Recording the flight path.")
    flying = out["flying"]
    assert flying["recording"] is True and flying["asked"] == 0
    # The still has the renderer: R waits for it to end.
    during = out["duringStill"]
    assert during == {"paused": True, "recording": False, "asked": 0, "said": []}
