"""A loop stopped for a change of field is not one asleep (viewer/loop.js).
Between two fields there is no renderer, and the loader's questions go up
meanwhile, which wake the loop: a view that had finished and slept ran a
frame there, and threw."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    const { loop } = await import("SOAR/viewer/loop.js");
    let asked = 0;
    globalThis.requestAnimationFrame = () => ++asked;
    globalThis.cancelAnimationFrame = () => {};
    const viewer = { ...loop, stop: false, _disposed: false, _raf: null,
                     _loopGeneration: 0, _sleeping: true };
    const frames = (act) => { const n = asked; act(); return asked - n; };
    const out = {};
    out.asleep = frames(() => viewer._wake("key"));
    viewer._sleeping = true;
    viewer._stopLoop();
    out.stopped = frames(() => viewer._wake("hold mode"));
    out.started = frames(() => viewer._startLoop());
    console.log(JSON.stringify(out));
"""


def test_only_start_loop_starts_a_stopped_loop():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"asleep": 1, "stopped": 0, "started": 1}
