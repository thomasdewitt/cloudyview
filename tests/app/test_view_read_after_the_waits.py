"""A live frame, and the exposure meter, draw the view as it stands after
their last wait on the graphics card (renderer.js drawFrame, meterLuminance).

Both can wait for render targets in the middle. A Cancel on the sun screen in
that wait puts witness back with its own sun; with the view taken before the
wait, the frame then drew witness under the sun the slider had left, which
witness refuses, and the app stopped with "Rendering stopped."
"""

import json
import shutil
import subprocess

import pytest

from tests.app.test_soar_frame_average import _JS as _RENDERER
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = _RENDERER.split("const runs = {};")[0] + """
    const { exposure } = await import("SOAR/viewer/exposure.js");
    const out = {};
    // The sun as the viewer has it, moved while the targets are waited for.
    const suns = async (draw) => {
      let sun = 5;
      const r = stubRenderer("high");
      const wait = async () => { await null; sun = 50; };
      r._targetsFor = async () => { await wait(); return targets; };
      const seen = [];
      await draw(r, () => {
        seen.push(sun);
        return { camera, frameIndex: 0, sunAzimuth: 20, sunElevation: sun };
      }, wait);
      return seen;
    };
    out.frame = await suns((r, view) => r.drawFrame(
      { of: "canvas" }, "rgba8unorm", [8, 8], view, { deltaSeconds: 1 / 60 }));
    // The meter has witness draw under the view: a witness that notes its sun
    // is enough.
    out.meter = await suns(async (r, view, wait) => {
      Object.assign(r, { _meterTex: { width: 0 }, _meterBusy: false,
                         _releaseMeterTargets() {}, _ensureSurfaceTarget: wait,
                         _rendererKind: "witness" });
      r.device = { ...device, createBuffer: () => ({}), createTexture: () => ({}) };
      globalThis.GPUBufferUsage = {}; globalThis.GPUTextureUsage = {}; globalThis.GPUMapMode = {};
      r.witness = { pipeline: () => ({}), under(v) { out.asked = v.sunElevation;
                                                          throw new Error("far enough"); } };
      await r.meterLuminance([8, 8], view).catch(() => {});
    });
    // And the live meter hands its view over to be read there.
    {
      let given;
      const v = { ...exposure, autoExposure: true, _probe: null, _aeLastMeterMs: -Infinity,
                  _viewKwargs: () => ({}),
                  renderer: { meterLuminance: async (size, view) => { given = view; return null; } } };
      v._aeTick(1e6, [8, 8]);
      out.handed = typeof given;
    }
    console.log(JSON.stringify(out));
"""


def test_the_sun_is_the_one_after_the_wait():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"frame": [50], "meter": [50], "asked": 50,
                                      "handed": "function"}
