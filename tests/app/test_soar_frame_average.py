"""A frame is one march, one submission and one blit, and a held view's frames
are averaged in place, on a stand-in device.

Renderer is driven through a stub device: the frame's arithmetic and encode
order are pure, and everything they touch (queue writes, encoders, passes) is
recorded rather than executed. Skips only without node.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

RENDERER_JS = REPO / "web" / "soar" / "renderer.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not RENDERER_JS.exists(),
    reason="needs node and web/soar/renderer.js")


_JS = textwrap.dedent("""
    import { Renderer } from "%s";
    import * as K from "%s";

    const log = [];
    const texture = (label) => ({ label, createView: () => ({ of: label }) });

    // Enough of a device to record what a frame would have submitted.
    const device = {
      limits: { maxTextureDimension2D: 8192 },
      queue: {
        writeBuffer(buf, offset, data) {
          log.push({ write: buf.label, data: Array.from(data.slice(0, 4)) });
        },
        submit(buffers) { log.push({ submit: buffers.length }); },
      },
      createCommandEncoder: () => ({
        beginRenderPass: ({ colorAttachments }) => {
          log.push({ pass: colorAttachments[0].view.of });
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
        },
        finish: () => ({}),
      }),
      createBindGroup: () => ({}),
    };

    const targets = {
      w: 8, h: 8,
      sample: texture("sample"),
      accumA: texture("accumA"),
      accumB: texture("accumB"),
      accumBindGroups: [{}, {}],
    };

    // The light a renderer draws in, as far as a frame asks (WitnessScreen).
    const screen = {
      frames: 0, seaRevision: 0,
      field: { shares: { view: null, ice: false, rain: false }, far: null },
      frameUniformBuf: { label: "uniform" },
      setSettings: () => false,
      litFor: () => true,
      under: (view) => view,
      prepare() {},
      sceneState: () => ({
        bmin: [0, 0, 0], bmax: [1000, 1000, 1000], periodic: false,
        oceanZ: 0, oceanReflectance: K.DEFAULT_OCEAN_REFLECTANCE,
        oceanFifDx: 1, oceanTileExtent: 1, oceanEnabled: false, oceanMaxLod: 0,
        fieldShape: [10, 10, 10],
      }),
    };

    function stubRenderer(tier) {
      const r = Object.create(Renderer.prototype);
      r.device = device;
      r.scene = { city: null, shape: [10, 10, 10] };
      r.periodic = false;
      r.witness = null;
      r.quick = screen;
      r._rendererKind = "glimpse";
      r.reproject = { on: false };   // the in-place average is what is pinned
      r.qualityTier = tier;
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = r._tierHoldScale(tier);
      r._cameraMoving = false;
      r._holdLadder = null;
      r._holdRung = 0;
      r._holdCapped = false;
      r._holdMode = K.DEFAULT_HOLD_MODE;
      r._resetAccumulation();
      r._applyEffectiveQuality();
      r.motionBlendAlpha = K.DEFAULT_MOTION_BLEND_ALPHA;
      r.motionResetTranslationM = 50.0;
      r._history = null;
      r._accumWeights = new Float32Array(4);
      r.accumUniformBuf = { label: "accum" };
      r.accumPipeline = {};
      // The GPU half, stubbed at the seams drawFrame uses.
      r._targetsFor = async () => targets;
      r._samplePipelines = () => [{}];
      r._witnessMarchKey = () => "the march";
      r._witnessPixelCost = () => 1;
      r._timeWitnessMarch = () => null;
      r._marchWitnessNow = (enc, into) => log.push({ march: into.sample.label });
      r.water = { startRead() {} };
      r._encodeBlit = (enc, src, view, fmt, exact) => {
        log.push({ blit: src.label });
      };
      return r;
    }

    const camera = {
      position: [0, 0, 500], azimuth: 0, elevation: 0, fov: 60,
    };

    async function frame(r, frameIndex, dx) {
      camera.position = [dx, 0, 500];
      await r.drawFrame(
        { of: "canvas" }, "rgba8unorm", [8, 8],
        { camera, frameIndex, sunAzimuth: 20, sunElevation: 55 },
        { deltaSeconds: 1 / 60 });
    }

    const runs = {};
    const r = stubRenderer("high");
    await frame(r, 0, 0);            // first frame of a held view
    runs.first = log.slice();
    log.length = 0;
    await frame(r, 1, 0);            // second, same view: it accumulates
    runs.second = log.slice();
    runs.accumCount = r.accumCount;

    process.stdout.write(JSON.stringify(runs));
""") % (RENDERER_JS.as_posix(),
        (REPO / "web" / "soar" / "constants.js").as_posix())


@pytest.fixture(scope="module")
def runs():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_a_frame_is_one_march_one_submission_and_one_blit(runs):
    for entries in (runs["first"], runs["second"]):
        assert [e["march"] for e in entries if "march" in e] == ["sample"]
        assert [e["submit"] for e in entries if "submit" in e] == [1]
        assert len([e for e in entries if "blit" in e]) == 1


def test_a_second_frame_of_the_same_view_keeps_accumulating(runs):
    weights = [next(e["data"][:2] for e in entries if e.get("write") == "accum")
               for entries in (runs["first"], runs["second"])]
    assert weights == [[0.0, 1.0], [0.5, 0.5]]
    assert runs["accumCount"] == 2
