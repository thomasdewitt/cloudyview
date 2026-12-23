"""A capture at a named tier is a parked view at that tier, full stop.

The rule: a capture at tier T must march exactly what a parked (held) T view
converges to, at the capture's explicit pixel size: the default haze, a
once-metered exposure, the tier's march (tests/app/test_witness_tiers.py) and,
over the city, the held view's detail. Hand-set look values do not silently
mix into named tiers; they live in the capture panels' "Custom" entry, which
carries the session's values verbatim.

This pins those contracts under node against the real viewer and capture
modules, with stub renderers: no GPU, no DOM.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from cloudyview.atmosphere import DEFAULT_HAZE

from tests.conftest import REPO

VIEWER_JS = (REPO / "web" / "soar" / "viewer.js").as_posix()
CONSTANTS_JS = (REPO / "web" / "soar" / "constants.js").as_posix()

needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node")


_JS = textwrap.dedent("""
    import { Viewer, autoExposureTarget } from "%s";
    import * as K from "%s";

    // One field of the tier record, as a table by tier.
    const by = (field) => Object.fromEntries(
      Object.entries(K.QUALITY_PRESETS).map(([t, p]) => [t, p[field]]));

    // A viewer stub carrying only what the look/metadata paths read. The
    // methods under test are the real prototype's.
    const makeViewer = (over = {}) => {
      const v = Object.create(Viewer.prototype);
      Object.assign(v, {
        scene: { sourceName: "field.nc", bmin: [0, 0, 0], bmax: [1, 1, 1],
                 cityPosition: () => null },
        camera: { position: [0.5, 0.5, 0.5], azimuth: 10, elevation: -5,
                  fov: 100, relativePosition: () => [0, 0, -0.999] },
        canvas: { width: 640, height: 360 },
        renderer: { periodic: true, cameraMoving: false,
                    rendererKind: "glimpse" },
        sunAzimuth: 20, sunElevation: 55,
        exposure: 2.5, autoExposure: false, toneMapGamma: 1.66, toneMapWhitePoint: 15,
        contrast: 1.0,
        haze: 1.7e-4,
        qualityTier: "medium",
        frameIndex: 7,
        _holdMode: "still",
        _byHand: new Set(),
        _captureStillTier: null,
        _captureVideoTier: null,
      }, over);
      return v;
    };

    const out = {};

    // (a) A named-tier capture is the pure parked preset, whatever the
    // session's hand-set look says.
    {
      const v = makeViewer({ _byHand: new Set(["haze"]) });
      const look = v._captureLook("high");
      out.named = { look, haze: v._captureViewKwargs(look).haze };
      // Over the city a capture has the held view's detail, whatever moves.
      const vc = makeViewer({ renderer: { cameraMoving: true } });
      vc.scene = { ...vc.scene, city: true };
      out.cityDetail = Object.fromEntries(K.QUALITY_TIER_NAMES.map((tier) => {
        const { cityLodDegrees, cityRoofDensity } =
          vc._captureViewKwargs(vc._captureLook(tier));
        return [tier, [cityLodDegrees, cityRoofDensity]];
      }));
    }

    // (b) Custom carries the session's hand-set values verbatim, on the
    // live tier's preset.
    {
      const v = makeViewer({ _byHand: new Set(["haze", "autoExposure"]) });
      out.custom = v._captureLook("custom");
      out.customSelected = [v.captureStillTier, v.captureVideoTier];
      const untouched = makeViewer();
      out.defaultSelected = [untouched.captureStillTier,
                             untouched.captureVideoTier];
      const picked = makeViewer({ _byHand: new Set(["haze"]) });
      picked.captureStillTier = "low";      // an explicit pick stays pure
      out.pickedOverCustom = picked.captureStillTier;
    }

    // (c) The metered-exposure helper: the one formula, and the minimal
    // tier's refusal to meter.
    {
      out.aeTargets = [30.0, 0.1, 1000.0].map(
        (h) => autoExposureTarget(h, 15.0));
      const v = makeViewer();
      let metered = 0;
      v.renderer = { ...v.renderer, lightReady: async (view) => { out.litFor = view.haze; },
                     meterLuminance: async () => { metered += 1; return 30.0; } };
      const minimal = v._captureLook("minimal");
      out.minimalExposure = await v._meterCaptureExposure(minimal, [64, 36]);
      out.minimalMetered = metered;
      const high = v._captureLook("high");
      out.highExposure = await v._meterCaptureExposure(high, [64, 36]);
      out.highMetered = metered;
      // A meter that saw no light keeps the default, like the live loop.
      v.renderer.meterLuminance = async () => 0.0;
      out.darkExposure = await v._meterCaptureExposure(
        v._captureLook("high"), [64, 36]);
    }

    // (d) The city's detail on the live view: the flight tier's while moving,
    // a still's while parked, and hold mode "live" never sharpens.
    {
      const detail = (over) => makeViewer(over)._liveCityLodDegrees();
      out.city = {
        moving: detail({ renderer: { cameraMoving: true } }),
        parked: detail({ renderer: { cameraMoving: false } }),
        liveHold: detail({ renderer: { cameraMoving: false }, _holdMode: "live" }),
      };
    }

    // (e) The honesty trail: metadata and the reproduction command say what
    // the capture marched.
    {
      const v = makeViewer({ _byHand: new Set(["haze"]) });
      const named = v._captureLook("high");
      named.exposure = 1.75;                       // as the meter would set it
      out.metaNamed = v.renderMetadata([1920, 1080], named).render;
      out.cmdNamed = v.renderMetadata([1920, 1080], named)
        .reproduction_command;
      const custom = v._captureLook("custom");
      out.metaCustom = v.renderMetadata([1920, 1080], custom).render;
      out.cmdCustom = v.renderMetadata([1920, 1080], custom)
        .reproduction_command;
    }

    // (f) A saved track's header is the video's look, metered where the
    // video meters: at frame 0's pose and clock, not the live camera.
    {
      const metered = [];
      const v = makeViewer({
        videoFps: 30,
        scene: { sourceName: "field.nc", bmin: [0, 0, 0],
                 bmax: [1000, 1000, 1000], cityPosition: () => null,
                 surfacePeriod: 1638.4 },
        renderer: { rendererKind: "glimpse",
                     periodic: true, cameraMoving: false,
                    lightReady: async () => {},
                    meterLuminance: async (size, kw) => {
                      metered.push({ size, position: [...kw.camera.position],
                                     sceneTime: kw.sceneTime,
                                     haze: kw.haze });
                      return 4.0;
                    } },
        ui: { say() {} },
      });
      let blob = null;
      globalThis.document = { createElement: () => ({ click() {} }) };
      URL.createObjectURL = (b) => { blob = b; return "blob:track"; };
      URL.revokeObjectURL = () => {};
      const samples = [[0, -0.5, 0.2, 0.3, 90, 0, 70, 0.5, 0.25, 12.5],
                       [1, -0.4, 0.2, 0.3, 90, 0, 70, 0.51, 0.25, 13.5]];
      await v.downloadTrack(samples, []);
      const payload = JSON.parse(await blob.text());
      out.savedTrack = {
        metered,
        pose0: v._trackPose(
          { position: samples[0].slice(1, 4), azimuth: 90, elevation: 0,
            fov: 70, surfacePosition: [0.5, 0.25] }).position,
        surfacePeriod: payload.surface_period_m,
        render: payload.header.render,
        expected: autoExposureTarget(4.0, 15),
      };
    }

    out.tables = {
      cityStill: K.CITY_STILL_LOD_DEGREES, cityFlown: by("cityLodDegrees"),
      cityRoofs: by("cityRoofDensity"),
      defaultExposure: K.DEFAULT_EXPOSURE,
      parkedFrames: by("parkedFrames"),
    };
    process.stdout.write(JSON.stringify(out));
""") % (VIEWER_JS, CONSTANTS_JS)


@pytest.fixture(scope="module")
def js():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


@needs_node
def test_a_named_tier_capture_is_the_pure_parked_preset(js):
    named = js["named"]
    assert named["look"]["haze"] == DEFAULT_HAZE
    assert named["haze"] == DEFAULT_HAZE                      # not the 1.7e-4


@needs_node
def test_a_city_capture_has_a_held_views_detail(js):
    tables = js["tables"]
    assert js["cityDetail"] == {
        tier: [tables["cityStill"], roofs] for tier, roofs in tables["cityRoofs"].items()}
    assert tables["cityStill"] == min(tables["cityFlown"].values())


@needs_node
def test_custom_carries_the_session_verbatim(js):
    custom = js["custom"]
    assert custom["haze"] == 1.7e-4
    assert custom["exposure"] == 2.5
    assert custom["meter"] is False              # its exposure is by hand
    assert custom["preset"] == "medium"          # the LIVE tier's methods
    # Hand-set look selects Custom on both panels by itself...
    assert js["customSelected"] == ["custom", "custom"]
    # ...nothing hand-set keeps today's defaults...
    assert js["defaultSelected"] == ["high", "high"]
    # ...and an explicit named pick stays pure.
    assert js["pickedOverCustom"] == "low"


@needs_node
def test_the_metered_exposure_formula_and_the_minimal_refusal(js):
    # full = 0.9 * 15 / highlight; target = hi * (full/hi)^0.5 below the
    # ceiling, clamped to [1, 4] — the values _aeTick glides toward.
    assert js["aeTargets"][0] == pytest.approx(4.0 * (0.45 / 4.0) ** 0.5)
    assert js["aeTargets"][1] == 4.0             # ceiling: dim highlight
    assert js["aeTargets"][2] == 1.0             # floor: blinding highlight
    # Minimal's AE default is off: DEFAULT_EXPOSURE, and no meter ran.
    assert js["minimalExposure"] == js["tables"]["defaultExposure"]
    assert js["minimalMetered"] == 0
    # High meters once and applies the target directly.
    assert js["highExposure"] == pytest.approx(js["aeTargets"][0])
    assert js["highMetered"] == 1
    # A meter that saw no light keeps the default, like the live loop.
    assert js["darkExposure"] == js["tables"]["defaultExposure"]


@needs_node
def test_a_parked_city_view_sharpens(js):
    city, tables = js["city"], js["tables"]
    assert city["moving"] == tables["cityFlown"]["medium"]
    assert city["parked"] == tables["cityStill"] < city["moving"]
    assert city["liveHold"] == city["moving"]                 # live never does


def _flag(command, name):
    words = command.split()
    return float(words[words.index(name) + 1])


@needs_node
def test_metadata_and_command_record_what_was_marched(js):
    named = js["metaNamed"]
    assert named["tier"] == "high" and named["quality"] == "high"
    assert named["haze_dry"] == DEFAULT_HAZE
    assert named["exposure"] == 1.75
    assert named["accumulate_frames"] == js["tables"]["parkedFrames"]["high"]
    cmd = js["cmdNamed"]
    assert "--quality high" in cmd
    assert _flag(cmd, "--haze") == DEFAULT_HAZE
    assert "--exposure 1.75" in cmd

    custom = js["metaCustom"]
    assert custom["tier"] == "custom"
    assert custom["quality"] == "medium"         # the live tier's preset
    assert custom["haze_dry"] == 1.7e-4
    assert custom["exposure"] == 2.5
    # The CLI has no "custom": the command names the preset and carries the
    # hand-set look as explicit flags.
    assert "--quality medium" in js["cmdCustom"]
    assert _flag(js["cmdCustom"], "--haze") == 1.7e-4


@needs_node
def test_a_saved_track_holds_the_exposure_its_video_meters(js):
    """`soar TRACK.json` renders at the header's exposure, the browser's
    video at the one it meters on frame 0; they are one reading
    (Viewer._trackLook), taken at the first sample's pose and clock at the
    video tier's look."""
    t = js["savedTrack"]
    assert len(t["metered"]) == 1
    m = t["metered"][0]
    assert m["size"] == [640, 360]
    assert m["position"] == pytest.approx(t["pose0"])
    assert m["sceneTime"] == 12.5
    assert m["haze"] == DEFAULT_HAZE
    assert t["render"]["tier"] == "high" and t["render"]["quality"] == "high"
    assert t["render"]["exposure"] == pytest.approx(t["expected"])
    assert t["surfacePeriod"] == 1638.4
