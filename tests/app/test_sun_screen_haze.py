"""The sun screen's air (viewer/sunscreen.js, witnessscreen.js): a slider
for the dry haze at the ground witness's lighting is computed in, the
quantity, range and step of behold's row; glimpse's picture there drawn in
a haze about as thick (glimpsePreviewHaze), thinning with height; the
flyer's own haze and switch left alone and drawn with again on leaving;
a ready-made lighting taken in the air it was made in, moving the slider.
Asked for by Thomas on 2026-12-17: "put a haze slider in the bake panel
for witness, and show glimpses haze for the preview there with a similar
optical depth"."""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from cloudyview import scene as cv_scene
from cloudyview.atmosphere import Air
from cloudyview.soar import lightbake as lb
from cloudyview.soar import look
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def _node(src, inputs):
    src = f"const INPUT = {json.dumps(inputs)};\n" + textwrap.dedent(src)
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def _expected_haze(haze_dry, rh):
    """The preview's haze, from Python's side: the e-folding length of the
    air's green extinction at the ground, molecules and humid haze, through
    look.haze_for_e_folding_km."""
    air = lb.air_description(Air(haze_dry=haze_dry, relative_humidity=rh))
    km = 1e-3 / (air["rayleigh"][1] + air["haze"])
    return km, look.haze_for_e_folding_km(km)


def test_the_slider_names_the_dry_haze_the_demos_were_lit_in_to_the_bit():
    """Every step of the slider gives the double its value written as
    "<v>e-5" parses to, so the slider at 5 is behold's and demo_light.py's
    default, 5e-5, exactly; the range and step are behold's row's."""
    got = _node("""
        const S = await import(INPUT.screen);
        const { min, max, step } = S.SUN_SCREEN_HAZE_SLIDER;
        const off = [];
        for (let v = min; v <= max; v += step) {
          if (S.hazeDryOfSlider(v) !== Number(`${v}e-5`)) off.push(v);
        }
        process.stdout.write(JSON.stringify({ min, max, step, off,
                                              five: S.hazeDryOfSlider(5) }));
    """, {"screen": (SOAR / "witnessscreen.js").as_uri()})
    assert (got["min"], got["max"], got["step"]) == (0, 20, 0.5)
    assert got["off"] == []
    assert got["five"] == cv_scene.DEFAULT_HAZE == 5e-5


def test_the_preview_haze_at_both_ends_of_the_slider():
    """glimpsePreviewHaze at the slider's two ends. With no dry haze the
    molecules alone leave 86 km, inside glimpse's range (it ends at 200 km),
    so the clear end is never held while the molecules are in the air. At
    20e-5 and the demos' 80 % the air is 2.55 km, just inside glimpse's
    haziest; at 95 % the haze swells past it, and glimpse is held at
    HAZE_MAX and says so. An air with no extinction at all is held at the
    clear end."""
    got = _node("""
        const S = await import(INPUT.screen);
        const { witnessAir } = await import(INPUT.bake);
        const at = (v, rh) => S.glimpsePreviewHaze(
          witnessAir({ hazeDry: S.hazeDryOfSlider(v), relativeHumidity: rh }));
        const empty = { ...witnessAir({ hazeDry: 0, relativeHumidity: 0 }),
                        rayleigh: [0, 0, 0] };
        process.stdout.write(JSON.stringify({
          clear: at(0, 0.8), hazy: at(20, 0.8), humid: at(20, 0.95),
          empty: S.glimpsePreviewHaze(empty),
        }));
    """, {"screen": (SOAR / "witnessscreen.js").as_uri(),
          "bake": (SOAR / "lightbake.js").as_uri()})
    for key, (dry, rh) in {"clear": (0.0, 0.8), "hazy": (20e-5, 0.8)}.items():
        km, haze = _expected_haze(dry, rh)
        assert got[key]["eFoldingKm"] == pytest.approx(km, rel=1e-12), key
        assert got[key]["haze"] == pytest.approx(haze, rel=1e-12), key
        assert got[key]["held"] is None and got[key]["heldKm"] is None, key
    assert got["clear"]["eFoldingKm"] == pytest.approx(86.4, abs=0.1)
    assert got["hazy"]["eFoldingKm"] == pytest.approx(2.55, abs=0.01)

    km, haze = _expected_haze(20e-5, 0.95)
    h = got["humid"]
    assert haze > look.HAZE_MAX
    assert h["held"] == "haziest" and h["haze"] == look.HAZE_MAX
    assert h["eFoldingKm"] == pytest.approx(km, rel=1e-12)
    assert h["heldKm"] == pytest.approx(1.0 / look.aerial_beta_per_km(look.HAZE_MAX),
                                        rel=1e-12)
    e = got["empty"]
    assert e["held"] == "clearest"
    assert e["eFoldingKm"] is None     # Infinity, which JSON writes as null
    assert e["haze"] == pytest.approx(look.haze_for_e_folding_km(
        look.HAZE_MAX_E_FOLDING_KM), rel=1e-12)
    assert e["heldKm"] == pytest.approx(look.HAZE_MAX_E_FOLDING_KM, rel=1e-9)


_VIEWER_JS = """
    globalThis.location = { search: "" };
    const { loop } = await import(INPUT.loop);
    const { sunscreen } = await import(INPUT.sunscreen);
    const S = await import(INPUT.screen);

    function viewer(held) {
      const log = [];
      const self = {};
      for (const m of [loop, sunscreen]) {
        Object.defineProperties(self, Object.getOwnPropertyDescriptors(m));
      }
      Object.assign(self, {
        renderer: {
          rendererKind: "glimpse", witnessActive: false, periodic: true,
          witness: held, resetAccumulation: () => log.push("reset"),
        },
        scene: { bmax: [20475, 20475, 3875] }, witnessUnavailable: null,
        paused: true, haze: 1.6, hazeHeightDependent: false,
        _byHand: new Set(), lightingPhotons: 10_000_000,
        sunAzimuth: 30, sunElevation: 50,
        camera: {}, exposure: 4, toneMapGamma: 1.66, toneMapWhitePoint: 15,
        contrast: 1, lodStrength: 0.5, frameIndex: 0, sceneTime: 0,
        qualityTier: "high",
        setSun({ azimuth, elevation }) {
          this.sunAzimuth = azimuth; this.sunElevation = elevation;
          log.push(`sun ${azimuth} ${elevation}`);
        },
        _setPeriodic: () => log.push("tiling"),
        _showRenderer: (kind) => log.push(`draw ${kind}`),
        _holdScreen: async () => log.push("hold"),
        ui: { open: (p) => log.push(`open ${p}`), say: () => {} },
        _wake: () => {},
      });
      return { self, log };
    }
    const look = (self) => {
      const k = self._viewKwargs();
      return { haze: k.haze, hazeHeightDependent: k.hazeHeightDependent };
    };
    const own = (self) => ({ haze: self.haze, hazeHeightDependent: self.hazeHeightDependent,
                             byHand: [...self._byHand] });
    const out = {};

    // No lighting held: opened at behold's default; Cancel's way out.
    {
      const { self, log } = viewer(null);
      out.before = look(self);
      self.openSunScreen();
      out.opened = { hazeDry: self.sunScreen.hazeDry, look: look(self),
                     preview: self.sunScreenPreview };
      self.setSunScreenHaze(S.hazeDryOfSlider(12));
      out.moved = { look: look(self), recipe: self.sunScreenRecipe().air };
      self.cancelSunScreen();
      out.cancelled = { look: look(self), own: own(self), log: [...log],
                        preview: self.sunScreenPreview };
    }
    // A lighting held: opened at its haze; left with a new lighting.
    const light = { air: INPUT.heldAir, levelDz: 125.0, levels: 320, rounds: 4,
                    seed: 3, sunIrradiance: [1500.0, 1800.0, 1900.0] };
    {
      const { self, log } = viewer({ light });
      self.openSunScreen();
      out.heldOpen = { hazeDry: self.sunScreen.hazeDry,
                       recipe: self.sunScreenRecipe().air };
      self.setSunScreenHaze(S.hazeDryOfSlider(3));
      await self._leaveSunScreenWith({});
      out.left = { look: look(self), own: own(self), log: [...log] };
    }
    // A ready-made lighting: taken in its sun and its air.
    {
      const { self, log } = viewer({ light, lightingIndex: 0 });
      self.sceneLightings = [{}, {}];
      self._readyMadeScreen = async () => ({
        sunAzimuth: 100, sunElevation: 51.5, periodic: true,
        light: { air: INPUT.readyAir }, destroy: () => log.push("destroyed") });
      self.openSunScreen();
      const s = self.sunScreen;
      self.setSunScreenHaze(S.hazeDryOfSlider(15));
      log.length = 0;
      await self.useLighting(1);
      out.ready = { hazeDry: s.hazeDry, log: [...log], error: s.error,
                    screen: self.sunScreen, look: look(self), own: own(self) };
    }
    process.stdout.write(JSON.stringify(out));
"""


def _viewer_run():
    held_air = lb.air_description(Air(haze_dry=7e-5, relative_humidity=0.6))
    ready_air = lb.air_description(Air(haze_dry=9e-5, relative_humidity=0.8))
    return _node(_VIEWER_JS, {
        "loop": (SOAR / "viewer" / "loop.js").as_uri(),
        "sunscreen": (SOAR / "viewer" / "sunscreen.js").as_uri(),
        "screen": (SOAR / "witnessscreen.js").as_uri(),
        "heldAir": held_air, "readyAir": ready_air}), held_air


def test_the_preview_draws_in_the_air_chosen_and_leaving_puts_back_the_flyers_haze():
    """Open, glimpse draws the preview's haze thinning with height; the
    slider moves it; either way out (Cancel, or a new lighting) glimpse
    draws with the flyer's own haze and switch again, which were never
    changed and are not marked hand-set (so the quality is not Custom)."""
    got, _ = _viewer_run()
    assert got["before"] == {"haze": 1.6, "hazeHeightDependent": False}
    assert got["opened"]["hazeDry"] == cv_scene.DEFAULT_HAZE
    km, haze = _expected_haze(cv_scene.DEFAULT_HAZE, cv_scene.DEFAULT_RELATIVE_HUMIDITY)
    assert got["opened"]["look"]["haze"] == pytest.approx(haze, rel=1e-12)
    assert got["opened"]["look"]["hazeHeightDependent"] is True
    km12, haze12 = _expected_haze(12e-5, cv_scene.DEFAULT_RELATIVE_HUMIDITY)
    assert got["moved"]["look"]["haze"] == pytest.approx(haze12, rel=1e-12)
    # What Compute would compute in: the slider's dry haze, behold's humidity.
    assert got["moved"]["recipe"] == lb.air_description(Air(
        haze_dry=12e-5, relative_humidity=cv_scene.DEFAULT_RELATIVE_HUMIDITY))

    c = got["cancelled"]
    assert c["look"] == got["before"]
    assert c["own"] == {"haze": 1.6, "hazeHeightDependent": False, "byHand": []}
    assert c["preview"] is None
    # The frames averaged are of another sky at each change.
    assert c["log"].count("reset") == 3

    left = got["left"]
    assert left["look"] == got["before"]
    assert left["own"] == {"haze": 1.6, "hazeHeightDependent": False, "byHand": []}
    assert left["log"][-3:] == ["hold", "draw witness", "open main"]


def test_the_slider_opens_at_the_held_lightings_haze_and_keeps_its_humidity():
    got, held_air = _viewer_run()
    assert got["heldOpen"]["hazeDry"] == 7e-5
    # Unmoved, the air the screen would compute in is the held lighting's.
    assert got["heldOpen"]["recipe"] == held_air


def test_a_ready_made_lighting_moves_the_sun_and_the_slider_to_its_own():
    """A click on a ready-made lighting (useLighting) takes it in the sun
    and the air it was made in: the sun and the slider move to its, and
    witness draws with it; nothing is refused for the slider's place."""
    got, _ = _viewer_run()
    r = got["ready"]
    assert r["error"] is None
    assert r["hazeDry"] == 9e-5
    assert "sun 100 51.5" in r["log"]
    assert r["log"].index("sun 100 51.5") < r["log"].index("hold")
    assert r["log"][-3:] == ["hold", "draw witness", "open main"]
    assert "destroyed" not in r["log"]
    assert r["screen"] is None
    assert r["own"] == {"haze": 1.6, "hazeHeightDependent": False, "byHand": []}
