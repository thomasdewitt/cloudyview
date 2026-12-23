"""One haze for all three renderers (hazescale.js, viewer/sunscreen.js,
witnessscreen.js), said as a distance. The sun screen opens at the haze of
the view and glimpse's picture there is drawn in one about as thick
(glimpsePreviewHaze), thinning with height. A haze chosen over glimpse is
glimpse's, and one chosen over witness is too once a lighting is computed in
it; a ready-made lighting, which has its own, leaves glimpse's alone. Behold starts at the view's.
Thomas, 2026-12-21: "the user tunes the haze based on what they see in
glimpse, bake the cache, and then get 10x (that number is based on vibes)
haze". Before it, by him too:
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


def test_one_distance_for_every_renderers_haze():
    """hazescale.js: the distance at the ground over which light falls to
    1/e. An air's is the one its green extinction gives in Python; the dry
    haze of a distance is its inverse, none beyond the molecules' own; the
    slider's places go to distances and back, clear at the left."""
    airs = [(5e-5, 0.8), (0.0, 0.8), (1.4e-6, 0.6), (20e-5, 0.0)]
    got = _node("""
        const H = await import(INPUT.scale);
        const { hazeEFoldingKm } = await import(INPUT.spectral);
        const K = await import(INPUT.constants);
        const refuse = (km) => { try { H.hazeDryOfKm(km, 0.8); return null; }
                                 catch (e) { return e.message; } };
        const places = [0, 0.25, 0.5, 1];
        process.stdout.write(JSON.stringify({
          km: INPUT.airs.map(([hazeDry, relativeHumidity]) =>
            H.kmOfAir({ hazeDry, relativeHumidity })),
          back: INPUT.airs.map(([hazeDry, relativeHumidity]) =>
            H.hazeDryOfKm(H.kmOfAir({ hazeDry, relativeHumidity }), relativeHumidity)),
          clear: H.CLEAR_AIR_KM, haziest: H.HAZIEST_KM,
          glimpseHaziest: hazeEFoldingKm(K.HAZE_MAX),
          beyond: H.hazeDryOfKm(150, 0.8), refused: [refuse(0), refuse(NaN)],
          places: places.map((p) =>
            H.placeOfKm(H.kmOfPlace(p, H.CLEAR_AIR_KM), H.CLEAR_AIR_KM)),
          ends: [H.kmOfPlace(0, H.CLEAR_AIR_KM), H.kmOfPlace(1, H.CLEAR_AIR_KM),
                 H.placeOfKm(1, H.CLEAR_AIR_KM), H.placeOfKm(500, H.CLEAR_AIR_KM)],
          said: [9.44, 86.4, 200].map(H.spellKm),
        }));
    """, {"scale": (SOAR / "hazescale.js").as_uri(),
          "spectral": (SOAR / "spectral.js").as_uri(),
          "constants": (SOAR / "constants.js").as_uri(), "airs": airs})
    want = [_expected_haze(dry, rh)[0] for dry, rh in airs]
    assert got["km"] == pytest.approx(want, rel=1e-12)
    assert got["km"][0] == pytest.approx(9.4, abs=0.05)
    assert got["back"] == pytest.approx([dry for dry, _ in airs], rel=1e-9, abs=1e-18)
    assert got["clear"] == pytest.approx(86.4, abs=0.1)
    assert got["haziest"] == got["glimpseHaziest"]
    assert got["beyond"] == 0
    assert all("above 0 km" in r for r in got["refused"])
    assert got["places"] == pytest.approx([0, 0.25, 0.5, 1], abs=1e-12)
    assert got["ends"][:2] == pytest.approx([got["clear"], got["haziest"]])
    assert got["ends"][2:] == [1, 0]
    assert got["said"] == ["9.4 km", "86.4 km", "200 km"]


def test_the_preview_haze_from_clear_to_the_haziest():
    """glimpsePreviewHaze from clear to haziest. With no dry haze the
    molecules alone leave 86 km, inside glimpse's range (it ends at 200 km),
    so the clear end is never held while the molecules are in the air. At
    20e-5 and the demos' 80 % the air is 2.55 km, just inside glimpse's
    haziest; at 95 % the haze swells past it, and glimpse is held at
    HAZE_MAX. An air with no extinction at all is held at the clear end."""
    got = _node("""
        const S = await import(INPUT.screen);
        const { witnessAir } = await import(INPUT.bake);
        const at = (v, rh) => S.glimpsePreviewHaze(
          witnessAir({ hazeDry: v / 1e5, relativeHumidity: rh }));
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
    assert got["clear"]["eFoldingKm"] == pytest.approx(86.4, abs=0.1)
    assert got["hazy"]["eFoldingKm"] == pytest.approx(2.55, abs=0.01)

    km, haze = _expected_haze(20e-5, 0.95)
    h = got["humid"]
    assert haze > look.HAZE_MAX
    assert h["haze"] == look.HAZE_MAX
    assert h["eFoldingKm"] == pytest.approx(km, rel=1e-12)
    e = got["empty"]
    assert e["eFoldingKm"] is None     # Infinity, which JSON writes as null
    assert e["haze"] == pytest.approx(look.haze_for_e_folding_km(
        look.HAZE_MAX_E_FOLDING_KM), rel=1e-12)


_VIEWER_JS = """
    globalThis.location = { search: "" };
    const { loop } = await import(INPUT.loop);
    const { sunscreen } = await import(INPUT.sunscreen);
    const { settings } = await import(INPUT.settings);
    const { beholding } = await import(INPUT.beholding);
    const { kmOfAir } = await import(INPUT.scale);
    // The distance the slider would be at for a dry haze in a humidity.
    const km = (hazeDry, relativeHumidity) => kmOfAir({ hazeDry, relativeHumidity });

    function viewer(held) {
      const log = [];
      const self = {};
      for (const m of [loop, settings, beholding, sunscreen]) {
        Object.defineProperties(self, Object.getOwnPropertyDescriptors(m));
      }
      Object.assign(self, {
        renderer: {
          rendererKind: "glimpse", witnessActive: false, periodic: true,
          witness: held, resetAccumulation: () => log.push("reset"),
        },
        scene: { bmax: [20475, 20475, 3875], hasIce: false }, witnessUnavailable: null,
        paused: true, haze: 1.6, hazeHeightDependent: false,
        beholdHazeKm: null,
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
        _showRenderer: (kind) => {
          log.push(`draw ${kind}`);
          Object.assign(self.renderer, { rendererKind: kind, witnessActive: kind === "witness" });
        },
        _holdScreen: async () => log.push("hold"),
        ui: { open: (p) => log.push(`open ${p}`), say: () => {}, refreshSunScreen: () => {} },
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

    // No lighting held: opened at glimpse's haze, and left.
    {
      const { self, log } = viewer(null);
      out.before = look(self);
      self.openSunScreen();
      out.opened = { hazeDry: self.sunScreen.hazeDry, look: look(self),
                     preview: self.sunScreenPreview, behold: self.beholdAir };
      self.setSunScreenHazeKm(km(12e-5, 0.8));
      out.moved = { look: look(self), recipe: self.sunScreenRecipe().air };
      self.leaveSunScreen();
      out.leftGlimpse = { own: own(self), log: [...log], preview: self.sunScreenPreview };
    }
    { // The slider not touched; and over witness, glimpse in its place.
      const { self } = viewer(null);
      self.openSunScreen();
      self.leaveSunScreen();
      out.untouched = { look: look(self), own: own(self) };
      const over = viewer({ light: { air: INPUT.heldAir } }).self;
      Object.assign(over.renderer, { witnessActive: true, rendererKind: "witness" });
      over._showGlimpse = async () => over._showRenderer("glimpse");
      over.openSunScreen();
      await over._previewSunScreen();
      out.preview = look(over);
      over.leaveSunScreen();
      out.leftWitness = { look: look(over), own: own(over) };
    }
    // A lighting held and drawn with: opened at its haze; left with a new
    // lighting, the slider moved and not.
    const light = { air: INPUT.heldAir, levelDz: 125.0, levels: 320, rounds: 4,
                    seed: 3, sunIrradiance: [1500.0, 1800.0, 1900.0] };
    {
      const { self } = viewer({ light });
      Object.assign(self.renderer, { witnessActive: true, rendererKind: "witness" });
      self.openSunScreen();
      out.heldOpen = { hazeDry: self.sunScreen.hazeDry, behold: self.beholdAir,
                       recipe: self.sunScreenRecipe().air };
      self.beholdHazeKm = km(1e-5, 0.6);
      out.heldOpen.beholdByHand = self.beholdAir;
      await self._leaveSunScreenWith({ light: { ice: null } });
      out.unmoved = own(self);
    }
    {
      const { self, log } = viewer({ light });
      self.openSunScreen();
      out.glimpseOpen = { hazeDry: self.sunScreen.hazeDry };
      self.setSunScreenHazeKm(km(3e-5, 0.6));
      await self._leaveSunScreenWith({ light: { ice: null } });
      out.left = { look: look(self), own: own(self), log: [...log] };
    }
    // A ready-made lighting: taken in its sun and its air.
    {
      const { self, log } = viewer({ light, lightingIndex: 0 });
      self.sceneLightings = [{}, {}];
      self._lightingScreen = async () => ({
        sunAzimuth: 100, sunElevation: 51.5, periodic: true,
        light: { air: INPUT.readyAir, ice: null }, destroy: () => log.push("destroyed") });
      self.openSunScreen();
      const s = self.sunScreen;
      self.setSunScreenHazeKm(km(15e-5, 0.6));
      log.length = 0;
      await self.useLighting({ index: 1, light: null, held: false });
      out.ready = { hazeDry: s.hazeDry, log: [...log], error: s.error,
                    look: look(self), own: own(self) };
    }
    process.stdout.write(JSON.stringify(out));
"""


def _viewer_run():
    held_air = lb.air_description(Air(haze_dry=7e-5, relative_humidity=0.6))
    ready_air = lb.air_description(Air(haze_dry=9e-5, relative_humidity=0.8))
    return _node(_VIEWER_JS, {
        "loop": (SOAR / "viewer" / "loop.js").as_uri(),
        "sunscreen": (SOAR / "viewer" / "sunscreen.js").as_uri(),
        "settings": (SOAR / "viewer" / "settings.js").as_uri(),
        "beholding": (SOAR / "viewer" / "beholding.js").as_uri(),
        "scale": (SOAR / "hazescale.js").as_uri(),
        "heldAir": held_air, "readyAir": ready_air}), held_air


def test_the_screen_opens_at_glimpses_haze_and_moves_it():
    """Open, glimpse draws the haze it was flying, now thinning with height;
    the slider moves it, and it stays, set by hand. Not moved, glimpse has the
    flyer's own haze and switch again; in witness's place, it keeps the haze of
    witness's air. Behold starts at the same haze."""
    got, _ = _viewer_run()
    rh = cv_scene.DEFAULT_RELATIVE_HUMIDITY
    assert got["before"] == {"haze": 1.6, "hazeHeightDependent": False}
    opened = got["opened"]
    km = 1.0 / look.aerial_beta_per_km(1.6)
    assert _expected_haze(opened["hazeDry"], rh)[0] == pytest.approx(km, rel=1e-9)
    assert opened["look"]["haze"] == pytest.approx(1.6, rel=1e-9)
    assert opened["look"]["hazeHeightDependent"] is True
    assert opened["behold"] == {"hazeDry": opened["hazeDry"], "relativeHumidity": rh}
    _, haze12 = _expected_haze(12e-5, rh)
    assert got["moved"]["look"]["haze"] == pytest.approx(haze12, rel=1e-9)
    # What Compute would compute in: the slider's haze, behold's humidity.
    air = got["moved"]["recipe"]
    assert air["haze_dry"] == pytest.approx(12e-5, rel=1e-9)
    assert air == lb.air_description(Air(haze_dry=air["haze_dry"], relative_humidity=rh))

    left = got["leftGlimpse"]
    assert left["own"]["haze"] == pytest.approx(haze12, rel=1e-9)
    assert left["own"]["byHand"] == ["haze"] and left["preview"] is None
    # The frames averaged are of another sky at each change.
    assert left["log"].count("reset") >= 3
    assert got["untouched"]["look"] == got["before"]
    assert got["untouched"]["own"] == {"haze": 1.6, "hazeHeightDependent": False,
                                       "byHand": []}
    assert got["leftWitness"]["look"]["haze"] == pytest.approx(got["preview"]["haze"], rel=1e-9)


def test_a_haze_chosen_for_a_lighting_is_glimpses_too():
    got, _ = _viewer_run()
    left = got["left"]
    _, haze3 = _expected_haze(3e-5, 0.6)
    assert left["own"]["haze"] == pytest.approx(haze3, rel=1e-9)
    assert left["own"]["byHand"] == ["haze"]
    assert left["own"]["hazeHeightDependent"] is False
    assert left["log"][-3:] == ["hold", "draw witness", "open lighting"]
    # The slider not touched, glimpse's haze is what it was.
    assert got["unmoved"] == {"haze": 1.6, "hazeHeightDependent": False, "byHand": []}


def test_over_witness_the_screen_and_behold_start_in_its_air():
    got, held_air = _viewer_run()
    held = got["heldOpen"]
    assert held["hazeDry"] == 7e-5
    # Unmoved, the air the screen would compute in is the held lighting's.
    assert held["recipe"] == held_air
    assert held["behold"] == {"hazeDry": 7e-5, "relativeHumidity": 0.6}
    assert held["beholdByHand"]["hazeDry"] == pytest.approx(1e-5, rel=1e-9)
    # Glimpse drawing, its haze is the one that opens, lighting held or not.
    km = 1.0 / look.aerial_beta_per_km(1.6)
    assert _expected_haze(got["glimpseOpen"]["hazeDry"], 0.6)[0] == pytest.approx(km, rel=1e-9)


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
    assert r["log"][-3:] == ["hold", "draw witness", "open lighting"]
    assert "destroyed" not in r["log"]
    assert r["own"] == {"haze": 1.6, "hazeHeightDependent": False, "byHand": []}
