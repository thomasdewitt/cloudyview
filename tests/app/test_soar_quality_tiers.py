"""The per-tier settings tables, and the direction each one runs in.

Every table keyed by quality tier encodes a direction: the cheaper the tier,
the fewer samples it parks at, the deeper it is allowed to smooth, the coarser
the steps with which it draws what is far. A table that is merely *present* for
every tier is not enough; one written the wrong way round is exactly the bug
this suite exists to catch, because it is what happened to the motion-smoothing
slider (it was labelled "Motion smoothing" and carried the blend alpha, which
runs the other way, so turning it up smoothed less).

So: the tables are complete, they are monotone in the direction they claim,
and the two conversions between smoothing and alpha are exact inverses. The
march's own settings are tests/app/test_witness_tiers.py's, and its ladder by
day; the night city's ladder is here.

Skips only without node.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from cloudyview.soar.tiers import QUALITY_PRESETS

from tests.conftest import REPO

CONSTANTS_JS = REPO / "web" / "soar" / "constants.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not CONSTANTS_JS.exists(),
    reason="needs node and web/soar/constants.js")

# Cheapest first, which is the direction every table below is monotone in.
TIERS = ["minimal", "low", "medium", "high"]


_JS = textwrap.dedent("""
    import * as K from "%s";
    import { Renderer } from "%s";

    // One field of the tier record, as a table by tier.
    const by = (field) => Object.fromEntries(
      Object.entries(K.QUALITY_PRESETS).map(([t, p]) => [t, p[field]]));

    // The real builder, which is pure — no device, no textures — by day or
    // over the night city, flown with the reprojected history.
    function ladderFor(tier, holdScale, city = null) {
      const r = Object.create(Renderer.prototype);
      Object.assign(r, { qualityTier: tier, scene: { city, shape: [640, 640, 140] },
                         _rendererKind: "glimpse", reproject: { on: true } });
      r._flightRenderScale = r._tierFlightScale(tier);
      r._holdRenderScale = holdScale ?? r._tierHoldScale(tier);
      r._buildHoldLadder();
      return r._holdLadder;
    }

    const tiers = %s;
    const smoothingSweep = [0, 0.25, 0.5, 0.75, 1.0];

    process.stdout.write(JSON.stringify({
      tierNames: K.QUALITY_TIER_NAMES,
      cheapestFirst: K.QUALITY_TIERS_CHEAPEST_FIRST,
      parked: by("parkedFrames"),
      parkedSppLimits: K.PARKED_SPP_LIMITS,
      alphaFloor: by("motionAlphaFloor"),
      alphaAtZero: K.MOTION_ALPHA_AT_ZERO_SMOOTHING,
      defaultSmoothing: by("motionSmoothing"),
      legacyAlpha: K.DEFAULT_MOTION_BLEND_ALPHA,
      holdModes: K.HOLD_MODES,
      defaultHoldMode: K.DEFAULT_HOLD_MODE,
      defaultPreview: K.DEFAULT_QUALITY_PREVIEW,
      presets: K.QUALITY_PRESETS,
      holdRungs: by("holdRungs"),
      holdScale: by("holdRenderScale"),
      minRenderScale: K.MIN_RENDER_SCALE,
      alphaFor: Object.fromEntries(tiers.map((t) => [
        t, smoothingSweep.map((s) => K.motionAlphaForSmoothing(s, t))])),
      roundTrip: Object.fromEntries(tiers.map((t) => [
        t, smoothingSweep.map((s) => K.motionSmoothingForAlpha(
          K.motionAlphaForSmoothing(s, t), t))])),
      smoothingSweep,
      // Minimal, with the hold slider dragged to and below its flight scale.
      handSet: [ladderFor("minimal", 0.125), ladderFor("minimal", 0.1)]
        .map((rungs) => rungs.map((r) => r.scale)),
      city: Object.fromEntries(tiers.map((t) => [t, ladderFor(t, undefined, {})])),
      cityHandSet: ladderFor("medium", 0.25, {}),
    }));
""") % (CONSTANTS_JS.as_posix(),
        (REPO / "web" / "soar" / "renderer.js").as_posix(),
        json.dumps(TIERS))


@pytest.fixture(scope="module")
def js():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_the_two_hosts_agree_on_what_a_still_over_the_city_takes(js):
    """A capture at a tier, from the browser or from `glimpse --quality`: the
    pictures it is the mean of, and how full its roofs are. (Its march is
    test_quick_screen.py's.) The two tables are in two languages."""
    for tier in TIERS:
        assert js["parked"][tier] == QUALITY_PRESETS[tier]["accumulate"], tier
        assert js["presets"][tier]["cityRoofDensity"] \
            == QUALITY_PRESETS[tier]["city_roof_density"], tier


def test_every_tier_appears_in_every_per_tier_table(js):
    assert sorted(js["tierNames"]) == sorted(TIERS)
    assert js["cheapestFirst"] == TIERS
    for table in ("parked", "alphaFloor", "defaultSmoothing", "presets",
                  "holdRungs", "holdScale"):
        assert sorted(js[table]) == sorted(TIERS), table


def test_flight_scales_fall_with_the_tier_and_stay_renderable(js):
    for scales in ([js["presets"][t]["witness"]["renderScale"] for t in TIERS],
                   [js["presets"][t]["cityRenderScale"] for t in TIERS]):
        assert scales == sorted(scales)
        assert min(scales) >= js["minRenderScale"]


def test_cheaper_tiers_draw_what_is_far_coarser(js):
    for angle in (lambda p: p["witness"]["lodDegrees"],
                  lambda p: p["cityLodDegrees"]):
        angles = [angle(js["presets"][t]) for t in TIERS]
        assert angles == sorted(angles, reverse=True)
        # The shader rejects an angle at or past 45 degrees.
        assert 0 < angles[-1] and angles[0] < 45.0


def test_a_hold_scale_at_or_below_the_flight_scale_climbs_nowhere_coarser(js):
    """Asking for a still no sharper than the flight is a hold that keeps its
    scale and only takes the march's own shortcuts away."""
    for scales in js["handSet"]:
        assert len(scales) > 1 and set(scales) == {0.125}, scales


def test_a_held_view_of_the_city_marches_every_cloud(js):
    """The flight marches one cloud in stride squared, at every tier; the
    ladder ends on High's march with a ray for every pixel, at the hold scale
    or the flight's where that is no coarser, and every rung is dearer than the
    one below. There is no sea there, so no rung is taken for its facets."""
    for tier in TIERS:
        rungs, preset = js["city"][tier], js["presets"][tier]
        assert rungs[0]["cloudStride"] == preset["cityCloudStride"] > 1, tier
        assert rungs[0]["witness"] == preset["witness"], tier
        assert len(rungs) > 1 and all(r["cloudStride"] == 1 for r in rungs[1:]), tier
        scales = [r["scale"] for r in rungs]
        assert scales == sorted(scales), tier
        assert scales[-1] == max(preset["cityRenderScale"],
                                 preset["cityHoldRenderScale"]), tier
        assert rungs[-1]["witness"]["lodDegrees"] == 0, tier
        assert all(r["costRatio"] > 1 for r in rungs[1:]), tier
    assert [r["scale"] for r in js["city"]["high"]] == [1.0, 1.0, 1.0]
    flown = js["presets"]["medium"]["cityRenderScale"]
    assert {r["scale"] for r in js["cityHandSet"]} == {flown}


def test_parked_samples_are_capped_and_rise_with_the_tier(js):
    parked = js["parked"]
    assert parked["minimal"] == 8
    assert parked["high"] == 32
    counts = [parked[t] for t in TIERS]
    assert counts == sorted(counts)
    # A capture's spp IS the tier's parked count,
    # and the Advanced override slider must be able to reach every default.
    lo, hi = js["parkedSppLimits"]
    assert lo <= min(counts) and max(counts) <= hi


def test_more_smoothing_means_a_smaller_alpha(js):
    """The regression this whole rework exists to prevent."""
    for tier in TIERS:
        alphas = js["alphaFor"][tier]
        assert alphas == sorted(alphas, reverse=True), tier
        assert alphas[0] == pytest.approx(js["alphaAtZero"])
        assert alphas[-1] == pytest.approx(js["alphaFloor"][tier])


def test_smoothing_and_alpha_are_exact_inverses(js):
    for tier in TIERS:
        assert js["roundTrip"][tier] == pytest.approx(js["smoothingSweep"])


def test_cheaper_tiers_may_smooth_deeper(js):
    floors = [js["alphaFloor"][t] for t in TIERS]
    assert floors == sorted(floors)                    # cheapest smooths most
    # Minimal reaches twice High's blend depth, which goes as 1/alpha.
    assert js["alphaFloor"]["high"] / js["alphaFloor"]["minimal"] == pytest.approx(2.0)


def test_high_smoothing_default_stays_inside_its_own_range(js):
    """High's default is not the pre-slider legacy alpha: every tier is
    tuned by hand, and the hand-set values supersede the legacy-look
    guarantee. What must still hold: the default
    maps inside the tier's own alpha range, so the slider can move it both
    ways."""
    high = js["alphaFor"]["high"]
    at_default = js["defaultSmoothing"]["high"]
    span = js["alphaAtZero"] - js["alphaFloor"]["high"]
    alpha = js["alphaAtZero"] - at_default * span
    assert high[0] > alpha > high[-1]


def test_flying_gets_stills_and_the_quality_panel_gets_the_live_view(js):
    """Live is the panel's preview, not the session's mode."""
    assert js["defaultHoldMode"] == "still"
    assert js["defaultPreview"] == "live"
    assert sorted(js["holdModes"]) == ["live", "still"]
