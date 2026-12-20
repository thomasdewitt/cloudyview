"""The automatic quality tier where a tier turns out slower than expected
(viewer/autotier.js): the start-up probe leaves one it climbed to that misses
the rate."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    globalThis.location = { search: "" };
    const K = await import("SOAR/constants.js");
    const { autotier } = await import("SOAR/viewer/autotier.js");
    console.info = () => {};
    const ORDER = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const RATE = K.AUTO_TIER_CADENCE_HOLD_MS;
    const BEAT = 1000 / 60;
    let now = 0;
    performance.now = () => now;

    // A viewer drawing with `kind`, its tiers settled or not.
    const viewer = (kind, tier = "minimal") => ({
      ...autotier, _autoTier: true, qualityTier: tier, tierMeasured: {},
      canvas: {}, _disposed: false,
      ui: { notice() {}, allows: () => true },
      _applyTierDefaults() {}, flyRendererPicked() {}, _wake() {},
      renderer: { witnessActive: kind === "witness", rendererKind: kind, qualityTier: tier,
                  setQualityTier(t) { this.qualityTier = t; } } });

    const out = { order: ORDER, probe: {} };

    // Every tier under `slow` 1 ms, and `slow` twice what the rate allows.
    for (const kind of ["glimpse", "witness"]) {
      for (const clock of ["queue", "cadence"]) {
        for (const slow of ORDER.slice(1)) {
          const v = viewer(kind), drawn = ["minimal"];
          v._beginAutoTier();
          v._probe.clock = clock;
          v._confirmed = true;      // the verdict as it is, with no second look
          for (let i = 0; i < 200 && v._probe; i++) {
            const tier = v.renderer.qualityTier;
            const ms = tier === slow ? 2 * RATE : 1;
            v._probeFrame(clock === "cadence" ? Math.max(BEAT, ms) : ms);
            if (drawn.at(-1) !== v.renderer.qualityTier) drawn.push(v.renderer.qualityTier);
          }
          out.probe[`${kind} ${clock} ${slow}`] = {
            drawn, flown: v.qualityTier, measured: v.tierMeasured[kind] };
        }
      }
    }
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def js():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("slow", ["low", "medium", "high"])
@pytest.mark.parametrize("clock", ["queue", "cadence"])
@pytest.mark.parametrize("kind", ["glimpse", "witness"])
def test_the_probe_leaves_a_tier_that_misses_the_rate(js, kind, clock, slow):
    """A climb on the queue's clock rests on a prediction, from ratios that
    were measured on other cards and fields, and can land on a tier that is
    far over the rate. Nothing later puts that right: the governor steps back
    from its own climbs only. So the probe goes back to the tier below, which
    held, and says what that one measured."""
    order = js["order"]
    below = order[order.index(slow) - 1]
    got = js["probe"][f"{kind} {clock} {slow}"]
    assert got["drawn"] == order[:order.index(slow) + 1] + [below]
    assert got["flown"] == below
    assert got["measured"]["tier"] == below and got["measured"]["clock"] == clock
    assert got["measured"]["ms"] == pytest.approx(1 if clock == "queue" else 1000 / 60)
