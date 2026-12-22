"""web/soar/batches.js: the size of the photon walk's and the path tracer's
batches, on cards of every speed, so that none runs into the 2 s a driver
gives one job; and cloudyview/soar/batches.py, its twin."""

import json
import random
import shutil
import subprocess

import pytest

from cloudyview.soar import batches
from tests.conftest import REPO

WEB = REPO / "web" / "soar"
LIMIT_S = 2.0

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def _told():
    """Times no card gave, from a microsecond to a second."""
    rng = random.Random(1)
    return [{"budget": budget, "most": most, "rounds": [
                [[10 ** rng.uniform(-6, 0), k < 9] for k in range(14)]
                for _ in range(4)]}
            for budget in (0.1, 0.25) for most in (64, 8192, 1 << 20)]


TOLD = _told()

_JS = """
    const { BatchSize, DISPATCHES_MOST, FIRST_LANES, GROWTH } =
      await import("SOAR/batches.js");
    const { BUDGET_S, DEFAULT_LANES, WORKGROUP } = await import("SOAR/pathtracer.js");
    const { STEPS } = await import("SOAR/lightbake.js");
    const size = (o = {}) => new BatchSize({
      budgetS: BUDGET_S, lanesMost: DEFAULT_LANES, workgroup: WORKGROUP,
      stepsMost: STEPS, ...o });
    const now = (b) => [b.lanes, b.steps, b.dispatches];

    // A card that moves `rate` lanes one step a second, in clear air as on a
    // Radeon 610M: a lane's first step all but free, the second a third of the
    // rest. From `cloud` steps on each costs four times as much. Its lanes come
    // to rest after `life` steps (a round of ten batches or more), but for a
    // thousandth that fly as long again.
    const run = (rate, { rounds = 3, life = Math.max(2000, 1e-6 * rate),
                         cloud = 150 } = {}) => {
      const cost = (had) => (had === 0 ? 0 : had === 1 ? 0.3 : had < cloud ? 1 : 4) *
                            (had < life ? 1 : had < 2 * life ? 1e-3 : 0);
      const batch = size();
      const all = [];
      for (let r = 0; r < rounds; r++) {
        batch.beginRound();
        const round = [];
        let begun = [[batch.lanes, 0]];        // lanes, steps each has had
        let flying = true;
        while (begun.some(([, had]) => had < 2 * life)) {
          let work = 0;
          for (const lanes of begun) {
            const until = Math.min(lanes[1] + batch.steps * batch.dispatches, 2 * life);
            for (; lanes[1] < until; lanes[1]++) work += lanes[0] * cost(lanes[1]);
          }
          const seconds = 2e-3 + work / rate;
          round.push({ lanes: batch.lanes, steps: batch.steps,
                       dispatches: batch.dispatches, seconds });
          flying = begun.every(([, had]) => had < life);
          const had = batch.lanes;
          batch.took(seconds, flying);
          if (batch.lanes > had) begun.push([batch.lanes - had, 0]);
        }
        all.push(round);
      }
      return all;
    };
    const out = { BUDGET_S, DEFAULT_LANES, DISPATCHES_MOST, FIRST_LANES, GROWTH, STEPS,
                  cards: {} };
    for (const rate of [3e5, 3e6, 1.5e7, 1e8, 1e9, 1e10, 1e11]) out.cards[rate] = run(rate);
    // Fewer photons than lanes: some at rest from the first batch on.
    {
      const batch = size();
      out.few = [];
      for (let r = 0; r < 8; r++) {
        batch.beginRound();
        out.few.push(now(batch));
        for (let k = 0; k < 6; k++) batch.took(k ? 1e-5 : 1e-3, false);
      }
    }
    // Told these times, round by round: the sizes it answers with.
    out.told = TOLD.map(({ budget, most, rounds }) => {
      const batch = size({ budgetS: budget, lanesMost: most });
      return rounds.map((round) => {
        batch.beginRound();
        return [now(batch), ...round.map(([seconds, flying]) => {
          batch.took(seconds, flying);
          return now(batch);
        })];
      });
    });
    out.wrong = [{ budgetS: 0 }, { lanesMost: 0 }, { lanesMost: 100 },
                 { stepsMost: 0 }, { stepsMost: 1.5 }].map((o) => {
      try { size(o); return null; } catch (err) { return err.message; }
    });
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out():
    js = _JS.replace("SOAR", WEB.as_uri()).replace("TOLD", json.dumps(TOLD))
    done = subprocess.run(["node", "--input-type=module", "-e", js],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_first_batch_is_one_dispatch_of_few_lanes(out):
    for rounds in out["cards"].values():
        assert rounds[0][0]["lanes"] == out["FIRST_LANES"] < out["DEFAULT_LANES"] / 100
        assert rounds[0][0]["dispatches"] == 1
        assert all(r[0]["steps"] == out["STEPS"] for r in rounds)


def test_no_batch_comes_near_the_limit(out):
    """Down to a card ten times slower than a Radeon 610M, which moves some
    3 million lanes a step in a second in clear air."""
    for rate, rounds in out["cards"].items():
        longest = max(b["seconds"] for r in rounds for b in r)
        assert longest < LIMIT_S / 2, (rate, longest)


def test_lanes_grown_dearer_take_fewer_steps(out):
    """In cloud, four times the cost: back to the budget in a batch or two, and
    the round after has fewer lanes."""
    for rate in ("15000000", "100000000"):
        for r in out["cards"][rate]:
            over = [b["seconds"] > 1.5 * out["BUDGET_S"] for b in r]
            assert sum(over) <= 4, (rate, sum(over))
            assert min(b["steps"] for b in r) < out["STEPS"]
        assert out["cards"][rate][1][0]["lanes"] < out["cards"][rate][0][-1]["lanes"]


def test_a_weak_card_stays_at_the_lanes_it_can_carry(out):
    for rate, rounds in out["cards"].items():
        most = max(b["lanes"] for r in rounds for b in r)
        carries = float(rate) * out["BUDGET_S"] / out["STEPS"]
        if carries < out["DEFAULT_LANES"] / 2:
            assert most < 2 * max(carries, out["FIRST_LANES"]), rate
        elif carries > 2 * out["DEFAULT_LANES"]:
            assert most == out["DEFAULT_LANES"], rate


def test_a_fast_card_soon_has_batches_of_the_budget(out):
    rounds = out["cards"]["100000000000"]
    reached = next(k for k, b in enumerate(rounds[0])
                   if b["seconds"] > out["BUDGET_S"] / 2)
    assert reached <= 8
    for later in rounds[1:]:        # and the rounds after it begin there
        assert out["BUDGET_S"] / 2 < later[0]["seconds"] < 2 * out["BUDGET_S"]


def test_a_round_does_not_begin_at_the_size_of_the_last_one_s_tail(out):
    for rounds in out["cards"].values():
        for before, after in zip(rounds, rounds[1:]):
            assert before[-1]["dispatches"] > after[0]["dispatches"]


def test_a_batch_adds_lanes_until_all_fly_and_then_dispatches(out):
    for rounds in out["cards"].values():
        for a, b in zip(rounds[0], rounds[0][1:]):
            assert b["lanes"] >= a["lanes"]
            assert b["lanes"] * b["steps"] * b["dispatches"] <= (
                out["GROWTH"] * a["lanes"] * a["steps"] * a["dispatches"])
            assert b["dispatches"] == 1 or b["steps"] == out["STEPS"]


def test_rounds_of_few_photons_climb_from_one_to_the_next(out):
    """Their lanes rest too soon for more to be added; the dispatches climb."""
    assert out["few"][0] == [out["FIRST_LANES"], out["STEPS"], 1]
    assert [d for _, _, d in out["few"]] == [4 ** r for r in range(7)] + [
        out["DISPATCHES_MOST"]]


def test_python_s_sizes_are_the_same(out):
    for name in ("DISPATCHES_MOST", "FIRST_LANES", "GROWTH"):
        assert getattr(batches, name) == out[name]
    for told, theirs in zip(TOLD, out["told"], strict=True):
        batch = batches.BatchSize(budget_s=told["budget"],
                                  lanes_most=told["most"], workgroup=64,
                                  steps_most=out["STEPS"])
        ours = []
        for times in told["rounds"]:
            batch.begin_round()
            sizes = [[batch.lanes, batch.steps, batch.dispatches]]
            for seconds, flying in times:
                batch.took(seconds, flying)
                sizes.append([batch.lanes, batch.steps, batch.dispatches])
            ours.append(sizes)
        assert ours == theirs


def test_what_is_no_budget_or_no_whole_workgroup_is_refused(out):
    assert all(out["wrong"]), out["wrong"]
    for budget_s, lanes_most, steps in ((0, 64, 32), (0.1, 0, 32), (0.1, 100, 32),
                                        (0.1, 64, 0), (0.1, 64, 1.5)):
        with pytest.raises(ValueError):
            batches.BatchSize(budget_s=budget_s, lanes_most=lanes_most,
                              workgroup=64, steps_most=steps)
