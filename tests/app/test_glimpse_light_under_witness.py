"""What glimpse draws with, its quick light, is let go while witness draws,
and made again before glimpse's first frame on the way back
(viewer/witnessing.js _showGlimpse), with witness's frames going on meanwhile.
On the largest fields it is most of a gigabyte that witness needs, and on an
integrated card its making takes long enough for a picture that stood still to
look like a crash."""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def _node(src):
    proc = subprocess.run(["node", "--input-type=module", "-e", src],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


_VIEWER_JS = textwrap.dedent("""
    import { witnessing } from "%s";

    globalThis.location = { search: "" };
    function viewer({ fail = false, during = () => {} } = {}) {
      const log = [];
      const self = Object.create(witnessing);
      const r = {
        _kind: "witness", quick: null,
        get rendererKind() { return this._kind; },
        get witnessActive() { return this._kind === "witness"; },
        device: { queue: { onSubmittedWorkDone: async () => log.push("done on the card") } },
        async lightGlimpse(view, { onProgress }) {
          log.push("light");
          await this.shared(onProgress);
          this.quick = {};
          log.push("lit");
        },
        async shared(onProgress) {
          if (fail) throw new Error("no pipeline");
          for (const share of [0.252, 0.254, 0.5, 1]) {
            await null;
            during(self, share);
            onProgress(share);
          }
        },
        setQuick() { this.quick = null; log.push("release"); },
        setRendererKind(kind) { this._kind = kind; log.push(`draw ${kind}`); },
      };
      Object.assign(self, {
        scene: {}, renderer: r, _capturing: false,
        _preparingGlimpse: null, _autoTier: true,
        ui: { say: (m) => log.push(`say ${m}`) },
        _viewKwargs: () => ({}), _beginAutoTier: () => log.push("probe"),
        _wake: () => {},
      });
      return { self, log };
    }
    const out = {};
    {
      const { self, log } = viewer();
      await self._showGlimpse();
      out.back = { log: [...log], held: self.renderer.quick !== null,
                   preparing: self._preparingGlimpse !== null };
      log.length = 0;
      self._showRenderer("witness");
      out.away = { log, held: self.renderer.quick !== null };
    }
    {
      const { self, log } = viewer({ fail: true });
      try { await self._showGlimpse(); out.failed = "drawn"; }
      catch (err) { out.failed = err.message; }
      out.failedState = { log, kind: self.renderer.rendererKind,
                          held: self.renderer.quick !== null,
                          preparing: self._preparingGlimpse !== null };
    }
    {
      // A still owns the card: nothing to share it with, and its own words.
      const { self, log } = viewer();
      self._capturing = true;
      await self._prepareGlimpse();
      out.still = log;
    }
    {
      // Asked for twice, the second while the first light is on its way.
      const { self, log } = viewer();
      const first = self._showGlimpse();
      const early = self.renderer.rendererKind;
      await Promise.all([first, self._showGlimpse()]);
      out.twice = { log, early };
    }
    for (const at of ["making", "made"]) {
      // A still begun while the light is made, over before it is or after:
      // it lets it go as it ends, witness being what is flown.
      let asked = false, end;
      const still = (v) => {
        asked = true;
        v._capturing = true;
        v._capture = { ended: new Promise((resolve) => { end = resolve; }) };
        v._wake = () => {};
      };
      const over = (v, log) => {
        v.renderer.setQuick(null);
        v._capturing = false;
        v._capture = null;
        log.push("still over");
        end();
      };
      const { self, log } = viewer({ during: (v, share) => {
        if (!asked && share > 0.3) still(v);
        if (at === "making" && share === 1 && v._capture) over(v, log);
      } });
      const shown = self._showGlimpse();
      if (at === "made") {
        await new Promise((ok) => setTimeout(ok, 20));
        log.push(`${self.renderer.rendererKind} under the still`);
        over(self, log);
      }
      await shown;
      out[`still ${at}`] = { log, held: self.renderer.quick !== null };
    }
    for (const [name, other] of [["left", false], ["leftByOne", true]]) {
      // No longer wanted by who asked, a quarter of the way; and by one of two.
      let wanted = true;
      const { self, log } = viewer({ during: (_, share) => { wanted = share < 0.3; } });
      const asks = [self._showGlimpse(() => wanted)];
      if (other) asks.push(self._showGlimpse());
      await Promise.all(asks);
      out[name] = { log, kind: self.renderer.rendererKind, held: self.renderer.quick !== null,
                    preparing: self._preparingGlimpse !== null };
    }
    {
      // Another field meanwhile, which is lit by its own load.
      const { self, log } = viewer({ during: (v, share) => { if (share > 0.3) v.scene = {}; } });
      await self._showGlimpse();
      out.nextField = { log, held: self.renderer.quick !== null };
    }
    process.stdout.write(JSON.stringify(out));
""")


@pytest.fixture(scope="module")
def viewer():
    return _node(_VIEWER_JS % (SOAR / "viewer" / "witnessing.js").as_posix())


def test_glimpse_is_lit_before_its_first_frame(viewer):
    back = viewer["back"]
    assert back["log"] == [
        "say Preparing Glimpse…", "light",
        "say Preparing Glimpse… (25%)",
        "say Preparing Glimpse… (50%)",
        "say Preparing Glimpse…",
        "lit", "done on the card", "draw glimpse", "probe"]
    assert back["held"] is True and back["preparing"] is False


def test_witness_lets_the_light_go_once_it_is_drawing(viewer):
    away = viewer["away"]
    assert away["log"] == ["draw witness", "release", "probe"]
    assert away["held"] is False


def test_a_light_that_cannot_be_made_leaves_witness_drawing(viewer):
    assert viewer["failed"] == "no pipeline"
    state = viewer["failedState"]
    assert state["kind"] == "witness"
    assert state["held"] is False and state["preparing"] is False
    assert "draw glimpse" not in state["log"]


def test_a_still_says_nothing_of_it(viewer):
    assert viewer["still"] == ["light", "lit", "done on the card"]


def test_a_second_ask_waits_for_the_first(viewer):
    """One light, and glimpse not shown twice, nor before it is made."""
    log = viewer["twice"]["log"]
    assert viewer["twice"]["early"] == "witness"
    assert log.count("light") == log.count("draw glimpse") == 1
    assert log.index("lit") < log.index("draw glimpse")


@pytest.mark.parametrize("at", ["making", "made"])
def test_a_still_meanwhile_is_waited_for_and_the_light_made_again(viewer, at):
    """The still has the renderer until it ends, and the change comes after
    it, in a light that is there."""
    got = viewer[f"still {at}"]
    log = got["log"]
    assert log.count("draw glimpse") == 1
    assert log.index("still over") < log.index("draw glimpse")
    assert "glimpse under the still" not in log
    assert got["held"] is True


def test_a_light_nobody_wants_any_more_is_left(viewer):
    """A visitor back in a mode with the choice keeps witness; where another
    still waits for glimpse, it comes."""
    left = viewer["left"]
    assert left["kind"] == "witness" and left["held"] is False
    assert left["preparing"] is False
    assert "lit" not in left["log"] and "(50%)" not in "".join(left["log"])
    both = viewer["leftByOne"]
    assert both["kind"] == "glimpse" and both["held"] is True
    assert both["log"].count("draw glimpse") == 1
    assert both["log"].count("light") == 1, "one light, not begun again"


def test_a_light_left_for_another_field_touches_nothing_of_its(viewer):
    assert not {"lit", "release", "draw glimpse"} & set(viewer["nextField"]["log"])
