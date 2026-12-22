"""The one line of messages (ui.js say and notice). What was asked for, or
what stopped it, is said at once. What goes on by itself, the quality
measured or witness's grid being filled, waits for the line that is up.

"Saved a … still." was never seen under witness: leaving the still fills the
grid again for the tier flown, and that message took its place."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    // A clock that moves when told to.
    let now = 0, timers = [], id = 0;
    globalThis.setTimeout = (f, ms) => {
      timers.push({ id: ++id, at: now + ms, f });
      return id;
    };
    globalThis.clearTimeout = (gone) => { timers = timers.filter((t) => t.id !== gone); };
    const pass = (seconds) => {
      const end = now + seconds * 1000;
      for (;;) {
        const next = timers.filter((t) => t.at <= end).sort((a, b) => a.at - b.at)[0];
        if (!next) break;
        timers = timers.filter((t) => t !== next);
        now = next.at;
        next.f();
      }
      now = end;
    };

    const { UI } = await import("SOAR/ui.js");
    const { MODES } = await import("SOAR/panels/modes.js");
    const { witnessing } = await import("SOAR/viewer/witnessing.js");
    const { autotier } = await import("SOAR/viewer/autotier.js");
    const fresh = () => {
      const shown = new Set();
      const ui = Object.create(UI.prototype);
      ui.toast = { textContent: "", classList: { add: (c) => shown.add(c),
                                                 remove: (c) => shown.delete(c) } };
      ui._toastUp = null;
      ui._notices = new Map();
      return { ui, up: () => (shown.has("show") ? ui.toast.textContent : null) };
    };
    const out = {};

    { // A witness still: the grid at full, "Saved", the grid at half.
      const { ui, up } = fresh();
      const renderer = { witnessActive: true, witness: { grid: { wanted: 1 } } };
      const slow = (divisor) => {
        renderer.witness.grid.wanted = divisor;
        witnessing._witnessGridEvent.call({ ui, renderer }, { state: "slow", divisor });
      };
      slow(1);
      out.still = [up()];
      pass(1);
      ui.say("Saved a still.", 3);
      out.still.push(up());
      pass(1);
      slow(2);
      out.still.push(up());
      pass(2);
      out.still.push(up());
      pass(4);
      out.still.push(up());
      // And where the grid is in place before its turn comes, nothing.
      ui.say("Saved a still.", 3);
      slow(2);
      renderer.witness.grid.wanted = null;
      pass(3);
      out.done = up();
    }
    { // The load's notes, then the quality, said twice before its turn.
      const { ui, up } = fresh();
      const quality = (line) => autotier._announceAutoTier.call({ ui }, line);
      ui.say("Flying without a flyer.", 9);
      quality("testing Max");
      quality("set to High");
      out.notes = [up()];
      pass(9);
      out.notes.push(up());
      // One of its own kind it does not wait for, and say waits for nothing.
      quality("set to Low");
      out.notes.push(up());
      ui.say("Screenshot failed.", 8);
      out.notes.push(up());
      pass(8);
      out.notes.push(up());
    }
    // The quality settled on, said in each mode.
    out.settled = {};
    for (const mode of Object.keys(MODES)) {
      const { ui, up } = fresh();
      ui.mode = mode;
      const viewer = Object.assign(Object.create(autotier), { ui });
      viewer._announceAutoTier(viewer._settledOn("high"));
      out.settled[mode] = up();
    }
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_a_notice_waits_for_the_line_that_is_up(out):
    full, saved, still_saved, half, gone = out["still"]
    assert "full resolution" in full and "half resolution" in half
    assert saved == still_saved == "Saved a still."
    assert gone is None and out["done"] is None
    assert out["notes"] == ["Flying without a flyer.", "Auto quality: set to High.",
                            "Auto quality: set to Low.", "Screenshot failed.", None]


def test_the_menu_is_pointed_at_where_it_has_the_row(out):
    """Only research's menu has Quality."""
    said = out["settled"]
    assert said.pop("research") == (
        "Auto quality: set to High — change any time in the menu.")
    assert said and set(said.values()) == {"Auto quality: set to High."}
