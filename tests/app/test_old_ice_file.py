"""A demo whose ice file is from before the ice was stored one value per block
of voxels. Its file cannot be placed on the field, so the app says so in
plain words wherever the ice is wanted, and goes on flying: ice detection
stays off, and witness and behold refuse the demo. None of them goes on as
if the field were all liquid."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    import { Scene, loadDemoIceVolume } from "SOAR/scene.js";
    import { witnessProblem } from "SOAR/witnessscreen.js";
    import { ice } from "SOAR/viewer/ice.js";
    import { witnessing } from "SOAR/viewer/witnessing.js";
    import { beholding } from "SOAR/viewer/beholding.js";

    const demo = { kind: "demo", format: "r8unorm", shape: [8, 8, 4],
                   iceShape: [4, 4, 2], voxelsPerValue: 2 };
    const sources = {
      old: { ...demo, iceShape: null, voxelsPerValue: null },
      // …and one that names a ready-made lighting all the same.
      oldLit: { ...demo, iceShape: null, voxelsPerValue: null },
      now: demo,
      none: null,
      // A file somebody dropped has no block to be out of date.
      dropped: { kind: "file" },
      // Damaged, not old: said when it is read, as before.
      damaged: { ...demo, iceShape: null },
    };
    const out = {};
    for (const [name, iceSource] of Object.entries(sources)) {
      const scene = new Scene({}, { shape: [8, 8, 4], bmin: [0, 0, 0],
        bmax: [8, 8, 4], zLevels: [0.5, 1.5, 2.5, 3.5], prebaked: true,
        iceSource, iceTexture: null,
        // Read at all, this block throws: it is no format the viewer knows.
        demoMeta: name === "oldLit" ? { lights: [{ format: "unread" }] } : null });
      const said = [], read = [], errors = [];
      console.error = (err) => errors.push(String(err));
      const viewer = Object.assign(
        Object.create(Object.defineProperties({}, {
          ...Object.getOwnPropertyDescriptors(ice),
          ...Object.getOwnPropertyDescriptors(witnessing),
          ...Object.getOwnPropertyDescriptors(beholding) })), {
          scene, iceModeOn: false, _iceRequest: 0, _iceLoadingFor: null,
          device: { limits: { maxStorageBufferBindingSize: 2 ** 30 } },
          renderer: { rendererKind: "glimpse", witness: null, periodic: true },
          ui: { say: (message) => said.push(message) },
          openSunScreen: () => said.push("the sun screen opened"),
          readIceFraction: async () => { read.push(name); throw new Error("stop here"); },
        });
      await viewer.toggleIceMode();
      const onI = said.splice(0);
      viewer.toggleRenderer();
      await new Promise((resolve) => setTimeout(resolve, 0));
      out[name] = {
        has: scene.hasIce, available: scene.iceAvailable, note: scene.iceNote,
        witness: witnessProblem(scene), behold: viewer.beholdProblem([320, 180]),
        onI, picked: said, read, errors, on: viewer.iceModeOn,
        kind: viewer.renderer.rendererKind,
      };
    }
    out.loader = await loadDemoIceVolume({}, sources.old).then(
      () => "uploaded", (err) => err.message);
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def said():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_posix())],
        capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout)


def test_an_old_ice_file_is_said_plainly_and_nothing_is_read(said):
    old = said["old"]
    assert "older format" in old["note"] and "unavailable" in old["note"]
    assert old["onI"] == [old["note"]], "I must say the same as the menu"
    assert old["read"] == [] and old["on"] is False
    # The words are for whoever is flying, not for whoever makes the demos.
    for words in (old["note"], old["witness"], old["behold"]):
        assert "older format" in words
        assert "tools/" not in words and "voxel" not in words


def test_witness_and_behold_refuse_it_before_any_work(said):
    old = said["old"]
    assert old["has"] is True and old["available"] is False
    # The menu's row says it at once: no sun to choose for a lighting that
    # cannot be made.
    assert old["picked"] == [f"Not switched to witness: {old['witness']}"]
    assert old["kind"] == "glimpse"
    # A fact about the demo, not something that went wrong in the page.
    assert old["errors"] == []
    assert said["oldLit"]["picked"] == old["picked"], "before its lighting is looked at"


def test_the_loader_still_refuses_the_file_itself(said):
    assert "prebake_demos.py --ice-only" in said["loader"]


@pytest.mark.parametrize("name", ["now", "dropped", "damaged"])
def test_other_ice_is_read_as_before(said, name):
    got = said[name]
    assert got["has"] and got["available"] and got["note"] is None
    assert got["witness"] is None and got["behold"] is None
    assert got["read"] == [name]
    assert got["picked"] == ["the sun screen opened"]


def test_a_field_without_ice_keeps_its_own_words(said):
    none = said["none"]
    assert not none["has"] and not none["available"]
    assert "liquid only" in none["note"] and none["onI"] == [none["note"]]
    assert none["witness"] is None and none["behold"] is None
