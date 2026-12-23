"""A demo has one format, and both hosts refuse any other.

A demo of an earlier format can be drawn wrong without an error: levels at
the wrong heights, a share of ice in the wrong voxels. So its schema is read
before anything else of it.
"""

import json
import shutil
import subprocess

import pytest

from cloudyview.soar import demovolume
from tests.conftest import REPO

SOAR = REPO / "web" / "soar"
DEMOS = sorted((SOAR / "demos").glob("*/meta.json"))
EARLIER = "cloudyview.web.demo.v5"

_JS = """
    const SC = await import("SOAR/scene.js");
    const K = await import("SOAR/constants.js");
    // A device nothing may be asked of: a refusal costs no memory.
    const device = new Proxy({}, { get(_, key) {
      throw new Error("the card was asked for " + String(key)); } });
    const said = (promise) => promise.then(() => null, (err) => err.message);
    const asked = [];
    globalThis.fetch = async (url, options) => {
      asked.push([url, options?.cache ?? null]);
      return { json: async () => ({ schema: "EARLIER", id: "old" }) };
    };
    const out = { schema: K.DEMO_SCHEMA, asked,
      old: await said(SC.loadDemoScene(device, "/demos/old", async () => null)),
      ice: await said(SC.loadDemoShares(device, {
        kind: "demo", shape: [9, 8, 5], rain: null,
        ice: { url: "/ice", shape: [9, 8, 5], voxelsPerValue: 2 } })),
      address: SC.demoFile("/demos/a", "volume.bin.gz") };
    const none = Object.create(SC.Scene.prototype);
    Object.assign(none, { prebaked: true, sharesSource: null, sharesTexture: null });
    out.liquid = { has: none.hasIce, note: none.iceNote };
    console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def page():
    if shutil.which("node") is None:
        pytest.skip("needs node")
    code = _JS.replace("SOAR", SOAR.as_posix()).replace("EARLIER", EARLIER)
    proc = subprocess.run(["node", "--input-type=module", "-e", code],
                          capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout)


def test_both_hosts_name_one_format(page):
    assert page["schema"] == demovolume.SCHEMA


def test_the_page_refuses_another_before_it_fetches_or_allocates(page):
    assert EARLIER in page["old"] and "prebake_demos.py" in page["old"]
    # Revalidated: a cached meta.json of the last format would be refused.
    assert page["asked"] == [["/demos/old/meta.json", "no-cache"]]


def test_a_demo_s_files_are_fetched_under_their_format(page):
    assert page["address"] == f"/demos/a/volume.bin.gz?v={demovolume.SCHEMA}"


def test_an_ice_file_of_another_shape_is_refused(page):
    assert "--shares-only" in page["ice"]


def test_a_field_without_ice_says_so(page):
    assert page["liquid"]["has"] is False
    assert "liquid only" in page["liquid"]["note"]


def test_python_refuses_another(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"schema": EARLIER}))
    with pytest.raises(ValueError, match="prebake_demos.py"):
        demovolume.read_meta(tmp_path)


@pytest.mark.skipif(not DEMOS, reason="the demo set is not here")
@pytest.mark.parametrize("path", DEMOS, ids=lambda p: p.parent.name)
def test_a_demo_here_is_of_this_format(path):
    meta = demovolume.read_meta(path.parent)
    volume = meta["volume"]
    assert len(volume["z_levels"]) == volume["shape_xyz"][2]
    assert isinstance(meta["periodic"], bool) and meta["surface"] in ("ocean", "city")
