"""Which fields a lighting from a file is taken for (lightmarch.js
requireField).

A field on the device keeps its levels' heights only where they are uneven; a
light file has the heights its demo's meta.json names, even ones too. The
coarse Utah and the coarse marine congestus name even heights, and their
ready-made lightings were refused as "made for another field" in the page
(2026-12-20, the first lightings made for such a demo)."""

import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

SOAR = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

_JS = """
    const { requireField } = await import("SOAR/lightmarch.js");
    const even = [35, 55, 75, 95];
    const uneven = [20, 60, 107, 180];
    const box = { shape: [8, 8, 4], bmin: [0, 0, 25], bmax: [160, 160, 105],
                  periodic: true };
    const light = (zLevels) => ({ ...box, hasIce: false, hasRain: false, zLevels });
    const field = (zLevels) => ({ ...box, zLevels,
      shares: { view: null, ice: false, rain: false }, nested: false });
    const taken = (l, f) => {
      try { requireField(l, f); return true; } catch (e) { return e.message; }
    };
    console.log(JSON.stringify({
      evenOnBoth: taken(light(even), field(null)),
      noneOnBoth: taken(light(null), field(null)),
      unevenOnBoth: taken(light(uneven), field(uneven)),
      unevenLightEvenField: taken(light(uneven), field(null)),
      evenLightUnevenField: taken(light(even), field(uneven)),
      otherUneven: taken(light(uneven), field([20, 60, 108, 180])),
      nestedField: taken(light(even), { ...field(null), nested: true }),
      otherBox: taken(light(even), { ...field(null), bmax: [160, 160, 106] }),
    }));
"""


@pytest.fixture(scope="module")
def out():
    run = subprocess.run(
        ["node", "--input-type=module", "-e", _JS.replace("SOAR", SOAR.as_uri())],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_even_heights_in_the_file_fit_a_field_that_keeps_none(out):
    assert out["evenOnBoth"] is True
    assert out["noneOnBoth"] is True
    assert out["unevenOnBoth"] is True


def test_other_levels_or_another_box_are_refused(out):
    for case in ("unevenLightEvenField", "evenLightUnevenField", "otherUneven",
                 "otherBox", "nestedField"):
        assert "made for another field" in out[case], case
