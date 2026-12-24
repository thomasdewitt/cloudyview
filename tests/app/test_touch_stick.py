"""The touch stick (web/soar/camera.js `stick`, viewer/touch.js) flies as the
keys do: pushed all the way it is the key, part of the way it is that much of
it, and letting go of the controls lets go of it.

Needs node; no GPU.
"""
import json
import shutil
import subprocess

import pytest

from tests.conftest import REPO

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

SCRIPT = """
import { FlightCamera } from "%s/web/soar/camera.js";
const flown = (keys, stick, release = false) => {
  const camera = new FlightCamera([-1e6, -1e6, 0], [1e6, 1e6, 1e4], { start:
    { position: [0, 0, 0], azimuth: 37, elevation: -20 }, speed: 100 });
  const from = [...camera.position];
  for (const key of keys) camera.keys.add(key);
  camera.stick = stick;
  if (release) camera.release();
  const moved = camera.move(0.1);
  return { moved, by: camera.position.map((v, i) => v - from[i]) };
};
console.log(JSON.stringify({
  w: flown(["w"], [0, 0]), ahead: flown([], [0, 1]), half: flown([], [0, 0.5]),
  a: flown(["a"], [0, 0]), left: flown([], [-1, 0]),
  climbing: flown([" "], [0, 1]), space: flown([" "], [0, 0]),
  still: flown([], [0, 0]), released: flown(["w", " "], [0.6, 0.8], true),
}));
""" % REPO


@pytest.fixture(scope="module")
def flown():
    done = subprocess.run(["node", "--input-type=module", "-"], input=SCRIPT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_pushed_all_the_way_it_is_the_key(flown):
    assert flown["ahead"]["by"] == pytest.approx(flown["w"]["by"])
    assert flown["left"]["by"] == pytest.approx(flown["a"]["by"])
    assert sum(v * v for v in flown["w"]["by"]) ** 0.5 == pytest.approx(10.0)


def test_part_of_the_way_it_is_that_much(flown):
    assert flown["half"]["by"] == pytest.approx([v / 2 for v in flown["w"]["by"]])


def test_it_goes_together_with_the_keys(flown):
    assert flown["climbing"]["by"] == pytest.approx(
        [a + b for a, b in zip(flown["w"]["by"], flown["space"]["by"])])


def test_let_go_of_nothing_moves(flown):
    for held in ("still", "released"):
        assert flown[held] == {"moved": False, "by": [0, 0, 0]}
