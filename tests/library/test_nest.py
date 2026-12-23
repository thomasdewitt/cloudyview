"""A field with a finer one inside it (its nest), up to the renderers: what of
the two is kept, what is refused, and the commands' --nest-group. The renders
are tests/renderer/test_nested_light.py's."""

import importlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import cloudyview as cv

G = importlib.import_module("cloudyview.glimpse")
REPO = Path(__file__).resolve().parents[2]


def cloud(n, spacing, start, z, inside):
    """A field of n x n columns with cloud at the levels `inside`."""
    at = start + spacing * (np.arange(n) + 0.5)
    lwc = np.zeros((n, n, len(z)), np.float32)
    lwc[1:-1, 1:-1, inside] = 0.5
    return cv.CloudField(lwc=lwc, iwc=None, x=at, y=at, z=np.asarray(z, float))


def pair(nest_levels=slice(22, 28), start=400.0):
    """Cloud from 1 to 1.5 km in 1.6 km of air; a nest at a quarter of the
    spacing in its middle."""
    outer = cloud(16, 100.0, 0.0, 100.0 * (np.arange(30) + 0.5), slice(10, 15))
    nest = cloud(32, 25.0, start, 50.0 * (np.arange(60) + 0.5), nest_levels)
    return outer, nest


def test_the_field_keeps_every_height_its_nest_has_cloud_at():
    outer, nest = pair(slice(16, 50))              # 800 to 2500 m
    alone, _ = G.field_pair(outer, None)
    assert (alone.bmin[2], alone.bmax[2]) == (1000.0, 1500.0)
    level, fine = G.field_pair(outer, nest)
    assert (fine.bmin[2], fine.bmax[2]) == (800.0, 2500.0)
    assert (level.bmin[2], level.bmax[2]) == (800.0, 2500.0)
    assert level.sigma.shape[2] == level.z.size == 17
    np.testing.assert_array_equal(level.sigma[:, :, 2:7], alone.sigma)
    # A nest within the field's own cloud changes nothing of it.
    same, _ = G.field_pair(*pair())
    np.testing.assert_array_equal(same.sigma, alone.sigma)


def test_a_nest_that_is_not_inside_the_field_is_refused():
    outer, nest = pair(start=1000.0)               # to 1.8 km, of 1.6
    with pytest.raises(ValueError, match="must lie inside the field"):
        G.field_pair(outer, nest)
    # Out by less than a cell of the field, it is cut there.
    level, fine = G.field_pair(outer, pair(start=850.0)[1])
    assert fine.bmax[0] == 1650.0 and level.bmax[0] == 1600.0


def test_a_nest_that_hides_the_whole_field_is_refused():
    outer, _ = pair()
    fine = cloud(64, 25.0, 0.0, 50.0 * (np.arange(60) + 0.5), slice(20, 30))
    with pytest.raises(ValueError, match="render it on its own"):
        G.field_pair(outer, fine)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_browser_keeps_the_same_heights():
    rng = np.random.default_rng(5)
    cases = []
    for _ in range(200):
        n = int(rng.integers(2, 40))
        z = np.cumsum(rng.uniform(5.0, 200.0, n))
        lo = int(rng.integers(0, n - 1))
        hi = int(rng.integers(lo + 1, n))
        cover = np.sort(rng.uniform(z[0] - 200.0, z[-1] + 200.0, 2))
        cases.append((lo, hi, z.tolist(), cover.tolist()))
    js = """
      import { coverBand } from "%s";
      const cases = JSON.parse(process.argv[1]);
      console.log(JSON.stringify(cases.map(([lo, hi, z, cover]) => {
        const b = coverBand({ lo, hi }, z, cover);
        return [b.lo, b.hi];
      })));""" % (REPO / "web/soar/zcrop.js").as_uri()
    run = subprocess.run(["node", "--input-type=module", "-e", js,
                          json.dumps(cases)],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    ours = [list(G.cover_band(lo, hi, np.asarray(z), *cover))
            for lo, hi, z, cover in cases]
    assert json.loads(run.stdout) == ours
    assert any(o != [c[0], c[1]] for o, c in zip(ours, cases))


@pytest.mark.parametrize("name", ["glimpse", "witness", "behold"])
def test_the_commands_take_the_group_the_nest_is_in(monkeypatch, name):
    module = importlib.import_module(f"cloudyview.{name}")
    asked = {}
    monkeypatch.setattr(module, "main", lambda *a, **k: asked.update(k))
    monkeypatch.setattr("sys.argv", [name, "cloud.nc", "--nest-group", "fine"])
    module.cli()
    assert asked["nest_group"] == "fine"


@pytest.mark.parametrize("name", ["witness", "behold"])
def test_the_commands_render_both(monkeypatch, tmp_path, name):
    """The group's field is the nest of the picture and, for witness, of the
    light it is marched in."""
    module = importlib.import_module(f"cloudyview.{name}")
    fields, given = pair(), []
    monkeypatch.setattr(G, "_load_field", lambda path, **k: (
        fields[1] if k.get("dataset_group") == "fine" else fields[0]))

    def rendered(field, camera=None, *, nest=None, **options):
        given.append((field, nest))
        return cv.RadianceImage(np.ones((4, 4, 3), np.float32), None,
                                {"renderer": name})
    monkeypatch.setattr(module, name, rendered)
    if name == "witness":
        monkeypatch.setattr(module, "bake", lambda field, *, nest=None, **k:
                            given.append((field, nest)))
    module.cli(["cloud.nc", "-o", str(tmp_path / "out.png"),
                "--nest-group", "fine"])
    assert given and all(f is fields[0] and n is fields[1] for f, n in given)
    assert (tmp_path / "out.png").is_file()


@pytest.mark.parametrize("name", ["witness", "behold"])
def test_the_commands_refuse_what_describes_the_outer_field_alone(
        monkeypatch, name):
    module = importlib.import_module(f"cloudyview.{name}")
    monkeypatch.setattr(G, "_load_field", lambda *a, **k: pytest.fail("read"))
    for load, says in (({"ice": "ice.nc"}, "--ice-file"),
                       ({"coarsen": 2}, "--coarsen"),
                       ({"grid_spacing": {"x": 1.0}}, "--dx/--dy/--dz")):
        with pytest.raises((ValueError, SystemExit)) as failed:
            module.main("cloud.nc", nest_group="fine", load=load)
        assert says in str(failed.value) or failed.type is SystemExit
