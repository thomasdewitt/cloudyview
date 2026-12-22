"""tools/prebake_demos.py --levels-only: heights for a demo baked without.

It writes volume.z_levels into meta.json from the source's own coordinate,
finding the levels whose box the demo has, and touches nothing else, so the
volume and a lighting made for it stay good.
"""

import json
import sys

import numpy as np
import pytest
from netCDF4 import Dataset

from cloudyview import levels
from tests.conftest import REPO

sys.path.insert(0, str(REPO / "tools"))
import prebake_demos  # noqa: E402

# Stretched, so that only one window of it has a given box.
SOURCE = 20.0 * 1.1 ** np.arange(12)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """A demo of levels 3 to 8 of the source, baked without heights."""
    with Dataset(tmp_path / "run.nc", "w") as ds:
        ds.createDimension("z", SOURCE.size)
        ds.createVariable("z", "f8", ("z",))[:] = SOURCE
    out = tmp_path / "demos" / "case"
    out.mkdir(parents=True)
    bottom, top = levels.box_z(SOURCE[3:9])
    meta = {"id": "case", "volume": {
        "shape_xyz": [4, 4, 6], "bmin": [0.0, 0.0, bottom],
        "bmax": [4.0, 4.0, top]}, "sun": {"azimuth": 1}}
    (out / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(prebake_demos, "DEMOS", [
        {"id": "case", "src": tmp_path, "liquid": ("run.nc", "qc")}])
    monkeypatch.setattr(prebake_demos, "OUT", tmp_path / "demos")
    return out / "meta.json", meta


def test_the_heights_are_the_sources_and_nothing_else_changes(demo):
    path, before = demo
    prebake_demos.write_levels_only(None)
    after = json.loads(path.read_text())
    np.testing.assert_allclose(after["volume"].pop("z_levels"), SOURCE[3:9],
                               rtol=1e-12)
    assert after == before


def test_a_box_the_source_has_not_is_refused(demo):
    path, meta = demo
    meta["volume"]["bmax"][2] += 5.0
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no 6 levels of the source"):
        prebake_demos.write_levels_only(None)
    assert json.loads(path.read_text()) == meta


def test_a_link_into_another_set_is_not_written_through(demo, tmp_path):
    path, _ = demo
    real = tmp_path / "published.json"
    path.rename(real)
    path.symlink_to(real)
    before = real.read_text()
    with pytest.raises(ValueError, match="link"):
        prebake_demos.write_levels_only(None)
    assert real.read_text() == before
