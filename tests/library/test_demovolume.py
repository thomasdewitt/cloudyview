"""A demo's field on disk (cloudyview/soar/demovolume.py): written whole or
as bricks by the rule, read back to the half float either way, and named to
a lighting by the file the page downloads."""
import gzip
import json

import numpy as np
import pytest

from cloudyview.soar import demovolume as dv
from cloudyview.soar import fieldbricks as fb
from cloudyview.soar import lightfile


def write_gz(path, raw):
    with gzip.GzipFile(filename="", mode="wb", mtime=0,
                       fileobj=open(path, "wb")) as fh:
        fh.write(raw)
    return path.stat().st_size


def lumps(shape=(70, 52, 37)):
    rng = np.random.default_rng(3)
    s = np.zeros(shape, np.float16)
    s[5:20, 30:45, 3:12] = rng.random((15, 15, 9)) * 0.02 + 0.001
    s[-4:, -4:, -4:] = 0.01
    return s


def deck(shape=(70, 52, 37)):
    s = np.full(shape, 0.01, np.float16)
    s[:, :, :2] = 0
    return s


def volume_block(sigma, stored):
    return {"shape_xyz": list(sigma.shape), "format": "r16float",
            "compression": "gzip", **stored}


@pytest.mark.parametrize("field, bricks", [(lumps, True), (deck, False)])
def test_the_rule_picks_the_form_and_the_field_reads_back(tmp_path, field,
                                                          bricks):
    sigma = field()
    stored = dv.write(tmp_path, sigma, write_gz)
    assert ("bricks" in stored) is bricks
    volume = volume_block(sigma, stored)
    assert np.array_equal(dv.read(tmp_path, volume), sigma)
    held = dv.field_file(volume)
    assert held["file"] == (dv.ATLAS_FILE if bricks else dv.VOLUME_FILE)
    assert (tmp_path / held["file"]).stat().st_size == held["bytes"]
    assert not (tmp_path / (dv.VOLUME_FILE if bricks
                            else dv.ATLAS_FILE)).exists()
    if bricks:
        b = stored["bricks"]
        assert b["count"] == int(fb.occupancy(sigma).sum())
        assert b["index"]["shape_xyz"] == list(fb.brick_counts(sigma.shape))
        assert dv.download_bytes(volume) == b["bytes"] + b["index"]["bytes"]
    else:
        assert dv.download_bytes(volume) == stored["bytes"]


def test_either_form_can_be_asked_for(tmp_path):
    sigma = deck()
    stored = dv.write(tmp_path, sigma, write_gz, bricks=True)
    assert np.array_equal(
        dv.read(tmp_path, volume_block(sigma, stored)), sigma)


def test_a_link_is_not_written_through(tmp_path):
    published = tmp_path / "published.bin.gz"
    published.write_bytes(b"the site's file")
    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / dv.VOLUME_FILE).symlink_to(published)
    with pytest.raises(ValueError, match="is a link"):
        dv.write(demo, deck(), write_gz)
    assert published.read_bytes() == b"the site's file"


def test_a_wrong_brick_count_is_refused(tmp_path):
    sigma = lumps()
    stored = dv.write(tmp_path, sigma, write_gz)
    stored["bricks"]["count"] += 1
    with pytest.raises(ValueError, match="the index places"):
        dv.read(tmp_path, volume_block(sigma, stored))


def test_a_lighting_names_the_atlas_of_a_bricked_demo(tmp_path):
    sigma = lumps()
    stored = dv.write(tmp_path, sigma, write_gz)
    meta = {"schema": dv.SCHEMA, "id": "lumps",
            "volume": volume_block(sigma, stored)}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    files = lightfile.demo_files(tmp_path)
    b = stored["bricks"]
    assert files["ice"] is None
    assert files["volume"]["file"] == dv.ATLAS_FILE
    assert files["volume"]["bytes"] == b["bytes"]
    assert files["volume"]["bytes_uncompressed"] == b["bytes_uncompressed"]
    assert files["volume"]["crc32"] == lightfile.gzip_trailer(
        tmp_path / dv.ATLAS_FILE)["crc32"]


def test_a_linked_demo_directory_is_not_written_into(tmp_path):
    published = tmp_path / "published"
    published.mkdir()
    (published / "meta.json").write_text("{}")
    scratch = tmp_path / "scratch"
    scratch.symlink_to(published, target_is_directory=True)
    with pytest.raises(ValueError, match="writing here would write there"):
        dv.write(scratch, lumps(), write_gz)
    assert sorted(f.name for f in published.iterdir()) == ["meta.json"]
