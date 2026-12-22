"""A soar demo on disk: its meta.json, and its cloud field, every voxel of it
or its bricks that hold cloud.

There is one format, SCHEMA, which meta.json names; read_meta refuses any
other, as the page does (web/soar/scene.js loadDemoScene). The `volume` block
says the field's shape and box either way. Stored whole, it names
`volume.bin.gz`: the field's half floats in C order, x outermost. Stored as
bricks (fieldbricks.py), it has no file of its own and a `bricks` block
instead:

    "bricks": {"voxels": 16, "file": "bricks.bin.gz",
               "atlas_shape_xyz": [...], "count": n, "used": share,
               "bytes": ..., "bytes_uncompressed": ...,
               "index": {"file": "brick-index.bin.gz", "shape_xyz": [...],
                         "format": "r32uint",
                         "bytes": ..., "bytes_uncompressed": ...}}

`bricks.bin.gz` is the atlas as the card takes it, half floats in C order,
and `brick-index.bin.gz` one little-endian uint32 a brick, C order: the two
textures fieldbricks.pack makes, so the page uploads them as they lie.
`volume.compression` covers both. Which form a field takes is
fieldbricks.store_as_bricks' rule on the share of its bricks that hold
extinction, the rule the renderers use for a field they are handed whole.

The file a lighting names as its demo's field (lightfile.demo_files) and the
size the landing page quotes are the downloaded ones: field_file, and
download_bytes.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from . import fieldbricks

# Changes when a file of the set changes its meaning: the page fetches the files
# under it, so a new one is a new address to every cache. constants.js
# DEMO_SCHEMA is the page's copy.
SCHEMA = "cloudyview.web.demo.v6"

VOLUME_FILE = "volume.bin.gz"
ATLAS_FILE = "bricks.bin.gz"
INDEX_FILE = "brick-index.bin.gz"


def read_meta(demo_dir: Path) -> dict:
    """The demo's meta.json, of the one format there is."""
    path = Path(demo_dir) / "meta.json"
    meta = json.loads(path.read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path} is a demo of schema {meta.get('schema')!r}; "
                         f"this cloudyview reads {SCHEMA}. Make the demo again "
                         "with tools/prebake_demos.py.")
    return meta


def field_file(volume: dict) -> dict:
    """The block naming the file that holds the field's extinction: the
    `bricks` block of a field stored as bricks, else `volume` itself."""
    return volume["bricks"] if "bricks" in volume else volume


def download_bytes(volume: dict) -> int:
    """What the page downloads to have the field."""
    if "bricks" not in volume:
        return int(volume["bytes"])
    return int(volume["bricks"]["bytes"]) + int(
        volume["bricks"]["index"]["bytes"])


def refuse_links(demo_dir: Path) -> None:
    """Raise if the demo's directory is a link. A scratch demo set is often
    links into the published one, and a file written into a linked directory
    lands in the directory it points at."""
    demo_dir = Path(demo_dir)
    if demo_dir.is_symlink():
        raise ValueError(f"{demo_dir} is a link to {demo_dir.resolve()}; "
                         "writing here would write there. Make it a "
                         "directory of its own first.")


def _fresh(path: Path) -> Path:
    # The same for one file: writing to a link writes the file it points at.
    if path.is_symlink():
        raise ValueError(f"{path} is a link to {path.resolve()}; writing it "
                         "would overwrite that file. Remove the link first.")
    return path


def write(out: Path, sigma: np.ndarray, write_gz, bricks=None) -> dict:
    """Write the field `sigma` (float16, (nx, ny, nz)) into the demo
    directory `out`, whole or as bricks by the rule (`bricks` True or False
    says which instead), and return the entries of meta.json's `volume`
    block that say how: {file, bytes, bytes_uncompressed} or {bricks}.
    `write_gz(path, raw)` writes one gzip file and returns its size. A file
    of the other form already there is left, and no longer named."""
    out = Path(out)
    refuse_links(out)
    sigma = np.ascontiguousarray(sigma, np.float16)
    used = fieldbricks.occupancy(sigma)
    share = float(used.mean())
    if bricks is None:
        bricks = fieldbricks.store_as_bricks(share)
    if not bricks:
        raw = sigma.tobytes()
        return {"file": VOLUME_FILE,
                "bytes": int(write_gz(_fresh(out / VOLUME_FILE), raw)),
                "bytes_uncompressed": len(raw)}
    atlas, index = fieldbricks.pack(sigma, used)
    raw = np.ascontiguousarray(atlas, "<f2").tobytes()
    raw_index = np.ascontiguousarray(index, "<u4").tobytes()
    return {"bricks": {
        "voxels": fieldbricks.BRICK_VOXELS,
        "file": ATLAS_FILE,
        "atlas_shape_xyz": [int(n) for n in atlas.shape],
        "count": int(used.sum()),
        "used": share,
        "bytes": int(write_gz(_fresh(out / ATLAS_FILE), raw)),
        "bytes_uncompressed": len(raw),
        "index": {"file": INDEX_FILE,
                  "shape_xyz": [int(n) for n in index.shape],
                  "format": "r32uint",
                  "bytes": int(write_gz(_fresh(out / INDEX_FILE), raw_index)),
                  "bytes_uncompressed": len(raw_index)},
    }}


def _unzip(path: Path, block: dict) -> bytes:
    raw = gzip.decompress(path.read_bytes())
    if len(raw) != block["bytes_uncompressed"]:
        raise ValueError(f"{path} unpacks to {len(raw)} bytes; meta.json "
                         f"says {block['bytes_uncompressed']}")
    return raw


def read(demo_dir: Path, volume: dict) -> np.ndarray:
    """The demo's extinction, float16 (nx, ny, nz), from the files its
    `volume` block names: the half floats the page is served."""
    demo_dir = Path(demo_dir)
    if volume["format"] != "r16float" or volume["compression"] != "gzip":
        raise ValueError(f"{demo_dir}: the volume is {volume['format']}/"
                         f"{volume['compression']}, not r16float/gzip")
    shape = tuple(int(v) for v in volume["shape_xyz"])
    if "bricks" not in volume:
        raw = _unzip(demo_dir / volume["file"], volume)
        return np.frombuffer(raw, "<f2").reshape(shape)
    b = volume["bricks"]
    if b["voxels"] != fieldbricks.BRICK_VOXELS:
        raise ValueError(f"{demo_dir}: bricks of {b['voxels']} voxels; this "
                         f"reads bricks of {fieldbricks.BRICK_VOXELS}")
    if b["index"]["format"] != "r32uint":
        raise ValueError(f"{demo_dir}: the brick index is "
                         f"{b['index']['format']}, not r32uint")
    atlas = np.frombuffer(_unzip(demo_dir / b["file"], b),
                          "<f2").reshape(b["atlas_shape_xyz"])
    index = np.frombuffer(_unzip(demo_dir / b["index"]["file"], b["index"]),
                          "<u4").reshape(b["index"]["shape_xyz"])
    if int((index != fieldbricks.EMPTY).sum()) != b["count"]:
        raise ValueError(f"{demo_dir}: the index places "
                         f"{int((index != fieldbricks.EMPTY).sum())} bricks; "
                         f"meta.json says {b['count']}")
    return fieldbricks.unpack(atlas, index, shape)
