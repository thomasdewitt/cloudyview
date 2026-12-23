"""witness's light as soar reads it: one gzipped file holding what the
march's textures and buffers are made from, and nothing more.

A BakedLight (lightbake.py) keeps the flux in full precision with the
standard errors the bake measured and the air's radiance by direction. The
march (lightmarch.py LightMarcher) reads less: the flux over the sun's
luminance in half precision; the light the air scatters, J
(lightmarch.air_scattered), in half precision; the air's grid in half
precision; and the profile in float32. This file holds exactly those, so a
light read from it is drawn as the one it was written from, to the bit
(tests/renderer/test_witness_browser.py). It keeps no standard errors and no
grid of the optical depth toward the sun, which the reader computes when it
loads the light, at the resolution its quality asks for.

Layout, after gunzip: MAGIC (8 bytes), the header's length in bytes (u32,
little-endian), the header (JSON, UTF-8), zeros to a multiple of 8 bytes,
then the sections the header names, each at its offset. Each section is laid
out as its texture is, (depth, height, width, channels) in C order. A
half-precision section is stored planar and byte-shuffled, as the ocean's
tiles are (surfaces.encode_surface_level): each channel's plane in turn, all
its values' low bytes before their high bytes, which gzip compresses far
better for a smooth field. web/soar/lightfile.js reads it.

The header names the field the light was made for, and for a soar demo the
files the field was read from (demo_files): the browser cannot hash a
volume of gigabytes as it loads, but it sees each gzip file's last eight
bytes, the CRC-32 and length of what it holds. It also holds "sea_down",
the light into the water (lightmarch.sea_down) in float64, which comes from
the profile by direction, a thing the file does not keep.
"""

import gzip
import json
import struct
from pathlib import Path
from typing import Optional

import numpy as np

from . import demovolume
from .lightbake import LUM, BakedLight
from .lightmarch import air_scattered, sea_down

SCHEMA = "cloudyview.witness.light"
FORMAT = 1
MAGIC = b"CVWLIGHT"
ALIGN = 8
SHUFFLED = "planar-byte-shuffle"
INTERLEAVED = "interleaved"


def floor_of(light: BakedLight) -> dict:
    """The floor the light was baked over (BakedLight.wind_speed): {"kind":
    "black"}, or {"kind": "sea", "wind_speed": m/s}. The reader draws the
    light only over that floor (lightbake.js requireFloor). Files written
    before lights named their floor say black, which every light then was."""
    if light.wind_speed is None:
        return {"kind": "black"}
    return {"kind": "sea", "wind_speed": float(light.wind_speed)}


def march_arrays(light: BakedLight) -> dict:
    """What the march's textures and buffers are made from, as LightMarcher
    makes them: "flux" (cx, cy, cz, 3), "j" (2 levels, mu, phi, 3, the
    molecules' levels then the haze's) and "grid" (levels, ny, nx, 3) in
    float16, and "profile" (levels, 3) in float32."""
    if light.air is None:
        raise ValueError("soar's lights are baked in air; this one has none")
    if light.sky is not None:
        raise ValueError("this light has a sky table; one baked in air has "
                         "its own sky")
    flux_scale = float(np.asarray(light.sun_irradiance) @ LUM)
    halves = {
        "flux": light.total() / flux_scale,
        "j": np.concatenate(air_scattered(light.profile_radiance,
                                          light.air["haze_g"]), axis=0),
        "grid": light.air_grid.transpose(2, 1, 0, 3),
    }
    out = {}
    for name, values in halves.items():
        h = np.ascontiguousarray(values, dtype=np.float16)
        if not np.all(np.isfinite(h)):
            raise ValueError(f"the light's {name} overflows half precision")
        out[name] = h
    out["profile"] = np.ascontiguousarray(light.profile, dtype=np.float32)
    return out


def gzip_trailer(path) -> dict:
    """A gzip file's size and the CRC-32 and length (mod 2^32) of what it
    holds, from its last eight bytes."""
    path = Path(path)
    with open(path, "rb") as f:
        f.seek(-8, 2)
        crc, isize = struct.unpack("<II", f.read(8))
    return {"bytes": path.stat().st_size, "crc32": crc,
            "isize": isize}


def demo_files(demo_dir) -> dict:
    """What a soar demo's field was read from: its volume's, ice's and rain's
    files (without rain, no word of it), each as meta.json names it with its gzip trailer. A field stored
    as bricks is named by its atlas file."""
    demo_dir = Path(demo_dir)
    meta = demovolume.read_meta(demo_dir)
    out = {"id": meta["id"]}
    for key in ("volume", "ice", *(["rain"] if meta.get("rain") else [])):
        block = meta.get(key)
        if block is None:
            out[key] = None
            continue
        compression = block.get("compression")
        if key == "volume":
            # The file the page downloads as the field: the atlas, when
            # the field is stored as bricks (demovolume.py).
            block = demovolume.field_file(block)
        if compression != "gzip":
            raise ValueError(f"{demo_dir}: the {key} is not gzipped")
        trailer = gzip_trailer(demo_dir / block["file"])
        if trailer["bytes"] != block["bytes"]:
            raise ValueError(f"{demo_dir / block['file']} is {trailer['bytes']} "
                             f"bytes; meta.json says {block['bytes']}")
        if trailer["isize"] != block["bytes_uncompressed"] % (1 << 32):
            raise ValueError(f"{demo_dir / block['file']} holds "
                             f"{trailer['isize']} bytes (mod 2^32); meta.json "
                             f"says {block['bytes_uncompressed']}")
        out[key] = {"file": block["file"], "bytes": block["bytes"],
                    "bytes_uncompressed": block["bytes_uncompressed"],
                    "crc32": trailer["crc32"]}
    return out


def header_of(light: BakedLight, *, z_levels=None,
              demo: Optional[dict] = None) -> dict:
    """The header, but its sections: everything the reader checks the
    light against and the march's parameters take."""
    field = {"shape": [int(v) for v in light.shape],
             "bmin": [float(v) for v in light.bmin],
             "bmax": [float(v) for v in light.bmax],
             "periodic": bool(light.periodic),
             "has_ice": light.ice is not None,
             "has_rain": light.rain,
             "fingerprint": light.fingerprint}
    if z_levels is not None:
        field["z_levels"] = [float(v) for v in z_levels]
    stats = light.stats["sun"]
    return {
        "schema": SCHEMA, "format": FORMAT, "field": field, "demo": demo,
        "floor": floor_of(light),
        "sun": {"azimuth": light.sun_azimuth,
                "elevation": light.sun_elevation,
                "half_angle_deg": light.sun_half_angle_deg,
                "irradiance": [float(v) for v in light.sun_irradiance]},
        "cell_voxels": int(light.cell_voxels),
        "cell_dims": [int(v) for v in light.sun.shape[:3]],
        "phase": light.phase,
        "ice": list(light.ice) if isinstance(light.ice, tuple) else light.ice,
        "air": light.air, "margin": light.margin, "level_dz": light.level_dz,
        "levels": int(light.profile.shape[0]),
        "grid": {"dims": [int(v) for v in light.air_grid.shape[:3]],
                 "cell": [float(v) for v in light.air_grid_cell],
                 "lo": [float(v) for v in light.air_grid_lo]},
        "photons": int(stats["photons"]), "rounds": int(stats["rounds"]),
        "seed": int(light.stats["seed"]),
        "sea_down": [float(v) for v in sea_down(light.profile_radiance)],
    }


def encode(values: np.ndarray) -> bytes:
    """A section's bytes: float16 planar and byte-shuffled, else as is."""
    if values.dtype == np.float16:
        planes = []
        for c in range(values.shape[-1]):
            b = np.ascontiguousarray(values[..., c]).view(np.uint8)
            b = b.reshape(-1, 2)
            planes += [b[:, 0].tobytes(), b[:, 1].tobytes()]
        return b"".join(planes)
    return np.ascontiguousarray(values).tobytes()


def decode(raw: bytes, dtype, shape, encoding: str) -> np.ndarray:
    if encoding == INTERLEAVED:
        return np.frombuffer(raw, dtype).reshape(shape)
    if encoding != SHUFFLED or np.dtype(dtype) != np.float16:
        raise ValueError(f"no section is {dtype} {encoding}")
    n = int(np.prod(shape[:-1]))
    b = np.frombuffer(raw, np.uint8).reshape(shape[-1], 2, n)
    return np.ascontiguousarray(b.transpose(2, 0, 1)).view(
        np.float16).reshape(shape)


def light_bytes(light: BakedLight, *, z_levels=None,
                demo: Optional[dict] = None) -> bytes:
    """The file's bytes before gzip."""
    arrays = march_arrays(light)
    header = header_of(light, z_levels=z_levels, demo=demo)
    sections, blobs, offset = {}, [], 0
    for name, values in arrays.items():
        blob = encode(values)
        sections[name] = {
            "offset": offset, "bytes": len(blob),
            "dtype": str(values.dtype), "shape": list(values.shape),
            "encoding": SHUFFLED if values.dtype == np.float16
            else INTERLEAVED}
        blobs.append(blob + bytes(-len(blob) % ALIGN))
        offset += len(blobs[-1])
    header["sections"] = sections
    head = json.dumps(header).encode()
    start = len(MAGIC) + 4 + len(head)
    pad = bytes(-start % ALIGN)
    # Offsets count from the first section, so the header's own length does
    # not move them.
    return MAGIC + struct.pack("<I", len(head)) + head + pad + b"".join(blobs)


def write_light(path, light: BakedLight, *, z_levels=None,
                demo: Optional[dict] = None) -> dict:
    """Write `light` as soar reads it; returns the meta.json block that
    names it: the file, its sun, and the crystals it was made with where
    the field has ice."""
    path = Path(path)
    raw = light_bytes(light, z_levels=z_levels, demo=demo)
    if light.ice == "custom":
        raise ValueError("this light's crystals are none of scattering.HABITS, "
                         "and soar asks for crystals by name")
    packed = gzip.compress(raw, compresslevel=9, mtime=0)
    path.write_bytes(packed)
    return {"file": path.name, "format": f"{SCHEMA}.{FORMAT}",
            "compression": "gzip", "bytes": len(packed),
            "bytes_uncompressed": len(raw),
            "sun": {"azimuth": light.sun_azimuth,
                    "elevation": light.sun_elevation},
            **({} if light.ice is None else
               {"ice": dict(zip(("habit", "roughness"), light.ice))})}


def parse_light(raw: bytes) -> tuple:
    """(header, arrays) from a file's bytes after gunzip."""
    if raw[:len(MAGIC)] != MAGIC:
        raise ValueError("this is not a witness light file")
    (n,) = struct.unpack_from("<I", raw, len(MAGIC))
    start = len(MAGIC) + 4
    header = json.loads(raw[start:start + n].decode())
    if header.get("schema") != SCHEMA or header.get("format") != FORMAT:
        raise ValueError(f"this light file is {header.get('schema')} format "
                         f"{header.get('format')}; this reads {SCHEMA} "
                         f"format {FORMAT}")
    base = start + n + (-(start + n) % ALIGN)
    arrays = {}
    for name, s in header["sections"].items():
        at = base + s["offset"]
        arrays[name] = decode(raw[at:at + s["bytes"]], s["dtype"],
                              tuple(s["shape"]), s["encoding"])
    return header, arrays


def read_light(path) -> tuple:
    return parse_light(gzip.decompress(Path(path).read_bytes()))
