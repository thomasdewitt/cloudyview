"""Compute witness's light for a soar demo, from the demo's own files, and
write it as the app reads it (cloudyview/soar/lightfile.py).

The field is read from the demo's volume.bin.gz and ice.bin.gz, the bytes
the browser uploads, so the light is for the field soar draws to the half
float. The light file names those files (their sizes and CRC-32s), and soar
refuses a light whose demo files differ. The light is made over the floor
soar draws, the sea at behold's default wind (bake_volume's default), and
the file says so: soar refuses a light made over another floor.

    uv run python tools/demo_light.py web/soar/demos/twpice --sun 100 51.5 \\
        --out SCRATCH/twpice

writes SCRATCH/twpice/light-100-51.5.bin.gz and prints the block that names
it in the demo's meta.json ("lights"). It writes nowhere else: which suns a
demo ships with is decided by whoever publishes the demos.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cloudyview import ice_share, scene                    # noqa: E402
from cloudyview.soar import lightfile                      # noqa: E402
from cloudyview.witness import bake_volume                 # noqa: E402


# A demo's ready-made lighting is the top of the three counts the sun
# screen offers (web/soar/witnessscreen.js PHOTON_CHOICES): it is made once,
# here, and read at once by everyone who opens the demo.
DEMO_PHOTONS = 100_000_000


def demo_field(demo_dir: Path) -> dict:
    """bake_volume's field from a demo's files."""
    meta = json.loads((demo_dir / "meta.json").read_text())
    vol = meta["volume"]
    if vol["format"] != "r16float":
        raise SystemExit(f"{demo_dir}: the volume is {vol['format']}, not "
                         "r16float")
    shape = tuple(int(v) for v in vol["shape_xyz"])
    raw = gzip.decompress((demo_dir / vol["file"]).read_bytes())
    if len(raw) != vol["bytes_uncompressed"]:
        raise SystemExit(f"{demo_dir / vol['file']} unpacks to {len(raw)} "
                         f"bytes; meta.json says {vol['bytes_uncompressed']}")
    sigma = np.frombuffer(raw, np.float16).reshape(shape)
    ice = None
    if meta.get("ice") is not None:
        block = meta["ice"]
        if block["format"] != "r8unorm":
            raise SystemExit(f"{demo_dir}: the ice is {block['format']}, not "
                             "r8unorm")
        if "shape_xyz" not in block or "voxels_per_value" not in block:
            raise SystemExit(
                f"{demo_dir}: the ice block does not say its shape and voxels "
                "per value, so it predates the share per block; remake it "
                "with tools/prebake_demos.py --ice-only")
        wanted = list(ice_share.coarse_shape(shape, block["voxels_per_value"]))
        if block["shape_xyz"] != wanted:
            raise SystemExit(f"{demo_dir}: the ice is {block['shape_xyz']}, "
                             f"not {wanted} for a {list(shape)} volume at "
                             f"{block['voxels_per_value']} voxels per value")
        raw = gzip.decompress((demo_dir / block["file"]).read_bytes())
        # The bytes as the GPU takes them (ice_share.texels).
        ice = np.frombuffer(raw, np.uint8).reshape(block["shape_xyz"])
    return {"sigma": sigma, "ice_fraction": ice, "bmin": vol["bmin"],
            "bmax": vol["bmax"], "z_levels": vol.get("z_levels"),
            "periodic": bool(meta["periodic"]), "meta": meta}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demo", type=Path, help="a demo's directory")
    ap.add_argument("--sun", type=float, nargs=2, required=True,
                    metavar=("AZIMUTH", "ELEVATION"))
    ap.add_argument("--photons", type=int, default=DEMO_PHOTONS)
    ap.add_argument("--haze", type=float, default=scene.DEFAULT_HAZE)
    ap.add_argument("--relative-humidity", type=float,
                    default=scene.DEFAULT_RELATIVE_HUMIDITY)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True,
                    help="the directory to write the light into")
    args = ap.parse_args()
    demo = args.demo.resolve()
    out = args.out.resolve()
    if out == demo or demo in out.parents:
        raise SystemExit("--out is inside the demo: write the light elsewhere, "
                         "and let whoever publishes the demos copy it in")
    files = lightfile.demo_files(demo)
    f = demo_field(demo)
    az, el = args.sun
    t0 = time.perf_counter()
    light = bake_volume(
        f["sigma"], bmin=f["bmin"], bmax=f["bmax"],
        ice_fraction=f["ice_fraction"], z_levels=f["z_levels"],
        periodic=f["periodic"], sun_azimuth=az, sun_elevation=el,
        haze=args.haze, relative_humidity=args.relative_humidity,
        photons=args.photons, seed=args.seed, verbose=True)
    seconds = time.perf_counter() - t0
    # More than CUT_SHARE_MAX of them cut short has voided the light already.
    cut = light.stats["sun"]["cut"]
    out.mkdir(parents=True, exist_ok=True)
    block = lightfile.write_light(out / f"light-{az:g}-{el:g}.bin.gz", light,
                                  z_levels=f["z_levels"], demo=files)
    print(f"{f['meta']['id']}: over {lightfile.floor_of(light)}; "
          f"{args.photons:,} photons ({cut} cut short) in "
          f"{seconds:.1f} s; {block['bytes'] / 1e6:.1f} MB gzipped, "
          f"{block['bytes_uncompressed'] / 1e6:.1f} MB inflated")
    print(json.dumps(block, indent=1))


if __name__ == "__main__":
    main()
