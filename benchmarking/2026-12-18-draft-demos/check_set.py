"""Hold a demo set to the sources it was made from, and say what it holds.

    uv run python benchmarking/2026-12-18-draft-demos/check_set.py --set DIR \
        --old DIR --src DIR [--only id ...] [--write-levels]

For each demo of the set `--set`:

- no file is a link, and every file there is one meta.json names, and back;
- the extinction, unpacked from the form it is stored in, is the one its
  source gives today (prebake_demos.load_demo), half float for half float,
  and the one in the set `--old`;
- the ice's share per block is the source's, and how far it is from the
  share the old set's per-voxel file gives with the stored extinction;
- the heights of the levels: whether meta.json has them, whether they are
  even, and how far from its height a level is drawn without them.

--write-levels adds the heights (volume.z_levels, what a bake writes) to the
demos that have none and no lighting either: a lighting records the levels it
was made with, and is refused where they change. It is the only thing this
writes, and only into `--set`.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

import prebake_demos as bake                                   # noqa: E402
from cloudyview import ice_share, levels, optical_depth        # noqa: E402
from cloudyview.soar import demovolume                         # noqa: E402


def named_files(meta):
    """Every file the demo's meta.json names, and the map it implies."""
    v = meta["volume"]
    held = demovolume.field_file(v)
    out = ["meta.json", "map.bin", held["file"], meta["still"]["file"]]
    out += [held["index"]["file"]] if "index" in held else []
    out += [meta["ice"]["file"]] if "ice" in meta else []
    return sorted(out + [light["file"] for light in meta.get("lights", ())])


def read_share(folder, ice, shape):
    raw = gzip.decompress((folder / ice["file"]).read_bytes())
    return np.frombuffer(raw, np.uint8).reshape(shape)


def from_source(field, sigma, slab=128):
    """How many stored voxels differ from the source's, a slab of x at a
    time: utah-convection's extinction does not fit in 40 GB whole beside
    its two mixing ratios."""
    n = 0
    for i in range(0, sigma.shape[0], slab):
        k = slice(i, i + slab)
        made = bake._extinction(field.lwc[k], field.z, None
                                if field.iwc is None else field.iwc[k])
        n += int((np.asarray(made, np.float16) != sigma[k]).sum())
    return n


def source_share(field):
    """The per-block share from the source, as bake_ice takes it."""
    rho = optical_depth.air_density(field.z)

    def read(i0, i1):
        ice = bake.SIGMA_ICE_PREFACTOR * field.iwc[i0:i1].astype(float) * rho
        liquid = field.lwc[i0:i1].astype(float) * rho
        return bake.SIGMA_LIQUID_PREFACTOR * liquid + ice, ice
    return ice_share.share_of_sums(*ice_share.block_sums(
        read, field.lwc.shape))


def check(spec, args):
    folder, old = args.set / spec["id"], args.old / spec["id"]
    meta = json.loads((folder / "meta.json").read_text())
    v = meta["volume"]
    there = sorted(p.name for p in folder.iterdir())
    links = [p.name for p in (folder, *folder.iterdir()) if p.is_symlink()]
    assert not links, f"links: {links}"
    assert there == named_files(meta), (there, named_files(meta))
    print(f"\n{spec['id']}: {'bricks' if 'bricks' in v else 'whole'}, "
          f"download {demovolume.download_bytes(v) / 1e6:.1f} MB, lightings "
          f"{[light['sun'] for light in meta.get('lights', ())]}", flush=True)

    sigma = demovolume.read(folder, v)
    field = bake.load_demo(spec)
    assert field.lwc.shape == sigma.shape, (field.lwc.shape, sigma.shape)
    print(f"  voxels that differ from the source's: "
          f"{from_source(field, sigma)} of {sigma.size}", end="")
    if (old / "volume.bin.gz").exists():
        was = demovolume.read(old, json.loads(
            (old / "meta.json").read_text())["volume"])
        print(f"; from the old set's: {int((was != sigma).sum())}", end="")
        del was
    print(flush=True)

    if "ice" in meta:
        per = meta["ice"]["voxels_per_value"]
        share = read_share(folder, meta["ice"], meta["ice"]["shape_xyz"])
        assert share.shape == ice_share.coarse_shape(sigma.shape, per)
        print(f"  ice, blocks that differ from the source's: "
              f"{int((share != source_share(field)).sum())} of {share.size}")
        before = read_share(old, json.loads(
            (old / "meta.json").read_text())["ice"], sigma.shape)
        total, ice = ice_share.block_sums(
            lambda i0, i1: ((s := sigma[i0:i1].astype(float)),
                            s * (before[i0:i1] / 255.0)), sigma.shape, per)
        off = np.abs(ice_share.share_of_sums(total, ice).astype(int) - share)
        cloudy = off[total > 0]
        print(f"  from the old per-voxel file it would be off by at most "
              f"{cloudy.max()} of 255, mean {cloudy.mean():.3f}, more than 1 "
              f"in {int((cloudy > 1).sum())} of {cloudy.size} cloudy blocks")

    z = levels.check_box(field.z, v["bmin"][2], v["bmax"][2], v["shape_xyz"][2])
    drawn = levels.even_levels(z.size, v["bmin"][2], v["bmax"][2])
    k = int(np.argmax(np.abs(drawn - z)))
    print(f"  levels: {'even' if levels.is_even(z) else 'UNEVEN'}, "
          f"{'in' if 'z_levels' in v else 'not in'} meta.json; without them "
          f"the worst, at {z[k]:.0f} m, is drawn at {drawn[k]:.0f} m")
    if "z_levels" in v:
        assert np.array_equal(v["z_levels"], z), "other heights in meta.json"
    elif args.write_levels and not meta.get("lights"):
        demovolume.refuse_links(folder)
        v["z_levels"] = [float(h) for h in z]
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))
        print("  levels written")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("--set", "--old", "--src"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--write-levels", action="store_true")
    args = ap.parse_args()
    if args.set.resolve() == args.old.resolve():
        ap.error("--set and --old are one folder")
    bake.SRC = args.src.resolve()
    for spec in bake.DEMOS:
        if not args.only or spec["id"] in args.only:
            check(spec, args)


if __name__ == "__main__":
    main()
