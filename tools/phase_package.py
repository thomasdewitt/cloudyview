#!/usr/bin/env python
"""Write the phase package the browser's path tracer reads (web/soar/
pathtracer.js): the droplets' and one ice habit's phase tables with their
rests, from cloudyview/phase_tables.npz (pathtracer.phase_package).

    uv run python tools/phase_package.py [--out web/soar/phase] \\
        [--habit "8 columns"] [--roughness severe] [--name default]

Writes NAME.json and NAME.bin.gz. The default package is in git, as the ocean
tile is, so a checkout runs as it stands; tests/app/test_pathtracer_js.py
holds it to phase_tables.npz. Run this again after the tables change.
"""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cloudyview import scattering                                  # noqa: E402
from cloudyview.soar.pathtracer import phase_package               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "web/soar/phase")
    ap.add_argument("--name", default="default")
    ap.add_argument("--habit", default=scattering.DEFAULT_HABIT)
    ap.add_argument("--roughness", default=scattering.DEFAULT_ROUGHNESS)
    args = ap.parse_args()
    data, meta = phase_package(scattering.liquid(),
                               scattering.ice(args.habit, args.roughness),
                               scattering.PEAK_SHARE)
    raw = data.tobytes()
    meta.update(file=f"{args.name}.bin.gz", compression="gzip",
                sha256=hashlib.sha256(raw).hexdigest(),
                ice={"habit": args.habit, "roughness": args.roughness})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / meta["file"]).write_bytes(gzip.compress(raw, mtime=0))
    (args.out / f"{args.name}.json").write_text(json.dumps(meta, indent=1))
    print(f"{args.out / meta['file']}: {len(raw)} bytes, "
          f"{(args.out / meta['file']).stat().st_size} gzipped")


if __name__ == "__main__":
    sys.exit(main())
