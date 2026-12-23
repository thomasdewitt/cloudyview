#!/usr/bin/env python
"""Write what the browser's renderers know of droplets, rain and ice crystals
(web/soar/phase), from cloudyview/phase_tables.npz:

    uv run python tools/phase_package.py [--out web/soar/phase]

One gzipped file of tables for the droplets, one for the rain and one for each kind of crystal
(scattering.py's habits at its roughnesses), each pathtracer.phase_part's, and
phase.json, which says what each holds. The page fetches the droplets', the rain's
where the field has any, and the one kind of crystal it draws (web/soar/pathtracer.js loadPhasePackage). They are in git,
as the ocean tile is, so a checkout runs as it stands;
tests/app/test_pathtracer_js.py holds them to phase_tables.npz. Run this again
after the tables change.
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
from cloudyview.soar.pathtracer import (                           # noqa: E402
    PHASE_BINS, PHASE_PACKAGE_SCHEMA, SUN_HALF_ANGLE_DEG, phase_part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "web/soar/phase")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    def write(name, function) -> dict:
        data, meta = phase_part(function, scattering.PEAK_SHARE)
        packed = gzip.compress(data.tobytes(), mtime=0)
        (out / f"{name}.bin.gz").write_bytes(packed)
        print(f"{name}: {data.nbytes} bytes, {len(packed)} gzipped")
        return {"file": f"{name}.bin.gz",
                "sha256": hashlib.sha256(data.tobytes()).hexdigest(), **meta}

    (out / "phase.json").write_text(json.dumps({
        "schema": PHASE_PACKAGE_SCHEMA, "phase_bins": PHASE_BINS,
        "peak_share": scattering.PEAK_SHARE,
        "sun_half_angle_deg": SUN_HALF_ANGLE_DEG,
        "liquid": write("liquid", scattering.liquid()),
        "rain": write("rain", scattering.rain()),
        "ice": [{"habit": habit, "roughness": roughness,
                 **write(f"ice-{habit}-{roughness}".replace(" ", "-"),
                         scattering.ice(habit, roughness))}
                for habit in scattering.HABITS
                for roughness in scattering.ROUGHNESS]}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
