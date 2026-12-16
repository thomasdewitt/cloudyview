#!/usr/bin/env python
"""witness against the exact slab (tests/renderer/slab.py).

    uv run --extra dev python benchmarking/2026-12-16-witness/slab_scores.py \\
        --out DIR [--photons 2**24]

A uniform, horizontally endless slab of droplets (scattering.liquid(), in
colour), the sun 40 degrees from the vertical, nothing above or below: the
radiance it sends straight up and straight down, the unscattered beam left
out, as test_slab.py holds the path tracer to it. The exact answer has no
noise, so what is left after a bake whose own noise is small is witness's
assumption that everything after the first scattering is even (with the
forward share g counted as unscattered). Two bakes with different seeds say
how much of the difference is the bake's noise.

The slab is the path tracer's test slab: 8 x 8 x 64 voxels of 25 m, 1600 m
deep, the extinction raised so that the column, less the quarter cell the
field's taper takes from each end, has the optical depth asked for. Each
optical depth is a field of its own and a bake of its own.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cloudyview import scattering                                # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker   # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher               # noqa: E402
from cloudyview.soar.uniforms import ViewState                   # noqa: E402
from tests.renderer.slab import radiance                         # noqa: E402

VOXELS = (8, 8, 64)
DEPTH = 1600.0
FLOOR = 1000.0
ELEVATION, AZIMUTH = 50.0, 150.0
TAUS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
# The march's variants: witness, and each choice it makes undone.
VARIANTS = {
    "witness": {},
    "first-scaled": {"through": "scaled"},
    "exact-beam": {"beam_thinned": False, "through": "scaled"},
    "even-only": {"first_gain": 0.0},
}


def views():
    return {"up": ([400.0, 400.0, FLOOR + DEPTH + 1500.0], -90.0),
            "down": ([400.0, 400.0, FLOOR - 700.0], 90.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--photons", type=int, default=1 << 24)
    ap.add_argument("--taus", type=float, nargs="*", default=TAUS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = scattering.liquid()
    mu_sun = np.sin(np.radians(ELEVATION))
    voxel = DEPTH / VOXELS[2]
    rows = []
    for tau in args.taus:
        exact = np.array([radiance(p.one_minus_mu, p.values[:, c],
                                   1 - p.coalbedo[c], tau, mu_sun)
                          for c in range(3)])              # (3, up/down)
        sigma0 = tau / DEPTH / (1 - 0.25 / VOXELS[2])
        field = FieldOnDevice(
            np.full(VOXELS, sigma0, np.float32), bmin=(0.0, 0.0, FLOOR),
            bmax=(VOXELS[0] * voxel, VOXELS[1] * voxel, FLOOR + DEPTH),
            periodic=True, ice_fraction=None)
        baker = LightBaker(field)
        got = {}
        for seed in (1, 2):
            t = time.perf_counter()
            light = baker.bake(sun_azimuth=AZIMUTH, sun_elevation=ELEVATION,
                               sun_irradiance=(1.0, 1.0, 1.0), liquid=p,
                               photons=args.photons, rounds=8, seed=seed)
            bake_s = time.perf_counter() - t
            march = LightMarcher(baker, light, liquid=p)
            for name, kw in VARIANTS.items():
                for look, (at, el) in views().items():
                    v = ViewState(camera_position=at, azimuth=0.0,
                                  elevation=el, fov=0.5,
                                  output_size=(32, 32), render_size=(32, 32),
                                  sun_azimuth=AZIMUTH,
                                  sun_elevation=ELEVATION)
                    r = march.render(v, sub=4, sun_disc=False, **kw)
                    got.setdefault((name, look), []).append(
                        r.radiance.reshape(-1, 3).mean(0).astype(np.float64))
            events = light.stats["sun"]["events"] / light.stats["sun"]["photons"]
            print(f"tau {tau:g} seed {seed}: bake {bake_s:.1f} s, {events:.0f} "
                  f"events a photon", flush=True)
        for (name, look), pair in got.items():
            pair = np.array(pair)
            want = exact[:, 0 if look == "up" else 1]
            ratio = pair.mean(0) / want
            spread = np.abs(pair[0] - pair[1]) / want / 2   # a bake's noise
            rows.append({"tau": tau, "variant": name, "looking": look,
                         "exact": want.tolist(), "ratio": ratio.tolist(),
                         "bake_noise": spread.tolist()})
            print(f"  {name:13s} {look:4s} witness/exact "
                  f"{' '.join(f'{v:.4f}' for v in ratio)}  (bakes differ by "
                  f"{spread.max():.4f})", flush=True)
    (args.out / "slab.json").write_text(json.dumps(
        {"photons": args.photons, "sun_elevation": ELEVATION,
         "voxels": VOXELS, "depth_m": DEPTH, "rows": rows}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
