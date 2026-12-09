#!/usr/bin/env python
"""The STEAM opening field's case again, coarser, keeping its humidity.

    cd ~/code-and-data/turbulon-model && uv run python \\
        ~/code-and-data/cloudyview/benchmarking/2026-12-08-air-in-volume/steam_humidity.py \\
        --out FILE.nc [--dx 40]

small_c002_s0100.nc kept qc and qi only; its working file, with moist static
energy and total water, was deleted. This runs the same case (profile, seed,
flux amplitude, spheroscale, outer scale, bounds: the settings of
turbulon-analysis/small-domain/scripts/run_steam_simulations.py) on a grid
of `dx` in place of 10 m, without a nest, into a file of its own, and leaves
STEAM's diagnostics in it (T, qv, qc, qi, p). Whether the coarse run's
clouds are the 10 m run's is for the caller to check: nothing here says so.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np

steam_simulate = importlib.import_module("steam.simulate")
from steam.simulate import simulate                               # noqa: E402
from steam.thermodynamics import (compute_diagnostics,            # noqa: E402
                                  _saturation_mixing_ratio)
from steam.constants import specific_heat_dry_air as cp           # noqa: E402
from steam.constants import latent_heat_vaporization as Lv        # noqa: E402

PROFILES = Path.home() / "code-and-data/turbulon-analysis/runs/input_profiles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dx", type=float, default=40.0)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    nx, ny = round(20480.0 / args.dx), round(10240.0 / args.dx)
    src = np.load(PROFILES / "cm1.npz")
    surface_pressure = float(src["surface_pressure"])
    qt_sat_surface = float(_saturation_mixing_ratio(300.0, surface_pressure))
    h_upper = max(cp * 300.0 + Lv * qt_sat_surface,
                  float(src["h_profile"].max()))
    h_lower = float(src["h_profile"].min()) - 10.0 * cp
    steam_simulate.FLUX_SCALE = 0.02
    args.out.parent.mkdir(parents=True, exist_ok=True)
    simulate(src["h_profile"], src["qt_profile"], nx=nx, ny=ny, dx=args.dx,
             dy=args.dx, outer_scale=20480.0,
             spheroscale=np.full(src["z_profile"].size, 100.0),
             anisotropy="piecewise_isotropic_below_spheroscale",
             domain_height=4000.0, profile_dz=50.0,
             output_path=str(args.out), surface_pressure=surface_pressure,
             seed=7001, h_min=h_lower, h_max=h_upper, qt_min=0.0,
             qt_max=qt_sat_surface, compress=True, device="cuda",
             save_for_refinement=False)
    compute_diagnostics(str(args.out), compress=True, device="cuda")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
