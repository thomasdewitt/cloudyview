"""Write the ice phase function on its own angle grid, for the path tracer.

    gunzip -k GeneralHabitMixture_SeverelyRough_AllWavelengths_FullPhaseMatrix.nc.gz
    python export_ice_p11.py --nc-path GeneralHabitMixture_...FullPhaseMatrix.nc \\
        --out ../../cloudyview/Mie_tables/IceP11.txt

One row per scattering angle of the database (498 of them, 0 degrees =
forward, unevenly spaced: 0.01 degree steps near forward): the angle, then
P11 at the red, green and blue wavelengths (0.64, 0.55, 0.47 um), for an
effective radius of 30 um. P11 is as the database gives it, normalised so
that the integral of P11 sin(theta) d(theta) is 2.

Unlike reformat_ice_models.py this keeps the function whole and keeps its
angles, so a reader cannot mistake the grid.
"""

import argparse
from pathlib import Path

import netCDF4
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eff-radius", type=float, default=30.0)
    args = ap.parse_args()
    ds = netCDF4.Dataset(args.nc_path)
    angles = np.asarray(ds["phase_angles"][:], np.float64)
    wavelengths = np.asarray(ds["wavelengths"][:], np.float64)
    diameters = np.asarray(ds["effective_diameter"][:], np.float64)
    ie = int(np.abs(diameters - 2.0 * args.eff_radius).argmin())
    cols = [angles]
    used = []
    for target in (0.64, 0.55, 0.47):
        iw = int(np.abs(wavelengths - target).argmin())
        used.append(float(wavelengths[iw]))
        cols.append(np.asarray(ds["p11_phase_function"][:, ie, iw], np.float64))
    header = (
        "Ice phase function P11, general habit mixture, severely roughened "
        "(Baum et al.)\n"
        f"effective diameter {diameters[ie]:.0f} um; wavelengths (um) "
        f"{used[0]:.3f} {used[1]:.3f} {used[2]:.3f}\n"
        "columns: scattering angle (degrees, 0 = forward), P11 red, green, "
        "blue\nnormalised: integral of P11 sin(theta) d(theta) = 2")
    np.savetxt(args.out, np.column_stack(cols), fmt="%.10g", header=header)
    print(f"wrote {args.out}: {angles.size} angles")


if __name__ == "__main__":
    main()
