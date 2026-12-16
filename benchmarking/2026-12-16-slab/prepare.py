"""Writes the cloud and phase function for trace.py and mitsuba_trace.py.

    uv run python prepare.py DATA.nc OUT.npz [G]

With G, Henyey and Greenstein's function of that asymmetry in place of the
droplets': no forward peak, so far less noise.
"""
import sys

import numpy as np

import cloudyview as cv
from cloud_scene import MU_NODES
from cloudyview import scattering
from cloudyview.optical_depth import ice_mass_extinction, liquid_mass_extinction

f = cv.load(sys.argv[1])
z = np.arange(50.0, f.z[-1], 100.0)
rho = 1260.0 * np.exp(-f.z / 7000.0)            # g m^-3
water = f.lwc * 1e-3 * rho * liquid_mass_extinction(10.0)
if f.iwc is not None:
    water = water + f.iwc * 1e-3 * rho * ice_mass_extinction(30.0)
at = np.clip(np.searchsorted(f.z, z) - 1, 0, f.z.size - 2)
w = np.clip((z - f.z[at]) / (f.z[at + 1] - f.z[at]), 0, 1)
sigma = (water[..., at] * (1 - w) + water[..., at + 1] * w).astype(np.float16)
p = scattering.liquid()
x = np.linspace(0.0, 2.0, MU_NODES)
v = np.interp(x, p.one_minus_mu, p.values[:, 1])
if len(sys.argv) > 3:
    g = float(sys.argv[3])
    v = (1 - g * g) / (1 + g * g - 2 * g * (1 - x)) ** 1.5
v /= scattering.sphere_integral(x, v)
print(sigma.shape, "greatest column optical depth",
      float((sigma.astype(np.float32).sum(-1) * 100).max()), "mean",
      float((sigma.astype(np.float32).sum(-1) * 100).mean()))
np.savez(sys.argv[2], sigma=sigma, dx=float(np.diff(f.x).mean()), dz=100.0,
         one_minus_mu=x, phase=v)
