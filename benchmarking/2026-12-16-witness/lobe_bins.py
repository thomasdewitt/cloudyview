#!/usr/bin/env python
"""at scatter_points' points, the haze's in-scattered light from
the tracer's radiance three ways: exact (every face pixel), from the
tracer's radiance averaged into the bake's direction bins (air_scattered's
kernel), and witness's (the bake's bins times the grid's ratio). The first
against the second is the bins' resolution; the second against the third
is the shape the bake keeps."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import LUM, FieldOnDevice, LightBaker  # noqa
from cloudyview.soar.lightmarch import air_scattered, air_nodes  # noqa: E402
from cloudyview.soar.uniforms import camera_basis              # noqa: E402

D = Path(sys.argv[1])
pts = json.loads((D / "scatter_points.json").read_text())
sigma, share, bmin, bmax, periodic, spec, step = sa.load(
    "twpice", Path.home() / "code-and-data/cloudyview/data/demos", even=True)
sun = spec["sun"]
air = Air(haze_dry=sa.DEFAULT_HAZE,
          relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=True,
                      ice_fraction=share)
light = LightBaker(field).bake(
    sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
    sun_irradiance=sa.E, liquid=scattering.liquid(), ice=scattering.ice(),
    air=air, margin=None, grid_m=1000.0, photons=1 << 27, rounds=8, seed=0,
    wind_speed=5.0)
rad = light.profile_radiance.astype(np.float64)
nl, nm, nf = rad.shape[:3]
g = light.air["haze_g"]
dz = light.level_dz
s = np.asarray(camera_basis(sun["azimuth"], sun["elevation"])[0])[:2]
ray = np.asarray(pts["ray"])
w = -ray
lum = np.asarray(LUM)


def bins_of(t):
    """The bake's bin of each travel direction t (n, 3)."""
    m = np.minimum(((t[:, 2] + 1) * 0.5 * nm).astype(int), nm - 1)
    a = np.arctan2(np.abs(t[:, 0] * s[1] - t[:, 1] * s[0]), t[:, :2] @ s)
    f = np.minimum((a / np.pi * nf).astype(int), nf - 1)
    return m, f


for name, rec in pts["points"].items():
    z = np.load(D / f"faces_{rec['km']:g}km.npz")
    L, W, Dd = z["L"] @ lum, z["W"], z["D"]
    t = -Dd                                    # the light's travel direction
    c = t @ w
    p_h = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)
    exact = (L * W * p_h).sum()
    m, f = bins_of(t)
    tb = np.zeros((nm, nf))
    for i in range(nm):
        for j in range(nf):
            k = (m == i) & (f == j)
            tb[i, j] = (L[k] * W[k]).sum() / max(W[k].sum(), 1e-30)
    # air_scattered's kernel on the tracer's binned radiance, read toward w
    one = np.zeros((1, nm, nf, 3))
    one[0, :, :, :] = tb[..., None]
    _, haze_t = air_scattered(one, g)
    mu_n, phi_n = air_nodes()
    a_w = math.atan2(abs(w[0] * s[1] - w[1] * s[0]), w[:2] @ s)
    fm = (w[2] + 1) / 2 * (nm)          # nodes: linspace(-1, 1, nm + 1)
    fp = a_w / np.pi * nf

    def read(tab):
        i = min(int(fm), nm - 1)
        j = min(int(fp), nf - 1)
        u, v = fm - i, fp - j
        return ((1 - u) * (1 - v) * tab[i, j] + u * (1 - v) * tab[i + 1, j]
                + (1 - u) * v * tab[i, j + 1] + u * v * tab[i + 1, j + 1])
    binned = read(haze_t[0, :, :, 1])
    k = rec["p"][2] / dz - 0.5
    k0 = int(max(min(math.floor(k), nl - 2), 0))
    tt = min(max(k - k0, 0), 1)
    lev = (1 - tt) * rad[k0] + tt * rad[k0 + 1]
    ratio = rec["flux"]["grid"] / rec["flux"]["profile"]
    print(f"\n{name}: haze toward the camera: exact {exact:.5f}, the "
          f"tracer's binned {binned:.5f} ({binned / exact:.3f}), witness "
          f"{rec['haze']['witness']:.5f} ({rec['haze']['witness'] / exact:.3f})")
    iw, jw = bins_of(w[None])
    iw, jw = int(iw[0]), int(jw[0])
    print(f"  w in bin mu {iw}, phi {jw}; radiance by bin about it "
          f"(tracer / witness = bake x ratio {ratio:.3f}):")
    for i in range(max(iw - 3, 0), min(iw + 4, nm)):
        row = []
        for j in range(max(jw - 3, 0), min(jw + 4, nf)):
            wv = (lev[i, j] @ lum) * ratio
            row.append(f"{tb[i, j]:.4f}/{wv:.4f}")
        print(f"   mu {i:2d}: " + "  ".join(row))
