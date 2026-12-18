#!/usr/bin/env python
"""TWP-ICE tiled, the haze's light toward the under view's
camera direction w against toward its mirror across the sun's vertical
plane, from the tracer's cube faces at points in clear air 100 m up:
16 points over the domain, and the same with the field's cloud removed
(which must give 1)."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE / "benchmarking" / "2026-12-16-witness"))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar.lightbake import LUM                      # noqa: E402
from cloudyview.soar.pathtracer import PathTracer              # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,  # noqa: E402
                                      camera_basis)

FACES = [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0),
         (0.0, 89.999), (0.0, -89.999)]
sigma, share, bmin, bmax, periodic, spec, step = sa.load(
    "twpice", Path.home() / "code-and-data/cloudyview/data/demos", even=True)
sun = spec["sun"]
air = Air(haze_dry=sa.DEFAULT_HAZE,
          relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
g = air.haze_g
under = sa.view_of("under", spec, sigma, bmin, bmax, 480)
w = -np.asarray(camera_basis(under.azimuth, 3.0)[0], np.float64)
n = np.cross(np.asarray(camera_basis(sun["azimuth"], 0.0)[0]), [0, 0, 1.0])
n /= np.linalg.norm(n)
wm = w - 2 * (w @ n) * n
lum = np.asarray(LUM)


def hg(c):
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)


rng = np.random.default_rng(1)
lo, hi = np.asarray(bmin, float), np.asarray(bmax, float)
vox = (hi - lo) / np.array(sigma.shape)
for clear in (True, False):
    field = np.zeros_like(sigma) if clear else sigma
    pt = PathTracer(periodic=True)
    pt.upload_volume(field, ice_fraction=None if clear else share)
    pt.set_phase(scattering.liquid(), None if clear else scattering.ice(),
                 peak_share=scattering.PEAK_SHARE)
    state = SceneState(bmin=bmin, bmax=bmax, dt_view=step, dt_light=step,
                       periodic=True, ocean_enabled=True)
    ratios = []
    count = 2 if clear else 16
    while len(ratios) < count:
        p = lo + rng.random(3) * (hi - lo)
        p[2] = 100.0
        idx = np.minimum(((p - lo) / vox).astype(int),
                         np.array(sigma.shape) - 1)
        if not clear and sigma[tuple(idx)] > 0:
            continue
        L, W, D = [], [], []
        for az, el in FACES:
            view = ViewState(camera_position=p.tolist(), azimuth=az,
                             elevation=el, fov=90.0, output_size=(32, 32),
                             render_size=(32, 32),
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            r = pt.render(state, view, spp=2048, air=air,
                          sun_irradiance=sa.E, seed=len(ratios),
                          wind_speed=5.0)
            d = sa.ray_dirs(view).reshape(-1, 3)
            f = d.mean(axis=0)
            f /= np.linalg.norm(f)
            L.append(r.mean.reshape(-1, 3) @ lum)
            W.append((2.0 / 32) ** 2 * np.clip(d @ f, 0, None) ** 3)
            D.append(d)
        L, W, D = np.concatenate(L), np.concatenate(W), np.concatenate(D)
        W = W * 4 * math.pi / W.sum()
        t = -D
        jw, jm = (L * W * hg(t @ w)).sum(), (L * W * hg(t @ wm)).sum()
        ratios.append(jw / jm)
        print(f"{'clear' if clear else 'cloud'} p {np.round(p[:2], 0)}: "
              f"toward w {jw:.5f}, mirror {jm:.5f}, ratio {jw / jm:.3f}",
              flush=True)
    r = np.array(ratios)
    print(f"{'clear' if clear else 'cloud'}: ratio mean {r.mean():.3f}, "
          f"median {np.median(r):.3f}, sd {r.std(ddof=1) if len(r) > 1 else 0:.3f}"
          f", geometric mean {np.exp(np.log(r).mean()):.3f}\n", flush=True)
    del pt
