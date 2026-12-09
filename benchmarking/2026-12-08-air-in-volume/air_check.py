#!/usr/bin/env python
"""The tracer's air against a separate calculation of the same atmosphere.

    uv run python benchmarking/2026-12-08-air-in-volume/air_check.py

No cloud: molecules and haze over a black sea, the sun at 50 degrees. The
tracer renders a 1-degree patch of sky (or of the air below, from 3 km) in
several directions, and the patch's mean radiance is compared, per colour
channel, with a Monte Carlo written here in numpy that shares none of the
shader's sampling: one channel at a time, free paths by delta tracking
against the extinction at sea level, the scatterer chosen by its share of
the extinction where the collision is. Multiple scattering is in both.

Then the sun's disc seen through the air: its radiance is the irradiance
over the disc's solid angle, times the air's transmittance.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        SUN_HALF_ANGLE_DEG,
                                        phase_table_from_cosines)
from cloudyview.soar.uniforms import (SceneState, ViewState,      # noqa: E402
                                      direction_from_azimuth_elevation)

AIR = dict(rayleigh=(5.802e-6, 13.558e-6, 33.1e-6), rayleigh_height=8000.0,
           haze=1.0e-4, haze_height=1500.0, haze_albedo=0.9, haze_g=0.76)
SUN = (140.0, 50.0)                 # azimuth, elevation
TOP = 60e3                          # the reference's top of the air (m)
# Camera height (m), azimuth from the sun's, elevation.
VIEWS = ((20.0, 180.0, 80.0), (20.0, 90.0, 30.0), (20.0, 40.0, 10.0),
         (20.0, 180.0, 3.0), (3000.0, 60.0, 45.0), (3000.0, 120.0, -20.0))


def about(axis, mu, phi):
    """Unit vectors at cosine mu and azimuth phi about each row of axis."""
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]],
                      [[1.0, 0.0, 0.0]])
    t = np.cross(helper, axis)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(axis, t)
    s = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    return (s * np.cos(phi))[:, None] * t + (s * np.sin(phi))[:, None] * b \
        + mu[:, None] * axis


def reference(height, direction, to_sun, channel, n, rng):
    """Radiance from `direction` at `height`, for unit solar irradiance."""
    br, hr = AIR["rayleigh"][channel], AIR["rayleigh_height"]
    bm, hm = AIR["haze"], AIR["haze_height"]
    g = AIR["haze_g"]
    major = br + bm
    p = np.tile([0.0, 0.0, height], (n, 1))
    d = np.tile(direction, (n, 1))
    thr = np.ones(n)
    got = np.zeros(n)
    alive = np.arange(n)
    while alive.size:
        # One tentative collision each.
        p[alive] += d[alive] * (rng.exponential(size=alive.size) / major)[:, None]
        z = p[alive, 2]
        alive = alive[(z > 0.0) & (z < TOP)]
        z = p[alive, 2]
        er, em = br * np.exp(-z / hr), bm * np.exp(-z / hm)
        real = rng.random(alive.size) * major < er + em
        hit, z, er, em = alive[real], z[real], er[real], em[real]
        if not hit.size:
            continue
        haze = rng.random(hit.size) * (er + em) < em
        thr[hit] *= np.where(haze, AIR["haze_albedo"], 1.0)
        mu = d[hit] @ to_sun
        phase = np.where(
            haze,
            (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * mu) ** 1.5),
            3 / (16 * math.pi) * (1 + mu * mu))
        through = np.exp(-(br * np.exp(-z / hr) * hr
                           + bm * np.exp(-z / hm) * hm) / to_sun[2])
        got[hit] += thr[hit] * phase * through
        xi = rng.random(hit.size)
        w = 2 * (2 * xi - 1)
        root = np.cbrt(w + np.sqrt(w * w + 1))
        r = (1 - g * g) / (1 - g + 2 * g * xi)
        mu_new = np.where(haze, (1 + g * g - r * r) / (2 * g), root - 1 / root)
        d[hit] = about(d[hit], mu_new, 2 * math.pi * rng.random(hit.size))
    return got.mean(), got.std() / math.sqrt(n)


def main():
    pt = PathTracer()
    pt.set_phase(phase_table_from_cosines(np.ones(3)))
    pt.set_sky(np.zeros((4, 8, 3)))
    pt.upload_volume(np.zeros((8, 8, 8), np.float32), brick=4)
    state = SceneState(bmin=[-400.0, -400.0, 1000.0],
                       bmax=[400.0, 400.0, 1800.0], dt_view=100.0,
                       dt_light=100.0, periodic=False, ocean_enabled=True,
                       ocean_z=0.0, ocean_reflectance=(0.0, 0.0, 0.0))
    to_sun = np.asarray(direction_from_azimuth_elevation(*SUN), np.float64)
    rng = np.random.default_rng(7)
    size = (16, 16)
    ok = True
    for height, off, elevation in VIEWS:
        azimuth = SUN[0] + off
        view = ViewState(camera_position=[0.0, 0.0, height], azimuth=azimuth,
                         elevation=elevation, fov=1.0, output_size=size,
                         render_size=size, sun_azimuth=SUN[0],
                         sun_elevation=SUN[1])
        r = pt.render(state, view, spp=4096, sun_irradiance=(1, 1, 1),
                      seed=3, air=AIR)
        pixels = r.mean.reshape(-1, 3)
        mean, se = pixels.mean(0), pixels.std(0) / math.sqrt(len(pixels))
        direction = np.asarray(
            direction_from_azimuth_elevation(azimuth, elevation), np.float64)
        line = f"z {height:5.0f} m, {off:3.0f} deg from the sun, elevation " \
               f"{elevation:4.0f}:"
        for c, name in enumerate("RGB"):
            ref, ref_se = reference(height, direction, to_sun, c, 400_000, rng)
            z = (mean[c] - ref) / math.hypot(se[c], ref_se)
            line += f"  {name} {mean[c]:.5f} / {ref:.5f} = " \
                    f"{mean[c] / ref:.4f} (z {z:+.1f})"
            ok &= abs(z) < 4.0
        print(line, flush=True)
        ok &= r.complete and r.violations == 0

    # The disc itself, from sea level.
    view = view_disc = ViewState(camera_position=[0.0, 0.0, 20.0], azimuth=SUN[0],
                     elevation=SUN[1], fov=0.2, output_size=size,
                     render_size=size, sun_azimuth=SUN[0],
                     sun_elevation=SUN[1])
    r = pt.render(state, view, spp=4096, sun_irradiance=(1, 1, 1), seed=3,
                  air=AIR)
    solid = 2 * math.pi * 2 * math.sin(
        0.5 * math.radians(SUN_HALF_ANGLE_DEG)) ** 2
    tau = (np.asarray(AIR["rayleigh"]) * AIR["rayleigh_height"]
           * math.exp(-20.0 / AIR["rayleigh_height"])
           + AIR["haze"] * AIR["haze_height"]
           * math.exp(-20.0 / AIR["haze_height"])) / to_sun[2]
    want = np.exp(-tau) / solid
    got = r.mean.reshape(-1, 3).mean(0)
    print("the sun's disc: tracer / exact =", np.round(got / want, 4))
    ok &= bool(np.all(np.abs(got / want - 1) < 3e-3))

    # The haze by a field: a field that is 0.25 everywhere, of four times
    # the haze, is the same haze. Two directions and the disc again.
    field = dict(AIR, haze=4 * AIR["haze"],
                 haze_field=np.full((4, 4, 4), 0.25, np.float32))
    for height, off, elevation in (VIEWS[2], VIEWS[5]):
        view = ViewState(camera_position=[0.0, 0.0, height],
                         azimuth=SUN[0] + off, elevation=elevation, fov=1.0,
                         output_size=size, render_size=size,
                         sun_azimuth=SUN[0], sun_elevation=SUN[1])
        a = pt.render(state, view, spp=16384, sun_irradiance=(1, 1, 1),
                      seed=3, air=AIR).mean.reshape(-1, 3)
        b = pt.render(state, view, spp=16384, sun_irradiance=(1, 1, 1),
                      seed=5, air=field).mean.reshape(-1, 3)
        z = (b.mean(0) - a.mean(0)) / np.sqrt(
            (a.var(0) + b.var(0)) / len(a))
        print(f"haze by a field, z {height:.0f} m elevation {elevation:.0f}: "
              f"field / closed form = {np.round(b.mean(0) / a.mean(0), 4)}, "
              f"z {np.round(z, 1)}")
        ok &= bool(np.all(np.abs(z) < 4))
    r = pt.render(state, view_disc, spp=4096, sun_irradiance=(1, 1, 1),
                  seed=3, air=field)
    got = r.mean.reshape(-1, 3).mean(0)
    print("the sun's disc through the field: tracer / exact =",
          np.round(got / want, 4))
    ok &= bool(np.all(np.abs(got / want - 1) < 1e-2))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
