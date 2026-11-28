#!/usr/bin/env python
"""Mitsuba's sun and sky for one sun position, as the path tracer takes them.

Needs Mitsuba, so run it with an environment that has the behold extra:

    uv run --extra behold python benchmarking/2026-11-28-full-monte-carlo/bake_sky.py \\
        --sun AZIMUTH ELEVATION --out DIR [--turbidity 2.0] [--albedo 0.5]

Writes sky.npy, the sky-only emitter's radiance (rows from the horizon to
the zenith, columns in azimuth from +y toward +x), and sun.json: the sun's
irradiance on a plane facing it, taken as the mean weight of the sun-only
emitter's direction samples, which is what a shadow ray toward it carries.
The model is behold's: Mitsuba's `sunsky` (Hosek-Wilkie).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROWS, COLS = 361, 1440


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sun", type=float, nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turbidity", type=float, default=2.0)
    ap.add_argument("--albedo", type=float, default=0.5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from cloudyview import radiative_transfer as rt

    to_sun = [float(v) for v in rt.sun_direction_to_sun(*args.sun)]
    base = {"type": "sunsky", "sun_direction": to_sun,
            "turbidity": args.turbidity, "albedo": args.albedo}
    sky = mi.load_dict({**base, "sun_scale": 0.0})
    sun = mi.load_dict({**base, "sky_scale": 0.0})
    e, a = np.meshgrid(np.linspace(0.0, 0.5 * math.pi, ROWS),
                       (np.arange(COLS) + 0.5) / COLS * 2 * math.pi,
                       indexing="ij")
    d = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)],
                 axis=-1).reshape(-1, 3).astype(np.float32)
    si = dr.zeros(mi.SurfaceInteraction3f, d.shape[0])
    si.wi = -mi.Vector3f(d[:, 0], d[:, 1], d[:, 2])
    table = np.array(sky.eval(si)).T.reshape(ROWS, COLS, 3)
    n = 1 << 22
    rng = mi.PCG32(size=n)
    _, weight = sun.sample_direction(
        dr.zeros(mi.Interaction3f, n),
        mi.Point2f(rng.next_float32(), rng.next_float32()))
    w = np.array(weight)
    irradiance = w.reshape(3, -1).mean(axis=1) if w.shape[0] == 3 \
        else w.mean(axis=0)
    np.save(args.out / "sky.npy", table.astype(np.float32))
    (args.out / "sun.json").write_text(json.dumps({
        "sun_azimuth": args.sun[0], "sun_elevation": args.sun[1],
        "sun_direction": to_sun, "sun_irradiance": irradiance.tolist(),
        "turbidity": args.turbidity, "ground_albedo": args.albedo,
        "model": "mitsuba sunsky"}, indent=1))
    print("sun irradiance", irradiance, "zenith sky", table[-1, 0])


if __name__ == "__main__":
    main()
