#!/usr/bin/env python
"""witness against the path tracer looking at the sun through thin cloud,
where the droplets' forward peak makes a corona.

    uv run --extra dev python benchmarking/2026-12-16-witness/corona.py \\
        --out DIR [--spp 1024] [--photons 2**26] \\
        [--tau-scale 1]

The scene, agreed with the tracer's side (Kestrel, 2026-12-16): a tiled
layer of droplets (scattering.liquid(), in colour) from 1000 to 1500 m,
256 x 256 x 20 voxels of 25 m, its column optical depth a smooth random
field from about 0.3 to 3; black all round (no sky table, no air, no sea);
the sun at elevation 35 degrees; the camera at 200 m looking at it, 20
degrees across, 512 x 512. The tracer follows the forward peak whole
(peak_share 0), so its corona is the phase function's own.

Inside the sun's disc a pixel is its share of the disc times the cloud's
transmittance times E / Omega in both renderers, so the disc and a ring of
two pixels round it are left out of the corona's scores; the disc itself is
compared on its own, pixels wholly inside it.

Writes tracer.npy, witness*.npy, and numbers.json: the ratio of witness to
the tracer by angle from the sun, the whole picture's scores, and the
costs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from cloudyview import scattering                                # noqa: E402
from cloudyview.atmosphere import Air                            # noqa: E402
from cloudyview.soar.lightbake import (LUM, FieldOnDevice,       # noqa: E402
                                       LightBaker, sun_direction)
from cloudyview.soar.lightmarch import LightMarcher               # noqa: E402
from cloudyview.soar.pathtracer import SUN_HALF_ANGLE_DEG          # noqa: E402
from cloudyview.soar.uniforms import (SceneState, ViewState,      # noqa: E402
                                      camera_basis)

SHAPE = (256, 256, 20)
VOXEL = 25.0
FLOOR = 1000.0
FILLED = slice(2, 18)           # clear of the taper in the outer voxels
TAU_RANGE = (0.3, 3.0)
SUN_AZ, SUN_EL = 0.0, 35.0
SIZE, FOV = (512, 512), 20.0
CAMERA = (3200.0, 3200.0, 200.0)
BINS_DEG = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0)


def layer(seed=3):
    """sigma: a lognormal column optical depth, smooth over ~1 km, spanning
    TAU_RANGE between its 1st and 99th percentiles, spread evenly over the
    filled voxels."""
    rng = np.random.default_rng(seed)
    n = SHAPE[0]
    k = np.fft.fftfreq(n, d=VOXEL)
    kk = np.hypot(k[:, None], k[None, :])
    noise = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n)))
                         * np.exp(-(kk * 1500.0) ** 2)).real
    lo, hi = np.quantile(noise, (0.01, 0.99))
    s = np.clip((noise - lo) / (hi - lo), 0.0, 1.0)
    tau = TAU_RANGE[0] * (TAU_RANGE[1] / TAU_RANGE[0]) ** s
    depth = (FILLED.stop - FILLED.start) * VOXEL
    sigma = np.zeros(SHAPE, np.float32)
    sigma[:, :, FILLED] = (tau / depth)[:, :, None]
    return sigma, tau


def angles_from_sun(view, sub=8):
    """Each pixel's mean angle from the sun's centre (degrees), and the
    share of it inside the disc, over sub x sub points."""
    forward, right, up = (np.asarray(b, np.float64)
                          for b in camera_basis(view.azimuth, view.elevation))
    w, h = view.output_size
    t = math.tan(math.radians(view.fov) / 2)
    off = (np.arange(sub) + 0.5) / sub
    ys, xs = np.mgrid[0:h, 0:w]
    px = xs[..., None, None] + off[None, None, None, :]
    py = ys[..., None, None] + off[None, None, :, None]
    x = (2 * px / w - 1) * t
    y = (1 - 2 * py / h) * t / (w / h)
    d = (forward + x[..., None] * right + y[..., None] * up)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    sun = sun_direction(SUN_AZ, SUN_EL)
    angle = np.degrees(np.arccos(np.clip(d @ sun, -1, 1)))
    inside = (angle <= SUN_HALF_ANGLE_DEG).mean(axis=(2, 3))
    return angle.mean(axis=(2, 3)), inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--photons", type=int, default=1 << 26)
    ap.add_argument("--tracer", type=Path, default=None,
                    help="a tracer.npz from an earlier run")
    ap.add_argument("--tau-scale", type=float, default=1.0,
                    help="multiplies the layer's optical depth")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sigma, tau = (a * args.tau_scale for a in layer())
    p = scattering.liquid()
    bmin = (0.0, 0.0, FLOOR)
    bmax = (SHAPE[0] * VOXEL, SHAPE[1] * VOXEL, FLOOR + SHAPE[2] * VOXEL)
    view = ViewState(camera_position=list(CAMERA), azimuth=SUN_AZ,
                     elevation=SUN_EL, fov=FOV, output_size=SIZE,
                     render_size=SIZE, sun_azimuth=SUN_AZ,
                     sun_elevation=SUN_EL)
    forward = camera_basis(SUN_AZ, SUN_EL)[0]
    if np.dot(forward, sun_direction(SUN_AZ, SUN_EL)) < 1 - 1e-9:
        raise SystemExit("the camera's azimuth convention is not the sun's")
    angle, inside = angles_from_sun(view)
    costs = {}

    if args.tracer is not None:
        z = np.load(args.tracer)
        tracer, tracer_se = z["mean"], z["luminance_se"]
        costs["tracer_s"] = float(z["seconds"])
    else:
        from cloudyview.soar.pathtracer import PathTracer
        pt = PathTracer(periodic=True)
        pt.upload_volume(sigma)
        pt.set_phase(p, peak_share=0.0)
        state = SceneState(bmin=list(bmin), bmax=list(bmax),
                           dt_view=0.5 * VOXEL, dt_light=0.5 * VOXEL,
                           periodic=True, ocean_enabled=False)
        r = pt.render(state, view, spp=args.spp, air=Air.none(),
                      sun_irradiance=(1.0, 1.0, 1.0), seed=7)
        if not r.complete or r.violations:
            raise SystemExit("the tracer's render did not finish cleanly")
        tracer, tracer_se = r.mean, r.luminance_se
        costs["tracer_s"] = r.seconds
        np.savez(args.out / "tracer.npz", mean=tracer,
                 luminance_se=tracer_se, seconds=r.seconds, spp=args.spp)
        print(f"tracer: {args.spp} spp in {r.seconds:.1f} s", flush=True)

    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=True,
                          ice_fraction=None)
    baker = LightBaker(field)
    light = baker.bake(sun_azimuth=SUN_AZ, sun_elevation=SUN_EL,
                       sun_irradiance=(1.0, 1.0, 1.0), liquid=p,
                       photons=args.photons, rounds=8)
    costs["bake_sun_s"] = light.stats["sun"]["seconds"]
    march = LightMarcher(baker, light, liquid=p)
    costs["tau_grid_s"] = march.tau_seconds
    costs["even_flux_s"] = march.even_seconds
    variants = {"witness": {}, "direct-tau": {"direct_tau": True},
                "first-scaled": {"through": "scaled"},
                "exact-beam": {"beam_thinned": False, "through": "scaled"},
                "first-exact": {"through": "exact"},
                "single-exact": {"beam_thinned": False, "through": "exact"}}
    images = {}
    for name, kw in variants.items():
        r = march.render(view, sub=4, **kw)
        images[name] = r.radiance.astype(np.float64)
        costs[f"march_{name}_s"] = r.seconds
        np.save(args.out / f"{name}.npy", r.radiance)
        print(f"march {name}: {r.seconds:.2f} s", flush=True)

    # Pixels clear of the disc by two pixels' width.
    pixel_deg = FOV / SIZE[0]
    clear = angle > SUN_HALF_ANGLE_DEG + 2.5 * pixel_deg
    whole_disc = inside >= 1.0
    lum_t = tracer @ LUM
    noise = float(np.median((tracer_se / np.maximum(lum_t, 1e-30))[clear]))
    out = {"costs": costs, "tracer_noise_median": noise,
           "tau_column": [float(tau.min()), float(np.median(tau)),
                          float(tau.max())], "variants": {}}
    print(f"tracer noise (luminance, median over the corona's pixels): "
          f"{noise:.4f}")
    for name, img in images.items():
        lum = img @ LUM
        rows = []
        for a, b in zip(BINS_DEG[:-1], BINS_DEG[1:]):
            m = clear & (angle >= a) & (angle < b)
            if not m.any():
                continue
            rows.append({"deg": [a, b], "pixels": int(m.sum()),
                         "ratio_rgb": (img[m].sum(0) / tracer[m].sum(0)
                                       ).tolist(),
                         "tracer_rgb": tracer[m].mean(0).tolist()})
        disc = (img[whole_disc].sum(0) / tracer[whole_disc].sum(0)).tolist()
        r = lum[clear] / lum_t[clear]
        out["variants"][name] = {
            "by_angle": rows, "disc_ratio_rgb": disc,
            "corona_sum_ratio": float(lum[clear].sum() / lum_t[clear].sum()),
            "correlation": float(np.corrcoef(lum[clear], lum_t[clear])[0, 1]),
            "pixel_ratio_5_50_95": np.quantile(r, (0.05, 0.5, 0.95)).tolist()}
        v = out["variants"][name]
        print(f"{name}: corona sum {v['corona_sum_ratio']:.3f}, correlation "
              f"{v['correlation']:.3f}, pixels 5/50/95% "
              f"{' '.join(f'{q:.2f}' for q in v['pixel_ratio_5_50_95'])}; "
              f"disc {' '.join(f'{q:.4f}' for q in disc)}")
        for row in rows:
            print(f"   {row['deg'][0]:4.1f}-{row['deg'][1]:4.1f} deg "
                  f"{row['pixels']:7d} px  witness/tracer "
                  f"{' '.join(f'{q:.3f}' for q in row['ratio_rgb'])}")
    edges = np.arange(0.0, 15.05, 0.1)
    which = np.digitize(angle, edges) - 1
    keep = clear & (which >= 0) & (which < len(edges) - 1)
    counts = np.bincount(which[keep], minlength=len(edges) - 1)
    profile = {"deg": edges.tolist(), "tracer": [
        (np.bincount(which[keep], tracer[keep][:, c], len(edges) - 1)
         / np.maximum(counts, 1)).tolist() for c in range(3)]}
    for name, img in images.items():
        profile[name] = [(np.bincount(which[keep], img[keep][:, c],
                                      len(edges) - 1)
                          / np.maximum(counts, 1)).tolist() for c in range(3)]
    out["profile"] = profile
    (args.out / "numbers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
