#!/usr/bin/env python
"""A demo's opening view five ways: the path tracer, and four marches.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/compare_views.py \\
        --demo congestus --fluence DIR --out DIR [--tally NAME] [--width 1920]
        [--spp 1024]

THE A/B BRANCH (ab-fitted-lighting). One picture a file, all of the demo
still's view, the same field, sun, sky (behold's, baked by bake_sky.py into
cases/sky_<demo>), tone map (the still's look) and a black sea:

    1_full-monte-carlo      the path tracer: paths from the camera, the
                            phase functions as tabulated;
    2_offline-cache         march_fit.py's marcher lit by the forward Monte
                            Carlo tally of the field;
    3_tier-1_one-ray        the marcher lit by the tier's network
    4_tier-2_three-rays     (shader/fit_tiers.json) fed the optical depths
    5_tier-3_ten-rays       along its rays from each cell;
    6_ceiling_large-network the marcher lit by ceiling_fit.py's much larger
                            network, which also knows where along each of
                            tier 3's rays the cloud is; where fitted.

Each of 2 to 6 comes twice. "a_even-scattering" is the marcher as soar's
A/B has it: the similarity-scaled cloud, every bit of light at a point
scattered evenly in all directions. "b_first-scatter-exact" takes the
sun's beam out of that and scatters it toward the camera by the phase
function itself (the top of march_fit.wgsl), which is what puts the bright
rims on cloud seen toward the sun.

1 against 2a is what even scattering costs (and the tally's cells of 4
voxels), 1 against 2b what is left of it; 2 against 3 to 6 is what the fit
costs. The sea is black in all because the tally has none: no light comes
from below.

The tally is the open-sided one (--tally where its files are not named for
the demo), since the path tracer renders one open box. The networks are
read at the cells' centres with rays through that one box, as they were
fitted; soar bakes the tiers at twice the resolution through its wrapped
field.

Also writes <name>.npy (linear radiance) beside each picture and
numbers.json: each march's luminance over cloud pixels against the path
tracer's.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
import levers                                                     # noqa: E402
import tiers_fit                                                  # noqa: E402
from march_fit import LUM, Marcher                                # noqa: E402
from still import tone_map                                        # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        phase_table_from_angles)

NAMES = {1: "3_tier-1_one-ray", 2: "4_tier-2_three-rays",
         3: "5_tier-3_ten-rays"}


def network(rows, x):
    """The shader's fit_illumination on (cells, 12) inputs: `rows` are the
    129 rows of four it reads (tiers_fit.py's packed())."""
    rows = np.asarray(rows, np.float64).reshape(129, 4)
    blocks = [x[:, 4 * c:4 * c + 4] for c in range(3)]

    def layer(first, inputs, bias):
        out = []
        for k in range(4):
            total = rows[bias + k]
            for c, block in enumerate(inputs):
                at = first + (k * len(inputs) + c) * 4
                total = total + block @ rows[at:at + 4]
            out.append(np.tanh(total))
        return out
    a = layer(0, blocks, 48)
    b = layer(52, a, 116)
    z = np.stack([sum(b[k] @ rows[120 + 2 * k + o] for k in range(4))
                  + rows[128][o] for o in range(2)], axis=-1)
    return np.logaddexp(0.0, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--fluence", type=Path, required=True)
    ap.add_argument("--tally", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--spp", type=int, default=1024)
    args = ap.parse_args()
    demo, tally = args.demo, args.tally or args.demo
    args.out.mkdir(parents=True, exist_ok=True)
    sky_dir = HERE / "cases" / f"sky_{demo}"
    look = json.loads((REPO / "web/soar/demos" / demo / "meta.json"
                       ).read_text())["still"]["look"]

    sigma, ice, state, view, sun = levers.load_still(demo, sky_dir,
                                                     args.width)
    state.ocean_enabled = True
    state.ocean_z = 0.0
    state.ocean_reflectance = (0.0, 0.0, 0.0)
    size = tuple(view.render_size)
    nx, ny, nz = sigma.shape
    box = np.asarray(state.bmax, np.float64) - np.asarray(state.bmin,
                                                          np.float64)
    voxel = box / (nx, ny, nz)
    sun_rgb = np.asarray(sun["sun_irradiance"], np.float64)
    sky = np.load(sky_dir / "sky.npy")
    elevation = np.arange(sky.shape[0]) / (sky.shape[0] - 1) * (0.5 * np.pi)
    weight = (np.sin(elevation) * np.cos(elevation))[:, None, None]
    sky_colour = (sky * weight).sum(axis=(0, 1))
    sky_rgb = sky_colour / (sky_colour @ LUM) * (sun_rgb @ LUM)

    def save(name, image):
        np.save(args.out / f"{name}.npy", image.astype(np.float32))
        from PIL import Image
        Image.fromarray((tone_map(np.nan_to_num(image), look) * 255 + 0.5
                         ).astype(np.uint8)).save(args.out / f"{name}.png")

    table = phase_table_from_angles
    pt = PathTracer()
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(sky)
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)

    # --- 1: the path tracer ---------------------------------------------------
    r = pt.render(state, view, spp=args.spp, sun_irradiance=sun_rgb, seed=1)
    if not r.complete or r.violations:
        raise SystemExit("the path tracer's render did not finish cleanly")
    mc = r.mean
    # Cloud pixels: a scattering every other path, and some light (a pixel
    # of thick cloud over the black sea can have none in 1024 paths).
    cloud = (r.scatterings > 0.5 * r.samples) & ((mc @ LUM) > 0)
    noise = float(np.median((r.luminance_se / (mc @ LUM))[cloud]))
    n = float(r.samples.sum(dtype=np.int64))
    numbers = {"demo": demo, "tally": tally, "size": list(size),
               "spp": args.spp, "path_tracer_seconds": r.seconds,
               "scatterings_per_path": float(r.scatterings.sum() / n),
               "cloud_noise_median": noise,
               "cloud_share_of_picture": float(cloud.mean()), "marches": {}}
    print(f"{demo} {size[0]} x {size[1]}: path traced {args.spp} spp in "
          f"{r.seconds:.0f} s, {r.scatterings.sum() / n:.0f} scatterings a "
          f"path, noise {noise:.3f}", flush=True)
    save("1_full-monte-carlo", mc)

    # --- the lights, on cells of 4 voxels: (sun's flux, sky's flux) ---------------
    F = args.fluence
    total = np.load(F / f"{tally}_flux_bands.npy").sum(axis=0,
                                                        dtype=np.float64)
    beam = np.load(F / f"{tally}_band0_beam.npy").astype(np.float64)
    phi_sky = np.load(F / f"{tally}_sky_flux.npy").astype(np.float64)
    cz, cy, cx = total.shape
    if (cx, cy, cz) != tuple(-(-v // 4) for v in (nx, ny, nz)):
        raise SystemExit(f"the tally's cells {(cx, cy, cz)} are not this "
                         f"field's {(nx, ny, nz)} in fours")
    # Each light: the sun's flux, beam and all, and the sky's.
    lights = {"2_offline-cache": (total, phi_sky)}

    az = np.radians(sun["sun_azimuth"])
    el = np.radians(sun["sun_elevation"])
    frame = tiers_fit.sun_frame([np.cos(el) * np.sin(az),
                                 np.cos(el) * np.cos(az), np.sin(el)])
    rays = tiers_fit.TIERS[3]
    tau = np.stack([pt.ray_tau(state, tiers_fit.direction(ray, frame)
                               ).reshape(-1) for ray in rays], axis=-1)
    # The beam with scattering through the forward peak counted as none,
    # at the cells' centres.
    thinned = np.exp(-(1.0 - 0.9999 * phase.PEAK_SHARE)
                     * tau[:, 0].astype(np.float64)).reshape(cz, cy, cx)
    fit = json.loads((REPO / "cloudyview/soar/shader/fit_tiers.json"
                      ).read_text())
    for tier, name in NAMES.items():
        x = tiers_fit.features(tau, tiers_fit.TIERS[tier])
        out = np.concatenate([
            network(fit["tiers"][str(tier)]["net"], x[i:i + (1 << 21)])
            for i in range(0, len(x), 1 << 21)])
        lights[name] = (beam + out[:, 0].reshape(cz, cy, cx),
                        fit["open_sky"] * out[:, 1].reshape(cz, cy, cx))
    # The large network (ceiling_fit.py), if it has been fitted: tier 3's
    # rays, each ray's optical depth in three stretches.
    ceiling = HERE / "cases" / "fit" / "ceiling_net.npz"
    if ceiling.exists():
        import ceiling_fit
        c = np.load(ceiling)
        if tuple(c["reaches_m"]) != ceiling_fit.REACHES_M:
            raise SystemExit("ceiling_net.npz was fitted on other reaches")
        x = ceiling_fit.inputs(ceiling_fit.ray_segments(pt, state, sun))
        parts = []
        for i in range(0, len(x), 1 << 20):
            a = x[i:i + (1 << 20)]
            for k in range(int(c["layers"]) - 1):
                a = np.tanh(a @ c[f"w{k}"].T + c[f"b{k}"])
            k = int(c["layers"]) - 1
            parts.append(np.logaddexp(0.0, a @ c[f"w{k}"].T + c[f"b{k}"]))
        del x
        out = np.concatenate(parts).astype(np.float64)
        lights["6_ceiling_large-network"] = (
            beam + out[:, 0].reshape(cz, cy, cx),
            float(c["open_sky"]) * out[:, 1].reshape(cz, cy, cx))
    del tau

    # --- march each ---------------------------------------------------------------
    pt.render(state, view, spp=1, sun_irradiance=sun_rgb)     # the uniforms
    marcher = Marcher(pt)
    cell_map = (box / (np.array((cx, cy, cz)) * 4 * voxel), np.zeros(3))
    lum_mc = mc @ LUM
    for base in sorted(lights):
        sun_flux, sky_flux = lights.pop(base)
        for name, light in (
                (f"{base}_a_even-scattering",
                 np.stack([sun_flux, sky_flux], axis=-1)),
                (f"{base}_b_first-scatter-exact",
                 np.stack([sun_flux - thinned, sky_flux, thinned,
                           np.zeros_like(thinned)], axis=-1))):
            light = np.maximum(light, 0.0)
            tex = marcher.grid(light, light.shape[-1])
            image = marcher.march(
                size, tex, cell_map, step_m=0.5 * voxel.min(),
                sun_rgb=sun_rgb, sky_rgb=sky_rgb,
                g_liquid=phase.asymmetry(*phase.liquid_phase()),
                g_ice=phase.asymmetry(*phase.ice_phase()),
                direct=light.shape[-1] == 4)[..., :3].astype(np.float64)
            del light
            tex.destroy()
            save(name, image)
            lum = image @ LUM
            ratio = lum[cloud] / lum_mc[cloud]
            logs = np.log(np.maximum(ratio, 1e-6))
            numbers["marches"][name] = {
                "sum_ratio": float(lum[cloud].sum() / lum_mc[cloud].sum()),
                "pixel_ratio_5_50_95": [float(v) for v in np.quantile(
                    ratio, (0.05, 0.5, 0.95))],
                "rms_log_ratio": float(np.sqrt(np.mean(
                    (logs - logs.mean()) ** 2))),
                "correlation": float(np.corrcoef(lum[cloud],
                                                 lum_mc[cloud])[0, 1]),
            }
            m = numbers["marches"][name]
            print(f"  {name:44s}: sum {m['sum_ratio']:.3f}, pixels "
                  f"5/50/95% {m['pixel_ratio_5_50_95'][0]:.2f} "
                  f"{m['pixel_ratio_5_50_95'][1]:.2f} "
                  f"{m['pixel_ratio_5_50_95'][2]:.2f}, rms log "
                  f"{m['rms_log_ratio']:.3f}, correlation "
                  f"{m['correlation']:.3f}", flush=True)
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    sys.exit(main())
