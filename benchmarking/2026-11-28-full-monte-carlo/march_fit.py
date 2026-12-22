#!/usr/bin/env python
"""A ray march lit by a function of optical depth, against the path tracer.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/march_fit.py \\
        --demo congestus --sky DIR --fluence DIR --out DIR [--width 960]

The question: if a marcher knew, at each point of the cloud, only the
optical depth toward the sun (and perhaps the one straight up), how close
would its picture come to the transport solution?

The marcher (march_fit.wgsl) works in the similarity-scaled cloud: the
extinction along a camera ray is (1 - albedo g) of the field's, and each
step emits the light there, a scalar flux, evenly in all directions. The
light is the sun's and the sky's scalar fluxes at each point, phi_sun
(direct beam included) and phi_sky, and comes from one of:

    tally     the forward Monte Carlo tally of the field (behold_fluence.py
              on branch behold-majorants): the truth, per cell of 4 voxels;
    f(sun)    phi_sun as the tally's mean at each optical depth toward the
              sun, and phi_sky as its mean at each optical depth straight
              up, read at every corner of 2-voxel bricks from the optical
              depths there;
    f(sun,down)  phi_sun as the tally's mean at each pair of the depth
              toward the sun and the depth straight down, and phi_sky at
              each pair of the depths straight up and straight down.

Each is set beside the path tracer's render of the same scene, with a black
sea in both (the tally has no sea, and no light from below the horizon). "tally" against the path tracer shows what
knowing only a scalar flux costs (and the tally's 40 m cells); the fits
against "tally" show what knowing only the optical depths costs.

Writes <demo>_<variant>.npy (linear radiance), <demo>_fit.json and
<demo>_march_fit.png.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
import levers                                                     # noqa: E402
from still import tone_map                                        # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar import shader                                # noqa: E402
from cloudyview.soar.pathtracer import (PathTracer,               # noqa: E402
                                        params_layout,
                                        phase_table_from_angles)
from cloudyview.soar.uniforms import UNIFORM_NBYTES               # noqa: E402

LUM = np.array((0.2126, 0.7152, 0.0722))
ALBEDO = 0.9999
MARCH_ROW = 1 << 20          # march_fit.wgsl's MF_ROW
T_BINS = np.concatenate(([0.0], np.geomspace(0.02, 300.0, 49), [np.inf]))


def block_mean(a, n):
    """Means over blocks of n along each axis of an (x, y, z) array, the
    last block of an axis taking what is left."""
    out = a
    for axis in range(3):
        size = out.shape[axis]
        starts = np.arange(0, size, n)
        sums = np.add.reduceat(out, starts, axis=axis, dtype=np.float64)
        counts = np.minimum(starts + n, size) - starts
        shape = [1, 1, 1]
        shape[axis] = -1
        out = sums / counts.reshape(shape)
    return out


def binned_mean(keys, bins, values, weights):
    """The weighted mean of `values` in each cell of the grid of `bins`
    (one array of edges per key), and each sample's cell."""
    index = [np.clip(np.searchsorted(b, k, side="right") - 1, 0, len(b) - 2)
             for k, b in zip(keys, bins)]
    shape = tuple(len(b) - 1 for b in bins)
    flat = np.ravel_multi_index(index, shape)
    top = np.bincount(flat, weights * values, np.prod(shape))
    bottom = np.bincount(flat, weights, np.prod(shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        table = np.where(bottom > 0, top / bottom, 0.0)
    return table, flat


def explained(values, fitted, weights):
    mean = np.average(values, weights=weights)
    return 1.0 - (np.sum(weights * (values - fitted) ** 2)
                  / np.sum(weights * (values - mean) ** 2))


class Marcher:
    """march_fit.wgsl on the path tracer's device, reading its scene."""

    def __init__(self, pt):
        self.pt, d, wgpu = pt, pt.device, pt.wgpu
        self.module = d.create_shader_module(code=shader.specialize(
            shader.assemble_program("pathtrace")
            + (HERE / "march_fit.wgsl").read_text(),
            periodic=False, nested=False))
        vis = wgpu.ShaderStage.COMPUTE
        tex3d = {"sample_type": "float", "view_dimension": "3d"}
        self.layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 4, "visibility": vis,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 5, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            {"binding": 6, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 11, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 12, "visibility": vis, "texture": tex3d},
            {"binding": 13, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 14, "visibility": vis, "buffer": {"type": "storage"}},
        ])
        self.pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                pt._scene_layout, pt._empty_layout, self.layout]),
            compute={"module": self.module, "entry_point": "mf_march"})
        self.params = d.create_buffer(size=96, usage=(
            wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST))
        self.scene_group = d.create_bind_group(layout=pt._scene_layout, entries=[
            {"binding": 0, "resource": {"buffer": pt._uniform_buf, "offset": 0,
                                        "size": UNIFORM_NBYTES}},
            {"binding": 1, "resource": pt._vol_tex.create_view()},
            {"binding": 2, "resource": pt._clamp_sampler},
            {"binding": 3, "resource": pt._dummy_2d.create_view()},
            {"binding": 4, "resource": pt._clamp_sampler},
            {"binding": 5, "resource": pt._dummy_3d.create_view()},
            {"binding": 6, "resource": pt._clamp_sampler},
            {"binding": 7, "resource": pt._dummy_3d.create_view()},
            {"binding": 8, "resource": (pt._ice_tex or pt._dummy_3d
                                        ).create_view()},
        ])

    def grid(self, array_zyx, channels):
        """An (z, y, x[, c]) array as a half-precision 3D texture stored
        like the field (width z, height y, depth x)."""
        a = np.asarray(array_zyx, np.float32)
        if channels == 1:
            a = a[..., None]
        z, y, x, c = a.shape
        half = np.ascontiguousarray(
            a.transpose(2, 1, 0, 3).astype(np.float16))
        fmt = {1: "r16float", 2: "rg16float", 4: "rgba16float"}[c]
        tex = self.pt.device.create_texture(
            size=(z, y, x), dimension="3d", format=fmt,
            usage=(self.pt.wgpu.TextureUsage.TEXTURE_BINDING
                   | self.pt.wgpu.TextureUsage.COPY_DST))
        step = max(1, (1 << 26) // (y * z * c * 2))
        for i0 in range(0, x, step):
            slab = half[i0:i0 + step]
            self.pt.device.queue.write_texture(
                {"texture": tex, "origin": (0, 0, i0)}, slab,
                {"bytes_per_row": z * c * 2, "rows_per_image": y},
                (z, y, slab.shape[0]))
        return tex

    def march(self, size, light, light_map, *, step_m, sun_rgb, sky_rgb,
              g_liquid, g_ice, direct=False):
        """One picture. `light` is a texture from grid(): the sun's flux
        and the sky's, and with `direct` a third channel, the sun's beam,
        which is then scattered by the phase functions' rests (the top of
        march_fit.wgsl; the sun's flux is then without that beam, and the
        texture has four channels). `light_map` is (scale, offset) per axis
        taking a position's fraction of the box to the texture's
        coordinate."""
        d, wgpu = self.pt.device, self.pt.wgpu
        w, h = size
        p = np.zeros(24, np.float32)
        p[0:3], p[3] = light_map[0], step_m
        p[4:7], p[7] = light_map[1], ALBEDO
        p[8:11], p[11] = sun_rgb, g_liquid
        p[12:15], p[15] = sky_rgb, g_ice
        p.view(np.uint32)[17] = 1 if direct else 0
        p[18] = phase.PEAK_SHARE
        d.queue.write_buffer(self.params, 0, p.tobytes())
        out = d.create_buffer(size=w * h * 16, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        pt = self.pt
        group = d.create_bind_group(layout=self.layout, entries=[
            {"binding": 0, "resource": {"buffer": pt._params_buf, "offset": 0,
                                        "size": params_layout().nbytes}},
            {"binding": 4, "resource": {"buffer": pt._phase_buf[1],
                                        "offset": 0,
                                        "size": pt._phase_buf[1].size}},
            {"binding": 5, "resource": pt._sky_tex.create_view()},
            {"binding": 6, "resource": pt._sky_sampler},
            {"binding": 11, "resource": {"buffer": self.params, "offset": 0,
                                         "size": 96}},
            {"binding": 12, "resource": light.create_view()},
            {"binding": 13, "resource": pt._clamp_sampler},
            {"binding": 14, "resource": {"buffer": out, "offset": 0,
                                         "size": out.size}},
        ])
        # In strips, so that no one dispatch runs long.
        rows = 8
        for y0 in range(0, h, rows):
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipeline)
            cp.set_bind_group(0, self.scene_group)
            cp.set_bind_group(1, pt._empty_group)
            cp.set_bind_group(2, group)
            first = y0 * w
            count = min(rows, h - y0) * w
            # The strip's first pixel rides in the dispatch's y.
            if first % 64:
                raise ValueError("the width times 8 must be a multiple of 64")
            cp.dispatch_workgroups(math.ceil(count / 64), 1, 1)
            cp.end()
            d.queue.write_buffer(self.params, 64,
                                 np.array([first], np.uint32).tobytes())
            d.queue.submit([enc.finish()])
        image = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(
            h, w, 4).copy()
        out.destroy()
        return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--sky", type=Path, required=True)
    ap.add_argument("--fluence", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--fit-from", type=Path, default=None,
                    help="another run's _fit.json: light this scene with "
                         "that scene's fitted functions instead of its own")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    demo = args.demo
    g_liquid = phase.asymmetry(*phase.liquid_phase())
    g_ice = phase.asymmetry(*phase.ice_phase())

    sigma, ice, state, view, sun = levers.load_still(demo, args.sky,
                                                     args.width)
    # The tally has no sea and no light from below: a black sea here.
    state.ocean_enabled = True
    state.ocean_z = 0.0
    state.ocean_reflectance = (0.0, 0.0, 0.0)
    size = tuple(view.render_size)
    nx, ny, nz = sigma.shape
    box = np.asarray(state.bmax, np.float64) - np.asarray(state.bmin,
                                                          np.float64)
    voxel = box / (nx, ny, nz)
    sun_rgb = np.asarray(sun["sun_irradiance"], np.float64)
    sky = np.load(args.sky / "sky.npy")
    # The sky's colour: its irradiance on a level plane, to unit luminance.
    elevation = (np.arange(sky.shape[0]) + 0.0) / (sky.shape[0] - 1) * (
        0.5 * np.pi)
    weight = (np.sin(elevation) * np.cos(elevation))[:, None, None]
    sky_colour = (sky * weight).sum(axis=(0, 1))
    sky_colour /= sky_colour @ LUM
    sky_rgb = sky_colour * (sun_rgb @ LUM)

    table = phase_table_from_angles
    pt = PathTracer()
    pt.set_phase(table(*phase.liquid_phase()), table(*phase.ice_phase()),
                 liquid_rest=table(*phase.liquid_rest()),
                 ice_rest=table(*phase.ice_rest()),
                 peak_share=phase.PEAK_SHARE)
    pt.set_sky(sky)

    # --- the path tracer's picture ------------------------------------------
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)
    r = pt.render(state, view, spp=args.spp, sun_irradiance=sun_rgb, seed=1)
    if not r.complete or r.violations:
        raise SystemExit("the path tracer's render did not finish cleanly")
    mc = r.mean
    cloud = r.scatterings > 0.5 * r.samples
    np.save(args.out / f"{demo}_mc.npy", mc.astype(np.float32))
    print(f"{demo} {size[0]} x {size[1]}: path traced {args.spp} spp in "
          f"{r.seconds:.1f} s; cloud {cloud.mean():.2f} of the picture",
          flush=True)

    # --- the direct beam, exp(-tau_sun), at the corners of 2-voxel bricks ----------
    pt.upload_volume(sigma, ice_fraction=ice, brick=2)
    pt.render(state, view, spp=1, sun_irradiance=sun_rgb)
    tau_fine = pt.sun_tau_corners.astype(np.float32)             # (z, y, x)
    fine = np.asarray(tau_fine.shape)                            # corners
    # A corner sits at corner x 2 voxels from the box's low face; the last
    # may overhang the box. The texture's coordinate of a corner is
    # (corner + 0.5) / corners.
    fine_map = (box / (2 * voxel * fine[::-1]), 0.5 / fine[::-1])

    # --- the tally, on cells of 4 voxels ------------------------------------------
    F = args.fluence
    phi_sun = np.load(F / f"{demo}_flux_bands.npy").sum(axis=0,
                                                         dtype=np.float64)
    phi_sky = np.load(F / f"{demo}_sky_flux.npy").astype(np.float64)
    cz, cy, cx = phi_sun.shape
    if (cx, cy, cz) != tuple(-(-n // 4) for n in (nx, ny, nz)):
        raise SystemExit(f"the tally's cells {(cx, cy, cz)} are not this "
                         f"field's {(nx, ny, nz)} in fours")
    # The beam's mean over each cell (the trapezoid rule over the cell's
    # 3 x 3 x 3 corners of 2-voxel bricks), and the optical depth that
    # would give it.
    w3 = np.array([0.25, 0.5, 0.25])
    beam_cell = np.zeros((cz, cy, cx))
    for k in range(3):
        for j in range(3):
            for i in range(3):
                part = np.exp(-tau_fine[k::2, j::2, i::2].astype(np.float64))
                part = np.pad(part, [(0, max(0, n - s)) for n, s in zip(
                    (cz, cy, cx), part.shape)], mode="edge")[:cz, :cy, :cx]
                beam_cell += w3[k] * w3[j] * w3[i] * part
    tau_cell = -np.log(np.maximum(beam_cell, 1e-300))
    sigma_cell = block_mean(sigma, 4).transpose(2, 1, 0)         # (z, y, x)
    dz_cell = np.minimum(np.arange(cz) * 4 + 4, nz) - np.arange(cz) * 4
    column = sigma_cell * (dz_cell * voxel[2])[:, None, None]
    # Optical depth straight up from each cell's centre.
    up_cell = np.cumsum(column[::-1], axis=0)[::-1] - 0.5 * column
    down_cell = np.cumsum(column, axis=0) - 0.5 * column

    cloudy = sigma_cell > 0
    wts = sigma_cell[cloudy]
    keys = (tau_cell[cloudy], up_cell[cloudy], down_cell[cloudy])
    f1_sun, at1 = binned_mean(keys[:1], [T_BINS], phi_sun[cloudy], wts)
    f1_sky, at1u = binned_mean(keys[1:2], [T_BINS], phi_sky[cloudy], wts)
    f2_sun, at2 = binned_mean((keys[0], keys[2]), [T_BINS, T_BINS],
                              phi_sun[cloudy], wts)
    f2_sky, at2u = binned_mean((keys[1], keys[2]), [T_BINS, T_BINS],
                               phi_sky[cloudy], wts)
    report = {
        "demo": demo, "bins": T_BINS[:-1].tolist(),
        "sun_elevation": sun["sun_elevation"],
        "cloudy_cells": int(cloudy.sum()),
        "explained_sun_by_tau_sun": explained(
            phi_sun[cloudy], f1_sun.ravel()[at1], wts),
        "explained_sun_by_tau_sun_and_down": explained(
            phi_sun[cloudy], f2_sun.ravel()[at2], wts),
        "explained_sky_by_tau_up": explained(
            phi_sky[cloudy], f1_sky.ravel()[at1u], wts),
        "explained_sky_by_tau_up_and_down": explained(
            phi_sky[cloudy], f2_sky.ravel()[at2u], wts),
        "f_sun": f1_sun.tolist(), "g_sky": f1_sky.tolist(),
        "f_sun_2d": f2_sun.tolist(), "g_sky_2d": f2_sky.tolist(),
    }
    print("share of the variance of the scalar flux over cloudy cells "
          "(weighted by extinction) that the fit accounts for:")
    for k in ("explained_sun_by_tau_sun", "explained_sun_by_tau_sun_and_down",
              "explained_sky_by_tau_up", "explained_sky_by_tau_up_and_down"):
        print(f"  {k}: {report[k]:.3f}")
    (args.out / f"{demo}_fit.json").write_text(json.dumps(report))
    if args.fit_from is not None:
        other = json.loads(args.fit_from.read_text())
        if other["bins"] != report["bins"]:
            raise SystemExit("--fit-from was made on other bins")
        f1_sun, f1_sky = np.array(other["f_sun"]), np.array(other["g_sky"])
        f2_sun = np.array(other["f_sun_2d"])
        f2_sky = np.array(other["g_sky_2d"])
        print(f"lighting from {other['demo']}'s fit (sun "
              f"{other['sun_elevation']} degrees up; this scene's "
              f"{sun['sun_elevation']})")

    # --- the fits read at the corners of 2-voxel bricks -----------------------------
    # Optical depth straight up from each corner: the columns of 2-voxel
    # blocks above it, the four blocks about a corner averaged.
    half = block_mean(sigma, 2).transpose(2, 1, 0)               # (z, y, x)
    dz = np.minimum(np.arange(half.shape[0]) * 2 + 2, nz) - np.arange(
        half.shape[0]) * 2
    above = np.cumsum((half * (dz * voxel[2])[:, None, None])[::-1],
                      axis=0)[::-1]
    del half
    above = np.concatenate([above, np.zeros((1,) + above.shape[1:])], axis=0)
    above = np.pad(above, ((0, 0), (1, 1), (1, 1)), mode="edge")
    up_fine = 0.25 * (above[:, :-1, :-1] + above[:, 1:, :-1]
                      + above[:, :-1, 1:] + above[:, 1:, 1:])
    del above
    up_fine = up_fine[:fine[0], :fine[1], :fine[2]]
    if up_fine.shape != tau_fine.shape:
        raise SystemExit(f"corner grids differ: {up_fine.shape} and "
                         f"{tau_fine.shape}")
    down_fine = up_fine[:1] - up_fine

    def cell_of(values):
        return np.clip(np.searchsorted(T_BINS, values.ravel(), side="right")
                       - 1, 0, len(T_BINS) - 2)
    in_sun, in_up, in_down = (cell_of(tau_fine), cell_of(up_fine),
                              cell_of(down_fine))
    del up_fine, down_fine
    pair_sun = in_sun * (len(T_BINS) - 1) + in_down
    pair_sky = in_up * (len(T_BINS) - 1) + in_down
    shape = tuple(fine) + (2,)
    lightings = {
        "tally": (np.stack([phi_sun, phi_sky], axis=-1),
                  (box / (np.array((cx, cy, cz)) * 4 * voxel), np.zeros(3))),
        "f(sun)": (np.stack([f1_sun[in_sun], f1_sky[in_up]], axis=-1
                            ).astype(np.float32).reshape(shape), fine_map),
        "f(sun,down)": (np.stack([f2_sun.ravel()[pair_sun],
                                  f2_sky.ravel()[pair_sky]], axis=-1
                                 ).astype(np.float32).reshape(shape),
                        fine_map),
    }
    del in_sun, in_up, in_down, pair_sun, pair_sky

    # --- march each ---------------------------------------------------------------
    pt.upload_volume(sigma, ice_fraction=ice, brick=4)
    pt.render(state, view, spp=1, sun_irradiance=sun_rgb)   # the uniforms
    marcher = Marcher(pt)
    pictures = {"path traced": mc}
    for name in list(lightings):
        light, light_map = lightings.pop(name)
        tex = marcher.grid(np.maximum(light, 0.0), 2)
        del light
        image = marcher.march(size, tex, light_map,
                              step_m=0.5 * voxel.min(), sun_rgb=sun_rgb,
                              sky_rgb=sky_rgb, g_liquid=g_liquid, g_ice=g_ice)
        pictures[name] = image[..., :3].astype(np.float64)
        tex.destroy()
        np.save(args.out / f"{demo}_{name.replace('(', '_').replace(')', '').replace(',', '_')}.npy",
                image[..., :3])

    # --- numbers and the figure ------------------------------------------------------
    lum_mc = mc @ LUM
    print("luminance over cloud pixels, against the path tracer:")
    for name, image in pictures.items():
        if name == "path traced":
            continue
        lum = image @ LUM
        ratio = lum[cloud] / lum_mc[cloud]
        logs = np.log(ratio)
        print(f"  {name:11s}: sum ratio {lum[cloud].sum() / lum_mc[cloud].sum():.3f}, "
              f"pixel ratio 5/50/95%: {np.quantile(ratio, 0.05):.2f} "
              f"{np.median(ratio):.2f} {np.quantile(ratio, 0.95):.2f}, "
              f"rms of log ratio {np.sqrt(np.mean((logs - logs.mean()) ** 2)):.3f}, "
              f"correlation {np.corrcoef(lum[cloud], lum_mc[cloud])[0, 1]:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    look = json.loads((REPO / "web/soar/demos" / demo / "meta.json"
                       ).read_text())["still"]["look"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.1), dpi=200)
    titles = {"path traced": "full Monte Carlo",
              "tally": "ray march, light at each point from the Monte Carlo "
                       "tally",
              "f(sun)": "ray march, light = f(optical depth to sun) + "
                        "g(optical depth straight up)",
              "f(sun,down)": "ray march, light = f(depth to sun, depth "
                             "down) + g(depth up, depth down)"}
    for ax, (name, image) in zip(axes.ravel(), pictures.items()):
        ax.imshow(tone_map(np.nan_to_num(image), look))
        ax.set_title(titles[name], fontsize=7, pad=3)
        ax.set_axis_off()
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.955, 0.01, 0.07)
    fig.savefig(args.out / f"{demo}_march_fit.png")
    print(f"wrote {args.out / f'{demo}_march_fit.png'}")


if __name__ == "__main__":
    sys.exit(main())
