#!/usr/bin/env python
"""A trial, not in the package: thin ice that lets more of what is behind it
through, as the path tracer's does.

    python benchmarking/2026-12-18-glimpse-thin-cloud/see_through.py \\
        --demo stratified --dir DIR --sheet OUT.png [--show-ice 0.5]
        [--show-liquid 0] [--view NAME ...]

The march's module is edited in memory. A stretch of cloud of depth tau, of
which the part s (--show-ice of its ice, --show-liquid of its droplets) is
turned so little that it counts as straight on, passes
    exp(-tau) + w (exp(-(tau - s)) - exp(-tau)),  w = 1 - (tau / 6.2)^3
of what is behind it instead of exp(-tau): the handover THIN_BEAM has, so an
opaque ray is as it was. The sun's disc keeps exp(-tau) (the spike draws the
light turned by the peak). Four pictures against the tracer's:

    now       the package
    backdrop  the whole ray is one stretch, and only sea and sky are behind it
    all       each stretch by itself: cloud behind cloud counts as behind
    scaled    no stretches and no w: every step of the view ray has the
              extinction 1 - s in place of 1, for what it hides and for what
              it adds, and the thin cloud's beam is raised by 1 / (1 - s) to
              keep its light. Opaque ice moves, as its light then comes from
              twice as deep.

Printed, by the ray's depth: each one's luminance over the tracer's (scaled
by --scale), rms of the log ratio, and the rays at the cutoff that moved.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thin_cloud as tc                                            # noqa: E402
from thin_change import TAU_VIEW, display                          # noqa: E402
from thin_cloud import SceneState, SoarRenderer, sa, shader        # noqa: E402
from thin_tables import LUM                                        # noqa: E402
from cloudyview import ice_share                                   # noqa: E402

START = "    var tau_view = 0.0;\n"
STEP = "            tau_view = tau_view + d_tau;\n"
CLEAR = ("            if (d_tau < EMPTY_DTAU_CUTOFF) {\n"
         "                tau_depth = 0.0;\n")
DONE = ("    col = col + (1.0 - thin_x * thin_x * thin_x) * thin_col;\n")
SKY = "        col = col + transmittance * sky;\n"
NO_DISC = ("        let no_disc = sky_radiance(dir, sun, u.sky_horizon, "
           "u.sky_bloom, vec3<f32>(0.0));\n"
           "        col = col + transmittance * no_disc\n")


def trial(source: str, kind: str, ice: float, liquid: float) -> str:
    if kind == "now":
        return source
    if kind == "scaled":
        return tc.replaced(source, [
            (START, START + "    var tau_full = 0.0;\n"),
            ("            let d_tau = sigma * dt;\n",
             "            var d_tau = sigma * dt;\n"),
            ("            tau_depth = tau_depth + d_tau;\n",
             "            tau_full = tau_full + d_tau;\n"
             f"            let keep = 1.0 - mix({liquid!r}, {ice!r}, "
             "ice_fraction_at(p));\n"
             "            d_tau = d_tau * keep;\n"
             "            tau_depth = tau_depth + d_tau;\n"),
            ("            var ms_thin = THIN_BEAM * ms;\n",
             "            var ms_thin = THIN_BEAM / keep * ms;\n"),
            ("                ms_thin = ms_thin + phase_diffraction_thin * "
             "beam;\n",
             "                ms_thin = ms_thin + phase_diffraction_thin / keep"
             " * beam;\n"),
            (SKY, NO_DISC + "            + exp(-tau_full) * (sky - no_disc);"
                            "\n")])
    step = (f"            show = show + d_tau * mix({liquid!r}, {ice!r}, "
            "ice_fraction_at(p));\n")
    pairs = [
        ("@fragment\nfn fs_main(",
         "fn see_gain(tau: f32, show: f32) -> f32 {\n"
         "    let x = min(tau / THIN_TAU_END, 1.0);\n"
         "    return 1.0 + (1.0 - x * x * x) * (exp(show) - 1.0);\n}\n"
         "@fragment\nfn fs_main("),
        (START, START + "    var show = 0.0;\n"),
        (STEP, STEP + step),
        # The disc's own transmittance is the full one.
        (SKY, NO_DISC + "            + exp(-tau_view) * (sky - no_disc);\n"),
    ]
    if kind == "backdrop":
        pairs += [(DONE, DONE + "    transmittance = transmittance * "
                                "see_gain(tau_view, show);\n")]
    else:
        pairs += [
            (CLEAR, "            if (d_tau < EMPTY_DTAU_CUTOFF) {\n"
                    "                if (tau_depth > 0.0) {\n"
                    "                    transmittance = transmittance * "
                    "see_gain(tau_depth, show);\n"
                    "                    show = 0.0;\n"
                    "                }\n"
                    "                tau_depth = 0.0;\n"),
            (DONE, DONE + "    transmittance = transmittance * "
                          "see_gain(tau_depth, show);\n")]
    return tc.replaced(source, pairs)


def bind_ice(r, sigma, share):
    """The ice's share where ice_fraction_at reads it."""
    wgpu = r.wgpu
    q = (np.zeros((1, 1, 1), np.uint8) if share is None
         else ice_share.ice_share(sigma, sigma * share))
    nx, ny, nz = q.shape
    tex = r.device.create_texture(
        size=(nz, ny, nx), dimension="3d", format="r8unorm",
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    r.device.queue.write_texture(
        {"texture": tex}, np.ascontiguousarray(q),
        {"bytes_per_row": nz, "rows_per_image": ny}, (nz, ny, nx))
    r._ice_frac_tex = tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--view", nargs="*", default=None)
    ap.add_argument("--show-ice", type=float, default=0.5)
    ap.add_argument("--show-liquid", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--sun-elevation", type=float, default=None)
    ap.add_argument("--scale", type=float, default=4.0)
    args = ap.parse_args()
    files = sorted(args.dir.glob(f"{args.demo}_*.npz"))
    if args.view:
        files = [f for f in files if f.stem.split("_", 1)[1] in args.view]
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)
    views = {f: tc.view_named(f.stem.split("_", 1)[1], spec, sigma, bmin,
                              bmax, np.load(f)["angle"].shape[1],
                              args.sun_elevation, args.fov) for f in files}
    kinds = ("now", "backdrop", "all", "scaled")
    out = {f: {} for f in files}
    for key in kinds + ("tau",):
        source = (tc.glimpse_source(shader.assemble("ocean"), TAU_VIEW, 1e9)
                  if key == "tau" else
                  trial(shader.assemble("ocean"), key, args.show_ice,
                        args.show_liquid))
        r = SoarRenderer(periodic=periodic, tone_map=False,
                         shader_source=source)
        r.upload_volume(sigma)
        bind_ice(r, sigma, share)
        m = r.surface_meta
        state = SceneState(
            bmin=bmin, bmax=bmax, periodic=periodic, dt_view=2 * step,
            dt_light=2 * step, ocean_enabled=key != "tau",
            ocean_fif_dx=tc.surface_cell_m("ocean", m),
            ocean_tile_extent=float(m["tile_extent_m"]),
            ocean_max_lod=int(m["mips"]) - 1)
        for f, v in views.items():
            if key != "tau":
                out[f][key] = r.render(state, v, frames=args.frames)
            out[f][key + " still"] = r.render(
                state, dataclasses.replace(v, jitter=False), frames=1)
        del r
    rows = []
    for f, o in out.items():
        z = np.load(f)
        unit = (z["cloud_sun"] @ LUM) / (z["sun_irradiance"] @ LUM)
        ref = z["picture"] * unit / args.scale
        tau = -np.log(np.maximum(z["T"], 1e-9))
        far = z["angle"] > 2
        print(f.stem)
        for a, b in ((0.1, 0.35), (0.35, 1), (1, 1.7), (1.7, 3), (3, 5)):
            k = far & (tau >= a) & (tau < b)
            if k.sum() < 200:
                continue
            t = ref[k] @ LUM
            print(f"  {a:4.2f}-{b:4.2f} {k.sum():6d}  " + "   ".join(
                f"{n} {(o[n][k] @ LUM).sum() / t.sum():.3f} "
                f"({np.sqrt(np.mean(np.log((o[n][k] @ LUM) / t) ** 2)):.3f})"
                for n in kinds))
        deep = o["tau still"][..., 0] >= -np.log(0.002)
        for n in kinds[1:]:
            d = np.abs(o[n + " still"] - o["now still"]).max(axis=-1)[deep]
            if d.size:
                rel = d / np.maximum(o["now still"].max(axis=-1)[deep], 1e-9)
                print(f"  {n}: of {d.size} rays at the cutoff {(d > 0).sum()} "
                      f"moved, {(rel > 0.02).sum()} by more than 2 %, median "
                      f"change {np.median(rel):.1%}")
        rows.append(np.concatenate([display(o[n]) for n in kinds]
                                   + [display(ref)], axis=1))
    Image.fromarray(np.concatenate(rows)).save(args.sheet)


if __name__ == "__main__":
    main()
