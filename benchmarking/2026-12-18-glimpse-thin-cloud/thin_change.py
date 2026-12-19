#!/usr/bin/env python
"""glimpse before and after a change to its lighting, on the views
thin_cloud.py has done.

    git archive REV cloudyview/soar/shader | tar x -C OLD
    python benchmarking/2026-12-18-glimpse-thin-cloud/thin_change.py \\
        --demo congestus --dir DIR --before OLD/cloudyview/soar/shader \\
        [--sheet OUT.png]

Adds to the demo's npz files, for thin_tables.py: `before` and `after` (the
cloud's own light, as thin_cloud.py's `own`), and the old light in two
parts, `fills` and `beam` (the beam's terms, their powder taken out).
Prints, from one frame of the whole picture without jitter, how many rays of
each kind changed: those that stop at the march's cutoff, those through thin
cloud, those that meet none. --sheet draws the whole pictures: before,
after, and the path tracer's at --scale (its thick cloud over glimpse's).
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thin_cloud as tc                                            # noqa: E402
from thin_cloud import SceneState, SoarRenderer, sa, shader        # noqa: E402
from thin_tables import LUM                                        # noqa: E402

TAU_VIEW = "vec3<f32>(tau_view)"
POWDER = "let scatter_weight = d_tau * powder * transmittance * air_t;"


def module(before=None) -> str:
    """The sea's module, with the files of the shader folder `before`."""
    source = shader.assemble("ocean")
    if before is None:
        return source
    pairs = [((shader.SHADER_DIR / f).read_text(), (before / f).read_text())
             for f in shader.shader_files("ocean")]
    pairs = [p for p in pairs if p[0] != p[1]]
    if not pairs:
        raise SystemExit(f"{before} is this tree's shader")
    return tc.replaced(source, pairs)


def display(hdr, exposure=4.0, gamma=1.66, white=15.0, shoulder=0.35):
    """tonemap.wgsl's curve at the app's settings."""
    e = np.maximum(hdr, 0.0) * exposure
    y = (e @ LUM)[..., None]
    k = np.clip((y - 1.0) / 2.0, 0.0, 1.0)
    k = shoulder * k * k * (3.0 - 2.0 * k)
    each = e * (1.0 + e / white ** 2) / (1.0 + e)
    whole = e * (1.0 + y / white ** 2) / (1.0 + y)
    m = np.clip(each + (whole - each) * k, 0.0, 1.0) ** (1.0 / gamma)
    return (m * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--sun-elevation", type=float, default=None)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--sheet", type=Path, default=None)
    args = ap.parse_args()
    files = sorted(args.dir.glob(f"{args.demo}_*.npz"))
    sigma, _, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, Path.home() / "code-and-data/cloudyview/data/demos",
        even=True)
    views = {}
    for f in files:
        width = np.load(f)["angle"].shape[1]
        views[f] = tc.view_named(f.stem.split("_", 1)[1], spec, sigma, bmin,
                                 bmax, width, args.sun_elevation, args.fov)
    out = {f: {} for f in files}
    old, new = module(args.before), module()
    own = tc.glimpse_source(old, tc.OWN, 1e9)
    for key, source, sea in (
            ("before", own, False),
            ("fills", tc.replaced(own, [(
                POWDER, POWDER.replace("powder", "0.0"))]), False),
            ("no powder", tc.replaced(own, [(
                POWDER, POWDER.replace("powder", "1.0"))]), False),
            ("after", tc.glimpse_source(new, tc.OWN, 1e9), False),
            ("tau", tc.glimpse_source(new, TAU_VIEW, 1e9), False),
            ("whole before", old, True), ("whole after", new, True)):
        r = SoarRenderer(periodic=periodic, tone_map=False,
                         shader_source=source)
        r.upload_volume(sigma)
        m = r.surface_meta
        state = SceneState(
            bmin=bmin, bmax=bmax, periodic=periodic, dt_view=2 * step,
            dt_light=2 * step, ocean_enabled=sea,
            ocean_fif_dx=tc.surface_cell_m("ocean", m),
            ocean_tile_extent=float(m["tile_extent_m"]),
            ocean_max_lod=int(m["mips"]) - 1)
        for f, v in views.items():
            still = dataclasses.replace(v, jitter=False)
            if key != "tau":
                out[f][key] = r.render(state, v, frames=args.frames)
            if sea or key == "tau":
                out[f][key + " still"] = r.render(state, still, frames=1)
        del r

    rows, count = [], np.zeros(6, int)
    largest = 0.0
    for f, o in out.items():
        z = dict(np.load(f))
        z["before"], z["after"] = o["before"], o["after"]
        z["fills"], z["beam"] = o["fills"], o["no powder"] - o["fills"]
        np.savez_compressed(f, **z)
        tau = o["tau still"][..., 0]
        d = np.abs(o["whole after still"] - o["whole before still"]
                   ).max(axis=-1)
        end = -np.log(0.002)
        for k, m in enumerate((tau >= end, (tau > 0.1) & (tau < 3),
                               tau == 0)):
            count[2 * k] += m.sum()
            count[2 * k + 1] += (d[m] > 0).sum()
        if (tau >= end).any():
            largest = max(largest, float(d[tau >= end].max()))
        unit = (z["cloud_sun"] @ LUM) / (z["sun_irradiance"] @ LUM)
        rows.append(np.concatenate(
            [display(o["whole before"]), display(o["whole after"]),
             display(z["picture"] * unit / args.scale)], axis=1))
    print(f"{args.demo}: rays that stop at the cutoff {count[0]}, changed "
          f"{count[1]} (largest {largest:.2g}); through cloud of depth 0.1 "
          f"to 3 {count[2]}, changed {count[3]}; through none {count[4]}, "
          f"changed {count[5]}")
    if args.sheet:
        from PIL import Image
        Image.fromarray(np.concatenate(rows)).save(args.sheet)


if __name__ == "__main__":
    main()
