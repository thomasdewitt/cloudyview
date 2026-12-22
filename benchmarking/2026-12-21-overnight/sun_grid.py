"""The grid of the optical depth toward the sun, of places (lm_tau) and of
lines to the sun (lm_tau_lines): how long each takes to fill, and how far each
is from a march to the sun. march.md has the numbers.

    sun_grid.py times DEMO [--elevation 12] [--divisor 2]
    sun_grid.py points DEMO [--elevation 12]
    sun_grid.py pictures DEMO --view down30 [--seeds 6]
    sun_grid.py again DEMO --seconds 100

times: a fill of each. points: the sun's beam (exp(-tau)) read from each grid
and marched, at random points of the box's air, of its cloud and of its floor.
pictures: a view through each, and through the march to the sun from every
point (direct_tau), clear pixels and cloudy ones apart. again: fills and
frames over and over, for a card that hangs.
"""
import argparse
import dataclasses
import gc
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools"),
                str(HERE.parent / "2026-12-18-witness-perf")]
import tier_profile as tp                                      # noqa: E402
import wgpu                                                    # noqa: E402
from cloudyview.soar import lightmarch as lmh, shader          # noqa: E402
from cloudyview.soar.uniforms import ViewState                 # noqa: E402

GRIDS = {"places": -1.0, "lines": lmh.LINES_SHEAR}      # LINES_SHEAR that gives each
POINTS = 1 << 16
AT_POINTS = """
fn at_random(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return f32(x >> 8u) / 16777216.0;
}
@compute @workgroup_size(64)
fn at_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + lm.row_base;
    if (i >= arrayLength(&lm_out)) { return; }
    // Every other point is on the floor.
    let part = vec3<f32>(at_random(4u * i), at_random(4u * i + 1u),
                         select(at_random(4u * i + 2u), 0.0, i % 2u == 0u));
    let p = u.bmin + part * (u.bmax - u.bmin);
    lm_out[i] = vec4<f32>(lm_tau_to(p, u.sun_dir, MC_FAR), lm_tau_grid(p),
                          sample_sigma(p), f32(i % 2u));
}
"""


def marcher(a, light, kind, **more):
    lmh.LINES_SHEAR = GRIDS[kind]
    return lmh.LightMarcher(a.baker, light, liquid=a.liquid, ice=a.ice,
                            tau_divisor=a.divisor, **more)


def crossed(a, m):
    """The most texels a line of m's grid crosses between two levels."""
    f = a.field
    if m.tau_lines is None:
        return 0.0
    gap = (np.max(np.diff(f.z_levels)) if f.uneven
           else (f.bmax[2] - f.bmin[2]) / f.shape[2])
    return (max(map(abs, m.tau_lines.shear)) * gap
            * f.shape[2] / m.tau_lines.levels)


def times(a, light):
    for kind in GRIDS:
        took = []
        for _ in range(1 if kind == "places" else 3):
            m = marcher(a, light, kind, lit=False)
            took.append(m.tau_seconds)
            size, shear = m.tau_tex.size, crossed(a, m)
            m.tau_tex.destroy()
            del m
            gc.collect()
        print(f"{a.demo} sun {light.sun_elevation:g} deg, grid {size} of "
              f"{kind} (shear {shear:.2f}): {min(took):.3f} s, "
              f"{2 * np.prod(size) / 2 ** 20:.0f} MiB", flush=True)


def points(a, light):
    f = a.field
    for kind in GRIDS:
        m = marcher(a, light, kind)
        d = m.device
        module = d.create_shader_module(code=shader.specialize(
            shader.assemble_program("lightmarch") + AT_POINTS,
            periodic=f.periodic, nested=False, tone_map=False,
            uneven_levels=f.uneven, field_bricks=f.store.bricks))
        pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                f.scene_layout, f.empty_layout, m.layout]),
            compute={"module": module, "entry_point": "at_points"})
        out = d.create_buffer(size=16 * POINTS, usage=(
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        p = m._params((1, 1), sub=1, step_voxels=1.0, seed=0)
        scene, group = f.scene_group(light_tau=m.tau_tex), m.march_group(out)
        # In jobs of about .1 s: a driver ends one at 2 s and the card's
        # other work with it.
        done, n = 0, 4
        while done < POINTS:
            lmh.params_layout().write(p, row_base=done)
            d.queue.write_buffer(m.params_buf, 0, p.tobytes())
            t = time.perf_counter()
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, scene)
            cp.set_bind_group(1, f.empty_group)
            cp.set_bind_group(2, group)
            cp.dispatch_workgroups(n)
            cp.end()
            d.queue.submit([enc.finish()])
            a.baker._wait()
            done += 64 * n
            n = min(max(int(n * 0.1 / (time.perf_counter() - t)), 1), 4 * n, 256)
        marched, read, sigma, above = np.frombuffer(
            d.queue.read_buffer(out), np.float32).reshape(-1, 4).T.astype(float)
        line = f"{a.demo} sun {light.sun_elevation:g} deg {kind} (shear {crossed(a, m):.1f})"
        # In cloud the beam is thinned by c, about .15 (params.wgsl).
        for name, at, c in (("air", (sigma <= 0) & (above > 0), 1.0),
                            ("cloud", sigma > 0, 0.15),
                            ("floor", above == 0, 1.0)):
            off = np.exp(-c * read[at]) - np.exp(-c * marched[at])
            line += f" | {name} mean {off.mean():+.5f} rms {np.sqrt((off ** 2).mean()):.4f}"
        print(line, flush=True)
        m.tau_tex.destroy()
        del m
        gc.collect()


def view_of(a, light):
    v = a.views[a.view]
    return ViewState(camera_position=v["position"], azimuth=v["azimuth"],
                     elevation=v["elevation"], fov=v.get("fov", 100.0),
                     output_size=a.size, render_size=a.size,
                     sun_azimuth=light.sun_azimuth,
                     sun_elevation=light.sun_elevation)


def pictures(a, light):
    """The pictures' squares are of two halves of each arm's seeds against two
    exact pictures, multiplied, so that noise adds nothing to their mean; where
    noise still hides them the RMS reads 0."""
    got = {}
    for arm, kind, first in (("exact", "lines", 1000), ("exact2", "lines", 2000),
                             ("places", "places", 0), ("lines", "lines", 3000)):
        m = marcher(a, light, kind)
        frames = [m.render(view_of(a, light), seed=first + s, sub=2,
                           sun_disc=False, step_voxels=1.0, near_voxels=0.0,
                           wind_speed=light.wind_speed,
                           direct_tau=arm.startswith("exact"))
                  for s in range(a.seeds)]
        got[arm] = np.stack([f.radiance[..., 1].astype(np.float64)
                             for f in frames])
        depth = frames[0].depth
        m.tau_tex.destroy()
        del m
        gc.collect()
    for name, at in (("clear", depth < 0.02), ("cloud", depth > 0.5)):
        one, two = (got[k].mean(0)[at] for k in ("exact", "exact2"))
        exact = (one + two) / 2
        unit = np.maximum(exact, 0.02 * np.median(exact))
        line = f"{a.demo} {a.view} {name}, {at.sum()} pixels, {a.seeds} seeds:"
        for kind in GRIDS:
            half = [got[kind][i::2].mean(0)[at] for i in (0, 1)]
            square = ((half[0] - one) / unit * (half[1] - two) / unit).mean()
            mean = got[kind].mean(0)[at].sum() / exact.sum() - 1
            line += (f" {kind} mean {100 * mean:+.3f} % rms "
                     f"{100 * np.sqrt(max(square, 0)):.2f} % |")
        print(line + f" exact against itself {100 * (one.sum() / two.sum() - 1):+.3f} %",
              flush=True)


def again(a, light):
    start, fills, frames = time.monotonic(), 0, 0
    m = marcher(a, light, "lines")
    while time.monotonic() - start < a.seconds:
        m.tau_tex.destroy()
        m.tau_tex, _ = m._sun_tau()
        m.take(light)
        fills += 1
        for a.view in a.views:
            for seed in range(4):
                m.render(view_of(a, light), seed=seed, sub=1, step_voxels=1.0,
                         near_voxels=0.0, wind_speed=light.wind_speed)
                frames += 1
    print(f"{a.demo}: {fills} fills and {frames} frames of {a.size} in "
          f"{time.monotonic() - start:.0f} s, none lost", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["times", "points", "pictures", "again"])
    ap.add_argument("demo")
    ap.add_argument("--demos", type=Path, default=REPO / "web/soar/demos")
    ap.add_argument("--lights", type=Path, required=True)
    ap.add_argument("--elevation", type=float)
    ap.add_argument("--limit", type=float, nargs="+", help=(
        "grids of lines alone, with each of these for LINES_SHEAR"))
    ap.add_argument("--divisor", type=int, default=2)
    ap.add_argument("--view", default="down30")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--size", type=int, nargs=2, default=(240, 135))
    a = ap.parse_args()
    spec = tp.views_of(argparse.Namespace(
        demo=a.demo, demos=a.demos, lights=a.lights, view=[],
        photons=10_000_000))
    if a.limit:
        GRIDS.clear()
        GRIDS.update({f"lines, limit {v:g}": v for v in a.limit})
    a.views, a.size = spec["views"], tuple(a.size)
    a.field, a.baker, light, a.liquid, a.ice, _, _ = tp.witness_setup(
        argparse.Namespace(demo=a.demo, demos=a.demos, lights=a.lights,
                           photons=10_000_000, view=[]), spec)
    if a.elevation is not None:
        light = dataclasses.replace(light, sun_elevation=a.elevation)
    print("#", tp.adapter_info()["device"], flush=True)
    {"times": times, "points": points, "pictures": pictures,
     "again": again}[a.what](a, light)


if __name__ == "__main__":
    main()
