"""Time witness and glimpse at each tier on the same views of a demo, on
the adapter the environment gives (the Python hosts, wgpu), and take
witness's frame apart.

    tier_profile.py --demos DIR --demo dycoms --renderer witness \\
        --tiers minimal,low,medium,high --lights SCRATCH --out FILE.jsonl
    tier_profile.py ... --renderer glimpse
    tier_profile.py ... --renderer witness --variant flux_const
    tier_profile.py ... --renderer witness --variant count

DIR is a demo set (the draft's scratch set); nothing is written there. The
views are the three of benchmarking/2026-12-17-browser-lighting/
tier_views.json (the demo's opening view, under the cloud looking 2 degrees
down, and from 300 m looking 30 degrees down toward the sun), at the app's
100 degrees, with the demo's own sun. Each tier renders at its own share of
--size, with its own steps, as web/soar/constants.js has them.

witness needs a lighting. A demo's ready-made one is the app's file, which
Python does not read back, so one is made here at --photons (10 million: a
frame's time does not depend on the count) and kept as an .npz under
--lights for the next run. Make it on a fast card; any adapter reads it.

Which card: wgpu takes the "high-performance" adapter, as the hosts ask.
To time the integrated one, hide the others from the Vulkan loader:

    VK_LOADER_DRIVERS_SELECT='radeon*' WGPU_BACKEND_TYPE=Vulkan tier_profile.py ...

--adapter names a word the adapter's name must hold, so that a run on the
wrong card stops.

What is timed. witness: lm_pixel, one ray a pixel (the compute twin of the
app's lm_screen, without the motion guide and the tone map). "host_ms" is
LightMarcher.render's seconds, the median of --repeats after --warm; it
holds the host's waits (a first band of 8 rows and a wait a band), which
on the integrated card are some 20 ms a render. Where that is under
TIGHT_BELOW_MS, "ms" is tight_ms's: the whole picture in one dispatch,
frames submitted back to back and waited for once, the median of three
such timings; else "ms" is host_ms. glimpse: a frame of SoarRenderer.render
(fs_main and the accumulation pass), the fastest of --repeats timings of
--frames frames, as tools/soar_bench.py times it, one wait a frame once its
bands have settled.

--shader-dir DIR reads the shaders from DIR, another commit's copy of
cloudyview/soar/shader (git archive COMMIT cloudyview/soar/shader | tar -x
-C SCRATCH), so that a change is timed before and after in one checkout,
one process after the other.

--variant renders witness with its shader's text changed (VARIANTS): a read
taken out, to see what it costs, with the ray's steps left as they are; or
`count`, which returns how many steps a ray took instead of its radiance.
A variant whose text is not found once and only once stops.
"""

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tests"))

VIEWS_FILE = REPO / "benchmarking/2026-12-17-browser-lighting/tier_views.json"
TIER_ORDER = ("minimal", "low", "medium", "high", "max")
FULL_GRID_MAX_BYTES = 2 ** 30
# A frame the host renders in less than this is timed again without the
# host's waits (tight_ms): one dispatch of the whole picture, which on a
# longer frame could run past a driver's patience.
TIGHT_BELOW_MS = 400.0
SMALL_GRID_MAX_BYTES = 2 ** 28


def grid_divisor(rule: str, voxels: int) -> int:
    """web/soar/constants.js witnessGridDivisor."""
    full = 2 * voxels
    if rule == "fit":
        return 1 if full <= FULL_GRID_MAX_BYTES else 2
    if rule == "half" or full / 8 <= SMALL_GRID_MAX_BYTES:
        return 2
    if rule == "small":
        return 4
    raise ValueError(rule)


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(f"variant: expected once, found {source.count(old)} "
                         f"times: {old!r}")
    return source.replace(old, new)


# The camera's leg counts into lm_n[0..3], the ray on from the sea into
# lm_n[4..7]: steps in cloud, steps in a cell with cloud where the sample is
# clear, jumps past empty cells, and steps through clear air.
COUNT_PATCHES = [
    ("@group(2) @binding(0) var<uniform> lm: LmParams;",
     "@group(2) @binding(0) var<uniform> lm: LmParams;\n"
     "var<private> lm_n: array<f32, 8>;\nvar<private> lm_leg: u32 = 0u;\n"
     "var<private> lm_d: array<f32, 4>;"),
    ("            if (run > 0.0 && sigma <= 0.0) {\n                // Past the empty cells",
     "            if (run > 0.0 && sigma <= 0.0) {\n                lm_n[lm_leg * 4u + 2u] += 1.0;\n"
     "                // Past the empty cells"),
    ("            if (sigma <= 0.0) {\n                if (air) {",
     "            if (sigma <= 0.0) {\n                lm_n[lm_leg * 4u + 1u] += 1.0;\n"
     "                if (air) {"),
    ("            var ice = 0.0;\n            if (lm.has_ice != 0u) {\n"
     "                ice = clamp(ice_fraction_at(p), 0.0, 1.0);\n            }\n"
     "            var tau_sun = 0.0;",
     "            lm_n[lm_leg * 4u] += 1.0;\n"
     "            if (lm_leg == 0u) {\n"
     "                let n_s = max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z);\n"
     "                let n_t = max(max(carry.thinned.x, carry.thinned.y), carry.thinned.z);\n"
     "                lm_d[0] += f32(n_t < 3e-3);\n"
     "                lm_d[1] += f32(n_t < 0.02);\n"
     "                lm_d[2] += f32(n_s < 0.02);\n"
     "                lm_d[3] += f32(n_s < 0.05);\n"
     "            }\n"
     "            var ice = 0.0;\n            if (lm.has_ice != 0u) {\n"
     "                ice = clamp(ice_fraction_at(p), 0.0, 1.0);\n            }\n"
     "            var tau_sun = 0.0;"),
    ("        let k = lm_molecules(z) + vec3<f32>(lm_haze(z));\n"
     "        let most = max(max(k.x, k.y), k.z);\n"
     "        let h = min(min(lm.air_dtau",
     "        lm_n[lm_leg * 4u + 3u] += 1.0;\n"
     "        let k = lm_molecules(z) + vec3<f32>(lm_haze(z));\n"
     "        let most = max(max(k.x, k.y), k.z);\n"
     "        let h = min(min(lm.air_dtau"),
    ("        let met = lm_ray(origin, d, mc_rand(rng), leg == 0u, before, &carry);",
     "        lm_leg = leg;\n"
     "        let met = lm_ray(origin, d, mc_rand(rng), leg == 0u, before, &carry);"),
]


def count_patches(leg: int):
    k = 4 * leg
    return COUNT_PATCHES + [
        ("    lm_out[pixel] = sum / f32(n * n);",
         f"    lm_out[pixel] = vec4<f32>(lm_n[{k}], lm_n[{k + 1}], "
         f"lm_n[{k + 2}], lm_n[{k + 3}]) / f32(n * n);")]


# The camera's leg's steps in cloud that begin with the first scattering's
# transmittance (the thinned one) under 3e-3 and under 0.02, and with the
# even term's (the scaled one) under 0.02 and under 0.05.
COUNT_DEEP = COUNT_PATCHES + [
    ("    lm_out[pixel] = sum / f32(n * n);",
     "    lm_out[pixel] = vec4<f32>(lm_d[0], lm_d[1], lm_d[2], lm_d[3]) "
     "/ f32(n * n);")]
COUNT_NAMES = {
    "count_cam": ("cloud", "clear_in_cell", "hops", "air"),
    "count_on": ("cloud", "clear_in_cell", "hops", "air"),
    "count_deep": ("first_under_3e-3", "first_under_0.02",
                   "even_under_0.02", "even_under_0.05"),
}


# name: [(old, new), ...] on shader.assemble_program("lightmarch").
VARIANTS = {
    # The cells' light: no read of lm_flux (the even term, and the air's
    # ratio in a cell with cloud).
    "flux_const": [(
        "    return textureSampleLevel(lm_flux, lm_flux_samp, uvw, 0.0).rgb\n"
        "         * lm.flux_scale;",
        "    return vec3<f32>(uvw.x * 0.0 + 1.0) * lm.flux_scale;")],
    # The optical depth toward the sun: no read of the grid from the march
    # (no tier that flies marches toward the sun before it).
    "tau_const": [(
        "        return sample_light_cache(p).r;\n    }\n"
        "    let near = lm_tau_to(p, u.sun_dir, lm.near_m);",
        "        return 1.0;\n    }\n"
        "    let near = lm_tau_to(p, u.sun_dir, lm.near_m);")],
    # The ice's share: no read (and the droplets' albedo and g everywhere,
    # which moves where a ray stops a little).
    "ice_const": [(
        "            var ice = 0.0;\n            if (lm.has_ice != 0u) {\n"
        "                ice = clamp(ice_fraction_at(p), 0.0, 1.0);\n            }\n"
        "            var tau_sun = 0.0;",
        "            var ice = 0.0;\n            var tau_sun = 0.0;")],
    # The air's light: a constant, with neither the beam in clear air (the
    # depth toward the sun there) nor the ratio worked out (the air still
    # dims).
    "airlight_none": [(
        "    let m = lm_molecules(z);\n"
        "    let h = lm_haze(z) * lm.haze_albedo;\n"
        "    let first = (m * ray.rayleigh + h * ray.haze) * beam;\n"
        "    let rest = (m * at.molecules + h * at.haze) * ratio;\n"
        "    return lm.first_gain * first + lm.even_gain * rest;",
        "    return vec3<f32>(1e-6);"),
        ("        let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);\n"
         "        let at = lm_air_at(p.z, ray, levels);\n"
         "        let light = lm_air_light(p.z, ray, at, beam,\n"
         "                                 lm_air_grid_ratio(p, at.profile));",
         "        var at: LmAirAt;\n"
         "        let light = lm_air_light(p.z, ray, at, vec3<f32>(1.0), vec3<f32>(1.0));"),
        ("                    let beam = lm.sun_irradiance * sun_air\n"
         "                             * lm_cloud_beam(p, true);\n"
         "                    let at = lm_air_at(p.z, ray_air, &levels);\n"
         "                    air_light = lm_air_light(\n"
         "                        p.z, ray_air, at, beam,\n"
         "                        lm_air_ratio(lm_flux_at(p), at.profile));",
         "                    var at: LmAirAt;\n"
         "                    air_light = lm_air_light(p.z, ray_air, at, vec3<f32>(1.0), vec3<f32>(1.0));"),
        ("                let at = lm_air_at(p.z, ray_air, &levels);\n"
         "                air_light = lm_air_light(p.z, ray_air, at,\n"
         "                                         lm.sun_irradiance * beam,\n"
         "                                         lm_air_ratio(flux, at.profile));",
         "                var at: LmAirAt;\n"
         "                air_light = lm_air_light(p.z, ray_air, at, vec3<f32>(1.0), vec3<f32>(1.0));")],
    # No ray on from the sea: the camera's leg alone.
    "no_onward": [(
        "        if (met.y < 0.0) {\n            break;\n        }\n"
        "        before = before + met.y;",
        "        if (met.y < 0.0 || true) {\n            break;\n        }\n"
        "        before = before + met.y;")],
    "count_cam": count_patches(0),
    "count_on": count_patches(1),
    "count_deep": COUNT_DEEP,
}


def views_of(args) -> dict:
    """The demo's sun and views (VIEWS_FILE), with --view's added."""
    spec = json.loads(VIEWS_FILE.read_text())[args.demo]
    for item in args.view:
        name, numbers = item.split(":")
        x, y, z, azimuth, elevation = (float(v) for v in numbers.split(","))
        spec["views"][name] = {"position": [x, y, z], "azimuth": azimuth,
                               "elevation": elevation}
    return spec


def keywords(text: str) -> dict:
    """key=value,... as numbers, or a name where the value is none."""
    out = {}
    for item in filter(None, text.split(",")):
        key, value = item.split("=")
        try:
            out[key.strip()] = float(value)
        except ValueError:
            out[key.strip()] = value.strip()
    return out


def patch_shader(names):
    """Make LightMarcher compile the march with VARIANTS[name] applied,
    for each name."""
    from cloudyview.soar import shader
    plain = shader.assemble_program

    def patched(program):
        source = plain(program)
        if program != "lightmarch":
            return source
        for name in names:
            for old, new in VARIANTS[name]:
                source = replace_once(source, old, new)
        return source
    shader.assemble_program = patched


def shaders_from(directory):
    """Read every shader from `directory` (None: this checkout's)."""
    if directory is None:
        return
    from cloudyview.soar import shader
    if not (directory / "lightmarch").exists():
        raise SystemExit(f"no shaders in {directory}")
    shader.SHADER_DIR = directory.resolve()
    print(f"# shaders: {shader.SHADER_DIR}", flush=True)


def adapter_info():
    import wgpu
    a = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    return {k: a.info[k] for k in ("device", "adapter_type", "backend_type")}


def witness_setup(args, spec):
    """The demo's field on the card, its baker, its lighting (made here at
    args.photons and kept under args.lights where there is none yet) and
    its phase functions: (field, baker, light, liquid, ice, voxels, shape)."""
    import demo_light
    from cloudyview import scattering, scene
    from cloudyview.soar.lightbake import BakedLight, FieldOnDevice, LightBaker
    from cloudyview.held import Held, phases
    from cloudyview.witness import _bake_held

    f = demo_light.demo_field(args.demos / args.demo)
    sun = spec["sun"]
    has_ice = f["ice_fraction"] is not None
    liquid, ice = phases(has_ice, (scattering.DEFAULT_HABIT,
                                    scattering.DEFAULT_ROUGHNESS))
    light_path = args.lights / (f"{args.demo}-{sun['azimuth']:g}-"
                                f"{sun['elevation']:g}-{args.photons}.npz")
    if light_path.exists():
        field = FieldOnDevice(f["sigma"], bmin=f["bmin"], bmax=f["bmax"],
                              periodic=f["periodic"],
                              ice_fraction=f["ice_fraction"],
                              z_levels=f["z_levels"])
        baker = LightBaker(field)
        light = BakedLight.load(light_path)
    else:
        if getattr(args, "lanes", None):
            # One dispatch of the walk steps every lane; a weak card needs
            # fewer for a dispatch to end inside the driver's timeout. The
            # lighting is the same whatever the lanes.
            LightBaker.bake.__kwdefaults__["lanes"] = int(args.lanes)
        held = Held(None, f["periodic"], False,
                     volume=(f["sigma"], f["ice_fraction"], f["bmin"],
                             f["bmax"], f["z_levels"]))
        t0 = time.perf_counter()
        light = _bake_held(
            held, sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
            haze=scene.DEFAULT_HAZE,
            relative_humidity=scene.DEFAULT_RELATIVE_HUMIDITY,
            ice_habit=scattering.DEFAULT_HABIT,
            ice_roughness=scattering.DEFAULT_ROUGHNESS,
            wind_speed=scene.DEFAULT_WIND_SPEED, photons=args.photons,
            margin=None, air_grid_m=demo_light_grid(), seed=0, progress=None,
            verbose=False)
        args.lights.mkdir(parents=True, exist_ok=True)
        light.save(light_path)
        print(f"# lighting made in {time.perf_counter() - t0:.1f} s: "
              f"{light_path}", flush=True)
        field, baker = held.device, held.baker
    voxels = int(np.prod(f["sigma"].shape))
    shape = list(f["sigma"].shape)
    return field, baker, light, liquid, ice, voxels, shape


def run_witness(args, presets, spec, out):
    from cloudyview import scene
    from cloudyview.soar.lightmarch import LightMarcher
    from cloudyview.soar.uniforms import ViewState

    field, baker, light, liquid, ice, voxels, shape = witness_setup(args, spec)
    sun = spec["sun"]
    W, H = args.size
    marchers = {}
    for tier in args.tiers:
        w = presets[tier]["witness"]
        divisor = grid_divisor(w["grid"], voxels)
        if args.divisor is not None:
            divisor = args.divisor
        if divisor not in marchers:
            marchers.clear()                # one grid on the card at a time
            marchers[divisor] = LightMarcher(baker, light, liquid=liquid,
                                             ice=ice, tau_divisor=divisor)
        m = marchers[divisor]
        scale = w["renderScale"] if args.scale is None else args.scale
        step = w["stepVoxels"] if args.step is None else args.step
        on_step = w["onStepVoxels"] if args.step is None else (
            args.step * w["onStepVoxels"] / w["stepVoxels"])
        size = (max(1, round(W * scale)), max(1, round(H * scale)))
        sub = {1: 1, 4: 2}[w["rays"]]
        for name in args.views:
            v = spec["views"][name]
            view = ViewState(camera_position=v["position"],
                             azimuth=v["azimuth"], elevation=v["elevation"],
                             fov=args.fov, output_size=size, render_size=size,
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            kw = dict(sub=sub, step_voxels=step, on_step_voxels=on_step,
                      near_voxels=w["nearVoxels"],
                      wind_speed=scene.DEFAULT_WIND_SPEED,
                      **{"sea": w["sea"], "lod_degrees": w["lodDegrees"],
                         "close_at": w["closeAt"], **args.set})
            row = dict(renderer="witness", demo=args.demo, tier=tier,
                       view=name, size=list(size), window=[W, H],
                       divisor=divisor, step=step, on_step=on_step,
                       variant=args.variant, bricks=bool(field.store.bricks),
                       shape=shape, set=args.set)
            counting = [n for n in args.variant if n in COUNT_NAMES]
            if counting:
                r = m.render(view, seed=1, **kw)
                c = np.concatenate(
                    [r.radiance.reshape(-1, 3), r.depth.reshape(-1, 1)],
                    axis=1).astype(np.float64)
                names = COUNT_NAMES[counting[0]]
                row["counts_mean"] = dict(zip(names, c.mean(axis=0)))
                row["counts_max"] = dict(zip(names, c.max(axis=0)))
            else:
                for s in range(args.warm):
                    m.render(view, seed=s, **kw)
                ms = [m.render(view, seed=100 + k, **kw).seconds * 1e3
                      for k in range(args.repeats)]
                row["host_ms"] = float(np.median(ms))
                row["ms"] = row["host_ms"]
                row["ms_min"] = float(np.min(ms))
                row["ms_max"] = float(np.max(ms))
                if row["host_ms"] < TIGHT_BELOW_MS:
                    frames = int(min(max(1500 / row["host_ms"], 4), 64))
                    tight = [tight_ms(m, view, frames, **kw)
                             for _ in range(3)]
                    row["ms"] = float(np.median(tight))
                    row["ms_min"] = float(np.min(tight))
                    row["ms_max"] = float(np.max(tight))
                    row["tight_frames"] = frames
            emit(row, out)


def tight_ms(m, view, frames, *, wind_speed, sea, **march):
    """A frame's time with the host's waiting taken out: `frames` marches of
    the whole picture, one dispatch each with a seed of its own, submitted
    one after another and waited for once. What LightMarcher.render adds to
    that is a first band of 8 rows, a wait a band, and the read back."""
    import math
    f, d, wgpu = m.field, m.device, m.wgpu
    light = m.light
    w, h = (int(v) for v in view.output_size)
    f.write_uniforms(light.sun_azimuth, light.sun_elevation, view=view)
    scene = f.scene_group(light_tau=m.tau_tex, sea=wind_speed is not None)
    out = d.create_buffer(size=w * h * 16,
                          usage=(wgpu.BufferUsage.STORAGE
                                 | wgpu.BufferUsage.COPY_SRC))
    group = m.march_group(out)
    params = m._params((w, h), seed=0, wind_speed=wind_speed, fov=view.fov,
                       sea_sky=m.sea_sky and m.sea_sky.params(sea),
                       **march)
    ints = params.view(np.uint32)
    ints[2], ints[67] = 0, 0
    d.queue.write_buffer(m.capped_buf, 0, bytes(16))
    m.baker._wait()
    t0 = time.perf_counter()
    for k in range(frames):
        ints[7] = 1000 + k
        d.queue.write_buffer(m.params_buf, 0, params.tobytes())
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(m.pipeline)
        cp.set_bind_group(0, scene)
        cp.set_bind_group(1, f.empty_group)
        cp.set_bind_group(2, group)
        cp.dispatch_workgroups(math.ceil(w / 8), math.ceil(h / 8), 1)
        cp.end()
        d.queue.submit([enc.finish()])
    m.baker._wait()
    ms = (time.perf_counter() - t0) * 1e3 / frames
    out.destroy()
    m._check_capped("the tight march")
    return ms


def demo_light_grid():
    from cloudyview.soar.lightbake import GRID_M
    return GRID_M


def run_glimpse(args, presets, spec, out):
    import soar_bench
    from cloudyview.soar.renderer import SoarRenderer, step_voxel
    from cloudyview.soar.surfaces import (surface_cell_m,
                                          surface_clock_period_s,
                                          surface_period_m)
    from cloudyview.soar.uniforms import (APP_LIGHT_MARCH_LOD_DEGREES,
                                          APP_VIEW_STEP_LOD_DEGREES,
                                          DEFAULT_OCEAN_REFLECTANCE,
                                          SceneState, ViewState)

    level = soar_bench.level_from_demo(args.demos / args.demo)
    uneven = level.uneven
    z_levels = [float(v) for v in level.z] if uneven else None
    voxel = step_voxel(level.bmax - level.bmin, level.sigma.shape, uneven)
    renderer = SoarRenderer(periodic=bool(spec["periodic"]), nested=False,
                            surface="ocean", uneven_levels=uneven)
    renderer.upload_volume(level.sigma)
    meta = renderer.surface_meta
    sun = spec["sun"]
    W, H = args.size
    for tier in args.tiers:
        p = presets[tier]
        state = SceneState(
            bmin=[float(v) for v in level.bmin],
            bmax=[float(v) for v in level.bmax],
            dt_view=voxel * p["stepFactor"],
            dt_light=voxel * p["lightStepFactor"],
            periodic=bool(spec["periodic"]),
            ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE, surface="ocean",
            ocean_fif_dx=surface_cell_m("ocean", meta),
            ocean_tile_extent=float(meta["tile_extent_m"]),
            ocean_max_lod=int(meta["mips"]) - 1,
            surface_period_m=surface_period_m("ocean", meta),
            clock_period_s=surface_clock_period_s("ocean", meta),
            z_levels=z_levels)
        scale = p["renderScale"] if args.scale is None else args.scale
        size = (max(1, round(W * scale)), max(1, round(H * scale)))
        look = dict(
            haze=p["haze"],
            light_march_lod_degrees=APP_LIGHT_MARCH_LOD_DEGREES * p["lodStrength"],
            view_step_lod_degrees=APP_VIEW_STEP_LOD_DEGREES * p["lodStrength"])
        for name in args.views:
            v = spec["views"][name]
            view = ViewState(output_size=(W, H), render_size=size, jitter=True,
                             light_cache=bool(p["lightCache"]),
                             ahead_march=bool(p["aheadMarch"]),
                             fine_gradient=bool(p["fineGradient"]),
                             camera_position=v["position"],
                             azimuth=v["azimuth"], elevation=v["elevation"],
                             fov=args.fov, sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"], **look)
            renderer.render(state, view, frames=2)
            ms = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                renderer.render(state, view, frames=args.frames)
                ms.append(1e3 * (time.perf_counter() - t0) / args.frames)
            emit(dict(renderer="glimpse", demo=args.demo, tier=tier, view=name,
                      size=list(size), window=[W, H], ms=float(np.min(ms)),
                      ms_min=float(np.min(ms)), ms_max=float(np.max(ms)),
                      variant=[], shape=list(level.sigma.shape)), out)


def emit(row, out):
    row["adapter"] = ADAPTER["device"]
    line = json.dumps(row)
    print(line, flush=True)
    if out is not None:
        with open(out, "a") as fh:
            fh.write(line + "\n")


ADAPTER = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--renderer", choices=("witness", "glimpse"), required=True)
    ap.add_argument("--tiers", default="minimal,low,medium,high")
    ap.add_argument("--views", default="opening,under,down30")
    ap.add_argument("--view", action="append", default=[],
                    help="one more view, NAME:x,y,z,azimuth,elevation "
                         "(metres and degrees); name it in --views")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--lights", type=Path, default=None)
    ap.add_argument("--photons", type=int, default=10_000_000)
    ap.add_argument("--lanes", type=int, default=None,
                    help="the bake's lanes, where a lighting is made here")
    ap.add_argument("--variant", default="",
                    help="comma-separated names of VARIANTS (witness)")
    ap.add_argument("--set", default="", type=keywords,
                    help="more of LightMarcher.render's numbers, "
                         "key=value,...: lod_degrees=1.8")
    ap.add_argument("--scale", type=float, default=None,
                    help="every tier at this render scale, not its own")
    ap.add_argument("--step", type=float, default=None,
                    help="witness: every tier at this step (voxels), the ray "
                         "on from the sea's in the tier's proportion")
    ap.add_argument("--divisor", type=int, default=None,
                    help="witness: the sun-depth grid's divisor, not the tier's")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--adapter", default=None,
                    help="a word the adapter's name must hold")
    ap.add_argument("--shader-dir", type=Path, default=None,
                    help="read the shaders from here (another commit's "
                         "cloudyview/soar/shader), not this checkout's")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.tiers = sorted(args.tiers.split(","), key=TIER_ORDER.index)
    args.views = args.views.split(",")
    args.size = tuple(int(v) for v in args.size.lower().split("x"))
    args.variant = [v for v in args.variant.split(",") if v]
    ADAPTER.update(adapter_info())
    if args.adapter and args.adapter.lower() not in ADAPTER["device"].lower():
        raise SystemExit(f"the adapter is {ADAPTER['device']}, not "
                         f"{args.adapter}")
    print(f"# adapter: {ADAPTER}", flush=True)
    shaders_from(args.shader_dir)
    import soar_bench
    presets = soar_bench.flight_presets()
    spec = views_of(args)
    if args.renderer == "witness":
        if args.lights is None:
            raise SystemExit("witness needs --lights")
        if args.variant:
            patch_shader(args.variant)
        run_witness(args, presets, spec, args.out)
    else:
        if args.variant:
            raise SystemExit("variants are witness's")
        run_glimpse(args, presets, spec, args.out)


if __name__ == "__main__":
    main()
