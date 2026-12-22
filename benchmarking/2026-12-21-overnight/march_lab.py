"""Time or picture several forms of witness's march in turn, in one process,
on one demo: other settings, other commits' shaders, or its text changed.

    march_lab.py --demo dycoms --tiers low --demos DIR --lights DIR \\
        --arm base:air_dtau=0.05,air_dz=250@dir=OLD/cloudyview/soar/shader \\
        --arm new --arm all_read@lit_all  [--pics DIR --seeds 32] [--out FILE]

An arm is NAME[:key=value,...][@variant+variant]. The keys are
LightMarcher.render's, over the tier's own (web/soar/constants.js); a variant
is a name of tier_profile.py's VARIANTS or of VARIANTS here, or dir=DIR, which reads the march's
shaders from another commit's folder (git archive COMMIT cloudyview | tar -x
-C OLD). d1489ce's is the march before 2026-12-21: this file still knows its
bind group. The demo's views, sun and lighting are tier_profile.py's.

Without --pics each arm is timed as tier_profile.py's tight_ms does (the
picture in one dispatch, frames submitted back to back), the arms taking
turns for --rounds; the number to compare is the least of them. With --pics
nothing is timed: --seeds frames an arm are averaged, of --sub squared rays a
pixel each, and march_errors.py reads them.

A timing wants the card to itself, and a weak card a picture its driver's
timeout allows: --scale 0.2 at High and 0.3 at Medium for the Radeon 610M.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools"),
                str(REPO / "benchmarking/2026-12-18-witness-perf")]

import soar_bench                                               # noqa: E402
import tier_profile as tp                                       # noqa: E402
from cloudyview import scene                                    # noqa: E402
from cloudyview.soar import seasky, shader                      # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher             # noqa: E402
from cloudyview.soar.uniforms import ViewState                  # noqa: E402

# How a march from before 2026-12-21 is known by its text.
OLD_MARCH = "lm_majorant: array<f32>"
# That march gave a ray up once it had under lm.cutoff left, which made the
# far air and the sea up to .6 % dark: a reference goes on.
VARIANTS = tp.VARIANTS | {"old_no_cutoff": [
    ("< lm.cutoff * (*carry).share) {", "< 1e-9) {")]}


def parse_arm(text):
    head, _, variants = text.partition("@")
    name, _, settings = head.partition(":")
    return name, tp.keywords(settings), [v for v in variants.split("+") if v]


def source_of(variants):
    """The march's text with those variants applied."""
    source = shader.assemble_program("lightmarch")
    for name in variants:
        if name.startswith("dir="):
            folder = Path(name[4:])
            man = json.loads((folder / "manifest.json").read_text())
            files = list(man["core"]) + man["surfaces"]["ocean"]["files"]
            for surface, entry in man["surfaces"].items():
                if surface != "ocean":
                    files += entry["absent"]
            source = "\n".join((folder / f).read_text()
                               for f in files + man["programs"]["lightmarch"])
            continue
        for old, new in VARIANTS[name]:
            source = tp.replace_once(source, old, new)
    return source


class Arms:
    """The arms' pipelines on one LightMarcher."""

    def __init__(self, marcher):
        self.m = marcher
        self.kept = {}
        self.group = marcher.march_group

    def old_layout(self):
        d, wgpu = self.m.device, self.m.wgpu
        t3 = {"texture": {"sample_type": "float", "view_dimension": "3d"}}
        t2 = {"texture": {"sample_type": "float", "view_dimension": "2d"}}
        read = {"buffer": {"type": "read-only-storage"}}
        write = {"buffer": {"type": "storage"}}
        samp = {"sampler": {"type": "filtering"}}
        return d.create_bind_group_layout(entries=[
            {"binding": b, "visibility": wgpu.ShaderStage.COMPUTE, **e}
            for b, e in ((0, {"buffer": {"type": "uniform"}}), (1, t3),
                         (2, samp), (3, read), (4, read), (5, t2), (6, samp),
                         (7, write), (10, read), (11, t3), (12, samp),
                         (13, t3), (14, samp), (15, write))])

    def old_group(self, layout, out):
        m = self.m
        buf = lambda b: {"buffer": b, "offset": 0, "size": b.size}
        return m.device.create_bind_group(layout=layout, entries=[
            {"binding": b, "resource": r} for b, r in (
                (0, buf(m.params_buf)), (1, m.even_tex.create_view()),
                (2, m.flux_sampler), (3, buf(m.phase_buf)),
                (4, buf(m.baker.majorant_buf)), (5, m.sky_tex.create_view()),
                (6, m.sky_sampler), (7, buf(out)), (10, buf(m.profile_buf)),
                (11, m.air_tex.create_view()), (12, m.air_sampler),
                (13, m.grid_tex.create_view()), (14, m.grid_sampler),
                (15, buf(m.capped_buf)))])

    def use(self, variants):
        """Make the marcher march as those variants do."""
        m, f = self.m, self.m.field
        key = tuple(variants)
        if key not in self.kept:
            source = source_of(variants)
            layout = self.old_layout() if OLD_MARCH in source else m.layout
            module = m.device.create_shader_module(code=shader.specialize(
                source, periodic=f.periodic, nested=False, tone_map=False,
                uneven_levels=f.uneven, field_bricks=f.store.bricks))
            pipeline = m.device.create_compute_pipeline(
                layout=m.device.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, f.empty_layout, layout]),
                compute={"module": module, "entry_point": "lm_pixel"})
            self.kept[key] = pipeline, layout, OLD_MARCH in source
        pipeline, layout, old = self.kept[key]
        m.pipeline = pipeline
        m.march_group = (lambda out, **_: self.old_group(layout, out)) if old \
            else self.group


def picture(m, view, seeds, settings):
    """The mean of `seeds` frames, a frame's variance, and the depth."""
    total, square, depth = 0.0, 0.0, 0.0
    for seed in range(seeds):
        r = m.render(view, seed=seed, **settings)
        x = r.radiance.astype(np.float64)
        total, square, depth = total + x, square + x * x, depth + r.depth
    return dict(mean=np.float32(total / seeds),
                var=np.float32((square - total ** 2 / seeds) / (seeds - 1)),
                depth=np.float32(depth / seeds), n=seeds)


def timings(m, arms, plans, view, rounds, budget):
    """Each arm's ms, `rounds` of them, the arms in turn."""
    ms, frames = {}, {}
    for name, settings, variants in plans:
        arms.use(variants)
        tp.tight_ms(m, view, 1, **settings)
        once = tp.tight_ms(m, view, 2, **settings)
        ms[name], frames[name] = [], int(min(max(budget * 1e3 / once, 2), 200))
    for _ in range(rounds):
        for name, settings, variants in plans:
            arms.use(variants)
            ms[name].append(tp.tight_ms(m, view, frames[name], **settings))
    return ms


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--lights", type=Path, required=True)
    ap.add_argument("--photons", type=int, default=10_000_000)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--tiers", default="high,low")
    ap.add_argument("--views", default="opening,under,down30")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--budget", type=float, default=0.1,
                    help="seconds of frames a timing")
    ap.add_argument("--pics", type=Path, default=None)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--sub", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.view = []
    card = tp.adapter_info()["device"]
    presets = soar_bench.flight_presets()
    spec = tp.views_of(args)
    field, baker, light, liquid, ice, voxels, _ = tp.witness_setup(args, spec)
    sun, divisor = spec["sun"], None
    for tier in args.tiers.split(","):
        w = presets[tier]["witness"]
        if tp.grid_divisor(w["grid"], voxels) != divisor:
            divisor = tp.grid_divisor(w["grid"], voxels)
            m = LightMarcher(baker, light, liquid=liquid, ice=ice,
                             tau_divisor=divisor)
            m.sea_sky = seasky.SeaSky(m)
            arms = Arms(m)
        scale = w["renderScale"] if args.scale is None else args.scale
        size = (round(1920 * scale), round(1080 * scale))
        plans = []
        for name, given, variants in map(parse_arm, args.arm):
            step = given.pop("step", w["stepVoxels"])
            plans.append((name, dict(
                sub=args.sub, step_voxels=step,
                on_step_voxels=step * w["onStepVoxels"] / w["stepVoxels"],
                near_voxels=w["nearVoxels"], sea=w["sea"],
                wind_speed=scene.DEFAULT_WIND_SPEED, air_dtau=w["airDtau"],
                air_dz=w["airDz"], lod_degrees=w["lodDegrees"],
                close_at=w["closeAt"]) | given, variants))
        for vname in args.views.split(","):
            v = spec["views"][vname]
            view = ViewState(camera_position=v["position"],
                             azimuth=v["azimuth"], elevation=v["elevation"],
                             fov=100.0, output_size=size, render_size=size,
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            if args.pics is not None:
                args.pics.mkdir(parents=True, exist_ok=True)
                for name, settings, variants in plans:
                    arms.use(variants)
                    np.savez(args.pics / f"{args.demo}_{tier}_{vname}_{name}.npz",
                             sun=np.asarray(light.sun_irradiance, np.float64),
                             elevation=v["elevation"],
                             **picture(m, view, args.seeds, settings))
                continue
            ms = timings(m, arms, plans, view, args.rounds, args.budget)
            for name, _, variants in plans:
                row = dict(card=card, demo=args.demo, tier=tier, view=vname,
                           arm=name, size=size, lo=min(ms[name]),
                           ms=float(np.median(ms[name])), hi=max(ms[name]),
                           variants=variants)
                print(f"{args.demo:16s} {tier:7s} {vname:8s} {name:10s} "
                      f"{row['lo']:9.3f} ms {row['lo'] / min(ms[plans[0][0]]):6.3f}",
                      flush=True)
                if args.out is not None:
                    with open(args.out, "a") as fh:
                        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
