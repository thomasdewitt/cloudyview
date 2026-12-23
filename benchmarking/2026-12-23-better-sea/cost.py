"""What the sea costs: a frame of witness's march in the quick light, with
the sea as a flight reads it (table) and as a still does (guided), for one or
more shader-and-tile trees in turn.

    uv run --extra dev python benchmarking/2026-12-23-better-sea/cost.py \\
        --tree before=DIR --tree after=. [--demo dycoms] [--rounds 5]

A tree is a checkout: its cloudyview/soar/shader and cloudyview/soar/ocean are
used, under this checkout's host. The trees are timed in turn within a round,
so that a drift of the card's clock falls on all of them; name the same tree twice
to see what the noise is. Frames go down one dispatch each, back to back, waited
for once (tier_profile.tight_ms), --burst ms of them. A place's time is its
least burst, which another program on the card moves least; a row is their mean over the places, and in brackets
that over the first tree's, and the least and most of any one place. Hold /run/user/1000/cloudyview-gpu.lock.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(REPO / "tests"),
                str(HERE.parent / "2026-12-18-witness-perf")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", type=Path, default=REPO / "web/soar/demos")
    ap.add_argument("--demo", default="dycoms")
    ap.add_argument("--tree", action="append", required=True)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--burst", type=float, default=40.0)
    ap.add_argument("--places", type=int, default=6,
                    help="random places over the field a view is timed at; a "
                    "row is over all of them")
    ap.add_argument("--views", default="down30,nadir,skim")
    ap.add_argument("--seas", default="table,guided")
    args = ap.parse_args()

    import demo_light
    import tier_profile
    from cloudyview import scattering, scene
    from cloudyview.held import Held
    from cloudyview.soar import shader, surfaces
    from cloudyview.soar.uniforms import ViewState

    w, h = (int(v) for v in args.size.split("x"))
    f = demo_light.demo_field(args.demos / args.demo)
    sun = json.loads((args.demos / args.demo / "meta.json").read_text())["sun"]
    held = Held(None, f["periodic"], False,
                volume=(f["sigma"], f["ice_fraction"], f["bmin"], f["bmax"],
                        f["z_levels"]))
    march = held.quick_march(sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"],
                             haze=scene.DEFAULT_HAZE,
                             ice=(scattering.DEFAULT_HABIT,
                                  scattering.DEFAULT_ROUGHNESS))
    # One field, one light and one table of the sea's sky; a tree has only its
    # own march and tile. (Timed with a copy of
    # the field each, the rows moved by up to 17 % from run to run.)
    trees = {}
    for item in args.tree:
        name, tree = item.split("=")
        soar = Path(tree).resolve() / "cloudyview/soar"
        shader.SHADER_DIR = soar / "shader"
        surfaces.SURFACE_DIRS["ocean"] = soar / "ocean"
        surfaces.SURFACE_TILE_SCHEMAS["ocean"] = json.loads(
            (soar / "ocean/meta.json").read_text())["schema"]
        trees[name] = (march._pixel_pipeline(march._module()),
                       surfaces.surface_tile_texture(march.device, march.wgpu,
                                                     "ocean"))

    def timed(name, view, frames, **kw):
        march.pipeline, march.field.sea_tile = trees[name]
        return tier_profile.tight_ms(march, view, frames, **kw)

    names = list(trees)
    march.pipeline, march.field.sea_tile = trees[names[0]]
    march.render(ViewState(
        camera_position=(*held.bmin[:2], 300.0), azimuth=sun["azimuth"],
        elevation=-30.0, fov=80.0, output_size=(64, 36), render_size=(64, 36),
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"]),
        wind_speed=scene.DEFAULT_WIND_SPEED)
    flight = dict(step_voxels=1.0, on_step_voxels=4.0, near_voxels=0.0,
                  lod_degrees=0.3)
    print(f"{args.demo} {w}x{h}, ms a frame (over the first), {args.rounds} rounds")
    print(f"{'view':>10} {'sea':>7} " + " ".join(f"{n:>26}" for n in names))
    for label, z, turn, elevation in (("down30", 300.0, 0, -30.0),
                                      ("nadir", 300.0, 90, -80.0),
                                      ("skim", 25.0, 150, -12.0)):
        if label not in args.views.split(","):
            continue
        rng = np.random.default_rng(0)
        views = [ViewState(
            camera_position=(*rng.uniform(held.bmin[:2], held.bmax[:2]), z),
            azimuth=(sun["azimuth"] + turn) % 360, elevation=elevation,
            fov=80.0, output_size=(w, h), render_size=(w, h),
            sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"])
            for _ in range(args.places)]
        for sea in args.seas.split(","):
            kw = dict(sub=1, wind_speed=scene.DEFAULT_WIND_SPEED, sea=sea,
                      **flight)
            least = {n: [] for n in names}
            for view in views:
                took = {n: [] for n in names}
                # The same count for every tree: a burst has one wait in it.
                ms = timed(names[0], view, 2, **kw)
                many = int(np.clip(args.burst / ms, 2, 300))
                for r in range(args.rounds):
                    for n in names if r % 2 == 0 else names[::-1]:
                        took[n].append(timed(n, view, many, **kw))
                for n in names:
                    least[n].append(min(took[n]))
            first = np.array(least[names[0]])
            print(f"{label:>10} {sea:>7} " + " ".join(
                f"{np.mean(least[n]):7.3f} ({np.sum(least[n]) / first.sum():5.3f}, "
                f"{np.min(least[n] / first):.2f}-{np.max(least[n] / first):.2f})"
                for n in names), flush=True)


if __name__ == "__main__":
    main()
