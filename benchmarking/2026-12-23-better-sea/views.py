"""Pictures of the sea in the demos' fields, in glimpse's light by day, as a
still takes them (guided facets), to hold one version of the sea against
another.

    uv run --extra dev python benchmarking/2026-12-23-better-sea/views.py \\
        --out DIR [--demos web/soar/demos] [--only congestus/high,...] \\
        [--tree CHECKOUT] [--sub 4]

--tree takes the shaders and the sea's tile of another checkout, under this one's
host. Each view is written as a PNG and its radiance as .npy; the exposure is
fixed for a view (its own auto exposure under the sea it is first made
with is kept in exposures.json in --out's parent), so that two versions are
seen at one exposure.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(REPO / "tests")]

# name: (demo, height m, azimuth from the sun's, elevation, fov)
VIEWS = {
    "skim-sun": ("congestus", 25.0, 0, -6, 80),
    "skim-away": ("congestus", 25.0, 150, -6, 80),
    "low-sun": ("congestus", 300.0, 0, -22, 80),
    "low-across": ("congestus", 300.0, 100, -18, 80),
    "mid-sun": ("congestus", 1500.0, 20, -30, 80),
    "mid-away": ("congestus", 1500.0, 170, -25, 80),
    "high-away": ("congestus", 9000.0, 160, -32, 70),
    "high-sun": ("congestus", 9000.0, 0, -40, 70),
    "nadir": ("congestus", 3000.0, 100, -88, 60),
    "deck-under": ("dycoms", 200.0, 0, -8, 80),
    "deck-down": ("dycoms", 300.0, 0, -30, 80),
    "dusk-skim": ("marine-congestus-coarse", 30.0, 0, -5, 80),
    "dusk-mid": ("marine-congestus-coarse", 1200.0, 25, -18, 80),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", type=Path, default=REPO / "web/soar/demos")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--sub", type=int, default=4)
    ap.add_argument("--sea", default="guided")
    ap.add_argument("--tree", type=Path, default=None)
    args = ap.parse_args()

    if args.tree is not None:
        from cloudyview.soar import shader, surfaces
        soar = args.tree.resolve() / "cloudyview/soar"
        shader.SHADER_DIR = soar / "shader"
        surfaces.SURFACE_DIRS["ocean"] = soar / "ocean"
        surfaces.SURFACE_TILE_SCHEMAS["ocean"] = json.loads(
            (soar / "ocean/meta.json").read_text())["schema"]
    import demo_light
    from cloudyview import image, scattering, scene
    from cloudyview.held import Held
    from cloudyview.radiance import RadianceImage
    from cloudyview.soar.uniforms import ViewState

    w, h = (int(v) for v in args.size.split("x"))
    args.out.mkdir(parents=True, exist_ok=True)
    kept = args.out.parent / "exposures.json"
    exposures = json.loads(kept.read_text()) if kept.exists() else {}
    only = [v for v in args.only.split(",") if v]
    wanted = {k: v for k, v in VIEWS.items() if not only or k in only}
    held, holds = None, None
    for name, (demo, z, turn, elevation, fov) in wanted.items():
        if demo != holds:
            held = None
            f = demo_light.demo_field(args.demos / demo)
            held = Held(None, f["periodic"], False,
                        volume=(f["sigma"], f["ice_fraction"], f["bmin"],
                                f["bmax"], f["z_levels"]))
            sun = json.loads((args.demos / demo / "meta.json").read_text())["sun"]
            holds = demo
            march = held.quick_march(sun_azimuth=sun["azimuth"],
                                     sun_elevation=sun["elevation"],
                                     haze=scene.DEFAULT_HAZE,
                                     ice=(scattering.DEFAULT_HABIT,
                                          scattering.DEFAULT_ROUGHNESS))
        at = [0.5 * (a + b) for a, b in zip(held.bmin, held.bmax)]
        view = ViewState(camera_position=(at[0], at[1], z),
                         azimuth=(sun["azimuth"] + turn) % 360,
                         elevation=elevation, fov=fov, output_size=(w, h),
                         render_size=(w, h), sun_azimuth=sun["azimuth"],
                         sun_elevation=sun["elevation"])
        t0 = time.perf_counter()
        r = RadianceImage(march.render(
            view, sub=args.sub, sea=args.sea,
            wind_speed=scene.DEFAULT_WIND_SPEED).radiance)
        exposure = exposures.setdefault(name, float(image.auto_exposure(r)))
        rgb = image.to_image(r, exposure=exposure)
        Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
            args.out / f"{name}.png")
        np.save(args.out / f"{name}.npy", r.radiance.astype(np.float32))
        print(f"{name:12} {demo:24} {time.perf_counter() - t0:6.2f} s  "
              f"exposure {exposure:.2f}", flush=True)
    kept.write_text(json.dumps(exposures, indent=1))


if __name__ == "__main__":
    main()
