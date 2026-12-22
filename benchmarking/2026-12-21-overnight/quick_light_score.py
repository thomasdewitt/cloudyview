"""Hold the quick light to witness's: the same march, the same views, once in a
light baked with photons and once in the light made without them.

    quick_light_score.py --demos DIR --scratch DIR --demo dycoms --cases A,B,C,D
    quick_light_score.py --scratch DIR --table

Cases: the sun 50 degrees up (A, C) or 12 (B, D), the dry haze at the ground
5e-5 per metre, the default (A, B), or a tenth of it (C, D). The azimuth is the
demo's own. Views: the demo's opening one; level among the cloud, away from the
sun; from above the tops, 30 degrees down across the sun; from the sea, 40
degrees up beside the sun. 800 x 400, 100 degrees, four rays a pixel, the sun's
disc left out. The references are baked at --photons and kept in the scratch
folder, for they are most of the work.

What is written, a line of JSON a view and region to scratch/scores.jsonl: the
region's mean luminance and its red and blue over green, the quick light's over
the photons'. Regions are cut from the reference picture: sky and sea are the
clear pixels above and below the horizon; lit and shaded cloud the brighter and
the dimmer 35 % of the pixels whose cloud is deeper than 4. Beside it a contact
sheet a case, scratch/sheets: a row a view; witness, the quick light, and the
march glimpse had before, whose exposure is its own.
"""

import argparse
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
import demo_light                                                # noqa: E402
from cloudyview import scattering, scene                         # noqa: E402
from cloudyview.held import Held, phases                         # noqa: E402
from cloudyview.soar.lightbake import LUM                        # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher              # noqa: E402
from cloudyview.soar.uniforms import ViewState                   # noqa: E402
from cloudyview.witness import _bake_held                        # noqa: E402

glimpse = importlib.import_module("cloudyview.glimpse")

CASES = {"A": (50.0, 5e-5), "B": (12.0, 5e-5), "C": (50.0, 5e-6), "D": (12.0, 5e-6)}
SIZE = (800, 400)
FOV = 100.0


def held(f):
    return Held(None, f["periodic"], False, volume=(
        f["sigma"], f["ice_fraction"], f["bmin"], f["bmax"], f["z_levels"]))


def views(f):
    lo, hi = np.array(f["bmin"], float), np.array(f["bmax"], float)
    mid, half, span = 0.5 * (lo + hi), 0.5 * (hi - lo), hi[2] - lo[2]
    sun = f["meta"]["sun"]["azimuth"]
    own = f["meta"]["still"]["camera"]
    start = mid + np.array(own["position"], float) * half
    start[2] = 0.5 * (own["position"][2] + 1) * hi[2]
    x, y, _ = mid + 0.13 * half * np.array([1, -1, 0])
    return {"opening": (start, own["azimuth"], own["elevation"]),
            "level": ((x, y, lo[2] + 0.35 * span), sun + 180.0, 0.0),
            "above": ((x, y, hi[2] + 0.3 * span), sun + 100.0, -30.0),
            "up": ((x, y, 20.0), sun + 50.0, 40.0)}


def pictures(march, f, case):
    """{view: (radiance, optical depth of cloud)} by `march`."""
    out = {}
    for name, (at, azimuth, elevation) in views(f).items():
        view = ViewState(
            camera_position=[float(v) for v in at], azimuth=azimuth % 360.0,
            elevation=elevation, fov=FOV, output_size=SIZE, render_size=SIZE,
            sun_azimuth=f["meta"]["sun"]["azimuth"], sun_elevation=CASES[case][0])
        r = march.render(view, sub=2, step_voxels=1.0, near_voxels=0.0, lod_degrees=0.1,
                         wind_speed=scene.DEFAULT_WIND_SPEED, sun_disc=False)
        out[name] = (np.asarray(r.radiance, float), np.asarray(r.depth))
    return out


def reference(f, h, case, photons, path):
    if not path.exists():
        elevation, haze = CASES[case]
        light = _bake_held(
            h, sun_azimuth=f["meta"]["sun"]["azimuth"], sun_elevation=elevation,
            haze=haze, relative_humidity=scene.DEFAULT_RELATIVE_HUMIDITY,
            ice_habit=scattering.DEFAULT_HABIT, ice_roughness=scattering.DEFAULT_ROUGHNESS,
            wind_speed=scene.DEFAULT_WIND_SPEED, photons=photons, margin=None,
            air_grid_m=1000.0, seed=0, progress=None, verbose=False)
        liquid, ice = phases(h.has_ice, (scattering.DEFAULT_HABIT,
                                         scattering.DEFAULT_ROUGHNESS))
        march = LightMarcher(h.baker, light, liquid=liquid, ice=ice, tau_divisor=2)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"{name}_{kind}": v.astype(np.float32)
                          for name, pair in pictures(march, f, case).items()
                          for kind, v in zip(("rad", "depth"), pair)})
    z = np.load(path)
    return {name: (z[f"{name}_rad"].astype(float), z[f"{name}_depth"])
            for name in views(f)}


def regions(radiance, depth, elevation):
    w, h = SIZE
    focal = 0.5 * w / math.tan(math.radians(0.5 * FOV))
    x = (np.arange(w) + 0.5 - 0.5 * w)[None, :]
    y = (0.5 * h - np.arange(h) - 0.5)[:, None]
    e = math.radians(elevation)
    up = (math.sin(e) * focal + math.cos(e) * y) / np.sqrt(focal**2 + x**2 + y**2)
    clear, thick, lum = depth < 0.02, depth > 4.0, radiance @ LUM
    out = {"sky": clear & (up > 0.02), "sea": clear & (up < -0.02)}
    if thick.sum() > 400:
        dim, bright = np.percentile(lum[thick], [35, 65])
        out |= {"shaded cloud": thick & (lum <= dim), "lit cloud": thick & (lum >= bright)}
    return {k: m for k, m in out.items() if m.sum() > 300}


def scores(ref, got, f):
    for name, (radiance, depth) in ref.items():
        for region, m in regions(radiance, depth, views(f)[name][2]).items():
            a, b = radiance[m].mean(0), got[name][0][m].mean(0)
            yield dict(view=name, region=region, luminance=float((b @ LUM) / (a @ LUM)),
                       red=float(b[0] / b[1] / (a[0] / a[1])),
                       blue=float(b[2] / b[1] / (a[2] / a[1])))


def sheet(f, case, ref, got, path):
    """The three pictures of each view, at 5/8 of their size."""
    old = glimpse.NestedLevel(
        sigma=f["sigma"].astype(np.float32), bmin=np.array(f["bmin"], float),
        bmax=np.array(f["bmax"], float),
        z=None if f["z_levels"] is None else np.asarray(f["z_levels"], float))
    rows = []
    for name, (at, azimuth, elevation) in views(f).items():
        top = np.percentile(ref[name][0] @ LUM, 99)

        def shown(radiance):
            v = np.clip(radiance / top, 0, None)
            return (255 * np.clip(1.6 * v / (1 + 0.6 * v), 0, 1) ** (1 / 2.2)).astype(np.uint8)
        before = glimpse.render_nested(
            [old], at, azimuth=azimuth, elevation=elevation, quality="high",
            sun_azimuth=f["meta"]["sun"]["azimuth"], sun_elevation=CASES[case][0],
            image_size=SIZE, fov_degrees=FOV, periodic=f["periodic"], verbose=False)
        before = (255 * np.clip(np.asarray(before)[..., :3], 0, 1)).astype(np.uint8)
        rows.append(np.hstack([shown(ref[name][0]), shown(got[name][0]), before]))
    im = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(im).resize((im.shape[1] * 5 // 8, im.shape[0] * 5 // 8),
                               Image.LANCZOS).save(path)


def table(lines):
    """The median over views and demos, and the worst two, by case and region."""
    by = defaultdict(list)
    for r in lines:
        by[r["case"], r["region"]].append(r)
    print("case region        n   luminance: median, 10-90 %, worst                red   blue")
    for (case, region), rs in sorted(by.items()):
        lum = np.array([r["luminance"] for r in rs])
        worst = max(rs, key=lambda r: abs(math.log(r["luminance"])))
        lo, mid, hi = np.percentile(lum, [10, 50, 90])
        print(f"{case}    {region:13s} {len(rs):2d}  {mid:.2f}  {lo:.2f}-{hi:.2f}  "
              f"{worst['luminance']:.2f} {worst['demo'] + ' ' + worst['view']:32s} "
              f"{np.median([r['red'] for r in rs]):.2f}  {np.median([r['blue'] for r in rs]):.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demos", type=Path)
    p.add_argument("--demo")
    p.add_argument("--cases", default="A,B,C,D")
    p.add_argument("--photons", type=int, default=10_000_000)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--no-sheets", action="store_true")
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    out = a.scratch / "scores.jsonl"
    if a.table:
        last = {(r["demo"], r["case"], r["view"], r["region"]): r
                for r in map(json.loads, out.read_text().splitlines())}
        return table(last.values())
    f = demo_light.demo_field(a.demos / a.demo)
    h = held(f)
    for case in a.cases.split(","):
        ref = reference(f, h, case, a.photons, a.scratch / "refs" / f"{a.demo}-{case}.npz")
        elevation, haze = CASES[case]
        march = h.quick_march(sun_azimuth=f["meta"]["sun"]["azimuth"],
                              sun_elevation=elevation, haze=haze)
        got = pictures(march, f, case)
        with out.open("a") as lines:
            for r in scores(ref, got, f):
                lines.write(json.dumps(dict(demo=a.demo, case=case, **r)) + "\n")
        if not a.no_sheets:
            sheet(f, case, ref, got, a.scratch / "sheets" / f"{a.demo}-{case}.png")
        print(a.demo, case, "done", flush=True)


if __name__ == "__main__":
    main()
