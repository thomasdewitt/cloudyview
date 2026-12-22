"""What the sea looks like by its table (lightmarch/seasky.wgsl) against real
facets' rays: the bias, the blur, the noise and the time.

    uv run --extra dev python benchmarking/2026-12-21-overnight/sea_bias.py \\
        --demos DEMOS --lights LIGHTS --demo congestus [--wind 5 ...] \\
        [--table '{"places": 64}'] [--sheet DIR]

Views (at the demo's own sun): low over the sea and high over it, toward the
sun, away from it and across. The reference is the traced facet's mean of
--refs^2 x 4 rays a pixel. Per view, over the pixels whose ray goes down:

    table/ref   the mean luminance by the table over the reference's
    blur        the rms of table - reference where both are averaged over 9 x
                9 pixels, in shares of the reference's mean: what is left is
                not noise but where the reflection's light is
    noise       a frame's rms about its own mode's mean at one ray a pixel,
                in shares of the mean, traced / guided / table
    ms          a frame's time, traced / guided / table
"""

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(REPO / "tests"),
                str(HERE.parent / "2026-12-18-witness-perf")]

LUM = np.array((0.2126, 0.7152, 0.0722))


def boxed(a, n=9):
    k = np.ones(n) / n
    a = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, a)


def blurred(d):
    return np.sqrt(np.mean(boxed(d)[5:-5, 5:-5] ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--lights", type=Path, required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--wind", type=float, nargs="+", default=[5.0])
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--refs", type=int, default=8)
    ap.add_argument("--table", nargs="+", default=["{}"],
                    help="SeaSky's settings, one table a JSON object; with "
                    "more than one, only the bias and the blur are measured")
    ap.add_argument("--photons", type=int, default=10_000_000)
    ap.add_argument("--elevation", type=float, default=None)
    ap.add_argument("--heights", default="60,1500")
    ap.add_argument("--looks", default="sun,away,across")
    ap.add_argument("--sheet", type=Path, default=None)
    args = ap.parse_args()

    import tier_profile
    from cloudyview.soar import lightmarch, seasky
    from cloudyview.soar.lightmarch import LightMarcher
    from cloudyview.soar.uniforms import ViewState

    spec = json.loads(tier_profile.VIEWS_FILE.read_text())[args.demo]
    if args.elevation is not None:
        spec["sun"]["elevation"] = args.elevation
    setup = types.SimpleNamespace(demos=args.demos, demo=args.demo,
                                  lights=args.lights, photons=args.photons)
    field, baker, light, liquid, ice, _, shape = tier_profile.witness_setup(
        setup, spec)
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    print(f"{args.demo} {shape} sun {spec['sun']}")
    tables = []
    for given in args.table:
        table = seasky.SeaSky(m, **json.loads(given))
        t = table.tex.size
        print(f"table {given}: {t}, {np.prod(t) * 8 / 1e6:.0f} MB, "
              f"{table.seconds * 1e3:.0f} ms, plane {table.height:.0f} m")
        tables.append(table)
    m.sea_sky = tables[0]
    w, h = (int(v) for v in args.size.split("x"))
    centre = [(a + b) / 2 for a, b in zip(field.bmin, field.bmax)]
    march = {"step_voxels": 1.0, "on_step_voxels": 4.0, "near_voxels": 0.0}
    sun = spec["sun"]
    many = len(tables) > 1
    print(f"{'wind':>5} {'height':>6} {'look':>7}  "
          + ("table/ref and blur, by table" if many else
             "table/ref  guided/ref   blur   noise traced guided table"
             "     ms traced guided table"))
    for wind in args.wind:
        light.wind_speed = wind   # one light for every wind, all three modes
        for z in (float(v) for v in args.heights.split(",")):
            for look, turn in (("sun", 0), ("away", 180), ("across", 90)):
                if look not in args.looks.split(","):
                    continue
                down = -12.0 if z < 500 else -30.0
                view = ViewState(
                    camera_position=(centre[0], centre[1], z),
                    azimuth=(sun["azimuth"] + turn) % 360, elevation=down,
                    fov=80.0, sun_azimuth=sun["azimuth"],
                    sun_elevation=sun["elevation"], output_size=(w, h),
                    render_size=(w, h))
                run = lambda mode, sub, seed: m.render(
                    view, wind_speed=wind, sea=mode, sub=sub, seed=seed,
                    **march)
                # The march gives a ray up in the air when what it carries is
                # under CUTOFF, and a facet's ray starts with a few hundredths:
                # the reference carries on.
                kept, lightmarch.CUTOFF = lightmarch.CUTOFF, 1e-5
                ref = np.mean([run("traced", args.refs, s).radiance
                               for s in range(4)], 0) @ LUM
                lightmarch.CUTOFF = kept
                rows = slice(int(h * 0.45), h)
                r = ref[rows]
                mean = r.mean()
                if many:
                    line = (f"{wind:5.1f} {z:6.0f} {look:>7}  traced "
                            f"{(run('traced', args.refs, 5).radiance @ LUM)[rows].mean() / mean:6.4f}")
                    for m.sea_sky in tables:
                        b = (run("table", args.refs, 9).radiance @ LUM)[rows]
                        line += (f"  {b.mean() / mean:6.4f} "
                                 f"{blurred(b - r) / mean:6.4f}")
                    print(line, flush=True)
                    continue
                tab = run("table", args.refs, 9).radiance @ LUM
                gui = run("guided", args.refs, 11).radiance @ LUM
                b, g = tab[rows], gui[rows]
                blur = blurred(b - r) / mean
                noise, ms = [], []
                for mode, base in (("traced", ref), ("guided", ref),
                                   ("table", tab)):
                    runs = [run(mode, 1, 20 + s) for s in range(4)]
                    noise.append(np.sqrt(np.mean(
                        (runs[0].radiance @ LUM - base)[rows] ** 2)) / mean)
                    ms.append(min(x.seconds for x in runs) * 1e3)
                print(f"{wind:5.1f} {z:6.0f} {look:>7}  {b.mean() / mean:9.4f}"
                      f"  {g.mean() / mean:9.4f}  {blur:6.4f}   "
                      + " ".join(f"{v:7.3f}" for v in noise) + "     "
                      + " ".join(f"{v:7.1f}" for v in ms), flush=True)
                if args.sheet:
                    args.sheet.mkdir(parents=True, exist_ok=True)
                    np.savez(args.sheet / f"{args.demo}-{wind:g}-{z:g}-{look}",
                             ref=ref, table=tab, guided=gui)


if __name__ == "__main__":
    main()
