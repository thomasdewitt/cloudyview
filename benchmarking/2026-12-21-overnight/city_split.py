"""How a frame of the night city splits over its passes (city.md): milliseconds
of the graphics card per pass, by its own timestamps, at each tier's settings
as constants.js has them, for the demo's opening view and
tools/night_city_harness.py's.

    uv run --extra dev python benchmarking/2026-12-21-overnight/city_split.py \\
        [--tiers low,high] [--views base,street] [--stride 0] [--tick 10]

wgpu-native gives a timestamp as the card counts it: a tick is a nanosecond on
the NVIDIA card and ten on the Radeon (--tick 10 there).
"""
import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO)]

import soar_variants as sv  # noqa: E402
from night_city_harness import CITY_VIEWS, NIGHT_EXPOSURE  # noqa: E402

# The demo's place on the city's tile, its moon and its opening view.
TILE_OFFSET_M = (8100.0, -44190.0)
MOON = (335.0, 13.5)
OPENING = dict(camera_position=[24240.74 + TILE_OFFSET_M[0],
                                68827.51 + TILE_OFFSET_M[1], 26.88],
               azimuth=315.6, elevation=-5.08, fov=100.0)
PASSES = ("walls", "things", "sort", "mirror", "mirror sort", "reflected",
          "shade", "veil", "march", "clouds", "over clouds")
CLOUDS = PASSES[-3:]


def views(lo, hi):
    out = {"opening": dict(OPENING)}
    for name, c in CITY_VIEWS.items():
        if name == "moon_check":
            continue
        out[name] = dict(
            camera_position=[float(lo[i] + c["xy"][i] * (hi[i] - lo[i]))
                             for i in range(2)] + [float(c["z"])],
            azimuth=c["azimuth"], elevation=c["elevation"], fov=c["fov"])
    for view in out.values():
        view.update(sun_azimuth=MOON[0], sun_elevation=MOON[1],
                    exposure=NIGHT_EXPOSURE)
    return out


def tier_values(name, kind):
    """constants.js QUALITY_TIERS' `name` of each tier."""
    js = (REPO / "web/soar/constants.js").read_text()
    return {tier: kind(value) for tier, value in re.findall(
        rf'name: "(\w+)".*?{name}: ([\d.]+)', js, re.S)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiers", default="minimal,low,medium,high")
    ap.add_argument("--views", default="")
    ap.add_argument("--output", default="1920x1080")
    ap.add_argument("--demo", default="marine-congestus-coarse")
    ap.add_argument("--stride", type=int,
                    help="march the clouds for one pixel in this squared")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tick", type=float, default=1.0,
                    help="nanoseconds in a tick of the card's timestamps")
    a = ap.parse_args()
    width, height = map(int, a.output.split("x"))
    presets = sv.flight_presets()
    scales = tier_values("cityRenderScale", float)
    strides = tier_values("cityCloudStride", int)
    adapter, device = sv.make_device(timestamps=True, float32_filterable=False)
    print(adapter.info.get("device"))
    level, _ = sv.load_demo(a.demo)
    r = sv.VariantRenderer({"stock": sv.shader.assemble("city")}, device=device,
                           periodic=True, surface="city")
    r.upload_volume(level.sigma)
    print(f"{'tier':8s}{'view':10s}{'size':>10s}"
          + "".join(f"{p[:8]:>9s}" for p in PASSES)
          + f"{'city':>9s}{'all':>9s}", flush=True)
    for tier in a.tiers.split(","):
        look = sv.tier_look(presets, tier, city=True)
        scene = sv.tier_scene(r, level, presets, tier, True)
        scene.city_tile_offset_m = TILE_OFFSET_M
        size = (round(width * scales[tier]), round(height * scales[tier]))
        for name, where in views(level.bmin, level.bmax).items():
            if a.views and name not in a.views.split(","):
                continue
            view = sv.make_view(
                where, look, (width, height), size,
                city_roof_density=presets[tier]["cityRoofDensity"],
                cloud_stride=strides[tier] if a.stride is None else a.stride)
            r.render(scene, view, frames=2)
            best = None
            for _ in range(a.repeats):
                r.start_gpu_timing()
                r.render(scene, view, frames=a.frames)
                took = r.stop_gpu_timing()
                ms = [took.get(p, 0) / a.frames * a.tick for p in PASSES]
                if best is None or sum(ms) < sum(best):
                    best = ms
            print(f"{tier:8s}{name:10s}{'%dx%d' % size:>10s}"
                  + "".join(f"{v:9.2f}" for v in best)
                  + f"{sum(best[:-len(CLOUDS)]):9.2f}{sum(best):9.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
