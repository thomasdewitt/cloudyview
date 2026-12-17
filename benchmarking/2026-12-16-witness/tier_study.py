#!/usr/bin/env python
"""What decides witness's quality tiers: how the optical depth toward the sun
is found, and what the air costs.

    uv run --extra dev python benchmarking/2026-12-16-witness/tier_study.py \\
        --demo utah-convection --tracer DIR --out DIR --phase times|errors
        [--tiers] [--crop] [--split]

Two phases, so that the timing can be done in a short quiet window and the
long reference renders after it. --phase times bakes in air (1 km grid, black
floor; and without air for --split), saves the lights in --out and times;
--phase errors loads them and renders what the errors need.

--tiers: the march toward the sun goes NEAR voxels from each point itself and
reads the rest from a grid of the optical depth toward the sun (lightmarch.wgsl
lm_tau_sun), a texel every DIVISOR voxels. Near 16, 8, 4 and 0 on the grid at
divisor 2, and near 0 on the grid at divisor 1 (full resolution):
  - (times) each one's time at --width (1920) with 4 rays a pixel and with 1
    (median of --repeats; the caller arranges a quiet GPU), and over the
    cheapest of them;
  - (times) each grid's time to fill and its memory (r16float);
  - (errors) against a reference at the tracer's width (480, 4 rays): the
    march all the way from each point (direct_tau), or with --ref-near the
    march NEAR voxels from each point and the full-resolution grid after:
    the share of cloud pixels (optical depth over 1) whose luminance is off
    by more than 2 % and 5 %, the 99th percentile of |L / L_ref - 1| over
    cloud pixels, and the sums of the cloud's and all pixels' luminance;
    and each one's cloud luminance over the path tracer's (tracer_VIEW.npz,
    black floor), with the tracer's standard error of that sum.
--crop (errors): where near 4 is furthest from near 16 at --width, a
  --window pixel window chosen by the mean of |L4 / L16 - 1| (no cloud
  counts 0), cut out at
  full size from near 16, near 4, near 0 at divisor 1 and, if its estimated
  time is under --crop-ref-limit, the reference; one exposure (near 16's
  automatic one), beside a map of L4 / L16 - 1 at +-5 %. The window at the
  tracer's width against the tracer.
--split (times): at --width, 4 rays, near 0 on the divisor-2 grid: the frame
  with air, with air but without its grid, with coarser steps through clear air
  (air_dtau, air_dz) and each one's error against the default steps (all, cloud
  and clear pixels), and with a bake without air (the cloud alone, black sky).

Every case prints and saves numbers.json when it is done, so a run cut short
keeps what it measured.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_air as sa                                         # noqa: E402
from cloudyview import image, scattering                       # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.radiance import RadianceImage                  # noqa: E402
from cloudyview.soar.lightbake import (BakedLight,              # noqa: E402
                                       FieldOnDevice, LightBaker)
from cloudyview.soar.lightmarch import (AIR_DTAU, AIR_DZ,      # noqa: E402
                                        LightMarcher)

LUM = np.array([0.2126, 0.7152, 0.0722])
NEARS = (16.0, 8.0, 4.0, 0.0)
COARSER_AIR = ((2 * AIR_DTAU, 2 * AIR_DZ), (4 * AIR_DTAU, 4 * AIR_DZ))


def lum(r):
    return r.radiance.astype(np.float64) @ LUM


def against(r, ref):
    """r's luminance against ref's: shares of cloud pixels off by over 2 and
    5 %, the 99th percentile of the relative difference there, the sums."""
    cloud = ref.depth > 1.0
    a, b = lum(r), lum(ref)
    rel = np.abs(a[cloud] / np.maximum(b[cloud], 1e-30) - 1)
    return {"cloud_over_2pc": float(np.mean(rel > 0.02)),
            "cloud_over_5pc": float(np.mean(rel > 0.05)),
            "cloud_p99": float(np.percentile(rel, 99)),
            "cloud_sum": float(a[cloud].sum() / b[cloud].sum()),
            "all_sum": float(a.sum() / b.sum())}


def pixels_against(a, b, mask):
    rel = np.abs(a[mask] / np.maximum(b[mask], 1e-30) - 1)
    return {"over_2pc": float(np.mean(rel > 0.02)),
            "over_5pc": float(np.mean(rel > 0.05)),
            "p99": float(np.percentile(rel, 99)),
            "sum": float(a[mask].sum() / b[mask].sum())}


FRAME_LOG = None
# The reference of --phase errors: its name, the grid's divisor it is
# rendered with, and render's keywords (main sets them from --ref-near).
REF, REF_DIVISOR, REF_KW = "all the way", 2, {"direct_tau": True}


def log_frame(label, seconds):
    """A line of --frame-log: the wall clock at the frame's end, what it
    was, how long its march took."""
    if FRAME_LOG is not None:
        with open(FRAME_LOG, "a") as f:
            f.write(f"{time.time():.3f}\t{label}\t{seconds:.4f}\n")


def timed(m, view, repeats, **kw):
    label = " ".join(f"{k}={v}" for k, v in sorted(kw.items()))
    warm = m.render(view, **kw)
    log_frame(f"warm {label}", warm.seconds)
    runs = []
    for _ in range(repeats):
        runs.append(m.render(view, **kw))
        log_frame(label, runs[-1].seconds)
    return float(np.median([r.seconds for r in runs])), runs[-1]


def worst_window(score, size):
    """The top-left corner of the size x size window with the largest mean
    of `score`."""
    s = np.pad(np.cumsum(np.cumsum(score, 0), 1), ((1, 0), (1, 0)))
    sums = s[size:, size:] - s[:-size, size:] - s[size:, :-size] + \
        s[:-size, :-size]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(y), int(x)


def drop(m):
    """Free a marcher's grids now rather than when it is collected: the
    full-resolution grid of a large field leaves little room for another."""
    if m is not None:
        m.tau_tex.destroy()
        m.even_tex.destroy()
        gc.collect()


def grid_bytes(m):
    cz, cy, cx = m.tau_tex.size
    return int(cz * cy * cx * 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=("times", "errors"), required=True)
    ap.add_argument("--tracer", type=Path, required=True,
                    help="score_air.py's directory with tracer_VIEW.npz "
                         "(black floor)")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--view", nargs="*", default=["opening", "under"])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--photons", type=int, default=1 << 26)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tiers", action="store_true")
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--window", type=int, default=240)
    ap.add_argument("--refills", type=int, default=None,
                    help="times the grid is filled again for its fill time "
                         "(default --repeats)")
    ap.add_argument("--ref-near", type=float, default=None,
                    help="(errors) the reference: the march toward the sun "
                         "this many voxels from each point, then the grid at "
                         "full resolution, in place of the march all the way, "
                         "whose single threads run for seconds on a periodic "
                         "field at a low sun (stratified's ended in an NVRM "
                         "Xid 109 twice, 2026-12-17)")
    ap.add_argument("--frame-log", type=Path, default=None,
                    help="append each timed frame's wall clock, setting and "
                         "time here")
    ap.add_argument("--crop-ref-limit", type=float, default=300.0,
                    help="the longest (s) the all-the-way crop reference at "
                         "--width may be expected to take")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    global FRAME_LOG, REF, REF_DIVISOR, REF_KW
    FRAME_LOG = args.frame_log
    if args.ref_near is not None:
        REF = f"near {args.ref_near:g}, divisor 1"
        REF_DIVISOR, REF_KW = 1, {"near_voxels": args.ref_near}
    if args.refills is None:
        args.refills = args.repeats
    numbers = args.out / "numbers.json"
    out = (json.loads(numbers.read_text()) if numbers.exists() else
           {"demo": args.demo, "width": args.width, "views": {}})
    if out["demo"] != args.demo or out["width"] != args.width:
        raise ValueError(f"{numbers} is for {out['demo']} at "
                         f"{out['width']} wide")
    save = lambda: numbers.write_text(json.dumps(out, indent=1))  # noqa: E731

    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    tracers = {n: np.load(args.tracer / f"tracer_{n}.npz") for n in args.view}
    small = {n: sa.view_of(n, spec, sigma, bmin, bmax,
                           tracers[n]["mean"].shape[1]) for n in args.view}
    large = {n: sa.view_of(n, spec, sigma, bmin, bmax, args.width)
             for n in args.view}
    sun = spec["sun"]
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    out["shape"] = [int(v) for v in sigma.shape]
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    saved = args.out / "light_air.npz"
    if args.phase == "times":
        el = np.radians(sun["elevation"])
        air = Air(haze_dry=sa.DEFAULT_HAZE,
                  relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY)
        t0 = time.perf_counter()
        light = baker.bake(
            sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
            sun_irradiance=sa.E, liquid=liquid, ice=ice, air=air,
            margin=None if periodic else bmax[2] / np.tan(el), grid_m=1000.0,
            photons=args.photons, rounds=args.rounds)
        light.save(saved)
        print(f"{args.demo}: field {out['shape']}, bake "
              f"{time.perf_counter() - t0:.1f} s", flush=True)
        if args.tiers:
            tier_times(args, out, save, baker, light, liquid, ice, large)
        if args.split:
            split(args, out, save, baker, light, liquid, ice, large, sun)
    else:
        light = BakedLight.load(saved)
        print(f"{args.demo}: field {out['shape']}, light from {saved}",
              flush=True)
        if args.tiers or args.crop:
            tier_errors(args, out, save, baker, light, liquid, ice, small,
                        large, tracers)
    save()


def ways():
    """(divisor, near, name) for each setting, in order."""
    return [(d, near, f"near {near:g}, divisor {d}")
            for d, nears in ((2, NEARS), (1, (0.0,))) for near in nears]


def tier_times(args, out, save, baker, light, liquid, ice, large):
    """Each setting's frame time at --width, 4 rays and 1; each grid's fill
    time (median of --repeats fills after the one on load) and memory."""
    grids = out.setdefault("grids", {})
    m = None
    for divisor, near, way in ways():
        if m is None or m.tau_divisor != divisor:
            drop(m)
            m = LightMarcher(baker, light, liquid=liquid, ice=ice,
                             tau_divisor=divisor)
            fills = [m.tau_seconds]
            log_frame(f"grid filled, divisor {divisor}", m.tau_seconds)
            for _ in range(args.refills):
                # One grid at a time: Utah's at divisor 1 is 4 GB.
                m.tau_tex.destroy()
                m.tau_tex, s = m._sun_tau()
                log_frame(f"grid refilled, divisor {divisor}", s)
                fills.append(s)
            grids[f"divisor {divisor}"] = g = {
                "texels": list(m.tau_tex.size)[::-1], "bytes": grid_bytes(m),
                "fill_on_load_s": float(fills[0]),
                "fill_s": float(np.median(fills[1:] or fills)),
                "even_grid_s": float(m.even_seconds)}
            print(f"  grid at divisor {divisor}: {tuple(g['texels'])} "
                  f"texels, {g['bytes'] / 2**20:.0f} MiB, filled in "
                  f"{g['fill_s']:.3f} s ({g['fill_on_load_s']:.3f} s on "
                  f"load); the even-step grid {g['even_grid_s']:.3f} s",
                  flush=True)
            save()
        for n in args.view:
            t4, _ = timed(m, large[n], args.repeats, near_voxels=near)
            t1, _ = timed(m, large[n], args.repeats, near_voxels=near, sub=1)
            out["views"].setdefault(n, {}).setdefault("time_s", {})[way] = {
                "4 rays": t4, "1 ray": t1}
            print(f"  {n:8s} {way:20s} {t4:7.3f} s at 4 rays, "
                  f"{t1:7.3f} s at 1 ray", flush=True)
            save()
    drop(m)
    for n in args.view:
        t = out["views"][n]["time_s"]
        low = {k: min(v[k] for v in t.values()) for k in ("4 rays", "1 ray")}
        for way, v in t.items():
            for k in ("4 rays", "1 ray"):
                v[f"{k} over cheapest"] = v[k] / low[k]
        print(f"  {n}, over the cheapest setting: " + "; ".join(
            f"{way} {v['4 rays over cheapest']:.2f} / "
            f"{v['1 ray over cheapest']:.2f}" for way, v in t.items())
            + " (4 rays / 1 ray)", flush=True)
    save()


def tier_errors(args, out, save, baker, light, liquid, ice, small, large,
                tracers):
    """Each setting against the reference (REF), at the tracer's width;
    and --crop."""
    big = {n: {} for n in args.view}           # --width, 4 rays, for the crop
    little = {n: {} for n in args.view}        # the tracer's width, 4 rays
    keep = ("near 16, divisor 2", "near 4, divisor 2", "near 0, divisor 1")
    m = None
    for divisor, near, way in ways():
        if m is None or m.tau_divisor != divisor:
            drop(m)
            m = LightMarcher(baker, light, liquid=liquid, ice=ice,
                             tau_divisor=divisor)
            if divisor == REF_DIVISOR:
                for n in args.view:
                    t0 = time.perf_counter()
                    little[n][REF] = m.render(small[n], **REF_KW)
                    took = time.perf_counter() - t0
                    out["views"].setdefault(n, {})[
                        "reference_s_at_tracer_width"] = took
                    print(f"  {n:8s} {REF} at "
                          f"{small[n].output_size[0]} wide: {took:.1f} s",
                          flush=True)
                    save()
        for n in args.view:
            little[n][way] = m.render(small[n], near_voxels=near)
            if args.crop and way in keep:
                big[n][way] = m.render(large[n], near_voxels=near)
    drop(m)
    for n in args.view:
        row = out["views"][n]
        ref = little[n][REF]
        t_mean = tracers[n]["mean"].astype(np.float64) @ LUM
        t_se = tracers[n]["luminance_se"].astype(np.float64)
        t_cloud = ref.depth > 1.0
        row["tracer_se"] = float(np.sqrt(np.sum(t_se[t_cloud] ** 2))
                                 / t_mean[t_cloud].sum())
        out["reference"] = REF
        row["against_reference"], row["over_tracer"] = {}, {}
        print(f"{args.demo} {n}, at {ref.radiance.shape[1]} wide against "
              f"{REF}:", flush=True)
        for way, r in little[n].items():
            row["over_tracer"][way] = float(lum(r)[t_cloud].sum()
                                            / t_mean[t_cloud].sum())
            if way == REF:
                continue
            a = against(r, ref)
            row["against_reference"][way] = a
            print(f"  {way:20s} cloud px >2% {a['cloud_over_2pc']:.3%}, >5% "
                  f"{a['cloud_over_5pc']:.3%}, p99 {a['cloud_p99']:.2%}; "
                  f"cloud sum {a['cloud_sum']:.5f}, all {a['all_sum']:.5f}; "
                  f"cloud / tracer {row['over_tracer'][way]:.4f}", flush=True)
        print(f"  {REF}: cloud / tracer "
              f"{row['over_tracer'][REF]:.4f} (tracer's standard "
              f"error {row['tracer_se']:.4f})", flush=True)
        save()
    if args.crop:
        m = LightMarcher(baker, light, liquid=liquid, ice=ice,
                         tau_divisor=REF_DIVISOR)
        for n in args.view:
            est = out["views"][n]["reference_s_at_tracer_width"] * (
                args.width / small[n].output_size[0]) ** 2
            if est <= args.crop_ref_limit:
                t0 = time.perf_counter()
                big[n][REF] = m.render(large[n], **REF_KW)
                print(f"  {n} {REF} at {args.width} wide: "
                      f"{time.perf_counter() - t0:.1f} s", flush=True)
            else:
                print(f"  {n}: no crop reference (expected "
                      f"{est:.0f} s > {args.crop_ref_limit:g} s)", flush=True)
            out["views"][n]["crop"] = crop(args, n, big[n], little[n],
                                           tracers[n])
            save()


def crop(args, name, big, little, tracer):
    """The window where near 4 is furthest from near 16 (the docstring)."""
    from PIL import Image
    t_mean = tracer["mean"].astype(np.float64) @ LUM
    t_se = tracer["luminance_se"].astype(np.float64)
    l16 = lum(big["near 16, divisor 2"])
    l4 = lum(big["near 4, divisor 2"])
    cloud = big["near 16, divisor 2"].depth > 1.0
    rel = np.where(cloud, l4 / np.maximum(l16, 1e-30) - 1, 0.0)
    w = args.window
    y, x = worst_window(np.abs(rel), w)
    win = (slice(y, y + w), slice(x, x + w))
    c = cloud[win]
    exposure = image.auto_exposure(
        RadianceImage(big["near 16, divisor 2"].radiance))
    panels, there_big = [], {}
    for way in ("near 16, divisor 2", "near 4, divisor 2",
                "near 0, divisor 1", REF):
        if way not in big:
            continue
        pic = image.to_image(RadianceImage(big[way].radiance[win]), exposure)
        panels.append((pic * 255 + 0.5).astype(np.uint8))
        if REF in big and way != REF:
            there_big[way] = pixels_against(
                lum(big[way])[win], lum(big[REF])[win], c)
    # L4 / L16 - 1 from -5 % (blue) through 0 (grey) to +5 % (red).
    v = np.clip(rel[win] / 0.05, -1, 1)
    grey = np.array([0.85, 0.85, 0.85])
    cold, warm = np.array([0.13, 0.4, 0.75]), np.array([0.8, 0.2, 0.15])
    t = np.abs(v)[..., None]
    diff = np.where(v[..., None] < 0, grey + (cold - grey) * t,
                    grey + (warm - grey) * t)
    diff[~c] = 1.0
    panels.append((diff * 255 + 0.5).astype(np.uint8))
    gap = np.full((w, 8, 3), 255, np.uint8)
    strip = np.concatenate(sum(([p, gap] for p in panels), [])[:-1], axis=1)
    path = args.out / f"crop_{name}.png"
    Image.fromarray(strip).save(path)
    # The same window at the tracer's width.
    k = l16.shape[1] / t_mean.shape[1]
    ys, xs = int(y / k), int(x / k)
    n = max(int(round(w / k)), 1)
    swin = (slice(ys, ys + n), slice(xs, xs + n))
    s_cloud = little[REF].depth[swin] > 1.0
    there = {way: float(lum(rr)[swin][s_cloud].sum()
                        / t_mean[swin][s_cloud].sum())
             for way, rr in little.items()}
    se = float(np.sqrt(np.sum(t_se[swin][s_cloud] ** 2))
               / t_mean[swin][s_cloud].sum())
    r = np.abs(rel[win][c])
    res = {"window_xy": [x, y], "size": w, "png": str(path),
           "panels": [p for p in ("near 16, divisor 2", "near 4, divisor 2",
                                  "near 0, divisor 1", REF)
                      if p in big] + ["L4 / L16 - 1"],
           "exposure": float(exposure), "cloud_share": float(c.mean()),
           "near4_vs_16": {"over_2pc": float(np.mean(r > 0.02)),
                           "over_5pc": float(np.mean(r > 0.05)),
                           "mean_abs": float(r.mean()),
                           "max_abs": float(r.max())},
           "against_reference_there": there_big,
           "over_tracer_there": there, "tracer_se_there": se}
    print(f"  {name}: worst window for 4 against 16: x {x}..{x + w}, y "
          f"{y}..{y + w}; cloud {c.mean():.0%}; |L4/L16 - 1| mean "
          f"{r.mean():.2%}, max {r.max():.1%}; {path}", flush=True)
    for way, a in there_big.items():
        print(f"    {way:20s} against {REF} there: >2% "
              f"{a['over_2pc']:.1%}, >5% {a['over_5pc']:.1%}, p99 "
              f"{a['p99']:.1%}, sum {a['sum']:.4f}", flush=True)
    print("    there, cloud / tracer: " + ", ".join(
        f"{w_} {v_:.4f}" for w_, v_ in there.items())
        + f" (tracer's standard error {se:.4f})", flush=True)
    return res


def split(args, out, save, baker, light, liquid, ice, large, sun):
    """The frame at near 0 taken apart: air, its grid, its steps, the cloud
    alone."""
    m = LightMarcher(baker, light, liquid=liquid, ice=ice)
    res = out.setdefault("split", {})
    for n in args.view:
        row = res.setdefault(n, {})
        t, base = timed(m, large[n], args.repeats, near_voxels=0.0)
        row["air"] = t
        row["air, no air grid"], _ = timed(m, large[n], args.repeats,
                                           near_voxels=0.0, grid=False)
        print(f"  {n:8s} near 0 with air {t:.3f} s, without its grid "
              f"{row['air, no air grid']:.3f} s", flush=True)
        b = lum(base)
        cloud = base.depth > 1.0
        clear = base.depth < 0.01
        for dtau, dz in COARSER_AIR:
            key = f"air_dtau {dtau:g}, air_dz {dz:g}"
            tc, rc = timed(m, large[n], args.repeats, near_voxels=0.0,
                           air_dtau=dtau, air_dz=dz)
            a = lum(rc)
            row[key] = {"time_s": tc,
                        "all": pixels_against(a, b, np.ones_like(cloud)),
                        "cloud": pixels_against(a, b, cloud),
                        "clear": pixels_against(a, b, clear)}
            e = row[key]
            print(f"  {n:8s} {key}: {tc:.3f} s; against the default steps: "
                  + "; ".join(f"{k} px >2% {e[k]['over_2pc']:.2%}, >5% "
                              f"{e[k]['over_5pc']:.2%}, p99 "
                              f"{e[k]['p99']:.2%}, sum {e[k]['sum']:.4f}"
                              for k in ("all", "cloud", "clear")),
                  flush=True)
        save()
    drop(m)
    t0 = time.perf_counter()
    bare = baker.bake(sun_azimuth=sun["azimuth"],
                      sun_elevation=sun["elevation"], sun_irradiance=sa.E,
                      liquid=liquid, ice=ice, photons=args.photons,
                      rounds=args.rounds)
    print(f"  bake without air {time.perf_counter() - t0:.1f} s", flush=True)
    m = LightMarcher(baker, bare, liquid=liquid, ice=ice)
    for n in args.view:
        res[n]["no air"], _ = timed(m, large[n], args.repeats,
                                    near_voxels=0.0)
        print(f"  {n:8s} near 0 without air (black sky) "
              f"{res[n]['no air']:.3f} s", flush=True)
        save()


if __name__ == "__main__":
    sys.exit(main())
