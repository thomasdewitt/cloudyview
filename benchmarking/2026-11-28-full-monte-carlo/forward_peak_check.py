#!/usr/bin/env python
"""The forward peak gathered by the shadow rays, against the peak followed
literally, on a demo still's view (stratified: ice, sun 4.5 degrees up;
congestus: thick liquid, sun 51.5 degrees up).

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/forward_peak_check.py [SPP] [DEMO] [AIM]

Two independent literal runs (a share 0.3 of scattered directions aimed at
the sun, no throughput roulette) at 16 x SPP, and one run through the
shadow rays at 2 x SPP, at 240 x 121. Prints each run's noise over cloud
pixels and, against the first literal run, the ratio of sums and the spread
of 8 x 8 block ratios. The second literal run says how far apart two exact
answers are at this many samples; the approximation is resolved only by
what exceeds that.
"""
import sys, json, importlib, numpy as np
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tools"))
from cloudyview import phase
from cloudyview.soar.pathtracer import PathTracer, phase_table_from_angles
from cloudyview.soar.uniforms import SceneState, ViewState, camera_world_origin
import prebake_demos as pb
C = REPO / "benchmarking/2026-11-28-full-monte-carlo/cases"
DEMO = sys.argv[2] if len(sys.argv) > 2 else "stratified"
spec = next(s for s in pb.DEMOS if s["id"] == DEMO)
spec = dict(spec, src=REPO / "data" / "demos") if spec.get("src") is None else spec
still = spec["still"]; sun = json.loads((C / f"sky_{DEMO}/sun.json").read_text())
field = pb.load_demo(spec)
sigma, ice, geom, *_ = importlib.import_module("cloudyview.behold")._prepare_extinction(field)
hx, hy = 0.5 * geom.width_x, 0.5 * geom.width_y
bmin = [-hx, -hy, float(geom.z_bottom)]; bmax = [hx, hy, float(geom.z_bottom + geom.height_z)]
size = (240, 121); voxel = min((bmax[k] - bmin[k]) / sigma.shape[k] for k in range(3))
state = SceneState(bmin=bmin, bmax=bmax, dt_view=voxel, dt_light=voxel, periodic=False, ocean_enabled=True, ocean_z=0.0)
view = ViewState(camera_position=[float(v) for v in camera_world_origin(still["position"], bmin, bmax)],
                 azimuth=still["azimuth"], elevation=still["elevation"], fov=still["fov"], output_size=size, render_size=size,
                 sun_azimuth=sun["sun_azimuth"], sun_elevation=sun["sun_elevation"])
pt = PathTracer(); pt.upload_volume(sigma, ice_fraction=ice, brick=4); pt.set_sky(np.load(C / f"sky_{DEMO}/sky.npy"))
LUM = np.array((0.2126, 0.7152, 0.0722))
out = {}
T = phase_table_from_angles
SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
# The literal runs' share of directions aimed at the sun. Aiming tames the
# peak where paths are short (the cirrus: under one scattering a path). In
# thick cloud it must be 0: its weights multiply along a path, and over
# hundreds of scatterings a few paths come to carry everything (two aimed
# runs of 32768 spp on the congestus view differed by 15% in their sums).
AIM = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
CONFIGS = ((f"literal A (aim {AIM:g})", 0.0, AIM, 0.0, 1, 16), (f"literal B (aim {AIM:g})", 0.0, AIM, 0.0, 2, 16),
           ("peak through shadow rays", phase.PEAK_SHARE, 0.0, 0.1, 3, 2))
for name, share, aim, wr, seed, mult in CONFIGS:
    if share:
        pt.set_phase(T(*phase.liquid_phase()), T(*phase.ice_phase()), liquid_rest=T(*phase.liquid_rest()),
                     ice_rest=T(*phase.ice_rest()), peak_share=share)
    else:
        pt.set_phase(T(*phase.liquid_phase()), T(*phase.ice_phase()))
    r = pt.render(state, view, spp=SPP * mult, sun_irradiance=sun["sun_irradiance"], seed=seed, aim=aim, weight_roulette=wr)
    lum = r.mean @ LUM; h, w = lum.shape
    med = np.median(sliding_window_view(np.pad(lum, 4, mode="edge"), (9, 9)).reshape(h, w, 81), axis=-1)
    cloud = (r.scatterings > 0.5 * r.samples)
    if DEMO == "stratified":
        cloud[100:] = False          # the rows above the horizon
    spk = (lum > 2 * med) & cloud
    # where the speckles are: angle of the pixel's ray from the sun
    rows = np.asarray(__import__("cloudyview.soar.uniforms", fromlist=["pack_uniforms"]).pack_uniforms(state, view)).reshape(-1, 4).astype(float)
    px = (np.arange(w) + 0.5)[None, :]; py = (np.arange(h) + 0.5)[:, None]
    d = rows[1, :3] + ((2 * px / w - 1) * rows[0, 3])[..., None] * rows[2, :3] + ((1 - 2 * py / h) * rows[0, 3] / rows[1, 3])[..., None] * rows[3, :3]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(d @ rows[4, :3], -1, 1)))
    rse = np.where(lum > 0, r.luminance_se / lum, 0)
    print(f"{name:26s}: cloud pixels {cloud.sum()}, speckles (> 2x the 9x9 median) {spk.sum()} = {spk.sum() / cloud.sum() * 100:.2f}%, "
          f"cloud mean {lum[cloud].mean():.4f}, cloud median {np.median(lum[cloud]):.4f}, relative SE median {np.median(rse[cloud]):.3f} p99 {np.percentile(rse[cloud], 99):.3f}, {r.seconds:.1f} s")
    if spk.sum():
        a = ang[spk]; print(f"                speckle pixels' angle from the sun: min {a.min():.0f}, median {np.median(a):.0f}, max {a.max():.0f} degrees; "
                            f"all cloud pixels: median {np.median(ang[cloud]):.0f}")
    out[name] = (lum, r.luminance_se, cloud)
def blocks(x, k=8):
    hh, ww = x.shape[0] // k * k, x.shape[1] // k * k
    return x[:hh, :ww].reshape(hh // k, k, ww // k, k).sum(axis=(1, 3))
ref = CONFIGS[0][0]
a, sa, ca = out[ref]
for name in out:
    if name == ref:
        continue
    b, sb, cb = out[name]
    m = ca & cb
    zb = blocks(np.where(m, b - a, 0)) / np.sqrt(np.maximum(blocks(np.where(m, sa ** 2 + sb ** 2, 0)), 1e-300))
    keep = blocks(m.astype(float)) > 48
    rb = (blocks(np.where(m, b, 0)) / np.maximum(blocks(np.where(m, a, 0)), 1e-300))[keep]
    zb = zb[keep]
    print(f"{name:26s} / {ref} over cloud: sum ratio {b[m].sum() / a[m].sum():.4f} +- {np.sqrt((sa[m] ** 2 + sb[m] ** 2).sum()) / a[m].sum():.4f}; "
          f"8x8 blocks: z mean {zb.mean():+.2f} rms {np.sqrt((zb ** 2).mean()):.2f}; ratio p5 {np.percentile(rb, 5):.3f} median {np.median(rb):.3f} p95 {np.percentile(rb, 95):.3f}")
