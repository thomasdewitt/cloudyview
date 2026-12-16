"""Mitsuba 3's volpath. MITSUBA_PYTHON mitsuba_trace.py SCENE.npz OUT.npz [spp]"""
import sys
import time

import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_mono")
from cloud_scene import FOV, SIZE, SUN, VIEWS, direction          # noqa: E402

T = mi.ScalarTransform4f
z = np.load(sys.argv[1])
spp = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
sigma = z["sigma"].astype(np.float32) * 1000.0                    # per km
step = np.array((z["dx"], z["dx"], z["dz"]), float) / 1000.0
half = step * sigma.shape / 2
# A ring of zeros fades the field out over the box's last half cell, as
# cloudyview's shader does (volume.wgsl, edge_taper); the box still cuts it.
ringed = np.pad(sigma, 1)
grid_half = step * ringed.shape / 2
grid = mi.VolumeGrid(np.transpose(ringed, (2, 1, 0))[..., None].copy())
phase = ", ".join(repr(float(v)) for v in z["phase"][::-1])       # from mu = -1
out = {}
for name, (at, azimuth, elevation) in VIEWS.items():
    at = np.array(at)
    scene = mi.load_dict({
        "type": "scene",
        # No roulette: past rr_depth it ends at least 5% of the paths at each
        # scattering, however much they carry, and in thick cloud the few
        # that survive are then rare and enormous.
        "integrator": {"type": "volpath", "max_depth": -1,
                       "rr_depth": 1000000},
        "sun": {"type": "directional", "irradiance": 1.0,
                "direction": (-direction(*SUN)).tolist()},
        "cloud": {
            "type": "cube", "to_world": T().scale(half.tolist()),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "heterogeneous", "albedo": 1.0,
                "sigma_t": {"type": "gridvolume", "grid": grid,
                            "filter_type": "trilinear", "wrap_mode": "clamp",
                            "raw": True, "accel": False, "to_world":
                            T().translate((-grid_half).tolist()).scale(
                                (2 * grid_half).tolist())},
                "phase": {"type": "tabphase", "values": phase}}},
        "sensor": {
            "type": "perspective", "fov": FOV, "fov_axis": "x",
            "near_clip": 0.001, "far_clip": 1000.0,
            "to_world": T().look_at(
                origin=at.tolist(),
                target=(at + direction(azimuth, elevation)).tolist(),
                up=[0, 0, 1]),
            "film": {"type": "hdrfilm", "width": SIZE[0], "height": SIZE[1],
                     "pixel_format": "luminance", "rfilter": {"type": "box"}},
            "sampler": {"type": "independent"}}})
    passes = []
    t = time.time()
    for seed in range(32):
        image = np.array(mi.render(scene, spp=spp, seed=seed))
        passes.append(image.reshape(SIZE[1], SIZE[0]))
    out[name] = np.array(passes)
    print(name, f"mean {np.mean(passes):.6f} in {time.time() - t:.1f} s",
          flush=True)
np.savez(sys.argv[2], **out)
