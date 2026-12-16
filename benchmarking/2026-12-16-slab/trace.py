"""Cloudyview's path tracer. uv run python trace.py SCENE.npz OUT.npz [spp]"""
import sys
import time

import numpy as np

from cloud_scene import FOV, SIZE, SUN, VIEWS
from cloudyview.scattering import PhaseFunction
from cloudyview.soar.pathtracer import PathTracer
from cloudyview.soar.uniforms import SceneState, ViewState

z = np.load(sys.argv[1])
spp = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
sigma = z["sigma"].astype(np.float32)
step = np.array((z["dx"], z["dx"], z["dz"]), float)
box = step * sigma.shape
middle = np.array((0, 0, 1000.0 + box[2] / 2))
p = PhaseFunction(np.degrees(2 * np.arcsin(np.sqrt(z["one_minus_mu"] / 2))),
                  np.repeat(z["phase"][:, None], 3, 1), np.zeros(3))
pt = PathTracer()
pt.upload_volume(sigma)
pt.set_sky(np.zeros((4, 8, 3)))
state = SceneState(bmin=list(middle - box / 2), bmax=list(middle + box / 2),
                   dt_view=100.0, dt_light=100.0, periodic=False,
                   ocean_enabled=False)
out = {}
for name, (at, azimuth, elevation) in VIEWS.items():
    view = ViewState(camera_position=list(middle + 1000 * np.array(at)),
                     azimuth=azimuth, elevation=elevation, fov=FOV,
                     output_size=SIZE, render_size=SIZE, sun_azimuth=SUN[0],
                     sun_elevation=SUN[1])
    for peak in (0.0, 0.5):
        pt.set_phase(p, peak_share=peak)
        passes = []
        t = time.time()
        for seed in range(8):
            r = pt.render(state, view, spp=spp * (8 if peak == 0 else 1),
                          sun_irradiance=(1, 1, 1), sun_half_angle_deg=0.02,
                          seed=seed)
            assert r.complete and r.violations == 0
            passes.append(r.mean[..., 1])
        out[f"{name}_{peak}"] = np.array(passes)
        print(name, peak, f"mean {np.mean(passes):.6f} in {time.time() - t:.1f} s",
              flush=True)
np.savez(sys.argv[2], **out)
