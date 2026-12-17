"""witness's march in Python (wgpu) at the app's High (one ray, step 0.5
voxel, the ray on at 2.0, no near march, sea at 5 m/s), congestus, for
Marigold's water view and Cirrus's down30, at the sizes given: the median
(and quartiles) of 15 renders after one to warm. After Cirrus's time_one.py,
with a light made here at 10 million photons. Prints one JSON line a view.

    uv run python py_views.py CHECKOUT [WxH ...]"""
import json
import sys
from pathlib import Path

import numpy as np

checkout = Path(sys.argv[1])
sizes = [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]] or [(1560, 888)]
sys.path.insert(0, str(checkout / "benchmarking/2026-12-16-witness"))
import score_air as sa                                          # noqa: E402
from cloudyview import scattering                               # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker  # noqa: E402
from cloudyview.soar.lightmarch import STEP_VOXELS, LightMarcher  # noqa: E402
from cloudyview.soar.uniforms import ViewState                  # noqa: E402

sigma, share, bmin, bmax, periodic, spec, _ = sa.load(
    "congestus", Path.home() / "code-and-data/cloudyview/data/demos")
sun = spec["sun"]
field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic, ice_fraction=share)
baker = LightBaker(field)
import math                                                     # noqa: E402
from cloudyview.atmosphere import Air                           # noqa: E402
liquid = scattering.liquid()
ice = None if share is None else scattering.ice()
light = baker.bake(
    sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
    sun_irradiance=sa.E, liquid=liquid, ice=ice,
    air=Air(haze_dry=sa.DEFAULT_HAZE, relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
    margin=None if periodic else bmax[2] / math.tan(math.radians(sun["elevation"])),
    photons=10_000_000, seed=0, wind_speed=5.0)
m = LightMarcher(baker, light, liquid=liquid, ice=ice)
print(json.dumps({"bmin": [float(v) for v in bmin], "bmax": [float(v) for v in bmax],
                  "sun": sun, "step_voxels": STEP_VOXELS}), flush=True)
centre = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 300.0]
views = {"water": ([0.0, 0.0, 300.0], 90.0, -30.0),
         "down30": (centre, sun["azimuth"], -30.0)}
kw = dict(sub=1, near_voxels=0.0, wind_speed=5.0, on_step_voxels=4.0 * STEP_VOXELS)
n = 0
for size, fov in [(z, f) for z in sizes for f in (100.0, 60.0)]:
    for name, (pos, az, el) in views.items():
        v = ViewState(camera_position=pos, azimuth=az, elevation=el, fov=fov,
                      output_size=size, render_size=size,
                      sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"])

        def t():
            global n
            n += 1
            return m.render(v, seed=n, **kw).seconds * 1e3
        t()
        ms = [t() for _ in range(15)]
        print(json.dumps({"view": name, "size": size, "fov": fov,
                          "median": round(float(np.median(ms)), 1),
                          "q": [round(float(np.quantile(ms, q)), 1) for q in (0.25, 0.75)]}),
              flush=True)
