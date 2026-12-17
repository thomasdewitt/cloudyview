"""Where witness's time goes over open water: the march's own seconds at
--size, one ray a pixel, the app's High (no near march), for views from
300 m over the sea, with the march's shader as it is and with one piece
taken out at a time:

  no ray on      the ray stops at the sea (lm_sample's second leg dropped)
  no body rays   every ray on is off a facet (MC_SEA_REFLECT_SHARE 1)
  a smooth sea   the facets' slopes at 1e-4 (on the waves' normal, or on
                 the mean normal): rays on that neighbouring pixels share
  no clear air   the ray on adds no air's light in the box's empty cells

Each variant's shader text is asserted to differ from the original. The
pictures are not used: only the time.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_air as sa                                         # noqa: E402
from cloudyview import scattering                              # noqa: E402
from cloudyview.atmosphere import Air                          # noqa: E402
from cloudyview.soar import shader                             # noqa: E402
from cloudyview.soar.lightbake import FieldOnDevice, LightBaker  # noqa: E402
from cloudyview.soar.lightmarch import LightMarcher             # noqa: E402
from cloudyview.soar.uniforms import ViewState                  # noqa: E402

WIND = 5.0
VARIANTS = {
    "as it is": [],
    "no ray on": [(
        "d = lm_meet_sea(origin, d, &carry, rng);",
        "d = lm_meet_sea(origin, d, &carry, rng); break;")],
    "no body rays": [(
        "const MC_SEA_REFLECT_SHARE: f32 = 0.9;",
        "const MC_SEA_REFLECT_SHARE: f32 = 1.0;")],
    "a smooth sea": [(
        """    let on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                           vec3<f32>(1.0), rng);""",
        """    let on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, 1e-4,
                           vec3<f32>(1.0), rng);""")],
    "a smooth sea, mean normal": [(
        """    let on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                           vec3<f32>(1.0), rng);""",
        """    let on = mc_sea_onward(u.water_reflectance, vec3<f32>(0.0, 0.0, 1.0),
                           toward, 1e-4, vec3<f32>(1.0), rng);""")],
    "no clear air in the box": [(
        """                if (air) {
                    going = lm_air_segment(origin, dir, a, t_done, jitter,
                                           true, &carry);
                }""", "")],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", default="congestus")
    ap.add_argument("--main", type=Path,
                    default=Path.home() / "code-and-data" / "cloudyview")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--repeats", type=int, default=7)
    args = ap.parse_args()
    sigma, share, bmin, bmax, periodic, spec, step = sa.load(
        args.demo, args.main / "data" / "demos")
    sun = spec["sun"]
    liquid = scattering.liquid()
    ice = None if share is None else scattering.ice()
    field = FieldOnDevice(sigma, bmin=bmin, bmax=bmax, periodic=periodic,
                          ice_fraction=share)
    del sigma
    baker = LightBaker(field)
    margin = None if periodic else bmax[2] / math.tan(
        math.radians(sun["elevation"]))
    light = baker.bake(
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"],
        sun_irradiance=sa.E, liquid=liquid, ice=ice,
        air=Air(haze_dry=sa.DEFAULT_HAZE,
                relative_humidity=sa.DEFAULT_RELATIVE_HUMIDITY),
        margin=margin, photons=1 << 24, seed=0, wind_speed=WIND)
    centre = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 300.0]
    size = tuple(args.size)
    views = {f"{el:.0f} down": ViewState(
        camera_position=centre, azimuth=sun["azimuth"], elevation=-el,
        fov=60.0, output_size=size, render_size=size,
        sun_azimuth=sun["azimuth"], sun_elevation=sun["elevation"])
        for el in (10.0, 30.0, 85.0)}
    original = shader.assemble_transport
    for name, edits in VARIANTS.items():
        def patched(program, _edits=edits):
            text = original(program)
            for a, b in _edits:
                assert text.count(a) == 1, (name, a[:50])
                text = text.replace(a, b)
            return text
        shader.assemble_transport = patched
        m = LightMarcher(baker, light, liquid=liquid, ice=ice)
        shader.assemble_transport = original
        row = []
        for vname, v in views.items():
            m.render(v, sub=1, near_voxels=0.0, wind_speed=WIND)
            s = [m.render(v, sub=1, seed=k + 1, near_voxels=0.0,
                          wind_speed=WIND).seconds
                 for k in range(args.repeats)]
            row.append(f"{vname} {np.median(s) * 1e3:.1f} ms")
        print(f"  {name}: " + ", ".join(row), flush=True)
        del m


if __name__ == "__main__":
    main()
