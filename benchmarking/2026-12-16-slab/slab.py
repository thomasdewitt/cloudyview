"""The path tracer against the exact solution of a uniform slab.

    uv run python benchmarking/2026-12-16-slab/slab.py OUT.json [--spp N]

Liquid cloud, horizontally endless, over black, no air, the sun 40 degrees
from the vertical; the radiance straight up out of its top and straight down
out of its bottom (tests/renderer/slab.py has the solution). With the forward
peak treated as the renderer does (peak share 0.5) and without (0).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cloudyview import scattering                                # noqa: E402
from cloudyview.soar.pathtracer import PathTracer                # noqa: E402
from cloudyview.soar.uniforms import SceneState, ViewState       # noqa: E402
from tests.renderer.slab import radiance                         # noqa: E402

SUN_ELEVATION = 50.0
DEPTH = 1600.0
CELLS = (8, 8, 64)


def faded(cells):
    """The share of a uniform column's optical depth that the renderer keeps:
    in the outer half of the end cells the cloud fades linearly to half
    (volume.wgsl, edge_taper)."""
    return 1.0 - 0.25 / cells



def render(pt, looking, spp, seed):
    z = 4000.0 if looking == "down" else 300.0
    state = SceneState(bmin=[0.0, 0.0, 1000.0], bmax=[800.0, 800.0, 1000.0 + DEPTH],
                       dt_view=100.0, dt_light=100.0, periodic=True,
                       ocean_enabled=False)
    view = ViewState(camera_position=[400.0, 400.0, z], azimuth=0.0,
                     elevation=-90.0 if looking == "down" else 90.0, fov=0.5,
                     output_size=(64, 64), render_size=(64, 64),
                     sun_azimuth=150.0, sun_elevation=SUN_ELEVATION)
    start = time.time()
    r = pt.render(state, view, spp=spp, sun_irradiance=(1, 1, 1), seed=seed)
    assert r.complete and r.violations == 0
    v = r.mean.reshape(-1, 3)
    return dict(mean=v.mean(0).tolist(),
                se=(v.std(0, ddof=1) / np.sqrt(len(v))).tolist(),
                seconds=time.time() - start,
                scatterings=float(r.scatterings.sum() / r.samples.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--spp", type=int, default=16384,
                    help="sixteen times as many without the peak's treatment")
    ap.add_argument("--tau", type=float, nargs="+",
                    default=[0.1, 0.3, 1, 3, 10, 30, 100])
    ap.add_argument("--peak", type=float, nargs="+", default=[0.5, 0.0])
    args = ap.parse_args()
    p = scattering.liquid()
    mu = float(np.sin(np.radians(SUN_ELEVATION)))
    pt = PathTracer(periodic=True)
    pt.set_sky(np.zeros((4, 8, 3)))
    rows = []
    for tau in args.tau:
        exact = np.array([radiance(p.one_minus_mu, p.values[:, c],
                                   1 - p.coalbedo[c], tau, mu)
                          for c in range(3)]).T
        pt.upload_volume(np.full(CELLS, tau / DEPTH / faded(CELLS[2]), np.float32), brick=4)
        for peak in args.peak:
            pt.set_phase(p, peak_share=peak)
            for looking, want in (("down", exact[0]), ("up", exact[1])):
                got = render(pt, looking, args.spp * (1 if peak else 16), seed=5)
                got.update(tau=tau, peak_share=peak, looking=looking,
                           exact=want.tolist())
                rows.append(got)
                m, s = np.array(got["mean"]), np.array(got["se"])
                print(f"tau {tau:5g}  peak {peak:3g}  looking {looking:4s}  "
                      f"exact {want[1]:.5f}  off by (R G B) "
                      + " ".join(f"{100 * (a / b - 1):+.2f}%" for a, b in zip(m, want))
                      + "  standard error " +
                      " ".join(f"{100 * a / b:.2f}%" for a, b in zip(s, want))
                      + f"  {got['seconds']:.1f} s", flush=True)
                args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
