#!/usr/bin/env python
"""What a loop iteration of the tracer costs, with and without events.

    uv run python benchmarking/2026-11-28-full-monte-carlo/step_cost.py

One loop serves a tracker step and every event (a new sample, a scattering,
a ray leaving the box). A GPU runs lanes 32 to a warp, and a warp pays for
an event's code whenever any of its lanes takes it. A box of thin uniform
haze makes the share of such iterations whatever is wanted: with bricks of
`brick` cells a ray crosses about 128 / brick bricks between events, so
small bricks mean many plain steps to an event. Prints nanoseconds per lane
iteration against the share of iterations that are events.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cloudyview.soar.pathtracer import (PathTracer,           # noqa: E402
                                        phase_table_from_cosines)
from cloudyview.soar.uniforms import SceneState, ViewState    # noqa: E402

N = 128
BMIN = np.array([0.0, 0.0, 1000.0])
BMAX = BMIN + N * 100.0


def main():
    state = SceneState(bmin=list(BMIN), bmax=list(BMAX), dt_view=100.0,
                       dt_light=100.0, periodic=False, ocean_enabled=False)
    centre = 0.5 * (BMIN + BMAX)
    view = ViewState(camera_position=list(centre + np.array([0.0, 0.0, -9000.0])),
                     azimuth=0.0, elevation=89.0, fov=40.0,
                     output_size=(512, 512), render_size=(512, 512),
                     sun_azimuth=120.0, sun_elevation=40.0)
    pt = PathTracer()
    pt.set_phase(phase_table_from_cosines(np.ones(3)))
    pt.set_sky(np.ones((4, 8, 3)))
    for sigma0 in (1e-9, 3e-4):
        sigma = np.full((N, N, N), sigma0, np.float32)
        for brick in (1, 2, 4, 16, 64):
            pt.upload_volume(sigma, brick=brick)
            best = None
            for _ in range(3):
                r = pt.render(state, view, spp=1024, sun_irradiance=(1, 1, 1),
                              albedo=1.0, seed=1, weight_roulette=0.0)
                if best is None or r.seconds < best.seconds:
                    best = r
            n = float(best.samples.sum(dtype=np.int64))
            events = n * 2 + best.scatterings.sum() * 2   # start, leave; scatter, shadow leave
            share = events / best.steps
            print(f"sigma {sigma0:g} brick {brick:2d}: {best.steps / n:7.1f} "
                  f"iterations a path, events {share * 100:5.1f}% of them "
                  f"(some lane of a warp of 32 in one: "
                  f"{(1 - (1 - share) ** 32) * 100:5.1f}%), "
                  f"{best.seconds / best.steps * 1e9:.4f} ns an iteration, "
                  f"scatterings a path {best.scatterings.sum() / n:.2f}")


if __name__ == "__main__":
    main()
