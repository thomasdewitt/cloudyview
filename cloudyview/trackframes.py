"""The frames of a recorded flight (track.py), drawn as glimpse draws the
scene it was flown in (glimpse.by_day): DayFrames by witness's march in the
quick light, OwnFrames, over the night city and through nested fields, by
glimpse's own march. Both are given a TrackSettings and a TrackFrame at a
time, and wet the lens as the flight did.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Optional

import numpy as np

from . import image
from .glimpse import render_day
from .held import Held
from .soar.look import haze_of_dry
from .soar.renderer import SoarRenderer, step_voxel
from .soar.surfaces import (SURFACE_DIRS, surface_cell_m,
                            surface_clock_period_s, surface_period_m)
from .soar.tiers import QUALITY_PRESETS
from .soar.uniforms import (APP_LIGHT_MARCH_LOD_DEGREES,
                            APP_VIEW_STEP_LOD_DEGREES,
                            DEFAULT_OCEAN_REFLECTANCE, SceneState, ViewState,
                            camera_world_origin)

# Every frame of glimpse's own march starts its jitter sequence this far from
# the last, so neighbouring frames' accumulation passes are decorrelated. The
# browser's renderTrackVideo uses the same stride (frameIndex: i * 1024).
FRAME_INDEX_STRIDE = 1024


def surface_meta(surface: str) -> dict:
    """What the installed tile of a surface says of itself."""
    return json.loads((SURFACE_DIRS[surface] / "meta.json").read_text())


def _view(s, frame, bmin, bmax, **more) -> ViewState:
    return ViewState(
        camera_position=[float(v) for v in
                         camera_world_origin(frame.position, bmin, bmax)],
        azimuth=frame.azimuth, elevation=frame.elevation, fov=frame.fov,
        output_size=s.size, render_size=s.size,
        sun_azimuth=s.sun_azimuth, sun_elevation=s.sun_elevation, **more)


class DayFrames:
    """By day over the sea: one quick light for the flight, and witness's
    march for each frame."""

    def __init__(self, s, field, *, lens: bool):
        self.s = s
        self.held = Held(field, s.periodic, True)
        self.bmin, self.bmax = self.held.bmin, self.held.bmax
        self.lens = None
        if lens:
            # The drops are glimpse's own renderer's; it reads the field for
            # them where this one holds it.
            on = self.held.device
            self.lens = SoarRenderer(periodic=s.periodic, device=on.device,
                                     uneven_levels=on.uneven)
            self.lens.share_volume(on.store)
            self.lens.reset_lens()

    def draw(self, frame, index: int, surface_offset,
             lens_dt: Optional[float]) -> np.ndarray:
        s = self.s
        view = _view(s, frame, self.bmin, self.bmax)
        linear = render_day(self.held, view, haze=s.haze, quality=s.quality,
                            surface_origin=surface_offset, seed=index)
        picture = image.tone_map(linear, s.exposure, s.tone_map_gamma,
                                 s.tone_map_white_point, s.contrast)
        if lens_dt is None:
            return picture
        state = dataclasses.replace(self.held.device.scene_state(),
                                    z_levels=self.held.device.z_levels)
        return self.lens.through_lens(state, view, picture, lens_dt)


class OwnFrames:
    """Over the night city, or with a field nested in another: glimpse's own
    march, at the tier's parked accumulation."""

    def __init__(self, s, levels, *, lens: bool):
        """`levels` are the NestedLevels, finest first."""
        for name in ("haze_height_dependent", "lod_strength"):
            if getattr(s, name) is None:
                raise ValueError(f"the track header's 'render' block has no "
                                 f"'{name}', which this scene's march needs")
        self.s, self.lens = s, lens
        self.tier = tier = QUALITY_PRESETS[s.quality]
        outer = levels[-1]
        self.bmin, self.bmax = outer.bmin, outer.bmax
        uneven = any(level.uneven for level in levels)
        self.renderer = SoarRenderer(periodic=s.periodic,
                                     nested=len(levels) > 1,
                                     uneven_levels=uneven, tone_map=True,
                                     surface=s.surface)
        self.renderer.upload_volume(outer.sigma)
        meta = self.renderer.surface_meta
        voxel = step_voxel(np.subtract(outer.bmax, outer.bmin),
                           outer.sigma.shape, uneven)
        self.state = SceneState(
            bmin=[float(v) for v in outer.bmin],
            bmax=[float(v) for v in outer.bmax],
            dt_view=voxel * tier["step_factor"],
            dt_light=voxel * tier["light_step_factor"],
            periodic=s.periodic,
            ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE,
            ocean_fif_dx=surface_cell_m(s.surface, meta),
            ocean_tile_extent=float(meta["tile_extent_m"]),
            ocean_max_lod=int(meta["mips"]) - 1,
            surface_period_m=surface_period_m(s.surface, meta),
            clock_period_s=surface_clock_period_s(s.surface, meta),
            nested=len(levels) > 1,
            surface=s.surface,
            **({"city_tile_offset_m": s.city_tile_offset_m}
               if s.surface == "city" else {}),
            z_levels=[float(v) for v in outer.z],
        )
        if len(levels) > 1:
            fine = levels[0]
            self.renderer.upload_nest(fine.sigma)
            self.state.nest_bmin = [float(v) for v in fine.bmin]
            self.state.nest_bmax = [float(v) for v in fine.bmax]
            voxel = step_voxel(np.subtract(fine.bmax, fine.bmin),
                               fine.sigma.shape, uneven)
            self.state.dt_view_nest = voxel * tier["step_factor"]
            self.state.dt_light_nest = voxel * tier["light_step_factor"]
            self.state.nest_z_levels = [float(v) for v in fine.z]
        self.renderer.reset_lens()

    def draw(self, frame, index: int, surface_offset,
             lens_dt: Optional[float]) -> np.ndarray:
        s, tier = self.s, self.tier
        view = _view(
            s, frame, self.bmin, self.bmax,
            exposure=s.exposure, tone_map_gamma=s.tone_map_gamma,
            tone_map_white_point=s.tone_map_white_point, contrast=s.contrast,
            haze=haze_of_dry(s.haze),
            haze_height_dependent=s.haze_height_dependent,
            light_march_lod_degrees=APP_LIGHT_MARCH_LOD_DEGREES * s.lod_strength,
            view_step_lod_degrees=APP_VIEW_STEP_LOD_DEGREES * s.lod_strength,
            light_cache=bool(tier["light_cache"]),
            ahead_march=bool(tier["ahead_march"]),
            fine_gradient=bool(tier["fine_gradient"]),
            frame_index=index * FRAME_INDEX_STRIDE,
            scene_time=frame.scene_time,
            city_roof_density=tier["city_roof_density"])
        # The light cache depends on the field and the sun, neither of which
        # moves along a track, so the renderer bakes it once, at the first
        # frame.
        return self.renderer.render(
            dataclasses.replace(self.state, surface_offset_m=surface_offset),
            view, frames=int(tier["accumulate"]), lens_dt=lens_dt)
