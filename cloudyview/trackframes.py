"""The frames of a recorded flight (track.py), drawn as glimpse draws them:
over the sea (glimpse.render_day) or the night city (render_night). A Frames
is given a TrackSettings and a TrackFrame at a time, and wets the lens as the
flight did.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import image
from .glimpse import render_day, render_night
from .held import Held
from .soar.lens import Lens
from .soar.uniforms import ViewState, camera_world_origin

# Every frame over the city starts its jitter sequence this far from the last,
# so neighbouring frames' samples are decorrelated. The browser's
# renderTrackVideo uses the same stride (frameIndex: i * 1024).
FRAME_INDEX_STRIDE = 1024


class Frames:
    """The field of a flight, its one light, and its lens."""

    def __init__(self, s, field, *, nest=None, lens: bool):
        self.s = s
        self.held = Held(field, s.periodic, True, nest=nest)
        self.lens = (Lens(self.held.device, night=s.surface == "city")
                     if lens else None)

    def draw(self, frame, index: int, surface_offset,
             lens_dt: Optional[float]) -> np.ndarray:
        s, held = self.s, self.held
        view = ViewState(
            camera_position=[float(v) for v in camera_world_origin(
                frame.position, held.bmin, held.bmax)],
            azimuth=frame.azimuth, elevation=frame.elevation, fov=frame.fov,
            output_size=s.size, render_size=s.size,
            sun_azimuth=s.sun_azimuth, sun_elevation=s.sun_elevation,
            frame_index=index * FRAME_INDEX_STRIDE,
            scene_time=frame.scene_time, exposure=s.exposure,
            tone_map_gamma=s.tone_map_gamma,
            tone_map_white_point=s.tone_map_white_point, contrast=s.contrast)
        asked = dict(haze=s.haze, ice=s.ice, quality=s.quality)
        if s.surface == "city":
            picture = render_night(held, view, city_offset=surface_offset,
                                   **asked)
        else:
            picture = image.tone_map(
                render_day(held, view, surface_origin=surface_offset,
                           seed=index, **asked),
                s.exposure, s.tone_map_gamma, s.tone_map_white_point,
                s.contrast)
        if self.lens is None:
            return picture
        return self.lens.through(picture, view, lens_dt)
