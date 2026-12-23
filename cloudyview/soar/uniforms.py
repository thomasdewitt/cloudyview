"""The shader's uniform block: what a scene and a view are, and how they pack.

SceneState is the field and the surface under it; ViewState is one frame's
camera, sun and look. pack_uniforms turns the pair, and the field's size from
the host that holds its textures, into the 16 rows of four float32 that
shader/uniforms.wgsl declares. The browser packs the same block in
web/soar/uniforms.js, and tests/app/test_uniform_parity.py compares the two byte
for byte, so the arithmetic here is written to match the JavaScript:
the order of operations, where float64 narrows to float32, and which
functions are used (sqrt and fmod are correctly rounded everywhere; pow is
not).

Conventions the shader fixes:
  * FOV is HORIZONTAL.
  * Relative camera z is anchored to the physical surface, not the bottom of
    the data: rel_z = -1 is sea level (camera_world_origin).
  * Booleans travel as 0.0/1.0 floats and are tested with `> 0.5`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .surfaces import check_surface
from .tiers import CITY_ROOF_DENSITY_RANGE


# Rows of vec4<f32> in the block (shader/uniforms.wgsl lists what each holds).
UNIFORM_ROWS = 16
UNIFORM_NBYTES = UNIFORM_ROWS * 16          # 256
# Where two slots sit in the block, as (row, column), for the passes that
# write them into a packed block themselves.
SLOT_TILE_CELL = (10, 0)
SLOT_LENS_DT = (11, 3)

DEG = math.pi / 180.0

# --- defaults; web/soar/constants.js holds the browser's copies -------------

DEFAULT_SUN_AZIMUTH = 20.0
DEFAULT_SUN_ELEVATION = 55.0
DEFAULT_EXPOSURE = 4.0
DEFAULT_OCEAN_REFLECTANCE = (0.0020, 0.0045, 0.0126)
# The angle the night city's detail is resolved at where a pixel's is less, in a
# still (tiers.py; the browser's flying tiers have their own).
STILL_CITY_LOD_DEGREES = 0.006

# The display gamma.
DEFAULT_TONE_MAP_GAMMA = 1.66
TONE_MAP_GAMMA_LIMITS = (1.0, 4.0)

# The extended-Reinhard white point: the exposed radiance that maps to 1.0.
# It decides whether a sunlit cloud face reaches white or stays a bright
# grey. Below 4 the whole picture clips; above 40 the curve is within a
# fraction of a percent of linear through the shoulder and the number does
# nothing.
DEFAULT_TONE_MAP_WHITE_POINT = 30.0
TONE_MAP_WHITE_POINT_LIMITS = (4.0, 40.0)

# Display-space contrast about mid-grey, applied after the gamma encode.
# 1.0 is exactly the identity (shader/tonemap.wgsl's tone_map says why the
# arithmetic is written the way it is). Past 1.6 the sky posterizes and the
# shadows block up; below 0.5 the picture is fog.
DEFAULT_CONTRAST = 1.0
CONTRAST_LIMITS = (0.5, 1.6)


# --- validation, the same checks as uniforms.js ------------------------------

def _unit_interval(name: str, value: float) -> float:
    if not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{name} must be in [0, 1]; got {value}.")
    return float(value)


def direction_from_azimuth_elevation(azimuth_deg: float,
                                     elevation_deg: float) -> np.ndarray:
    """Meteorological bearing + elevation to a unit vector (east, north, up).

    camera.py has a function of the same name that computes the same vector
    with numpy's cos and sin. This one uses math's, which is what
    tests/app/test_uniform_parity.py holds byte for byte against the browser's
    Math.cos and Math.sin. The two agree to the bit where numpy calls the C
    library, but numpy may use its own vectorized cos and sin on other
    machines, so the uniform block keeps its own.
    """
    az_internal = (90.0 - (azimuth_deg % 360.0)) % 360.0
    el = elevation_deg * DEG
    a = az_internal * DEG
    d = np.array([math.cos(el) * math.cos(a),
                  math.cos(el) * math.sin(a),
                  math.sin(el)], dtype=np.float64)
    return d / np.linalg.norm(d)


def camera_basis(azimuth_deg: float,
                 elevation_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward/right/up for a met azimuth and elevation.

    `right` is the closed form rather than cross(forward, up): the cross
    product degenerates within a couple of degrees of straight up or down and
    snaps the horizon over. Two different angles appear here on purpose —
    `forward` uses the internal 90-az convention, `right` the raw azimuth.
    """
    forward = direction_from_azimuth_elevation(azimuth_deg, elevation_deg)
    a = azimuth_deg * DEG
    right = np.array([math.cos(a), -math.sin(a), 0.0], dtype=np.float64)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return forward, right, up


class _Unstated:
    """SceneState.clock_period_s before its caller has said what the
    surface's clock is — distinct from None, which says it has none."""

    def __repr__(self):
        return "UNSTATED"


UNSTATED = _Unstated()

# --- the uniform block -----------------------------------------------------

@dataclass
class SceneState:
    """Everything about the field, independent of where the camera is.

    `surface` is what the world stands on: "ocean" or "city". The city adds
    no uniform rows. The block is the same over either surface; the
    city REINTERPRETS a few rows, and the fields keep their ocean names
    because the slots are the ocean's. Under "city":

      * `ocean_z` is the ground plane; `ocean_reflectance` is unused and packs
        as zeros.
      * `ocean_fif_dx` is the city cell size in metres and `ocean_tile_extent`
        the tile's extent in metres, both from the tile's meta.json
        ("cell_m" / "tile_extent_m"); `ocean_max_lod` is its top mip.
      * `ocean_enabled` still means "draw the surface", and must be True — a
        city with the surface off is an empty ground plane, so pack_uniforms
        raises rather than render it.
    """
    bmin: Sequence[float]
    bmax: Sequence[float]
    periodic: bool = True
    ocean_z: float = 0.0
    ocean_reflectance: Sequence[float] = DEFAULT_OCEAN_REFLECTANCE
    ocean_fif_dx: float = 0.1
    ocean_tile_extent: float = 102.4
    ocean_enabled: bool = True
    ocean_max_lod: int = 10
    nested: bool = False
    nest_bmin: Optional[Sequence[float]] = None
    nest_bmax: Optional[Sequence[float]] = None
    surface: str = "ocean"
    # Where the city tile sits in world space (m, a whole number of blocks):
    # the surface offset of a city scene that states none. The default puts
    # the tile's tallest district under the
    # central cameras of the TWP-ICE test field, where
    # tools/night_city_harness.py flies.
    city_tile_offset_m: Sequence[float] = (75330.0, -17010.0)
    # u.surface_offset: where the surface tile sits in the world this render
    # draws.
    # The shader takes the city frame and the water uv as world minus this,
    # folded into [0, period). None means the scene's static offset:
    # city_tile_offset_m over the city, and the origin over the sea, which
    # folds to exactly 0.0 so the shader subtracts a zero. A flight in the
    # browser moves the offset each time its camera folds; witness's
    # --surface-origin puts a flight's value here so a still reproduces it.
    surface_offset_m: Optional[Sequence[float]] = None
    # The period the surface offset folds at (surfaces.surface_period_m).
    # None is the
    # tile extent.
    surface_period_m: Optional[float] = None
    # The surface's clock (surfaces.surface_clock_period_s). A period:
    # u.scene_clock is the scene clock modulo it, so float32 keeps the
    # clock's resolution however long the scene has run (the city). None:
    # nothing on the surface moves, and u.scene_clock is 0 at any scene time
    # (the ocean).
    # UNSTATED until a caller says which, and a scene_time other than 0 with
    # it unstated raises. uniforms.js has the same three cases (undefined /
    # null / number).
    clock_period_s: object = UNSTATED


@dataclass
class ViewState:
    """Everything about this particular frame."""
    camera_position: Sequence[float]        # absolute metres
    azimuth: float
    elevation: float
    fov: float                              # HORIZONTAL degrees
    output_size: Tuple[int, int]
    render_size: Tuple[int, int]
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH
    sun_elevation: float = DEFAULT_SUN_ELEVATION
    exposure: float = DEFAULT_EXPOSURE
    # The night's air: its extinction (m^-1), the same at every height. 0 by
    # day, whose air is the light's own.
    haze: float = 0.0
    # Over the city: the angle its detail is resolved at where a pixel's is
    # less.
    city_lod_degrees: float = STILL_CITY_LOD_DEGREES
    tone_map_gamma: float = DEFAULT_TONE_MAP_GAMMA
    tone_map_white_point: float = DEFAULT_TONE_MAP_WHITE_POINT
    contrast: float = DEFAULT_CONTRAST
    frame_index: int = 0
    subpixel: bool = False
    jitter_scale: float = 1.0
    # The scene clock (s): where the city's steam is in its motion.
    # The browser advances it while flying; a still states it (witness
    # --time) and a track carries it per sample.
    scene_time: float = 0.0
    # The city's roof clutter density (1 is the density the roofs
    # were tuned at, tiers.QUALITY_PRESETS' city_roof_density the tiers').
    # Packed over the city only.
    city_roof_density: float = 1.0
    # Over the city: march the clouds for one pixel in every `cloud_stride`
    # squared and draw the picture from that layer (city/cloudlayer.wgsl), as
    # the app flies. 1, a still's: for every pixel.
    cloud_stride: int = 1
    # The ice-detection view (shader/ice.wgsl).
    ice_mode: bool = False


def pack_uniforms(state: SceneState, view: ViewState, *,
                  field, tone_mapped: bool = True) -> np.ndarray:
    """The uniform block, row for row with web/soar/uniforms.js and with the
    Uniforms struct in shader/uniforms.wgsl, which says what each slot is.

    `field` is the outer field's size in voxels (nx, ny, nz):
    fieldbricks.FieldStore's shape, from the host that holds the field's
    textures.

    `tone_mapped` is whether the picture is tone mapped or linear radiance:
    what the drawing module's TONE_MAP is compiled as.

    Returns (16, 4) float32. Every unwritten slot stays zero, which is what
    the absent nest rows require. Over the city the surface rows describe the
    city tile and not the sea, and the sun row is the moon (SceneState).
    """
    _unit_interval("jitter_scale", view.jitter_scale)
    if not (math.isfinite(view.haze) and view.haze >= 0.0):
        raise ValueError(f"haze is an extinction (m^-1), 0 or more; got "
                         f"{view.haze}.")
    if not 0.0 <= float(view.city_lod_degrees) < 45.0:
        raise ValueError(f"city_lod_degrees must be in [0, 45); got "
                         f"{view.city_lod_degrees}.")
    lo, hi = TONE_MAP_GAMMA_LIMITS
    if not (lo <= view.tone_map_gamma <= hi):
        raise ValueError(f"tone_map_gamma must be in [{lo}, {hi}]; got "
                         f"{view.tone_map_gamma}.")
    lo, hi = TONE_MAP_WHITE_POINT_LIMITS
    if not (lo <= view.tone_map_white_point <= hi):
        raise ValueError(f"tone_map_white_point must be in [{lo}, {hi}]; got "
                         f"{view.tone_map_white_point}.")
    lo, hi = CONTRAST_LIMITS
    if not (lo <= view.contrast <= hi):
        raise ValueError(f"contrast must be in [{lo}, {hi}]; got "
                         f"{view.contrast}.")
    # An error, not a clamp: in a tiled domain the way to the sun leaves only
    # through the box's top, so a sun at or below the horizon has no way out
    # and the picture is wrong in a way that still looks plausible.
    if state.periodic and view.sun_elevation <= 0.0:
        raise ValueError(
            "A periodic domain needs the sun above the horizon; got "
            f"sun_elevation={view.sun_elevation}. The way to the sun leaves "
            "through the domain's top.")
    # The surface flag is what draws the city; with it off the scene is a
    # night sky over an empty ground plane, which looks like a renderer bug.
    check_surface(state.surface)
    city = state.surface == "city"
    if city and not state.ocean_enabled:
        raise ValueError(
            "city mode needs the surface enabled: ocean_enabled is the "
            "surface flag under CITY and it is False, which would "
            "render an empty ground plane.")

    forward, right, up = camera_basis(view.azimuth, view.elevation)
    # Over the city this is the MOON: the same fields, packing and row.
    sun = direction_from_azimuth_elevation(view.sun_azimuth, view.sun_elevation)
    out_w, out_h = view.output_size
    w, h = view.render_size

    u = np.zeros((UNIFORM_ROWS, 4), dtype=np.float32)
    u[0] = (*view.camera_position, math.tan(view.fov * DEG * 0.5))
    u[1] = (*forward, out_w / out_h)
    u[2] = (*right, view.exposure)
    u[3] = (*up, view.haze)
    u[4] = (*sun, float(view.frame_index))
    u[5] = (*state.bmin, 1.0 if state.periodic else 0.0)
    u[6] = (*state.bmax, 1.0 if tone_mapped else 0.0)
    if state.nested:
        u[7, :3] = state.nest_bmin
        u[8, :3] = state.nest_bmax
    # The surface: the water's reflectance (none over the city) and its z.
    if city:
        u[9] = (0.0, 0.0, 0.0, state.ocean_z)
    else:
        u[9] = (*state.ocean_reflectance, state.ocean_z)
    # Cell size, tile extent, surface flag and top mip of whichever tile is
    # bound.
    u[10] = (state.ocean_fif_dx, state.ocean_tile_extent,
             1.0 if state.ocean_enabled else 0.0, float(state.ocean_max_lod))
    # The surface offset folded into [0, surface period) (see
    # SceneState.surface_offset_m, and surface_offset in shader/uniforms.wgsl)
    # and the scene clock. The fold is written exactly as the browser's
    # (uniforms.js foldTile): one fmod, then a conditional add.
    tile = (state.surface_period_m if state.surface_period_m is not None
            else state.ocean_tile_extent)
    if not math.isfinite(view.scene_time):
        raise ValueError(f"scene_time must be finite; got {view.scene_time}.")

    def _fold_tile(v: float) -> float:
        r = math.fmod(float(v), tile)
        return r + tile if r < 0 else r

    base = (state.surface_offset_m if state.surface_offset_m is not None
            else (state.city_tile_offset_m if city else (0.0, 0.0)))
    # The clock is packed only for a surface with a period (the city's
    # steam), wrapped the way uniforms.js wraps it: in float64, before the
    # narrowing to float32. A surface with no clock packs 0 whatever the
    # scene time, so the browser's accumulation never restarts for it.
    clock = 0.0
    period = state.clock_period_s
    if view.scene_time != 0.0:
        if period is UNSTATED:
            raise ValueError(
                "a running clock needs the surface's clock_period_s — its "
                "meta.json's, via surface_clock_period_s(): a period, or None "
                "for a surface with no clock.")
        if period is not None:
            if not period > 0:
                raise ValueError(
                    f"clock_period_s must be positive or None; got {period!r}.")
            clock = math.fmod(float(view.scene_time), period)
            if clock < 0:
                clock += period
    u[11] = (_fold_tile(base[0]), _fold_tile(base[1]), clock, 0.0)
    u[12] = (w, h, 1.0 if view.subpixel else 0.0, view.jitter_scale)
    u[13] = (view.tone_map_white_point, view.tone_map_gamma, view.contrast,
             1.0 if view.ice_mode else 0.0)
    # x: the surfaces' filter footprint in march pixels, which is one for this
    # host: it accumulates on the grid it marches. The rest is the city's.
    u[14, 0] = 1.0
    stride = 0
    if city:
        lo, hi = CITY_ROOF_DENSITY_RANGE
        if not lo <= view.city_roof_density <= hi:
            raise ValueError(
                f"city_roof_density must be in [{lo}, {hi}] (the far "
                f"mean's measured range); got {view.city_roof_density}.")
        stride = view.cloud_stride
        if not (stride >= 1 and stride == int(stride)):
            raise ValueError(f"cloud_stride is a whole number of pixels, 1 or "
                             f"more; got {stride}.")
        u[14, 1:3] = (math.tan(view.city_lod_degrees * DEG),
                      view.city_roof_density)
    field = tuple(float(v) for v in field)
    if len(field) != 3 or not all(v >= 1 and v == int(v) for v in field):
        raise ValueError("`field` is the field's size in voxels (nx, ny, "
                         f"nz); got {field}")
    u[15] = (*field, stride)
    return u


# --- coordinates -----------------------------------------------------------

def camera_world_origin(rel, bmin, bmax) -> np.ndarray:
    """Relative camera position to absolute metres.

    x and y span the AABB over [-1, 1]; z does NOT — it is anchored to the
    physical surface, so rel_z = -1 is sea level rather than the box floor.
    A domain that starts above the ground therefore keeps its real altitude;
    treating z like x and y would put the camera underground.
    """
    bmin = np.asarray(bmin, np.float64)
    bmax = np.asarray(bmax, np.float64)
    return np.array([
        bmin[0] + (rel[0] + 1.0) * 0.5 * (bmax[0] - bmin[0]),
        bmin[1] + (rel[1] + 1.0) * 0.5 * (bmax[1] - bmin[1]),
        (rel[2] + 1.0) * 0.5 * bmax[2],
    ], dtype=np.float64)
