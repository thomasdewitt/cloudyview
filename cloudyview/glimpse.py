#!/usr/bin/env python
"""glimpse: a still image of a cloud field, ray-marched on the GPU in a
second or two, with nothing to bake first.

Library:
    import cloudyview as cv
    image = cv.glimpse(cv.load("cloud.nc"), cv.Camera(azimuth=30))

Command line:
    glimpse cloud.nc [--quality high] [--size W H] ...

By day, over the sea, glimpse is witness with a quicker light: the light in
the cloud and the air is made without photons, by diffusion and a gather
(soar/quicklight.py), and witness's own march draws the picture from it
(soar/lightmarch.py). So glimpse's sky, haze and sea are witness's, and its
clouds are witness's to within the quick light's error.

Two scenes that light is not made for keep a march of their own
(soar/renderer.py), whose lighting is tuned by eye: the night city, and a
field with a finer one nested in it. by_day() is the rule.

The browser app runs the same shader files, so a glimpse image is the
picture soar shows. Rendering needs a GPU; there is no CPU path. glimpse was
called witness until the light-baked renderer (witness.py) took that name.

The layers, from the top:
    cli()            parses the command line
    main()           loads the field, calls glimpse(), saves the PNG
    glimpse()        a CloudField and a Camera -> an image
    render_day()     by day: a field on the GPU and a view -> radiance
    render_nested()  the rest: extinction levels and a camera -> an image

Coordinates are meteorological: +x east, +y north, +z up.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Optional, Sequence, Tuple

import numpy as np

from . import levels as heights
from . import optical_depth, scattering
from .atmosphere import DEFAULT_HAZE
from .camera import Camera
from .cli import (
    DATA_SELECTION_HELP,
    LOAD_KEYWORDS,
    OUTPUT_HELP,
    add_dataset_selection_arguments,
    add_ice_arguments,
    CloudyViewHelpFormatter,
    dataset_selection_kwargs,
)
from .field import CloudField, load as _load_field
from .radiance import SUN_IRRADIANCE
from .soar.look import AERIAL_SCALE_HEIGHT_M, haze_of_dry
from .soar.look import DEFAULT_HAZE as DEFAULT_HAZE_SETTING
from .soar.renderer import STILL_ACCUMULATE_FRAMES, SoarRenderer, step_voxel
from .soar.surfaces import (
    SURFACE_DIRS,
    SURFACES,
    check_surface,
    surface_cell_m,
    surface_clock_period_s,
    surface_period_m,
)
from .soar.tiers import (
    QUALITY_PRESETS,
    grid_divisor,
)
from .soar.uniforms import (
    APP_LIGHT_MARCH_LOD_DEGREES,
    APP_VIEW_STEP_LOD_DEGREES,
    DEFAULT_CONTRAST,
    DEFAULT_EXPOSURE,
    DEFAULT_HAZE_HEIGHT_DEPENDENT,
    DEFAULT_LOD_STRENGTH,
    DEFAULT_OCEAN_REFLECTANCE,
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    DEFAULT_TONE_MAP_GAMMA,
    DEFAULT_TONE_MAP_WHITE_POINT,
    STEP_VOXEL_FACTOR,
    SceneState,
    ViewState,
    camera_world_origin,
)

__all__ = ["glimpse", "by_day", "render_day", "render_nested", "tone_map",
           "NestedLevel",
           "crop_empty_z", "main", "cli"]

# The image size when none is given, in pixels (width, height).
DEFAULT_SIZE = (600, 400)

# Effective radii the extinction conversion assumes. web/soar/constants.js has
# the same numbers, so the browser derives the same extinction from a file.
RE_LIQUID_UM = 10.0
RE_ICE_UM = 30.0
# Ice below this (g/kg) everywhere in a field is dropped before rendering.
ICE_NEGLIGIBLE_G_KG = 1e-6
# A factor on the extinction of every field rendered.
EXTINCTION_MULTIPLIER = 1.0


@dataclass
class NestedLevel:
    """One refinement level: extinction field plus its absolute-meter AABB.

    sigma is m^-1. bmin/bmax are absolute world meters.
    """
    # (nx, ny, nz) m^-1, in the extinction's own dtype: float32 for a
    # float32 field (the loaders'), float64 for a float64 one.
    sigma: np.ndarray
    bmin: np.ndarray         # (3,) float64: (x_min, y_min, z_min) meters
    bmax: np.ndarray         # (3,) float64: (x_max, y_max, z_max) meters
    name: str = ""
    # The heights of its levels (m), ascending, the box's z faces half a
    # layer beyond the outermost (cloudyview/levels.py). None: even levels
    # filling the box.
    z: Optional[np.ndarray] = None

    @property
    def uneven(self) -> bool:
        """Whether its levels need the shader's height table."""
        return heights.uneven(self.z)

    @property
    def dx(self) -> Tuple[float, float, float]:
        nx, ny, nz = self.sigma.shape
        return (
            (self.bmax[0] - self.bmin[0]) / nx,
            (self.bmax[1] - self.bmin[1]) / ny,
            (self.bmax[2] - self.bmin[2]) / nz,
        )


def tone_map(image, exposure=4.0, gamma=1.4):
    """Reinhard plus gamma, for linear radiance (return_linear=True).

    This is behold's encode. It is not the shader's tone map, which has a
    white point and a contrast term; and an image rendered without
    return_linear is already tone-mapped, so do not run this over it.
    """
    exposed = image * exposure
    tone_mapped = exposed / (1.0 + exposed)
    return np.power(np.clip(tone_mapped, 0, 1), 1.0 / gamma)


# One field is usually rendered many times (a demo bake moves a camera
# through hundreds of positions in one volume). Creating a device and
# uploading a several-hundred-megabyte texture per call would cost more than
# the rendering, so the last renderer is kept and reused while the field has
# not changed.
_session = None
_session_key = None
# The arrays the key identifies by id(), held so they stay alive: an id is
# unique only while its object lives, and a new field that reused a freed id
# would be served the previous field's texture.
_session_arrays = None


def _volume_aabb(field: CloudField):
    """Absolute-meter AABB with half-cell padding.

    tools/export_web_assets.py has the same rule for the browser's demos;
    the two must agree, or a baked demo sits in a different place from the
    same file opened directly.
    """
    x = np.asarray(field.x, dtype=np.float64)
    y = np.asarray(field.y, dtype=np.float64)
    z = np.asarray(field.z, dtype=np.float64)
    dx_half = 0.5 * abs(x[1] - x[0])
    dy_half = 0.5 * abs(y[1] - y[0])
    dz_lo_half = 0.5 * abs(z[1] - z[0])
    dz_hi_half = 0.5 * abs(z[-1] - z[-2])
    bmin = np.array([x.min() - dx_half, y.min() - dy_half, z.min() - dz_lo_half])
    bmax = np.array([x.max() + dx_half, y.max() + dy_half, z.max() + dz_hi_half])
    return bmin, bmax


# A value stores as a nonzero fp16 exactly when it exceeds half the smallest
# positive subnormal: round-to-nearest-even sends 2**-25 itself to zero.
# Extinction is non-negative, so this one comparison is the whole test.
_FP16_NONZERO_FLOOR = 2.0 ** -25


def crop_empty_z(sigma: np.ndarray, z: np.ndarray):
    """Trim z planes that hold no cloud, returning (sigma, z, (lo, hi)).

    Cloud fields are mostly empty sky, and the emptiness is overwhelmingly
    vertical: measured across the demo set, 8% of the z extent is vacuum on a
    STEAM parent, 19% on TWP-ICE LPT, 35% on the FIF cascade, 40% on CM1, and
    75% on DYCOMS, whose deck occupies 137 of 531 levels. Sizing the volume to
    the file's z extent pays for all of it twice — in memory, and in a march
    that crosses the vacuum sample by sample because nothing tells it there is
    nothing there.

    Emptiness is judged on the value AS STORED, not on sigma as computed. The
    texture is r16float here and in the browser, so a sigma below the smallest
    fp16 subnormal is zero to the renderer, and defining the crop that way
    lets the browser (web/soar/zcrop.js) reach the same band from the same
    file.

    Cropping moves bmin.z/bmax.z onto the cloud. Cameras are placed relative
    to the domain box, so this is a different scene from the uncropped one;
    it is the scene the browser shows.
    """
    if sigma.ndim != 3:
        raise ValueError(f"crop_empty_z needs a 3D field; got {sigma.shape}.")
    z = np.asarray(z, dtype=np.float64)
    if sigma.shape[2] != z.size:
        raise ValueError(
            f"field has {sigma.shape[2]} z planes but {z.size} z coordinates.")

    # Per-plane max rather than a float16 copy of the whole field: same answer,
    # and it does not need a second array the size of the first.
    occupied = np.nanmax(sigma, axis=(0, 1)) > _FP16_NONZERO_FLOOR
    if not occupied.any():
        raise ValueError(
            "Every z plane of this field stores as zero in fp16, so it would "
            "render as empty sky and there is no occupied band to crop to. "
            "Check the units — this is what a field read as kg/kg when it is "
            "really g/kg looks like.")

    lo = int(np.argmax(occupied))
    hi = int(len(occupied) - 1 - np.argmax(occupied[::-1]))
    # The AABB needs two z coordinates to size its outer half-cells, and a
    # one-plane field is not something the march can do anything with anyway.
    # Widen upward when possible, else downward — the sole occupied plane
    # can be the topmost one. (Mirrored in web/soar/zcrop.js.)
    if hi == lo:
        if lo + 1 < len(occupied):
            hi = lo + 1
        else:
            lo = max(0, lo - 1)
    return sigma[:, :, lo:hi + 1], z[lo:hi + 1], (lo, hi)


def _renderer_for(levels: Sequence[NestedLevel], *, periodic: bool,
                  tone_mapped: bool, surface: str) -> SoarRenderer:
    """Get or build a session for these levels."""
    global _session, _session_key, _session_arrays
    nested = len(levels) > 1
    uneven = any(l.uneven for l in levels)
    key = (tuple((id(l.sigma), l.sigma.shape, float(l.bmin[0]), float(l.bmax[0]))
                 for l in levels), periodic, nested, uneven, tone_mapped,
           surface)
    if _session is not None and _session_key == key:
        return _session
    renderer = SoarRenderer(periodic=periodic, nested=nested,
                            tone_map=tone_mapped, surface=surface,
                            uneven_levels=uneven)
    renderer.upload_volume(levels[-1].sigma)
    if nested:
        renderer.upload_nest(levels[0].sigma)
    _session, _session_key = renderer, key
    _session_arrays = tuple(l.sigma for l in levels)
    return renderer


def by_day(surface: str, nested: bool) -> bool:
    """Whether a scene is drawn by witness's march in the quick light, or by
    glimpse's own march: the night city's lamps and moon, and a field nested
    in another, are only in the second."""
    return check_surface(surface) == "ocean" and not nested


# The tier a picture by day is made at when none is asked for.
DEFAULT_DAY_QUALITY = "high"


# The crystals of a picture by day when none are asked for.
DEFAULT_ICE = (scattering.DEFAULT_HABIT, scattering.DEFAULT_ROUGHNESS)


def render_day(held, view: ViewState, *, haze: float = DEFAULT_HAZE,
               ice: Optional[Tuple[str, str]] = DEFAULT_ICE,
               quality: str = DEFAULT_DAY_QUALITY, rays: Optional[int] = None,
               surface_origin: Optional[Sequence[float]] = None,
               seed: int = 0) -> np.ndarray:
    """What `view` sees of a field on the GPU (held.Held) by day over the
    sea: (height, width, 3) linear radiance, 1 being a white surface's that
    faces the sun above the air (image.relative_radiance).

    The light is made when the view's sun, `haze` (the dry haze's extinction
    at the ground, m^-1) or `ice` (the crystals' habit and roughness,
    scattering.HABITS and ROUGHNESS) is not the last picture's, which takes
    under a second on a good card, and is kept for the next. `quality` names
    the tier whose march draws the picture (soar/tiers.py), `rays` the rays a
    pixel in place of the tier's, taken to the nearest square number, and
    `surface_origin` is SceneState.surface_offset_m. Another `seed` is
    another sample of the rays.
    """
    march = dict(QUALITY_PRESETS[quality]["march"])
    if rays is None:
        rays = march["rays"]
    if rays < 1:
        raise ValueError(f"a pixel needs at least one ray; got {rays}")
    lit = held.quick_march(
        sun_azimuth=view.sun_azimuth, sun_elevation=view.sun_elevation,
        haze=haze, ice=ice,
        tau_divisor=grid_divisor(march["grid"], int(np.prod(held.shape))))
    result = lit.render(
        view, sub=max(1, round(rays ** 0.5)), wind_speed=lit.light.wind_speed,
        step_voxels=march["step_voxels"], near_voxels=march["near_voxels"],
        on_step_voxels=march["on_step_voxels"], close_at=march["close_at"],
        surface_offset=surface_origin, seed=seed)
    return result.radiance * (np.pi / np.asarray(SUN_IRRADIANCE, np.float32))


def render_nested(
    levels: Sequence[NestedLevel],
    camera_position,
    *,
    azimuth: float,
    elevation: float,
    sun_azimuth: float,
    sun_elevation: float,
    image_size=DEFAULT_SIZE,
    fov_degrees: float = Camera.fov,
    exposure: float = DEFAULT_EXPOSURE,
    tone_map_gamma: float = DEFAULT_TONE_MAP_GAMMA,
    tone_map_white_point: float = DEFAULT_TONE_MAP_WHITE_POINT,
    contrast: float = DEFAULT_CONTRAST,
    haze: float = DEFAULT_HAZE_SETTING,
    haze_height_dependent: bool = DEFAULT_HAZE_HEIGHT_DEPENDENT,
    periodic: bool = False,
    accumulate: int = STILL_ACCUMULATE_FRAMES,
    step_voxel_factor: float = STEP_VOXEL_FACTOR,
    lod: float = DEFAULT_LOD_STRENGTH,
    quality: Optional[str] = None,
    surface_origin: Optional[Sequence[float]] = None,
    surface: str = "ocean",
    city_offset: Optional[Sequence[float]] = None,
    city_roof_density: Optional[float] = None,
    scene_time: float = 0.0,
    return_linear: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Render one or two extinction levels, finest first, from a camera
    position in absolute metres, by glimpse's own march (by_day() says what
    that is for; it draws any scene).

    This is the entry below glimpse(): the caller has already turned its
    fields into NestedLevels and placed the camera. The keywords are
    glimpse()'s, where they are described, but `haze`, which is this march's
    own setting (soar/look.py; haze_of_dry() finds it for glimpse()'s);
    `image_size` and `fov_degrees`
    are its `size` and its camera's `fov`, and `step_voxel_factor` is the
    march step in units of the smallest voxel when no `quality` sets it.

    `city_roof_density` is the one keyword glimpse() does not have: the
    city's roof clutter, which otherwise comes from `quality`'s tier, or is
    1 (the density the roofs were tuned at) with no tier. It is for a still
    that wants a tier's roofs at its own number of passes, which `quality`
    cannot give because the tier sets the passes too. Giving both is refused.

    The shader carries one optional nest (`NESTED` is a compile-time switch,
    and core WebGPU cannot index textures dynamically), so more than two
    levels raises.
    """
    check_surface(surface)
    # Which district stands under the field is the tile's world offset, and
    # there is no neutral value to default to: soar's cyberpunk mode and
    # tools/night_city_harness.py each use a different one. So a city must
    # say which, and an ocean render refuses an offset it would ignore.
    if surface == "city":
        if city_offset is None:
            raise ValueError(
                "surface='city' needs city_offset, the city tile's world "
                "offset in metres (x y): it picks the district under the "
                "field. Soar's cyberpunk mode flies (8100, -44190); a soar "
                "reproduction command always writes the one it flew.")
        city_offset = [float(v) for v in city_offset]
        if len(city_offset) != 2:
            raise ValueError(
                f"city_offset needs exactly two values (x y metres); got "
                f"{city_offset!r}.")
    elif city_offset is not None:
        raise ValueError(
            f"city_offset places the night city's tile, but surface is "
            f"'{surface}'; pass surface='city' or drop the offset.")
    if city_roof_density is not None:
        if surface != "city":
            raise ValueError(
                f"city_roof_density is the night city's roof clutter, but "
                f"surface is '{surface}'; pass surface='city' or drop it.")
        if quality is not None:
            raise ValueError(
                f"quality='{quality}' sets the roof density from its tier; "
                "give city_roof_density or quality, not both.")
    if scene_time != 0.0:
        # Only a surface with a clock reads it (its meta.json clock_period_s:
        # the city's steam). Over one without, --time would silently do
        # nothing, so it is an error.
        tile_meta = json.loads((SURFACE_DIRS[check_surface(surface)]
                                / "meta.json").read_text())
        if surface_clock_period_s(surface, tile_meta) is None:
            raise ValueError(
                f"the {surface} has no clock — nothing on it moves (its "
                f"meta.json clock_period_s is null); drop --time.")
    levels = list(levels)
    if not levels:
        raise ValueError("render_nested needs at least one level.")
    if len(levels) > 2:
        raise ValueError(
            f"render_nested got {len(levels)} levels; the shader supports at "
            "most two (one outer field plus one nest). NESTED is a "
            "compile-time constant because core WebGPU has no dynamic "
            "texture indexing, so extra levels cannot be bound.")

    outer = levels[-1]
    renderer = _renderer_for(levels, periodic=periodic,
                             tone_mapped=not return_linear, surface=surface)
    uneven = any(l.uneven for l in levels)
    min_voxel = step_voxel(np.subtract(outer.bmax, outer.bmin),
                           outer.sigma.shape, uneven)
    # A quality tier sets the step factors, the lighting method and the
    # number of passes together, all from the one preset, so the render is
    # the in-app capture at that tier.
    tier = None
    if quality is not None:
        if quality not in QUALITY_PRESETS:
            raise ValueError(
                f"unknown quality tier '{quality}'; expected one of "
                f"{sorted(QUALITY_PRESETS)}.")
        tier = QUALITY_PRESETS[quality]
        accumulate = tier["accumulate"]
    view_factor = tier["step_factor"] if tier else step_voxel_factor
    light_factor = tier["light_step_factor"] if tier else step_voxel_factor
    # surface_origin is SceneState.surface_offset_m, which says what it is.
    state_kwargs = {}
    if surface_origin is not None:
        origin = [float(v) for v in surface_origin]
        if len(origin) != 2:
            raise ValueError(
                f"surface_origin needs exactly two values (x y metres); "
                f"got {surface_origin!r}.")
        state_kwargs["surface_offset_m"] = tuple(origin)
    if surface == "city":
        state_kwargs["city_tile_offset_m"] = tuple(city_offset)
    # The tile's cell size, extent and top mip describe whichever tile the
    # renderer bound, so they come from that tile's own meta.json.
    meta = renderer.surface_meta
    state = SceneState(
        bmin=[float(v) for v in outer.bmin], bmax=[float(v) for v in outer.bmax],
        dt_view=min_voxel * view_factor, dt_light=min_voxel * light_factor,
        periodic=periodic,
        ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE,
        ocean_fif_dx=surface_cell_m(surface, meta),
        ocean_tile_extent=float(meta["tile_extent_m"]),
        ocean_max_lod=int(meta["mips"]) - 1,
        surface_period_m=surface_period_m(surface, meta),
        clock_period_s=surface_clock_period_s(surface, meta),
        nested=len(levels) > 1,
        z_levels=None if outer.z is None else [float(v) for v in outer.z],
        surface=surface,
        **state_kwargs,
    )
    dt = min_voxel * view_factor
    if len(levels) > 1:
        fine = levels[0]
        state.nest_bmin = [float(v) for v in fine.bmin]
        state.nest_bmax = [float(v) for v in fine.bmax]
        fine_voxel = step_voxel(np.subtract(fine.bmax, fine.bmin),
                                fine.sigma.shape, uneven)
        state.dt_view_nest = fine_voxel * view_factor
        state.dt_light_nest = fine_voxel * light_factor
        state.nest_z_levels = (None if fine.z is None
                               else [float(v) for v in fine.z])

    w, h = image_size
    view = ViewState(
        camera_position=[float(v) for v in camera_position],
        azimuth=azimuth, elevation=elevation, fov=fov_degrees,
        output_size=(w, h), render_size=(w, h),
        sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
        exposure=exposure, tone_map_gamma=tone_map_gamma,
        tone_map_white_point=tone_map_white_point, contrast=contrast,
        haze=haze, haze_height_dependent=haze_height_dependent,
        # `lod` scales the app's two angles, so it is the same number as the
        # browser's slider.
        light_march_lod_degrees=APP_LIGHT_MARCH_LOD_DEGREES * lod,
        view_step_lod_degrees=APP_VIEW_STEP_LOD_DEGREES * lod,
        light_cache=bool(tier and tier["light_cache"]),
        ahead_march=bool(tier["ahead_march"]) if tier else True,
        fine_gradient=bool(tier["fine_gradient"]) if tier else True,
        scene_time=float(scene_time),
        # The roofs' clutter follows the tier, as in the browser; a render
        # with no tier gets the density it asked for, or the density the
        # roofs were tuned at.
        city_roof_density=(tier["city_roof_density"] if tier
                           else city_roof_density if city_roof_density
                           is not None else 1.0),
    )
    if verbose:
        print(f"  Rendering {w}x{h}, {accumulate} accumulated passes, "
              f"{len(levels)} level(s), dt={dt:.1f} m"
              f"{', periodic' if periodic else ''}")
    t0 = time.perf_counter()
    image = renderer.render(state, view, frames=accumulate)
    if verbose:
        print(f"  Rendered in {time.perf_counter() - t0:.2f}s")
    return image


# The extinction is built in x-slabs of about this many voxels, so the
# temporaries the optics make (condensate times air density, each phase's
# term, their sum) are a slab's and not a field's.
_SLAB_VOXELS = 1 << 24


def _x_slabs(shape):
    """Slices along x covering a field of `shape`, each ~_SLAB_VOXELS."""
    step = max(1, _SLAB_VOXELS // max(1, int(np.prod(shape[1:]))))
    return [slice(i, min(i + step, shape[0])) for i in range(0, shape[0], step)]


def _field_level(field: CloudField, name: str, verbose: bool = False) -> NestedLevel:
    """Turn a loaded CloudField into a renderable NestedLevel.

    Converts condensate to extinction (dropping ice when it is negligible),
    applies EXTINCTION_MULTIPLIER, crops the empty sky above and below the
    cloud, and derives the absolute-meter AABB.

    Memory: the result is one array of the occupied z band, in the
    extinction's own dtype, and nothing field-sized is made on the way to it.
    The extinction is elementwise in x, so it is computed slab by slab
    (_x_slabs) twice: once for each plane's peak, which is all crop_empty_z
    judges the band on, and once into the band itself. Building the whole
    field's extinction first keeps five field-sized arrays alive at the
    liquid + ice sum: on a 2048 x 2048 x 495 field with liquid and ice that
    is about 58 GB over the 16.6 GB field.
    """
    multiplier = EXTINCTION_MULTIPLIER

    iwc = field.iwc
    if iwc is not None and float(np.max(iwc)) < ICE_NEGLIGIBLE_G_KG:
        if verbose:
            print("  Ice water content is negligible; rendering liquid only.")
        iwc = None
    lwc = field.lwc
    # As given: the air density is computed in z's own dtype, and an upcast
    # here would move it by an ulp.
    z = np.asarray(field.z)

    def extinction(xs, zs=slice(None)):
        sigma = optical_depth.compute_extinction_field(
            lwc[xs, :, zs], z[zs], re=RE_LIQUID_UM,
            iwc=None if iwc is None else iwc[xs, :, zs], re_ice=RE_ICE_UM)
        sigma *= multiplier
        return sigma

    slabs = _x_slabs(lwc.shape)
    peaks = np.full(z.size, -np.inf)
    for xs in slabs:
        with warnings.catch_warnings():
            # An all-NaN plane in one slab is no plane's whole answer; fmax
            # skips its NaN as nanmax over the field would.
            warnings.simplefilter("ignore", RuntimeWarning)
            peaks = np.fmax(peaks, np.nanmax(extinction(xs), axis=(0, 1)))
    # Trim the empty sky above and below the cloud, and move the box with it.
    # Only z: x and y are not cropped, here or in the browser. The rule is
    # crop_empty_z's, applied to the planes' peaks (as coarsen.occupied_band).
    _, z_crop, (lo, hi) = crop_empty_z(peaks.reshape(1, 1, -1), z)
    sigma = None
    for xs in slabs:
        part = extinction(xs, slice(lo, hi + 1))
        if sigma is None:
            sigma = np.empty(lwc.shape[:2] + (hi - lo + 1,), dtype=part.dtype)
        sigma[xs] = part

    bmin, bmax = _volume_aabb(field)
    if hi - lo + 1 < z.size:
        bmin[2] = z_crop.min() - 0.5 * abs(z_crop[1] - z_crop[0])
        bmax[2] = z_crop.max() + 0.5 * abs(z_crop[-1] - z_crop[-2])
        if verbose:
            source = z.size
            print(f"  Cropped to z planes {lo}-{hi} of {source} "
                  f"({100 * (1 - (hi - lo + 1) / source):.0f}% of the "
                  "vertical held no cloud).")
    # The levels stay at their own heights (cloudyview/levels.py).
    level_z = np.asarray(z_crop, np.float64)
    if verbose and heights.uneven(level_z):
        gaps = np.diff(level_z)
        print(f"  Uneven levels, {gaps.min():.0f} to {gaps.max():.0f} m "
              "apart: each is read at its own height.")
    return NestedLevel(sigma=sigma, bmin=bmin, bmax=bmax, name=name,
                       z=level_z)


def glimpse(
    field: CloudField,
    camera: Optional[Camera] = None,
    *,
    nest: Optional[CloudField] = None,
    size: Tuple[int, int] = DEFAULT_SIZE,
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH,
    sun_elevation: float = DEFAULT_SUN_ELEVATION,
    exposure: float = DEFAULT_EXPOSURE,
    tone_map_gamma: float = DEFAULT_TONE_MAP_GAMMA,
    tone_map_white_point: float = DEFAULT_TONE_MAP_WHITE_POINT,
    contrast: float = DEFAULT_CONTRAST,
    haze: float = DEFAULT_HAZE,
    haze_height_dependent: Optional[bool] = None,
    ice_habit: Optional[str] = None,
    ice_roughness: Optional[str] = None,
    periodic: bool = False,
    accumulate: Optional[int] = None,
    lod: Optional[float] = None,
    quality: Optional[str] = None,
    surface_origin: Optional[Sequence[float]] = None,
    surface: str = "ocean",
    city_offset: Optional[Sequence[float]] = None,
    scene_time: float = 0.0,
    return_linear: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """Render a cloud field as soar draws it without a bake.

    Parameters
    ----------
    field : CloudField
        Loaded cloud field (see :func:`cloudyview.load`).
    camera : Camera, optional
        Viewpoint; Camera() when omitted. Position is in relative
        coordinates, where z = -1 is the physical surface rather than the
        bottom of the data.
    nest : CloudField, optional
        A finer field to render inside `field`. It is tapered to zero at its
        edges, so it blends into the coarser field around it. The camera's
        relative coordinates still refer to `field`'s box. Such a scene is
        drawn by glimpse's own march (by_day()).
    size : (width, height)
        Image size in pixels.
    sun_azimuth, sun_elevation : float
        Sun direction in degrees: a meteorological bearing (0 north, 90
        east) and the angle above the horizon, over 0 by day.
    exposure : float
        Scales the radiance before the tone map.
    tone_map_gamma, tone_map_white_point, contrast : float
        The tone map: the display gamma, the exposed radiance that maps to
        white, and a contrast about mid-grey applied after the gamma.
    haze : float
        The haze of the air: the extinction of its dry haze at the ground
        (m^-1), as witness and behold take it, in air at a relative humidity
        of 0.8. 0 is clean air, which one sees about 340 km through; the
        default 1e-5 leaves 130 km, 2e-4 leaves 10.
    haze_height_dependent : bool, optional
        In glimpse's own march, let the haze thin with height instead of
        being uniform (the default). By day it always does, and this is
        refused.
    ice_habit, ice_roughness : str, optional
        The ice crystals: scattering.HABITS and scattering.ROUGHNESS, by
        default moderately rough aggregates of columns, which make a faint
        halo. glimpse's own march knows no crystals, and refuses them.
    periodic : bool
        Wrap the domain in x and y, as soar does for LES fields. Needs the
        sun above the horizon.
    accumulate : int, optional
        Rays averaged into each pixel; more is less noise. By day the
        nearest square number of them. A `quality` tier sets it instead.
    lod : float, optional
        Angular level of detail of glimpse's own march: multiplies the
        angles the far field's step grows at. Smaller is finer and slower,
        never coarser. By day a still has one step at every distance, and
        this is refused.
    quality : str, optional
        A soar quality tier (soar/tiers.py QUALITY_PRESETS): render as the
        app's capture at that tier, with its steps, lighting method and
        number of passes. By day "high" when neither this nor `accumulate`
        is given.
    surface_origin : (x, y), optional
        The surface offset of the flight being reproduced, in world metres
        (the shader derives the water pattern and the city's frame from
        world minus this, mod the surface period). Omitted
        means the scene's static offset, which is every fresh render; soar's
        reproduction commands write a flight's own offset here.
    surface : str
        What the world stands on: "ocean", soar's day ground, or "city", the
        night city of soar's cyberpunk mode, under which the sun angles are
        the moon's.
    city_offset : (x, y), optional
        The city tile's world offset in metres, which picks the district
        standing under the field. Required with surface="city" and refused
        otherwise; soar's cyberpunk mode flies (8100, -44190).
    scene_time : float
        The scene clock in seconds: where the city's
        steam is in its motion. Refused, unless 0, over a surface with no
        clock (the sea); soar's reproduction commands write the clock the
        still was taken at.
    return_linear : bool
        Leave the tone map out and return unbounded linear HDR radiance
        instead of an encoded image. This is what soar's auto-exposure
        meters. By day 1 is the radiance of a white surface facing the sun
        above the air (image.relative_radiance).
    verbose : bool
        Print diagnostics.

    Returns
    -------
    ndarray
        (height, width, 3) float64 in [0, 1], tone mapped; or unbounded
        linear radiance when ``return_linear`` is set.

    By day the field stays on the GPU with its last light for the next
    glimpse, witness or bake of it: see :func:`cloudyview.witness`, which
    says what that means for a field changed in place, and
    ``cloudyview.held.release``.
    """
    if camera is None:
        camera = Camera()
    if by_day(surface, nest is not None):
        refused = {"haze_height_dependent": haze_height_dependent, "lod": lod,
                   "city_offset": city_offset}
        given = [name for name, value in refused.items() if value is not None]
        if scene_time != 0.0:
            given.append("scene_time")
        if given:
            raise ValueError(
                f"{', '.join(given)}: only the march of the night city and "
                "of nested fields takes "
                f"{'this' if len(given) == 1 else 'these'}; a field by day "
                "over the sea is drawn by witness's march")
        return _glimpse_by_day(
            field, camera, size=size, sun_azimuth=sun_azimuth,
            sun_elevation=sun_elevation, exposure=exposure,
            tone_map_gamma=tone_map_gamma,
            tone_map_white_point=tone_map_white_point, contrast=contrast,
            haze=haze, ice=(ice_habit or DEFAULT_ICE[0],
                            ice_roughness or DEFAULT_ICE[1]),
            periodic=periodic, accumulate=accumulate,
            quality=quality, surface_origin=surface_origin,
            return_linear=return_linear, verbose=verbose)

    if ice_habit is not None or ice_roughness is not None:
        raise ValueError("ice_habit, ice_roughness: the march of the night "
                         "city and of nested fields knows no ice crystals")
    # Both levels are built by the same rule. Finest first.
    outer = _field_level(field, "single" if nest is None else "outer",
                         verbose=verbose)
    levels = [outer]
    if nest is not None:
        levels = [_field_level(nest, "nest", verbose=verbose), outer]
    # Relative camera coordinates resolve against the OUTER box, as they do
    # in the browser.
    position = camera_world_origin(camera.position, outer.bmin, outer.bmax)

    if verbose:
        bmin, bmax = outer.bmin, outer.bmax
        print(f"  Grid: {outer.sigma.shape}, domain "
              f"{(bmax[0]-bmin[0])/1e3:.1f} x {(bmax[1]-bmin[1])/1e3:.1f} x "
              f"{bmax[2]/1e3:.1f} km")
        if nest is not None:
            print(f"  Nest grid: {levels[0].sigma.shape}")
        print(f"  Camera at {np.round(position, 1)} m, azimuth "
              f"{camera.azimuth:.1f}, elevation {camera.elevation:.1f}, "
              f"fov {camera.fov:.1f} (horizontal)")
        print(f"  Sun: azimuth {sun_azimuth:.1f}, elevation {sun_elevation:.1f}")

    return render_nested(
        levels, position,
        azimuth=camera.azimuth, elevation=camera.elevation,
        fov_degrees=camera.fov, image_size=tuple(size),
        sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
        exposure=exposure, tone_map_gamma=tone_map_gamma,
        tone_map_white_point=tone_map_white_point, contrast=contrast,
        haze=haze_of_dry(haze),
        haze_height_dependent=(DEFAULT_HAZE_HEIGHT_DEPENDENT
                               if haze_height_dependent is None
                               else haze_height_dependent),
        lod=DEFAULT_LOD_STRENGTH if lod is None else lod,
        periodic=periodic,
        accumulate=(STILL_ACCUMULATE_FRAMES if accumulate is None
                    else accumulate),
        quality=quality,
        surface_origin=surface_origin, surface=surface,
        city_offset=city_offset, scene_time=scene_time,
        return_linear=return_linear, verbose=verbose)


def _glimpse_by_day(field, camera, *, size, sun_azimuth, sun_elevation,
                    exposure, tone_map_gamma, tone_map_white_point, contrast,
                    haze, ice, periodic, accumulate, quality, surface_origin,
                    return_linear, verbose) -> np.ndarray:
    """glimpse()'s work by day: the field on the GPU, its quick light, the
    march, the tone map."""
    # Here and not above: both read this module.
    from . import image, scene
    from .held import held_for

    if not sun_elevation > 0:
        raise ValueError(f"by day the sun is above the horizon; got "
                         f"sun_elevation={sun_elevation}")
    if quality is None:
        quality = DEFAULT_DAY_QUALITY
    elif quality not in QUALITY_PRESETS:
        raise ValueError(f"unknown quality tier '{quality}'; expected one of "
                         f"{sorted(QUALITY_PRESETS)}.")
    else:
        accumulate = None
    t0 = time.perf_counter()
    held = held_for(field, periodic, verbose)
    view = scene.view_of(camera, held.bmin, held.bmax, size, sun_azimuth,
                         sun_elevation)
    if verbose:
        side = np.subtract(held.bmax, held.bmin) / 1e3
        print(f"  Grid: {held.shape}, domain {side[0]:.1f} x {side[1]:.1f} x "
              f"{held.bmax[2] / 1e3:.1f} km")
        print(f"  Camera at {np.round(view.camera_position, 1)} m, azimuth "
              f"{camera.azimuth:.1f}, elevation {camera.elevation:.1f}, "
              f"fov {camera.fov:.1f} (horizontal)")
        print(f"  Sun: azimuth {sun_azimuth:.1f}, elevation "
              f"{sun_elevation:.1f}; haze {haze:g} /m")
    linear = render_day(held, view, haze=haze, ice=ice, quality=quality,
                        rays=accumulate, surface_origin=surface_origin)
    if verbose:
        print(f"  Lit and drawn in {time.perf_counter() - t0:.2f}s "
              f"({size[0]}x{size[1]}, {quality}"
              f"{', periodic' if periodic else ''})")
    if return_linear:
        return linear.astype(np.float64)
    return image.tone_map(linear, exposure, tone_map_gamma,
                          tone_map_white_point, contrast)


def main(filename: str, output: str = None, *, nest_group: str = None,
         custom_size: tuple = None, **options) -> None:
    """What the `glimpse` command does with its parsed arguments: load the
    field, render it, and save `glimpse_<input-stem>.png` where `output` says
    (image.picture_path).

    `options` are the other arguments, under the names the library uses:
    camera_position, camera_azimuth, camera_elevation and camera_fov for the
    Camera; load()'s keywords (cli.LOAD_KEYWORDS); and glimpse()'s keywords.
    One that is None was not given on the command line and is left out, so
    that the library's default applies.

    `nest_group` names a NetCDF group of the SAME file holding a finer field
    to render as the nest. The group flags (--group, --liquid-water-group and
    the others) describe the outer field only; the nest is read from
    `nest_group` with the same variable, coordinate and dimension names.

    Exits with status 1 on any error.
    """
    print(f"CloudyView Glimpse: Loading {filename}")
    start_time = time.perf_counter()

    options = {k: v for k, v in options.items() if v is not None}
    load_kwargs = {k: options.pop(k) for k in LOAD_KEYWORDS if k in options}
    camera_kwargs = {k: options.pop("camera_" + k)
                     for k in ("position", "azimuth", "elevation", "fov")
                     if "camera_" + k in options}
    if custom_size:
        options["size"] = tuple(custom_size)
    # What is left in `options` are glimpse() keywords.

    try:
        if nest_group and "ice" in load_kwargs:
            # The nest loads from its own group of the MAIN file; a split
            # ice file describes the outer grid and has no counterpart for
            # the nest, which would come out silently ice-free.
            raise ValueError(
                "--ice-file and --nest-group are not supported together: "
                "the nest field has no separate ice file to pair with, so "
                "it would render ice-free without saying so. Merge the ice "
                "into the file's groups, or drop one of the flags.")
        if nest_group and "grid_spacing" in load_kwargs:
            # A nest is a finer grid inside the outer one: the outer spacing
            # does not describe it, and with no meters of its own there is
            # nothing to place it inside the outer box by.
            raise ValueError(
                "--dx/--dy/--dz and --nest-group are not supported together: "
                "the stated spacing describes the outer grid only, and a nest "
                "without meters cannot be placed inside it.")
        if nest_group and load_kwargs.get("coarsen", 1) != 1:
            # The nest is the finer grid inside the outer one, there to be
            # seen at its own resolution; a coarsened outer field under it is
            # a pairing no soar view makes.
            raise ValueError(
                "--coarsen and --nest-group are not supported together: "
                "the coarse grid is the outer field's only, and a nest "
                "inside it at its own resolution is not a view soar has.")

        field = _load_field(filename, **load_kwargs)
        nest = None
        if nest_group:
            print(f"  Nest: loading group {nest_group}")
            name_kwargs = {k: v for k, v in load_kwargs.items()
                           if k not in ("dataset_group", "liquid_water_group",
                                        "ice_water_group", "coords_group")}
            # If the nest will not load, stop: an image of the outer field
            # alone would look plausible and be the wrong picture.
            try:
                nest = _load_field(filename, dataset_group=nest_group,
                                   **name_kwargs)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load the nest field from group '{nest_group}' "
                    f"of {filename}: {exc}") from exc

        image = glimpse(field, camera=Camera(**camera_kwargs), nest=nest,
                        verbose=True, **options)

        from .image import picture_path, save_image
        output_file = picture_path(output, f"glimpse_{Path(filename).stem}")
        save_image(image, str(output_file))
        print(f"  Saved: {output_file}")
        print(f"  Complete ({time.perf_counter() - start_time:.1f}s)")

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


def cli():
    """Command-line interface for glimpse.py"""
    parser = argparse.ArgumentParser(
        prog="glimpse",
        description="Interactive-style volumetric cloud rendering with fast ray marching.",
        formatter_class=CloudyViewHelpFormatter,
        epilog=dedent(
            f"""
            What `glimpse` does:
              1. Loads a 3D cloud field from NetCDF.
              2. Converts liquid water and optional ice water to extinction.
              3. Ray-marches the volume with single- and multi-scattering approximations.
              4. Writes one tone-mapped PNG named `glimpse_<input-stem>.png`.

            Input requirements:
              - A liquid water array is required; an ice water array is optional.
              - The selected field must become 3D after dropping any single time dimension.
              - Physical x/y/z coordinates are required to compute grid spacing and aspect ratio.

            Camera and sun conventions:
              - Coordinates are meteorological: +x east, +y north, +z up.
              - Camera position uses relative coordinates. In x and y, +/-1 reaches
                the domain edge. In z, -1 is the physical surface (z=0) and +1 is
                the top of the data domain, so lifted domains (e.g. data starting
                above ground) keep their real altitude.
              - Azimuth is a meteorological bearing: 0 north, 90 east, 180 south, 270 west.
              - Elevation is degrees above the horizon.

            By day:
              Over the sea, glimpse makes the light of the cloud and the air
              without photons and draws it with witness's march, so its sky,
              haze and sea are witness's. The night city (`--surface city`) and
              a nested field (`--nest-group`) are drawn by a march of their own.

            Quality:
              `--quality` renders as a still in soar at that tier
              (minimal/low/medium/high; max is this command's alone): how
              many rays a pixel is the mean of, and how finely they march.
              `--size WIDTH HEIGHT` sets the image size (default {DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}).

            Image controls (the same knobs the browser app exposes):
              `--gamma`, `--white-point` and `--contrast` set the tone map, and
              `--haze` the haze, in the unit witness and behold take it in;
              omit one and the library default stands. By day `--ice-habit`
              and `--ice-roughness` choose the ice crystals.
              `--periodic` wraps the domain in x and y for LES fields.

            Nesting:
              `--nest-group GROUP` renders a finer field from another NetCDF group
              of the SAME file inside the outer domain. The group-specific flags
              (`--liquid-water-group` and friends) describe the outer field only;
              the nest inherits the variable and coordinate NAME overrides.
              Relative camera coordinates resolve against the outer domain.

            Dependencies:
              `glimpse --help` works without a GPU. Rendering needs one: this drives
              the same WGSL shader the browser app runs, through wgpu, so there is a
              single renderer core rather than a CPU copy that drifts from it.

            {DATA_SELECTION_HELP}

            Examples:
              glimpse cloud.nc
              glimpse cloud.nc --quality max --output renders
              glimpse cloud.nc --size 1200 800 --camera-position 0 -0.9 -0.99 --camera-azimuth 0 --camera-elevation 35
              glimpse cloud.nc --group /physics/clouds --liquid-water-var QCLOUD --ice-water-var QICE
              glimpse cloud.nc --nest-group /nest --white-point 15 --gamma 1.66 --haze 5e-5 --periodic
              glimpse custom.nc --liquid-water-group /state/liquid --ice-water-group /state/ice --coords-group /grid --x-dim ni --y-dim nj --z-dim nk --x-coord xh --y-coord yh --z-coord zh
            """
        ),
    )
    parser.add_argument("filename",
                        help="NetCDF file with cloud data")
    parser.add_argument("--output", "-o",
                        help=OUTPUT_HELP)
    parser.add_argument("--camera-position", type=float, nargs=3,
                        metavar=('X', 'Y', 'Z'),
                        help="Camera position in relative coords (default: "
                             f"{' '.join(f'{v:g}' for v in Camera.position)})")
    parser.add_argument("--camera-azimuth", type=float,
                        help=f"Camera azimuth in degrees (default: {Camera.azimuth:g}). 0=North, 90=East, 180=South, 270=West")
    parser.add_argument("--camera-elevation", type=float,
                        help=f"Camera elevation in degrees (default: {Camera.elevation:g})")
    parser.add_argument("--fov", type=float,
                        help=f"Camera horizontal field of view in degrees (default: {Camera.fov:g})")
    parser.add_argument("--sun-azimuth", type=float,
                        help=f"Sun azimuth in degrees (default: {DEFAULT_SUN_AZIMUTH:g}). 0=North, 90=East, 180=South, 270=West")
    parser.add_argument("--sun-elevation", type=float,
                        help=f"Sun elevation in degrees (default: {DEFAULT_SUN_ELEVATION:g})")
    parser.add_argument("--size", type=int, nargs=2,
                        metavar=('WIDTH', 'HEIGHT'),
                        help=f"Image size in pixels (default: {DEFAULT_SIZE[0]} "
                             f"{DEFAULT_SIZE[1]})")
    parser.add_argument("--exposure", type=float,
                        help="Tone-map exposure (linear pre-scale; default "
                             f"{DEFAULT_EXPOSURE}). "
                             "Soar's auto-exposure writes its metered value here "
                             "so a terminal render reproduces the flown frame")
    parser.add_argument("--gamma", type=float,
                        help=f"Tone-map gamma (default: {DEFAULT_TONE_MAP_GAMMA})")
    parser.add_argument("--white-point", type=float,
                        help="Extended-Reinhard white point: the exposed radiance "
                             f"mapping to 1.0 (default: {DEFAULT_TONE_MAP_WHITE_POINT})")
    parser.add_argument("--contrast", type=float,
                        help="Display contrast about mid-grey, applied after the "
                             f"gamma encode (default: {DEFAULT_CONTRAST})")
    parser.add_argument("--haze", type=float,
                        help="Extinction of the dry haze at the ground (1/m), "
                             "as witness's and behold's: 0 is clean air, seen "
                             "340 km through; 2e-4 leaves 10 km "
                             f"(default: {DEFAULT_HAZE:g}, 130 km)")
    parser.add_argument("--haze-height-dependent",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="In the night city and over a nested field, let "
                             "the haze thin with height on a "
                             f"{int(AERIAL_SCALE_HEIGHT_M)} m scale height. Off "
                             "there by default: uniform haze puts the "
                             "sea-level extinction at every altitude, which is "
                             "unphysical and bounds how far every ray marches. "
                             "By day it always thins")
    add_ice_arguments(parser, defaults=False)
    parser.add_argument("--lod", type=float,
                        help="In the night city and over a nested field, the "
                             "angular level of detail: multiplies the step "
                             "angles the far field is marched at "
                             f"({APP_VIEW_STEP_LOD_DEGREES} deg view, "
                             f"{APP_LIGHT_MARCH_LOD_DEGREES} deg sun). The step "
                             "floor grows as t*tan(theta), so smaller is finer "
                             "and slower and never coarser. Soar writes its "
                             f"flown value here (default: {DEFAULT_LOD_STRENGTH})")
    parser.add_argument("--quality", choices=sorted(QUALITY_PRESETS),
                        help="Render as a still in soar at this quality "
                             "tier: the rays a pixel is the mean of, how "
                             "finely they are marched, and how fine the grid "
                             "of shadows is (default by day: "
                             f"{DEFAULT_DAY_QUALITY})")
    parser.add_argument("--surface-origin", type=float, nargs=2,
                        metavar=('X', 'Y'),
                        help="The surface offset of the flight being "
                             "reproduced, in metres. "
                             "Omitted means the scene's static offset, "
                             "which is every fresh render; a soar "
                             "reproduction command writes the flown "
                             "offset so the water phase (and over a "
                             "city, the streets) land where that flight "
                             "rendered them")
    parser.add_argument("--surface", choices=SURFACES,
                        help="What the world stands on: the ocean "
                             "(default), soar's day ground, or the night "
                             "city of cyberpunk "
                             "mode, where the sun angles are the moon's "
                             "(needs --city-offset). Soar writes the flown "
                             "one here")
    parser.add_argument("--city-offset", type=float, nargs=2,
                        metavar=('X', 'Y'),
                        help="With --surface city: the city tile's world "
                             "offset in metres, which picks the district "
                             "under the field. Cyberpunk mode flies "
                             "8100 -44190; soar writes the flown one here")
    parser.add_argument("--time", type=float, metavar="SECONDS",
                        dest="scene_time",
                        help="The scene clock: where the city's steam is in "
                             "its motion (default 0; the sea has none). Soar writes the clock the still was "
                             "taken at")
    parser.add_argument("--periodic", action="store_true",
                        help="Wrap the domain in x and y, as soar does for LES fields")
    parser.add_argument("--nest-group", metavar="GROUP",
                        help="NetCDF group in the same file holding a finer field "
                             "to render as a nest inside the outer domain")
    add_dataset_selection_arguments(parser)

    args = parser.parse_args()
    main(args.filename, args.output,
         nest_group=args.nest_group,
         custom_size=args.size,
         camera_position=args.camera_position,
         camera_azimuth=args.camera_azimuth,
         camera_elevation=args.camera_elevation,
         camera_fov=args.fov,
         sun_azimuth=args.sun_azimuth,
         sun_elevation=args.sun_elevation,
         exposure=args.exposure,
         tone_map_gamma=args.gamma,
         tone_map_white_point=args.white_point,
         contrast=args.contrast,
         haze=args.haze,
         haze_height_dependent=args.haze_height_dependent,
         ice_habit=args.ice_habit,
         ice_roughness=args.ice_roughness,
         lod=args.lod,
         quality=args.quality,
         surface_origin=args.surface_origin,
         surface=args.surface,
         city_offset=args.city_offset,
         scene_time=args.scene_time,
         periodic=args.periodic,
         **dataset_selection_kwargs(args))


if __name__ == "__main__":
    cli()
