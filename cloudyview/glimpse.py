#!/usr/bin/env python
"""glimpse: a still image of a cloud field, ray-marched on the GPU in a
second or two, with nothing to bake first.

Library:
    import cloudyview as cv
    image = cv.glimpse(cv.load("cloud.nc"), cv.Camera(azimuth=30))

Command line:
    glimpse cloud.nc [--quality high] [--size W H] ...

glimpse is witness with a quicker light: the light in the cloud and the air is
made without photons, by diffusion and a gather (soar/quicklight.py), and
witness's own march draws the picture from it (soar/lightmarch.py). So
glimpse's sky, haze and sea are witness's, and its clouds are witness's to
within the quick light's error. Over the night city (soar/nightcity.py) the
same march draws the clouds, in the light of the moon, the night sky and the
city's glow.

The browser app runs the same shader files, so a glimpse image is the
picture soar shows. Rendering needs a GPU; there is no CPU path. glimpse was
called witness until the light-baked renderer (witness.py) took that name.

The layers, from the top:
    cli()            parses the command line
    main()           loads the field, calls glimpse(), saves the PNG
    glimpse()        a CloudField and a Camera -> an image
    render_day()     a field on the GPU and a view over the sea -> radiance
    render_night()   the same over the night city

Coordinates are meteorological: +x east, +y north, +z up.
"""

from __future__ import annotations

import argparse
import dataclasses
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
from .atmosphere import DEFAULT_HAZE, DEFAULT_RELATIVE_HUMIDITY, e_folding_m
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
from .soar.surfaces import SURFACES, check_surface
from .soar.tiers import QUALITY_PRESETS, grid_divisor
from .soar.uniforms import (
    DEFAULT_CONTRAST,
    DEFAULT_EXPOSURE,
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    DEFAULT_TONE_MAP_GAMMA,
    DEFAULT_TONE_MAP_WHITE_POINT,
    ViewState,
)

__all__ = ["glimpse", "render_day", "render_night", "NestedLevel",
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
    """A field as it is drawn, alone or one of two nested: its extinction and
    its absolute-meter AABB.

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


def cover_band(lo: int, hi: int, z: np.ndarray, bottom: float,
               top: float) -> Tuple[int, int]:
    """The band of levels lo to hi (crop_empty_z's) grown, as far as there are
    levels, until its box reaches from height `bottom` to `top`: a field is
    cropped to its own cloud and to all of the finer field inside it, whose
    cloud may stand higher or lower. (web/soar/zcrop.js coverBand is the same
    rule: the camera is placed relative to the box.)"""
    while lo > 0 and z[lo] - 0.5 * (z[lo + 1] - z[lo]) > bottom:
        lo -= 1
    while hi < len(z) - 1 and z[hi] + 0.5 * (z[hi] - z[hi - 1]) < top:
        hi += 1
    return lo, hi


# The tier a picture is made at when none is asked for.
DEFAULT_QUALITY = "high"

# The crystals when none are asked for.
DEFAULT_ICE = (scattering.DEFAULT_HABIT, scattering.DEFAULT_ROUGHNESS)


def render_day(held, view: ViewState, *, haze: float = DEFAULT_HAZE,
               ice: Optional[Tuple[str, str]] = DEFAULT_ICE,
               quality: str = DEFAULT_QUALITY, rays: Optional[int] = None,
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


def render_night(held, view: ViewState, *, city_offset: Sequence[float],
                 haze: float = DEFAULT_HAZE,
                 ice: Optional[Tuple[str, str]] = DEFAULT_ICE,
                 quality: str = DEFAULT_QUALITY,
                 frames: Optional[int] = None,
                 linear: bool = False) -> np.ndarray:
    """What `view` sees of a field on the GPU (held.Held) over the night city,
    the view's sun being the moon: (height, width, 3) display values by the
    view's exposure and tone curve, or with `linear` radiance.

    `city_offset` is where the city's tile sits (SceneState.surface_offset_m).
    `haze`, `ice` and `quality` are render_day's. A light kept from the last
    picture does for any offset and any haze. The picture is the mean of
    `frames` samples a pixel, by default the tier's.
    """
    tier = QUALITY_PRESETS[quality]
    march = tier["march"]
    lit = held.night_march(
        moon_azimuth=view.sun_azimuth, moon_elevation=view.sun_elevation,
        ice=ice,
        tau_divisor=grid_divisor(march["grid"], int(np.prod(held.shape))))
    # The night's air is even at every height, as thick as the day's is at
    # the ground.
    air = 1.0 / e_folding_m(haze, DEFAULT_RELATIVE_HUMIDITY)
    return held.night_city().render(
        lit, dataclasses.replace(view, haze=air,
                                 city_roof_density=tier["city_roof_density"]),
        frames=tier["accumulate"] if frames is None else frames,
        surface_offset=city_offset, step_voxels=march["step_voxels"],
        near_voxels=march["near_voxels"], close_at=march["close_at"],
        linear=linear)


# The extinction is built in x-slabs of about this many voxels, so the
# temporaries the optics make (condensate times air density, each phase's
# term, their sum) are a slab's and not a field's.
_SLAB_VOXELS = 1 << 24


def _x_slabs(shape):
    """Slices along x covering a field of `shape`, each ~_SLAB_VOXELS."""
    step = max(1, _SLAB_VOXELS // max(1, int(np.prod(shape[1:]))))
    return [slice(i, min(i + step, shape[0])) for i in range(0, shape[0], step)]


def _field_level(field: CloudField, name: str, verbose: bool = False,
                 cover: Optional[Tuple[float, float]] = None) -> NestedLevel:
    """Turn a loaded CloudField into a renderable NestedLevel.

    Converts condensate to extinction (dropping ice when it is negligible),
    applies EXTINCTION_MULTIPLIER, crops the empty sky above and below the
    cloud, and derives the absolute-meter AABB. `cover` is heights (m), a
    bottom and a top, that are kept as well (cover_band).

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
            iwc=None if iwc is None else iwc[xs, :, zs], re_ice=RE_ICE_UM,
            rwc=None if field.rwc is None else field.rwc[xs, :, zs])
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
    if cover is not None:
        lo, hi = cover_band(lo, hi, np.asarray(z, np.float64), *cover)
        z_crop = np.asarray(z[lo:hi + 1], np.float64)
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


# How far a nest may stand out of the field about it, as a share of that
# field's side (or by one of its cells, if more): web/soar/field.js's.
NEST_OVERHANG_FRACTION = 0.01


def field_pair(field: CloudField, nest: Optional[CloudField],
               verbose: bool = False) -> Tuple[NestedLevel,
                                               Optional[NestedLevel]]:
    """A field and the finer one inside it, if any, as they are rendered. The
    field keeps every height the nest has cloud at. Raises for a nest that is
    not inside it, by the rule of web/soar/field.js validateNestContainment."""
    if nest is None:
        return _field_level(field, "single", verbose=verbose), None
    fine = _field_level(nest, "nest", verbose=verbose)
    level = _field_level(field, "single", verbose=verbose,
                         cover=(fine.bmin[2], fine.bmax[2]))
    span = np.maximum(level.bmax - level.bmin, 1.0)
    over = np.maximum(np.maximum(level.bmin - fine.bmin,
                                 fine.bmax - level.bmax), 0.0)
    boxes = "; ".join(
        f"{axis}: nest {fine.bmin[i]:.1f} to {fine.bmax[i]:.1f} m, field "
        f"{level.bmin[i]:.1f} to {level.bmax[i]:.1f} m"
        for i, axis in enumerate("xyz"))
    if np.any(over > np.maximum(NEST_OVERHANG_FRACTION * span, level.dx)):
        raise ValueError(
            f"the nest must lie inside the field, and it does not ({boxes}). "
            "Do both carry coordinates from the same origin, in the same "
            "units?")
    slack = 1e-9 * span
    if np.all(fine.bmin <= level.bmin + slack) and np.all(
            fine.bmax >= level.bmax - slack):
        raise ValueError(
            f"the nest covers the whole field, which it would hide ({boxes}): "
            "render it on its own")
    if verbose and np.any(over > slack):
        print("  The nest stands out of the field by up to "
              f"{over.max():.1f} m; that sliver is not rendered.")
    return level, fine


def glimpse(
    field: CloudField,
    camera: Optional[Camera] = None,
    *,
    nest: Optional[CloudField] = None,
    size: Tuple[int, int] = DEFAULT_SIZE,
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH,
    sun_elevation: float = DEFAULT_SUN_ELEVATION,
    exposure: Optional[float] = None,
    tone_map_gamma: float = DEFAULT_TONE_MAP_GAMMA,
    tone_map_white_point: float = DEFAULT_TONE_MAP_WHITE_POINT,
    contrast: float = DEFAULT_CONTRAST,
    haze: float = DEFAULT_HAZE,
    ice_habit: Optional[str] = None,
    ice_roughness: Optional[str] = None,
    periodic: bool = False,
    accumulate: Optional[int] = None,
    quality: str = DEFAULT_QUALITY,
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
        relative coordinates still refer to `field`'s box.
    size : (width, height)
        Image size in pixels.
    sun_azimuth, sun_elevation : float
        Sun direction in degrees: a meteorological bearing (0 north, 90
        east) and the angle above the horizon, over 0. The moon's over the
        night city.
    exposure : float, optional
        Scales the radiance before the tone map. Default: by day set from the
        picture's own light (image.auto_exposure), over the night city 4, at
        which its lights were made.
    tone_map_gamma, tone_map_white_point, contrast : float
        The tone map: the display gamma, the exposed radiance that maps to
        white, and a contrast about mid-grey applied after the gamma.
    haze : float
        The haze of the air: the extinction of its dry haze at the ground
        (m^-1), as witness and behold take it, in air at a relative humidity
        of 0.8. 0 is clean air, which one sees about 340 km through; the
        default 2.02e-5 leaves 78 km, 2e-4 leaves 10.
    ice_habit, ice_roughness : str, optional
        The ice crystals: scattering.HABITS and scattering.ROUGHNESS, by
        default moderately rough aggregates of columns, which make a faint
        halo.
    periodic : bool
        Wrap the domain in x and y, as soar does for LES fields.
    accumulate : int, optional
        Rays averaged into each pixel in place of the tier's; more is less
        noise. By day the nearest square number of them.
    quality : str
        A soar quality tier (soar/tiers.py QUALITY_PRESETS): render as the
        app's capture at that tier, with its steps and its rays.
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

    The field stays on the GPU with its last light for the next
    glimpse, witness or bake of it: see :func:`cloudyview.witness`, which
    says what that means for a field changed in place, and
    ``cloudyview.held.release``.
    """
    # Here and not above: both read this module.
    from . import image, scene
    from .held import held_for

    if camera is None:
        camera = Camera()
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"unknown quality tier '{quality}'; expected one of "
                         f"{sorted(QUALITY_PRESETS)}.")
    night = check_surface(surface) == "city"
    # Which district stands under the field is the tile's world offset, and
    # there is no neutral value to default to: soar's cyberpunk mode and
    # tools/night_city_harness.py each use a different one. So a city must
    # say which, and a render over the sea refuses an offset it would ignore.
    if night and city_offset is None:
        raise ValueError(
            "surface='city' needs city_offset, the city tile's world "
            "offset in metres (x y): it picks the district under the "
            "field. Soar's cyberpunk mode flies (8100, -44190); a soar "
            "reproduction command always writes the one it flew.")
    if not night and city_offset is not None:
        raise ValueError(
            f"city_offset places the night city's tile, but surface is "
            f"'{surface}'; pass surface='city' or drop the offset.")
    if not night and scene_time != 0.0:
        raise ValueError("the sea has no clock: nothing on it moves; drop "
                         "scene_time (--time).")
    for name, pair in (("city_offset", city_offset),
                       ("surface_origin", surface_origin)):
        if pair is not None and len(pair) != 2:
            raise ValueError(f"{name} needs exactly two values (x y metres); "
                             f"got {pair!r}.")
    light = "moon" if night else "sun"
    if not sun_elevation > 0:
        raise ValueError(f"the {light} must be above the horizon; got "
                         f"sun_elevation={sun_elevation}")

    t0 = time.perf_counter()
    held = held_for(field, periodic, verbose, nest)
    view = dataclasses.replace(
        scene.view_of(camera, held.bmin, held.bmax, size, sun_azimuth,
                      sun_elevation), scene_time=float(scene_time),
        exposure=DEFAULT_EXPOSURE if exposure is None else exposure,
        tone_map_gamma=tone_map_gamma,
        tone_map_white_point=tone_map_white_point, contrast=contrast)
    if verbose:
        side = np.subtract(held.bmax, held.bmin) / 1e3
        print(f"  Grid: {held.shape}, domain {side[0]:.1f} x {side[1]:.1f} x "
              f"{held.bmax[2] / 1e3:.1f} km")
        if nest is not None:
            print(f"  Nest grid: {nest.lwc.shape}")
        print(f"  Camera at {np.round(view.camera_position, 1)} m, azimuth "
              f"{camera.azimuth:.1f}, elevation {camera.elevation:.1f}, "
              f"fov {camera.fov:.1f} (horizontal)")
        print(f"  {light.capitalize()}: azimuth {sun_azimuth:.1f}, elevation "
              f"{sun_elevation:.1f}; haze {haze:g} /m")
    ice = (ice_habit or DEFAULT_ICE[0], ice_roughness or DEFAULT_ICE[1])
    if night:
        picture = render_night(
            held, view, haze=haze, ice=ice, quality=quality,
            frames=accumulate, linear=return_linear, city_offset=(
                city_offset if surface_origin is None else surface_origin))
    else:
        picture = render_day(held, view, haze=haze, ice=ice, quality=quality,
                             rays=accumulate, surface_origin=surface_origin)
        if not return_linear:
            if exposure is None:
                exposure = image.metered(picture)
            picture = image.tone_map(picture, exposure, tone_map_gamma,
                                     tone_map_white_point, contrast)
    if verbose:
        print(f"  Lit and drawn in {time.perf_counter() - t0:.2f}s "
              f"({size[0]}x{size[1]}, {quality}"
              f"{', periodic' if periodic else ''})")
    return picture.astype(np.float64)


def load_pair(filename: str, nest_group: Optional[str], load_kwargs: dict):
    """A command's field and its nest, (field, nest or None): `load_kwargs`
    are load()'s keywords for the field.

    `nest_group` names a NetCDF group of the SAME file holding a finer field
    to render as the nest. The group keywords (dataset_group,
    liquid_water_group and the others) describe the outer field only; the nest
    is read from `nest_group` with the same variable, coordinate and dimension
    names."""
    if not nest_group:
        return _load_field(filename, **load_kwargs), None
    if load_kwargs.get("ice") is not None:
        # The nest loads from its own group of the MAIN file; a split ice
        # file describes the outer grid and has no counterpart for the nest,
        # which would come out silently ice-free.
        raise ValueError(
            "--ice-file and --nest-group are not supported together: "
            "the nest field has no separate ice file to pair with, so "
            "it would render ice-free without saying so. Merge the ice "
            "into the file's groups, or drop one of the flags.")
    if load_kwargs.get("grid_spacing") is not None:
        # A nest is a finer grid inside the outer one: the outer spacing
        # does not describe it, and with no meters of its own there is
        # nothing to place it inside the outer box by.
        raise ValueError(
            "--dx/--dy/--dz and --nest-group are not supported together: "
            "the stated spacing describes the outer grid only, and a nest "
            "without meters cannot be placed inside it.")
    if load_kwargs.get("coarsen", 1) not in (None, 1):
        # The nest is the finer grid inside the outer one, there to be
        # seen at its own resolution; a coarsened outer field under it is
        # a pairing no soar view makes.
        raise ValueError(
            "--coarsen and --nest-group are not supported together: "
            "the coarse grid is the outer field's only, and a nest "
            "inside it at its own resolution is not a view soar has.")
    field = _load_field(filename, **load_kwargs)
    print(f"  Nest: loading group {nest_group}")
    names = {k: v for k, v in load_kwargs.items()
             if k not in ("dataset_group", "liquid_water_group",
                          "ice_water_group", "coords_group")}
    # If the nest will not load, stop: an image of the outer field alone
    # would look plausible and be the wrong picture.
    try:
        return field, _load_field(filename, dataset_group=nest_group, **names)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the nest field from group '{nest_group}' "
            f"of {filename}: {exc}") from exc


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

    `nest_group` is load_pair's.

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
        field, nest = load_pair(filename, nest_group, load_kwargs)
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
        description="A picture of a cloud field in a second or two, with nothing to bake first.",
        formatter_class=CloudyViewHelpFormatter,
        epilog=dedent(
            f"""
            What `glimpse` does:
              1. Loads a 3D cloud field from NetCDF.
              2. Converts liquid water and optional ice water to extinction.
              3. Makes the light in the cloud and the air without photons, and
                 ray-marches the view through it with witness's march.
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

            The night city:
              `--surface city` stands the cloud over soar's cyberpunk city, lit
              by the moon (the sun's angles), the night sky and the streets.

            Quality:
              `--quality` renders as a still in soar at that tier
              (minimal/low/medium/high; max is this command's alone): how
              many rays a pixel is the mean of, and how finely they march.
              `--size WIDTH HEIGHT` sets the image size (default {DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}).

            Image controls (the same knobs the browser app exposes):
              `--gamma`, `--white-point` and `--contrast` set the tone map, and
              `--haze` the haze, in the unit witness and behold take it in;
              omit one and the library default stands. `--ice-habit` and
              `--ice-roughness` choose the ice crystals.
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
                        help="Tone-map exposure (linear pre-scale; default: set "
                             "from the picture's light, and over the night city "
                             f"{DEFAULT_EXPOSURE:g}). Soar's auto-exposure writes its metered value here "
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
                             f"(default: {DEFAULT_HAZE:g}, 78 km)")
    add_ice_arguments(parser, defaults=False)
    parser.add_argument("--quality", choices=sorted(QUALITY_PRESETS),
                        help="Render as a still in soar at this quality "
                             "tier: the rays a pixel is the mean of, how "
                             "finely they are marched, and how fine the grid "
                             "of shadows is (default: "
                             f"{DEFAULT_QUALITY})")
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
         ice_habit=args.ice_habit,
         ice_roughness=args.ice_roughness,
         quality=args.quality,
         surface_origin=args.surface_origin,
         surface=args.surface,
         city_offset=args.city_offset,
         scene_time=args.scene_time,
         periodic=args.periodic,
         **dataset_selection_kwargs(args))


if __name__ == "__main__":
    cli()
