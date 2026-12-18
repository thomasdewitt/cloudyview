#!/usr/bin/env python
"""witness: a cloud field lit by a light bake and marched, on the GPU.

Library:
    import cloudyview as cv
    field = cv.load("cloud.nc")
    light = cv.bake(field, sun_azimuth=120, sun_elevation=40)
    for azimuth in (0, 90, 180):
        view = cv.witness(field, cv.Camera(azimuth=azimuth), light=light)
        cv.save_image(cv.to_image(view), f"cloud_{azimuth}.png")
    light.save("cloud.light.npz")      # cv.load_light() reads it back

Command line:
    witness cloud.nc [--size W H] [--radiance] [--save-light F | --light F]

witness works in two steps. The bake (soar/lightbake.py) walks photons
from the sun through the field and the air around it, and keeps the light
scattered into every cell of the field and of the air; it is the slow step,
and it depends on the field, the sun, the air and the sea, not on the camera. The
march (soar/lightmarch.py) follows each pixel's rays through the field,
reading that light, and adds the first scattering of the sun's beam
exactly. So one bake serves any number of cameras, and one radiance image
any number of exposures (develop, image.py).

It takes the field, camera, sun, air, ice and sea as behold does, under the
same names and defaults, and returns radiance in behold's unit. It
differs from behold's answer in the light scattered more than once, which
it takes to leave every point of cloud evenly: on four demo fields a
picture's cloud summed to 0.90 to 1.11 times behold's, with thin edges too
dark and the darkest bases too bright
(benchmarking/2026-12-16-witness/results.md).
There is no nest, and the air has one relative humidity throughout.

Rendering needs a GPU; there is no CPU path. Coordinates are
meteorological: +x east, +y north, +z up.
"""

from __future__ import annotations

import argparse
import gc
import math
import shlex
import sys
import weakref
from textwrap import dedent
from typing import Callable, Optional, Tuple

import numpy as np

from . import scattering, scene
from .atmosphere import Air
from .camera import Camera
from .cli import (
    CloudyViewHelpFormatter,
    DATA_SELECTION_HELP,
    add_dataset_selection_arguments,
    dataset_selection_kwargs,
)
from .field import CloudField
from .glimpse import _field_level
from .radiance import SUN_IRRADIANCE, RadianceImage
from .scene import (
    DEFAULT_HAZE,
    DEFAULT_RELATIVE_HUMIDITY,
    DEFAULT_SIZE,
    DEFAULT_WIND_SPEED,
)
from .soar.lightbake import GRID_M, BakedLight
from .soar.uniforms import DEFAULT_SUN_AZIMUTH, DEFAULT_SUN_ELEVATION

__all__ = ["witness", "bake", "release", "main", "cli"]

# Photons a bake walks from the sun, in 8 rounds whose spread is its noise:
# the middle of the three counts the browser offers (1, 10 and 100 million;
# web/soar/witnessscreen.js PHOTON_CHOICES), and the browser's own default.
# witness was scored against the path tracer at 67,108,864
# (benchmarking/2026-12-16-witness/results.md), where the air's grid is
# 0.4 to 0.9 % noisy a cell (median) on the four demos; the noise goes as
# one over the square root of the photons. The demos' ready-made lightings
# are made at 100 million (tools/demo_light.py).
DEFAULT_PHOTONS = 10_000_000
DEFAULT_ROUNDS = 8

# The command-line flags of glimpse that witness does not have: a command
# that carries one was written for glimpse, under its old name.
GLIMPSE_FLAGS = ("--quality", "--lod", "--surface", "--surface-origin",
                 "--city-offset", "--time", "--haze-height-dependent",
                 "--no-haze-height-dependent", "--nest-group")


class _Held:
    """One field on the GPU as the bake and the march read it, and the
    march of the last light used on it."""

    def __init__(self, field: Optional[CloudField], periodic: bool,
                 verbose: bool, volume: Optional[tuple] = None):
        """Of `field`, or of `volume` (sigma, ice share or None, bmin, bmax,
        z_levels or None): an extinction field as the GPU holds it."""
        from .soar.lightbake import FieldOnDevice, LightBaker
        if field is not None:
            level = _field_level(field, "single", verbose=verbose)
            sigma, share, _ = scene.cloud(field, level,
                                          DEFAULT_RELATIVE_HUMIDITY)
            volume = (sigma, share, level.bmin, level.bmax, level.z)
            self.field = weakref.ref(field)
        else:
            self.field = lambda: None
        sigma, share, bmin, bmax, z_levels = volume
        self.periodic = bool(periodic)
        self.bmin = tuple(float(v) for v in bmin)
        self.bmax = tuple(float(v) for v in bmax)
        self.shape = sigma.shape
        self.has_ice = share is not None
        self.device = FieldOnDevice(sigma, bmin=self.bmin, bmax=self.bmax,
                                    periodic=periodic, ice_fraction=share,
                                    z_levels=z_levels)
        self.baker = LightBaker(self.device)
        self.light: Optional[BakedLight] = None
        self.march = None

    def holds(self, field: CloudField, periodic: bool) -> bool:
        return self.field() is field and self.periodic == bool(periodic)

    def march_of(self, light: BakedLight, liquid, ice):
        """The march of `light`, built when it is not the last one's."""
        from .soar.lightmarch import LightMarcher
        if self.light is not light:
            self.light, self.march = None, None
            self.march = LightMarcher(self.baker, light, liquid=liquid,
                                      ice=ice)
            self.light = light
        return self.march


# The field and march witness keeps on the GPU between calls (release()).
_held: Optional[_Held] = None


def _held_for(field: CloudField, periodic: bool, verbose: bool) -> _Held:
    global _held
    if _held is not None and _held.holds(field, periodic):
        return _held
    release()
    _held = _Held(field, periodic, verbose)
    return _held


def release() -> None:
    """Let go of the copy of the field, and of the last light's march, that
    witness and bake keep on the GPU between calls. The next call uploads
    its field again."""
    global _held
    _held = None
    gc.collect()


def _phases(has_ice: bool, ice: Optional[Tuple[str, str]]):
    """What the cloud scatters with: the droplets' phase function, and the
    ice's where the field has ice."""
    liquid = scattering.liquid()
    if not has_ice:
        return liquid, None
    return liquid, scattering.ice(*ice)


def _bake_progress(progress):
    """bake()'s progress(share_done, seconds) as LightBaker's callback,
    and a closing call that finishes the line."""
    if progress is None:
        return None, lambda seconds: None
    last = [0.0]

    def each(source, done, total, seconds):
        last[0] = done / total
        progress(last[0], seconds)

    def close(seconds):
        if last[0] < 1.0:
            progress(1.0, seconds)
    return each, close


def bake(
    field: CloudField,
    *,
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH,
    sun_elevation: float = DEFAULT_SUN_ELEVATION,
    haze: float = DEFAULT_HAZE,
    relative_humidity: float = DEFAULT_RELATIVE_HUMIDITY,
    ice_habit: str = scattering.DEFAULT_HABIT,
    ice_roughness: str = scattering.DEFAULT_ROUGHNESS,
    ocean: bool = True,
    wind_speed: float = DEFAULT_WIND_SPEED,
    periodic: bool = False,
    photons: int = DEFAULT_PHOTONS,
    margin: Optional[float] = None,
    air_grid_m: float = GRID_M,
    seed: int = 0,
    progress: Optional[Callable[[float, float], None]] = None,
    verbose: bool = False,
) -> BakedLight:
    """Bake the light of a cloud field under a sun, in air.

    The arguments behold has mean what they mean there: see
    :func:`cloudyview.behold`. The rest:

    Parameters
    ----------
    relative_humidity : float
        From 0 to 1, one number for the whole air. (behold also takes a
        field; witness's bake does not yet.)
    photons : int
        Photons walked from the sun. The light's noise falls as one over
        its square root. They start evenly over the field and the clear
        air about it (`margin`), so the field's share of them falls as the
        sun sinks and the margin grows: a low sun needs more for the same
        noise.
    margin : float, optional
        The clear air kept about an open field on every side (m), which
        must hold the field's shadow: by default the top of the field's
        box over the tangent of the sun's elevation. A periodic field has
        none.
    air_grid_m : float
        The width of the columns in which the air's light is kept (m).
    seed : int
        Another seed gives another sample of the noise.
    progress : callable, optional
        Called as progress(share_done, seconds) while it runs.

    Returns
    -------
    BakedLight
        The light, and what it was baked for: the field (a fingerprint of
        it as the GPU holds it), the sun, the air, the ice and the sea. Its
        save()
        keeps it in a file and cv.load_light() reads that back, for
        witness(light=) in another session.

    The field's GPU copy is kept for the next bake or witness of the same
    field: see :func:`witness`.
    """
    _require_bake_args(relative_humidity, sun_elevation)
    return _bake_held(
        _held_for(field, periodic, verbose), sun_azimuth=sun_azimuth,
        sun_elevation=sun_elevation, haze=haze,
        relative_humidity=relative_humidity, ice_habit=ice_habit,
        ice_roughness=ice_roughness, wind_speed=wind_speed if ocean else None,
        photons=photons, margin=margin,
        air_grid_m=air_grid_m, seed=seed, progress=progress, verbose=verbose)


def bake_volume(
    sigma: np.ndarray,
    *,
    bmin,
    bmax,
    ice_fraction: Optional[np.ndarray] = None,
    z_levels=None,
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH,
    sun_elevation: float = DEFAULT_SUN_ELEVATION,
    haze: float = DEFAULT_HAZE,
    relative_humidity: float = DEFAULT_RELATIVE_HUMIDITY,
    ice_habit: str = scattering.DEFAULT_HABIT,
    ice_roughness: str = scattering.DEFAULT_ROUGHNESS,
    ocean: bool = True,
    wind_speed: float = DEFAULT_WIND_SPEED,
    periodic: bool = False,
    photons: int = DEFAULT_PHOTONS,
    margin: Optional[float] = None,
    air_grid_m: float = GRID_M,
    seed: int = 0,
    progress: Optional[Callable[[float, float], None]] = None,
    verbose: bool = False,
) -> BakedLight:
    """:func:`bake` of an extinction field as the GPU holds it rather than
    of a CloudField: `sigma` (nx, ny, nz) in m^-1, which goes to the GPU in
    half precision; the ice's share of it, one value per block of 2 x 2 x 2
    voxels or per voxel, uint8 or a float in [0, 1] (ice_share.texels), or
    None; the box; and the levels' heights where they are uneven. A soar
    demo's volume.bin.gz and ice.bin.gz are such a field
    (tools/demo_light.py). The other arguments are bake's. The field is not
    kept on the GPU afterwards."""
    _require_bake_args(relative_humidity, sun_elevation)
    held = _Held(None, periodic, verbose,
                 volume=(sigma, ice_fraction, bmin, bmax, z_levels))
    return _bake_held(
        held, sun_azimuth=sun_azimuth, sun_elevation=sun_elevation, haze=haze,
        relative_humidity=relative_humidity, ice_habit=ice_habit,
        ice_roughness=ice_roughness, wind_speed=wind_speed if ocean else None,
        photons=photons, margin=margin,
        air_grid_m=air_grid_m, seed=seed, progress=progress, verbose=verbose)


def _require_bake_args(relative_humidity, sun_elevation) -> None:
    if np.ndim(relative_humidity) != 0:
        raise ValueError("witness takes one relative humidity for the whole "
                         "air, a number from 0 to 1; behold also takes a "
                         "field")
    if not sun_elevation > 0:
        raise ValueError(f"witness's air needs the sun above the horizon; "
                         f"got sun_elevation={sun_elevation}")


def _bake_held(held: _Held, *, sun_azimuth, sun_elevation, haze,
               relative_humidity, ice_habit, ice_roughness, wind_speed,
               photons, margin, air_grid_m, seed, progress, verbose) -> BakedLight:
    """bake()'s work on a field on the GPU, over the sea at `wind_speed`, or
    over a black floor (None)."""
    periodic = held.periodic
    if margin is None and not periodic:
        margin = held.bmax[2] / math.tan(math.radians(sun_elevation))
    liquid, ice = _phases(held.has_ice, (ice_habit, ice_roughness))
    if verbose:
        if periodic:
            share = 1.0
        else:
            side = np.subtract(held.bmax[:2], held.bmin[:2])
            share = float(np.prod(side / (side + 2 * margin)))
        print(f"  Baking {photons:,} photons from the sun at "
              f"{sun_azimuth:g} / {sun_elevation:g} deg"
              + ("" if periodic else
                 f", {margin / 1e3:.1f} km of clear air about the field "
                 f"({100 * share:.0f}% of them start over it)"))
    each, close = _bake_progress(progress)
    light = held.baker.bake(
        sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
        sun_irradiance=SUN_IRRADIANCE, liquid=liquid, ice=ice,
        air=Air(haze_dry=haze, relative_humidity=float(relative_humidity)),
        margin=None if periodic else margin, grid_m=air_grid_m,
        photons=int(photons), rounds=DEFAULT_ROUNDS, seed=seed,
        wind_speed=None if wind_speed is None else float(wind_speed),
        progress=each)
    close(light.stats["sun"]["seconds"])
    if light.stats["sun"]["violations"]:
        raise RuntimeError(
            f"{light.stats['sun']['violations']} reads of the cloud were "
            "above the bound they are sampled against, so the light would "
            "be wrong there")
    if verbose:
        print(f"  Baked in {light.stats['sun']['seconds']:.1f} s")
    return light


def _floor_asked(light: BakedLight, ocean, wind_speed) -> Optional[float]:
    """The floor witness(light=) was asked for, as BakedLight.wind_speed
    gives it: what is left out is the light's. A wind is the sea's, and the
    sea asked for over a light with a black floor has the default wind."""
    if ocean is None:
        ocean = wind_speed is not None
    if not ocean:
        return None
    if wind_speed is None:
        return (DEFAULT_WIND_SPEED if light.wind_speed is None
                else light.wind_speed)
    return float(wind_speed)


def witness(
    field: CloudField,
    camera: Optional[Camera] = None,
    *,
    light: Optional[BakedLight] = None,
    size: Tuple[int, int] = DEFAULT_SIZE,
    sun_azimuth: Optional[float] = None,
    sun_elevation: Optional[float] = None,
    haze: Optional[float] = None,
    relative_humidity: Optional[float] = None,
    ice_habit: Optional[str] = None,
    ice_roughness: Optional[str] = None,
    ocean: Optional[bool] = None,
    wind_speed: Optional[float] = None,
    periodic: Optional[bool] = None,
    photons: Optional[int] = None,
    margin: Optional[float] = None,
    air_grid_m: Optional[float] = None,
    seed: Optional[int] = None,
    progress: Optional[Callable[[float, float], None]] = None,
    verbose: bool = False,
) -> RadianceImage:
    """Render a cloud field from a light bake.

    Parameters
    ----------
    field : CloudField
        Loaded cloud field (see :func:`cloudyview.load`).
    camera : Camera, optional
        Viewpoint; Camera() when omitted. Position is in relative
        coordinates, where z = -1 is the floor at z = 0.
    light : BakedLight, optional
        A light from :func:`bake` (or cv.load_light) for this field.
        Without one, witness bakes it first, from the keywords below.
    size : (width, height)
        Image size in pixels.
    sun_azimuth, sun_elevation, haze, relative_humidity, ice_habit,
    ice_roughness, ocean, wind_speed, periodic, photons, margin, air_grid_m,
    seed
        As :func:`bake` takes them, where None is bake's default. With a
        light they are the light's: one given must be what the light was
        baked with, or witness raises, and the bake's own (photons, margin,
        air_grid_m, seed) cannot be given.
    progress : callable, optional
        Called as progress(share_done, seconds) while the bake runs.
    verbose : bool
        Print what is being rendered.

    Returns
    -------
    RadianceImage
        Radiance per pixel and colour channel, in behold's unit, without a
        standard error: the march has none of its own, and the bake's noise
        is the light's (BakedLight's sun_se, air_grid_se).

    witness keeps the field on the GPU, with the march of the last light
    used on it, so that more views of it, or another bake of it, do not
    upload it again: on Utah's field that is about 11 GB of the GPU's
    memory. :func:`release` lets it go, as does passing another field. The
    copy is made from the field as it was at its first bake or witness and
    is matched to it by identity, not content: a field whose arrays are
    changed in place afterwards is still rendered as it was, until
    release(). Pass a new CloudField instead, or release() first.
    """
    if camera is None:
        camera = Camera()
    if light is None:
        asked = dict(sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
                     haze=haze, relative_humidity=relative_humidity,
                     ice_habit=ice_habit, ice_roughness=ice_roughness,
                     ocean=ocean, wind_speed=wind_speed,
                     periodic=periodic, photons=photons, margin=margin,
                     air_grid_m=air_grid_m, seed=seed)
        light = bake(field, progress=progress, verbose=verbose,
                     **{k: v for k, v in asked.items() if v is not None})
    else:
        given = [name for name, value in (
            ("photons", photons), ("margin", margin),
            ("air_grid_m", air_grid_m), ("seed", seed)) if value is not None]
        if given:
            raise ValueError(
                f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} "
                "the bake's, and this light is baked already: bake again, "
                "or leave them out")
        if periodic is not None and bool(periodic) != light.periodic:
            raise ValueError(
                f"this light was baked for a field that "
                f"{'tiles' if light.periodic else 'does not tile'}; "
                f"asked for periodic={periodic}")
    if light.air is None:
        raise ValueError("this light was baked without air; witness marches "
                         "lights baked in air, as bake() makes them")
    if light.ice == "custom":
        raise ValueError("this light was baked with ice tables that are not "
                         "one of scattering's habits, so witness cannot "
                         "rebuild them to march it")
    held = _held_for(field, light.periodic, verbose)
    light.require(held.device.fingerprint,
                  light.sun_azimuth if sun_azimuth is None else sun_azimuth,
                  light.sun_elevation if sun_elevation is None
                  else sun_elevation)
    if haze is not None or relative_humidity is not None:
        light.require_air(Air(
            haze_dry=light.air["haze_dry"] if haze is None else haze,
            relative_humidity=(light.air["relative_humidity"]
                               if relative_humidity is None
                               else float(relative_humidity))))
    if light.ice is not None and (ice_habit is not None
                                  or ice_roughness is not None):
        asked = (light.ice[0] if ice_habit is None else ice_habit,
                 light.ice[1] if ice_roughness is None else ice_roughness)
        if asked != tuple(light.ice):
            raise ValueError(f"this light was baked with the ice "
                             f"{tuple(light.ice)}; asked for {asked}")

    if ocean is not None or wind_speed is not None:
        light.require_floor(_floor_asked(light, ocean, wind_speed))

    liquid, ice = _phases(held.has_ice, light.ice)
    march = held.march_of(light, liquid, ice)
    view = scene.view_of(camera, held.bmin, held.bmax, size,
                         light.sun_azimuth, light.sun_elevation)
    if verbose:
        position = np.asarray(view.camera_position)
        print(f"  Grid {held.shape}, camera at "
              f"{np.round(position / 1e3, 2)} km; {view.output_size[0]} x "
              f"{view.output_size[1]} pixels")
    result = march.render(view, wind_speed=light.wind_speed)
    if verbose:
        print(f"  Marched in {result.seconds:.2f} s")
    return RadianceImage(result.radiance, None, scene.metadata(
        "witness", field, camera, sun_azimuth=light.sun_azimuth,
        sun_elevation=light.sun_elevation, haze=light.air["haze_dry"],
        relative_humidity=light.air["relative_humidity"], ice=light.ice,
        periodic=light.periodic, ocean=light.wind_speed is not None,
        wind_speed=light.wind_speed,
        photons=int(light.photons["sun"]), seed=int(light.stats["seed"]),
        margin=light.margin, air_grid_cell=list(light.air_grid_cell),
        bake_seconds=round(light.stats["sun"]["seconds"], 2),
        seconds=round(result.seconds, 2)))


def main(filename: str, output: Optional[str] = None, radiance: bool = False,
         camera: Optional[dict] = None, load: Optional[dict] = None,
         picture: Optional[argparse.Namespace] = None,
         light: Optional[str] = None, save_light: Optional[str] = None,
         **options) -> None:
    """The witness command: load a file, bake its light or read it from
    `light`, march it, write the results, and the light to `save_light`."""
    options = {k: v for k, v in options.items() if v is not None}

    def render(field, cam):
        baked = None
        if light is not None:
            baked = BakedLight.load(light)
            print(f"  Light: {light}")
        else:
            asked = {k: options.pop(k) for k in list(options)
                     if k not in ("size",)}
            baked = bake(field, progress=scene.progress_line("bake "),
                         verbose=True, **asked)
        if save_light is not None:
            baked.save(save_light)
            print(f"  Saved: {save_light}")
        return witness(field, cam, light=baked, verbose=True, **options)

    scene.run("witness", render, filename, output, radiance, camera, load,
              picture)


def cli(argv=None) -> None:
    """Command-line interface for witness."""
    from .develop import add_picture_arguments

    parser = argparse.ArgumentParser(
        prog="witness", formatter_class=CloudyViewHelpFormatter,
        description="Render a cloud field from a light bake on the GPU: "
                    "droplets, ice, air and haze, in colour.",
        epilog=dedent(
            """
            What `witness` does:
              1. Loads a 3D cloud field from NetCDF.
              2. Bakes the light scattered into the field and the air under
                 the sun (`--photons` from the sun), or reads a light saved
                 before with `--save-light` (`--light`).
              3. Marches every pixel's rays through the field and that light.
              4. Writes a picture, `witness_<input-stem>.png`, and with
                 `--radiance` the radiance it was made from, as `.npz`.
                 `develop` makes more pictures from that file, at other
                 exposures, without rendering again.

            The bake depends on the field, the sun, the air and the sea, not
            on the camera: save it once and render other views from it. With
            `--light`, they are the light's; one given must be what the light
            was baked with.
            """
        ).strip() + "\n\n" + scene.CONVENTIONS_HELP + "\n\n" + dedent(
            """
            Examples:
              witness cloud.nc --save-light cloud.light.npz
              witness cloud.nc --light cloud.light.npz --camera-azimuth 90 -o east.png
              witness cloud.nc --sun-elevation 20 --photons 268435456 --radiance
              develop witness_cloud.npz --exposure 0.5
            """
        ).strip() + "\n\n" + DATA_SELECTION_HELP)
    scene.add_file_arguments(parser)
    scene.add_size_argument(parser)
    lights = parser.add_mutually_exclusive_group()
    lights.add_argument("--light", metavar="FILE",
                        help="march a light saved with --save-light, in "
                             "place of baking one")
    lights.add_argument("--save-light", metavar="FILE",
                        help="save the baked light, for --light")
    scene.add_camera_and_sun_arguments(parser, sun_default=False)
    world = parser.add_argument_group("air, ice and sea")
    scene.add_air_and_ice_arguments(world, defaults=False)
    scene.add_sea_arguments(world, defaults=False)
    scene.add_periodic_argument(world, default=None)
    baking = parser.add_argument_group("the bake")
    baking.add_argument("--photons", type=int,
                        help=f"photons from the sun; a low sun needs more "
                             f"(default: {DEFAULT_PHOTONS})")
    baking.add_argument("--margin", type=float,
                        help="clear air about an open field, m (default: the "
                             "box's top over the tangent of the sun's "
                             "elevation)")
    baking.add_argument("--air-grid", type=float, dest="air_grid_m",
                        help=f"width of the columns the air's light is kept "
                             f"in, m (default: {GRID_M:g})")
    baking.add_argument("--seed", type=int,
                        help="another seed gives another sample of the "
                             "noise (default: 0)")
    add_picture_arguments(parser)
    add_dataset_selection_arguments(parser)

    argv = sys.argv[1:] if argv is None else list(argv)
    for word in argv:
        flag = word.split("=", 1)[0]
        if flag in GLIMPSE_FLAGS:
            parser.error(f"{flag} belongs to glimpse, which is what witness "
                         f"used to be called: run this as glimpse "
                         f"{shlex.join(argv)}")
    args = parser.parse_args(argv)
    main(args.filename, args.output, radiance=args.radiance,
         camera=scene.camera_arguments(args),
         load=dataset_selection_kwargs(args), picture=args,
         light=args.light, save_light=args.save_light,
         size=args.size and tuple(args.size),
         sun_azimuth=args.sun_azimuth, sun_elevation=args.sun_elevation,
         haze=args.haze, relative_humidity=args.relative_humidity,
         ice_habit=args.ice_habit, ice_roughness=args.ice_roughness,
         ocean=False if args.no_ocean else None, wind_speed=args.wind_speed,
         periodic=args.periodic, photons=args.photons, margin=args.margin,
         air_grid_m=args.air_grid_m, seed=args.seed)


if __name__ == "__main__":
    cli()
