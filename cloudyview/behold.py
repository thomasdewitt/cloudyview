#!/usr/bin/env python
"""behold: a cloud field path traced on the GPU, with everything in it.

Library:
    import cloudyview as cv
    view = cv.behold(cv.load("cloud.nc"), cv.Camera(azimuth=30), spp=1024)
    cv.save_image(cv.to_image(view), "cloud.png")

Command line:
    behold cloud.nc [--spp 1024] [--size W H] [--radiance] ...

The path tracer is cloudyview's own (soar/pathtracer.py and
soar/shader/pathtrace.wgsl, which says how it works): droplets and ice
crystals with their phase functions and albedos per colour channel, the
molecules of the air, haze, and the sea. The result is radiance, not a
picture: image.py makes pictures of it. Rendering needs a GPU; there is no CPU
path.

Coordinates are meteorological: +x east, +y north, +z up.
"""

from __future__ import annotations

import argparse
from textwrap import dedent
from typing import Callable, Optional, Tuple, Union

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
from .glimpse import field_pair
from .radiance import RadianceImage
from .scene import (
    DEFAULT_HAZE,
    DEFAULT_RELATIVE_HUMIDITY,
    DEFAULT_SIZE,
    DEFAULT_WIND_SPEED,
)
from .soar.surfaces import surface_cell_m, surface_meta
from .soar.uniforms import (
    DEFAULT_OCEAN_REFLECTANCE,
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    SceneState,
)

DEFAULT_SPP = 256


def behold(
    field: CloudField,
    camera: Optional[Camera] = None,
    *,
    spp: int = DEFAULT_SPP,
    size: Tuple[int, int] = DEFAULT_SIZE,
    sun_azimuth: float = DEFAULT_SUN_AZIMUTH,
    sun_elevation: float = DEFAULT_SUN_ELEVATION,
    haze: float = DEFAULT_HAZE,
    relative_humidity: Union[float, np.ndarray] = DEFAULT_RELATIVE_HUMIDITY,
    ice_habit: str = scattering.DEFAULT_HABIT,
    ice_roughness: str = scattering.DEFAULT_ROUGHNESS,
    ocean: bool = True,
    wind_speed: float = DEFAULT_WIND_SPEED,
    periodic: bool = False,
    nest: Optional[CloudField] = None,
    peak_share: float = scattering.PEAK_SHARE,
    seed: int = 0,
    progress: Optional[Callable[[float, float], None]] = None,
    verbose: bool = False,
) -> RadianceImage:
    """Path trace a cloud field.

    Parameters
    ----------
    field : CloudField
        Loaded cloud field (see :func:`cloudyview.load`).
    camera : Camera, optional
        Viewpoint; Camera() when omitted. Position is in relative
        coordinates, where z = -1 is the sea.
    spp : int
        Samples per pixel: light paths traced from each. Noise falls as one
        over its square root.
    size : (width, height)
        Image size in pixels.
    sun_azimuth, sun_elevation : float
        Sun direction in degrees: a meteorological bearing (0 north, 90
        east) and the angle above the horizon.
    haze : float
        The extinction of dry haze at the ground (m^-1); 0 for none.
    relative_humidity : float or ndarray
        From 0 to 1: one number for the whole atmosphere, or an
        (nx, ny, nz) array on the field's grid. Haze thickens with it.
    ice_habit, ice_roughness : str
        The ice crystals: scattering.HABITS and scattering.ROUGHNESS.
    ocean : bool
        The sea at z = 0. Without it nothing is there, and it is black.
    wind_speed : float
        The wind over the sea (m/s), which roughens it.
    periodic : bool
        Repeat the field without end in x and y. Its sides must be a multiple
        of 4 cells.
    nest : CloudField, optional
        A finer field that lies inside this one, by the metres of both: where
        it is, it is rendered in this one's place. Its cloud scatters with
        this field's share of ice there.
    peak_share : float
        The share of each scattering in cloud that shadow rays take as
        straight on, the narrow forward peak. 0 traces the peak whole, which
        takes hundreds of times the samples for the same noise; the default
        is within 1 % of that in a uniform slab of any thickness.
    seed : int
        Another seed gives another sample of the noise.
    progress : callable, optional
        Called as progress(share_done, seconds) while it runs.
    verbose : bool
        Print what is being rendered.

    Returns
    -------
    RadianceImage
        Radiance per pixel and colour channel, with the standard error of
        each pixel's luminance (PathTraceResult.luminance_se). Over many
        renders it is the error, but one render's can be too small where a
        rare bright path (a forward-peak firefly, the sun's glint) has not
        been drawn yet, and the fewer the samples, the more often: on
        TWP-ICE's default view, 1.8 % of pixels lay beyond three of their
        errors at 64 samples, 0.76 % at 256 and 0.37 % at 4096, where a
        normal error puts 0.27 %. Where that matters, the error is the
        scatter over renders with different seeds.
    """
    if camera is None:
        camera = Camera()
    if int(spp) != spp or spp < 1:
        raise ValueError(f"spp is a whole number, 1 or more; got {spp}")
    spp = int(spp)

    level, fine = field_pair(field, nest, verbose=verbose)
    volume, humidity = scene.cloud(field, level, relative_humidity)
    result = trace_volume(
        volume, camera, spp=spp,
        size=size, sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
        air=Air(haze_dry=haze, relative_humidity=humidity),
        ice_habit=ice_habit, ice_roughness=ice_roughness, ocean=ocean,
        wind_speed=wind_speed, periodic=periodic,
        nest=fine, peak_share=peak_share, seed=seed, progress=progress,
        verbose=verbose)
    return RadianceImage(result.mean, result.luminance_se, scene.metadata(
        "behold", field, camera, sun_azimuth=sun_azimuth,
        sun_elevation=sun_elevation, haze=haze,
        relative_humidity=relative_humidity,
        ice=None if volume.ice is None else (ice_habit, ice_roughness),
        rain=volume.rain is not None,
        periodic=periodic, nest=nest, spp=spp, seed=int(seed),
        ocean=bool(ocean),
        wind_speed=float(wind_speed) if ocean else None,
        peak_share=float(peak_share), seconds=round(result.seconds, 2)))


def trace_volume(volume: tuple, camera: Camera, *, spp: int,
                 size: Tuple[int, int], sun_azimuth: float,
                 sun_elevation: float, air: Air,
                 ice_habit: str = scattering.DEFAULT_HABIT,
                 ice_roughness: str = scattering.DEFAULT_ROUGHNESS,
                 ocean: bool = True, wind_speed: float = DEFAULT_WIND_SPEED,
                 periodic: bool = False, nest=None,
                 peak_share: float = scattering.PEAK_SHARE, seed: int = 0,
                 progress: Optional[Callable[[float, float], None]] = None,
                 verbose: bool = False):
    """behold()'s tracing (a PathTraceResult) of an extinction field as the
    GPU holds it (scene.Volume's members), as held.Held takes one; `nest` a
    finer one inside it (PathTracer.upload_volume's)."""
    from .soar.pathtracer import PathTracer

    volume = scene.Volume(*volume)
    width, height = (int(n) for n in size)
    tracer = PathTracer(periodic=periodic)
    tracer.upload_volume(volume.sigma, ice_fraction=volume.ice,
                         rain_fraction=volume.rain, z_levels=volume.z_levels,
                         nest=nest, box=(volume.bmin, volume.bmax))
    tracer.set_phase(
        scattering.liquid(),
        None if volume.ice is None else scattering.ice(ice_habit, ice_roughness),
        None if volume.rain is None else scattering.rain(),
        peak_share=peak_share)

    sea = {}
    if ocean:
        meta = surface_meta("ocean")
        sea = dict(ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE,
                   ocean_fif_dx=surface_cell_m("ocean", meta),
                   ocean_tile_extent=float(meta["tile_extent_m"]),
                   ocean_max_lod=int(meta["mips"]) - 1)
    state = SceneState(bmin=[float(v) for v in volume.bmin],
                       bmax=[float(v) for v in volume.bmax],
                       periodic=periodic, ocean_enabled=ocean, **sea,
                       **({} if nest is None else dict(
                           nested=True, nest_bmin=[float(v) for v in nest.bmin],
                           nest_bmax=[float(v) for v in nest.bmax])))
    view = scene.view_of(camera, volume.bmin, volume.bmax, (width, height),
                         sun_azimuth, sun_elevation)
    if verbose:
        position = np.asarray(view.camera_position)
        inside = "" if nest is None else f" with {nest.sigma.shape} inside it"
        print(f"  Grid {volume.sigma.shape}{inside}, camera at "
              f"{np.round(position / 1e3, 2)} km; {width} x {height} pixels, "
              f"{spp} samples each")

    asked = width * height * spp
    result = tracer.render(
        state, view, spp=spp, air=air, wind_speed=wind_speed if ocean else None,
        seed=seed, progress=None if progress is None else
        lambda done, resting, seconds: progress(done / asked, seconds))
    if result.violations:
        raise RuntimeError(
            f"{result.violations} reads of the cloud were above the bound "
            f"they are sampled against, so the picture would be wrong there; "
            f"the first: {result.violation}")
    if not result.complete:
        raise RuntimeError("the render ended before every pixel was done")
    return result


def main(filename: str, output: Optional[str] = None, radiance: bool = False,
         camera: Optional[dict] = None, load: Optional[dict] = None,
         picture: Optional[argparse.Namespace] = None,
         nest_group: Optional[str] = None, **options) -> None:
    """The behold command: load a file, trace it, write the results."""
    options = {k: v for k, v in options.items() if v is not None}
    scene.run("behold", lambda field, nest, cam: behold(
        field, cam, nest=nest, progress=scene.progress_line(), verbose=True,
        **options), filename, output, radiance, camera, load, picture,
        nest_group)


def cli(argv=None) -> None:
    """Command-line interface for behold."""
    from .develop import add_picture_arguments

    parser = argparse.ArgumentParser(
        prog="behold", formatter_class=CloudyViewHelpFormatter,
        description="Path trace a cloud field on the GPU: droplets, ice, "
                    "air, haze and sea, in colour.",
        epilog=dedent(
            """
            What `behold` does:
              1. Loads a 3D cloud field from NetCDF.
              2. Follows `--spp` light paths back from every pixel.
              3. Writes a picture, `behold_<input-stem>.png`, and with
                 `--radiance` the radiance it was made from, as `.npz`.
                 `develop` makes more pictures from that file, at other
                 exposures, without tracing again.
            """
        ).strip() + "\n\n" + scene.CONVENTIONS_HELP + "\n\n" + dedent(
            """
            Examples:
              behold cloud.nc
              behold cloud.nc --spp 2048 --size 1920 1080 --radiance
              develop behold_cloud.npz --exposure 0.5
            """
        ).strip() + "\n\n" + DATA_SELECTION_HELP)
    scene.add_file_arguments(parser)
    parser.add_argument("--spp", type=int, default=DEFAULT_SPP,
                        help="samples per pixel")
    scene.add_size_argument(parser)
    parser.add_argument("--seed", type=int, default=0,
                        help="another seed gives another sample of the noise")
    scene.add_camera_and_sun_arguments(parser)
    world = parser.add_argument_group("air, ice and sea")
    scene.add_air_and_ice_arguments(world)
    scene.add_sea_arguments(world)
    scene.add_periodic_argument(world)
    scene.add_nest_argument(world)
    add_picture_arguments(parser)
    add_dataset_selection_arguments(parser)

    args = parser.parse_args(argv)
    main(args.filename, args.output, radiance=args.radiance,
         camera=scene.camera_arguments(args),
         load=dataset_selection_kwargs(args), picture=args,
         spp=args.spp, size=args.size and tuple(args.size), seed=args.seed,
         sun_azimuth=args.sun_azimuth, sun_elevation=args.sun_elevation,
         haze=args.haze, relative_humidity=args.relative_humidity,
         ice_habit=args.ice_habit, ice_roughness=args.ice_roughness,
         ocean=not args.no_ocean, wind_speed=args.wind_speed,
         periodic=args.periodic, nest_group=args.nest_group)


if __name__ == "__main__":
    cli()
