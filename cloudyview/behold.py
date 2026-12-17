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
import sys
import time
from pathlib import Path
from textwrap import dedent
from typing import Callable, Optional, Tuple, Union

import numpy as np

from . import optical_depth, scattering
from .atmosphere import Air
from .camera import Camera
from .cli import (
    CloudyViewHelpFormatter,
    DATA_SELECTION_HELP,
    add_dataset_selection_arguments,
    dataset_selection_kwargs,
)
from .field import CloudField, load as _load_field
from .radiance import RadianceImage
from .soar.surfaces import surface_cell_m
from .soar.uniforms import (
    DEFAULT_OCEAN_REFLECTANCE,
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    SceneState,
    ViewState,
    camera_world_origin,
)
from .witness import RE_LIQUID_UM, _field_level, _x_slabs

DEFAULT_SIZE = (960, 640)
DEFAULT_SPP = 256

# The haze when none is given: H_d, the extinction of dry haze at the ground
# (m^-1), and the relative humidity of the whole atmosphere. Together, an
# optical depth from the ground to space of 0.14.
DEFAULT_HAZE = 5e-5
DEFAULT_RELATIVE_HUMIDITY = 0.8
# The wind over the sea (m/s), which sets the slopes of its small waves.
DEFAULT_WIND_SPEED = 5.0


def _cloud(field: CloudField, level, humidity):
    """The cloud on the field's own levels, cropped as `level` is: its
    extinction, the ice's share of it (None where it is all liquid), and the
    humidity, a number or a field."""
    z = np.asarray(field.z)
    inside = np.nonzero((z > level.bmin[2]) & (z < level.bmax[2]))[0]
    band = slice(inside[0], inside[-1] + 1)
    if inside.size != level.sigma.shape[2]:
        raise RuntimeError(
            f"the extinction has {level.sigma.shape[2]} levels and the field "
            f"{inside.size} inside its box")
    sigma = level.sigma
    if np.ndim(humidity):
        humidity = np.asarray(humidity)
        if humidity.shape != field.shape:
            raise ValueError(f"relative_humidity has the field's shape "
                             f"{field.shape}; got {humidity.shape}")
        humidity = np.ascontiguousarray(humidity[..., band])
    if field.iwc is None:
        return sigma, None, humidity
    share = np.zeros(sigma.shape, np.float32)
    for xs in _x_slabs(sigma.shape):
        liquid = optical_depth.compute_extinction_field(
            field.lwc[xs, :, band], z[band], re=RE_LIQUID_UM)
        np.divide(sigma[xs] - liquid, sigma[xs], out=share[xs],
                  where=sigma[xs] > 0, casting="same_kind")
    np.clip(share, 0.0, 1.0, out=share)
    return sigma, share if share.any() else None, humidity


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
    from .soar.pathtracer import PathTracer

    if camera is None:
        camera = Camera()
    if int(spp) != spp or spp < 1:
        raise ValueError(f"spp is a whole number, 1 or more; got {spp}")
    spp, (width, height) = int(spp), (int(n) for n in size)

    level = _field_level(field, "single", verbose=verbose)
    sigma, share, humidity = _cloud(field, level, relative_humidity)
    air = Air(haze_dry=haze, relative_humidity=humidity)

    tracer = PathTracer(periodic=periodic, uneven_levels=level.uneven)
    tracer.upload_volume(sigma, ice_fraction=share)
    tracer.set_phase(
        scattering.liquid(),
        None if share is None else scattering.ice(ice_habit, ice_roughness),
        peak_share=peak_share)

    # Read by no path: the marchers' step sizes, which a scene must state.
    step = min(level.dx)
    sea = {}
    if ocean:
        meta = _sea_tile()
        sea = dict(ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE,
                   ocean_fif_dx=surface_cell_m("ocean", meta),
                   ocean_tile_extent=float(meta["tile_extent_m"]),
                   ocean_max_lod=int(meta["mips"]) - 1)
    state = SceneState(bmin=[float(v) for v in level.bmin],
                       bmax=[float(v) for v in level.bmax],
                       dt_view=step, dt_light=step, periodic=periodic,
                       ocean_enabled=ocean,
                       z_levels=[float(v) for v in level.z], **sea)
    position = camera_world_origin(camera.position, level.bmin, level.bmax)
    view = ViewState(
        camera_position=[float(v) for v in position], azimuth=camera.azimuth,
        elevation=camera.elevation, fov=camera.fov,
        output_size=(width, height), render_size=(width, height),
        sun_azimuth=sun_azimuth, sun_elevation=sun_elevation)
    if verbose:
        print(f"  Grid {sigma.shape}, camera at "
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
    return RadianceImage(result.mean, result.luminance_se, {
        "renderer": "behold",
        "source": field.source,
        "camera": {"position": list(camera.position),
                   "azimuth": camera.azimuth, "elevation": camera.elevation,
                   "fov": camera.fov},
        "sun": {"azimuth": float(sun_azimuth),
                "elevation": float(sun_elevation)},
        "spp": spp, "seed": int(seed), "haze": float(haze),
        "relative_humidity": (float(relative_humidity)
                              if np.ndim(relative_humidity) == 0 else "field"),
        "ice": None if share is None else [ice_habit, ice_roughness],
        "ocean": bool(ocean), "wind_speed": float(wind_speed) if ocean else None,
        "periodic": bool(periodic), "peak_share": float(peak_share),
        "seconds": round(result.seconds, 2)})


def _sea_tile() -> dict:
    import json

    from .soar.surfaces import SURFACE_DIRS
    return json.loads((SURFACE_DIRS["ocean"] / "meta.json").read_text())


def _progress_line():
    """A progress bar on one line of the terminal, or nothing where the
    output is not a terminal."""
    if not sys.stderr.isatty():
        return None

    def show(done, seconds):
        left = seconds * (1 - done) / done if done > 0 else float("nan")
        bar = "#" * int(30 * done)
        print(f"\r  [{bar:<30}] {100 * done:5.1f}%  {seconds:5.0f} s, "
              f"about {left:.0f} s left   ", end="" if done < 1 else "\n",
              file=sys.stderr, flush=True)
    return show


def main(filename: str, output: Optional[str] = None, radiance: bool = False,
         camera: Optional[dict] = None, load: Optional[dict] = None,
         picture: Optional[argparse.Namespace] = None, **options) -> None:
    """The behold command: load a file, trace it, write the results."""
    from .develop import write_picture

    start = time.perf_counter()
    print(f"CloudyView Behold: {filename}")
    field = _load_field(filename, **{k: v for k, v in (load or {}).items()
                                     if v is not None})
    camera = Camera(**{k: v for k, v in (camera or {}).items()
                       if v is not None})
    view = behold(field, camera, progress=_progress_line(), verbose=True,
                  **{k: v for k, v in options.items() if v is not None})
    folder = Path(output) if output else Path(".")
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"behold_{Path(filename).stem}"
    if radiance:
        print(f"  Saved: {view.save(stem.with_name(stem.name + '.npz'))}")
    write_picture(view, stem.with_name(stem.name + ".png"), picture)
    print(f"  Complete ({time.perf_counter() - start:.1f} s)")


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

            Camera and sun conventions:
              - Coordinates are meteorological: +x east, +y north, +z up.
              - `--camera-position` is relative: x and y reach the domain's
                edges at -1 and 1; z is -1 at the sea and 1 at the top of the
                cloud field.
              - Azimuths are bearings: 0 north, 90 east.

            Examples:
              behold cloud.nc
              behold cloud.nc --spp 2048 --size 1920 1080 --radiance
              develop behold_cloud.npz --exposure 0.5
            """
        ).strip() + "\n\n" + DATA_SELECTION_HELP)
    parser.add_argument("filename", help="Path to the input NetCDF file")
    parser.add_argument("--output", help="Folder to write to (default: here)")
    parser.add_argument("--radiance", action="store_true",
                        help="also save the radiance, for `develop`")
    parser.add_argument("--spp", type=int, default=DEFAULT_SPP,
                        help="samples per pixel")
    parser.add_argument("--size", type=int, nargs=2,
                        metavar=("WIDTH", "HEIGHT"),
                        help=f"image size in pixels (default: "
                             f"{DEFAULT_SIZE[0]} {DEFAULT_SIZE[1]})")
    parser.add_argument("--seed", type=int, default=0,
                        help="another seed gives another sample of the noise")

    scene = parser.add_argument_group("camera and sun")
    scene.add_argument("--camera-position", type=float, nargs=3,
                       metavar=("X", "Y", "Z"),
                       help="relative position (default: the domain's centre, "
                            "just above the sea)")
    scene.add_argument("--camera-azimuth", type=float,
                       help=f"bearing, degrees (default: {Camera.azimuth:g})")
    scene.add_argument("--camera-elevation", type=float,
                       help="degrees above the horizon (default: "
                            f"{Camera.elevation:g})")
    scene.add_argument("--fov", type=float,
                       help="horizontal field of view, degrees (default: "
                            f"{Camera.fov:g})")
    scene.add_argument("--sun-azimuth", type=float,
                       default=DEFAULT_SUN_AZIMUTH, help="bearing, degrees")
    scene.add_argument("--sun-elevation", type=float,
                       default=DEFAULT_SUN_ELEVATION,
                       help="degrees above the horizon")

    world = parser.add_argument_group("air, ice and sea")
    world.add_argument("--haze", type=float, default=DEFAULT_HAZE,
                       help="extinction of dry haze at the ground, per metre")
    world.add_argument("--relative-humidity", type=float,
                       default=DEFAULT_RELATIVE_HUMIDITY,
                       help="0 to 1; haze thickens with it")
    world.add_argument("--ice-habit", choices=list(scattering.HABITS),
                       default=scattering.DEFAULT_HABIT,
                       help="the shape of the ice crystals")
    world.add_argument("--ice-roughness", choices=list(scattering.ROUGHNESS),
                       default=scattering.DEFAULT_ROUGHNESS,
                       help="their surface; smooth ones make halos")
    world.add_argument("--no-ocean", action="store_true",
                       help="black below, in place of the sea")
    world.add_argument("--wind-speed", type=float, default=DEFAULT_WIND_SPEED,
                       help="over the sea, m/s")
    world.add_argument("--periodic", action="store_true",
                       help="repeat the field without end in x and y")
    add_picture_arguments(parser)
    add_dataset_selection_arguments(parser)

    args = parser.parse_args(argv)
    main(args.filename, args.output, radiance=args.radiance,
         camera=dict(position=args.camera_position,
                     azimuth=args.camera_azimuth,
                     elevation=args.camera_elevation, fov=args.fov),
         load=dataset_selection_kwargs(args), picture=args,
         spp=args.spp, size=args.size and tuple(args.size), seed=args.seed,
         sun_azimuth=args.sun_azimuth, sun_elevation=args.sun_elevation,
         haze=args.haze, relative_humidity=args.relative_humidity,
         ice_habit=args.ice_habit, ice_roughness=args.ice_roughness,
         ocean=not args.no_ocean, wind_speed=args.wind_speed,
         periodic=args.periodic)


if __name__ == "__main__":
    cli()
