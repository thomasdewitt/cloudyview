"""What behold and witness share: the cloud as their GPU programs take it,
the air's defaults, where the camera stands, the metadata both write, the
progress line, and the command line's common arguments and its run.

Both render radiance in W m^-2 sr^-1 um^-1 (radiance.py) from the same
field, camera and sun, and take their arguments under the same names and
defaults wherever those mean the same thing.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import ice_share, optical_depth, scattering
from .camera import Camera
from .field import CloudField, load as _load_field
from .glimpse import RE_LIQUID_UM
from .radiance import RadianceImage
from .soar.uniforms import (
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    ViewState,
    camera_world_origin,
)

DEFAULT_SIZE = (960, 640)

# The haze when none is given: H_d, the extinction of dry haze at the ground
# (m^-1), and the relative humidity of the whole atmosphere. Together, an
# optical depth from the ground to space of 0.14.
DEFAULT_HAZE = 5e-5
DEFAULT_RELATIVE_HUMIDITY = 0.8
# The wind over the sea (m/s), which sets the slopes of its small waves.
DEFAULT_WIND_SPEED = 5.0

CONVENTIONS_HELP = """\
Camera and sun conventions:
  - Coordinates are meteorological: +x east, +y north, +z up.
  - `--camera-position` is relative: x and y reach the domain's
    edges at -1 and 1; z is -1 at the sea and 1 at the top of the
    cloud field.
  - Azimuths are bearings: 0 north, 90 east."""


def cloud(field: CloudField, level, humidity,
          per: int = ice_share.VOXELS_PER_VALUE):
    """The cloud on the field's own levels, cropped as `level` is: its
    extinction, the ice's share of it (ice_share.ice_share: one value per
    `per`^3 voxels; None where the cloud is all liquid), and the humidity, a
    number or a field."""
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

    def read(i0, i1):
        # The ice's part: the extinction less the droplets', held within
        # [0, sigma], since sigma is the extinction as stored and the
        # droplets' is computed again here.
        total = np.asarray(sigma[i0:i1], np.float64)
        liquid = optical_depth.compute_extinction_field(
            field.lwc[i0:i1, :, band], z[band], re=RE_LIQUID_UM)
        return total, np.clip(total - liquid, 0.0, total)

    sums = ice_share.block_sums(read, sigma.shape, per)
    if not sums[1].any():
        return sigma, None, humidity
    return sigma, ice_share.share_of_sums(*sums), humidity


def view_of(camera: Camera, bmin, bmax, size, sun_azimuth: float,
            sun_elevation: float) -> ViewState:
    """The view from `camera`, whose position is relative to the box
    (bmin, bmax), at `size` (width, height) pixels, under the sun."""
    width, height = (int(n) for n in size)
    position = camera_world_origin(camera.position, bmin, bmax)
    return ViewState(
        camera_position=[float(v) for v in position], azimuth=camera.azimuth,
        elevation=camera.elevation, fov=camera.fov,
        output_size=(width, height), render_size=(width, height),
        sun_azimuth=sun_azimuth, sun_elevation=sun_elevation)


def metadata(renderer: str, field: CloudField, camera: Camera, *,
             sun_azimuth: float, sun_elevation: float, haze: float,
             relative_humidity, ice, periodic: bool, **own) -> dict:
    """The metadata behold and witness both record, then the renderer's
    own. `ice` is None for a field without ice, else (habit, roughness)."""
    return {
        "renderer": renderer,
        "source": field.source,
        "camera": {"position": list(camera.position),
                   "azimuth": camera.azimuth, "elevation": camera.elevation,
                   "fov": camera.fov},
        "sun": {"azimuth": float(sun_azimuth),
                "elevation": float(sun_elevation)},
        "haze": float(haze),
        "relative_humidity": (float(relative_humidity)
                              if np.ndim(relative_humidity) == 0 else "field"),
        "ice": None if ice is None else list(ice),
        "periodic": bool(periodic),
        **own}


def progress_line(what: str = ""):
    """A progress bar on one line of the terminal, or nothing where the
    output is not a terminal. `what` names the step in front of the bar."""
    if not sys.stderr.isatty():
        return None

    def show(done, seconds):
        left = seconds * (1 - done) / done if done > 0 else float("nan")
        bar = "#" * int(30 * done)
        print(f"\r  {what}[{bar:<30}] {100 * done:5.1f}%  {seconds:5.0f} s, "
              f"about {left:.0f} s left   ", end="" if done < 1 else "\n",
              file=sys.stderr, flush=True)
    return show


def run(name: str, render: Callable[[CloudField, Camera], RadianceImage],
        filename: str, output: Optional[str], radiance: bool,
        camera: Optional[dict], load: Optional[dict],
        picture: Optional[argparse.Namespace]) -> None:
    """A command's run: load the file, render it with `render(field,
    camera)`, and write `<name>_<input-stem>.png` in the folder `output`, or
    the picture `output` itself where that ends in .png, and with `radiance`
    the radiance beside it as .npz. Arguments that are None
    were not given and are left to the library's defaults."""
    from .develop import write_picture

    start = time.perf_counter()
    print(f"CloudyView {name.capitalize()}: {filename}")
    field = _load_field(filename, **{k: v for k, v in (load or {}).items()
                                     if v is not None})
    camera = Camera(**{k: v for k, v in (camera or {}).items()
                       if v is not None})
    view = render(field, camera)
    png = Path(output) if output else Path(".")
    if png.suffix != ".png":
        png = png / f"{name}_{Path(filename).stem}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    if radiance:
        print(f"  Saved: {view.save(png.with_name(png.name[:-4] + '.npz'))}")
    write_picture(view, png, picture)
    print(f"  Complete ({time.perf_counter() - start:.1f} s)")


# The command line's common arguments, in the order behold's help shows
# them; each command adds its own between.

def add_file_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("filename", help="Path to the input NetCDF file")
    parser.add_argument("--output", "-o",
                        help="folder to write to, or the picture's own name, "
                             "ending in .png (default: here)")
    parser.add_argument("--radiance", action="store_true",
                        help="also save the radiance, for `develop`")


def add_size_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", type=int, nargs=2,
                        metavar=("WIDTH", "HEIGHT"),
                        help=f"image size in pixels (default: "
                             f"{DEFAULT_SIZE[0]} {DEFAULT_SIZE[1]})")


def add_camera_and_sun_arguments(parser: argparse.ArgumentParser,
                                 sun_default=True) -> None:
    """The camera and the sun. With `sun_default` False the sun's flags
    default to None (a command that may take its sun from elsewhere)."""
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
    if sun_default:
        scene.add_argument("--sun-azimuth", type=float,
                           default=DEFAULT_SUN_AZIMUTH,
                           help="bearing, degrees")
        scene.add_argument("--sun-elevation", type=float,
                           default=DEFAULT_SUN_ELEVATION,
                           help="degrees above the horizon")
    else:
        scene.add_argument("--sun-azimuth", type=float,
                           help=f"bearing, degrees (default: "
                                f"{DEFAULT_SUN_AZIMUTH:g})")
        scene.add_argument("--sun-elevation", type=float,
                           help=f"degrees above the horizon (default: "
                                f"{DEFAULT_SUN_ELEVATION:g})")


def add_air_and_ice_arguments(group, defaults=True) -> None:
    """The air and the ice, in `group`. With `defaults` False they default
    to None, and the help says the default instead."""
    def default(value, text):
        if defaults:
            return {"default": value, "help": text}
        return {"help": f"{text} (default: {value})"}

    group.add_argument("--haze", type=float, **default(
        DEFAULT_HAZE, "extinction of dry haze at the ground, per metre"))
    group.add_argument("--relative-humidity", type=float, **default(
        DEFAULT_RELATIVE_HUMIDITY, "0 to 1; haze thickens with it"))
    group.add_argument("--ice-habit", choices=list(scattering.HABITS),
                       **default(scattering.DEFAULT_HABIT,
                                 "the shape of the ice crystals"))
    group.add_argument("--ice-roughness", choices=list(scattering.ROUGHNESS),
                       **default(scattering.DEFAULT_ROUGHNESS,
                                 "their surface; smooth ones make halos"))


def add_sea_arguments(group, defaults=True) -> None:
    """--no-ocean and --wind-speed. With `defaults` False the wind defaults
    to None, and the help says the default instead."""
    group.add_argument("--no-ocean", action="store_true",
                       help="black below, in place of the sea")
    group.add_argument(
        "--wind-speed", type=float,
        default=DEFAULT_WIND_SPEED if defaults else None,
        help="over the sea, m/s" + (
            "" if defaults else f" (default: {DEFAULT_WIND_SPEED:g})"))


def add_periodic_argument(group, default=False) -> None:
    """--periodic; `default` None leaves it None when not given."""
    group.add_argument("--periodic", action="store_true", default=default,
                       help="repeat the field without end in x and y")


def camera_arguments(args: argparse.Namespace) -> dict:
    """The Camera's keywords from the parsed camera flags."""
    return dict(position=args.camera_position, azimuth=args.camera_azimuth,
                elevation=args.camera_elevation, fov=args.fov)
