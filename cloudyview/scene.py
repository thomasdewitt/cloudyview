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
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np

from . import ice_share, optical_depth
from .atmosphere import DEFAULT_HAZE, DEFAULT_RELATIVE_HUMIDITY  # noqa: F401
from .camera import Camera
from .cli import OUTPUT_HELP, add_ice_arguments, default_or_help
from .field import CloudField
from .glimpse import RE_LIQUID_UM, load_pair
from .radiance import RadianceImage
from .soar.uniforms import (
    DEFAULT_SUN_AZIMUTH,
    DEFAULT_SUN_ELEVATION,
    ViewState,
    camera_world_origin,
)

DEFAULT_SIZE = (960, 640)

# The wind over the sea (m/s), which sets the slopes of its small waves.
DEFAULT_WIND_SPEED = 5.0

CONVENTIONS_HELP = """\
Camera and sun conventions:
  - Coordinates are meteorological: +x east, +y north, +z up.
  - `--camera-position` is relative: x and y reach the domain's
    edges at -1 and 1; z is -1 at the sea and 1 at the top of the
    cloud field.
  - Azimuths are bearings: 0 north, 90 east."""


class Volume(NamedTuple):
    """An extinction field as the GPU holds it."""
    sigma: np.ndarray                   # (nx, ny, nz), m^-1
    ice: Optional[np.ndarray]           # its share of sigma (ice_share.py)
    bmin: Sequence[float]
    bmax: Sequence[float]
    z_levels: Optional[np.ndarray] = None
    rain: Optional[np.ndarray] = None   # its share, as the ice's


def cloud(field: CloudField, level, humidity,
          per: int = ice_share.VOXELS_PER_VALUE):
    """The cloud on the field's own levels, cropped as `level` is: its
    Volume, with one value of each share per `per`^3 voxels (None for a kind
    there is none of), and the humidity, a number or a field."""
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
    bare = Volume(sigma, None, level.bmin, level.bmax, level.z)
    if field.iwc is None and field.rwc is None:
        return bare, humidity

    def read(i0, i1):
        # The parts lie within [0, sigma], since sigma is the extinction as
        # stored and theirs is computed again here. The ice's is what the
        # droplets and the rain leave.
        total = np.asarray(sigma[i0:i1], np.float64)
        rain = np.zeros_like(total)
        if field.rwc is not None:
            rain = np.minimum(total, optical_depth.rain_extinction(
                field.rwc[i0:i1, :, band] * optical_depth.air_density(z[band])))
        if field.iwc is None:
            return total, rain * 0.0, rain
        liquid = optical_depth.compute_extinction_field(
            field.lwc[i0:i1, :, band], z[band], re=RE_LIQUID_UM)
        return total, np.clip(total - liquid - rain, 0.0, total), rain

    total, *parts = ice_share.block_sums(read, sigma.shape, per)
    ice, rain = (ice_share.share_of_sums(total, part) if part.any() else None
                 for part in parts)
    return bare._replace(ice=ice, rain=rain), humidity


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
             relative_humidity, ice, rain: bool, periodic: bool,
             nest: Optional[CloudField], **own) -> dict:
    """The metadata behold and witness both record, then the renderer's
    own. `ice` is None for a field without ice, else (habit, roughness);
    `rain` says whether it has rain;
    `nest` is the finer field rendered inside it, or None."""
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
        "rain": bool(rain),
        "periodic": bool(periodic),
        "nest": None if nest is None else {"source": nest.source,
                                           "shape": list(nest.shape)},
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


def run(name: str,
        render: Callable[[CloudField, Optional[CloudField], Camera],
                         RadianceImage],
        filename: str, output: Optional[str], radiance: bool,
        camera: Optional[dict], load: Optional[dict],
        picture: Optional[argparse.Namespace],
        nest_group: Optional[str] = None) -> None:
    """A command's run: load the file, and with `nest_group` the finer field
    in that group of it (glimpse.load_pair), render it with `render(field,
    nest or None, camera)`, and write `<name>_<input-stem>.png` where `output` says
    (image.picture_path), and with `radiance` the radiance beside it as .npz. Arguments that are None
    were not given and are left to the library's defaults."""
    from .develop import write_picture
    from .image import picture_path

    start = time.perf_counter()
    print(f"CloudyView {name.capitalize()}: {filename}")
    field, nest = load_pair(filename, nest_group, {
        k: v for k, v in (load or {}).items() if v is not None})
    camera = Camera(**{k: v for k, v in (camera or {}).items()
                       if v is not None})
    view = render(field, nest, camera)
    png = picture_path(output, f"{name}_{Path(filename).stem}")
    if radiance:
        print(f"  Saved: {view.save(png.with_name(png.name[:-4] + '.npz'))}")
    write_picture(view, png, picture)
    print(f"  Complete ({time.perf_counter() - start:.1f} s)")


# The command line's common arguments, in the order behold's help shows
# them; each command adds its own between.

def add_file_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("filename", help="Path to the input NetCDF file")
    parser.add_argument("--output", "-o", help=OUTPUT_HELP)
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
    group.add_argument("--haze", type=float, **default_or_help(
        DEFAULT_HAZE, "extinction of dry haze at the ground, per metre",
        defaults))
    group.add_argument("--relative-humidity", type=float, **default_or_help(
        DEFAULT_RELATIVE_HUMIDITY, "0 to 1; haze thickens with it", defaults))
    add_ice_arguments(group, defaults)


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


def add_nest_argument(group) -> None:
    """--nest-group."""
    group.add_argument("--nest-group", metavar="GROUP",
                       help="NetCDF group of the same file holding a finer "
                            "field, rendered in its place inside the field")


def camera_arguments(args: argparse.Namespace) -> dict:
    """The Camera's keywords from the parsed camera flags."""
    return dict(position=args.camera_position, azimuth=args.camera_azimuth,
                elevation=args.camera_elevation, fov=args.fov)
