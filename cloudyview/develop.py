"""The develop command: a picture from a saved radiance image."""

import argparse
from pathlib import Path

from .cli import CloudyViewHelpFormatter
from .image import (DEFAULT_CONTRAST, DEFAULT_GAMMA, DEFAULT_WHITE_POINT,
                    auto_exposure, save_image, to_image)
from .radiance import load_radiance


def add_picture_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags that turn radiance into a picture, the same for every
    command that writes one."""
    group = parser.add_argument_group("the picture")
    group.add_argument("--exposure", type=float,
                       help="what the light is multiplied by; twice as much "
                            "is one stop brighter (default: set from the "
                            "highlights)")
    group.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                       help="display gamma")
    group.add_argument("--white-point", type=float,
                       default=DEFAULT_WHITE_POINT,
                       help="the exposed light that shows as white")
    group.add_argument("--contrast", type=float, default=DEFAULT_CONTRAST,
                       help="contrast about mid-grey")


def write_picture(view, path, args: argparse.Namespace) -> None:
    """Save `view` as a PNG with the settings add_picture_arguments read."""
    exposure = args.exposure
    if exposure is None:
        exposure = auto_exposure(view, args.white_point)
    save_image(to_image(view, exposure, args.gamma, args.white_point,
                        args.contrast), path)
    print(f"{path}  (exposure {exposure:.3g})")


def cli(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="develop", formatter_class=CloudyViewHelpFormatter,
        description="Make a picture from a radiance image that glimpse, "
                    "witness or behold saved with --radiance.",
        epilog="examples:\n"
               "  develop view.npz\n"
               "  develop view.npz --exposure 0.5 -o dark.png")
    parser.add_argument("radiance", type=Path, help="the .npz file")
    parser.add_argument("-o", "--output", type=Path,
                        help="the PNG to write (default: beside the input)")
    add_picture_arguments(parser)
    args = parser.parse_args(argv)
    write_picture(load_radiance(args.radiance),
                  args.output or args.radiance.with_suffix(".png"), args)


if __name__ == "__main__":
    cli()
