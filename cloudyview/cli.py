"""What the peek, glimpse, witness, behold and soar commands share: the help
formatter and the flags that say which data in a NetCDF file to read."""

import argparse
from textwrap import dedent

from . import scattering


class CloudyViewHelpFormatter(
    argparse.RawDescriptionHelpFormatter,
    argparse.ArgumentDefaultsHelpFormatter,
):
    """Keeps the epilog's line breaks, and shows an option's default where
    the parser has one. Most options default to None, meaning "the library's
    default", which each help string states itself; for those nothing is
    appended."""

    def _get_help_string(self, action):
        if action.default is None or action.default is False:
            return action.help
        return super()._get_help_string(action)


DATA_SELECTION_HELP = dedent(
    """
    Input dataset selection:
      CloudyView normally auto-detects the liquid water array, optional ice water
      array, and the x/y/z coordinate arrays from common variable names.

      Use the override flags below when:
      - the variables use non-standard names
      - the arrays live inside one or more NetCDF groups
      - the dimensions are named something other than x/y/z, lon/lat/height, etc.
      - the coordinate arrays live in a different group from the cloud variables

      Group rules:
      - `--group` sets the default group for all lookups.
      - `--liquid-water-group`, `--ice-water-group`, and `--coords-group` override
        that default for one specific lookup.
      - Use `/` or omit the flag to refer to the root group.

      Coordinate rules:
      - CloudyView still requires physical x/y/z coordinates. Integer index axes are
        not enough because optical depth and rendering depend on grid spacing.
      - If the dimension names are unusual, pass `--x-dim`, `--y-dim`, and `--z-dim`.
      - If the coordinate variable names are unusual, pass `--x-coord`,
        `--y-coord`, and `--z-coord`.

      Example override patterns:
      - All arrays in one group:
          --group /physics/clouds --liquid-water-var qc_cloud --ice-water-var qi_cloud
      - Variables and coordinates split across groups:
          --liquid-water-group /state/liquid --ice-water-group /state/ice --coords-group /grid
      - Unusual dimension names:
          --x-dim ni --y-dim nj --z-dim nk --x-coord xh --y-coord yh --z-coord zh
    """
).strip()


# What --output takes in every command that writes a picture
# (image.picture_path).
OUTPUT_HELP = ("folder to write to, or the picture's own name, ending in .png "
               "(default: here)")


def add_dataset_selection_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared dataset override flags to a parser."""
    parser.add_argument(
        "--group",
        help="Default NetCDF group for all dataset lookups. Use '/' for the root group.",
    )
    parser.add_argument(
        "--liquid-water-var",
        help="Explicit liquid water variable name. Overrides autodetection.",
    )
    parser.add_argument(
        "--liquid-water-group",
        help="NetCDF group containing the liquid water variable.",
    )
    parser.add_argument(
        "--ice-water-var",
        help="Explicit ice water variable name. Overrides autodetection.",
    )
    parser.add_argument(
        "--ice-water-group",
        help="NetCDF group containing the ice water variable.",
    )
    rain = parser.add_mutually_exclusive_group()
    rain.add_argument(
        "--rain-water-var",
        help="Explicit rain water variable name, in the liquid's group. "
             "Overrides autodetection.",
    )
    rain.add_argument(
        "--no-rain", action="store_true",
        help="Leave the rain out even when its variable could be inferred.",
    )
    parser.add_argument(
        "--coords-group",
        help="NetCDF group containing the x/y/z coordinate arrays.",
    )
    parser.add_argument(
        "--x-coord",
        help="Explicit x-coordinate variable name.",
    )
    parser.add_argument(
        "--y-coord",
        help="Explicit y-coordinate variable name.",
    )
    parser.add_argument(
        "--z-coord",
        help="Explicit z-coordinate variable name.",
    )
    parser.add_argument(
        "--x-dim",
        help="Explicit name of the horizontal east-west dimension.",
    )
    parser.add_argument(
        "--y-dim",
        help="Explicit name of the horizontal north-south dimension.",
    )
    parser.add_argument(
        "--z-dim",
        help="Explicit name of the vertical dimension.",
    )
    parser.add_argument(
        "--timestep", type=int, metavar="N",
        help="Which step to take from a multi-timestep file (0-based). "
             "Required when the file has several; a single-step file needs "
             "no choice.",
    )
    parser.add_argument(
        "--units", choices=["g/kg", "kg/kg", "g/g"],
        help="Units to assume for a condensate variable whose 'units' "
             "attribute is missing or empty. Without it a missing attribute "
             "is an error.",
    )
    parser.add_argument(
        "--ice-units", choices=["g/kg", "kg/kg", "g/g"],
        help="Units to assume for the ice variable specifically, when its "
             "'units' attribute is missing or empty. Falls back to --units "
             "when not given.",
    )
    parser.add_argument(
        "--coord-units", metavar="UNITS",
        help="Units (m or km) to assume for a spatial coordinate whose units "
             "attribute is present but not recognized. Recognized length "
             "units convert on their own; without this flag an unrecognized "
             "units string is an error. By axis, as x=km,z=m, it also "
             "speaks for a coordinate with no units attribute, which is else "
             "taken to be in meters.",
    )
    for axis in ("x", "y", "z"):
        parser.add_argument(
            f"--d{axis}", type=float, metavar="METERS",
            help=f"Grid spacing of the {axis} axis, for a regular grid whose "
                 f"file has no {axis} coordinate in a unit of length (none, "
                 "degrees, a level index). Cells are placed this far apart "
                 "from 0, uniformly. Refused on an axis that has meters of "
                 "its own; a coordinate with no units attribute gives way.",
        )
    parser.add_argument(
        "--z-first", choices=["top", "bottom"],
        help="With --dz: which end the file's first vertical level is. "
             "Required, because a level index does not say which end is the "
             "ground.",
    )
    parser.add_argument(
        "--coarsen", type=int, metavar="N",
        help="Block-average the field by N on every axis, after cutting z "
             "to its occupied band grown to a multiple of N: the grid a "
             "coarse soar demo was baked on, which soar's copied commands "
             "write here. Without it, the field as read.",
    )
    ice = parser.add_mutually_exclusive_group()
    ice.add_argument(
        "--ice-file", "--ice", dest="ice_file", metavar="FILE",
        help="Second NetCDF file containing the ice water variable, for "
             "output that writes one variable per file (SAM LPT style). "
             "The ice variable is then required, in that file only.",
    )
    ice.add_argument(
        "--no-ice", action="store_true",
        help="Render liquid only, skipping the ice variable even when one "
             "could be inferred.",
    )


# The keywords of cloudyview.load() that dataset_selection_kwargs fills.
LOAD_KEYWORDS = (
    "liquid_water_var", "ice_water_var", "dataset_group",
    "liquid_water_group", "ice_water_group", "coords_group",
    "x_coord_name", "y_coord_name", "z_coord_name", "x_dim", "y_dim", "z_dim",
    "timestep", "fallback_units", "fallback_ice_units", "fallback_coord_units",
    "ice", "no_ice", "rain_water_var", "no_rain", "grid_spacing", "z_first",
    "coarsen",
)


def dataset_selection_kwargs(args: argparse.Namespace) -> dict:
    """The parsed dataset flags as cloudyview.load() keywords."""
    return {
        "liquid_water_var": args.liquid_water_var,
        "ice_water_var": args.ice_water_var,
        "dataset_group": args.group,
        "liquid_water_group": args.liquid_water_group,
        "ice_water_group": args.ice_water_group,
        "coords_group": args.coords_group,
        "x_coord_name": args.x_coord,
        "y_coord_name": args.y_coord,
        "z_coord_name": args.z_coord,
        "x_dim": args.x_dim,
        "y_dim": args.y_dim,
        "z_dim": args.z_dim,
        "timestep": args.timestep,
        "fallback_units": args.units,
        "fallback_ice_units": args.ice_units,
        "fallback_coord_units": args.coord_units,
        "ice": args.ice_file,
        "no_ice": args.no_ice,
        "rain_water_var": args.rain_water_var,
        "no_rain": args.no_rain,
        "grid_spacing": {axis: getattr(args, f"d{axis}")
                         for axis in ("x", "y", "z")
                         if getattr(args, f"d{axis}") is not None} or None,
        "z_first": args.z_first,
        "coarsen": args.coarsen,
    }


def default_or_help(value, text, defaults) -> dict:
    """An argument's default and help: the default, or with `defaults` False
    None and the default in the help."""
    if defaults:
        return {"default": value, "help": text}
    return {"help": f"{text} (default: {value})"}


def add_ice_arguments(group, defaults=True) -> None:
    """The ice crystals, in `group` (default_or_help says the defaults)."""
    group.add_argument(
        "--ice-habit", choices=list(scattering.HABITS), **default_or_help(
            scattering.DEFAULT_HABIT, "the shape of the ice crystals",
            defaults))
    group.add_argument(
        "--ice-roughness", choices=list(scattering.ROUGHNESS),
        **default_or_help(
            scattering.DEFAULT_ROUGHNESS,
            "their surface: the smoother, the sharper the halo", defaults))
