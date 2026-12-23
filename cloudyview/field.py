"""CloudField: the in-memory cloud volume handed to the render functions.

`load()` is the library entry point for getting data into CloudyView:

    import cloudyview as cv
    field = cv.load("cloud.nc")                       # autodetect qc + qi
    field = cv.load("..._QC_0000000600.nc",
                    ice="..._QI_0000000600.nc")       # SAM LPT split files
    field = cv.load("cloud.nc", liquid_water_var="QC")  # explicit overrides

All validation and variable/coordinate inference lives in
``io.load_and_validate``; this module only shapes the result into a
:class:`CloudField`.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Union
from pathlib import Path

import numpy as np

from . import io

logger = logging.getLogger(__name__)


@dataclass
class CloudField:
    """A single-timestep 3D cloud water field on a regular (x, y, z) grid.

    Attributes
    ----------
    lwc : ndarray (nx, ny, nz), float32
        Liquid water content in g/kg, dims standardized to (x, y, z).
    iwc : ndarray (nx, ny, nz), float32, or None
        Ice water content in g/kg, or None when the source has no ice.
    rwc : ndarray (nx, ny, nz), float32, or None
        Rain water content in g/kg, or None when the source has no rain.
    x, y, z : ndarray, 1D
        Cell-center coordinates in meters (dtype preserved from the source).
    source : str or None
        Path of the file the liquid water came from.
    ice_source : str or None
        Path of the separate ice file, when ice was loaded split-file style.
    liquid_var, ice_var, rain_var : str or None
        Variable names the data came from (e.g. "QC", "QI").
    liquid_group, ice_group : str or None
        NetCDF groups the data was read from; None means the root group.
        Kept so a caller can name this exact field again on a command line
        (soar's behold hand-off does), which a file of several groups needs.
    """

    lwc: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    iwc: Optional[np.ndarray] = None
    source: Optional[str] = None
    ice_source: Optional[str] = None
    liquid_var: Optional[str] = None
    ice_var: Optional[str] = None
    liquid_group: Optional[str] = None
    ice_group: Optional[str] = None
    rwc: Optional[np.ndarray] = None
    rain_var: Optional[str] = None

    def __post_init__(self):
        self.lwc = self._checked_condensate("lwc", self.lwc)
        if self.lwc.ndim != 3:
            raise ValueError(
                f"lwc must be 3D (x, y, z); got shape {self.lwc.shape}."
            )
        for name in ("iwc", "rwc"):
            if getattr(self, name) is None:
                continue
            water = self._checked_condensate(name, getattr(self, name))
            if water.shape != self.lwc.shape:
                raise ValueError(
                    f"{name} shape must match lwc shape; "
                    f"got {name}={water.shape}, lwc={self.lwc.shape}."
                )
            setattr(self, name, water)
        for axis, (name, coord, n) in enumerate(
            (("x", self.x, self.lwc.shape[0]),
             ("y", self.y, self.lwc.shape[1]),
             ("z", self.z, self.lwc.shape[2]))
        ):
            coord = np.asarray(coord)
            if coord.ndim != 1 or coord.size != n:
                raise ValueError(
                    f"{name} coordinate must be 1D with length {n}; "
                    f"got shape {coord.shape}."
                )
            if not np.isfinite(coord).all():
                raise ValueError(
                    f"{name} coordinate contains non-finite values."
                )
            if coord.size > 1 and np.all(np.diff(coord) < 0):
                coord = coord[::-1].copy()
                for water in ("lwc", "iwc", "rwc"):
                    if getattr(self, water) is not None:
                        setattr(self, water, np.flip(getattr(self, water),
                                                     axis=axis).copy())
            # After any flip: strictly ascending, or the voxels do not have
            # a defined place in space. An unsorted, folded or repeated
            # coordinate renders a spatially scrambled field that still
            # looks like a cloud, which is worse than an error.
            if coord.size > 1 and not np.all(np.diff(coord) > 0):
                raise ValueError(
                    f"{name} coordinate must be strictly monotonic; it is "
                    "neither ascending nor descending, so the grid has no "
                    "defined spatial order."
                )
            setattr(self, name, coord)

    @staticmethod
    def _checked_condensate(name: str, values) -> np.ndarray:
        """float32 copy with the value policy io.load applies at load time.

        Fields built in memory get the same contract as loaded ones: any
        non-finite value raises (there is no fill declaration to excuse it
        here), and negative condensate — normal LES numerics — clamps to
        zero, loudly.
        """
        given = values
        values = np.asarray(given, dtype=np.float32)
        finite = np.isfinite(values)
        if not finite.all():
            raise ValueError(
                f"{name} has {int((~finite).sum())} non-finite value(s)."
            )
        del finite
        negative = values < 0
        if negative.any():
            logger.warning(
                "Clamped %d negative value(s) in %s to zero (most "
                "negative: %g).", int(negative.sum()), name,
                float(values.min()))
            # Clamped in place, in a copy only where asarray made none (the
            # caller's array is never written): at most one copy of the
            # field, where np.where(...).astype(...) made two. The same
            # values: +0.0 where negative, everything else as it was.
            if np.may_share_memory(values, given):
                values = values.copy()
            values[negative] = 0.0
        return values

    @property
    def shape(self) -> tuple:
        """(nx, ny, nz) grid shape."""
        return self.lwc.shape

    def __repr__(self) -> str:
        nx, ny, nz = self.lwc.shape
        ice = self.ice_var or ("yes" if self.iwc is not None else "none")
        src = Path(self.source).name if self.source else "in-memory"
        rain = self.rain_var or ("yes" if self.rwc is not None else "none")
        return (f"CloudField({nx}x{ny}x{nz}, liquid={self.liquid_var or 'lwc'}, "
                f"ice={ice}, rain={rain}, source={src})")


def load(
    filepath: Union[str, Path],
    ice: Optional[Union[str, Path]] = None,
    *,
    liquid_water_var: Optional[str] = None,
    ice_water_var: Optional[str] = None,
    dataset_group: Optional[str] = None,
    liquid_water_group: Optional[str] = None,
    ice_water_group: Optional[str] = None,
    coords_group: Optional[str] = None,
    x_coord_name: Optional[str] = None,
    y_coord_name: Optional[str] = None,
    z_coord_name: Optional[str] = None,
    x_dim: Optional[str] = None,
    y_dim: Optional[str] = None,
    z_dim: Optional[str] = None,
    fallback_units: Optional[str] = None,
    fallback_ice_units: Optional[str] = None,
    fallback_coord_units: Optional[str] = None,
    grid_spacing: Optional[dict] = None,
    z_first: Optional[str] = None,
    timestep: Optional[int] = None,
    no_ice: bool = False,
    rain_water_var: Optional[str] = None,
    no_rain: bool = False,
    coarsen: Optional[int] = None,
    stage_callback: Optional[Callable[[str], None]] = None,
) -> CloudField:
    """Load a cloud field from NetCDF into a :class:`CloudField`.

    Parameters
    ----------
    filepath : str or Path
        NetCDF file with the liquid water variable (and, unless `ice` is
        given, optionally the ice water variable).
    ice : str or Path, optional
        Second NetCDF file containing the ice water variable, for output
        that writes one variable per file (SAM LPT style). When given, the
        ice variable is required in that file.
    liquid_water_var, ice_water_var : str, optional
        Explicit variable-name overrides (autodetected otherwise).
    dataset_group, liquid_water_group, ice_water_group, coords_group : str, optional
        NetCDF group overrides for variable/coordinate lookup.
    x_coord_name, y_coord_name, z_coord_name : str, optional
        Explicit coordinate variable names.
    x_dim, y_dim, z_dim : str, optional
        Explicit dimension names for the x/y/z axes.
    fallback_units : str, optional
        Units to assume for condensate variables whose 'units' attribute is
        missing or empty ('g/kg' or 'kg/kg'). Without it a missing
        attribute stays an error.
    fallback_ice_units : str, optional
        Same, for the ice variable specifically; falls back to
        `fallback_units` when not given.
    fallback_coord_units : str or dict, optional
        'm' or 'km': units to assume for a spatial coordinate whose units
        attribute is present but unrecognized. Without it an
        unrecognized units string stays an error. By axis, as 'x=km,z=m' or
        {'x': 'km'}, it also speaks for a coordinate with no units attribute,
        which is else taken to be in metres.
    timestep : int, optional
        Which step to take from a multi-timestep file. A multi-step file
        without it is an error; a single-step file needs no choice.
    no_ice : bool, optional
        Skip the ice variable even when one could be inferred.
    rain_water_var : str, optional
        Explicit name of the rain water variable (autodetected otherwise),
        which is looked for beside the liquid water.
    no_rain : bool, optional
        Skip the rain variable even when one could be inferred.
    coarsen : int, optional
        Block-average the field by this factor on every axis, after z is cut
        to its occupied band grown to a multiple of it — the grid soar's
        coarse demo was baked on (see :mod:`cloudyview.coarsen`). None, the
        default, or 1 is the field as read.
    grid_spacing : dict, optional
        {axis: meters} for a regular grid whose file has no coordinate in a
        unit of length on those axes: cells are placed at (i + 0.5) * d,
        uniformly, and the load says so. Refused on an axis with meters.
    z_first : str, optional
        'top' or 'bottom': which end the first vertical level is. Required
        with a z spacing, and only with it.
    stage_callback : callable, optional
        Receives coarse loading stage strings for interactive callers.

    Returns
    -------
    CloudField

    Raises
    ------
    FileNotFoundError
        If a file does not exist.
    ValueError
        If validation fails (dims, units, grid mismatch between files, ...).
    """
    if stage_callback is not None:
        stage_callback("loading file")
    result = io.load_and_validate(
        str(filepath),
        liquid_water_var=liquid_water_var,
        ice_water_var=ice_water_var,
        dataset_group=dataset_group,
        liquid_water_group=liquid_water_group,
        ice_water_group=ice_water_group,
        coords_group=coords_group,
        x_coord_name=x_coord_name,
        y_coord_name=y_coord_name,
        z_coord_name=z_coord_name,
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=z_dim,
        ice_filepath=str(ice) if ice is not None else None,
        fallback_units=fallback_units,
        fallback_ice_units=fallback_ice_units,
        fallback_coord_units=fallback_coord_units,
        grid_spacing=grid_spacing,
        z_first=z_first,
        timestep=timestep,
        no_ice=no_ice,
        rain_water_var=rain_water_var,
        no_rain=no_rain,
    )

    if stage_callback is not None:
        stage_callback("building CloudField")
    iw_data, rw_data = result['ice_water_data'], result['rain_water_data']
    field = CloudField(
        lwc=result['liquid_water_data'].values,
        iwc=iw_data.values if iw_data is not None else None,
        rwc=rw_data.values if rw_data is not None else None,
        x=result['x_coord'],
        y=result['y_coord'],
        z=result['z_coord'],
        source=result.get('filepath', str(filepath)),
        ice_source=result.get('ice_filepath'),
        liquid_var=result.get('liquid_water_var'),
        ice_var=result.get('ice_water_var'),
        rain_var=result.get('rain_water_var'),
        liquid_group=result.get('liquid_water_group'),
        ice_group=result.get('ice_water_group'),
    )
    if coarsen is None:
        return field
    if stage_callback is not None:
        stage_callback(f"coarsening by {coarsen}")
    from .coarsen import coarsened
    return coarsened(field, coarsen)
