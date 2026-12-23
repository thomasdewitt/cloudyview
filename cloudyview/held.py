"""A cloud field on the GPU, as the bake, the quick light and the march read
it: what glimpse and witness keep between calls.

One field is held at a time (held_for), so more pictures of it, or another
light for it, do not upload it again, and the two renderers share the copy:
on Utah's field it is about 11 GB of the GPU's memory. release() lets it go.
"""

from __future__ import annotations

import gc
import math
import weakref
from typing import Optional, Tuple

from . import scattering, scene
from .atmosphere import Air
from .field import CloudField
from .glimpse import field_pair
from .radiance import SUN_IRRADIANCE
from .soar.lightbake import BakedLight, FieldOnDevice, LightBaker
from .soar.lightmarch import TAU_DIVISOR, LightMarcher
from .soar.nightcity import NightCity
from .soar.quicklight import QuickLight
from .soar.tiers import grid_divisor


class Held:
    """One field on the GPU, and the march of the last light used on it."""

    def __init__(self, field: Optional[CloudField], periodic: bool,
                 verbose: bool, volume: Optional[tuple] = None,
                 nest: Optional[CloudField] = None):
        """Of `field`, with a finer one inside it or without; or of `volume`
        (sigma, ice share or None, bmin, bmax, z_levels or None): an
        extinction field as the GPU holds it. (A nest's own ice scatters as
        the ice of the coarser field about it.)"""
        self.nest = lambda: None
        fine = None
        if nest is not None:
            if field is None:
                raise ValueError("a nest lies inside a CloudField, not a volume")
            self.nest = weakref.ref(nest)
        if field is not None:
            level, fine = field_pair(field, nest, verbose=verbose)
            sigma, share, _ = scene.cloud(field, level,
                                          scene.DEFAULT_RELATIVE_HUMIDITY)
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
                                    z_levels=z_levels, nest=fine)
        self.baker = LightBaker(self.device)
        # The quick light's programs, the day's and the night's, and the
        # city's, each made for its first picture.
        self.quick = {}
        self.city: Optional[NightCity] = None
        # The light the march is of: the baked one, or what a quick one was
        # asked for.
        self.light = None
        self.march: Optional[LightMarcher] = None

    def holds(self, field: CloudField, periodic: bool,
              nest: Optional[CloudField] = None) -> bool:
        return (self.field() is field and self.nest() is nest
                and self.device.nested == (nest is not None)
                and self.periodic == bool(periodic))

    def margin(self, sun_elevation: float) -> float:
        """The clear air a light keeps about an open field on every side
        (m), as far as its box's top casts its shadow; none about a tiled
        one."""
        if self.periodic:
            return 0.0
        return self.bmax[2] / math.tan(math.radians(sun_elevation))

    def march_of(self, light: BakedLight, liquid, ice) -> LightMarcher:
        """The march of `light`, built when it is not the last one's. The grid
        of the optical depth toward the sun has the outer field's voxels, so
        where there is a nest it is as fine as fits: at half, a nest of 4
        times finer voxels was 20 % (rms) off behold and at full 8 %, the
        fine field alone 6 % (benchmarking/2026-12-23-nested-light)."""
        if self.light is not light:
            self.light, self.march = None, None
            self.march = LightMarcher(
                self.baker, light, liquid=liquid, ice=ice,
                tau_divisor=(grid_divisor("fit", math.prod(self.shape))
                             if self.device.nested else TAU_DIVISOR))
            self.light = light
        return self.march

    def quick_march(self, *, sun_azimuth: float, sun_elevation: float,
                    haze: float, ice: Optional[Tuple[str, str]],
                    wind_speed: float = scene.DEFAULT_WIND_SPEED,
                    tau_divisor: int = TAU_DIVISOR) -> LightMarcher:
        """The march of a light made without photons (soar/quicklight.py),
        for this sun, this dry haze at the ground (m^-1) and these crystals
        (phases()) over the sea: made when it is not the last one's."""
        return self._quick_march(
            False, (float(haze), float(wind_speed)), sun_azimuth, sun_elevation,
            ice, tau_divisor, lambda quick, liquid, crystals: quick.outline(
                sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
                sun_irradiance=SUN_IRRADIANCE, liquid=liquid, ice=crystals,
                air=Air(haze_dry=haze, relative_humidity=(
                    scene.DEFAULT_RELATIVE_HUMIDITY)),
                wind_speed=wind_speed, margin=self.margin(sun_elevation)))

    def night_march(self, *, moon_azimuth: float, moon_elevation: float,
                    ice: Optional[Tuple[str, str]],
                    tau_divisor: int = TAU_DIVISOR) -> LightMarcher:
        """The march of the night's light over the city, for this moon: made
        when it is not the last one's. It is the same wherever the city
        lies."""
        return self._quick_march(
            True, (), moon_azimuth, moon_elevation, ice, tau_divisor,
            lambda quick, liquid, crystals: quick.night_outline(
                moon_azimuth=moon_azimuth, moon_elevation=moon_elevation,
                liquid=liquid, ice=crystals))

    def _quick_march(self, night: bool, more: tuple, azimuth: float,
                     elevation: float, ice, tau_divisor: int,
                     outline) -> LightMarcher:
        asked = (night, *more, float(azimuth), float(elevation), ice,
                 int(tau_divisor))
        if self.light != asked:
            self.light, self.march = None, None
            if night not in self.quick:
                self.quick[night] = QuickLight(self.baker, night=night)
            quick = self.quick[night]
            liquid, crystals = phases(self.has_ice, ice)
            light = outline(quick, liquid, crystals)
            march = LightMarcher(self.baker, light, liquid=liquid,
                                 ice=crystals, tau_divisor=tau_divisor,
                                 lit=False)
            march.take(quick.fill(light, march, liquid=liquid, ice=crystals))
            self.light, self.march = asked, march
        return self.march

    def night_city(self) -> NightCity:
        """The city under the field."""
        if self.city is None:
            self.city = NightCity(self.device)
        return self.city


# The field held between calls (release()).
_held: Optional[Held] = None


def held_for(field: CloudField, periodic: bool, verbose: bool,
             nest: Optional[CloudField] = None) -> Held:
    """`field`, with `nest` inside it or alone, on the GPU: the copy held, or a
    new one in its place."""
    global _held
    if _held is not None and _held.holds(field, periodic, nest):
        return _held
    release()
    _held = Held(field, periodic, verbose, nest=nest)
    return _held


def release() -> None:
    """Let go of the copy of the field, and of the last light's march, that
    glimpse, witness and bake keep on the GPU between calls. The next call
    uploads its field again."""
    global _held
    _held = None
    gc.collect()


def phases(has_ice: bool, ice: Optional[Tuple[str, str]]):
    """What the cloud scatters with: the droplets' phase function, and the
    ice's where the field has ice."""
    liquid = scattering.liquid()
    if not has_ice:
        return liquid, None
    if ice is None:
        raise ValueError("the field has ice, and no crystals are named for it")
    return liquid, scattering.ice(*ice)
