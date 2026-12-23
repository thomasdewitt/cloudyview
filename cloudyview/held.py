"""A cloud field on the GPU, as the bake, the quick light and the march read
it: what glimpse by day and witness keep between calls.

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
from .glimpse import _field_level
from .radiance import SUN_IRRADIANCE
from .soar.lightbake import BakedLight, FieldOnDevice, LightBaker
from .soar.lightmarch import TAU_DIVISOR, LightMarcher
from .soar.quicklight import QuickLight


class Held:
    """One field on the GPU, and the march of the last light used on it."""

    def __init__(self, field: Optional[CloudField], periodic: bool,
                 verbose: bool, volume: Optional[tuple] = None):
        """Of `field`, or of `volume` (sigma, ice share or None, bmin, bmax,
        z_levels or None): an extinction field as the GPU holds it."""
        if field is not None:
            level = _field_level(field, "single", verbose=verbose)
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
                                    z_levels=z_levels)
        self.baker = LightBaker(self.device)
        self.quick: Optional[QuickLight] = None
        # The light the march is of: the baked one, or what a quick one was
        # asked for.
        self.light = None
        self.march: Optional[LightMarcher] = None

    def holds(self, field: CloudField, periodic: bool) -> bool:
        return self.field() is field and self.periodic == bool(periodic)

    def margin(self, sun_elevation: float) -> float:
        """The clear air a light keeps about an open field on every side
        (m), as far as its box's top casts its shadow; none about a tiled
        one."""
        if self.periodic:
            return 0.0
        return self.bmax[2] / math.tan(math.radians(sun_elevation))

    def march_of(self, light: BakedLight, liquid, ice) -> LightMarcher:
        """The march of `light`, built when it is not the last one's."""
        if self.light is not light:
            self.light, self.march = None, None
            self.march = LightMarcher(self.baker, light, liquid=liquid,
                                      ice=ice)
            self.light = light
        return self.march

    def quick_march(self, *, sun_azimuth: float, sun_elevation: float,
                    haze: float, ice: Optional[Tuple[str, str]],
                    wind_speed: float = scene.DEFAULT_WIND_SPEED,
                    tau_divisor: int = TAU_DIVISOR) -> LightMarcher:
        """The march of a light made without photons (soar/quicklight.py),
        for this sun, this dry haze at the ground (m^-1) and these crystals
        (phases()) over the sea: made when it is not the last one's."""
        asked = (float(sun_azimuth), float(sun_elevation), float(haze),
                 ice, float(wind_speed), int(tau_divisor))
        if self.light != asked:
            self.light, self.march = None, None
            if self.quick is None:
                self.quick = QuickLight(self.baker)
            liquid, crystals = phases(self.has_ice, ice)
            light = self.quick.outline(
                sun_azimuth=sun_azimuth, sun_elevation=sun_elevation,
                sun_irradiance=SUN_IRRADIANCE, liquid=liquid, ice=crystals,
                air=Air(haze_dry=haze, relative_humidity=(
                    scene.DEFAULT_RELATIVE_HUMIDITY)),
                wind_speed=wind_speed, margin=self.margin(sun_elevation))
            march = LightMarcher(self.baker, light, liquid=liquid,
                                 ice=crystals, tau_divisor=tau_divisor,
                                 lit=False)
            march.take(self.quick.fill(light, march, liquid=liquid,
                                       ice=crystals))
            self.light, self.march = asked, march
        return self.march


# The field held between calls (release()).
_held: Optional[Held] = None


def held_for(field: CloudField, periodic: bool, verbose: bool) -> Held:
    """`field` on the GPU: the copy held, or a new one in its place."""
    global _held
    if _held is not None and _held.holds(field, periodic):
        return _held
    release()
    _held = Held(field, periodic, verbose)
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
