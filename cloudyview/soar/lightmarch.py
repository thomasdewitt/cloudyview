"""witness's march: an image of a field from a light bake (lightbake.py), on
the GPU (shader/lightmarch/, whose params.wgsl says what each point gives off).

    field = FieldOnDevice(sigma, bmin=..., bmax=..., periodic=...)
    baker = LightBaker(field)
    light = baker.bake(...)
    march = LightMarcher(baker, light, liquid=..., ice=...)
    image = march.render(view)              # MarchResult: linear radiance

The march is cheap and the bake is not: one LightMarcher renders any number
of views of its field under its bake's sun. A light baked in air
(lightbake.py) is marched in the same air, which the bake's light carries;
one baked with a sky table takes that table again here (sky=).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple

import numpy as np

from .. import levels, scattering
from . import seasky, shader
from .bricks import BrickBuilder, brick_dims
from .lightbake import (LUM, MU_BINS, PHI_BINS, SUBMIT_BUDGET_S, BakedLight,
                        LightBaker, describe_phase, require_kinds,
                        sun_direction)
from .pathtracer import COX_MUNK, WIND_RANGE_M_S, phase_buffer
from .uniforms import ViewState

# The march's step, in voxels (the smallest side); the march toward the sun
# takes the same.
STEP_VOXELS = 0.5
# Voxels per texel side of the grid of the optical depth toward the sun, and
# how far toward the sun (voxels, the smallest side) the march finds that
# depth itself before reading the grid (shader: lm_tau_sun).
TAU_DIVISOR = 2
NEAR_VOXELS = 16.0
# The most the buffer lm_tau writes a slab of that grid into may hold (bytes).
TAU_SLAB_BYTES = 64 << 20
# Rays per pixel side.
SUB = 2
# A ray stops when every transmittance is below this, and nothing behind it is
# added but the sun's disc (no sky, no air past it).
CUTOFF = 3e-3
# A ray in cloud is closed when what it carries is under this share of what
# its leg began with (lm.close_at; lightmarch/ray.wgsl, lm_ray).
CLOSE_AT = 3e-3
# The air's light is read once in every cell of the ray, of at most this
# optical depth (its densest channel) and this height (m) for a ray with all
# of its light (lightmarch/air.wgsl, lm_air_open): longer cells are noisier,
# and the same in the mean. Longer ones than these are cut toward the sun.
AIR_DTAU = 0.05
AIR_DZ = 500.0
# The most texels in x or y that a line to the sun may cross between two levels
# of the grid of the optical depth toward it: past that the grid takes twice the
# levels and half the texels one way (sun_lines).
LINES_SHEAR = 3.0
# The widest a 3D texture may be in every browser, which such a grid's texels
# past the sides of an open field must stay within. (Its rows, padded to 256
# bytes, then stay within Direct3D 12's 2 GiB too, for every field whose grid
# may be of full resolution: constants.js, witnessGridDivisor.)
TEXTURE_SIDE = 2048
# volume.wgsl's PERIODIC_MAX_RANGE_M: how far a ray in a tiled field goes.
PERIODIC_MAX_RANGE_M = 4.0e5
# The furthest render marches toward the sun from each point (direct_tau,
# or near_voxels), in voxels (the smallest side, or the thinnest level).
# A thread marches that far from every point of its view ray, so its time
# grows with both and no tiling of the picture bounds it. Stratified's
# march all the way (a 4.5 degree sun over 7.9 km of a tiled field, 3,800
# voxels) ran for seconds a thread and lost the device twice (NVRM Xid 109,
# CTX SWITCH TIMEOUT, 2026-12-17); Utah's (690) ran at 1920 x 963 on 12-16.
SUN_MARCH_MAX_VOXELS = 2000
# lm_capped (lightmarch/): CAPPED's counts, then word WRITTEN_WORD, the
# threads of lm_tau that wrote, and word EVEN_WRITTEN_WORD, lm_even's.
CAPPED_NBYTES = 32
WRITTEN_WORD = 4
EVEN_WRITTEN_WORD = 5
# The loops the shader counts when they reach their caps (lm_capped).
CAPPED = ("lm_tau_to's march toward the sun", "lm_ray's along the view ray",
          "lm_up_fill's through the air above the grid")
# The rows of the table of the air above the air's grid (lightmarch/grids.wgsl's
# lm_up_fill): vertical cosines (i / (UP_ROWS - 1))^2, close by the horizon.
UP_ROWS = 256
# Points per side of each of the profile's bins in the integral of a phase
# function over it (air_scattered), and the directions J is found for: so
# many even in the vertical cosine from -1 to 1 and in the azimuth from the
# sun's from 0 to pi, ends included (so that straight up and down are
# directions of the table, the same at every azimuth).
BIN_POINTS = 8
J_MU_NODES = MU_BINS + 1
J_PHI_NODES = PHI_BINS + 1


def _bin_directions(mu, phi) -> np.ndarray:
    """Unit vectors of vertical cosine mu and azimuth phi from the sun's
    (the sun's azimuth along x), broadcast together, (..., 3)."""
    mu, phi = np.broadcast_arrays(mu, phi)
    r = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), mu], axis=-1)


@lru_cache(maxsize=8)
def _air_kernel(haze_g: Optional[float], points: int) -> np.ndarray:
    """air_scattered's integral of p(w . w') over each bin of w' (columns)
    for each of the table's directions w (rows): the molecules' p for
    `haze_g` None, else the haze's."""
    nm, nf = MU_BINS, PHI_BINS
    out = _bin_directions(*air_nodes()).reshape(-1, 3)
    at = (np.arange(points) + 0.5) / points
    mu = (np.arange(nm)[:, None] + at[None, :]) * 2.0 / nm - 1.0
    phi = (np.arange(nf)[:, None] + at[None, :]) * np.pi / nf
    side = np.array([1.0, -1.0])
    inward = _bin_directions(mu[:, :, None, None, None],
                             (side[:, None, None]
                              * phi[None, :, :])[None, None])
    # (nm, points, 2, nf, points, 3) -> per bin (nm, nf), 2 points^2 each.
    inward = inward.transpose(0, 3, 1, 2, 4, 5).reshape(nm * nf, -1, 3)
    kernel = np.empty((len(out), nm * nf))
    for i, w in enumerate(out):
        c = inward @ w
        if haze_g is None:
            p = 3.0 / (16.0 * np.pi) * (1.0 + c * c)
        else:
            g = haze_g
            p = (1.0 - g * g) / (4.0 * np.pi * np.maximum(
                1.0 + g * g - 2.0 * g * c, 1e-12) ** 1.5)
        kernel[i] = p.mean(axis=1) * (4.0 * np.pi / (nm * nf))
    kernel.setflags(write=False)
    return kernel


def air_scattered(radiance: np.ndarray, haze_g: float,
                  points: int = BIN_POINTS) -> tuple:
    """J, the light the air scatters per unit of its extinction, from the
    bake's profile by direction, `radiance` (levels, MU_BINS, PHI_BINS, 3):
        J(w) = sum over bins of L_bin * (integral over the bin of p(w . w')),
    toward the table's directions w (the direction the scattered light
    travels; J_MU_NODES x J_PHI_NODES of them, air_nodes), for the
    molecules' phase function and the haze's (Henyey-Greenstein of
    `haze_g`), each (levels, J_MU_NODES, J_PHI_NODES, 3). A bin is the two
    sides of the sun's vertical plane together, and its integral is the
    mean of p over points x points on each side."""
    nm, nf = MU_BINS, PHI_BINS
    if radiance.shape[1:] != (nm, nf, 3):
        raise ValueError(f"the profile's radiance is (levels, {nm}, {nf}, 3); "
                         f"got {radiance.shape}")
    levels = radiance.shape[0]
    light = radiance.reshape(levels, nm * nf, 3).astype(np.float64)
    return tuple(
        np.matmul(_air_kernel(g, points), light).reshape(
            levels, J_MU_NODES, J_PHI_NODES, 3)
        for g in (None, float(haze_g)))


def air_nodes() -> tuple:
    """The directions of air_scattered's table: the vertical cosine
    (J_MU_NODES, 1) and the azimuth from the sun's (1, J_PHI_NODES)."""
    return (np.linspace(-1.0, 1.0, J_MU_NODES)[:, None],
            np.linspace(0.0, np.pi, J_PHI_NODES)[None, :])


# The water's refractive index (transport.wgsl's MC_WATER_N), and the
# points per bin of the vertical cosine in sea_down's integral.
WATER_N = 1.34
SEA_DOWN_POINTS = 64


def fresnel(c, n: float = WATER_N):
    """transport.wgsl's mc_fresnel: the share of unpolarised light a facet
    reflects, met at the angle whose cosine is c, from air into index n."""
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    t = np.sqrt(np.maximum(1.0 - (1.0 - c * c) / (n * n), 0.0))
    s = (c - n * t) / (c + n * t)
    p = (n * c - t) / (n * c + t)
    return 0.5 * (s * s + p * p)


def sea_down_weights(mu_bins: int) -> np.ndarray:
    """sea_down's weight per bin of the vertical cosine (mu_bins, float64):
    the share the surface lets through, 1 - fresnel, times the cosine, for
    light travelling down (none for light going up), each averaged over
    SEA_DOWN_POINTS points evenly within its bin of [-1, 1]."""
    edges = np.linspace(-1.0, 1.0, mu_bins + 1)
    k = (np.arange(SEA_DOWN_POINTS) + 0.5) / SEA_DOWN_POINTS
    mu = edges[:-1, None] + (edges[1:] - edges[:-1])[:, None] * k[None, :]
    return np.where(mu < 0.0, (1.0 - fresnel(-mu)) * -mu, 0.0).mean(axis=1)


def sea_down(radiance: np.ndarray) -> np.ndarray:
    """The diffuse light that goes into the water, per channel: the bake's
    profile by direction at its lowest level (`radiance`, as air_scattered
    takes it) times sea_down_weights, summed over the bins, each of solid
    angle 4 pi / (mu bins x phi bins) (lightmarch/params.wgsl's LmParams.sea_down).
    The profile holds no unscattered beam: the sun's is lm_meet_sea's
    own."""
    nm, nf = radiance.shape[1:3]
    solid = 4.0 * math.pi / (nm * nf)
    return np.einsum("mfc,m->c", radiance[0].astype(np.float64),
                     sea_down_weights(nm)) * solid


# The average over the sun's disc of a phase function: the parts its integral is
# cut into, besides at the function's own nodes, and the Gauss points in each.
DISC_PARTS = 16
DISC_GAUSS = 6
# Extra nodes, evenly in angle, below this angle (degrees): where the disc's
# average differs most from the function.
DISC_FINE_DEG = 4.0
DISC_FINE_NODES = 400


def disc_averaged(p: "scattering.PhaseFunction",
                  sun_half_angle_deg: float) -> "scattering.PhaseFunction":
    """The phase function seen from a point lit by the whole sun's disc:
    p averaged over the disc's points, against the angle t to the disc's
    centre. p is linear in the cosine between its nodes, as the shader reads
    it; the result is too, on p's nodes and DISC_FINE_NODES more near the
    forward direction.

    Of the ring of directions at an angle a from the view, 2 phi of its 2 pi lie
    in a disc of radius R, cos phi = (cos R - cos a cos t) / (sin a sin t). So
    the average is one integral over a, which stays right for a forward peak far
    narrower than the disc (rain's is 0.04 degrees wide)."""
    radius = math.radians(sun_half_angle_deg)
    x_nodes = np.asarray(p.one_minus_mu, np.float64)
    a_nodes = np.radians(p.angles_deg)
    fine = np.radians(np.linspace(0.0, DISC_FINE_DEG, DISC_FINE_NODES))
    theta = np.unique(np.concatenate((a_nodes, fine)))
    gauss, weight = np.polynomial.legendre.leggauss(DISC_GAUSS)
    gauss, weight = 0.5 * (gauss + 1.0), 0.5 * weight

    def at(x):
        return np.stack([np.interp(x, x_nodes, p.values[:, c])
                         for c in range(3)], axis=1)

    def whole_rings(a, b):
        inside = a_nodes[(a_nodes > a) & (a_nodes < b)]
        x = 2.0 * np.sin(0.5 * np.concatenate(([a], inside, [b]))) ** 2
        return 2.0 * math.pi * np.trapezoid(at(x), x, axis=0)

    values = np.zeros((theta.size, 3))
    for k, t in enumerate(theta):
        # The rings the disc's edge cuts are from lo to hi; those nearer the
        # view, when it is in the disc, or the point behind it, are whole.
        lo, hi = abs(t - radius), min(t + radius, 2 * math.pi - t - radius)
        if t < radius:
            values[k] += whole_rings(0.0, lo)
        if t + radius > math.pi:
            values[k] += whole_rings(hi, math.pi)
        if hi - lo < 1e-9:              # the view is the disc's axis
            continue
        # a = lo + (hi - lo) (1 - cos(pi u)) / 2: phi goes as a square root at
        # both ends, and is smooth in u.
        inside = a_nodes[(a_nodes > lo) & (a_nodes < hi)]
        u = np.union1d(np.linspace(0.0, 1.0, DISC_PARTS + 1), np.arccos(
            1.0 - 2.0 * (inside - lo) / (hi - lo)) / math.pi)
        du = np.diff(u)[:, None]
        turn = math.pi * (u[:-1, None] + du * gauss).ravel()
        a = lo + 0.5 * (hi - lo) * (1.0 - np.cos(turn))
        da = 0.5 * (hi - lo) * math.pi * np.sin(turn) * (du * weight).ravel()
        phi = np.arccos(np.clip((math.cos(radius) - np.cos(a) * math.cos(t))
                                / (np.sin(a) * math.sin(t)), -1.0, 1.0))
        values[k] += (2.0 * phi * np.sin(a) * da) @ at(2.0 * np.sin(0.5 * a) ** 2)
    disc = 4.0 * math.pi * math.sin(0.5 * radius) ** 2
    return scattering.PhaseFunction(np.degrees(theta), values / disc, p.coalbedo)


def params_layout():
    """Where LmParams' members sit (structs.Layout)."""
    return shader.program_struct("lightmarch", "LmParams")


class SunLines(NamedTuple):
    """How a grid of lines to the sun lies (sample_sun_lines): the texels a
    line goes in x and y toward the sun per metre of height, the grid's texels
    in x and y, those of them past each side of a field that is not tiled, and
    its levels."""
    shear: Tuple[float, float]
    ring: Tuple[int, int]
    past: int
    levels: int


def march_params(*, size, sub: int, seed: int, cell_dims, cell_size,
                 cell_voxels: int, tau_divisor: int, step_voxel: float,
                 step_voxels: float, near_voxels: float, tau_steps: int,
                 sun_irradiance, sun_half_angle_deg: float, sky_on: bool,
                 liquid_coalbedo, liquid_asymmetry, ice_coalbedo,
                 ice_asymmetry, mixed: bool, through: int, sun_disc: bool,
                 beam_thinned: bool, even_gain: float,
                 first_gain: float, rain_coalbedo=None, rain_asymmetry=None,
                 sea: Optional[dict] = None,
                 air: Optional[dict] = None,
                 on_step_voxels: Optional[float] = None,
                 lod_degrees: float = 0.0,
                 close_at: float = CLOSE_AT,
                 sea_sky: Optional[dict] = None,
                 tau_lines: Optional[SunLines] = None) -> np.ndarray:
    """LmParams (shader/lightmarch/params.wgsl), from plain numbers alone,
    so that another host can be held to it word for word. row_base and
    col_base, the first row (or plane) and the first column of a dispatch,
    are left for the host to set before each one.

    `size` is the image's (width, height); `step_voxel` the field's voxel a
    march step is measured in (FieldOnDevice.step_voxel), `step_voxels` and
    `near_voxels` the step and the near march in those, and
    `on_step_voxels` the ray on from the sea's step (None: step_voxels's);
    `lod_degrees` the angle a step is at least as long as, seen from the
    camera (0: the same step at every distance); `close_at` the share of
    its leg's light below which a ray in cloud is closed; `tau_steps` the cap
    on lm_tau_to's steps (LightMarcher._tau_steps). `ice_coalbedo` and
    `ice_asymmetry` are None without an ice phase function, and the rain's
    without its; `mixed` says the field has either. `through` is an
    index into LightMarcher.render's modes. `sea` is None for the black
    floor, or {"wind_speed", "fov", "down"} (m/s; the view's field of view,
    degrees; in air, sea_down's light into the water, else None).
    `air` is None, or the light's air: its description under "desc", and
    level_dz, levels, air_dtau, air_dz, grid_top (the top of the air's grid
    above the floor, m, whether or not the march reads the grid), and
    "grid": None, or the air grid's lo (x, y), cell (x, y) and dims (nx, ny,
    nz). With air, `sky_on` says that lm_sky holds the table of the air
    above the grid's top (lm_up_fill) instead of a sky. `sea_sky` is None,
    or what lm_meet_sea takes from the sea's sky and how the table lies
    (seasky.params). `tau_lines` is sun_lines's.
    """
    v = {}
    v["image_size"] = size
    v["sub"] = sub
    v["cell_dims"] = cell_dims
    v["seed"] = seed
    v["cell_size"] = cell_size
    v["step"] = step_voxels * step_voxel
    v["on_step"] = (step_voxels if on_step_voxels is None
                    else on_step_voxels) * step_voxel
    v["lod_tan"] = math.tan(math.radians(lod_degrees))
    if not 0.0 < close_at < 1.0:
        raise ValueError(f"close_at is a share between 0 and 1; got {close_at}")
    v["close_at"] = close_at
    if sea_sky is not None:
        v.update(sea_sky)
    v["sun_irradiance"] = sun_irradiance
    v["flux_scale"] = float(np.asarray(sun_irradiance) @ LUM)
    v["liquid_albedo"] = 1.0 - np.asarray(liquid_coalbedo, np.float64)
    v["mixed"] = 1 if mixed else 0
    if ice_coalbedo is not None:
        v["ice_albedo"] = 1.0 - np.asarray(ice_coalbedo, np.float64)
        v["ice_g"] = ice_asymmetry
    if rain_coalbedo is not None:
        v["rain_albedo"] = 1.0 - np.asarray(rain_coalbedo, np.float64)
        v["rain_g"] = rain_asymmetry
    v["through"] = through
    v["liquid_g"] = liquid_asymmetry
    v["sun_disc"] = 1 if sun_disc else 0
    v["sky_on"] = 1 if sky_on else 0
    v["sun_one_minus_cos"] = 2.0 * math.sin(0.5 * math.radians(sun_half_angle_deg)) ** 2
    v["cutoff"] = CUTOFF
    v["even_gain"] = even_gain
    v["first_gain"] = first_gain
    v["beam_thinned"] = 1 if beam_thinned else 0
    v["peak_share"] = scattering.PEAK_SHARE
    v["tau_per_cell"] = cell_voxels // tau_divisor
    v["cell_voxels"] = cell_voxels
    v["near_m"] = near_voxels * step_voxel
    v["tau_steps"] = tau_steps
    if tau_lines is not None:
        v.update({f"tau_{k}": x for k, x in tau_lines._asdict().items()})
    if sea is not None:
        # The sea, as the path tracer takes it (pathtracer.path_params).
        v["sea_alpha2"] = COX_MUNK[0] + COX_MUNK[1] * sea["wind_speed"]
        v["pixel_angle"] = 2.0 * math.tan(0.5 * math.radians(sea["fov"])) / size[0]
        v["sea_on"] = 1
        if (sea["down"] is None) != (air is None):
            raise ValueError("the sea's light into the water comes with "
                             "air, and only then")
        if sea["down"] is not None:
            v["sea_down"] = sea["down"]
    if air is not None:
        desc = air["desc"]
        v["rayleigh"] = desc["rayleigh"]
        v["rayleigh_height"] = desc["rayleigh_height"]
        v["haze_albedo"] = desc["haze_albedo"]
        v["haze"] = desc["haze"]
        v["haze_height"] = desc["haze_height"]
        v["haze_g"] = desc["haze_g"]
        v["air_on"] = 1
        v["level_dz"] = air["level_dz"]
        v["levels"] = air["levels"]
        v["air_dtau"] = air["air_dtau"]
        v["air_dz"] = air["air_dz"]
        v["grid_top"] = air["grid_top"]
        grid = air["grid"]
        if grid is not None:
            cell = np.asarray(grid["cell"], np.float64)
            v["grid_lo"] = grid["lo"]
            v["grid_extent"] = cell * np.asarray(grid["dims"][:2])
            v["grid_on"] = 1
    return params_layout().pack(**v)


def sun_lines(field, tau_divisor: int, sun_azimuth: float,
              sun_elevation: float) -> Optional[SunLines]:
    """How the grid of the optical depth toward the sun lies where it is of
    lines to the sun (lm_tau_lines). Under a sun so low that a line crosses
    more than LINES_SHEAR texels between two of the grid's levels, across
    which the grid is read as if even, it has half the texels along the side
    of the box the sun is more along and twice the levels, over again until
    a line does not: lines side by side toward a low sun are close together,
    and their texels along them far apart. None where the grid is to be of
    places (lm_tau): where one of lines would not fit a texture."""
    toward = sun_direction(sun_azimuth, sun_elevation)
    if toward[2] <= 0:
        return None
    ext = np.subtract(field.bmax, field.bmin).astype(np.float64)
    texels = [-(-n // tau_divisor) for n in field.shape]
    # The furthest apart two of the field's levels are.
    level = (float(np.max(np.diff(field.z_levels))) if field.uneven
             else ext[2] / field.shape[2])
    while True:
        shear = tuple(float(toward[k] / toward[2] * texels[k] / ext[k])
                      for k in range(2))
        crossed = [abs(s) * level * field.shape[2] / texels[2] for s in shear]
        if max(crossed) <= LINES_SHEAR:
            break
        along = 0 if crossed[0] >= crossed[1] else 1
        texels[along] = -(-texels[along] // 2)
        texels[2] *= 2
        if texels[2] > TEXTURE_SIDE:
            return None
    past = 0 if field.periodic else 1 + math.ceil(max(crossed))
    ring = tuple(n + 2 * past for n in texels[:2])
    if past and max(ring) > TEXTURE_SIDE:
        return None
    return SunLines(shear, ring, past, texels[2])


@dataclass
class MarchResult:
    radiance: np.ndarray        # (h, w, 3) float32, linear radiance
    depth: np.ndarray           # (h, w) float32: cloud optical depth, the
                                # mean over the pixel's rays
    seconds: float              # the march alone


class LightMarcher:
    """The march's pipeline for one bake: its flux, its sun's optical depth
    grid, the phase functions it was baked with."""

    def __init__(self, baker: LightBaker, light: BakedLight, *,
                 liquid: "scattering.PhaseFunction",
                 ice: Optional["scattering.PhaseFunction"] = None,
                 rain: Optional["scattering.PhaseFunction"] = None,
                 sky: Optional[np.ndarray] = None,
                 tau_divisor: int = TAU_DIVISOR, lit: bool = True):
        """With `lit` False `light` is an outline (QuickLight.outline): the
        depth toward its sun is made, and take() is to be given the light
        itself before anything is rendered."""
        self.baker = baker
        self.field = f = baker.field
        self.light = light
        wgpu, d = f.wgpu, f.device
        self.wgpu, self.device = wgpu, d
        light.require(f.fingerprint, light.sun_azimuth, light.sun_elevation)
        if light.air is not None and sky is not None:
            raise ValueError("this light was baked in air, whose sky is its "
                             "own: give no sky table")
        if light.cell_voxels != baker.cell_voxels:
            raise ValueError("the bake's cells are not the baker's")
        kinds = liquid, ice, rain
        require_kinds(f, kinds)
        if describe_phase(kinds) != light.phase:
            raise ValueError("these phase functions and albedos are not the "
                             "ones the light was baked with, or the light "
                             "was baked before its angles were drawn from "
                             "the channels' mean phase function")
        self.kinds = kinds
        self.module = self._module()
        self.hops_tex = BrickBuilder(d, periodic=f.periodic).hops(
            baker.majorant_buf, brick_dims(f.shape, baker.cell_voxels))
        vis = wgpu.ShaderStage.COMPUTE
        self.layout_entries = [
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 2, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 3, "visibility": vis,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 4, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}},
            {"binding": 5, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            {"binding": 6, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 7, "visibility": vis, "buffer": {"type": "storage"}},
            {"binding": 10, "visibility": vis,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 12, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 13, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 14, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 15, "visibility": vis, "buffer": {"type": "storage"}},
            {"binding": 17, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 19, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
        ]
        self.layout = d.create_bind_group_layout(entries=self.layout_entries)
        # render's pipelines, by direct_tau, each made for its first picture.
        self._pipelines = {}
        self.even_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 8, "visibility": vis, "storage_texture": {
                "access": "write-only", "format": "rgba16float",
                "view_dimension": "3d"}},
            {"binding": 15, "visibility": vis, "buffer": {"type": "storage"}},
        ])
        self.even_pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                f.scene_layout, f.empty_layout, self.even_layout]),
            compute={"module": self.module, "entry_point": "lm_even"})
        self.params_buf = d.create_buffer(
            size=params_layout().nbytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.capped_buf = d.create_buffer(
            size=CAPPED_NBYTES, usage=(wgpu.BufferUsage.STORAGE
                            | wgpu.BufferUsage.COPY_SRC
                            | wgpu.BufferUsage.COPY_DST))

        wrap = "repeat" if f.periodic else "clamp-to-edge"
        self.flux_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v=wrap,
            address_mode_w=wrap, mag_filter="linear", min_filter="linear")
        self.sky_sampler = d.create_sampler(
            address_mode_u="repeat", address_mode_v="clamp-to-edge",
            mag_filter="linear", min_filter="linear")
        self.air_sampler = d.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
            address_mode_w="clamp-to-edge", mag_filter="linear",
            min_filter="linear")
        self.grid_sampler = d.create_sampler(
            address_mode_u=wrap, address_mode_v=wrap,
            address_mode_w="clamp-to-edge", mag_filter="linear",
            min_filter="linear")
        # The march's tables (shader/lightmarch/'s mc_phase): the functions
        # averaged over the sun's disc, then their rests without the peak.
        self.phase_tables = phase_buffer(
            [p and disc_averaged(p, light.sun_half_angle_deg) for p in kinds]
            + [p and p.without_peak(scattering.PEAK_SHARE) for p in kinds])
        self.phase_buf = d.create_buffer_with_data(
            data=self.phase_tables, usage=wgpu.BufferUsage.STORAGE)
        if baker.cell_voxels % tau_divisor:
            raise ValueError(f"the optical depth grid's texels ({tau_divisor} "
                             f"voxels) must tile the cells "
                             f"({baker.cell_voxels})")
        self.tau_divisor = int(tau_divisor)
        self.tau_lines = sun_lines(
            f, self.tau_divisor, light.sun_azimuth, light.sun_elevation)
        self.tau_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 4, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}},
            {"binding": 9, "visibility": vis, "buffer": {"type": "storage"}},
            {"binding": 15, "visibility": vis, "buffer": {"type": "storage"}},
        ])
        self.tau_pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                f.scene_layout, f.empty_layout, self.tau_layout]),
            compute={"module": self.module, "entry_point": (
                "lm_tau" if self.tau_lines is None else "lm_tau_lines")})
        self.sky_on = sky is not None
        self.grid_top = 0.0
        if light.air is not None:
            # The top of the air's grid above the floor, where the table of
            # the air above it begins (lm_up_fill).
            self.grid_top = light.level_dz * light.air_grid.shape[2]
            if self.grid_top >= light.level_dz * light.profile.shape[0]:
                raise ValueError("the air's grid reaches the profile's top")
        self.tau_tex, self.tau_seconds = self._sun_tau()
        if lit:
            self.take(light, sky)

    def take(self, light: BakedLight, sky: Optional[np.ndarray] = None):
        """Hold `light`, made for the constructor's: put its flux and its air
        on the GPU and make what is made of them, the even term's light and
        the table of the air above the air's grid. `sky` is the radiance
        table of a light without air."""
        f, d, wgpu = self.field, self.device, self.wgpu
        self.light = light
        # The flux, sun and sky together, over the sun's luminance.
        self.flux_scale = float(np.asarray(light.sun_irradiance) @ LUM)
        total = light.total() / self.flux_scale
        texels = np.zeros(total.shape[:3] + (4,), np.float16)
        texels[..., :3] = total
        if not np.all(np.isfinite(texels)):
            raise ValueError("the flux overflows half precision")
        cx, cy, cz = total.shape[:3]
        self.flux_tex = f.texture((cz, cy, cx), "3d", "rgba16float",
                                  np.ascontiguousarray(texels), cz * 8)
        if sky is not None:
            table = np.asarray(sky, np.float64)
            rows, cols = table.shape[:2]
            sky_texels = np.zeros((rows, cols, 4), np.float16)
            sky_texels[..., :3] = table
            self.sky_tex = f.texture((cols, rows, 1), "2d", "rgba16float",
                                     sky_texels, cols * 8)
        else:
            self.sky_tex = f.dummy_2d
        profile = np.zeros((1, 4), np.float32)
        self.air_tex = self.grid_tex = f.dummy_3d
        self.sea_down = None
        if light.air is not None:
            self.sea_down = sea_down(light.profile_radiance)
            profile = np.zeros((light.profile.shape[0], 4), np.float32)
            profile[:, :3] = light.profile
            self.air_j = air_scattered(light.profile_radiance,
                                       light.air["haze_g"])
            # (z, mu, phi) texels: the molecules' levels, then the haze's.
            j = np.concatenate(self.air_j, axis=0)
            texels = np.zeros(j.shape[:3] + (4,), np.float16)
            texels[..., :3] = j
            if not np.all(np.isfinite(texels)):
                raise ValueError("the air's light overflows half precision")
            depth, rows, cols = j.shape[:3]
            self.air_tex = f.texture((cols, rows, depth), "3d", "rgba16float",
                                     np.ascontiguousarray(texels), cols * 8)
            # The grid as (level, y, x) texels.
            grid = light.air_grid.transpose(2, 1, 0, 3)
            texels = np.zeros(grid.shape[:3] + (4,), np.float16)
            texels[..., :3] = grid
            if not np.all(np.isfinite(texels)):
                raise ValueError("the air's grid overflows half precision")
            nz, ny, nx = grid.shape[:3]
            self.grid_tex = f.texture((nx, ny, nz), "3d", "rgba16float",
                                      np.ascontiguousarray(texels), nx * 8)
        self.profile_buf = d.create_buffer_with_data(
            data=profile, usage=wgpu.BufferUsage.STORAGE)
        t0 = time.perf_counter()
        self.even_tex = d.create_texture(
            size=(cz, cy, cx), dimension="3d", format="rgba16float",
            usage=(wgpu.TextureUsage.STORAGE_BINDING
                   | wgpu.TextureUsage.TEXTURE_BINDING))
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        p = self._params((1, 1), sub=1, step_voxels=STEP_VOXELS, seed=0)
        d.queue.write_buffer(self.capped_buf, 4 * EVEN_WRITTEN_WORD, bytes(4))
        even_scene = f.scene_group(light_tau=self.tau_tex)
        even_group = d.create_bind_group(
            layout=self.even_layout, entries=[
                {"binding": 0, "resource": {"buffer": self.params_buf,
                                            "offset": 0,
                                            "size": self.params_buf.size}},
                {"binding": 1, "resource": self.flux_tex.create_view()},
                {"binding": 8, "resource": self.even_tex.create_view()},
                {"binding": 15, "resource": {"buffer": self.capped_buf,
                                             "offset": 0,
                                             "size": CAPPED_NBYTES}}])
        # A slab of the cells along x a job, sized to SUBMIT_BUDGET_S from
        # the last one's time, as the grid's fill is.
        planes, x0 = 1, 0
        while x0 < cx:
            n = min(planes, cx - x0)
            params_layout().write(p, row_base=x0)
            d.queue.write_buffer(self.params_buf, 0, p.tobytes())
            t1 = time.perf_counter()
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.even_pipeline)
            cp.set_bind_group(0, even_scene)
            cp.set_bind_group(1, f.empty_group)
            cp.set_bind_group(2, even_group)
            cp.dispatch_workgroups(math.ceil(cz / 8), math.ceil(cy / 8), n)
            cp.end()
            d.queue.submit([enc.finish()])
            self.baker._wait()
            took = time.perf_counter() - t1
            x0 += n
            planes = int(min(max(n * SUBMIT_BUDGET_S / max(took, 1e-4), 1),
                             1024))
        self._check_capped("the even term's light", written=cx * cy * cz,
                           word=EVEN_WRITTEN_WORD)
        self.even_seconds = time.perf_counter() - t0
        self.up_seconds = 0.0
        if light.air is not None:
            self.sky_tex, self.up_seconds = self._up_table()
        # The table of what the sea reflects, filled by the first render that
        # has the sea in it.
        self.sea_sky = None

    def _up_table(self):
        """The table of the air above the air's grid by direction
        (lm_up_fill), which the march reads at lm_sky. Returns (texture,
        seconds)."""
        f, d, wgpu = self.field, self.device, self.wgpu
        light = self.light
        vis = wgpu.ShaderStage.COMPUTE
        layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 12, "visibility": vis, "sampler": {"type": "filtering"}},
            {"binding": 15, "visibility": vis, "buffer": {"type": "storage"}},
            {"binding": 16, "visibility": vis, "storage_texture": {
                "access": "write-only", "format": "rgba16float",
                "view_dimension": "2d"}},
        ])
        pipeline = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[
                f.scene_layout, f.empty_layout, layout]),
            compute={"module": self.module, "entry_point": "lm_up_fill"})
        tex = d.create_texture(
            size=(3 + J_PHI_NODES, UP_ROWS, 1), dimension="2d",
            format="rgba16float",
            usage=(wgpu.TextureUsage.STORAGE_BINDING
                   | wgpu.TextureUsage.TEXTURE_BINDING))
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        d.queue.write_buffer(self.params_buf, 0, self._params(
            (1, 1), sub=1, step_voxels=STEP_VOXELS, seed=0).tobytes())
        d.queue.write_buffer(self.capped_buf, 0, bytes(16))
        t0 = time.perf_counter()
        enc = d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, f.scene_group())
        cp.set_bind_group(1, f.empty_group)
        cp.set_bind_group(2, d.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": {"buffer": self.params_buf,
                                        "offset": 0, "size": self.params_buf.size}},
            {"binding": 11, "resource": self.air_tex.create_view()},
            {"binding": 12, "resource": self.air_sampler},
            {"binding": 15, "resource": {"buffer": self.capped_buf,
                                         "offset": 0, "size": CAPPED_NBYTES}},
            {"binding": 16, "resource": tex.create_view()}]))
        cp.dispatch_workgroups(math.ceil(UP_ROWS * J_PHI_NODES / 64))
        cp.end()
        d.queue.submit([enc.finish()])
        self.baker._wait()
        seconds = time.perf_counter() - t0
        self._check_capped("the table of the air above the grid")
        return tex, seconds

    def _sun_tau(self):
        """The grid of the optical depth toward the sun's centre, a texel
        every tau_divisor voxels, as the r16float texture the march binds as
        light_tau: by lines to the sun (lm_tau_lines) where sun_lines has
        them, else by places (lm_tau). A slab of field-x planes at a time is
        written into a buffer in half precision, and copied on into the
        texture. Returns (texture, seconds)."""
        f, d, wgpu = self.field, self.device, self.wgpu
        light = self.light
        if f.periodic and light.sun_elevation <= 0:
            raise ValueError("a tiled field needs the sun above the horizon")
        cx, cy, cz = (-(-n // self.tau_divisor) for n in f.shape)
        lines = self.tau_lines
        if lines is not None:
            (cx, cy), cz = lines.ring, lines.levels
        tex = d.create_texture(
            size=(cz, cy, cx), dimension="3d", format="r16float",
            usage=(wgpu.TextureUsage.TEXTURE_BINDING
                   | wgpu.TextureUsage.COPY_DST
                   | wgpu.TextureUsage.COPY_SRC))
        pitch = -(-cz * 2 // 256) * 256              # bytes a row, as lm_tau
        # lm_tau_lines takes 8 planes a workgroup.
        across = 1 if lines is None else 8
        slab = max(1, min(-(-cx // across),
                          TAU_SLAB_BYTES // (pitch * cy * across))
                   ) * across
        stage = d.create_buffer(size=slab * pitch * cy,
                                usage=(wgpu.BufferUsage.STORAGE
                                       | wgpu.BufferUsage.COPY_SRC))
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        scene = f.scene_group()
        group = d.create_bind_group(layout=self.tau_layout, entries=[
            {"binding": 0, "resource": {"buffer": self.params_buf,
                                        "offset": 0, "size": self.params_buf.size}},
            {"binding": 4, "resource": self.hops_tex.create_view()},
            {"binding": 9, "resource": {"buffer": stage, "offset": 0,
                                        "size": stage.size}},
            {"binding": 15, "resource": {"buffer": self.capped_buf,
                                         "offset": 0, "size": CAPPED_NBYTES}}])
        p = self._params((1, 1), sub=1, step_voxels=STEP_VOXELS, seed=0)
        d.queue.write_buffer(self.capped_buf, 0, bytes(4 * (WRITTEN_WORD + 1)))
        t0 = time.perf_counter()
        planes, x0 = across, 0
        while x0 < cx:
            n = min(max(planes // across, 1) * across, slab, cx - x0)
            params_layout().write(p, row_base=x0)
            d.queue.write_buffer(self.params_buf, 0, p.tobytes())
            t1 = time.perf_counter()
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.tau_pipeline)
            cp.set_bind_group(0, scene)
            cp.set_bind_group(1, f.empty_group)
            cp.set_bind_group(2, group)
            if lines is not None:
                cp.dispatch_workgroups(math.ceil(cy / 8), math.ceil(n / 8), 1)
            else:
                cp.dispatch_workgroups(math.ceil(cz / 16), math.ceil(cy / 8), n)
            cp.end()
            enc.copy_buffer_to_texture(
                {"buffer": stage, "offset": 0, "bytes_per_row": pitch,
                 "rows_per_image": cy},
                {"texture": tex, "mip_level": 0, "origin": (0, 0, x0)},
                (cz, cy, n))
            d.queue.submit([enc.finish()])
            self.baker._wait()
            took = time.perf_counter() - t1
            x0 += n
            planes = int(min(max(n * SUBMIT_BUDGET_S / max(took, 1e-4), 1),
                             1024))
        seconds = time.perf_counter() - t0
        stage.destroy()
        self._check_capped("the grid of the optical depth toward the sun",
                           written=-(-cz // 2) * cy * cx)
        return tex, seconds

    def _check_capped(self, what: str, written: Optional[int] = None,
                      word: int = WRITTEN_WORD):
        """Raise if any of the shader's capped loops reached its cap
        (lm_capped) since the counts were last cleared, or, with `written`,
        if the threads counted in `word` (lm_tau's, a pair of texels each;
        lm_even's, a cell each) did not write that many: a job the driver
        ends part-way is not reported as failed, and a grid with a part
        missing must not be drawn from."""
        counts = np.frombuffer(self.device.queue.read_buffer(self.capped_buf),
                               np.uint32)
        if written is not None and int(counts[word]) != written:
            unit = "pairs of texels" if word == WRITTEN_WORD else "cells"
            raise RuntimeError(
                f"{what}: {int(counts[word])} of its {written} {unit} "
                "were written; a job on the card did not run to its end, "
                "and the result is void")
        hit = [f"{int(c)} x {name}" for c, name in zip(counts, CAPPED) if c]
        if hit:
            raise RuntimeError(f"{what}: loops reached their caps ("
                               + "; ".join(hit) + "); the result is void")

    def sun_path_voxels(self) -> float:
        """The longest path toward the sun through the field, in voxels (the
        smallest side, or the thinnest level): through the box's height at
        the sun's elevation in a tiled field, up to the furthest a ray there
        goes (PERIODIC_MAX_RANGE_M); otherwise the longest chord of the box
        along the sun's direction."""
        f = self.field
        ext = np.asarray(f.bmax, np.float64) - np.asarray(f.bmin, np.float64)
        d = np.abs(sun_direction(self.light.sun_azimuth,
                                 self.light.sun_elevation))
        if f.periodic:
            path = (PERIODIC_MAX_RANGE_M if d[2] * PERIODIC_MAX_RANGE_M
                    <= ext[2] else ext[2] / d[2])
        else:
            path = float(min(e / c for e, c in zip(ext, d) if c > 1e-12))
        return path / (f.step_voxel * f.finest)

    def _tau_steps(self, step_voxels: float) -> int:
        """lm_tau_to's cap: more steps than the longest path toward the sun
        in the field needs, a step for each march step and three for each
        cell it crosses (each jump past empty cells crosses one)."""
        f = self.field
        ext = np.asarray(f.bmax, np.float64) - np.asarray(f.bmin, np.float64)
        if f.periodic:
            mu = math.sin(math.radians(self.light.sun_elevation))
            path = (PERIODIC_MAX_RANGE_M if mu * PERIODIC_MAX_RANGE_M <= ext[2]
                    else ext[2] / mu)
        else:
            path = float(np.linalg.norm(ext))
        step = step_voxels * f.step_voxel * f.finest
        cell = float(np.min(self.baker.cell_size))
        if f.uneven:
            cell = min(cell, self.baker.cell_voxels
                       * levels.thinnest(f.z_levels))
        return int(math.ceil(path / step) + 3 * math.ceil(path / cell) + 64)

    def read_tau(self) -> np.ndarray:
        """The grid of the optical depth toward the sun as it is stored,
        (cx, cy, cz) float32: its columns places, or lines (sun_lines)."""
        return self.field.read_texture(self.tau_tex, np.float16, 1)[
            ..., 0].astype(np.float32)

    def _module(self, direct_tau: bool = False):
        """The march's shader for this field; with `direct_tau`, one that
        marches to the sun from every point (DIRECT_TAU)."""
        f = self.field
        return self.device.create_shader_module(code=shader.specialize(
            shader.assemble("lightmarch"), **f.switches(),
            direct_tau=direct_tau))

    def _pipeline(self, direct_tau: bool = False):
        f, d = self.field, self.device
        if direct_tau not in self._pipelines:
            module = self._module(direct_tau=True) if direct_tau else self.module
            self._pipelines[direct_tau] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, f.empty_layout, self.layout]),
                compute={"module": module, "entry_point": "lm_pixel"})
        return self._pipelines[direct_tau]

    def read_hops(self) -> np.ndarray:
        """How far a ray may hop from each cell, (cx, cy, cz) uint32: the
        codes of bricks.wgsl's head."""
        return self.field.read_texture(self.hops_tex, np.uint32, 1)[..., 0]

    def _params(self, size, *, sub, step_voxels, seed, through=0,
                sun_disc=True, even_gain=1.0,
                first_gain=1.0, beam_thinned=True,
                near_voxels=NEAR_VOXELS, air_dtau=AIR_DTAU,
                air_dz=AIR_DZ, grid=True, up=True, wind_speed=None,
                fov=None, on_step_voxels=None,
                lod_degrees=0.0, close_at=CLOSE_AT,
                sea_sky=None) -> np.ndarray:
        """LmParams for this marcher (march_params)."""
        f, light = self.field, self.light
        air = None
        if light.air is not None:
            air = {"desc": light.air, "level_dz": light.level_dz,
                   "levels": light.profile.shape[0], "air_dtau": air_dtau,
                   "air_dz": air_dz, "grid_top": self.grid_top,
                   "grid": None}
            if grid:
                air["grid"] = {"lo": light.air_grid_lo,
                               "cell": light.air_grid_cell,
                               "dims": light.air_grid.shape[:3]}
        liquid, ice, rain = self.kinds
        return march_params(
            size=size, sub=sub, seed=seed, cell_dims=self.baker.cell_dims,
            cell_size=self.baker.cell_size,
            cell_voxels=self.baker.cell_voxels, tau_divisor=self.tau_divisor,
            step_voxel=f.step_voxel, step_voxels=step_voxels,
            near_voxels=near_voxels, tau_steps=self._tau_steps(step_voxels),
            tau_lines=self.tau_lines,
            sun_irradiance=light.sun_irradiance,
            sun_half_angle_deg=light.sun_half_angle_deg,
            sky_on=self.sky_on or (light.air is not None and up),
            liquid_coalbedo=liquid.coalbedo,
            liquid_asymmetry=liquid.asymmetry,
            ice_coalbedo=ice.coalbedo if ice is not None else None,
            ice_asymmetry=ice.asymmetry if ice is not None else None,
            rain_coalbedo=rain.coalbedo if rain is not None else None,
            rain_asymmetry=rain.asymmetry if rain is not None else None,
            mixed=f.shares_tex is not None, through=through,
            sun_disc=sun_disc,
            beam_thinned=beam_thinned, even_gain=even_gain,
            first_gain=first_gain,
            sea=(None if wind_speed is None
                 else {"wind_speed": wind_speed, "fov": fov,
                       "down": self.sea_down}),
            air=air, on_step_voxels=on_step_voxels,
            lod_degrees=lod_degrees, close_at=close_at, sea_sky=sea_sky)

    def march_entries(self, *, beam_thinned: bool = True) -> list:
        """What lm_ray reads of group 2: the even term's flux, or with
        `beam_thinned` False the flux as baked, and the rest of the light."""
        return [
            {"binding": 0, "resource": {"buffer": self.params_buf,
                                        "offset": 0, "size": self.params_buf.size}},
            {"binding": 1, "resource": (self.even_tex if beam_thinned
                                        else self.flux_tex).create_view()},
            {"binding": 2, "resource": self.flux_sampler},
            {"binding": 3, "resource": {"buffer": self.phase_buf, "offset": 0,
                                        "size": self.phase_buf.size}},
            {"binding": 4, "resource": self.hops_tex.create_view()},
            {"binding": 5, "resource": self.sky_tex.create_view()},
            {"binding": 6, "resource": self.sky_sampler},
            {"binding": 10, "resource": {"buffer": self.profile_buf,
                                         "offset": 0,
                                         "size": self.profile_buf.size}},
            {"binding": 11, "resource": self.air_tex.create_view()},
            {"binding": 12, "resource": self.air_sampler},
            {"binding": 13, "resource": self.grid_tex.create_view()},
            {"binding": 14, "resource": self.grid_sampler},
            {"binding": 15, "resource": {"buffer": self.capped_buf,
                                         "offset": 0, "size": CAPPED_NBYTES}},
            # The coarse copies of the field are the browser's alone
            # (web/soar/farcopy.js): lm.far_share is 0 here.
            {"binding": 19, "resource": self.field.dummy_3d.create_view()},
        ]

    def drawn_layout(self):
        """The layout of march_entries for a pass that draws with lm_ray
        (nightcity.py)."""
        used = {e["binding"] for e in self.march_entries()}
        return self.device.create_bind_group_layout(entries=[
            {**e, "visibility": self.wgpu.ShaderStage.FRAGMENT}
            for e in self.layout_entries if e["binding"] in used])

    def march_group(self, out, *, beam_thinned: bool = True):
        """lm_pixel's group 2, writing into `out` (a storage buffer of a
        vec4 a pixel)."""
        table = self.sea_sky
        return self.device.create_bind_group(layout=self.layout, entries=[
            *self.march_entries(beam_thinned=beam_thinned),
            {"binding": 7, "resource": {"buffer": out, "offset": 0,
                                        "size": out.size}},
            {"binding": 17, "resource": (
                self.field.dummy_3d if table is None
                else table.tex).create_view()},
        ])

    def render(self, view: ViewState, *, sub: int = SUB,
               step_voxels: float = STEP_VOXELS, seed: int = 0,
               through: str = "thinned", beam_thinned: bool = True,
               sun_disc: bool = True, direct_tau: bool = False,
               near_voxels: float = NEAR_VOXELS, even_gain: float = 1.0,
               first_gain: float = 1.0, air_dtau: float = AIR_DTAU,
               air_dz: float = AIR_DZ, grid: bool = True, up: bool = True,
               wind_speed: Optional[float] = None,
               on_step_voxels: Optional[float] = None,
               lod_degrees: float = 0.0,
               close_at: float = CLOSE_AT,
               sea: str = "guided", surface_offset=None) -> MarchResult:
        """The image `view` sees (its output_size), in linear radiance.

        The floor is black unless `wind_speed` (m/s, at 12.5 m) is given:
        then it is the sea, the path tracer's (its render's wind_speed and
        WIND_RANGE_M_S). A light baked in air must have been baked over the
        same floor (BakedLight.require_floor); a light without air never met
        one, and the sea's light is then in no cloud.

        The defaults are witness's. The rest are for measuring what each
        choice costs: `through` is what the first scattering is seen
        through ("thinned", "scaled" or "exact"); `beam_thinned` False
        scatters the exact beam and reads the flux as baked; `direct_tau`
        marches toward the sun from each point all the way (a program of
        its own, compiled for the first such picture), and
        `near_voxels` is how far it marches before reading the grid
        otherwise (0: the grid alone); either raises past
        SUN_MARCH_MAX_VOXELS (sun_path_voxels);
        the gains scale the even and the first terms (the air's too);
        `air_dtau` and `air_dz` are the longest cells of the air (AIR_DTAU);
        `grid` False takes the air's light from the profile alone, without
        the air's grid; `up` False marches the air above the grid's top
        too, instead of reading it from its table (lm_up_fill);
        `on_step_voxels` is the ray on from the sea's step (None: the
        camera ray's, step_voxels). `lod_degrees` lets a step grow with its
        distance from the camera, as soar's lower tiers fly: no shorter
        than the distance times the angle's tangent (0: the same step at
        every distance, as every still is made). `surface_offset` is where
        the sea's waves sit (SceneState.surface_offset_m).

        `sea` is how the sea's reflection is found in air (seasky.MODES):
        "guided", a real facet's ray, with the sea's sky saying which;
        "table", the sea's sky alone, as soar flies; "traced", a facet's ray
        by the facets' own chances. A light without air is always traced.
        """
        modes = ("thinned", "scaled", "exact")
        if through not in modes:
            raise ValueError(f"through is one of {modes}; got {through!r}")
        reach = self.sun_path_voxels()
        marched = reach if direct_tau else min(near_voxels, reach)
        if marched > SUN_MARCH_MAX_VOXELS:
            raise ValueError(
                f"this would march {marched:.0f} voxels toward the sun from "
                f"each point (the longest path toward the sun in this field "
                f"is {reach:.0f}), over SUN_MARCH_MAX_VOXELS "
                f"({SUN_MARCH_MAX_VOXELS}): one thread could run for seconds "
                "and lose the device. March near_voxels=128 and read the "
                "rest from the grid at full resolution "
                "(LightMarcher(..., tau_divisor=1)) instead")
        if wind_speed is not None:
            lo, hi = WIND_RANGE_M_S
            if not lo <= wind_speed <= hi:
                raise ValueError(
                    f"the sea needs a wind speed from {lo:.2f} to {hi} m/s "
                    f"(WIND_RANGE_M_S); got {wind_speed}")
        if sea not in seasky.MODES:
            raise ValueError(f"sea is one of {seasky.MODES}; got {sea!r}")
        f, d, wgpu = self.field, self.device, self.wgpu
        light = self.light
        light.require_floor(wind_speed)
        if (abs(view.sun_azimuth - light.sun_azimuth) > 1e-6
                or abs(view.sun_elevation - light.sun_elevation) > 1e-6):
            raise ValueError("the view's sun is not the bake's")
        table = None
        if wind_speed is not None and light.air is not None \
                and sea != "traced":
            if self.sea_sky is None:
                self.sea_sky = seasky.SeaSky(self)
            table = self.sea_sky.params(sea)
        w, h = (int(v) for v in view.output_size)
        f.write_uniforms(light.sun_azimuth, light.sun_elevation, view=view,
                         surface_offset=surface_offset)
        scene = f.scene_group(
            light_tau=self.tau_tex,
            surface=None if wind_speed is None else "ocean")
        out = d.create_buffer(size=w * h * 16,
                              usage=(wgpu.BufferUsage.STORAGE
                                     | wgpu.BufferUsage.COPY_SRC))
        group = self.march_group(out, beam_thinned=beam_thinned)
        params = self._params(
            (w, h), sub=sub, step_voxels=step_voxels, seed=seed,
            through=modes.index(through), sun_disc=sun_disc,
            even_gain=even_gain,
            first_gain=first_gain, beam_thinned=beam_thinned,
            near_voxels=near_voxels, air_dtau=air_dtau, air_dz=air_dz,
            grid=grid, up=up, wind_speed=wind_speed, fov=view.fov,
            on_step_voxels=on_step_voxels, lod_degrees=lod_degrees,
            close_at=close_at, sea_sky=table)
        d.queue.write_buffer(self.capped_buf, 0, bytes(16))
        pipeline = self._pipeline(direct_tau)
        t0 = time.perf_counter()
        # Tiles of rows x cols, multiples of 8 (the workgroup) sized to
        # SUBMIT_BUDGET_S: whole rows while 8 of them fit it, else columns
        # of 8 rows (a dispatch too long to yield loses the device's
        # context).
        layout = params_layout()
        rows, cols, y0 = 8, w, 0
        while y0 < h:
            n = min(rows, h - y0)
            x0 = 0
            while x0 < w:
                c = min(cols, w - x0)
                layout.write(params, row_base=y0, col_base=x0)
                d.queue.write_buffer(self.params_buf, 0, params.tobytes())
                t1 = time.perf_counter()
                enc = d.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(pipeline)
                cp.set_bind_group(0, scene)
                cp.set_bind_group(1, f.empty_group)
                cp.set_bind_group(2, group)
                cp.dispatch_workgroups(math.ceil(c / 8), math.ceil(n / 8), 1)
                cp.end()
                d.queue.submit([enc.finish()])
                self.baker._wait()
                took = time.perf_counter() - t1
                x0 += c
                fit = n * c * SUBMIT_BUDGET_S / max(took, 1e-4)   # pixels
                if fit >= 8 * w:
                    rows, cols = -(-int(min(fit / w, h)) // 8) * 8, w
                else:
                    rows, cols = 8, max(8, int(fit) // 64 * 8)
            y0 += n
        seconds = time.perf_counter() - t0
        pix = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(
            h, w, 4)
        out.destroy()
        self._check_capped("the march")
        return MarchResult(radiance=pix[..., :3].copy(),
                           depth=pix[..., 3].copy(), seconds=seconds)
