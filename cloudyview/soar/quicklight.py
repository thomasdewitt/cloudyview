"""The quick light: a BakedLight made without photons, in a tenth of a second
on a fast card and a second or two on a slow one, for glimpse.

What is solved, and how, is told at the head of shader/quicklight/params.wgsl.
This file sizes the grids, lists the passes in their order (_passes) and runs
them in jobs short enough for any card (_run). web/soar/quicklight.js is its
twin: tests/app/test_quicklight_js.py holds the lists of passes together, and
tests/renderer/test_quicklight_browser.py the light they make.

    quick = QuickLight(baker)                   # the pipelines, for one field
    ask = quick.outline(sun_azimuth=..., ...)   # the light, with nothing in it
    march = LightMarcher(baker, ask, ...)       # makes the depth toward the sun
    march.take(quick.fill(ask, march, ...))

QuickLight(baker, night=True) makes the night's, over the city: what a moon, a
sky and a floor of unit strength each put in the cloud, in a colour channel
each, for the march to give their colours (shader/city/nightsky.wgsl).
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from .. import atmosphere, scattering
from . import shader
from .lightbake import (GRID_HEADROOM_M, GRID_M, LEVEL_DZ, LEVELS, LUM, MU_BINS,
                        PHI_BINS, BakedLight, LightBaker,
                        air_description, describe_phase, ice_name)
from .pathtracer import COX_MUNK, SUN_HALF_ANGLE_DEG

# The volume's cells along x and y (each 2^k or 3 2^k, so that multigrid can
# halve them), and the most it has along z and in all.
SIDES = tuple(sorted(m << k for m in (1, 3) for k in range(3, 9)))
Z_MOST = 128
VOLUME_CELLS = 1 << 20
# Points a side averaged in one of its cells.
TAPS = 3
# The extinction diffusion is given in clear air, in units of one over the
# box's height, along x and y and along z. Fitted by the rms error of the
# cells' flux on four fields at two suns.
CLEAR_SIGMA = (8.0, 8.0, 0.15)
# Rounds of the air's column and the cloud in turn, each lit by the other; the
# orders of scattering the first column sums, half as many after; multigrid's
# V cycles in the first round, one after; and the relaxations of its coarsest
# level.
ROUNDS = 2
ORDERS = 6
CYCLES = 2
COARSEST_RELAXATIONS = 8
# The gather's directions, bands in the vertical by azimuths; its step over its
# distance; and the points averaged at each level for the column.
DIRECTIONS = 6, 8
REACH = 0.4
PROFILE_POINTS = 128
# The volume's copies, each half as fine, that the gather reads.
COPIES = 4
# The light from all around is made for blocks of so many of the march's cells a
# side in x and y (gather.wgsl's QL_BLOCK).
BLOCK = 2
# The most columns of the air's grid a side, GRID_M wide where that is fewer.
COLUMNS_MOST = 128

# The night's lights, as the light of a day's scene: the moon is a white surface's
# radiance of 1 in the red alone. The sky's and the floor's are the shader's.
NIGHT_IRRADIANCE = (math.pi, 0.0, 0.0)
# Its air: none, but for what the column's sums are divided by (m^-1).
NIGHT_AIR = atmosphere.Air(haze_dry=0.0, relative_humidity=0.0,
                           rayleigh=(1e-9,) * 3)

# The time a job may take on the card (s): a driver ends one at 2 s, and the
# screen waits for it.
BUDGET_S = 0.1
SLOT = 256                      # a parameter block's stride (bytes)

VOLUME_FORMAT = "rgba16float"
# The bindings of group 2 each entry point uses.
USES = {
    "ql_kernel_fill": (0, 3), "ql_first_fill": (0, 17), "ql_clear": (0, 18),
    "ql_sea_fill": (0, 21),
    "ql_scatter": (0, 1, 2, 3, 17, 18),
    "ql_transport": (0, 1, 2, 16, 17, 18, 21),
    "ql_views_fill": (0, 1, 2, 8, 16, 17, 18),
    "ql_sea_views": (0, 1, 7, 8, 18, 21),
    "ql_fill": (0, 4), "ql_depth": (0, 4), "ql_setup": (0, 4, 5, 6, 7, 8),
    "ql_coarsen": (0, 5), "ql_relax": (0, 5, 6, 7),
    "ql_restrict": (0, 5, 6, 7), "ql_prolong": (0, 7),
    "ql_emit": (0, 4, 7, 11), "ql_shrink": (9, 11),
    "ql_profile": (0, 4, 8, 9, 10, 18),
    "ql_gather": (0, 4, 7, 8, 9, 10, 13, 20),
    "ql_flux": (0, 4, 10, 12, 13, 19), "ql_grid": (0, 4, 7, 8, 9, 10, 14)}


def params_layout():
    """Where QlParams' members sit (structs.Layout)."""
    return shader.program_struct("quicklight", "QlParams")


def volume_dims(shape, extent) -> tuple:
    """The volume's cells along x, y and z for a field of `shape` voxels over
    `extent` metres: as many as VOLUME_CELLS allows, none finer than a
    voxel in x and y or 2 levels in z, and about as tall as wide."""
    best = None
    for nx in SIDES:
        if nx > max(shape[0], SIDES[0]):
            continue
        ny = min(SIDES, key=lambda n: abs(math.log(
            n / (nx * extent[1] / extent[0]))))
        side = max(extent[0] / nx, extent[1] / ny)
        nz = min(max(extent[2] / (0.75 * side), 48), Z_MOST,
                 max(shape[2] / 2, 8))
        nz = int(nz // 8) * 8
        if best is None or nx * ny * nz <= VOLUME_CELLS:
            best = (nx, ny, nz)
    return best


def block_dims(cell_dims) -> tuple:
    """The blocks of the march's cells along x, y and z."""
    cx, cy, cz = cell_dims
    return -(-cx // BLOCK), -(-cy // BLOCK), cz


def multigrid_levels(dims) -> list:
    """The cells of each of multigrid's levels: x and y halved together while
    both are even and over 4."""
    levels = [tuple(dims)]
    while all(n % 2 == 0 and n > 4 for n in levels[-1][:2]):
        x, y, z = levels[-1]
        levels.append((x // 2, y // 2, z))
    return levels


def quick_params(light: BakedLight, *, dims, bmin, bmax, liquid_coalbedo,
                 liquid_asymmetry, ice_coalbedo, ice_asymmetry,
                 mixed: bool, tau_lines, rain_coalbedo=None,
                 rain_asymmetry=None, directions=DIRECTIONS) -> np.ndarray:
    """QlParams for the outline `light`, but for the members each pass sets
    (first, level, colour), from plain numbers alone, so that the browser can
    be held to it word for word. `tau_lines` is LightMarcher.tau_lines."""
    extent = np.subtract(bmax, bmin)
    e = np.asarray(light.sun_irradiance, np.float64)

    def scaled(coalbedo, g):
        if coalbedo is None:
            return 0.0
        return float(np.mean(1.0 - (1.0 - np.asarray(coalbedo)) * g))
    air = light.air
    return params_layout().pack(
        dims=dims, taps=TAPS, cell=extent / dims,
        clear_sigma=np.array(CLEAR_SIGMA) / extent[2],
        sun_irradiance=e, flux_scale=float(e @ LUM),
        rayleigh=air["rayleigh"], rayleigh_height=air["rayleigh_height"],
        haze_albedo=air["haze_albedo"], haze=air["haze"],
        haze_height=air["haze_height"], haze_g=air["haze_g"],
        level_dz=light.level_dz, levels=LEVELS,
        liquid_scaled=scaled(liquid_coalbedo, liquid_asymmetry),
        ice_scaled=scaled(ice_coalbedo, ice_asymmetry),
        rain_scaled=scaled(rain_coalbedo, rain_asymmetry),
        cell_dims=light.sun.shape[:3], cell_voxels=light.cell_voxels,
        mixed=1 if mixed else 0,
        sea_alpha2=(0.0 if light.wind_speed is None
                    else COX_MUNK[0] + COX_MUNK[1] * light.wind_speed),
        grid_lo=light.air_grid_lo, grid_cell=light.air_grid_cell,
        grid_dims=light.air_grid.shape[:3], profile_points=PROFILE_POINTS,
        bands=directions[0], azimuths=directions[1], reach=REACH,
        **({} if tau_lines is None else
           {f"tau_{k}": v for k, v in tau_lines._asdict().items()}))


@dataclasses.dataclass
class _Pass:
    """One dispatch: an entry point, its workgroups, the parameters it sets
    itself, the resources it does not share (by binding), and about how long
    it takes beside the others (`cost`: ms on a Radeon 610M)."""
    entry: str
    groups: tuple
    cost: float
    params: dict = dataclasses.field(default_factory=dict)
    copies: tuple = ()          # ql_emission's copy read, and the one written


def _groups(cells, size) -> tuple:
    return tuple(-(-int(n) // s) for n, s in zip(cells, size))


def _passes(dims, cell_dims, grid_dims, sectors, night: bool = False) -> list:
    """Every pass of a light that looks in `sectors` directions, in order.
    Without air to scatter it the column's light is summed at once, and none
    is wanted of the air's grid."""
    orders = 1 if night else ORDERS
    bins = MU_BINS * PHI_BINS
    levels = multigrid_levels(dims)
    cells = [math.prod(d) / 1e6 for d in levels]              # millions
    box = _groups(dims, (4, 4, 4))
    means = grid_dims[2] * (sectors + 1)

    def column(orders):
        return [p for _ in range(orders) for p in (
            _Pass("ql_scatter", (-(-bins // 64), LEVELS), 1.7),
            _Pass("ql_transport", (-(-bins // 32),), 1.1, {"colour": 0}),
            _Pass("ql_transport", (-(-bins // 32),), 1.1, {"colour": 1}))
            ] + [_Pass("ql_views_fill", (-(-LEVELS // 16),), 1.8),
                 _Pass("ql_sea_views", (1,), 6.0)]

    def relax(level, times):
        across = _groups(levels[level][:2], (16, 8))
        return [_Pass("ql_relax", across, 14.0 * cells[level],
                      {"level": level, "colour": colour})
                for _ in range(times) for colour in (0, 1)]

    def cycle():
        last = len(levels) - 1
        down = [p for l in range(last) for p in relax(l, 1) + [
            _Pass("ql_restrict", _groups(levels[l + 1], (4, 4, 4)),
                  18.0 * cells[l], {"level": l + 1})]]
        up = [p for l in reversed(range(last)) for p in [
            _Pass("ql_prolong", _groups(levels[l], (4, 4, 4)),
                  3.0 * cells[l], {"level": l})] + relax(l, 1)]
        return down + relax(last, COARSEST_RELAXATIONS) + up

    def emission():
        out = [_Pass("ql_emit", box, 4.5 * cells[0], copies=(None, 0))]
        for m in range(1, COPIES):
            half = [max(n >> m, 1) for n in dims]
            out.append(_Pass("ql_shrink", _groups(half, (4, 4, 4)),
                             8.0 * cells[0] / 8 ** m, copies=(m - 1, m)))
        return out + [_Pass("ql_profile", (-(-means // 16),),
                            PROFILE_POINTS * means * 1.6e-5)]

    todo = [_Pass("ql_kernel_fill", (256, -(-bins * bins // 16384)), 7.5),
            _Pass("ql_first_fill", (-(-bins // 64),), 0.3),
            _Pass("ql_sea_fill", (256, -(-(bins // 2) * (bins // 2 + 1) // 16384)), 13.0),
            _Pass("ql_clear", (-(-means // 64),), 0.3)]
    todo += [_Pass("ql_fill", (1, box[1], box[2]),
                   2.4 * TAPS ** 3 * cells[0] / box[0], {"first": 4 * i})
             for i in range(box[0])]
    todo.append(_Pass("ql_depth", _groups(dims[:2], (8, 8)), 5.0 * cells[0]))
    for r in range(ROUNDS):
        todo += column(orders if r == 0 else -(-orders // 2))
        todo.append(_Pass("ql_setup", box, 25.0 * cells[0]))
        if r == 0:
            todo += [_Pass("ql_coarsen", _groups(levels[l], (4, 4, 4)),
                           12.0 * cells[l], {"level": l})
                     for l in range(1, len(levels))]
        for _ in range(CYCLES if r == 0 else 1):
            todo += cycle()
        todo += emission()
    todo += column(-(-orders // 2))
    bx, by, cz = block_dims(cell_dims)
    todo += [_Pass("ql_gather", _groups((cz, by, 1), (4, 4, 1)),
                   cz * by * sectors * 6e-5, {"first": x})
             for x in range(bx)]
    cx, cy, _ = cell_dims
    todo += [_Pass("ql_flux", _groups((cz, cy, 4), (4, 4, 4)),
                   4 * cz * cy * 2e-5, {"first": x})
             for x in range(0, cx, 4)]
    if night:
        return todo
    gx, gy, gz = grid_dims
    todo += [_Pass("ql_grid", (1, -(-gy // 4), -(-gz // 4)),
                   4 * gy * gz * sectors * 3e-4, {"first": x})
             for x in range(0, gx, 4)]
    return todo


class QuickLight:
    """The quick light's pipelines for the field of a LightBaker, whose
    cells and majorants it shares: the day's, or the `night`'s over the
    city."""

    def __init__(self, baker: LightBaker, night: bool = False):
        self.baker, self.night = baker, bool(night)
        self.field = f = baker.field
        self.wgpu, self.device = wgpu, d = f.wgpu, f.device
        module = d.create_shader_module(code=shader.specialize(
            shader.assemble("quicklight"), city=self.night, **f.switches()))
        volume = {"storage_texture": {
            "access": "write-only", "format": VOLUME_FORMAT,
            "view_dimension": "3d"}}
        kinds = {0: {"buffer": {"type": "uniform"}},
                 9: {"texture": {"sample_type": "float", "view_dimension": "3d"}},
                 10: {"sampler": {"type": "filtering"}},
                 11: volume, 12: volume, 14: volume, 20: volume,
                 19: {"texture": {"sample_type": "float", "view_dimension": "3d"}},
                 13: {"buffer": {"type": "read-only-storage"}}}
        self.layouts, self.pipelines = {}, {}
        for name, uses in USES.items():
            layout = d.create_bind_group_layout(entries=[
                {"binding": b, "visibility": wgpu.ShaderStage.COMPUTE,
                 **kinds.get(b, {"buffer": {"type": "storage"}})}
                for b in uses])
            self.layouts[name] = layout
            self.pipelines[name] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, f.empty_layout, layout]),
                compute={"module": module, "entry_point": name})
        wrap = "repeat" if f.periodic else "clamp-to-edge"
        self.sampler = d.create_sampler(
            address_mode_u=wrap, address_mode_v=wrap,
            address_mode_w="clamp-to-edge", mag_filter="linear",
            min_filter="linear", mipmap_filter="linear")

    def outline(self, *, sun_azimuth: float, sun_elevation: float,
                sun_irradiance, liquid: "scattering.PhaseFunction", ice, air,
                wind_speed, margin: float, rain=None,
                sun_half_angle_deg: float = SUN_HALF_ANGLE_DEG) -> BakedLight:
        """What fill() is to make, as LightBaker.bake() takes it: a light
        that says all of what it is for and holds no light yet."""
        f = self.field
        if f.periodic:
            margin = 0.0
        period = np.subtract(f.bmax[:2], f.bmin[:2]) + 2.0 * margin
        columns = [int(min(max(round(v / GRID_M), 1), COLUMNS_MOST))
                   for v in period]
        tops = int(min(LEVELS, math.ceil(
            (f.bmax[2] + GRID_HEADROOM_M) / LEVEL_DZ)))

        def none(*shape):
            return np.broadcast_to(np.float32(0.0), shape)
        return BakedLight(
            sun=none(*self.baker.cell_dims, 3), sun_se=None, sky=None,
            sky_se=None, complete=none(*self.baker.cell_dims) > 0,
            cell_voxels=self.baker.cell_voxels, shape=tuple(f.shape),
            bmin=tuple(f.bmin), bmax=tuple(f.bmax), periodic=f.periodic,
            fingerprint=f.fingerprint, sun_azimuth=float(sun_azimuth),
            sun_elevation=float(sun_elevation),
            sun_half_angle_deg=sun_half_angle_deg,
            sun_irradiance=tuple(float(v) for v in sun_irradiance),
            sky_fingerprint=None,
            phase=describe_phase((liquid, ice, rain)),
            photons={"sun": 0}, stats={"seed": 0, "rounds": 0},
            ice=ice_name(ice), rain=rain is not None,
            air=air_description(air), margin=float(margin),
            level_dz=LEVEL_DZ, profile=none(LEVELS, 3),
            profile_radiance=none(LEVELS, MU_BINS, PHI_BINS, 3),
            air_grid=none(*columns, tops, 3),
            air_grid_cell=tuple(float(v) for v in period / columns),
            air_grid_lo=tuple(float(v) - margin for v in f.bmin[:2]),
            wind_speed=wind_speed, made_by="quick")

    def night_outline(self, *, moon_azimuth: float, moon_elevation: float,
                      liquid: "scattering.PhaseFunction", ice,
                      rain=None) -> BakedLight:
        """What fill() is to make of the night's three lights."""
        return self.outline(
            sun_azimuth=moon_azimuth, sun_elevation=moon_elevation,
            sun_irradiance=NIGHT_IRRADIANCE, liquid=liquid, ice=ice, rain=rain,
            air=NIGHT_AIR, wind_speed=None, margin=0.0)

    def fill(self, light: BakedLight, march, *,
             liquid: "scattering.PhaseFunction", ice, rain=None,
             directions=DIRECTIONS) -> BakedLight:
        """The outline `light` with its light in it. `march` is the outline's
        LightMarcher, whose grid of the optical depth toward the sun this
        reads; `directions` are DIRECTIONS or fewer. The night's is without
        air: what there is between a cloud and the eye is the city's
        (shader/city/nightsky.wgsl)."""
        t0 = time.perf_counter()
        f, d, wgpu = self.field, self.device, self.wgpu
        dims = volume_dims(f.shape, np.subtract(f.bmax, f.bmin))
        cell_dims, grid_dims = light.sun.shape[:3], light.air_grid.shape[:3]
        params = quick_params(
            light, dims=dims, bmin=f.bmin, bmax=f.bmax,
            liquid_coalbedo=liquid.coalbedo, liquid_asymmetry=liquid.asymmetry,
            ice_coalbedo=None if ice is None else ice.coalbedo,
            ice_asymmetry=None if ice is None else ice.asymmetry,
            rain_coalbedo=None if rain is None else rain.coalbedo,
            rain_asymmetry=None if rain is None else rain.asymmetry,
            mixed=f.shares_tex is not None, tau_lines=march.tau_lines,
            directions=directions)
        cells = math.prod(dims)
        every = sum(math.prod(n) for n in multigrid_levels(dims))
        bins, sectors = MU_BINS * PHI_BINS, math.prod(directions)
        rows = {1: LEVELS * bins, 2: LEVELS * bins, 4: cells, 5: every,
                6: every, 7: every, 8: (LEVELS + 1) * (3 + sectors),
                16: LEVELS * bins,
                18: grid_dims[2] * (sectors + 1),
                21: bins // 2 * (bins // 2 + 1)}             # vec4s
        usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                 | wgpu.BufferUsage.COPY_DST)
        shared = {b: d.create_buffer(size=16 * n, usage=usage)
                  for b, n in rows.items()}
        shared[3] = d.create_buffer(size=8 * bins * bins, usage=usage)
        shared[17] = d.create_buffer(size=8 * bins, usage=usage)
        held = list(shared.values())
        shared[13] = self.baker.majorant_buf
        shared = {b: {"buffer": v, "offset": 0, "size": v.size}
                  for b, v in shared.items()}
        textures = (wgpu.TextureUsage.STORAGE_BINDING
                    | wgpu.TextureUsage.TEXTURE_BINDING
                    | wgpu.TextureUsage.COPY_SRC)
        emission = d.create_texture(size=dims, dimension="3d",
                                    format=VOLUME_FORMAT,
                                    mip_level_count=COPIES, usage=textures)
        flux = d.create_texture(size=cell_dims[::-1], dimension="3d",
                                format=VOLUME_FORMAT, usage=textures)
        shared[9] = emission.create_view()
        shared[10] = self.sampler
        air = d.create_texture(size=grid_dims, dimension="3d",
                               format=VOLUME_FORMAT, usage=textures)
        around = d.create_texture(size=block_dims(cell_dims), dimension="3d",
                                  format=VOLUME_FORMAT, usage=textures)
        shared[19] = shared[20] = around.create_view()
        shared[12] = flux.create_view()
        shared[14] = air.create_view()
        copies = [emission.create_view(base_mip_level=m, mip_level_count=1)
                  for m in range(COPIES)]
        f.write_uniforms(light.sun_azimuth, light.sun_elevation)
        self._run(_passes(dims, cell_dims, grid_dims, sectors, self.night),
                  params, shared, copies, f.scene_group(
                      light_tau=march.tau_tex,
                      surface=None if light.wind_speed is None else "ocean"))

        def read(binding, *shape):
            data = d.queue.read_buffer(shared[binding]["buffer"])
            return np.frombuffer(data, np.float32).reshape(*shape, 4)[..., :3]
        scale = float(np.asarray(light.sun_irradiance) @ LUM)
        radiance = read(1, LEVELS, MU_BINS, PHI_BINS) * scale
        texels = f.read_texture(flux, np.float16, 4)     # (cx, cy, cz, 4)
        made = dataclasses.replace(
            light, sun=texels[..., :3] * np.float32(scale),
            complete=texels[..., 3] > 0,
            profile=radiance.sum(axis=(1, 2)) * np.float32(4 * math.pi / bins),
            profile_radiance=radiance,
            air_grid=f.read_texture(air, np.float16, 4)[..., :3]
            .transpose(2, 1, 0, 3).astype(np.float32))
        for resource in (*held, emission, around, flux, air):
            resource.destroy()
        made.stats["sun"] = {"seconds": time.perf_counter() - t0}
        return dataclasses.replace(made, air=None) if self.night else made

    def _run(self, passes, params, shared, copies, scene) -> None:
        """Run `passes` in jobs of about BUDGET_S, each sized by what the
        last one's cost came to in time."""
        d, f = self.device, self.field
        layout = params_layout()
        blocks = np.zeros((len(passes), SLOT // 4), np.float32)
        for block, p in zip(blocks, passes):
            block[:params.size] = params
            layout.write(block[:params.size], **p.params)
        uniforms = d.create_buffer_with_data(
            data=blocks, usage=self.wgpu.BufferUsage.UNIFORM)

        def group(p, k):
            # Every pass has a bind group of its own, for its own parameters.
            own = dict(shared)
            own[0] = {"buffer": uniforms, "offset": k * SLOT,
                      "size": layout.nbytes}
            if p.copies:
                read, write = p.copies
                own[11] = copies[write]
                if read is not None:
                    own[9] = copies[read]
            return d.create_bind_group(
                layout=self.layouts[p.entry], entries=[
                    {"binding": b, "resource": own[b]} for b in USES[p.entry]])

        at, per_cost = 0, 1e-3               # s per unit of cost, to begin
        while at < len(passes):
            t0 = time.perf_counter()
            cost, begun = 0.0, at
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_bind_group(0, scene)
            cp.set_bind_group(1, f.empty_group)
            while at < len(passes) and (at == begun or (
                    cost + passes[at].cost) * per_cost <= BUDGET_S):
                p = passes[at]
                cp.set_pipeline(self.pipelines[p.entry])
                cp.set_bind_group(2, group(p, at))
                cp.dispatch_workgroups(*p.groups)
                cost += p.cost
                at += 1
            cp.end()
            d.queue.submit([enc.finish()])
            self.baker._wait()
            took = time.perf_counter() - t0
            # No more than 8 times quicker from one job to the next.
            per_cost = max(took / cost, per_cost / 8)
        uniforms.destroy()
