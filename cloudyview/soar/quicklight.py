"""The quick light: the light witness's march reads, made without photons
(shader/quicklight/, whose params.wgsl says how)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import scattering
from . import shader
from .lightbake import (GRID_HEADROOM_M, GRID_M, GRID_MAX, LEVEL_DZ, LEVELS,
                        LUM, MU_BINS, PHI_BINS, SUBMIT_BUDGET_S, LightBaker,
                        air_description)
from .pathtracer import COX_MUNK

# The volume's sides (x and y: 2^k or 3 2^k, so that multigrid halves them)
# and the most cells it may have.
SIDES = tuple(sorted(m << k for m in (1, 3) for k in range(3, 9)))
VOLUME_CELLS = 1 << 21
Z_MOST = 128
ITERATIONS = 10                 # orders of scattering in clear air
ROUNDS = 2                      # of the air's column and the cloud in turn
CYCLES = 3                      # multigrid's V cycles
BANDS, AZIMUTHS = 6, 8          # the gather's directions
REACH = 0.4
PROFILE_POINTS = 256
SLOT = 256                      # a parameter block's stride (bytes)


def params_layout():
    return shader.program_struct("quicklight", "QlParams")


def volume_dims(shape, extent, most: int = VOLUME_CELLS) -> tuple:
    """The volume's cells along x, y and z for a field of `shape` voxels over
    `extent` metres: no finer than 3 voxels a side in x and y and 2 levels in
    z, at most `most` in all."""
    best = None
    for nx in SIDES:
        if nx > max(shape[0] / 3, SIDES[0]):
            continue
        ny = min(SIDES, key=lambda n: abs(math.log(
            n / (nx * extent[1] / extent[0]))))
        side = max(extent[0] / nx, extent[1] / ny)
        nz = max(extent[2] / (0.75 * side), 48)
        nz = int(min(nz, Z_MOST, max(shape[2] / 2, 8)) // 8) * 8
        nz = max(nz, 8)
        if nx * ny * nz <= most:
            best = (nx, ny, nz)
    return best


class QuickLight:
    """The passes on one field: make() gives a light for a sun and an air."""

    def __init__(self, baker: LightBaker):
        self.baker = baker
        self.field = f = baker.field
        self.wgpu, self.device = f.wgpu, f.device
        wgpu, d = self.wgpu, self.device
        self.module = d.create_shader_module(code=shader.specialize(
            shader.assemble_program("quicklight"), periodic=f.periodic,
            nested=False, uneven_levels=f.uneven, field_bricks=f.store.bricks))
        vis = wgpu.ShaderStage.COMPUTE
        rw = {"buffer": {"type": "storage"}}
        ro = {"buffer": {"type": "read-only-storage"}}
        out = {"storage_texture": {"access": "write-only",
                                   "format": "rgba16float",
                                   "view_dimension": "3d"}}
        kinds = {0: {"buffer": {"type": "uniform", "has_dynamic_offset": True}},
                 9: {"texture": {"sample_type": "float", "view_dimension": "3d"}},
                 10: {"sampler": {"type": "filtering"}}, 11: out, 12: out, 13: ro}
        self.uses = {
            "ql_kernel_fill": (0, 3), "ql_first_fill": (0, 17),
            "ql_clear": (0, 18), "ql_scatter": (0, 1, 2, 3, 17, 18),
            "ql_transport": (0, 1, 2, 16, 17, 18), "ql_views_fill": (0, 1, 2, 8, 16, 18),
            "ql_fill": (0, 4), "ql_graze": (0, 4), "ql_setup": (0, 4, 5, 6, 8),
            "ql_coarsen": (0, 5), "ql_relax": (0, 5, 6, 7),
            "ql_restrict": (0, 5, 6, 7), "ql_prolong": (0, 7),
            "ql_emit": (0, 4, 7, 11), "ql_shrink": (9, 11),
            "ql_gather": (0, 4, 8, 9, 10, 12, 13),
            "ql_grid": (0, 4, 8, 9, 10, 14), "ql_profile": (0, 4, 8, 9, 10, 18)}
        self.layouts, self.pipelines = {}, {}
        for name, uses in self.uses.items():
            lay = d.create_bind_group_layout(entries=[
                {"binding": b, "visibility": vis, **kinds.get(b, rw)}
                for b in uses])
            self.layouts[name] = lay
            self.pipelines[name] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, f.empty_layout, lay]),
                compute={"module": self.module, "entry_point": name})
        wrap = "repeat" if f.periodic else "clamp-to-edge"
        self.sampler = d.create_sampler(
            address_mode_u=wrap, address_mode_v=wrap,
            address_mode_w="clamp-to-edge", mag_filter="linear",
            min_filter="linear", mipmap_filter="linear")

    def _buffer(self, nbytes):
        U = self.wgpu.BufferUsage
        return self.device.create_buffer(size=max(int(nbytes), 16), usage=(
            U.STORAGE | U.COPY_SRC | U.COPY_DST))

    def make(self, *, sun_azimuth, sun_elevation, sun_irradiance, liquid, ice,
             air, tau_tex, wind_speed, margin, volume=None, cycles=CYCLES,
             iterations=ITERATIONS, bands=BANDS, azimuths=AZIMUTHS,
             reach=REACH, across=4.0, upward=0.3, taps=4, profile_points=PROFILE_POINTS,
             rounds=ROUNDS):
        f, d, wgpu = self.field, self.device, self.wgpu
        t_start = time.perf_counter()
        times = {}
        desc = air_description(air)
        e = np.asarray(sun_irradiance, np.float64)
        scale = float(e @ LUM)
        ext = np.subtract(f.bmax, f.bmin)
        dims = volume or volume_dims(f.shape, ext)
        cell = ext / dims
        levels_mg = 1
        nx, ny = dims[0], dims[1]
        while nx % 2 == 0 and ny % 2 == 0 and min(nx, ny) > 4:
            nx, ny, levels_mg = nx // 2, ny // 2, levels_mg + 1
        # where the bottom level can't be halved, it is relaxed longer
        margin = 0.0 if f.periodic else float(margin)
        period = ext[:2] + 2 * margin
        gx, gy = (int(min(max(round(v / GRID_M), 1), GRID_MAX)) for v in period)
        gz = int(min(LEVELS, math.ceil((f.bmax[2] + GRID_HEADROOM_M) / LEVEL_DZ)))
        grid_cell = period / (gx, gy)
        lo = np.asarray(f.bmin[:2]) - margin
        clear_sigma = np.array([across, across, upward]) / float(ext[2])
        lay = params_layout()
        lum = lambda v: float(np.mean(v))
        w_l, w_i = 1 - np.asarray(liquid.coalbedo), (
            None if ice is None else 1 - np.asarray(ice.coalbedo))
        base = lay.pack(
            dims=dims, taps=taps, cell=cell, clear_sigma=clear_sigma,
            sun_irradiance=e, flux_scale=scale, rayleigh=desc["rayleigh"],
            rayleigh_height=desc["rayleigh_height"],
            haze_albedo=desc["haze_albedo"], haze=desc["haze"],
            haze_height=desc["haze_height"], haze_g=desc["haze_g"],
            level_dz=LEVEL_DZ, levels=LEVELS,
            liquid_scaled=lum(1 - w_l * liquid.asymmetry),
            ice_scaled=0.0 if ice is None else lum(1 - w_i * ice.asymmetry),
            liquid_thin=lum(1 - w_l * scattering.PEAK_SHARE),
            ice_thin=0.0 if ice is None else lum(1 - w_i * scattering.PEAK_SHARE),
            cell_dims=self.baker.cell_dims, cell_voxels=self.baker.cell_voxels,
            has_ice=1 if f.ice_tex is not None else 0,
            sea_alpha2=0.0 if wind_speed is None else COX_MUNK[0] + COX_MUNK[1] * wind_speed,
            grid_lo=lo, grid_cell=grid_cell, grid_dims=(gx, gy, gz),
            profile_points=profile_points, bands=bands, azimuths=azimuths,
            reach=reach)
        sectors = bands * azimuths
        cells = int(np.prod(dims))
        all_cells = sum(cells >> (2 * l) for l in range(levels_mg))
        bins = MU_BINS * PHI_BINS
        B = {1: self._buffer(LEVELS * bins * 16), 2: self._buffer(LEVELS * bins * 16),
             3: self._buffer(bins * bins * 8), 4: self._buffer(cells * 16),
             5: self._buffer(all_cells * 16), 6: self._buffer(all_cells * 16),
             7: self._buffer(all_cells * 16),
             8: self._buffer(LEVELS * (3 + sectors) * 16),
             13: self.baker.majorant_buf,
             14: self._buffer(gx * gy * gz * 16),
             16: self._buffer(LEVELS * bins * 16), 17: self._buffer(bins * 8),
             18: self._buffer(gz * (sectors + 1) * 16)}
        U = wgpu.TextureUsage
        mips = 1 + int(math.log2(max(dims)))
        mips = min(mips, 5)
        em = d.create_texture(size=dims, dimension="3d", format="rgba16float",
                              mip_level_count=mips,
                              usage=U.STORAGE_BINDING | U.TEXTURE_BINDING | U.COPY_SRC)
        cx, cy, cz = self.baker.cell_dims
        even = d.create_texture(size=(cz, cy, cx), dimension="3d",
                                format="rgba16float",
                                usage=U.STORAGE_BINDING | U.TEXTURE_BINDING | U.COPY_SRC)
        f.write_uniforms(sun_azimuth, sun_elevation)
        scene = f.scene_group(light_tau=tau_tex, sea=wind_speed is not None)

        # -- the passes, in batches of one submit each ------------------
        def run(jobs):
            """jobs: (entry, params, groups, extra resources)."""
            blocks = b"".join(p.tobytes().ljust(SLOT, b"\0") for _, p, _, _ in jobs)
            ubuf = d.create_buffer_with_data(data=blocks, usage=wgpu.BufferUsage.UNIFORM)
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cache = {}
            for i, (name, p, groups, extra) in enumerate(jobs):
                key = (name, tuple(sorted((k, id(v)) for k, v in extra.items())))
                if key not in cache:
                    ents = []
                    for b in self.uses[name]:
                        if b == 0:
                            r = {"buffer": ubuf, "offset": 0, "size": lay.nbytes}
                        elif b in extra:
                            r = extra[b]
                        elif b == 9:
                            r = em.create_view()
                        elif b == 10:
                            r = self.sampler
                        elif b == 12:
                            r = even.create_view()
                        else:
                            r = {"buffer": B[b], "offset": 0, "size": B[b].size}
                        ents.append({"binding": b, "resource": r})
                    cache[key] = d.create_bind_group(layout=self.layouts[name], entries=ents)
                cp.set_pipeline(self.pipelines[name])
                cp.set_bind_group(0, scene)
                cp.set_bind_group(1, f.empty_group)
                cp.set_bind_group(2, cache[key], [i * SLOT] if 0 in self.uses[name] else [])
                cp.dispatch_workgroups(*groups)
            cp.end()
            d.queue.submit([enc.finish()])

        def P(**kw):
            p = base.copy(); lay.write(p, **kw); return p

        def clock(name, t0):
            self.baker._wait()
            times[name] = times.get(name, 0.0) + time.perf_counter() - t0

        def groups4(n):
            return tuple(math.ceil(v / 4) for v in n)

        def column(orders):
            jobs = []
            for _ in range(orders):
                jobs += [("ql_scatter", base, (math.ceil(bins / 64), LEVELS), {}),
                         ("ql_transport", base, (math.ceil(bins / 16),), {})]
            return jobs + [("ql_views_fill", base, (math.ceil(LEVELS / 16),), {})]

        # Slabs of field-x planes, sized to the budget.
        def slabs(name, planes, groups_yz, per):
            x0, n = 0, per
            t_all = time.perf_counter()
            while x0 < planes:
                n = min(n, planes - x0)
                t1 = time.perf_counter()
                g = groups_yz(n)
                run([(name, P(first=x0), g, {})])
                self.baker._wait()
                took = time.perf_counter() - t1
                x0 += n
                n = int(max(per, n * min(SUBMIT_BUDGET_S / max(took, 1e-4), 8) // per * per))
            times[name] = times.get(name, 0.0) + time.perf_counter() - t_all

        g4 = groups4(dims)
        slabs("ql_fill", dims[0], lambda n: (math.ceil(n / 4), g4[1], g4[2]), 4)
        run([("ql_graze", base, (math.ceil(dims[0] / 8), math.ceil(dims[1] / 8)), {})])
        level_dims = [(dims[0] >> l, dims[1] >> l, dims[2]) for l in range(levels_mg)]
        def relax(l, times_):
            n = level_dims[l]
            return [("ql_relax", P(level=l, colour=c),
                     (math.ceil(n[0] / 16), math.ceil(n[1] / 8)), {})
                    for _ in range(times_) for c in (0, 1)]
        def view(m):
            return em.create_view(base_mip_level=m, mip_level_count=1)
        def cycle():
            jobs = []
            for l in range(levels_mg - 1):
                jobs += relax(l, 1)
                jobs.append(("ql_restrict", P(level=l + 1), groups4(level_dims[l + 1]), {}))
            jobs += relax(levels_mg - 1, 8)
            for l in range(levels_mg - 2, -1, -1):
                jobs.append(("ql_prolong", P(level=l), groups4(level_dims[l]), {}))
                jobs += relax(l, 1)
            return jobs
        t0 = time.perf_counter()
        run([("ql_kernel_fill", base, (256, math.ceil(bins * bins / 16384)), {}),
             ("ql_first_fill", base, (math.ceil(bins / 64),), {}),
             ("ql_clear", base, (math.ceil(gz * (sectors + 1) / 64),), {})])
        clock("kernel", t0)
        def emit():
            jobs = [("ql_emit", base, g4, {11: view(0)})]
            for m in range(1, mips):
                n = [max(v >> m, 1) for v in dims]
                jobs.append(("ql_shrink", base, groups4(n), {9: view(m - 1), 11: view(m)}))
            return jobs + [("ql_profile", base, (math.ceil(gz * (sectors + 1) / 16),), {})]
        for r in range(rounds):
            t0 = time.perf_counter()
            run(column(iterations if r == 0 else iterations // 2)); clock("column", t0)
            t0 = time.perf_counter()
            jobs = [("ql_setup", base, g4, {})]
            if r == 0:
                for l in range(1, levels_mg):
                    jobs.append(("ql_coarsen", P(level=l), groups4(level_dims[l]), {}))
            for _ in range(cycles if r == 0 else 1):
                jobs += cycle()
            run(jobs); clock("diffusion", t0)
            t0 = time.perf_counter()
            run(emit()); clock("emission", t0)
        t0 = time.perf_counter()
        run(column(iterations // 2)); clock("column", t0)
        slabs("ql_gather", cx, lambda n: (math.ceil(cz / 4), math.ceil(cy / 4), n), 1)
        slabs("ql_grid", gx, lambda n: (math.ceil(n / 4), math.ceil(gy / 4), math.ceil(gz / 4)), 4)

        t0 = time.perf_counter()
        def read(b, shape):
            return np.frombuffer(d.queue.read_buffer(B[b]), np.float32).reshape(shape)
        sky = read(1, (LEVELS, MU_BINS, PHI_BINS, 4))[..., :3].astype(np.float64)
        grid = read(14, (gx, gy, gz, 4))[..., :3].astype(np.float64)
        radiance = sky
        times["read"] = time.perf_counter() - t0
        profile = radiance.sum(axis=(1, 2)) * (4 * math.pi / bins)
        self.debug = dict(buffers=B, emission=em, dims=dims, cell=cell, sky=sky,
                          levels=levels_mg)
        times["all"] = time.perf_counter() - t_start
        return dict(even=even, radiance=radiance * scale, profile=profile * scale,
                    grid=grid * scale, grid_cell=tuple(map(float, grid_cell)),
                    grid_lo=tuple(map(float, lo)), air=desc, times=times,
                    margin=margin)
