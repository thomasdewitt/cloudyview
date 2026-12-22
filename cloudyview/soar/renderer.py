"""SoarRenderer: the shader on a GPU, through wgpu.

One renderer holds a device, the shader module of one surface (shader.py),
that surface's tile, and one uploaded field. render() draws a view of it:
each accumulated pass draws the city if there is one (passgraph.py), then the
cloud march, then a pass that folds the new sample into a running mean. The browser
app runs the same shader files, so a picture made here is the picture soar
shows.

The volume texture is indexed width=z, height=y, depth=x, which means a
C-order (nx, ny, nz) numpy array is already in the right byte order. Do not
transpose.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Tuple

import numpy as np

from .. import levels
from . import fieldbricks, passgraph, shader
from .blocktable import BlockTable
from .tiers import LIGHT_CACHE_DIVISOR, QUALITY_PRESETS
from .surfaces import (SURFACE_DIRS, SURFACE_FORMAT_CHANNELS,
                       SURFACE_TILE_SCHEMAS, check_surface,
                       decode_surface_level, surface_cell_m,
                       surface_level_files)
from .uniforms import (SLOT_BAKE_SLICE, SLOT_LENS_DT, UNIFORM_NBYTES,
                       SceneState, ViewState, pack_uniforms)

# Passes render() accumulates when the caller does not say.
STILL_ACCUMULATE_FRAMES = 64
# How long one submitted band of a pass should take, in seconds, and how many
# pixels the first band of a frame covers before anything is known about the
# scene's cost. See SoarRenderer.render: macOS's GPU watchdog kills a command
# buffer that runs too long.
SUBMIT_BUDGET_S = 0.25
INITIAL_BAND_PIXELS = 65536

# The march's own output for one pass. Half precision is plenty for a single
# sample: its round-off is ~0.03 8-bit levels, unbiased, and it averages away.
SAMPLE_FORMAT = "rgba16float"
# The baked light cache: optical depth to the sun and optical depth overhead.
LIGHT_CACHE_FORMAT = "rg16float"
# The running mean. It is a feedback loop: this pass's output is the next
# pass's input, so its round-off does not average away, it accumulates. In
# half precision the mean drifts darker with the number of passes (~10 8-bit
# levels from 1 to 1024 passes). Full precision removes that.
ACCUM_FORMAT = "rgba32float"
# What the march reads of a traced surface: (radiance, t) of the city under
# each pixel. t runs to 1e30 on a miss and to tens of km on a hit, so it needs
# float32. The march only ever textureLoad()s it.
SURFACE_FORMAT = "rgba32float"
# The veil drawn beside the surface (veil_pack in
# shader/passes.wgsl): half-float radiance and opacity and an f32 depth,
# packed as uints so that no float conversion touches the bits.
VEIL_FORMAT = "rgba32uint"
# The night city's cloud layer (city/cloudlayer.wgsl).
CLOUD_LAYER_FORMAT = "rgba32uint"

# Folds one pass's sample into the running mean:
# mean = prev * prev_weight + sample * sample_weight.
_ACCUM_SHADER = """
struct AccumUniforms { prev_weight: f32, sample_weight: f32, _p0: f32, _p1: f32 };
@group(0) @binding(0) var<uniform> au: AccumUniforms;
@group(0) @binding(1) var sample_tex: texture_2d<f32>;
@group(0) @binding(2) var prev_tex: texture_2d<f32>;
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(frag_pos.xy);
    let s = textureLoad(sample_tex, xy, 0);
    if (au.prev_weight <= 0.0) { return vec4<f32>(s.rgb, 1.0); }
    let prev = textureLoad(prev_tex, xy, 0);
    return vec4<f32>(prev.rgb * au.prev_weight + s.rgb * au.sample_weight, 1.0);
}
"""

# Lens water, after accumulation: the accumulated image seen through the wet
# lens (lens_apply in shader/lens.wgsl), with the lens state that
# fs_lens_state (shader/passes.wgsl) wrote. The browser's present pass
# includes the same lens.wgsl; this is the same pass without the present's
# dither (image.quantize_uint8 dithers when a Python render is saved).
_LENS_POST_SHADER = """
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lens_state_tex: texture_2d<f32>;
fn lens_src(uv: vec2<f32>) -> vec3<f32> { return lens_bilinear(src_tex, uv); }
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let rgb = textureLoad(src_tex, vec2<i32>(frag_pos.xy), 0).rgb;
    let st = textureLoad(lens_state_tex, vec2<i32>(0, 0), 0);
    return vec4<f32>(lens_apply(rgb, frag_pos.xy / dims, dims.x / dims.y,
                                vec2<f32>(1.0) / dims, st), 1.0);
}
"""


def scene_uneven(state: SceneState) -> bool:
    """Whether `state`'s levels need the height tables (UNEVEN_LEVELS)."""
    return (levels.uneven(state.z_levels)
            or (bool(state.nested) and levels.uneven(state.nest_z_levels)))


def step_voxel(box, dims, uneven: bool) -> float:
    """The voxel the march's steps are sized by: the smallest side, or on
    uneven levels the smaller horizontal one, which the shader shortens
    where a layer is thinner (volume.wgsl sample_level_at)."""
    voxel = np.asarray(box, np.float64) / np.asarray(dims, np.float64)
    return float(np.min(voxel[:2] if uneven else voxel))


def write_r16_volume(device, tex, sigma: np.ndarray,
                     slab_texels: int = 1 << 24) -> None:
    """Write (nx, ny, nz) `sigma` into r16float texture `tex` (nz, ny, nx),
    at most `slab_texels` texels per call. See
    SoarRenderer._write_r16_volume, which says why it goes in slabs."""
    nx, ny, nz = sigma.shape
    step = max(1, slab_texels // max(1, ny * nz))
    for i0 in range(0, nx, step):
        slab = np.ascontiguousarray(sigma[i0:i0 + step], dtype=np.float16)
        device.queue.write_texture(
            {"texture": tex, "origin": (0, 0, i0)}, slab,
            {"bytes_per_row": nz * 2, "rows_per_image": ny},
            (nz, ny, slab.shape[0]))


class SoarRenderer:
    """A device, one surface's shader, and one uploaded field.

    Stateful and reusable on purpose: a video or a demo bake renders hundreds
    of frames of one field, and re-creating the device or re-uploading a
    400 MB volume per frame would cost more than the rendering.
    """

    def __init__(self, *, periodic: bool = True, nested: bool = False,
                 tone_map: bool = True, surface: str = "ocean", device=None,
                 shader_source: Optional[str] = None,
                 uneven_levels: bool = False):
        """`surface` is what the world stands on: "ocean" or the night "city".
        Each has its own shader module and its own tile at binding 3, both
        fixed here, so the surface belongs to the renderer and not to a
        frame. The SceneState passed to each render must say the same
        surface, and the same `periodic` and `nested`.

        `tone_map=False` compiles the tone map out, and render() then returns
        linear radiance.

        `uneven_levels` compiles in the height tables (UNEVEN_LEVELS): for a
        scene whose z_levels or nest_z_levels are uneven, and only for one.

        `shader_source` replaces the shader files for `surface`
        (shader.assemble(surface), without the switch header). It is how
        tools/soar_shader_ab.py renders two revisions of the shader on one
        device to compare them.
        """
        import wgpu                                    # local: GPU only on use
        self.wgpu = wgpu
        if device is None:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            device = adapter.request_device_sync()
        self.device = device
        self.periodic = bool(periodic)
        self.nested = bool(nested)
        self.uneven_levels = bool(uneven_levels)
        self.tone_map = bool(tone_map)
        self.surface = check_surface(surface)

        # One module per set of compile-time switches (see _spec), compiled
        # when a render first asks for it. None is compiled here: FIELD_BRICKS
        # is the field's, so the first is compiled with the upload
        # (upload_volume).
        self._shader_source = (shader_source if shader_source is not None
                               else shader.assemble(self.surface))
        self._modules = {}
        self._pipelines = {}
        self._accum_module = device.create_shader_module(code=_ACCUM_SHADER)

        self._uniform_buf = device.create_buffer(
            size=UNIFORM_NBYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._accum_buf = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

        self._vol_sampler = device.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
            address_mode_w="clamp-to-edge", mag_filter="linear", min_filter="linear")
        # The periodic read of the same volume. Texture axes: u indexes field
        # z (never periodic), v field y, w field x. Repeat on the two lateral
        # axes makes the filtering exact across the wrap seam (sample_level
        # in shader/volume.wgsl).
        self._vol_wrap_sampler = device.create_sampler(
            address_mode_u="clamp-to-edge", address_mode_v="repeat",
            address_mode_w="repeat", mag_filter="linear", min_filter="linear")
        self._ocean_sampler = device.create_sampler(
            address_mode_u="repeat", address_mode_v="repeat",
            mag_filter="linear", min_filter="linear", mipmap_filter="linear")

        self._vol_tex = None
        self._store, self._owns_store = None, False
        self._nest_tex = self._dummy_volume()
        # Binding 7 starts as the same 1x1x1 zero texture the nest uses;
        # bake_light_cache replaces it with a real cache, and render() calls
        # that whenever the cache is not the one for its scene and sun
        # (_light_cache_key says which it holds).
        self._light_tau_tex = self._dummy_volume()
        self._light_cache_key = None
        # Binding 8 is the browser's ice-detection mode. It is never read
        # here (u.ice_mode stays 0), but the layout requires it.
        self._ice_frac_tex = self._dummy_volume()
        # Bindings 9 and 10, the height tables of the outer level and the
        # nest: stand-ins until a scene with uneven levels is rendered
        # (_set_levels; _levels_key says which levels they hold).
        self._level_z_tex = self._dummy_table()
        self._nest_level_z_tex = self._dummy_table()
        self._levels_key = None
        # Group 1's stand-ins: what the march reads there over a surface
        # it draws itself.
        self._surface_dummy = self.device.create_texture(
            size=(1, 1, 1), dimension="2d", format=SURFACE_FORMAT,
            usage=self.wgpu.TextureUsage.TEXTURE_BINDING)
        self._veil_dummy = self.device.create_texture(
            size=(1, 1, 1), dimension="2d", format=VEIL_FORMAT,
            usage=self.wgpu.TextureUsage.TEXTURE_BINDING)
        self._light_cache_dims = None
        # Binding 3 is the surface's tile (the ocean's normals, the city's
        # density).
        self._ocean_tex = self._load_surface_tile()
        self._targets = None
        self._bind_group = None
        self._band_rows = {}
        self._build_pipelines()

    # -- resources ---------------------------------------------------------

    def _dummy_volume(self):
        """A 1x1x1 volume of zero. Every binding of the layout must be bound
        whether or not the shader reads it (the nest, the light cache)."""
        wgpu = self.wgpu
        tex = self.device.create_texture(
            size=(1, 1, 1), dimension="3d", format="r16float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture(
            {"texture": tex}, np.zeros(1, np.float16).tobytes(),
            {"bytes_per_row": 2, "rows_per_image": 1}, (1, 1, 1))
        return tex

    def _dummy_table(self):
        """A 1x1 height table, bound where there is none to read."""
        return self._table_texture(np.zeros((1, 1, 4), np.float32))

    def _table_texture(self, table: np.ndarray):
        """A height table (levels.height_table) as an rgba32float texture."""
        wgpu = self.wgpu
        rows, width = table.shape[:2]
        tex = self.device.create_texture(
            size=(width, rows, 1), dimension="2d", format="rgba32float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture(
            {"texture": tex}, np.ascontiguousarray(table, np.float32).tobytes(),
            {"bytes_per_row": width * 16, "rows_per_image": rows},
            (width, rows, 1))
        return tex

    def _set_levels(self, state: SceneState) -> None:
        """Bind the height tables of `state`'s levels (under UNEVEN_LEVELS;
        otherwise the stand-ins stay). A level whose heights are even, or
        not given, gets the table of its even levels."""
        if not self.uneven_levels:
            return
        key = (None if state.z_levels is None else tuple(state.z_levels),
               None if state.nest_z_levels is None
               else tuple(state.nest_z_levels),
               tuple(state.bmin), tuple(state.bmax),
               None if state.nest_bmin is None else tuple(state.nest_bmin),
               None if state.nest_bmax is None else tuple(state.nest_bmax))
        if key == self._levels_key:
            return
        nz = self._store.shape[2]
        z = (levels.even_levels(nz, state.bmin[2], state.bmax[2])
             if state.z_levels is None else state.z_levels)
        self._level_z_tex.destroy()
        self._level_z_tex = self._table_texture(levels.height_table(z))
        if self.nested:
            nest_nz = self._nest_tex.size[0]
            nest_z = (levels.even_levels(nest_nz, state.nest_bmin[2],
                                         state.nest_bmax[2])
                      if state.nest_z_levels is None else state.nest_z_levels)
            self._nest_level_z_tex.destroy()
            self._nest_level_z_tex = self._table_texture(
                levels.height_table(nest_z))
        self._levels_key = key
        self._bind_group = None
        self._light_cache_key = None

    def _load_surface_tile(self):
        """The tile bound at binding 3: pre-built mips, level by level.

        Which tile depends on the surface: the ocean's wave normals or the
        city's density field (both rgba16float). Each tile's meta.json names
        its format, files, encoding and compression. `self.surface_meta` is
        the loaded meta.json, where a caller reads the cell size and tile
        extent that SceneState has to be told (surfaces.surface_cell_m).
        """
        import gzip
        import json
        wgpu = self.wgpu
        tile_dir = SURFACE_DIRS[self.surface]
        meta = json.loads((tile_dir / "meta.json").read_text())
        expected = SURFACE_TILE_SCHEMAS[self.surface]
        if meta.get("schema") != expected:
            raise RuntimeError(
                f"{tile_dir}/meta.json is schema {meta.get('schema')!r}; this "
                f"renderer reads {expected!r}. Re-run "
                "tools/export_web_assets.py, or update the shader with it.")
        n, mips = int(meta["n"]), int(meta["mips"])
        fmt = meta.get("format", "rgba16float")
        texel_bytes = SURFACE_FORMAT_CHANNELS[fmt] * 2
        self.surface_meta = meta
        tex = self.device.create_texture(
            size=(n, n, 1), dimension="2d", format=fmt,
            mip_level_count=mips,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        for level, name in enumerate(surface_level_files(meta)):
            side = max(1, n >> level)
            raw = (tile_dir / name).read_bytes()
            if meta.get("compression") == "gzip":
                raw = gzip.decompress(raw)
            try:
                data = decode_surface_level(raw, side, meta)
            except RuntimeError as exc:
                raise RuntimeError(f"{tile_dir.name}/{name}: {exc}") from None
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": level}, data,
                {"bytes_per_row": side * texel_bytes, "rows_per_image": side},
                (side, side, 1))
        return tex

    def upload_volume(self, sigma: np.ndarray, *, bricks=None) -> None:
        """Upload the extinction field.

        `sigma` is (nx, ny, nz) — the field itself, with no border of any
        kind. A C-order array of that shape is already z-fastest, which is
        exactly the byte order a texture of size (nz, ny, nx) wants, so there
        is no transpose here and adding one is a bug.

        There is nothing to pad and nothing to wrap. What the field does at
        its edges (a linear taper into zero, or the periodic lateral wrap) is
        computed by the shader (sample_level in shader/volume.wgsl) from the
        texels uploaded here, so a 2048-cell axis fits a 2048-texel limit.

        It is stored as one texture of every voxel or as its bricks that
        hold cloud, by fieldbricks.store_as_bricks' rule; `bricks` (True or
        False) says which instead, for a test or a timing. A renderer may be
        given fields of either form one after another: the form is a switch
        of every module (FIELD_BRICKS), and the modules of both are kept.
        """
        wgpu = self.wgpu
        nx, ny, nz = sigma.shape
        limit = self.device.limits.get("max-texture-dimension-3d", 2048)
        if max(nx, ny, nz) > limit:
            raise ValueError(
                f"Volume {nx}x{ny}x{nz} exceeds this device's 3D texture "
                f"limit of {limit} on one axis.")
        # Every voxel in one texture, or the field's bricks that hold cloud
        # (fieldbricks.py): bindings 1 and 11, the block's row 21, and the
        # modules' FIELD_BRICKS.
        self.share_volume(fieldbricks.FieldStore(self.device, sigma,
                                                 bricks=bricks))
        self._owns_store = True

    def share_volume(self, store: "fieldbricks.FieldStore") -> None:
        """Read the field from `store`, a field already on this renderer's
        device, whose owner keeps it there for as long as this renderer
        draws."""
        if self._store is not None and self._owns_store:
            self._store.destroy()
        self._store, self._owns_store = store, False
        self._vol_tex = self._store.vol
        self._light_cache_key = None
        self._bind_group = None
        # The default lighting (the march to the sun at every sample), so
        # that a shader that does not compile fails here and not at the
        # first frame.
        self._module_for(self._spec(light_cache=False))

    # Texels per write_texture call: the fp16 copy of the field is made a
    # slab at a time, never whole.
    _UPLOAD_SLAB_TEXELS = 1 << 24

    def _write_r16_volume(self, tex, sigma: np.ndarray) -> None:
        """Write (nx, ny, nz) `sigma` into r16float texture `tex` (nz, ny, nx).

        In slabs along x, the texture's depth, so the fp16 copy is a slab's
        and not the field's (a whole-field copy and its bytes are two fp16
        fields on top of the float one: 8.3 GB at 2048 x 2048 x 495). An
        x-slab of a C-order (nx, ny, nz) array is contiguous
        and z-fastest, exactly a run of the texture's depth slices, so the
        texels written are the same bytes in the same places as one whole
        write. queue.write_texture, never copy_buffer_to_texture: the 256-byte
        bytes_per_row rule applies to buffer copies, and nz*2 almost never
        satisfies it.
        """
        write_r16_volume(self.device, tex, sigma, self._UPLOAD_SLAB_TEXELS)

    def upload_nest(self, sigma: np.ndarray) -> None:
        """Upload the finer level bound at binding 5.

        Always tapered to zero at its edges, even in a periodic domain: that
        taper is how the nest blends out into the coarse field around it,
        which is a different thing from the outer domain's wrap. The shader
        applies it; like the outer level, this is the bare (nx, ny, nz) field.
        """
        if not self.nested:
            raise RuntimeError(
                "This renderer was built with nested=False, so the shader has "
                "NESTED compiled to false and would ignore the nest.")
        wgpu = self.wgpu
        nx, ny, nz = sigma.shape
        if self._nest_tex is not None:
            self._nest_tex.destroy()
        self._nest_tex = self.device.create_texture(
            size=(nz, ny, nx), dimension="3d", format="r16float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self._write_r16_volume(self._nest_tex, sigma)
        self._light_cache_key = None
        self._bind_group = None

    # -- pipelines ---------------------------------------------------------

    def _build_pipelines(self):
        wgpu = self.wgpu
        d = self.device
        tex3d = {"sample_type": "float", "view_dimension": "3d"}
        table = {"sample_type": "unfilterable-float", "view_dimension": "2d"}
        vis = wgpu.ShaderStage.FRAGMENT
        self._ray_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": vis,
             "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": vis, "texture": tex3d},
            {"binding": 2, "visibility": vis,
             "sampler": {"type": "filtering"}},
            {"binding": 3, "visibility": vis,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            {"binding": 4, "visibility": vis,
             "sampler": {"type": "filtering"}},
            {"binding": 5, "visibility": vis, "texture": tex3d},
            {"binding": 6, "visibility": vis,
             "sampler": {"type": "filtering"}},
            {"binding": 7, "visibility": vis, "texture": tex3d},
            {"binding": 8, "visibility": vis, "texture": tex3d},
            {"binding": 9, "visibility": vis, "texture": table},
            {"binding": 10, "visibility": vis, "texture": table},
            {"binding": 11, "visibility": vis,
             "texture": {"sample_type": "uint", "view_dimension": "3d"}},
        ])
        self._ray_pipeline_layout = d.create_pipeline_layout(
            bind_group_layouts=[self._ray_layout])
        # Group 1 of the march and of the passes that continue a picture.
        # Binding 0 is the traced surface and binding 2 the veil, both read
        # by the march; binding 1 the previous state of a pass that has one
        # (fs_lens_state). They are only ever textureLoad()ed, so declaring
        # the 32-bit float formats unfilterable is right. The bake, which
        # reads none of them, is laid out without this group.
        unfilterable = {"sample_type": "unfilterable-float",
                        "view_dimension": "2d"}
        self._surface_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": unfilterable},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": unfilterable},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "uint", "view_dimension": "2d"}},
        ])
        self._march_pipeline_layout = d.create_pipeline_layout(
            bind_group_layouts=[self._ray_layout, self._surface_layout])
        # The picture over a layer of clouds (city/cloudlayer.wgsl): the
        # surface, the veil and the layer.
        uint = {"sample_type": "uint", "view_dimension": "2d"}
        self._over_clouds_layout = d.create_bind_group_layout(entries=[
            {"binding": b, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": texture}
            for b, texture in ((0, unfilterable), (2, uint), (7, uint))])
        self._over_clouds_pipeline_layout = d.create_pipeline_layout(
            bind_group_layouts=[self._ray_layout, self._over_clouds_layout])
        # A surface traced before the march (the city): its passes, and the
        # table they read. None over the sea.
        self._graph = self._table = None
        if passgraph.surface_passes(self.surface):
            self._table = BlockTable(d, wgpu, self._ocean_tex.size[0])
            self._graph = passgraph.PassGraph(
                d, wgpu, self.surface, self._ray_layout, self._table.layout)

        self._accum_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "float", "view_dimension": "2d"}},
            # The accumulator is rgba32float, which core WebGPU declares
            # unfilterable. This pass only ever textureLoad()s it; declared
            # this way, a sampled read would fail validation instead of
            # silently needing a device feature.
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "2d"}},
        ])
        self._accum_pipeline = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[self._accum_layout]),
            vertex={"module": self._accum_module, "entry_point": "vs_main"},
            fragment={"module": self._accum_module, "entry_point": "fs_main",
                      "targets": [{"format": ACCUM_FORMAT}]},
            primitive={"topology": "triangle-list"})

        # Lens water: the post pass, and the state it reads (two 1x1 texels
        # that fs_lens_state alternates between; both start dry, all zeros).
        unfilterable = {"sample_type": "unfilterable-float",
                        "view_dimension": "2d"}
        self._lens_layout = d.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": unfilterable},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": unfilterable}])
        lens_module = d.create_shader_module(
            code=(shader.SHADER_DIR / "lens.wgsl").read_text()
            + _LENS_POST_SHADER)
        self._lens_post_pipeline = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[self._lens_layout]),
            vertex={"module": lens_module, "entry_point": "vs_main"},
            fragment={"module": lens_module, "entry_point": "fs_main",
                      "targets": [{"format": ACCUM_FORMAT}]},
            primitive={"topology": "triangle-list"})
        self._lens_state = [
            d.create_texture(
                size=(1, 1, 1), dimension="2d", format=SURFACE_FORMAT,
                usage=(wgpu.TextureUsage.RENDER_ATTACHMENT
                       | wgpu.TextureUsage.TEXTURE_BINDING
                       | wgpu.TextureUsage.COPY_SRC
                       | wgpu.TextureUsage.COPY_DST))
            for _ in range(2)]
        self._lens_index = 0
        self._lens_groups = None
        self._lens_out = None

    def _spec(self, *, light_cache: bool, ahead_march: bool = True,
              fine_gradient: bool = True) -> dict:
        """The module's compile-time switches: this renderer's attributes
        as they stand now and the form the field is stored in, plus a
        lighting method. Every module and pipeline cache here keys on the
        whole of it, so an attribute changed after construction, or a field
        of the other form, can never be served a module compiled for the old
        value."""
        if self._store is None:
            raise RuntimeError("No volume uploaded; call upload_volume() first.")
        return dict(periodic=self.periodic, nested=self.nested,
                    uneven_levels=self.uneven_levels,
                    field_bricks=self._store.bricks,
                    tone_map=self.tone_map,
                    light_cache=bool(light_cache),
                    ahead_march=bool(ahead_march),
                    fine_gradient=bool(fine_gradient))

    def _module_for(self, spec: dict):
        key = tuple(sorted(spec.items()))
        module = self._modules.get(key)
        if module is None:
            code = shader.specialize(self._shader_source, **spec)
            module = self.device.create_shader_module(code=code)
            self._modules[key] = module
        return module

    def _pipeline_for(self, entry_point: str, target_format, spec: dict,
                      layout=None, depth_stencil=None):
        """`layout` defaults to the scene group alone; the march, which also
        reads the traced surface, passes _march_pipeline_layout.
        `target_format` is one format, or a tuple of them (which may be
        empty) for an entry point with another number of outputs."""
        formats = ((target_format,) if isinstance(target_format, str)
                   else tuple(target_format))
        key = (entry_point, formats, tuple(sorted(spec.items())))
        pipeline = self._pipelines.get(key)
        if pipeline is None:
            module = self._module_for(spec)
            pipeline = self.device.create_render_pipeline(
                layout=layout or self._ray_pipeline_layout,
                vertex={"module": module, "entry_point": "vs_main"},
                fragment={"module": module, "entry_point": entry_point,
                          "targets": [{"format": f} for f in formats]},
                primitive={"topology": "triangle-list"},
                depth_stencil=depth_stencil)
            self._pipelines[key] = pipeline
        return pipeline

    def _ray_pipeline_for(self, view: "ViewState"):
        """The march pipeline for the lighting method `view` asks for: the
        same flag pack_uniforms writes into the block, so the block and the
        compiled method cannot disagree."""
        return self._pipeline_for("fs_main", SAMPLE_FORMAT, self._view_spec(view),
                                  layout=self._march_pipeline_layout)

    def _cloud_layer(self, targets, stride: int) -> dict:
        """The cloud layer of these targets, a marched ray every `stride`
        pixels, and the group the picture is drawn with."""
        layer = targets["clouds"]
        if layer is None or layer["stride"] != stride:
            size = tuple(-(-n // stride) for n in targets["size"])
            tex = self._make_target(size, CLOUD_LAYER_FORMAT)
            layer = targets["clouds"] = {
                "stride": stride, "size": size, "texture": tex,
                "group": self.device.create_bind_group(
                    layout=self._over_clouds_layout, entries=[
                        {"binding": 0,
                         "resource": targets["surface"].create_view()},
                        {"binding": 2,
                         "resource": targets["veil"].create_view()},
                        {"binding": 7, "resource": tex.create_view()}])}
        return layer

    def _view_spec(self, view: "ViewState") -> dict:
        """The compile-time switches `view` asks for: its lighting method."""
        return self._spec(light_cache=view.light_cache,
                          ahead_march=view.ahead_march,
                          fine_gradient=view.fine_gradient)

    def _bake_pipeline(self):
        """The light cache's bake: one field-x plane of the cache per draw,
        into a 2D target the caller copies into the 3D cache texture.
        fs_bake_light does not read the lighting switch, so it is built on
        the default method (as the browser's is)."""
        return self._pipeline_for("fs_bake_light", LIGHT_CACHE_FORMAT,
                                  self._spec(light_cache=False))

    def _surface_pipelines(self) -> dict:
        """The traced surface's pipelines, by passgraph's keys. No lighting
        method reaches them, so they are compiled once for all of them."""
        spec = self._spec(light_cache=False)
        return {key: self._pipeline_for(p["entry"], p["formats"], spec,
                                        layout=p["layout"],
                                        depth_stencil=p["depth_stencil"])
                for key, p in self._graph.pipeline_specs.items()}

    def _ensure_targets(self, size):
        """This size's render targets, with the textures and groups the
        traced surface's passes need. Made once per size and kept."""
        if self._targets is None or self._targets["size"] != size:
            graph = self._graph.make_targets(size) if self._graph else {}
            self._targets = {
                "size": size, "sample": self._make_target(size, SAMPLE_FORMAT),
                "accum": [self._make_target(size, ACCUM_FORMAT),
                          self._make_target(size, ACCUM_FORMAT)],
                "graph": graph,
                "graph_groups": self._graph.bind(graph) if graph else [],
                "surface": graph.get("surface"), "veil": graph.get("veil"),
                "clouds": None,
                # Group 1 for the march: this size's final surface and veil.
                "surface_group": self._group1(
                    graph.get("surface", self._surface_dummy),
                    self._surface_dummy, graph.get("veil", self._veil_dummy)),
            }
        return self._targets

    def _make_target(self, size, fmt):
        """A render target."""
        wgpu = self.wgpu
        w, h = size
        usage = (wgpu.TextureUsage.RENDER_ATTACHMENT
                 | wgpu.TextureUsage.TEXTURE_BINDING
                 | wgpu.TextureUsage.COPY_SRC)
        return self.device.create_texture(
            size=(w, h, 1), dimension="2d", format=fmt, usage=usage)

    def _group1(self, final, prev, veil):
        return self.device.create_bind_group(
            layout=self._surface_layout, entries=[
                {"binding": 0, "resource": final.create_view()},
                {"binding": 1, "resource": prev.create_view()},
                {"binding": 2, "resource": veil.create_view()}])

    def _ensure_bind_group(self):
        if self._bind_group is not None:
            return self._bind_group
        if self._vol_tex is None:
            raise RuntimeError("No volume uploaded; call upload_volume() first.")
        self._bind_group = self.device.create_bind_group(
            layout=self._ray_layout, entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buf,
                                            "offset": 0, "size": UNIFORM_NBYTES}},
                {"binding": 1, "resource": self._vol_tex.create_view()},
                {"binding": 2, "resource": self._vol_sampler},
                {"binding": 3, "resource": self._ocean_tex.create_view()},
                {"binding": 4, "resource": self._ocean_sampler},
                {"binding": 5, "resource": self._nest_tex.create_view()},
                {"binding": 6, "resource": self._vol_wrap_sampler},
                {"binding": 7, "resource": self._light_tau_tex.create_view()},
                {"binding": 8, "resource": self._ice_frac_tex.create_view()},
                {"binding": 9, "resource": self._level_z_tex.create_view()},
                {"binding": 10,
                 "resource": self._nest_level_z_tex.create_view()},
                {"binding": 11, "resource": self._store.index.create_view()},
            ])
        return self._bind_group

    def _check_scene(self, state: SceneState) -> None:
        """The surface, periodicity and nest are compiled in at construction.

        A SceneState that disagrees would pack the night colours into a shader
        reading them as sunlight (or the reverse), or describe one tile to a
        shader holding another, and render something plausible and wrong. So
        it is an error.
        """
        if state.surface != self.surface:
            raise RuntimeError(
                f"This renderer was built for the {self.surface} — its "
                "specialization is compiled and its tile bound — but the "
                f"scene says surface={state.surface!r}. Build a renderer for "
                "the scene you mean to render.")
        # Periodicity and the nest are compiled in the same way (the
        # PERIODIC_DOMAIN and NESTED switches); the scene's row 20.x and
        # rows 7-8 (the nest) describing something else would be packed and
        # ignored.
        if bool(state.periodic) != self.periodic or bool(state.nested) != self.nested:
            raise RuntimeError(
                f"This renderer was compiled with periodic={self.periodic}, "
                f"nested={self.nested}, but the scene says "
                f"periodic={bool(state.periodic)}, nested={bool(state.nested)}. "
                "Build a renderer for the scene you mean to render.")
        # The levels' heights likewise (UNEVEN_LEVELS), and they must be the
        # field's: as many as it has, with the box half a layer beyond them.
        if self._vol_tex is not None and state.z_levels is not None:
            levels.check_box(state.z_levels, state.bmin[2], state.bmax[2],
                             self._store.shape[2])
        if state.nested and state.nest_z_levels is not None:
            levels.check_box(state.nest_z_levels, state.nest_bmin[2],
                             state.nest_bmax[2], self._nest_tex.size[0])
        uneven = scene_uneven(state)
        if uneven != self.uneven_levels:
            raise RuntimeError(
                f"This renderer was compiled with uneven_levels="
                f"{self.uneven_levels}, but the scene's levels are "
                f"{'uneven' if uneven else 'even'}. Build a renderer for the "
                "scene you mean to render.")
        self._set_levels(state)

    # -- the light cache -----------------------------------------------------

    @staticmethod
    def _light_cache_key_for(state: SceneState, view: ViewState) -> tuple:
        """What a baked cache is the cache of, apart from the field itself
        (an upload discards the cache): the sun, whether the domain wraps,
        and the boxes. The bake chooses its own light step, so the scene's
        is not part of it."""
        return (float(view.sun_azimuth), float(view.sun_elevation),
                bool(state.periodic),
                tuple(float(v) for v in state.bmin),
                tuple(float(v) for v in state.bmax),
                None if state.z_levels is None
                else tuple(float(v) for v in state.z_levels),
                bool(state.nested)
                and (tuple(float(v) for v in state.nest_bmin),
                     tuple(float(v) for v in state.nest_bmax)))

    def bake_light_cache(self, state: SceneState, view: ViewState, *,
                         divisor: int = LIGHT_CACHE_DIVISOR
                         ) -> Tuple[int, int, int]:
        """Bake the light cache: at every cache voxel, the optical depth
        toward `view`'s sun and the optical depth of the cloud overhead.

        Every render reads the second (it is the sky visibility), and a
        render with view.light_cache=True reads the first instead of
        marching to the sun per cloud sample. render() bakes when the cache
        is not the one for its field, boxes and sun, so calling this
        directly is only needed to choose `divisor`, the linear resolution
        reduction against the volume grid (1 = one cache texel per voxel).

        The bake's sun marches step at the High tier's light step (that many
        of the level's smallest voxels), with no angular LOD, whatever
        `state.dt_light` is. The browser bakes the same way, so one cache
        serves every tier and does not depend on which render asked for it.

        The bake is one fs_bake_light draw per field-x plane, copied into the
        3D cache. Returns the cache dims (nx, ny, nz) in field axis order.
        """
        wgpu = self.wgpu
        if self._vol_tex is None:
            raise RuntimeError("No volume uploaded; call upload_volume() first.")
        self._check_scene(state)
        if not (1 <= int(divisor) <= 8):
            raise ValueError(f"divisor must be in [1, 8]; got {divisor}.")
        divisor = int(divisor)
        # Volume texture is (w=nz, h=ny, d=nx); the cache mirrors it.
        vx, vy, vz = self._store.shape
        cz = max(1, -(-vz // divisor))
        cy = max(1, -(-vy // divisor))
        cx = max(1, -(-vx // divisor))

        self._light_tau_tex.destroy()
        self._light_tau_tex = self.device.create_texture(
            size=(cz, cy, cx), dimension="3d", format=LIGHT_CACHE_FORMAT,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self._light_cache_dims = (cx, cy, cz)
        self._light_cache_key = self._light_cache_key_for(state, view)
        self._bind_group = None
        bind_group = self._ensure_bind_group()

        slice_tex = self.device.create_texture(
            size=(cz, cy, 1), dimension="2d", format=LIGHT_CACHE_FORMAT,
            usage=(wgpu.TextureUsage.RENDER_ATTACHMENT
                   | wgpu.TextureUsage.COPY_SRC))
        slice_view = slice_tex.create_view()

        light_step = QUALITY_PRESETS["high"]["light_step_factor"]
        box = np.subtract(state.bmax, state.bmin)
        bake_state = dataclasses.replace(
            state, dt_light=step_voxel(box, (vx, vy, vz),
                                       self.uneven_levels) * light_step)
        if state.nested:
            nz, ny, nx = self._nest_tex.size
            nest_box = np.subtract(state.nest_bmax, state.nest_bmin)
            bake_state.dt_light_nest = step_voxel(
                nest_box, (nx, ny, nz), self.uneven_levels) * light_step
        base = pack_uniforms(bake_state, view,
                          field=self._store.shape)
        bake_pipeline = self._bake_pipeline()
        for ix in range(cx):
            u = base.copy()
            u[SLOT_BAKE_SLICE] = float(ix)
            self.device.queue.write_buffer(self._uniform_buf, 0, u.tobytes())
            enc = self.device.create_command_encoder()
            rp = enc.begin_render_pass(color_attachments=[{
                "view": slice_view, "load_op": "clear", "store_op": "store",
                "clear_value": (0.0, 0.0, 0.0, 1.0)}])
            rp.set_pipeline(bake_pipeline)
            rp.set_bind_group(0, bind_group)
            rp.draw(3)
            rp.end()
            enc.copy_texture_to_texture(
                {"texture": slice_tex, "mip_level": 0, "origin": (0, 0, 0)},
                {"texture": self._light_tau_tex, "mip_level": 0,
                 "origin": (0, 0, ix)},
                (cz, cy, 1))
            self.device.queue.submit([enc.finish()])
        return (cx, cy, cz)

    def _draw_banded(self, slot, size, submit_budget_s: float,
                     encode) -> None:
        """Draw a picture of `size` in horizontal bands, one command buffer
        per band, waiting on the device between them (render() says why).
        `encode(encoder, rows)` encodes the `rows` (y, count) of it, clearing
        its targets with the first band and keeping them after.

        The band height aims each submit at `submit_budget_s` from the
        measured cost of the last one, and is remembered per `slot` and size,
        so cheap frames settle to one band.
        """
        w, h = size
        # The first band of a new size is small, so that even a pathological
        # scene cannot run long before the host knows what it costs.
        band_rows = self._band_rows.get(
            (size, slot), max(1, min(h, INITIAL_BAND_PIXELS // max(w, 1))))
        y = 0
        while y < h:
            rows = min(band_rows, h - y)
            enc = self.device.create_command_encoder()
            encode(enc, (y, rows))
            t0 = time.perf_counter()
            self.device.queue.submit([enc.finish()])
            # wgpu-py 0.32's on_submitted_work_done_sync is broken (its C
            # callback is declared with the wrong arity); a blocking device
            # poll is what its map_sync waits on.
            self.device._poll_wait()
            elapsed = time.perf_counter() - t0
            y += rows
            # Never more than doubling: a band of cheap sky says little about
            # the cloud rows below it.
            per_row = max(elapsed, 1e-4) / rows
            band_rows = int(max(1, min(2 * band_rows, h,
                                       submit_budget_s / per_row)))
        self._band_rows[(size, slot)] = band_rows

    def _table_group(self):
        """The city's block table as the passes bind it, worked out from the
        tile the first time."""
        if not self._table.filled:
            self._table.fill(self._module_for(self._spec(light_cache=False)),
                             self._ocean_tex.create_view(),
                             surface_cell_m(self.surface,
                                            self.surface_meta))
        return self._table.group

    def _draw_surface(self, targets, bind_group, size, submit_budget_s,
                      timestamps=None) -> None:
        """The traced surface and its veil under this frame's rays."""
        pipelines = self._surface_pipelines()
        table = self._table_group()
        self._draw_banded("surface", size, submit_budget_s,
                          lambda enc, rows: self._graph.encode(
                              enc, bind_group, table, pipelines,
                              targets["graph"], targets["graph_groups"],
                              size, rows, timestamps))

    def _draw_march(self, targets, bind_group, view, size, submit_budget_s,
                    timestamps=None) -> None:
        """This frame's sample: the march, over the surface, or a layer of
        clouds marched for some of the pixels and the picture drawn from it
        (view.cloud_stride)."""

        def draw(slot, texture, texture_size, pipeline, group):
            target = texture.create_view()

            def encode(enc, rows):
                y, count = rows
                desc = {} if timestamps is None else {
                    "timestamp_writes": timestamps(slot)}
                rp = enc.begin_render_pass(color_attachments=[
                    {"view": target, "load_op": "clear" if y == 0 else "load",
                     "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)}],
                    **desc)
                rp.set_pipeline(pipeline)
                rp.set_bind_group(0, bind_group)
                rp.set_bind_group(1, group)
                rp.set_scissor_rect(0, y, texture_size[0], count)
                rp.draw(3)
                rp.end()

            self._draw_banded(slot, texture_size, submit_budget_s, encode)

        surface = targets["surface_group"]
        if not view.cloud_stride:
            draw("march", targets["sample"], size,
                 self._ray_pipeline_for(view), surface)
            return
        spec = self._view_spec(view)
        layer = self._cloud_layer(targets, view.cloud_stride)
        draw("clouds", layer["texture"], layer["size"],
             self._pipeline_for("fs_clouds", CLOUD_LAYER_FORMAT, spec,
                                layout=self._march_pipeline_layout), surface)
        draw("over clouds", targets["sample"], size,
             self._pipeline_for("fs_over_clouds", SAMPLE_FORMAT, spec,
                                layout=self._over_clouds_pipeline_layout),
             layer["group"])

    # -- rendering ---------------------------------------------------------

    def render(self, state: SceneState, view: ViewState, *,
               frames: int = STILL_ACCUMULATE_FRAMES,
               lens_dt: Optional[float] = None,
               submit_budget_s: float = SUBMIT_BUDGET_S) -> np.ndarray:
        """Accumulate `frames` passes at a fixed camera and read the result.

        The camera and scene do not change across passes, so the weights are
        a plain uniform average and the result is exactly
        mean(sample_0 .. sample_{frames-1}). Pass 0 is not jittered within
        the pixel; every later pass is. The browser does the same, and a
        render with all passes jittered, or none, would differ from it.

        Each pass is drawn in horizontal bands, one command buffer per band,
        and the host waits for each band before submitting the next. This is
        what lets a slow frame finish at all: a 4K march toward a grazing sun
        is a single fragment draw that can run for tens of seconds, and
        macOS's GPU watchdog kills any command buffer that runs that long
        (IOGPUScheduler "eRestartRequest", seen on an M1; the restart also
        discards the WindowServer's work, so the whole machine freezes). The
        killed tiles come back as whatever was in memory, typically NaN.
        `submit_budget_s` is the wall-clock time each band aims for; the band
        height adapts to it from the measured cost of the last band. The
        image is the same however it is banded, because a fragment's value
        does not depend on the scissor.

        `lens_dt`, when given, advances the lens-water state by that many
        seconds and returns the image seen through the wet lens.

        Returns (h, w, 3) float64, tone-mapped to [0, 1] by the shader (or
        linear radiance from a renderer built with tone_map=False). It is
        read back from the float accumulator, so nothing is quantised on the
        way out. Raises if any pixel is non-finite: the shader cannot
        produce one, so it is always a frame the GPU did not finish.
        """
        if frames < 1:
            raise ValueError(f"frames must be >= 1; got {frames}.")
        if not submit_budget_s > 0.0:
            raise ValueError(f"submit_budget_s must be > 0; got {submit_budget_s}.")
        self._check_scene(state)
        if self._light_cache_key != self._light_cache_key_for(state, view):
            self.bake_light_cache(state, view)
        w, h = view.render_size
        targets = self._ensure_targets((w, h))
        bind_group = self._ensure_bind_group()
        sample_view = targets["sample"].create_view()
        queue = self.device.queue

        accum_index = 0
        for i in range(frames):
            pass_view = ViewState(**{**view.__dict__,
                                     "frame_index": view.frame_index + i,
                                     "subpixel": i >= 1,
                                     "jitter_scale": 1.0})
            u = pack_uniforms(state, pass_view, field=self._store.shape,
                              tone_mapped=self.tone_map)
            queue.write_buffer(self._uniform_buf, 0, u.tobytes())
            prev_w = 0.0 if i == 0 else i / (i + 1.0)
            samp_w = 1.0 if i == 0 else 1.0 / (i + 1.0)
            queue.write_buffer(
                self._accum_buf, 0,
                np.array([prev_w, samp_w, 0.0, 0.0], np.float32).tobytes())

            # The surface under this frame's rays, then the march over it:
            # same uniforms, same frame, same pixels, pass by pass and each
            # pass band by band.
            if self._graph is not None:
                self._draw_surface(targets, bind_group, (w, h),
                                   submit_budget_s)
            self._draw_march(targets, bind_group, view, (w, h),
                             submit_budget_s)

            prev_tex = targets["accum"][accum_index]
            out_tex = targets["accum"][1 - accum_index]
            accum_bg = self.device.create_bind_group(
                layout=self._accum_layout, entries=[
                    {"binding": 0, "resource": {"buffer": self._accum_buf,
                                                "offset": 0, "size": 16}},
                    {"binding": 1, "resource": sample_view},
                    {"binding": 2, "resource": prev_tex.create_view()},
                ])
            enc = self.device.create_command_encoder()
            ap = enc.begin_render_pass(color_attachments=[{
                "view": out_tex.create_view(), "load_op": "clear",
                "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)}])
            ap.set_pipeline(self._accum_pipeline)
            ap.set_bind_group(0, accum_bg)
            ap.draw(3)
            ap.end()
            queue.submit([enc.finish()])
            accum_index = 1 - accum_index

        final = targets["accum"][accum_index]
        if lens_dt is not None:
            final = self._lens_pass(state, view, final, lens_dt, (w, h))
        img = self._read_back(final, w, h)
        bad = ~np.isfinite(img).all(axis=-1)
        if bad.any():
            rows = np.flatnonzero(bad.any(axis=1))
            raise RuntimeError(
                f"{int(bad.sum())} of {w * h} pixels came back non-finite "
                f"(rows {rows.min()}-{rows.max()}). The shader cannot produce "
                "one, so the GPU did not finish this frame — on macOS that is "
                "the GPU watchdog killing a command buffer (check `log show "
                "--predicate 'eventMessage CONTAINS \"GPURestart\"'`). Lower "
                "submit_budget_s, or the resolution.")
        return img

    # --- lens water -----------------------------------------------------------

    def reset_lens(self) -> None:
        """A dry lens (both state texels zero), for the start of a video."""
        zero = np.zeros(4, np.float32).tobytes()
        for tex in self._lens_state:
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)}, zero,
                {"offset": 0, "bytes_per_row": 16, "rows_per_image": 1},
                (1, 1, 1))

    def lens_state(self) -> np.ndarray:
        """The current lens state texel (wetness, w*, 0, 0)."""
        return self._read_back_texel(self._lens_state[self._lens_index])

    def through_lens(self, state: SceneState, view: ViewState,
                     picture: np.ndarray, dt: float) -> np.ndarray:
        """`picture`, `view`'s (height, width, 3) display values from
        another march, through the lens `dt` seconds after the last one: what
        render(lens_dt=) does to its own."""
        self._check_scene(state)
        h, w = picture.shape[:2]
        if (w, h) != tuple(view.render_size):
            raise ValueError(f"the picture is {w} x {h} and the view "
                             f"{view.render_size}")
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :3] = picture
        usage = self.wgpu.TextureUsage
        source = self.device.create_texture(
            size=(w, h, 1), dimension="2d", format=ACCUM_FORMAT,
            usage=usage.TEXTURE_BINDING | usage.COPY_DST)
        self.device.queue.write_texture(
            {"texture": source}, rgba,
            {"bytes_per_row": 16 * w, "rows_per_image": h}, (w, h, 1))
        out = self._read_back(
            self._lens_pass(state, view, source, dt, (w, h)), w, h)
        source.destroy()
        return out

    def _lens_pass(self, state: SceneState, view: ViewState, final, dt: float,
                   size):
        """One step of the lens state (fs_lens_state in shader/passes.wgsl,
        dt in u.lens_dt), then the accumulated image `final` through it
        (shader/lens.wgsl). Returns the texture the post pass wrote."""
        if not (math.isfinite(dt) and dt >= 0.0):
            raise ValueError(f"lens_dt must be a finite dt >= 0; got {dt}.")
        w, h = size
        if self._lens_groups is None:
            # Group 1 for the state pass: the previous state.
            self._lens_groups = [
                self._group1(self._surface_dummy, tex, self._veil_dummy)
                for tex in self._lens_state]
        if self._lens_out is None or self._lens_out[0] != (w, h):
            self._lens_out = ((w, h), self._make_target((w, h), ACCUM_FORMAT))
        u = pack_uniforms(state, view,
                          field=self._store.shape)
        u[SLOT_LENS_DT] = dt
        self.device.queue.write_buffer(self._uniform_buf, 0, u.tobytes())
        prev, nxt = self._lens_index, 1 - self._lens_index
        pipeline = self._pipeline_for("fs_lens_state", SURFACE_FORMAT,
                                      self._view_spec(view),
                                      layout=self._march_pipeline_layout)
        enc = self.device.create_command_encoder()
        sp = enc.begin_render_pass(color_attachments=[{
            "view": self._lens_state[nxt].create_view(), "load_op": "clear",
            "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 0.0)}])
        sp.set_pipeline(pipeline)
        sp.set_bind_group(0, self._ensure_bind_group())
        sp.set_bind_group(1, self._lens_groups[prev])
        sp.draw(3)
        sp.end()
        group = self.device.create_bind_group(
            layout=self._lens_layout, entries=[
                {"binding": 0, "resource": final.create_view()},
                {"binding": 1, "resource": self._lens_state[nxt].create_view()}])
        out = self._lens_out[1]
        pp = enc.begin_render_pass(color_attachments=[{
            "view": out.create_view(), "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 1.0)}])
        pp.set_pipeline(self._lens_post_pipeline)
        pp.set_bind_group(0, group)
        pp.draw(3)
        pp.end()
        self.device.queue.submit([enc.finish()])
        self._lens_index = nxt
        return out

    def _read_back_texel(self, texture) -> np.ndarray:
        wgpu = self.wgpu
        buf = self.device.create_buffer(
            size=256, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buf, "offset": 0, "bytes_per_row": 256,
             "rows_per_image": 1}, (1, 1, 1))
        self.device.queue.submit([enc.finish()])
        buf.map_sync(wgpu.MapMode.READ)
        v = np.frombuffer(bytearray(buf.read_mapped()), np.float32)[:4].copy()
        buf.unmap()
        return v

    def _read_back(self, texture, w: int, h: int) -> np.ndarray:
        """The accumulator `texture` as (h, w, 3) float64. A texture-to-
        buffer copy needs each row padded to a multiple of 256 bytes."""
        wgpu = self.wgpu
        dtype = {"rgba16float": np.float16, "rgba32float": np.float32}[ACCUM_FORMAT]
        bytes_per_texel = 4 * np.dtype(dtype).itemsize
        row = math.ceil(w * bytes_per_texel / 256) * 256
        buf = self.device.create_buffer(
            size=row * h,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buf, "offset": 0, "bytes_per_row": row,
             "rows_per_image": h},
            (w, h, 1))
        self.device.queue.submit([enc.finish()])
        buf.map_sync(wgpu.MapMode.READ)
        raw = np.frombuffer(bytearray(buf.read_mapped()), dtype)
        buf.unmap()
        img = raw.reshape(h, row // np.dtype(dtype).itemsize)[:, :w * 4]
        img = img.reshape(h, w, 4)
        return np.ascontiguousarray(img[:, :, :3], dtype=np.float64)

