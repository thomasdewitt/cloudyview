"""Where the shader reads the ice's share: ice.wgsl ice_fraction_at, lifted
verbatim with the level mapping it uses (volume.wgsl), run on the card.

The share is stored one value per 2 x 2 x 2 voxels of the field, counted from
the field's origin, the last block of an odd axis partial
(cloudyview/ice_share.py), or for comparison one per voxel. The shader takes
the voxels per value from the two textures' sizes, ceil(field / values), and
measures the position on the field's grid. The model here does the same in
float64: the point's place among the field's voxels (on uneven levels, among
its levels), divided by the voxels per value, read trilinearly with clamp.
A share measured on its own texture's grid instead would put the values of an
odd axis up to half a value out, which the tolerance is far below.
"""

import numpy as np
import pytest

from cloudyview import ice_share, levels
from tests.conftest import ShaderModule
from tests.renderer.test_soar_volume_sampling import (_extract_wgsl_function,
                                                      trilinear_clamp)

HARNESS = """
struct Box { bmin: vec3<f32>, bmax: vec3<f32> }
var<private> u: Box;
@group(0) @binding(0) var vol: texture_3d<f32>;
@group(0) @binding(1) var ice_frac: texture_3d<f32>;
@group(0) @binding(2) var vol_samp: sampler;
@group(0) @binding(3) var vol_wrap_samp: sampler;
@group(0) @binding(4) var level_z: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> results: array<f32>;
@group(0) @binding(7) var<storage, read> box: array<vec4<f32>, 2>;
const UNEVEN_LEVELS: bool = %s;
const PERIODIC_DOMAIN: bool = false;
fn wrap_to_domain(p: vec3<f32>) -> vec3<f32> { return p; }

%s

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&queries)) { return; }
    u = Box(box[0].xyz, box[1].xyz);
    results[i] = ice_fraction_at(queries[i].xyz);
}
"""

# Hardware filtering's sub-texel weights are quantized (8 bits of fraction is
# typical): 1/256 of the contrast between neighbouring values, here up to 1.
TOLERANCE = 0.01


@pytest.fixture(scope="module")
def probe():
    wgpu = pytest.importorskip("wgpu")
    from tests.conftest import soar_gpu_adapter

    adapter = soar_gpu_adapter()
    if adapter is None:
        pytest.skip("no usable GPU adapter (a software rasterizer is not one)")
    device = adapter.request_device_sync()
    source = ShaderModule("ocean").read_text()
    functions = "\n\n".join(_extract_wgsl_function(source, name) for name in
                            ("table_coord_z", "level_coord_z", "level_frac_z",
                             "ice_fraction_at"))
    modules = {uneven: device.create_shader_module(
        code=HARNESS % ("true" if uneven else "false", functions))
        for uneven in (False, True)}

    def run(field_shape, share, points, bmin, bmax, table):
        nx, ny, nz = field_shape
        vol = device.create_texture(
            size=(nz, ny, nx), dimension="3d", format="r16float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING)
        ix, iy, iz = share.shape
        ice = device.create_texture(
            size=(iz, iy, ix), dimension="3d", format="r8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING
            | wgpu.TextureUsage.COPY_DST)
        device.queue.write_texture(
            {"texture": ice}, np.ascontiguousarray(share).tobytes(),
            {"bytes_per_row": iz, "rows_per_image": iy}, (iz, iy, ix))
        rows, width = (1, 1) if table is None else table.shape[:2]
        tab = device.create_texture(
            size=(width, rows, 1), format="rgba32float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING
            | wgpu.TextureUsage.COPY_DST)
        if table is not None:
            device.queue.write_texture(
                {"texture": tab},
                np.ascontiguousarray(table, np.float32).tobytes(),
                {"bytes_per_row": width * 16, "rows_per_image": rows},
                (width, rows, 1))
        clamp = device.create_sampler(mag_filter="linear",
                                      min_filter="linear")
        query = np.zeros((len(points), 4), np.float32)
        query[:, :3] = points
        qbuf = device.create_buffer_with_data(
            data=query.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        boxes = np.zeros((2, 4), np.float32)
        boxes[0, :3], boxes[1, :3] = bmin, bmax
        bbuf = device.create_buffer_with_data(
            data=boxes.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        nbytes = 4 * len(points)
        rbuf = device.create_buffer(
            size=nbytes,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        staging = device.create_buffer(
            size=nbytes,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        c = wgpu.ShaderStage.COMPUTE
        layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": c,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 1, "visibility": c,
             "texture": {"sample_type": "float", "view_dimension": "3d"}},
            {"binding": 2, "visibility": c, "sampler": {"type": "filtering"}},
            {"binding": 3, "visibility": c, "sampler": {"type": "filtering"}},
            {"binding": 4, "visibility": c,
             "texture": {"sample_type": "unfilterable-float",
                         "view_dimension": "2d"}},
            {"binding": 5, "visibility": c,
             "buffer": {"type": "read-only-storage"}},
            {"binding": 6, "visibility": c, "buffer": {"type": "storage"}},
            {"binding": 7, "visibility": c,
             "buffer": {"type": "read-only-storage"}},
        ])
        pipeline = device.create_compute_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
            compute={"module": modules[table is not None],
                     "entry_point": "main"})
        group = device.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": vol.create_view()},
            {"binding": 1, "resource": ice.create_view()},
            {"binding": 2, "resource": clamp},
            {"binding": 3, "resource": clamp},
            {"binding": 4, "resource": tab.create_view()},
            {"binding": 5, "resource": {"buffer": qbuf}},
            {"binding": 6, "resource": {"buffer": rbuf}},
            {"binding": 7, "resource": {"buffer": bbuf}},
        ])
        encoder = device.create_command_encoder()
        pass_ = encoder.begin_compute_pass()
        pass_.set_pipeline(pipeline)
        pass_.set_bind_group(0, group)
        pass_.dispatch_workgroups((len(points) + 63) // 64)
        pass_.end()
        encoder.copy_buffer_to_buffer(rbuf, 0, staging, 0, nbytes)
        device.queue.submit([encoder.finish()])
        staging.map_sync(wgpu.MapMode.READ)
        out = np.frombuffer(bytearray(staging.read_mapped()),
                            np.float32).astype(np.float64)
        staging.unmap()
        for t in (vol, ice, tab):
            t.destroy()
        return out

    return run


FIELD = (5, 4, 7)
BMIN = np.array([100.0, -40.0, 0.0])
VOXEL = np.array([12.5, 3.0, 0.0])
Z_UNEVEN = np.array([100.0, 150.0, 230.0, 330.0, 460.0, 600.0, 800.0])


def _points(rng, bmin, bmax, z_levels, n=400):
    """Points inside the box, and on uneven levels between the outermost
    levels, where the levels' coordinate is the interpolation between them."""
    p = rng.uniform(bmin, bmax, (n, 3))
    if z_levels is not None:
        p[:, 2] = rng.uniform(z_levels[0], z_levels[-1], n)
    return p


def _model(share, field_shape, points, bmin, bmax, z_levels):
    per = np.ceil(np.array(field_shape) / np.array(share.shape))
    voxels = (points - bmin) / (bmax - bmin) * np.array(field_shape)
    if z_levels is not None:
        voxels[:, 2] = np.interp(points[:, 2], z_levels,
                                 np.arange(z_levels.size)) + 0.5
    coords = voxels / per - 0.5
    return np.array([trilinear_clamp(share / 255.0, c) for c in coords])


@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("per", [2, 1])
def test_the_share_is_read_where_its_blocks_are(probe, uneven, per):
    rng = np.random.default_rng(3 + per + 10 * uneven)
    share = rng.integers(0, 256, ice_share.coarse_shape(FIELD, per),
                         dtype=np.uint8)
    if uneven:
        bottom, top = levels.box_z(Z_UNEVEN)
        table = levels.height_table(Z_UNEVEN)
        z_levels = Z_UNEVEN
    else:
        bottom, top, table, z_levels = 7.0, 7.0 + 90.0 * FIELD[2], None, None
    bmin = np.array([BMIN[0], BMIN[1], bottom])
    bmax = np.array([BMIN[0] + VOXEL[0] * FIELD[0],
                     BMIN[1] + VOXEL[1] * FIELD[1], top])
    points = _points(rng, bmin, bmax, z_levels)
    got = probe(FIELD, share, points, bmin, bmax, table)
    want = _model(share, FIELD, points, bmin, bmax, z_levels)
    worst = int(np.argmax(np.abs(got - want)))
    assert np.allclose(got, want, atol=TOLERANCE), (
        f"at {points[worst].tolist()}: shader {got[worst]:.4f}, model "
        f"{want[worst]:.4f}")


def test_the_stand_in_reads_its_one_value_everywhere(probe):
    share = np.full((1, 1, 1), 200, np.uint8)
    bmin = np.array([0.0, 0.0, 0.0])
    bmax = np.array([50.0, 40.0, 70.0])
    points = _points(np.random.default_rng(9), bmin, bmax, None, 64)
    got = probe(FIELD, share, points, bmin, bmax, None)
    assert np.allclose(got, 200 / 255, atol=1e-6)
