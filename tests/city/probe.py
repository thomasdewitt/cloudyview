"""Running WGSL of a test's own inside the night city's shader.

A probe is the body of a WGSL function that returns a vec4<f32>, run once for
every pixel of a view. In scope:

    cr      the pixel's camera ray (camera_ray), and its direction `dir`
    city_o  the camera in the city frame
    chit    the first thing the ray meets of all that is not relief or street
            furniture: the walls, the ground, and every prop

It reads the city as the renderer's own passes do, through the block table.
"""

import re

import numpy as np
import pytest
from tests.conftest import (
    SOAR_DATA_FILE,
    ShaderModule,
    build_soar_level,
    soar_gpu_adapter,
)

SHADER = ShaderModule("city")

_TRACE = """
fn probe_trace(o: vec3<f32>, dir: vec3<f32>) -> CityHit {
    var res = city_trace(o, dir, 0.0, CITY_TRACE_RANGE);
    if (!res.hit) {
        res.t = 1e30;
    }
    var h = city_walk_props(o, dir, res.t, CC_ROOFTOPWORKS);
    if (h.hit && h.t < res.t) { res = h; }
    h = city_walk_props(o, dir, res.t, CC_SKYBRIDGES);
    if (h.hit && h.t < res.t) { res = h; }
    h = city_walk_props(o, dir, res.t, CC_STREETLIFE);
    if (h.hit && h.t < res.t) { res = h; }
    h = city_walk_props(o, dir, res.t, CC_MANHOLESTEAM);
    if (h.hit && h.t < res.t) { res = h; }
    h = city_walk_props(o, dir, res.t, CC_INDUSTRY);
    if (h.hit && h.t < res.t) { res = h; }
    h = cc_extra_trace(o, dir, city_inv_dir(dir));
    if (h.hit && h.t < res.t) { res = h; }
    return res;
}
"""


def _probe_wgsl(bodies, helpers):
    """fs_probe: each body as a function, and an output for each."""
    traced = any(re.search(r"\bchit\b", b) for b in bodies)
    params = ("cr: CameraRay, dir: vec3<f32>, city_o: vec3<f32>"
              + (", chit: CityHit" if traced else ""))
    args = "cr, cr.dir, city_o" + (", chit" if traced else "")
    out = [helpers, _TRACE if traced else ""]
    out += [f"fn probe_{i}({params}) -> vec4<f32> {{\n{body}\n}}\n"
            for i, body in enumerate(bodies)]
    out.append("struct ProbeOut {\n" + "".join(
        f"    @location({i}) v{i}: vec4<f32>,\n" for i in range(len(bodies)))
        + "}\n")
    out.append(
        "@fragment\n"
        "fn fs_probe(@builtin(position) frag_pos: vec4<f32>) -> ProbeOut {\n"
        "    let cr = camera_ray(frag_pos);\n"
        "    let city_o = city_camera_origin();\n"
        + ("    let chit = probe_trace(city_o, cr.dir);\n" if traced else "")
        + "    return ProbeOut("
        + ", ".join(f"probe_{i}({args})" for i in range(len(bodies)))
        + ");\n}\n")
    return "\n".join(out)


def read_texture(r, tex, size, dtype=np.float32):
    """A four-channel, 32-bit texture of renderer `r` as (h, w, 4)."""
    import wgpu
    w, h = size
    row = -(-w * 16 // 256) * 256
    buf = r.device.create_buffer(
        size=row * h,
        usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
    enc = r.device.create_command_encoder()
    enc.copy_texture_to_buffer(
        {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
        {"buffer": buf, "offset": 0, "bytes_per_row": row,
         "rows_per_image": h}, (w, h, 1))
    r.device.queue.submit([enc.finish()])
    buf.map_sync(wgpu.MapMode.READ)
    a = np.frombuffer(bytearray(buf.read_mapped()), dtype)
    buf.unmap()
    return a.reshape(h, row // 4)[:, :w * 4].reshape(h, w, 4).copy()


def require_city():
    """Skip where the city's probes cannot run."""
    if soar_gpu_adapter() is None:
        pytest.skip("No GPU adapter available (a software rasterizer does "
                    "not count).")
    if not SOAR_DATA_FILE.exists():
        pytest.skip(f"Data file not found: {SOAR_DATA_FILE}")


def city_renderer(source=None, level=None):
    """(renderer, state) of the city under the test field; `source` is the
    city's shader text where a test changes it."""
    from cloudyview.soar.renderer import SoarRenderer
    from cloudyview.soar.uniforms import DEFAULT_OCEAN_REFLECTANCE, SceneState

    level = level or build_soar_level()
    r = SoarRenderer(periodic=True, surface="city",
                     shader_source=source or SHADER.read_text())
    r.upload_volume(level.sigma)
    meta = r.surface_meta
    dx = float(min(level.dx))
    state = SceneState(
        bmin=[float(v) for v in level.bmin],
        bmax=[float(v) for v in level.bmax],
        dt_view=dx * 2.0, dt_light=dx * 2.0, periodic=True,
        ocean_reflectance=DEFAULT_OCEAN_REFLECTANCE,
        ocean_fif_dx=float(meta["cell_m"]),
        ocean_tile_extent=float(meta["tile_extent_m"]),
        ocean_max_lod=int(meta["mips"]) - 1, ocean_enabled=True,
        surface="city")
    return r, state


class CityProbe:
    """Probes over one city: every probe of a source shares its renderer."""

    def __init__(self, source=None, level=None):
        self.source = source or SHADER.read_text()
        self.renderer, self.state = city_renderer(self.source, level)
        self._pipelines = {}

    def _pipeline(self, bodies, helpers):
        from cloudyview.soar import shader
        key = (tuple(bodies), helpers)
        if key not in self._pipelines:
            r = self.renderer
            d = r.device
            module = d.create_shader_module(code=shader.specialize(
                self.source + _probe_wgsl(bodies, helpers),
                **r._spec(light_cache=False)))
            none = d.create_bind_group_layout(entries=[])
            self._none = d.create_bind_group(layout=none, entries=[])
            self._pipelines[key] = d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    r._ray_layout, none, r._table.layout]),
                vertex={"module": module, "entry_point": "vs_main"},
                fragment={"module": module, "entry_point": "fs_probe",
                          "targets": [{"format": "rgba32float"}
                                      for _ in bodies]},
                primitive={"topology": "triangle-list"})
        return self._pipelines[key]

    def run(self, view, *bodies, helpers=""):
        """What each body returned, side by side: (h, w, 4 * len(bodies))."""
        import wgpu
        from cloudyview.soar.uniforms import pack_uniforms
        r = self.renderer
        r._check_scene(self.state)
        r.device.queue.write_buffer(r._uniform_buf, 0, pack_uniforms(
            self.state, view, field=r._store.shape).tobytes())
        w, h = view.render_size
        textures = [r.device.create_texture(
            size=(w, h, 1), format="rgba32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.COPY_SRC) for _ in bodies]
        enc = r.device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[
            {"view": t.create_view(), "load_op": "clear", "store_op": "store",
             "clear_value": (0.0, 0.0, 0.0, 0.0)} for t in textures])
        rp.set_pipeline(self._pipeline(bodies, helpers))
        rp.set_bind_group(0, r._ensure_bind_group())
        rp.set_bind_group(1, self._none)
        rp.set_bind_group(2, r._table_group())
        rp.draw(3)
        rp.end()
        r.device.queue.submit([enc.finish()])
        return np.concatenate(
            [read_texture(r, t, (w, h)) for t in textures], axis=-1)


# Every pixel's ray leaves the same point with a direction of its own, so its
# coordinates across the frame can stand for whatever a probe sweeps.
def sweep_view(size, **options):
    """The view the analytic probes run over: level, 90 degrees wide."""
    from cloudyview.soar.uniforms import ViewState
    return ViewState(**{**dict(
        camera_position=[80000.0, 55000.0, 300.0], azimuth=0.0,
        elevation=0.0, fov=90.0, output_size=size, render_size=size,
        jitter=False, subpixel=False, exposure=4.0,
        sun_azimuth=310.0, sun_elevation=22.0,
        view_step_lod_degrees=0.0), **options})
