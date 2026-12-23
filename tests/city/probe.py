"""Running WGSL of a test's own inside the night city's shader.

A probe is the body of a WGSL function that returns a vec4<f32>, run once for
every pixel of a view. In scope:

    cr      the pixel's camera ray (camera_ray), and its direction `dir`
    city_o  the camera in the city frame
    chit    the first thing the ray meets of all that is not relief or street
            furniture: the walls, the ground, and every prop

It reads the city as the renderer's own passes do, through the block table.
"""

import functools
import re

import numpy as np
import pytest

from cloudyview.soar import shader
from cloudyview.soar.uniforms import SceneState, ViewState
from tests.conftest import SOAR_DATA_FILE, soar_gpu_adapter

SHADER = shader.assemble("city")
# Where the city's tile sits in every test (world = tile + this).
OFFSET = SceneState.city_tile_offset_m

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


def read_texture(probe, tex, dtype=np.float32):
    """A four-channel, 32-bit texture of `probe`'s as (h, w, 4)."""
    return probe.held.device.read_texture(tex, dtype, 4)[0]


def require_city():
    """Skip where the city's probes cannot run."""
    if soar_gpu_adapter() is None:
        pytest.skip("No GPU adapter available (a software rasterizer does "
                    "not count).")
    if not SOAR_DATA_FILE.exists():
        pytest.skip(f"Data file not found: {SOAR_DATA_FILE}")


@functools.cache
def field():
    """The test field on the card, tiled (held.Held)."""
    import cloudyview as cv
    from cloudyview.held import Held
    return Held(cv.load(str(SOAR_DATA_FILE)), True, False)


def clear_sky():
    """The test field's box with nothing in it."""
    from cloudyview.held import Held
    full = field()
    return Held(None, True, False, volume=(
        np.zeros(full.shape, np.float32), None, full.bmin, full.bmax, None))


class CityProbe:
    """The city under the test field, or under `held`: its pictures, and
    probes of it. `source` is the city's shader text where a test changes
    it."""

    def __init__(self, source=None, held=None):
        from cloudyview.soar.nightcity import NightCity
        self.source = source or SHADER
        self.held = held or field()
        self.city = NightCity(self.held.device, self.source)
        self._pipelines = {}

    def render(self, view, frames, **options):
        """What glimpse shows of `view` (NightCity.render)."""
        from cloudyview.glimpse import DEFAULT_ICE
        march = self.held.night_march(moon_azimuth=view.sun_azimuth,
                                      moon_elevation=view.sun_elevation,
                                      ice=DEFAULT_ICE)
        return self.city.render(march, view, frames=frames,
                                surface_offset=OFFSET, **options)

    def _pipeline(self, bodies, helpers):
        key = (tuple(bodies), helpers)
        if key not in self._pipelines:
            f, d = self.held.device, self.held.device.device
            module = d.create_shader_module(code=shader.specialize(
                self.source + _probe_wgsl(bodies, helpers), city=True,
                **f.switches()))
            none = d.create_bind_group_layout(entries=[])
            self._none = d.create_bind_group(layout=none, entries=[])
            self._pipelines[key] = d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[
                    f.scene_layout, none, self.city.table.layout]),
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
        f, d = self.held.device, self.held.device.device
        d.queue.write_buffer(f.uniform_buf, 0, pack_uniforms(
            f.scene_state(OFFSET, surface="city"), view,
            field=f.store.shape).tobytes())
        w, h = view.render_size
        textures = [d.create_texture(
            size=(w, h, 1), format="rgba32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.COPY_SRC) for _ in bodies]
        pipeline = self._pipeline(bodies, helpers)
        scene = self.city.scene_group()
        enc = d.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[
            {"view": t.create_view(), "load_op": "clear", "store_op": "store",
             "clear_value": (0.0, 0.0, 0.0, 0.0)} for t in textures])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, scene)
        rp.set_bind_group(1, self._none)
        rp.set_bind_group(2, self.city.table.group)
        rp.draw(3)
        rp.end()
        d.queue.submit([enc.finish()])
        return np.concatenate([read_texture(self, t) for t in textures],
                              axis=-1)


# Every pixel's ray leaves the same point with a direction of its own, so its
# coordinates across the frame can stand for whatever a probe sweeps.
def sweep_view(size, **options):
    """The view the analytic probes run over: level, 90 degrees wide."""
    return ViewState(**{**dict(
        camera_position=[80000.0, 55000.0, 300.0], azimuth=0.0,
        elevation=0.0, fov=90.0, output_size=size, render_size=size,
        exposure=4.0, sun_azimuth=310.0, sun_elevation=22.0,
        city_lod_degrees=0.0), **options})
