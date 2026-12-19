"""The shaders' wrap of a whole number into a period (br_wrap_index in
bricks.wgsl, lb_wrap_index in lightbake.wgsl, pt_wrap_index in
pathtrace.wgsl) against numpy's, on the GPU.

Written x - n floor(x / n) in float32 it gave n and not 0 at whole multiples
of some n: a float's quotient is not exact (WGSL allows it 2.5 ulp), and
which n depends on the card (an RTX 5080: 33, 37, 41, ...; an integrated
Radeon under RADV: 3, 6, 7, 12, ...;
benchmarking/2026-12-18-witness-perf/wrap_probe.py). A tiled field of such
a width then had its bake and its majorant grid wrong at the period's wall,
and the path tracer read a brick past the grid there.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import soar_gpu_adapter

SHADERS = Path(__file__).parents[2] / "cloudyview" / "soar" / "shader"
XS, NS, X0 = 1024, 512, 256             # x from -256 to 767, n from 1 to 512


def wrap_function(file: str, name: str) -> str:
    text = (SHADERS / file).read_text()
    found = re.search(r"fn %s\(x: i32, n: i32\) -> i32 \{.*?\n\}\n" % name,
                      text, re.S)
    assert found, f"{file} has no {name}"
    return found.group(0)


@pytest.mark.skipif(soar_gpu_adapter() is None,
                    reason="needs a real GPU adapter")
@pytest.mark.parametrize("file,name", [("bricks.wgsl", "br_wrap_index"),
                                       ("lightbake.wgsl", "lb_wrap_index"),
                                       ("pathtrace.wgsl", "pt_wrap_index")])
def test_a_whole_number_wraps_as_numpy_wraps_it(file, name):
    import wgpu
    device = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance").request_device_sync()
    # `zero` is 0, read from a buffer so that nothing is folded when the
    # shader is compiled.
    code = wrap_function(file, name) + f"""
@group(0) @binding(0) var<storage, read_write> out: array<i32>;
@group(0) @binding(1) var<uniform> zero: vec4<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= {XS * NS}u) {{
        return;
    }}
    out[i] = {name}(i32(i % {XS}u) - {X0} + zero.x,
                    i32(i / {XS}u) + 1 + zero.x);
}}
"""
    pipeline = device.create_compute_pipeline(layout="auto", compute={
        "module": device.create_shader_module(code=code),
        "entry_point": "main"})
    out = device.create_buffer(size=XS * NS * 4,
                               usage=(wgpu.BufferUsage.STORAGE
                                      | wgpu.BufferUsage.COPY_SRC))
    zero = device.create_buffer(size=16, usage=(wgpu.BufferUsage.UNIFORM
                                                | wgpu.BufferUsage.COPY_DST))
    device.queue.write_buffer(zero, 0, np.zeros(4, np.int32).tobytes())
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": out}},
                 {"binding": 1, "resource": {"buffer": zero}}])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipeline)
    cp.set_bind_group(0, group)
    cp.dispatch_workgroups(XS * NS // 64, 1, 1)
    cp.end()
    device.queue.submit([enc.finish()])
    got = np.frombuffer(device.queue.read_buffer(out), np.int32).reshape(NS, XS)
    x = np.arange(XS) - X0
    n = np.arange(NS)[:, None] + 1
    np.testing.assert_array_equal(got, np.mod(x[None, :], n))
