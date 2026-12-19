"""What x - n floor(x / n) gives on this adapter for whole x and n, in float32, against x mod n.

    python wrap_probe.py                      x from -256 to 767, n from 1 to 512
    python wrap_probe.py 120,126,160 200000   those n alone, x from -200000 to 200000

The shaders wrapped a cell's or a brick's index into a tiled field's period
this way until e3886c6 (results.md). The adapter is wgpu's default: choose
another with VK_LOADER_DRIVERS_SELECT and WGPU_BACKEND_TYPE.
"""
import sys
import numpy as np, wgpu
import wgpu.backends.wgpu_native  # noqa
ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print(ad.info["device"], "|", ad.info.get("description", ""))
dev = ad.request_device_sync()
if len(sys.argv) > 1:
    widths = np.array([int(v) for v in sys.argv[1].split(",")], np.int32)
    X0 = int(sys.argv[2])
    XS, NS = 2 * X0 + 64 - (2 * X0) % 64, widths.size
else:
    XS, NS, X0 = 1024, 512, 256
    widths = np.arange(NS, dtype=np.int32) + 1
code = f"""
@group(0) @binding(0) var<storage, read_write> out: array<i32>;
@group(0) @binding(1) var<uniform> shift: vec4<i32>;
@group(0) @binding(2) var<storage, read> widths: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x + gid.y * {XS}u;
    if (i >= {XS * NS}u) {{ return; }}
    // shift.x is 0: it keeps the compiler from folding the division.
    let x = i32(i % {XS}u) - {X0} + shift.x;
    let n = widths[i / {XS}u] + shift.x;
    let f = f32(x);
    let m = f32(n);
    out[i] = i32(f - m * floor(f / m));
}}
"""
mod = dev.create_shader_module(code=code)
pipe = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})
buf = dev.create_buffer(size=XS * NS * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
ub = dev.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
dev.queue.write_buffer(ub, 0, np.zeros(4, np.int32).tobytes())
wb = dev.create_buffer_with_data(data=widths.tobytes(), usage=wgpu.BufferUsage.STORAGE)
grp = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
    {"binding": 0, "resource": {"buffer": buf}}, {"binding": 1, "resource": {"buffer": ub}},
    {"binding": 2, "resource": {"buffer": wb}}])
enc = dev.create_command_encoder()
cp = enc.begin_compute_pass(); cp.set_pipeline(pipe); cp.set_bind_group(0, grp)
cp.dispatch_workgroups(XS // 64, NS, 1); cp.end()
dev.queue.submit([enc.finish()])
got = np.frombuffer(dev.queue.read_buffer(buf), np.int32).reshape(NS, XS)
x = np.arange(XS) - X0
n = widths[:, None].astype(np.int64)
want = np.mod(x[None, :], n)
bad = got != want
print("wrong:", int(bad.sum()), "of", bad.size, "| n with any wrong:", int(bad.any(axis=1).sum()), "of", NS)
if len(sys.argv) > 1:
    for k, nn in enumerate(widths):
        xs = x[bad[k]]
        print("  n", int(nn), "wrong at", xs.size, "x" + (": first " + str(xs[np.argsort(np.abs(xs))][:6].tolist()) if xs.size else ""))
elif bad.any():
    print("n with any wrong:", widths[bad.any(axis=1)].tolist())
    print("values given where wrong (got - want) / n:", np.unique(((got - want) / n)[bad]).tolist())
    whole = (x[None, :] % n) == 0
    print("wrong only at whole multiples of n:", bool((bad & ~whole).sum() == 0),
          "| share of whole multiples wrong: %.3f" % (bad[whole].mean()))
    own = bad & (x[None, :] == n)
    print("n whose own x = n is wrong:", widths[own.any(axis=1)].tolist())
    print("any wrong at x < 0:", bool(bad[:, :X0].any()))
