"""What x - n floor(x / n) gives on this adapter for whole x and n, in float32, against x mod n."""
import numpy as np, wgpu
import wgpu.backends.wgpu_native  # noqa
ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print(ad.info["device"], "|", ad.info.get("description", ""))
dev = ad.request_device_sync()
XS, NS, X0 = 1024, 512, 256
code = f"""
@group(0) @binding(0) var<storage, read_write> out: array<i32>;
@group(0) @binding(1) var<uniform> shift: vec4<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= {XS * NS}u) {{ return; }}
    // shift.x is 0: it keeps the compiler from folding the division.
    let x = i32(i % {XS}u) - {X0} + shift.x;
    let n = i32(i / {XS}u) + 1 + shift.x;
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
grp = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
    {"binding": 0, "resource": {"buffer": buf}}, {"binding": 1, "resource": {"buffer": ub}}])
enc = dev.create_command_encoder()
cp = enc.begin_compute_pass(); cp.set_pipeline(pipe); cp.set_bind_group(0, grp)
cp.dispatch_workgroups(XS * NS // 64, 1, 1); cp.end()
dev.queue.submit([enc.finish()])
got = np.frombuffer(dev.queue.read_buffer(buf), np.int32).reshape(NS, XS)
x = np.arange(XS) - X0
n = np.arange(NS)[:, None] + 1
want = np.mod(x[None, :], n)
bad = got != want
print("wrong:", int(bad.sum()), "of", bad.size, "| n with any wrong:", int(bad.any(axis=1).sum()), "of", NS)
if bad.any():
    ns = (np.where(bad.any(axis=1))[0] + 1)
    print("first n wrong:", ns[:40].tolist())
    print("values given where wrong (got - want) / n:", np.unique(((got - want) / n)[bad]).tolist())
    whole = (x[None, :] % n) == 0
    print("wrong only at whole multiples of n:", bool((bad & ~whole).sum() == 0),
          "| share of whole multiples wrong: %.3f" % (bad[whole].mean()))
    first = bad[:, X0 + 1:] & (x[None, X0 + 1:] == n)          # x = n itself
    print("n whose own x = n is wrong:", (np.where(first.any(axis=1))[0] + 1)[:60].tolist(),
          "(%d of %d)" % (first.any(axis=1).sum(), int((n[:, 0] < XS - X0).sum())))
    print("any wrong at x < 0:", bool(bad[:, :X0].any()))
    for nn in (6, 7, 12, 13, 96, 128, 256, 512):
        print("  n", nn, "wrong at x =", x[bad[nn - 1]][:10].tolist())
