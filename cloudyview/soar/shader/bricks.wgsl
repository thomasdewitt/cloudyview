// The majorant grid of the Monte Carlo programs, built from the field's
// texture: the path tracer's bricks (pathtrace.wgsl) and the light bake's
// cells (lightbake.wgsl) are the same grid.
//
// shader.assemble_program("bricks") joins this file after the ocean's module, whose `vol`
// (group 0, binding 1) is the field; group 2 is this file's. bricks.py and web/soar/bricks.js are its hosts, and pathtracer.py's
// brick_majorant and empty_reach say the same in numpy, which is how the tests
// hold it.
//
// Bricks. Brick k of an axis covers voxels [k, k + 1) bricks from the box's low
// corner; the last may overhang the box. Brick (x, y, z) is element
// (x ny + y) nz + z of the grid, ny and nz counted in bricks. It holds the
// majorant of the field over it, the most of its voxels and one voxel beyond
// each face, which bounds every trilinear read inside it; or, empty, minus its
// reach: the number of bricks beyond it, in every direction, that are empty
// too, at most BR_REACH_CAP. Bricks beyond the grid hold no cloud; when tiled
// (PERIODIC_DOMAIN), the grid wraps along x and y.
//
// And, for witness's march (lightmarch/field.wgsl), the way a ray may hop: a
// texture of one u32 a brick (texel (z, y, x)), four bits for each of the eight
// octants a direction can lie in (octant ox + 2 oy + 4 oz, each 1 where the
// direction's component is positive). An octant's code is 0 where the brick
// has cloud, else that of the largest cube of empty bricks with this brick at
// its corner, on the side the octant goes to: 1 to 10 for sides of 1, 2, 3, 4,
// 6, 8, 12, 16, 24 and 32 bricks. A ray leaving a cloud, or passing over one,
// hops twice as far with these as by the reach, whose cube ends at the
// nearest cloud on any side, behind the ray too
// (benchmarking/2026-12-21-overnight/march.md).
//
// The passes, one thread a brick: br_brick_max, then br_reach once per axis
// (the host swaps the distance buffers between passes), then br_reach_finish.
// A pass over a big field is several dispatches, each of the bricks from
// br.first on and each a submit of its own (the hosts say why): every brick
// of a pass is written before the next pass reads any. The hops' passes are
// br_hop_first, br_hop_grow once per code from 2 to BR_HOP_CODES (the buffers
// swapped as the reach's), and br_hop_out.

struct BrParams {
    // Bricks per field axis (x, y, z), and their number.
    brick_dims: vec3<u32>,
    bricks: u32,
    // Voxels per brick side. The axis of a br_reach pass. 1 when the field
    // is stored as its own bricks, which are not this grid's. A spare.
    //
    // field_bricks is a number here and not the switch FIELD_BRICKS: the
    // field is read through it only while the grid is built, once, by
    // br_voxel's textureLoads, and one builder's pipelines serve fields
    // stored either way. The module is compiled with FIELD_BRICKS false,
    // and samples nothing that reads it.
    brick_voxels: u32,
    axis: u32,
    field_bricks: u32,
    // The first brick of this dispatch: thread x is brick first + x.
    first: u32,
    // The field's size in voxels (x, y, z): `vol`, when it is the atlas of
    // the field's bricks, has not the field's size. The code a br_hop_grow
    // pass gives.
    field_dims: vec3<u32>,
    code: u32,
};

@group(2) @binding(0) var<uniform> br: BrParams;
// Per brick, as the head of the file says: the majorant (m^-1), or minus the
// empty reach.
@group(2) @binding(1) var<storage, read_write> br_majorant: array<f32>;
// The reach passes' distances per brick: each pass reads the first and writes
// the second.
@group(2) @binding(2) var<storage, read_write> br_dist_in: array<u32>;
@group(2) @binding(3) var<storage, read_write> br_dist_out: array<u32>;

// br_hop_out's texture.
@group(2) @binding(4) var br_hops: texture_storage_3d<r32uint, write>;

// The farthest the reach passes look, in bricks.
const BR_REACH_CAP: u32 = 32u;

fn br_unflat(i: u32) -> vec3<i32> {
    let d = br.brick_dims;
    return vec3<i32>(i32(i / (d.y * d.z)), i32((i / d.z) % d.y), i32(i % d.z));
}

fn br_flat(c: vec3<i32>) -> u32 {
    let d = br.brick_dims;
    return (u32(c.x) * d.y + u32(c.y)) * d.z + u32(c.z);
}

// x mod n for an integer that may be negative, floored: the integer
// remainder of a negative number is not the same on every backend. Nor is
// a float's quotient: a driver may divide by multiplying with 1 / m (RADV
// does), and for a whole multiple of n the quotient then falls just short
// of a whole number and the result is n, not 0; so a result a period off
// is put back. Exact for |x| under some 2^23.
fn br_wrap_index(x: i32, n: i32) -> i32 {
    let f = f32(x);
    let m = f32(n);
    var r = i32(f - m * floor(f / m));
    if (r >= n) {
        r = r - n;
    }
    if (r < 0) {
        r = r + n;
    }
    return r;
}

// The field's voxel (x, y, z) as the texture holds it: x and y wrapped when
// tiled, every index otherwise held to the field.
fn br_voxel(x: i32, y: i32, z: i32, n: vec3<i32>) -> f32 {
    var v = vec3<i32>(clamp(x, 0, n.x - 1), clamp(y, 0, n.y - 1),
                      clamp(z, 0, n.z - 1));
    if (PERIODIC_DOMAIN) {
        v = vec3<i32>(br_wrap_index(x, n.x), br_wrap_index(y, n.y), v.z);
    }
    if (br.field_bricks == 1u) {
        // fieldbricks.wgsl says how the field lies in the atlas; this is
        // one voxel of it, exactly.
        let b = v / FIELD_BRICK_VOXELS;
        let e = textureLoad(field_brick_index, vec3<i32>(b.z, b.y, b.x), 0).r;
        if (e == FIELD_BRICK_EMPTY) {
            return 0.0;
        }
        let slot = vec3<i32>(i32(e & 1023u), i32((e >> 10u) & 1023u),
                             i32((e >> 20u) & 1023u));
        let a = slot * (FIELD_BRICK_VOXELS + 1) + (v - b * FIELD_BRICK_VOXELS);
        return textureLoad(vol, vec3<i32>(a.z, a.y, a.x), 0).r;
    }
    return textureLoad(vol, vec3<i32>(v.z, v.y, v.x), 0).r;
}

// Each brick's majorant: the most of the field over its voxels and one voxel
// beyond each face, times 1 + 1e-5 and one float32 step more, so that the
// filter's arithmetic cannot land above it; or 0 for an empty brick. Also the
// reach passes' first distances: 0 for a brick with cloud, BR_REACH_CAP + 1
// for one without.
@compute @workgroup_size(64)
fn br_brick_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let c = br_unflat(i);
    let n = vec3<i32>(br.field_dims);
    let side = i32(br.brick_voxels);
    let first = c * side - vec3<i32>(1);
    let last = (c + vec3<i32>(1)) * side;
    var most = 0.0;
    for (var x = first.x; x <= last.x; x = x + 1) {
        for (var y = first.y; y <= last.y; y = y + 1) {
            for (var z = first.z; z <= last.z; z = z + 1) {
                most = max(most, br_voxel(x, y, z, n));
            }
        }
    }
    if (most > 0.0) {
        most = bitcast<f32>(bitcast<u32>(most * 1.00001) + 1u);
    }
    br_majorant[i] = most;
    br_dist_out[i] = select(BR_REACH_CAP + 1u, 0u, most > 0.0);
}

// One axis (br.axis) of the distance to the nearest brick with cloud in the
// chessboard metric (the most of the three axes' offsets), found one axis at a
// time: the least, over bricks along the axis, of the greater of their
// distance so far and the offset to them. Distances past the cap are held at
// cap + 1.
@compute @workgroup_size(64)
fn br_reach(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let axis = br.axis;
    let c = br_unflat(i);
    let dims = vec3<i32>(br.brick_dims);
    let cap = i32(BR_REACH_CAP) + 1;
    var best = u32(cap);
    for (var t = -cap; t <= cap; t = t + 1) {
        var q = c;
        q[axis] = q[axis] + t;
        if (q[axis] < 0 || q[axis] >= dims[axis]) {
            if (!PERIODIC_DOMAIN || axis == 2u) {
                continue;
            }
            q[axis] = br_wrap_index(q[axis], dims[axis]);
        }
        best = min(best, max(br_dist_in[br_flat(q)], u32(abs(t))));
    }
    br_dist_out[i] = best;
}

// An empty brick's value: minus its reach, the distance less one, at most the
// cap (br_dist_in holds the distance after the last pass).
@compute @workgroup_size(64)
fn br_reach_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    if (br_majorant[i] <= 0.0) {
        let d = br_dist_in[i];
        br_majorant[i] = -f32(min(max(d, 1u) - 1u, BR_REACH_CAP));
    }
}

// The side of the cube a hop code stands for, in bricks (the head of the
// file); lightmarch/field.wgsl's lm_hop_side is the same.
fn br_hop_side(code: u32) -> u32 {
    return select((2u + (code & 1u)) << (max(code >> 1u, 1u) - 1u), code,
                  code < 2u);
}

// The octants on an axis's positive side, each as the low bit of its four.
fn br_hop_octants(axis: i32) -> u32 {
    return select(select(0x11110000u, 0x11001100u, axis == 1), 0x10101010u,
                  axis == 0);
}

// Every octant's first code: 1 for an empty brick, 0 for one with cloud.
@compute @workgroup_size(64)
fn br_hop_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    br_dist_out[i] = select(0x11111111u, 0u, br_majorant[i] > 0.0);
}

// The octants whose cube grows to br.code's: the cube of that side is the
// union of eight of the side before, at offsets of the difference along each
// axis (which is no more than the side before), so it is empty where all
// eight have the code before, the most any brick has yet. The 27 bricks at
// those offsets either way serve the eight octants at once, each octant's
// answer in the low bit of its four.
@compute @workgroup_size(64)
fn br_hop_grow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let held = br_dist_in[i];
    let before = 0x11111111u * (br.code - 1u);
    let c = br_unflat(i);
    let dims = vec3<i32>(br.brick_dims);
    let d = i32(br_hop_side(br.code) - br_hop_side(br.code - 1u));
    var grows = 0x11111111u;
    for (var n = 0; n < 27 && grows != 0u; n = n + 1) {
        let o = vec3<i32>(n / 9, (n / 3) % 3, n % 3) - vec3<i32>(1);
        // The octants that this brick is in the way of.
        var asks = 0x11111111u;
        var q = c + o * d;
        var inside = true;
        for (var axis = 0; axis < 3; axis = axis + 1) {
            if (o[axis] > 0) {
                asks = asks & br_hop_octants(axis);
            } else if (o[axis] < 0) {
                asks = asks & ~br_hop_octants(axis);
            }
            if (q[axis] < 0 || q[axis] >= dims[axis]) {
                if (PERIODIC_DOMAIN && axis < 2) {
                    q[axis] = br_wrap_index(q[axis], dims[axis]);
                } else {
                    inside = false;
                }
            }
        }
        if (inside) {
            // The octants whose four bits are not the code before's.
            var not_yet = br_dist_in[br_flat(q)] ^ before;
            not_yet = not_yet | (not_yet >> 1u);
            not_yet = not_yet | (not_yet >> 2u);
            grows = grows & ~(asks & not_yet);
        }
    }
    br_dist_out[i] = held + grows;
}

@compute @workgroup_size(64)
fn br_hop_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let c = br_unflat(i);
    textureStore(br_hops, vec3<i32>(c.z, c.y, c.x),
                 vec4<u32>(br_dist_in[i], 0u, 0u, 0u));
}
