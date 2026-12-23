// The majorant grid of the Monte Carlo programs, built from the field's
// texture: the path tracer's bricks (pathtrace.wgsl) and the light bake's
// cells (lightbake.wgsl) are the same grid.
//
// shader.assemble("bricks") joins this file after the shared ones, whose `vol`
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
// has cloud, else that of the best box of empty bricks with this brick at its
// corner, on the side the octant goes to. The boxes stand on 1, 2, 4, 8 or 16
// bricks of height (2^k), as wide as that, twice or four times (2^r): code
// 1 + 3 k + r, and the highest whose box is empty is the one kept. Wide ones,
// because clouds lie in layers and rays go level more than up; one code a
// brick, because a ray's reads of this texture are most of what empty air
// costs it, and a box is one read whatever its size. A ray goes twice as far
// a read with these as by the reach, whose cube ends at the nearest cloud on
// any side, behind the ray too, and up to twice as far again as by cubes a
// quarter as wide (benchmarking/2026-12-21-overnight/march.md).
//
// The passes, one thread a brick: br_brick_max, br_nest_max for a field with a
// nest in it (the only one that reads the rest of group 0), then br_reach once
// per axis (the host swaps the distance buffers between passes), then
// br_reach_finish.
// A pass over a big field is several dispatches, each of the bricks from
// br.first on and each a submit of its own (the hosts say why): every brick
// of a pass is written before the next pass reads any. The hops' passes are
// br_hop_first and br_hop_wide for the boxes 1 high, br_hop_tall and
// br_hop_wide for each next height (the masks' buffers swapped as the
// reach's), and br_hop_out.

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
    // the field's bricks, has not the field's size. The code of the box a hop
    // pass begins with.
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

// The hops' codes so far, four bits an octant.
@group(2) @binding(5) var<storage, read_write> br_codes: array<u32>;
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
    br_keep(i, most);
}

fn br_keep(i: u32, most: f32) {
    var bound = most;
    if (most > 0.0) {
        bound = bitcast<f32>(bitcast<u32>(most * 1.00001) + 1u);
    }
    br_majorant[i] = bound;
    br_dist_out[i] = select(BR_REACH_CAP + 1u, 0u, most > 0.0);
}

// How much further than its faces a brick looks into the nest, in the nest's
// voxels.
const BR_NEST_SLACK: f32 = 0.03125;

// The nest's part in each brick's majorant: its voxels in the brick, and the
// ones just beyond the brick's faces. A brick wholly inside the nest is the
// nest's alone: no read there is of the outer field (volume.wgsl sample_sigma),
// and its cloud would only keep a walk from passing where the nest is clear.
@compute @workgroup_size(64)
fn br_nest_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let c = br_unflat(i);
    let n = vec3<i32>(br.field_dims);
    let side = i32(br.brick_voxels);
    let voxel = (u.bmax - u.bmin) / vec3<f32>(n);
    var low = u.bmin + vec3<f32>(c * side) * voxel;
    var high = u.bmin + vec3<f32>(min((c + vec3<i32>(1)) * side, n)) * voxel;
    if (UNEVEN_LEVELS) {
        low.z = level_height(f32(c.z * side) - 0.5);
        high.z = level_height(f32(min((c.z + 1) * side, n.z)) - 0.5);
    }
    let dims = level_data_dims(nest_vol);
    let across = (u.nest_bmax - u.nest_bmin) / dims;
    // A walk finds its brick and its place in the nest by different sums, each
    // rounded: a read by a face the two share, or by one that runs through the
    // centres of the nest's voxels, can fall just past what the brick covers.
    // A little more is counted in on every side.
    low = low - across * BR_NEST_SLACK;
    high = high + across * BR_NEST_SLACK;
    if (any(high < u.nest_bmin) || any(low > u.nest_bmax)) {
        return;
    }
    var lowest = (low - u.nest_bmin) / across - 0.5;
    var highest = (high - u.nest_bmin) / across - 0.5;
    lowest.z = nest_coord_z(max(low.z, u.nest_bmin.z)).x;
    highest.z = nest_coord_z(min(high.z, u.nest_bmax.z)).x;
    let last = vec3<i32>(dims) - vec3<i32>(1);
    let a = clamp(vec3<i32>(floor(lowest)), vec3<i32>(0), last);
    let b = clamp(vec3<i32>(ceil(highest)), vec3<i32>(0), last);
    var most = 0.0;
    for (var x = a.x; x <= b.x; x = x + 1) {
        for (var y = a.y; y <= b.y; y = y + 1) {
            for (var z = a.z; z <= b.z; z = z + 1) {
                most = max(most, textureLoad(nest_vol, vec3<i32>(z, y, x), 0).r);
            }
        }
    }
    let inside = all(low >= u.nest_bmin) && all(high <= u.nest_bmax);
    if (inside || most > br_majorant[i]) {
        br_keep(i, most);
    }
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

// The hops' passes keep a mask a brick, of the boxes of one height: byte r has
// a bit for each octant whose box 2^r times as wide as high is empty.

// The octants on an axis's positive side, as bits.
fn br_hop_octants(axis: i32) -> u32 {
    return select(select(0xf0u, 0xccu, axis == 1), 0xaau, axis == 0);
}

// The bits of `fits`, an octant each, as the low bits of the octants' fours.
fn br_hop_fours(fits: u32) -> u32 {
    var x = (fits | (fits << 12u)) & 0x000f000fu;
    x = (x | (x << 6u)) & 0x03030303u;
    return (x | (x << 3u)) & 0x11111111u;
}

// `code` for the octants of brick i that `fits` has.
fn br_hop_keep(i: u32, fits: u32, code: u32) {
    let fours = br_hop_fours(fits);
    br_codes[i] = (br_codes[i] & ~(fours * 15u)) | (fours * code);
}

// The octants of mask byte `r` whose boxes are empty at all of the bricks `d`
// away from c along the axes of `along` (each 1 or 0) as well as at c: the box
// twice as long along those is the union of the ones there. The bricks on
// either side serve the octants of that side. Off the grid all is empty.
fn br_hop_union(c: vec3<i32>, along: vec3<i32>, d: i32, r: u32) -> u32 {
    let dims = vec3<i32>(br.brick_dims);
    var fits = 0xffu;
    for (var n = 0; n < 27 && fits != 0u; n = n + 1) {
        let o = vec3<i32>(n / 9, (n / 3) % 3, n % 3) - vec3<i32>(1);
        if (any(abs(o) > along)) {
            continue;
        }
        // The octants that this brick is in the way of.
        var asks = 0xffu;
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
            fits = fits & ~(asks & ~(br_dist_in[br_flat(q)] >> (8u * r)));
        }
    }
    return fits;
}

// The boxes of one brick: code 1 for an empty one, 0 for one with cloud.
@compute @workgroup_size(64)
fn br_hop_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let empty = br_majorant[i] <= 0.0;
    br_dist_out[i] = select(0u, 0xffu, empty);
    br_codes[i] = select(0u, 0x11111111u, empty);
}

// The boxes of br.code, from those of the same height and half the width.
@compute @workgroup_size(64)
fn br_hop_wide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let k = (br.code - 1u) / 3u;
    let r = (br.code - 1u) % 3u;
    let fits = br_hop_union(br_unflat(i), vec3<i32>(1, 1, 0),
                            1 << (k + r - 1u), r - 1u);
    br_dist_out[i] = br_dist_in[i] | (fits << (8u * r));
    br_hop_keep(i, fits, br.code);
}

// The boxes of br.code and the next, which are as wide as high and twice as
// wide, from those of half the height: there they were two and four times as
// wide as high.
@compute @workgroup_size(64)
fn br_hop_tall(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let c = br_unflat(i);
    let d = 1 << ((br.code - 1u) / 3u - 1u);
    let first = br_hop_union(c, vec3<i32>(0, 0, 1), d, 1u);
    let second = br_hop_union(c, vec3<i32>(0, 0, 1), d, 2u);
    br_dist_out[i] = first | (second << 8u);
    br_hop_keep(i, first, br.code);
    br_hop_keep(i, second, br.code + 1u);
}

@compute @workgroup_size(64)
fn br_hop_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = br.first + gid.x;
    if (i >= br.bricks) {
        return;
    }
    let c = br_unflat(i);
    textureStore(br_hops, vec3<i32>(c.z, c.y, c.x),
                 vec4<u32>(br_codes[i], 0u, 0u, 0u));
}
