// The quick light inside cloud (quicklight/params.wgsl): the flux phi* by
// diffusion on the volume, solved by multigrid.
//
//     -div(D grad phi*) = sigma' D*,        D = 1 / (3 (sigma' + ql.clear_sigma))
//
// D* the beam (the head of params.wgsl). Clear air has no diffusion: light
// crosses a gap in a straight line. ql.clear_sigma stands in for it, so that
// a gap between clouds passes light about as well as it would by sight: more
// readily upward than across (quicklight.py's CLEAR_SIGMA). What is wrong
// about that, the gather mends.
// At the box's top and floor (and sides, open) light leaves and the clear
// sky's comes in, by the Marshak condition: phi*/4 plus or minus half the net
// flux is the one-way flux. The air in the box adds what it scatters out of
// the beam, the mean over the period at its height.
//
// Cells are volumes with a conductance to each neighbour, all per cell
// volume. Level 0 is the volume; each coarser level halves x and y and keeps
// z, and relaxation solves whole columns at once (ql_relax, the tridiagonal
// solution in z, over a checkerboard of columns): cloud layers are thin and
// wide, and cells flat or tall, so the strong coupling is along z on every
// field, and this stays quick on all of them.
//
// The arrays hold every level one after another (ql_base).

// Per cell the means of sigma' (x) and of sigma' exp(-tau') (y), the depth in
// sigma' straight up from its middle (z), and tau' over tau from it toward the
// sun (w): 1 - omega g of the cloud on the way, which may be ice over droplets.
@group(2) @binding(4) var<storage, read_write> ql_cloud: array<vec4<f32>>;
// Conductances to x + 1, y + 1, z + 1, and out of the box, per volume.
@group(2) @binding(5) var<storage, read_write> ql_coupling: array<vec4<f32>>;
@group(2) @binding(6) var<storage, read_write> ql_right: array<vec4<f32>>;
@group(2) @binding(7) var<storage, read_write> ql_phi: array<vec4<f32>>;
// ql_views_fill's: the clear sky by level (quicklight/gather.wgsl).
@group(2) @binding(8) var<storage, read_write> ql_views: array<vec4<f32>>;


const QL_SHARE_POINTS: u32 = 16u;

fn ql_dims(level: u32) -> vec3<u32> {
    return vec3<u32>(ql.dims.x >> level, ql.dims.y >> level, ql.dims.z);
}

fn ql_base(level: u32) -> u32 {
    var base = 0u;
    for (var l = 0u; l < level; l = l + 1u) {
        let d = ql_dims(l);
        base = base + d.x * d.y * d.z;
    }
    return base;
}

fn ql_flat(c: vec3<u32>, d: vec3<u32>) -> u32 {
    return (c.x * d.y + c.y) * d.z + c.z;
}

// The volume's cells: the field's extinction and the beam averaged over
// ql.taps points a side.
@compute @workgroup_size(4, 4, 4)
fn ql_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec3<u32>(gid.x + ql.first, gid.y, gid.z);
    if (any(c >= ql.dims)) {
        return;
    }
    let n = ql.taps;
    let share = ql_share_toward_sun(u.bmin + (vec3<f32>(c) + 0.5) * ql.cell);
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < n * n * n; i = i + 1u) {
        let part = (vec3<f32>(f32(i / (n * n)), f32((i / n) % n), f32(i % n))
                    + 0.5) / f32(n);
        let p = u.bmin + (vec3<f32>(c) + part) * ql.cell;
        let sigma = sample_sigma(p);
        if (sigma <= 0.0) {
            continue;
        }
        let tau = sample_light_cache(p).r;
        sum = sum + sigma * ql_scaled_share(p) * vec2<f32>(1.0, exp(-share * tau));
    }
    ql_cloud[ql_flat(c, ql.dims)] = vec4<f32>(sum / f32(n * n * n), 0.0, share);
}

// The mean of ql_scaled_share over the cloud from p toward the sun, at points
// evenly spread on the way.
fn ql_share_toward_sun(p: vec3<f32>) -> f32 {
    if (ql.has_ice == 0u) {
        return ql.liquid_scaled;
    }
    var span = ray_box(p, safe_inv_dir(u.sun_dir)).y;
    if (PERIODIC_DOMAIN) {
        // @domain: a tiled field has the sun above the horizon (the host's)
        span = (u.bmax.z - p.z) / u.sun_dir.z;
    }
    var sum = vec2<f32>(1e-12 * ql_scaled_share(p), 1e-12);
    for (var i = 0u; i < QL_SHARE_POINTS; i = i + 1u) {
        // @domain: the points and their spread are in [0, 1]
        let part = f32(i) / f32(QL_SHARE_POINTS - 1u);
        let q = p + u.sun_dir * span * part * part;
        sum = sum + sample_sigma(q) * max(part, 0.02) * vec2<f32>(ql_scaled_share(q), 1.0);
    }
    return sum.x / sum.y;
}

// ql_cloud's depth straight up.
@compute @workgroup_size(8, 8, 1)
fn ql_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= ql.dims.xy)) {
        return;
    }
    let column = ql_flat(vec3<u32>(gid.xy, 0u), ql.dims);
    var above = 0.0;
    for (var i = 0u; i < ql.dims.z; i = i + 1u) {
        let at = column + ql.dims.z - 1u - i;
        let cloud = ql_cloud[at];
        let own = 0.5 * cloud.x * ql.cell.z;
        ql_cloud[at] = vec4<f32>(cloud.xy, above + own, cloud.w);
        above = above + 2.0 * own;
    }
}

// Light that comes in at a grazing angle leaves again more easily than
// diffusion has it: a few forward scatterings turn half of it back out. The
// share that stays, against diffusion's, by the cosine m of the angle to the
// cloud's surface: a fit to exact transmissions of slabs of depth tau' from 1
// to 10 at g = 0.865 (benchmarking/2026-12-21-overnight/quick-light.md). m is
// the depth straight up over the depth toward the sun, 1 at a cloud's side.
fn ql_stays(cloud: vec4<f32>) -> f32 {
    let slant = -log(max(cloud.y / max(cloud.x, 1e-20), 1e-20));
    let m = clamp(cloud.z / max(slant, 1e-6), 0.0, 1.0);
    return 1.0 - 0.36 * exp(-m / 0.18);
}

// 1 - omega g at p, by the ice's share there.
fn ql_scaled_share(p: vec3<f32>) -> f32 {
    if (ql.has_ice == 0u) {
        return ql.liquid_scaled;
    }
    return mix(ql.liquid_scaled, ql.ice_scaled, clamp(ice_fraction_at(p), 0.0, 1.0));
}

// Level 0's conductances and right-hand side. The answer starts where it is.
@compute @workgroup_size(4, 4, 4)
fn ql_setup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec3<u32>(gid.x + ql.first, gid.y, gid.z);
    let d = ql.dims;
    if (any(c >= d)) {
        return;
    }
    let at = ql_flat(c, d);
    let here = ql_cloud[at];
    let next = vec3<f32>(
        ql_cloud[ql_flat(vec3<u32>((c.x + 1u) % d.x, c.y, c.z), d)].x,
        ql_cloud[ql_flat(vec3<u32>(c.x, (c.y + 1u) % d.y, c.z), d)].x,
        ql_cloud[ql_flat(vec3<u32>(c.xy, min(c.z + 1u, d.z - 1u)), d)].x);
    let s = vec3<f32>(here.x) + ql.clear_sigma;
    var g = 1.0 / (1.5 * (s + next + ql.clear_sigma) * ql.cell * ql.cell);
    // To the outside: half a cell of diffusion, then Marshak's resistance.
    let out = 1.0 / (ql.cell * (1.5 * s * ql.cell + 2.0));
    var leak = 0.0;
    let height = u.bmin.z + (f32(c.z) + 0.5) * ql.cell.z;
    let air = ql_views[ql_view_row(height) + 2u + ql_sectors()];
    var right = here.y * ql_stays(here) * ql_beam(height)
              + air.rgb * ql_sunlit_cell(c) / max(air.a, 1e-3);
    if (c.z == d.z - 1u) {
        g.z = 0.0;
        leak = leak + out.z;
        right = right + out.z * 4.0 * ql_views[ql_view_row(u.bmax.z)].rgb;
    }
    if (c.z == 0u) {
        leak = leak + out.z;
        let below = u.bmin.xy + (vec2<f32>(c.xy) + 0.5) * ql.cell.xy;
        right = right + out.z * 4.0 * ql_views[ql_view_row(u.bmin.z) + 1u].rgb
              * ql_from_below(vec3<f32>(below, u.bmin.z));
    }
    if (!PERIODIC_DOMAIN) {
        // The sides see half the sky and half what is below.
        let views = ql_view_row(height);
        let side = ql_views[views].rgb + ql_views[views + 1u].rgb;
        for (var a = 0u; a < 2u; a = a + 1u) {
            if (c[a] == d[a] - 1u) {
                g[a] = 0.0;
                leak = leak + out[a];
                right = right + out[a] * 2.0 * side;
            }
            if (c[a] == 0u) {
                leak = leak + out[a];
                right = right + out[a] * 2.0 * side;
            }
        }
    }
    ql_coupling[at] = vec4<f32>(g, leak);
    ql_right[at] = vec4<f32>(right, 0.0);
}

// ql_sunlit averaged over the volume's cell c.
fn ql_sunlit_cell(c: vec3<u32>) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        sum = sum + 0.25 * ql_sunlit(u.bmin + (vec3<f32>(c) + ql_spread(i)) * ql.cell);
    }
    return sum;
}

// ql_from_sea averaged over the sea that lights the box's underside at p: a
// disc as wide as twice the box's height over it.
fn ql_from_below(p: vec3<f32>) -> f32 {
    let r = p.z - u.surface_z;
    var sum = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let a = 2.399963 * f32(i);
        // @domain: a sum of a count and a half
        let q = p.xy + r * sqrt((f32(i) + 0.5) / 8.0) * vec2<f32>(cos(a), sin(a));
        sum = sum + 0.125 * ql_from_sea(vec3<f32>(q, u.surface_z),
                                        ql_views[ql_sea_row() + ql_sectors()].x);
    }
    return sum;
}

// Two faces of a coarse cell's side in series, each way: half the fine
// cells' own inner face on both sides and the face between.
fn ql_series(inner: f32, face: f32, inner_next: f32) -> f32 {
    if (face <= 0.0) {
        return 0.0;
    }
    return 1.0 / (1.0 / max(inner, 1e-20) + 2.0 / face + 1.0 / max(inner_next, 1e-20));
}

// The conductances of level ql.level from the level below it.
@compute @workgroup_size(4, 4, 4)
fn ql_coarsen(@builtin(global_invocation_id) c: vec3<u32>) {
    let d = ql_dims(ql.level);
    if (any(c >= d)) {
        return;
    }
    let fine = ql_dims(ql.level - 1u);
    let base = ql_base(ql.level - 1u);
    var g = vec4<f32>(0.0);
    for (var i = 0u; i < 2u; i = i + 1u) {
        let x = 2u * c.x;
        let y = 2u * c.y;
        let along_x = base + ql_flat(vec3<u32>(x, y + i, c.z), fine);
        let along_x1 = base + ql_flat(vec3<u32>(x + 1u, y + i, c.z), fine);
        let along_x2 = base + ql_flat(vec3<u32>((x + 2u) % fine.x, y + i, c.z), fine);
        let along_y = base + ql_flat(vec3<u32>(x + i, y, c.z), fine);
        let along_y1 = base + ql_flat(vec3<u32>(x + i, y + 1u, c.z), fine);
        let along_y2 = base + ql_flat(vec3<u32>(x + i, (y + 2u) % fine.y, c.z), fine);
        g.x = g.x + 0.5 * ql_series(ql_coupling[along_x].x, ql_coupling[along_x1].x,
                                    ql_coupling[along_x2].x);
        g.y = g.y + 0.5 * ql_series(ql_coupling[along_y].y, ql_coupling[along_y1].y,
                                    ql_coupling[along_y2].y);
        g.z = g.z + 0.25 * (ql_coupling[along_x].z + ql_coupling[along_x1].z);
        g.w = g.w + 0.25 * (ql_coupling[along_x].w + ql_coupling[along_x1].w);
    }
    ql_coupling[ql_base(ql.level) + ql_flat(c, d)] = g;
}

// The neighbours of a cell in x and y at a level: their indices (x + 1,
// x - 1, y + 1, y - 1) and the conductances to them.
struct QlBeside {
    at: vec4<u32>,
    g: vec4<f32>,
};

fn ql_beside(c: vec3<u32>, d: vec3<u32>, base: u32) -> QlBeside {
    let at = base + vec4<u32>(
        ql_flat(vec3<u32>((c.x + 1u) % d.x, c.y, c.z), d),
        ql_flat(vec3<u32>((c.x + d.x - 1u) % d.x, c.y, c.z), d),
        ql_flat(vec3<u32>(c.x, (c.y + 1u) % d.y, c.z), d),
        ql_flat(vec3<u32>(c.x, (c.y + d.y - 1u) % d.y, c.z), d));
    let own = ql_coupling[base + ql_flat(c, d)];
    return QlBeside(at, vec4<f32>(own.x, ql_coupling[at.y].x,
                                  own.y, ql_coupling[at.w].y));
}

// One colour of the checkerboard of columns at ql.level, each solved whole
// with its neighbours held (Thomas's algorithm in z: up the column, each
// cell's answer in terms of the one above it, that cell's part kept in a;
// then down it).
@compute @workgroup_size(8, 8, 1)
fn ql_relax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = ql_dims(ql.level);
    let c = vec3<u32>(2u * gid.x + ((gid.y + ql.colour) & 1u), gid.y, 0u);
    if (c.x >= d.x || c.y >= d.y) {
        return;
    }
    let base = ql_base(ql.level);
    let column = base + ql_flat(c, d);
    var below = 0.0;                       // the conductance to z - 1
    var last = vec4<f32>(0.0);             // ql_phi at z - 1
    for (var k = 0u; k < d.z; k = k + 1u) {
        let beside = ql_beside(vec3<u32>(c.xy, k), d, base);
        let own = ql_coupling[column + k];
        let r = ql_right[column + k].rgb + below * last.rgb
              + beside.g.x * ql_phi[beside.at.x].rgb
              + beside.g.y * ql_phi[beside.at.y].rgb
              + beside.g.z * ql_phi[beside.at.z].rgb
              + beside.g.w * ql_phi[beside.at.w].rgb;
        let diagonal = own.w + own.z + below * (1.0 - last.a)
                     + dot(beside.g, vec4<f32>(1.0));
        last = vec4<f32>(r, own.z) / diagonal;
        ql_phi[column + k] = last;
        below = own.z;
    }
    var above = vec3<f32>(0.0);
    for (var i = 0u; i < d.z; i = i + 1u) {
        let k = d.z - 1u - i;
        above = ql_phi[column + k].rgb + ql_phi[column + k].a * above;
        ql_phi[column + k] = vec4<f32>(above, 0.0);
    }
}

fn ql_residual(c: vec3<u32>, d: vec3<u32>, base: u32) -> vec3<f32> {
    let at = base + ql_flat(c, d);
    let own = ql_coupling[at];
    let phi = ql_phi[at].rgb;
    let beside = ql_beside(c, d, base);
    var r = ql_right[at].rgb - own.w * phi
          + beside.g.x * (ql_phi[beside.at.x].rgb - phi)
          + beside.g.y * (ql_phi[beside.at.y].rgb - phi)
          + beside.g.z * (ql_phi[beside.at.z].rgb - phi)
          + beside.g.w * (ql_phi[beside.at.w].rgb - phi);
    if (c.z + 1u < d.z) {
        r = r + own.z * (ql_phi[at + 1u].rgb - phi);
    }
    if (c.z > 0u) {
        r = r + ql_coupling[at - 1u].z * (ql_phi[at - 1u].rgb - phi);
    }
    return r;
}

// Level ql.level's right-hand side: what the level below it still lacks. Its
// answer starts at zero.
@compute @workgroup_size(4, 4, 4)
fn ql_restrict(@builtin(global_invocation_id) c: vec3<u32>) {
    let d = ql_dims(ql.level);
    if (any(c >= d)) {
        return;
    }
    let fine = ql_dims(ql.level - 1u);
    let base = ql_base(ql.level - 1u);
    var r = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i = i + 1u) {
        r = r + 0.25 * ql_residual(
            vec3<u32>(2u * c.x + (i & 1u), 2u * c.y + (i >> 1u), c.z), fine, base);
    }
    let at = ql_base(ql.level) + ql_flat(c, d);
    ql_right[at] = vec4<f32>(r, 0.0);
    ql_phi[at] = vec4<f32>(0.0);
}

// Level ql.level's answer mended by the level above it, linear in x and y
// between that level's cells.
@compute @workgroup_size(4, 4, 4)
fn ql_prolong(@builtin(global_invocation_id) c: vec3<u32>) {
    let d = ql_dims(ql.level);
    if (any(c >= d)) {
        return;
    }
    let coarse = ql_dims(ql.level + 1u);
    let base = ql_base(ql.level + 1u);
    let near = c.xy / 2u;
    var far = near;
    for (var a = 0u; a < 2u; a = a + 1u) {
        let n = coarse[a];
        if ((c[a] & 1u) == 1u) {
            far[a] = select(min(near[a] + 1u, n - 1u), (near[a] + 1u) % n,
                            PERIODIC_DOMAIN);
        } else {
            far[a] = select(max(near[a], 1u) - 1u, (near[a] + n - 1u) % n,
                            PERIODIC_DOMAIN);
        }
    }
    let mend = 0.5625 * ql_phi[base + ql_flat(vec3<u32>(near, c.z), coarse)].rgb
        + 0.1875 * (ql_phi[base + ql_flat(vec3<u32>(far.x, near.y, c.z), coarse)].rgb
                    + ql_phi[base + ql_flat(vec3<u32>(near.x, far.y, c.z), coarse)].rgb)
        + 0.0625 * ql_phi[base + ql_flat(vec3<u32>(far, c.z), coarse)].rgb;
    let at = ql_base(ql.level) + ql_flat(c, d);
    ql_phi[at] = ql_phi[at] + vec4<f32>(mend, 0.0);
}
