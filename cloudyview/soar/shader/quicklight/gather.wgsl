// The quick light at a point (quicklight/params.wgsl): what it sees.
//
// The directions are sectors of the sphere, ql.bands even in the vertical
// cosine times ql.azimuths about the sun's azimuth, each a whole number of
// the profile's bins. Along a sector's middle a ray steps through the volume
// (ql_emission, whose coarser copies widen with the sector), adding what the
// cloud there gives off, (phi* + D*) / (4 pi) per scaled depth, and thinning; what is
// left of it at the box's side meets the clear sky's light in that sector,
// as ql_views has it at the point's height. A point that no cloud is near so
// gets the clear sky's flux to rounding.

// The volume's light, (phi* + D*) / (4 pi), in the clear cells too, and
// sigma' times QL_LENGTH (half precision's range), with coarser copies.
@group(2) @binding(9) var ql_emission: texture_3d<f32>;
@group(2) @binding(10) var ql_emission_samp: sampler;
@group(2) @binding(11) var ql_emission_out: texture_storage_3d<rgba16float, write>;
// The flux of scattered light per cell, over ql.flux_scale; a is 1 in the
// cells near cloud, the ones that are made.
@group(2) @binding(12) var ql_flux_out: texture_storage_3d<rgba16float, write>;
// The flux from every sector together, the mean over a block of QL_BLOCK x
// QL_BLOCK x 1 cells, (x, y, z), and 1 where a cell of the block is near
// cloud. It changes slowly: taken at every cell instead, for four times the
// work, the even term is 0.3 to 2.4 % rms another (quick-light.md).
@group(2) @binding(19) var ql_around: texture_3d<f32>;
@group(2) @binding(20) var ql_around_out: texture_storage_3d<rgba16float, write>;
// The march's cells' majorants (bricks.wgsl).
@group(2) @binding(13) var<storage, read> ql_majorant: array<f32>;
// The air's grid's flux, (x, y, level) as the march reads it (lm_air_grid).
@group(2) @binding(14) var ql_air_out: texture_storage_3d<rgba16float, write>;

const QL_BLOCK: u32 = 2u;
const QL_LENGTH: f32 = 100.0;
const QL_CLEAR: f32 = 1e-8;    // no cloud: sigma' under this, per metre
const QL_STEPS: u32 = 96u;
// The coarsest copy a ray reads: past it a copy has too few cells over the
// box's height. The least steps from the box's floor to its top.
const QL_COARSEST: f32 = 3.0;
const QL_ACROSS: f32 = 8.0;

fn ql_sectors() -> u32 {
    return ql.bands * ql.azimuths;
}

// ql_views' row for height z: the flux down through a level surface, the
// flux up, and then each sector's flux (its radiance times its solid angle),
// all of ql_open, the light beyond the cloud; with a sector's, the share of
// what the air there scatters into it that is the sun's own. Last, what the air at that
// height scatters out of the beam, less what it absorbs, per metre, and ql_sunlit
// there: these two are means over the period, and what they are at one place
// goes by its own ql_sunlit.
fn ql_view_row(z: f32) -> u32 {
    let level = u32(clamp(z / ql.level_dz, 0.0, f32(ql.levels - 1u)));
    return level * (3u + ql_sectors());
}

// The sector the profile's bin (m, f) is in, on one side of the sun's plane.
fn ql_sector_of(m: u32, f: u32, other_side: bool) -> u32 {
    let turn = select(f, 2u * QL_PHI - 1u - f, other_side);
    return m * ql.bands / QL_MU * ql.azimuths + turn * ql.azimuths / (2u * QL_PHI);
}

// How many of the bin b's two halves are in sector s.
fn ql_bin_in(b: u32, s: u32) -> f32 {
    let m = b / QL_PHI;
    let f = b % QL_PHI;
    return select(0.0, 1.0, ql_sector_of(m, f, false) == s)
         + select(0.0, 1.0, ql_sector_of(m, f, true) == s);
}

// Past the levels, a row for the sea: per sector going up, the share of what it
// sends that is the sun's own; then that share of the flux, and the mean of the
// light ql_floor_light is taken over.
fn ql_sea_row() -> u32 {
    return ql.levels * (3u + ql_sectors());
}

fn ql_sector_direction(s: u32) -> vec3<f32> {
    let mu = (f32(s / ql.azimuths) + 0.5) * 2.0 / f32(ql.bands) - 1.0;
    let a = (f32(s % ql.azimuths) + 0.5) * MC_TWO_PI / f32(ql.azimuths);
    return ql_direction(mu, a);
}

@compute @workgroup_size(16)
fn ql_views_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let level = gid.x;
    if (level >= ql.levels) {
        return;
    }
    let row = ql_view_row((f32(level) + 0.5) * ql.level_dz);
    let solid = QL_FOUR_PI / f32(QL_BINS);
    var down = vec3<f32>(0.0);
    var up = vec3<f32>(0.0);
    var net = vec3<f32>(0.0);
    let z = ql_level_z(level);
    let k = ql_molecules(z) + vec3<f32>(ql_haze(z));
    let here = ql_mean_at(level, ql_sectors());
    let sunlit = here.a + dot(here.rgb, vec3<f32>(1.0 / 3.0))
                        / dot(ql_beam(z), vec3<f32>(1.0 / 3.0));
    for (var s = 0u; s < ql_sectors(); s = s + 1u) {
        ql_views[row + 2u + s] = vec4<f32>(0.0);
    }
    for (var b = 0u; b < QL_BINS; b = b + 1u) {
        let m = b / QL_PHI;
        let f = b % QL_PHI;
        let mu = ql_bin_mu(m, 0.5);
        let l = ql_open[level * QL_BINS + b].rgb * solid;
        net = net + solid * (ql_source[level * QL_BINS + b].rgb
                             - k * ql_sky[level * QL_BINS + b].rgb);
        if (mu < 0.0) {
            down = down - mu * l;
        } else {
            up = up + mu * l;
        }
        for (var side = 0u; side < 2u; side = side + 1u) {
            let at = row + 2u + ql_sector_of(m, f, side == 1u);
            ql_views[at] = ql_views[at] + vec4<f32>(0.5 * l, 0.0);
        }
    }
    // Per sector, what the air scatters: the sun's light, and all.
    let once = ql_beam(z) * sunlit;
    for (var s = 0u; s < ql_sectors(); s = s + 1u) {
        var gives = vec2<f32>(0.0);
        for (var b = 0u; b < QL_BINS; b = b + 1u) {
            let n = ql_bin_in(b, s);
            if (n > 0.0) {
                let first = (ql_molecules(z) * ql_first[b].x
                             + ql_haze(z) * ql.haze_albedo * ql_first[b].y) * once;
                gives = gives + n * vec2<f32>(
                    dot(first, vec3<f32>(1.0)),
                    dot(ql_source[level * QL_BINS + b].rgb, vec3<f32>(1.0)));
            }
        }
        ql_views[row + 2u + s].a = min(gives.x / max(gives.y, 1e-20), 1.0);
    }
    ql_views[row] = vec4<f32>(down, 0.0);
    ql_views[row + 1u] = vec4<f32>(up, 0.0);
    ql_views[row + 2u + ql_sectors()] = vec4<f32>(max(net, vec3<f32>(0.0)), sunlit);
}

// ql_views' last row (ql_sea_row): of the light the sea sends up, the share
// that is the sun's own.
@compute @workgroup_size(1)
fn ql_sea_views() {
    let white = vec3<f32>(1.0 / 3.0);
    let here = ql_mean_at(0u, ql_sectors());
    let beam = dot(ql_beam(0.0) * here.a + here.rgb, white);
    let last = QL_BINS / 2u;
    // The sun's light and all, summed in x and y per sector, and their fluxes.
    var flux = vec2<f32>(0.0);
    for (var s = 0u; s < ql_sectors(); s = s + 1u) {
        ql_views[ql_sea_row() + s] = vec4<f32>(0.0);
    }
    for (var b = last; b < QL_BINS; b = b + 1u) {
        let m = b / QL_PHI;
        let suns = beam * dot(ql_sea[(b - last) * (last + 1u) + last].rgb, white);
        let both = vec2<f32>(suns, max(dot(ql_floor(b), white), suns));
        flux = flux + ql_bin_mu(m, 0.5) * both;
        for (var side = 0u; side < 2u; side = side + 1u) {
            let at = ql_sea_row() + ql_sector_of(m, b % QL_PHI, side == 1u);
            ql_views[at] = ql_views[at] + vec4<f32>(both, 0.0, 0.0);
        }
    }
    for (var s = 0u; s < ql_sectors(); s = s + 1u) {
        let sent = ql_views[ql_sea_row() + s];
        ql_views[ql_sea_row() + s].a = sent.x / max(sent.y, 1e-20);
    }
    var light = 0.0;
    let cells = ql.dims.x * ql.dims.y;
    for (var i = 0u; i < cells; i = i + 1u) {
        light = light + dot(ql_phi[i * ql.dims.z].rgb, white) / f32(cells);
    }
    ql_views[ql_sea_row() + ql_sectors()] = vec4<f32>(flux.x / max(flux.y, 1e-20), light, 0.0, 0.0);
}

// ql_emission's finest copy, from the diffusion's answer.
@compute @workgroup_size(4, 4, 4)
fn ql_emit(@builtin(global_invocation_id) c: vec3<u32>) {
    if (any(c >= ql.dims)) {
        return;
    }
    let at = ql_flat(c, ql.dims);
    let cloud = ql_cloud[at];
    let height = u.bmin.z + (f32(c.z) + 0.5) * ql.cell.z;
    var sun = 0.0;
    if (cloud.x > QL_CLEAR) {
        sun = cloud.y / cloud.x;
    } else {
        sun = ql_sunlit(u.bmin + (vec3<f32>(c) + 0.5) * ql.cell);
    }
    let light = (ql_phi[at].rgb + sun * ql_beam(height)) / QL_FOUR_PI;
    textureStore(ql_emission_out, c, vec4<f32>(light, cloud.x * QL_LENGTH));
}

// The next coarser copy: ql_emission is a view of the one before alone. The
// light is the cloud's where there is any.
@compute @workgroup_size(4, 4, 4)
fn ql_shrink(@builtin(global_invocation_id) c: vec3<u32>) {
    if (any(c >= textureDimensions(ql_emission_out))) {
        return;
    }
    let most = textureDimensions(ql_emission, 0) - vec3<u32>(1u);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 8u; i = i + 1u) {
        let at = 2u * c + vec3<u32>(i & 1u, (i >> 1u) & 1u, i >> 2u);
        let part = textureLoad(ql_emission, min(at, most), 0);
        let weight = part.a + QL_CLEAR * QL_LENGTH;
        sum = sum + vec4<f32>(weight * part.rgb, part.a);
    }
    let light = sum.rgb / (sum.a + 8.0 * QL_CLEAR * QL_LENGTH);
    textureStore(ql_emission_out, c, vec4<f32>(light, 0.125 * sum.a));
}

// Along d from p: the cloud's light on the way (rgb), dimmed by the air, and
// the share of what is beyond that is left (a). With `s` a sector, what is
// different from that sector's light in the clear sky (ql_flux_from): the light
// each bit of cloud keeps back is taken off, and each stretch of the air gives
// by the sun that reaches it. From step to step the cloud's light runs evenly with
// depth: a cell may be many deep, and what is seen of it is the light at its face,
// toward the cell before, not its middle's.
fn ql_look(p: vec3<f32>, d: vec3<f32>, s: u32) -> vec4<f32> {
    let inv = safe_inv_dir(d);
    var span = vec2<f32>(0.0);
    if (PERIODIC_DOMAIN) {
        let a = (u.bmin.z - p.z) * inv.z;
        let b = (u.bmax.z - p.z) * inv.z;
        span = vec2<f32>(min(a, b), max(a, b));
    } else {
        span = ray_box(p, inv);
    }
    var seen = vec3<f32>(0.0);
    var left = 1.0;
    var t = max(span.x, 0.0);
    let extent = u.bmax - u.bmin;
    // The side of a volume's cell, and a sector's width per distance.
    let side = min(min(ql.cell.x, ql.cell.y), ql.cell.z);
    // @domain: a positive constant over a count of at least 1
    let wide = 0.7 * sqrt(QL_FOUR_PI / f32(ql_sectors()));
    // No step crosses more than a part of the box's height: a deck is bright
    // on its sunlit side.
    let most = extent.z / (QL_ACROSS * abs(d.z));
    let toward = s < ql_sectors();
    if (toward && t > 0.0) {
        seen = ql_air_shade(p, d, 0.0, t, s);
    }
    var near = ql_cloud_at(p + d * t, wide * t / side);
    for (var n = 0u; n < QL_STEPS && t < span.y && left > 0.005; n = n + 1u) {
        let dt = min(min(max(0.75 * side, ql.reach * t), most), span.y - t);
        let q = p + d * (t + 0.5 * dt);
        let far = ql_cloud_at(p + d * (t + dt), wide * (t + dt) / side);
        let tau = 0.5 * (near.a + far.a) * dt;
        if (tau > 1e-7) {
            let through = exp(-tau);
            let air = exp(-ql_air_tau(p.z, d.z, t + 0.5 * dt));
            // Of 1 - e^-tau, the far end's part, by its series where tau is small.
            let of_far = select((1.0 - (1.0 + tau) * through) / tau,
                                0.5 * tau - tau * tau / 3.0, tau < 1e-2);
            var gives = near.rgb * (1.0 - through - of_far) + far.rgb * of_far;
            if (toward) {
                gives = gives - (1.0 - through) * ql_views[ql_view_row(q.z) + 2u + s].rgb
                              * f32(ql_sectors()) / QL_FOUR_PI;
            }
            seen = seen + left * gives * air;
            left = left * through;
        }
        near = far;
        if (toward) {
            seen = seen + left * ql_air_shade(p, d, t, t + dt, s);
        }
        t = t + dt;
    }
    return vec4<f32>(seen, left);
}

// ql_emission at q for a ray `cells` of the volume's cells wide there.
fn ql_cloud_at(q: vec3<f32>, cells: f32) -> vec4<f32> {
    let lod = min(log2(max(cells, 1.0)), QL_COARSEST);
    let cloud = textureSampleLevel(ql_emission, ql_emission_samp,
                                   (q - u.bmin) / (u.bmax - u.bmin), lod);
    return vec4<f32>(cloud.rgb, cloud.a / QL_LENGTH);
}

// What the air from t0 to t1 along d from p sends to p in sector s, as a
// radiance, more or less than it does on average (ql_open's, the difference
// of L between its ends): by the sun it gets over the mean at its height, as
// far as what it scatters is the sun's own light and not the sky's.
fn ql_air_shade(p: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, s: u32) -> vec3<f32> {
    let q = p + d * (0.5 * (t0 + t1));
    let near = ql_views[ql_view_row(p.z + d.z * t0) + 2u + s].rgb
             * exp(-ql_air_tau(p.z, d.z, t0));
    let far = ql_views[ql_view_row(p.z + d.z * t1) + 2u + s].rgb
            * exp(-ql_air_tau(p.z, d.z, t1));
    let row = ql_view_row(q.z) + 2u;
    let mean = max(ql_views[row + ql_sectors()].a, 1e-3);
    return max(near - far, vec3<f32>(0.0)) * ql_views[row + s].a * (ql_sunlit(q) / mean - 1.0)
         * f32(ql_sectors()) / QL_FOUR_PI;
}

// The flux at p from sector s, which is of the light's travel, so the look is
// the other way. Without cloud it is ql_views', L(p). Cloud at distance t
// keeps back what comes from behind it, exp(-tau_air(t)) L(there), and gives
// its own; the light of the air before it stays, by the sun it gets.
fn ql_flux_from(p: vec3<f32>, s: u32) -> vec3<f32> {
    let d = -ql_sector_direction(s);
    let seen = ql_look(p, d, s);
    let clear = ql_views[ql_view_row(p.z) + 2u + s].rgb;
    var flux = clear + seen.rgb * QL_FOUR_PI / f32(ql_sectors());
    if (d.z < 0.0) {
        let down = (u.surface_z - p.z) / d.z;
        let air = max(min((u.bmin.z - p.z) / d.z, down), 0.0);
        let below = ql_views[ql_view_row(u.surface_z) + 2u + s].rgb
                  * exp(-ql_air_tau(p.z, d.z, down)) * (ql_from_sea(p + d * down, ql_views[ql_sea_row() + s].a) - 1.0)
                  + ql_air_shade(p, d, air, down, s) * QL_FOUR_PI / f32(ql_sectors());
        flux = flux + seen.a * below;
    }
    return max(flux, vec3<f32>(0.0));
}

// How much more light comes up from the sea at p than from the sea on average:
// the `share` of it that is the sun's own by the beam that reaches p, the rest by
// the light diffusion has at the box's floor there.
fn ql_from_sea(p: vec3<f32>, share: f32) -> f32 {
    let sunlit = ql_sunlit(p) / max(ql_views[2u + ql_sectors()].a, 1e-6);
    return mix(ql_floor_light(p), sunlit, share);
}

// The volume's column at c, one past its edge at most: across the seam where
// the field is tiled, else the edge's own. (% is not defined of a negative
// number under Vulkan, and wgpu hands it on.)
fn ql_column_at(c: vec2<i32>, side: vec2<i32>) -> vec2<i32> {
    if (PERIODIC_DOMAIN) {
        return (c + side) % side;
    }
    return clamp(c, vec2<i32>(0), side - 1);
}

// The diffusion's light in the volume's lowest cells at p, over its mean there.
// 1 before the first answer, and beside an open field.
fn ql_floor_light(p: vec3<f32>) -> f32 {
    let mean = ql_views[ql_sea_row() + ql_sectors()].y;
    let side = vec2<i32>(ql.dims.xy);
    let at = (wrap_to_domain(p).xy - u.bmin.xy) / ql.cell.xy - 0.5;
    if (mean <= 0.0 || (!PERIODIC_DOMAIN
        && (any(at < vec2<f32>(-0.5)) || any(at > vec2<f32>(side) - 0.5)))) {
        return 1.0;
    }
    let low = vec2<i32>(floor(at));
    let part = at - floor(at);
    var sum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let corner = vec2<i32>(i & 1, i >> 1u);
        let c = ql_column_at(low + corner, side);
        let w = mix(1.0 - part, part, vec2<f32>(corner));
        sum = sum + w.x * w.y * dot(ql_phi[ql_flat(vec3<u32>(vec2<u32>(c), 0u), ql.dims)].rgb,
                                    vec3<f32>(1.0 / 3.0));
    }
    return sum / mean;
}

// How much of the clear sky's sunlight reaches p, below the cloud or beside
// it: what is still about the beam, D*. The light from the sea and the low
// air is the sunlight's that reaches them.
fn ql_sunlit(p: vec3<f32>) -> f32 {
    return exp(-ql_depth_beyond(p).y);
}

// ql_cloud's depth straight up and share toward the sun (its zw) at p, between
// the cells' middles.
fn ql_depths_at(p: vec3<f32>) -> vec2<f32> {
    let side = vec3<i32>(ql.dims);
    let at = (wrap_to_domain(p) - u.bmin) / ql.cell - 0.5;
    let low = vec3<i32>(floor(at));
    let part = at - floor(at);
    var sum = vec2<f32>(0.0);
    for (var i = 0; i < 8; i = i + 1) {
        let corner = vec3<i32>(i & 1, (i >> 1u) & 1, i >> 2u);
        let c = vec3<i32>(ql_column_at(low.xy + corner.xy, side.xy),
                          clamp(low.z + corner.z, 0, side.z - 1));
        let w = mix(1.0 - part, part, vec3<f32>(corner));
        sum = sum + w.x * w.y * w.z * ql_cloud[ql_flat(vec3<u32>(c), ql.dims)].zw;
    }
    return sum;
}

// The cloud's depth toward the sun from any point: tau, and tau'.
fn ql_depth_beyond(p: vec3<f32>) -> vec2<f32> {
    var span = ray_box(p, safe_inv_dir(u.sun_dir));
    if (PERIODIC_DOMAIN) {
        // @domain: a tiled field has the sun above the horizon (the host's)
        span = (vec2<f32>(u.bmin.z, u.bmax.z) - p.z) / u.sun_dir.z;
    }
    if (span.y <= max(span.x, 0.0)) {
        return vec2<f32>(0.0);
    }
    let inside = p + u.sun_dir * max(span.x, 0.0);
    return sample_light_cache(inside).r * vec2<f32>(1.0, ql_depths_at(inside).y);
}

// Numbers spread evenly over [0, 1)^3, the n-th.
fn ql_spread(n: u32) -> vec3<f32> {
    return fract(0.5 + f32(n) * vec3<f32>(0.8191725134, 0.6710436067, 0.5497004779));
}

// Whether cell c is near cloud: the ones whose flux the march can read.
fn ql_wanted(c: vec3<u32>) -> bool {
    return ql_majorant[ql_flat(c, ql.cell_dims)] > -1.0;
}

// ql_around, a row of blocks along y and z at the block x of ql.first on.
@compute @workgroup_size(4, 4, 1)
fn ql_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = vec3<u32>(gid.z + ql.first, gid.y, gid.x);
    if (any(block >= textureDimensions(ql_around_out))) {
        return;
    }
    let low = vec3<u32>(block.xy * QL_BLOCK, block.z);
    let size = min(vec2<u32>(QL_BLOCK), ql.cell_dims.xy - low.xy);
    var wanted = false;
    for (var i = 0u; i < size.x * size.y; i = i + 1u) {
        wanted = wanted || ql_wanted(low + vec3<u32>(i % size.x, i / size.x, 0u));
    }
    var flux = vec4<f32>(0.0);
    if (wanted) {
        for (var s = 0u; s < ql_sectors(); s = s + 1u) {
            let part = ql_spread(s) * vec3<f32>(vec2<f32>(size), 1.0);
            flux = flux + vec4<f32>(ql_flux_from(ql_cell_point(low, part), s), 0.0);
        }
        flux.a = 1.0;
    }
    textureStore(ql_around_out, block, flux);
}

// The flux in the march's cells near cloud, a slab of them along x from
// ql.first: what comes from around, and what is still near the beam, which
// changes from cell to cell as the depth toward the sun does.
@compute @workgroup_size(4, 4, 4)
fn ql_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec3<u32>(gid.z + ql.first, gid.y, gid.x);
    if (any(c >= ql.cell_dims)) {
        return;
    }
    let texel = vec3<u32>(c.z, c.y, c.x);
    if (!ql_wanted(c)) {
        textureStore(ql_flux_out, texel, vec4<f32>(0.0));
        return;
    }
    let blocks = vec3<f32>(textureDimensions(ql_around, 0))
               * vec3<f32>(f32(QL_BLOCK), f32(QL_BLOCK), 1.0);
    // The cell's own block is made, so a is over a half.
    let around = textureSampleLevel(ql_around, ql_emission_samp,
                                    (vec3<f32>(c) + 0.5) / blocks, 0.0);
    var near = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let part = (vec3<f32>(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u))
                    + 0.5) * 0.5;
        near = near + 0.125 * ql_near_beam(ql_cell_point(c, part));
    }
    let centre = ql_cell_point(c, vec3<f32>(0.5));
    let flux = max(around.rgb / max(around.a, 0.5) + near * ql_beam(centre.z),
                   vec3<f32>(0.0));
    textureStore(ql_flux_out, texel, vec4<f32>(flux, 1.0));
}

// The point `part` of the way across the march's cell c, in the box.
fn ql_cell_point(c: vec3<u32>, part: vec3<f32>) -> vec3<f32> {
    let g = (vec3<f32>(c) + part) * f32(ql.cell_voxels);
    var p = u.bmin + g / u.field_dims * (u.bmax - u.bmin);
    if (UNEVEN_LEVELS) {
        p.z = level_frac_height(min(g.z / u.field_dims.z, 1.0));
    }
    return min(p, u.bmax);
}

// Over E at p: the scattered light that is still near the beam, D* - D.
//
// Less where light comes in at a grazing angle. Diffusion counts what has
// just scattered out of D* as going every way at once, and beside a surface
// it was not: against exact slabs (g = 0.865, quick-light.md) its flux is off
// by about (2 m - 1) D* from a depth of 0.12 in sigma' on, m the cosine to the
// cloud's surface as in ql_stays. Only the part below zero, m < 1/2, is taken:
// adding the rest made every field measured worse, a cloud's top being no
// slab's.
fn ql_near_beam(p: vec3<f32>) -> f32 {
    let beyond = ql_depth_beyond(p);
    let slant = beyond.y;
    let depth = select(0.0, min(ql_depths_at(p).x, slant), p.z < u.bmax.z);
    let m = depth / max(slant, 1e-9);
    return exp(-slant) * (1.0 + min(2.0 * m - 1.0, 0.0) * (1.0 - exp(-depth / 0.12)))
         - exp(-beyond.x);
}

// A point of the air's grid's cell, outside cloud where the cell has any: the
// first of four that is, or the last. The loop goes through all four: with a
// `break` at the one found, NVIDIA's driver never came back from ql_grid, one
// light in every few of Utah's (benchmarking/2026-12-21-overnight/quick-light.md).
fn ql_grid_point(c: vec3<u32>, n: u32) -> vec3<f32> {
    var p = vec3<f32>(0.0);
    var found = false;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let part = ql_spread(n + 61u * i);
        let next = vec3<f32>(ql.grid_lo + (vec2<f32>(c.xy) + part.xy) * ql.grid_cell,
                             (f32(c.z) + part.z) * ql.level_dz);
        p = select(next, p, found);
        let g = (p - u.bmin) / (u.bmax - u.bmin);
        let outside = g.z < 0.0 || g.z > 1.0 || (!PERIODIC_DOMAIN
            && (any(g.xy < vec2<f32>(0.0)) || any(g.xy > vec2<f32>(1.0))));
        let cloud = textureSampleLevel(ql_emission, ql_emission_samp, g, 0.0).a;
        found = found || outside || cloud <= 1e-6;
    }
    return p;
}

// The air's grid's flux.
@compute @workgroup_size(4, 4, 4)
fn ql_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec3<u32>(gid.x + ql.first, gid.y, gid.z);
    let d = ql.grid_dims;
    if (any(c >= d)) {
        return;
    }
    var flux = vec3<f32>(0.0);
    for (var s = 0u; s < ql_sectors(); s = s + 1u) {
        let p = ql_grid_point(c, s);
        flux = flux + ql_flux_from(p, s);
        flux = flux + ql_near_beam(p) * ql_beam(p.z) / f32(ql_sectors());
    }
    textureStore(ql_air_out, c, vec4<f32>(flux * ql.flux_scale, 0.0));
}

// ql_mean (column.wgsl): at each of the air's grid's levels, the averages
// over ql.profile_points points of the period.
@compute @workgroup_size(16)
fn ql_profile(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ql_sectors() + 1u;
    let level = gid.x / n;
    let s = gid.x % n;
    if (level >= ql.grid_dims.z) {
        return;
    }
    let extent = ql.grid_cell * vec2<f32>(ql.grid_dims.xy);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < ql.profile_points; i = i + 1u) {
        let part = ql_spread(i);
        let p = vec3<f32>(ql.grid_lo + part.xy * extent,
                          (f32(level) + part.z) * ql.level_dz);
        if (s + 1u < n) {
            sum = sum + ql_look(p, -ql_sector_direction(s), ql_sectors());
        } else {
            sum = sum + vec4<f32>(ql_near_beam(p) * ql_beam(p.z),
                                  exp(-ql_depth_beyond(p).x));
        }
    }
    ql_mean[gid.x] = sum / f32(ql.profile_points);
}
