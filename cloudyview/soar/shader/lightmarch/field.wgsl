// witness's march: reading the field and the cells' light, and how long a
// step is. (lightmarch/params.wgsl's head says what the march is.)

fn lm_sky_radiance(d: vec3<f32>) -> vec3<f32> {
    if (d.z <= 0.0) {
        return vec3<f32>(0.0);
    }
    let dims = vec2<f32>(textureDimensions(lm_sky, 0));
    let elevation = asin(clamp(d.z, 0.0, 1.0));
    let row = elevation / (0.5 * MC_PI) * (dims.y - 1.0);
    let uv = vec2<f32>(atan2(d.x, d.y) / MC_TWO_PI, (row + 0.5) / dims.y);
    return textureSampleLevel(lm_sky, lm_sky_samp, uv, 0.0).rgb;
}

// The stretch of a ray inside the field's box, as pathtrace.wgsl's pt_span
// takes it: tiled, the slab between the field's floor and top, out to
// PERIODIC_MAX_RANGE_M past where the ray enters it. A ray just off level
// enters it thousands of km out, where a float32 t can be too coarse for a
// step to move it; lm_ray stops there.
fn lm_span(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let inv = safe_inv_dir(dir);
    if (PERIODIC_DOMAIN) {
        let a = (u.bmin.z - origin.z) * inv.z;
        let b = (u.bmax.z - origin.z) * inv.z;
        let near = min(a, b);
        return vec2<f32>(near, min(max(a, b),
                                   max(near, 0.0) + PERIODIC_MAX_RANGE_M));
    }
    return ray_box(origin, inv);
}

// The bake's flux at p (in the sun's units), trilinear between cell centres.
fn lm_flux_at(p: vec3<f32>) -> vec3<f32> {
    let q = wrap_to_domain(p);
    var g = (q - u.bmin) / lm_cells_extent();
    if (UNEVEN_LEVELS) {
        g.z = (level_coord_z(q.z).x + 0.5)
            / f32(lm.cell_dims.z * lm.cell_voxels);
    }
    let uvw = vec3<f32>(g.z, g.y, g.x);
    return textureSampleLevel(lm_flux, lm_flux_samp, uvw, 0.0).rgb
         * lm.flux_scale;
}

// The extent the flux grid's cells cover (the last cell may overhang the
// box).
fn lm_cells_extent() -> vec3<f32> {
    return vec3<f32>(lm.cell_dims) * lm.cell_size;
}

// The cell that p (inside the box, wrapped when tiled) is in, and its hops
// (bricks.wgsl's head): 0 where it has cloud.
struct LmCell {
    at: vec3<i32>,
    hops: u32,
};

fn lm_cell_at(q: vec3<f32>) -> LmCell {
    var at = vec3<i32>(floor((q - u.bmin) / lm.cell_size));
    if (UNEVEN_LEVELS) {
        at.z = level_cell_z(q.z, lm.cell_voxels);
    }
    let c = clamp(at, vec3<i32>(0), vec3<i32>(lm.cell_dims) - vec3<i32>(1));
    return LmCell(c, textureLoad(lm_hops, c.zyx, 0).r);
}

// The box a hop code over 0 stands for, in cells along each axis (bricks.wgsl's
// head): 2^k high, and 1, 2 or 4 times as wide.
fn lm_hop_box(code: u32) -> vec3<i32> {
    let k = ((code - 1u) * 11u) >> 5u;             // (code - 1) / 3
    let high = 1i << k;
    let wide = high << (code - 1u - 3u * k);
    return vec3<i32>(wide, wide, high);
}

// How far along d from p (inside the box, wrapped when tiled) the ray stays
// in empty cells: past the box of them with p's cell at its corner, on the
// side d goes to; or 0 when p's cell has cloud.
fn lm_empty_run(p: vec3<f32>, d: vec3<f32>) -> f32 {
    let q = wrap_to_domain(p);
    let cell = lm_cell_at(q);
    if (cell.hops == 0u) {
        return 0.0;
    }
    let up = d > vec3<f32>(0.0);
    let octant = dot(select(vec3<u32>(0u), vec3<u32>(4u, 8u, 16u), up),
                     vec3<u32>(1u));
    let box = lm_hop_box((cell.hops >> octant) & 15u);
    // Its far faces. (Named first: wgpu's Metal translation cannot add to it
    // as a packed member of the struct.)
    let at = cell.at;
    let face = at + select(vec3<i32>(1) - box, box, up);
    var ahead = u.bmin + vec3<f32>(face) * lm.cell_size;
    if (UNEVEN_LEVELS) {
        ahead.z = level_cell_face_z(face.z, lm.cell_voxels);
    }
    let held = clamp(ahead, u.bmin, u.bmax);
    ahead.z = held.z;
    if (!PERIODIC_DOMAIN) {
        ahead = held;
    }
    var to_face = max((ahead - q) * safe_inv_dir(d), vec3<f32>(0.0));
    to_face = select(to_face, vec3<f32>(MC_FAR), abs(d) <= vec3<f32>(1e-9));
    return min(min(to_face.x, to_face.y), to_face.z);
}

// lm_empty_run from where the ray is at t on, and from its end again, up to
// LM_HOPS boxes or the field's end at t1: a box is one read, where a turn of
// the march's loop is many times that.
fn lm_empty_ahead(origin: vec3<f32>, d: vec3<f32>, t: f32, t1: f32) -> f32 {
    // Just past a box's face, to be in the cell beyond it. (No cell is
    // passed over by it: it counts only when that cell is empty.)
    let past = 1e-3 * lm.cell_size.x;
    var run = 0.0;
    for (var n = 0u; n < LM_HOPS; n = n + 1u) {
        let over = select(past, 0.0, n == 0u);
        let more = lm_empty_run(origin + d * (t + run + over), d);
        if (more <= 0.0) {
            break;
        }
        run = run + over + more;
        if (t + run >= t1) {
            break;
        }
    }
    return run;
}

// The extinction at p, `away` from the camera along the light's way to it: the
// field's, or far off its mean over about as wide a cube as lm.far_share
// allows there, from the coarse copy whose texels are no wider.
fn lm_sigma_from(p: vec3<f32>, away: f32) -> f32 {
    let wide = away * lm.far_share;
    if (wide < 1.0) {
        return sample_sigma(p);
    }
    let q = wrap_to_domain(p);
    let at = (q - u.bmin) / (u.bmax - u.bmin);
    let uvw = vec3<f32>((level_coord_z(q.z).x + 0.5) / lm.far_levels, at.y, at.x);
    // @domain: wide >= 1 (returned above)
    let copy = min(floor(log2(wide)), f32(textureNumLevels(lm_far) - 1u));
    if (PERIODIC_DOMAIN) {
        return textureSampleLevel(lm_far, vol_wrap_samp, uvw, copy).r;
    }
    return textureSampleLevel(lm_far, vol_samp, uvw, copy).r;
}

// The march's step at p, seen from near by: lm.step for a camera ray,
// lm.on_step for the ray on from the sea; shorter where the field is finer
// (volume.wgsl level_step_share). The march's step is this and no shorter
// than lm.lod_tan times how far its start is from the camera along the
// light's way to it: a far step is long. Every step still reads the field
// where it stands, so a far cloud is where the field has it, sampled more
// sparsely along the ray: noisier from ray to ray, and a stretch of cloud
// shorter than a step is met by its share of the rays, not by all of them.
fn lm_step_near(p: vec3<f32>, camera: bool) -> f32 {
    return select(lm.on_step, lm.step, camera) * level_step_share(p);
}

// Where a hop over empty cells ends, with lm.lod_tan: the start of the
// first step whose sample is past them, counted along the steps a march
// without the hop takes from `a` (at `far` from the camera, its step
// without lm.lod_tan `near`): each max(near, lm.lod_tan times its start's
// distance), sampled `jitter` of the way along; `run` is the empty cells'
// length from the sample of the step at `a`. So where the steps fall along
// a ray does not depend on the jitter, which is what leaves the optical
// depth a ray counts unbiased: a hop of whole steps of the length at its
// start would put the steps beyond it elsewhere for one jitter than for
// another, and count a thin cloud after a long clear stretch some percent
// too deep (benchmarking/2026-12-18-witness-perf). `near` is held over the
// hop, as the hop without lm.lod_tan holds its step.
fn lm_hop_end(a: f32, far: f32, near: f32, jitter: f32, run: f32) -> f32 {
    let tan_lod = lm.lod_tan;
    // The end of the empty cells, as a distance from the camera.
    let past = far + jitter * max(near, far * tan_lod) + run;
    var f = far;
    var least = 1.0;
    if (f * tan_lod < near) {
        // Steps of `near` up to the distance where the angle's is longer.
        let n = max(1.0, ceil(run / near));
        let m = max(1.0, ceil((near / tan_lod - f) / near));
        if (n <= m) {
            return a + n * near;
        }
        f = f + m * near;
        least = 0.0;
    }
    // From here each step starts 1 + tan_lod times as far out as the last,
    // and its sample is 1 + jitter tan_lod times its start. Short of a
    // whole number by rounding, the hop ends a step early and the march
    // hops once more.
    // @domain: tan_lod > 0 (the march calls this only with lm.lod_tan > 0)
    let grow = log(1.0 + tan_lod);
    // @domain: past > 0 (run > 0) and f >= near / tan_lod > 0
    let ahead = log(past / (f * (1.0 + jitter * tan_lod)));
    let steps = max(least, ceil(ahead / grow - 1e-3));
    return a + (f * exp(steps * grow) - far);
}

// 1 - exp(-x) per channel, without cancellation for small x.
fn lm_spent(x: vec3<f32>) -> vec3<f32> {
    return select(1.0 - exp(-x), x * (1.0 - x * (0.5 - x / 6.0)),
                  x < vec3<f32>(1e-2));
}

// (1 - exp(-k dt)) / k, per channel, the same way.
fn lm_held(k: vec3<f32>, dt: f32) -> vec3<f32> {
    let x = k * dt;
    return select((1.0 - exp(-x)) / max(k, vec3<f32>(1e-30)),
                  dt * (1.0 - x * (0.5 - x / 6.0)), x < vec3<f32>(1e-2));
}

// The kinds' albedos, a column each.
fn lm_albedos() -> mat3x3<f32> {
    return mat3x3<f32>(lm.liquid_albedo, lm.ice_albedo, lm.rain_albedo);
}

// c = 1 - omega f per channel, for a point with these shares of the kinds.
fn lm_thin(kinds: vec3<f32>) -> vec3<f32> {
    return 1.0 - lm_albedos() * kinds * lm.peak_share;
}

// The kinds' shares at p.
fn lm_kinds(p: vec3<f32>) -> vec3<f32> {
    if (lm.mixed == 0u) {
        return ALL_DROPLETS;
    }
    return kinds_at(p);
}

// How far back along a step that ended with `left`, under extinction `k`,
// the largest channel was still `share`: each channel was there
// log(share / left) / k before the step's end, and the largest is the last
// to fall. 0 where a channel is still at `share` or over; MC_FAR where the
// ray never carried anything (`share` 0), or has nothing left in any
// channel: the caller's step is shorter.
fn lm_past(left: vec3<f32>, k: vec3<f32>, share: f32) -> f32 {
    let most = max(max(left.x, left.y), left.z);
    if (share <= 0.0 || most <= 0.0) {
        return MC_FAR;
    }
    // @domain: share > 0 (returned above) over a channel held at 1e-37 or more
    let back = log(vec3<f32>(share) / max(left, vec3<f32>(1e-37))) / k;
    return max(min(min(back.x, back.y), back.z), 0.0);
}
