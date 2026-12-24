// witness's march: the air's extinction and light, and a ray's way through
// clear air (lightmarch/params.wgsl's head, "The air").

// The air's scattering per channel at height z: the molecules' and the
// haze's extinction (the haze's scattering is its extinction times its
// albedo).
fn lm_molecules(z: f32) -> vec3<f32> {
    return lm.rayleigh * exp(-z / lm.rayleigh_height);
}

fn lm_haze(z: f32) -> f32 {
    return lm.haze * exp(-z / lm.haze_height);
}

// The air's optical depth per channel over s metres of a ray from height z0
// with vertical direction cosine mu (MC_FAR: all of it).
fn lm_air_tau(z0: f32, mu: f32, s: f32) -> vec3<f32> {
    return lm.rayleigh * mc_air_mass(z0, mu, lm.rayleigh_height, s)
         + vec3<f32>(lm.haze * mc_air_mass(z0, mu, lm.haze_height, s));
}

// The air's transmittance toward the sun from height z.
fn lm_air_sun(z: f32) -> vec3<f32> {
    if (lm.air_on == 0u) {
        return vec3<f32>(1.0);
    }
    return exp(-lm_air_tau(z, u.sun_dir.z, MC_FAR));
}

// The molecules' and the haze's densities at height z, over those at z = 0.
fn lm_air_density(z: f32) -> vec2<f32> {
    return exp(-z / vec2<f32>(lm.rayleigh_height, lm.haze_height));
}

// The air's extinction where its densities are those (@domain: never 0, since
// it is divided by).
fn lm_air_extinction(density: vec2<f32>) -> vec3<f32> {
    return max(lm.rayleigh * density.x + vec3<f32>(lm.haze * density.y),
               vec3<f32>(1e-30));
}

// The air at a point of the cloud: its extinction, and its optical depth
// toward the sun (lm_air_sun's).
struct LmAirHere {
    k: vec3<f32>,
    sun: vec3<f32>,
};

fn lm_air_here(z: f32) -> LmAirHere {
    let density = lm_air_density(z);
    var sun = vec3<f32>(MC_FAR);
    if (u.sun_dir.z > 0.0) {
        sun = (lm.rayleigh * (density.x * lm.rayleigh_height)
               + vec3<f32>(lm.haze * density.y * lm.haze_height))
            / u.sun_dir.z;
    }
    return LmAirHere(lm_air_extinction(density), sun);
}

// The bake's profile at height z, linear between the levels' middles.
fn lm_air_profile(z: f32) -> vec3<f32> {
    let n = i32(lm.levels);
    let f = max((z - u.surface_z) / lm.level_dz - 0.5, 0.0);
    let a = min(i32(floor(f)), n - 1);
    let b = min(a + 1, n - 1);
    return mix(lm_profile[a].rgb, lm_profile[b].rgb, f - floor(f));
}

// The sun's azimuth, as a horizontal vector (x if the sun is overhead).
fn lm_sun_azimuth() -> vec2<f32> {
    let s = u.sun_dir.xy;
    if (dot(s, s) < 1e-12) {
        return vec2<f32>(1.0, 0.0);
    }
    return s;
}

// The azimuth J is tabled by for a camera ray along dir: that of the
// direction the scattered light travels (-dir) from the sun's, 0 to pi.
fn lm_air_azimuth(dir: vec3<f32>) -> f32 {
    let s = lm_sun_azimuth();
    if (dot(dir.xy, dir.xy) <= 1e-12) {
        return 0.0;
    }
    return atan2(abs(dir.x * s.y - dir.y * s.x), -dot(dir.xy, s));
}

// J at height z for a camera ray along dir (the scattered light travels
// along -dir): block 0 the molecules', 1 the haze's.
fn lm_air_scattered(z: f32, dir: vec3<f32>, block: u32) -> vec3<f32> {
    let a = lm_air_azimuth(dir);
    let n = f32(lm.levels);
    let zf = clamp((z - u.surface_z) / lm.level_dz - 0.5, 0.0, n - 1.0);
    let nodes = vec2<f32>(textureDimensions(lm_air_tex, 0).xy);
    let at = vec2<f32>(a / MC_PI, 0.5 - 0.5 * dir.z) * (nodes - 1.0) + 0.5;
    let uvw = vec3<f32>(at / nodes, (zf + 0.5 + f32(block) * n) / (2.0 * n));
    return textureSampleLevel(lm_air_tex, lm_air_samp, uvw, 0.0).rgb;
}

// What J is scaled by at p in clear air (the head of the file): the air's
// grid's flux over the profile's at p's height (`level`: lm_air_profile's),
// per channel, going to 1 over the grid's top level.
fn lm_air_grid_ratio(p: vec3<f32>, level: vec3<f32>) -> vec3<f32> {
    let z = p.z - u.surface_z;
    if (lm.grid_on == 0u || z >= lm.grid_top) {
        return vec3<f32>(1.0);
    }
    let uvw = vec3<f32>((p.xy - lm.grid_lo) / lm.grid_extent, z / lm.grid_top);
    let grid = textureSampleLevel(lm_air_grid, lm_air_grid_samp, uvw, 0.0).rgb;
    let ratio = select(vec3<f32>(1.0), grid / max(level, vec3<f32>(1e-30)),
                       level > vec3<f32>(1e-30));
    return mix(vec3<f32>(1.0), ratio,
               clamp((lm.grid_top - z) / lm.level_dz, 0.0, 1.0));
}

// What J is scaled by at a point of a cell with cloud (the head of the
// file): the cells' flux there (lm_flux_at's) over the profile's at its
// height (lm_air_profile's), per channel.
fn lm_air_ratio(flux: vec3<f32>, level: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(1.0), flux / max(level, vec3<f32>(1e-30)),
                  level > vec3<f32>(1e-30));
}

// Where J is read in azimuth and vertical cosine for a ray along dir
// (lm_air_scattered's first two texture coordinates): the same all along it.
fn lm_air_uv(dir: vec3<f32>) -> vec2<f32> {
    let nodes = vec2<f32>(textureDimensions(lm_air_tex, 0).xy);
    let at = vec2<f32>(lm_air_azimuth(dir) / MC_PI, 0.5 - 0.5 * dir.z)
           * (nodes - 1.0) + 0.5;
    return at / nodes;
}

// The air's light per unit length at height z toward the camera, along a
// camera ray along dir (`uv`: lm_air_uv's), where the molecules' and the haze's
// densities over those at z = 0 are `density`: its first scattering of the
// beam `beam` (already through the air above) and the rest, J times `ratio`.
fn lm_air_light(z: f32, density: vec2<f32>, dir: vec3<f32>, uv: vec2<f32>,
                beam: vec3<f32>, ratio: vec3<f32>) -> vec3<f32> {
    let m = lm.rayleigh * density.x;
    let h = lm.haze * density.y * lm.haze_albedo;
    // J (lm_air_scattered's blocks 0 and 1).
    let n = f32(lm.levels);
    let zf = clamp((z - u.surface_z) / lm.level_dz - 0.5, 0.0, n - 1.0);
    let w = (zf + 0.5) / (2.0 * n);
    let j_m = textureSampleLevel(lm_air_tex, lm_air_samp,
                                 vec3<f32>(uv, w), 0.0).rgb;
    let j_h = textureSampleLevel(lm_air_tex, lm_air_samp,
                                 vec3<f32>(uv, w + 0.5), 0.0).rgb;
    let mu = 1.0 - mc_one_minus_dot(dir, u.sun_dir);
    let first = (m * mc_rayleigh(mu) + h * mc_hg(mu, lm.haze_g)) * beam;
    let rest = (m * j_m + h * j_h) * ratio;
    return lm.first_gain * first + lm.even_gain * rest;
}

// The air's cells. A ray's way through the air is cut into cells of at most
// lm.air_dtau in the densest channel's optical depth and lm.air_dz in height,
// wherever the cloud is, and the air's light per unit of its extinction,
// which changes slowly but for the cloud's shadows, is read once a cell: at a
// point drawn in proportion to the light a point sends to the camera for a
// given one of those, the air's extinction there times the transmittance up
// to it. The cell gathers that weight as the ray goes (`weight`, the integral
// of the one times the other), over empty cells and through cloud alike, and
// is closed at its end. So a cell's mean over the draws is its integral,
// however long it is; its length sets only the noise.
struct LmAirCell {
    // Where along the ray it ends, and the point drawn so far.
    end: f32,
    at: f32,
    weight: vec3<f32>,
    // The state of the draws that choose between the point held and one of the
    // stretch just gathered (lm_air_gather), and the place in a stretch, moved
    // on by the golden ratio each cell.
    draw: u32,
    place: f32,
};

// The next cell of a ray at height z, from `t` on, where the ray carries
// `carried` (its scaled transmittance). The less light it carries the longer
// the cell, by the root of it (as the steps in cloud, lm_ray): what is seen
// through cloud or haze, or off the sea, counts for little and takes few. And
// the brighter the beam makes the air the shorter the cell, down to
// LM_AIR_PART of its length or LM_AIR_FINEST: `forward` is how many times the
// light the haze sends along the ray that it would send evenly, and a cloud's
// shadow is noise by as much (benchmarking/2026-12-23-low-sun/results.md). Over
// the top of the profile a rising ray's cell is all of the air that is left.
fn lm_air_open(z: f32, mu: f32, t: f32, carried: vec3<f32>, forward: f32,
               cell: ptr<function, LmAirCell>) {
    let haze = lm_haze(z);
    let k = lm_molecules(z) + vec3<f32>(haze);
    let most = max(max(k.x, k.y), k.z);
    let longest = vec2<f32>(lm.air_dtau, lm.air_dz);
    // @domain: 1 at least, over 0
    let bright = max(mix(1.0, forward, haze / max(k.y, 1e-30)), 1.0);
    let cells = max(longest / bright,
                    min(longest, max(LM_AIR_PART * longest, LM_AIR_FINEST)));
    // @domain: held at LM_AIR_LEAST, over 0
    let counts = sqrt(max(max(max(carried.x, carried.y), carried.z),
                          LM_AIR_LEAST));
    var length = min(cells.x / max(most, 1e-12),
                     cells.y / max(abs(mu), 1e-6)) / counts;
    if (mu >= 0.0) {
        // (Within a metre of the top is over it: a step that short may be
        // lost in t's rounding.)
        let below = u.surface_z + lm.level_dz * f32(lm.levels) - 1.0 - z;
        length = select(min(length, (below + 1.0) / max(mu, 1e-30)), MC_FAR,
                        below <= 0.0);
    }
    (*cell).end = t + length;
    (*cell).weight = vec3<f32>(0.0);
    (*cell).at = t;
    (*cell).place = fract((*cell).place + 0.61803399);
}

// The next of the cell's draws in [0, 1): a step of a 32-bit linear
// congruential generator (Numerical Recipes'), its high bits, begun by the
// march's own draw.
fn lm_air_draw(cell: ptr<function, LmAirCell>) -> f32 {
    (*cell).draw = (*cell).draw * 1664525u + 1013904223u;
    return f32((*cell).draw >> 8u) * 5.9604645e-8;
}

// `weight` more gathered over a stretch whose point is `at`: the point held
// is given up for it with the chance that keeps every point's in proportion
// to its weight. (One uniform draw stretched again after each choice is as
// good on paper and has no bits left after some 16 choices: it then follows
// the rounding, which is not the same in the two hosts' compilers.)
fn lm_air_gather(weight: vec3<f32>, at: f32, cell: ptr<function, LmAirCell>) {
    (*cell).weight = (*cell).weight + weight;
    if (lm_air_draw(cell) * (*cell).weight.y < weight.y) {
        (*cell).at = at;
    }
}

// The cell's light added. `box` is the ray's stretch inside the field's box,
// where the beam is the march's; outside it is the exact beam.
fn lm_air_close(origin: vec3<f32>, dir: vec3<f32>, box: vec2<f32>,
                uv: vec2<f32>, cell: ptr<function, LmAirCell>,
                carry: ptr<function, LmCarry>) {
    if ((*cell).weight.y <= 0.0) {
        return;
    }
    let p = origin + dir * (*cell).at;
    let in_box = (*cell).at >= box.x && (*cell).at < box.y;
    let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);
    let level = lm_air_profile(p.z);
    var ratio: vec3<f32>;
    if (in_box && lm_cell_at(wrap_to_domain(p)).hops == 0u) {
        ratio = lm_air_ratio(lm_flux_at(p), level);
    } else {
        ratio = lm_air_grid_ratio(p, level);
    }
    let density = lm_air_density(p.z);
    let light = lm_air_light(p.z, density, dir, uv, beam, ratio)
              / lm_air_extinction(density);
    (*carry).radiance = (*carry).radiance + (*cell).weight * light;
    (*cell).weight = vec3<f32>(0.0);
}

// The clear air over [ta, tb] along the ray, within the open cell: gathered,
// and the transmittance dimmed by its optical depth. Returns tb.
fn lm_air_stretch(origin: vec3<f32>, dir: vec3<f32>, ta: f32, tb: f32,
                  cell: ptr<function, LmAirCell>,
                  carry: ptr<function, LmCarry>) -> f32 {
    let z = origin.z + dir.z * ta;
    let h = tb - ta;
    let tau = lm_air_tau(z, dir.z, h);
    let through = exp(-tau);
    // Where along the stretch: the weight falls (or, down a clear ray, rises)
    // along it by the transmittance and by the densities, taken as one
    // exponential of `fall` over the stretch.
    let u01 = (*cell).place;
    let k = lm_air_density(z) * vec2<f32>(lm.rayleigh.y, lm.haze);
    let fall = tau.y + h * dir.z
        * dot(k, 1.0 / vec2<f32>(lm.rayleigh_height, lm.haze_height))
        / max(k.x + k.y, 1e-30);
    var s = u01 * h;
    if (abs(fall) > 0.02) {
        // @domain: 1 - u01 (1 - exp(-fall)) is between 1 and exp(-fall)
        s = clamp(-log(max(1.0 - u01 * (1.0 - exp(-fall)), 1e-30))
                  / fall, 0.0, 1.0) * h;
    }
    if (abs(h * dir.z) > LM_AIR_TALL) {
        // Over more height the haze goes and the molecules stay, and it is
        // not one exponential: the point is where the optical depth is the
        // draw's share of what the stretch takes, by Newton's rule from there.
        let sought = -log(max(1.0 - u01 * lm_spent(tau).y, 1e-30));
        for (var n = 0u; n < 2u; n = n + 1u) {
            let at = max(lm_air_extinction(lm_air_density(z + dir.z * s)).y,
                         1e-30);
            s = clamp(s - (lm_air_tau(z, dir.z, s).y - sought) / at, 0.0, h);
        }
    }
    lm_air_gather((*carry).scaled * lm_spent(tau), ta + s, cell);
    (*carry).scaled = (*carry).scaled * through;
    return tb;
}

// What a ray rising through the grid's top meets from there on (the head
// of the file), from lm_up_fill's table in lm_sky: the air's light added
// through the ray's transmittance, as the march adds it, and that dimmed by
// the air's optical depth to space.
fn lm_up_light(dir: vec3<f32>, carry: ptr<function, LmCarry>) {
    let dims = vec2<f32>(textureDimensions(lm_sky, 0));
    let v = (sqrt(clamp(dir.z, 0.0, 1.0)) * (dims.y - 1.0) + 0.5) / dims.y;
    let nodes = f32(textureDimensions(lm_air_tex, 0).x);
    let column = 3.5 + lm_air_azimuth(dir) / MC_PI * (nodes - 1.0);
    let through = textureSampleLevel(lm_sky, lm_sky_samp,
                                     vec2<f32>(0.5 / dims.x, v), 0.0).rgb;
    let molecules = textureSampleLevel(lm_sky, lm_sky_samp,
                                       vec2<f32>(1.5 / dims.x, v), 0.0).rgb;
    let haze = textureSampleLevel(lm_sky, lm_sky_samp,
                                  vec2<f32>(2.5 / dims.x, v), 0.0).rgb;
    let rest = textureSampleLevel(lm_sky, lm_sky_samp,
                                  vec2<f32>(column / dims.x, v), 0.0).rgb;
    let mu = 1.0 - mc_one_minus_dot(dir, u.sun_dir);
    let first = (molecules * mc_rayleigh(mu) + haze * mc_hg(mu, lm.haze_g))
              * lm.sun_irradiance;
    (*carry).radiance = (*carry).radiance + (*carry).scaled
        * (lm.first_gain * first + lm.even_gain * rest);
    (*carry).scaled = (*carry).scaled * through;
}
