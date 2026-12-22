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

// What the air's light needs that is the same all along a ray: where J is
// read in azimuth and vertical cosine (lm_air_scattered's first two texture
// coordinates), and the molecules' and the haze's phase functions at the
// ray's angle from the sun.
struct LmRayAir {
    uv: vec2<f32>,
    rayleigh: f32,
    haze: f32,
};

fn lm_ray_air(dir: vec3<f32>) -> LmRayAir {
    let nodes = vec2<f32>(textureDimensions(lm_air_tex, 0).xy);
    let at = vec2<f32>(lm_air_azimuth(dir) / MC_PI, 0.5 - 0.5 * dir.z)
           * (nodes - 1.0) + 0.5;
    let mu = 1.0 - mc_one_minus_dot(dir, u.sun_dir);
    return LmRayAir(at / nodes, mc_rayleigh(mu), mc_hg(mu, lm.haze_g));
}

// The air's light per unit length at height z toward the camera, along a
// camera ray (`ray`: lm_ray_air's), where the molecules' and the haze's
// densities over those at z = 0 are `density`: its first scattering of the
// beam `beam` (already through the air above) and the rest, J times `ratio`.
fn lm_air_light(z: f32, density: vec2<f32>, ray: LmRayAir, beam: vec3<f32>,
                ratio: vec3<f32>) -> vec3<f32> {
    let m = lm.rayleigh * density.x;
    let h = lm.haze * density.y * lm.haze_albedo;
    // J (lm_air_scattered's blocks 0 and 1).
    let n = f32(lm.levels);
    let zf = clamp((z - u.surface_z) / lm.level_dz - 0.5, 0.0, n - 1.0);
    let w = (zf + 0.5) / (2.0 * n);
    let j_m = textureSampleLevel(lm_air_tex, lm_air_samp,
                                 vec3<f32>(ray.uv, w), 0.0).rgb;
    let j_h = textureSampleLevel(lm_air_tex, lm_air_samp,
                                 vec3<f32>(ray.uv, w + 0.5), 0.0).rgb;
    let first = (m * ray.rayleigh + h * ray.haze) * beam;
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
    // The draw that is left for the next choice between the point held and
    // one of the stretch just gathered, and the place in a stretch, moved on
    // by the golden ratio each cell.
    pick: f32,
    place: f32,
};

// The next cell of a ray at height z, from `t` on.
fn lm_air_open(z: f32, mu: f32, t: f32, cell: ptr<function, LmAirCell>) {
    let k = lm_molecules(z) + vec3<f32>(lm_haze(z));
    let most = max(max(k.x, k.y), k.z);
    (*cell).end = t + min(lm.air_dtau / max(most, 1e-12),
                          lm.air_dz / max(abs(mu), 1e-6));
    (*cell).weight = vec3<f32>(0.0);
    (*cell).at = t;
    (*cell).place = fract((*cell).place + 0.61803399);
}

// `weight` more gathered over a stretch whose point is `at`: the point held
// is given up for it with the chance that keeps every point's in proportion
// to its weight. One draw serves a cell: what is left of it after a choice is
// uniform again.
fn lm_air_gather(weight: vec3<f32>, at: f32, cell: ptr<function, LmAirCell>) {
    (*cell).weight = (*cell).weight + weight;
    let p = weight.y / max((*cell).weight.y, 1e-37);
    if ((*cell).pick < p) {
        (*cell).at = at;
        (*cell).pick = (*cell).pick / p;
    } else {
        // @domain: pick >= p and pick < 1, so p < 1
        (*cell).pick = ((*cell).pick - p) / (1.0 - p);
    }
}

// The cell's light added. `box` is the ray's stretch inside the field's box,
// where the beam is the march's; outside it is the exact beam.
fn lm_air_close(origin: vec3<f32>, dir: vec3<f32>, box: vec2<f32>,
                ray: LmRayAir, cell: ptr<function, LmAirCell>,
                carry: ptr<function, LmCarry>) {
    if ((*cell).weight.y <= 0.0) {
        return;
    }
    let p = origin + dir * (*cell).at;
    let in_box = (*cell).at >= box.x && (*cell).at < box.y;
    let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);
    let level = lm_air_profile(p.z);
    var ratio: vec3<f32>;
    if (in_box && lm_cell_at(wrap_to_domain(p)).held > 0.0) {
        ratio = lm_air_ratio(lm_flux_at(p), level);
    } else {
        ratio = lm_air_grid_ratio(p, level);
    }
    let density = lm_air_density(p.z);
    let light = lm_air_light(p.z, density, ray, beam, ratio)
              / lm_air_extinction(density);
    (*carry).radiance = (*carry).radiance + (*cell).weight * light;
    (*cell).weight = vec3<f32>(0.0);
}

// Clear air over [ta, tb] along the ray: its light gathered (LmAirCell), and
// every transmittance dimmed by its optical depth. Above the profile's top
// the rest of the air is taken in closed form. Returns false when the ray is
// spent (below lm.cutoff) or out of the air.
fn lm_air_segment(origin: vec3<f32>, dir: vec3<f32>, ta: f32, tb: f32,
                  box: vec2<f32>, ray: LmRayAir,
                  cell: ptr<function, LmAirCell>,
                  carry: ptr<function, LmCarry>) -> bool {
    let top = u.surface_z + lm.level_dz * f32(lm.levels);
    var t = ta;
    for (var n = 0u; n <= LM_AIR_STEPS; n = n + 1u) {
        if (t >= tb) {
            return true;
        }
        if (n == LM_AIR_STEPS) {
            atomicAdd(&lm_capped[1], 1u);
            return false;
        }
        let z = origin.z + dir.z * t;
        if (z >= top && dir.z >= 0.0) {
            // The rest of the air, in closed form: its light per unit of
            // its extinction as at z, over its optical depth to space.
            lm_air_close(origin, dir, box, ray, cell, carry);
            let rest = exp(-lm_air_tau(z, dir.z, MC_FAR));
            let density = lm_air_density(z);
            let light = lm_air_light(z, density, ray,
                                     lm.sun_irradiance * lm_air_sun(z),
                                     vec3<f32>(1.0))
                      / lm_air_extinction(density);
            (*carry).radiance = (*carry).radiance
                              + (*carry).scaled * (1.0 - rest) * light;
            (*carry).scaled = (*carry).scaled * rest;
            (*carry).thinned = (*carry).thinned * rest;
            (*carry).exact = (*carry).exact * rest;
            return false;
        }
        if (t >= (*cell).end) {
            lm_air_close(origin, dir, box, ray, cell, carry);
            let left = (*carry).scaled;
            // The facets' share does not count: the way on goes as far as
            // one of full weight would. Counted, the sea was 0.02 % darker
            // (2026-12-20).
            if (max(max(left.x, left.y), left.z) < lm.cutoff * (*carry).share) {
                return false;
            }
            lm_air_open(z, dir.z, t, cell);
        }
        let to = min((*cell).end, tb);
        let h = to - t;
        let tau = lm_air_tau(z, dir.z, h);
        let through = exp(-tau);
        // Where along the stretch: the weight falls (or, down a clear ray,
        // rises) along it by the transmittance and by the densities, taken as
        // one exponential of `fall` over the stretch.
        var place = (*cell).place;
        let k = lm_air_density(z) * vec2<f32>(lm.rayleigh.y, lm.haze);
        let fall = tau.y + h * dir.z
            * dot(k, 1.0 / vec2<f32>(lm.rayleigh_height, lm.haze_height))
            / max(k.x + k.y, 1e-30);
        if (abs(fall) > 0.02) {
            // @domain: 1 - place (1 - exp(-fall)) is between 1 and exp(-fall)
            place = clamp(-log(max(1.0 - place * (1.0 - exp(-fall)), 1e-30))
                          / fall, 0.0, 1.0);
        }
        lm_air_gather((*carry).scaled * (1.0 - through), t + place * h, cell);
        (*carry).scaled = (*carry).scaled * through;
        (*carry).thinned = (*carry).thinned * through;
        (*carry).exact = (*carry).exact * through;
        t = to;
    }
    return true;
}

// What a ray rising through the grid's top meets from there on (the head
// of the file), from lm_up_fill's table in lm_sky: the air's light added
// through the scaled transmittance, as lm_air_segment adds it, and every
// transmittance dimmed by the air's optical depth to space.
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
    (*carry).thinned = (*carry).thinned * through;
    (*carry).exact = (*carry).exact * through;
}
