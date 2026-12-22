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

// J for a ray (the molecules' and the haze's) and the bake's profile, at
// the middles of two levels one above the other: `at` is the lower
// (-1: none read yet). Between two middles all three are linear in height
// (lm_air_scattered's texture, lm_air_profile), so a ray reads them when it
// comes between two and no more while it stays there: a level is some
// hundred steps of the march tall.
struct LmAirLevels {
    at: i32,
    molecules_lo: vec3<f32>,
    molecules_hi: vec3<f32>,
    haze_lo: vec3<f32>,
    haze_hi: vec3<f32>,
    profile_lo: vec3<f32>,
    profile_hi: vec3<f32>,
};

// J for the ray (lm_air_scattered's blocks 0 and 1) and the profile
// (lm_air_profile) at one height.
struct LmAirAt {
    molecules: vec3<f32>,
    haze: vec3<f32>,
    profile: vec3<f32>,
};

fn lm_air_at(z: f32, ray: LmRayAir, held: ptr<function, LmAirLevels>) -> LmAirAt {
    let n = i32(lm.levels);
    let zf = clamp((z - u.surface_z) / lm.level_dz - 0.5, 0.0, f32(n - 1));
    let lo = i32(floor(zf));
    if (lo != (*held).at) {
        let hi = min(lo + 1, n - 1);
        // lm_air_tex's levels: the molecules' n, then the haze's.
        let w_lo = (f32(lo) + 0.5) / f32(2 * n);
        let w_hi = (f32(hi) + 0.5) / f32(2 * n);
        (*held).at = lo;
        (*held).molecules_lo = textureSampleLevel(
            lm_air_tex, lm_air_samp, vec3<f32>(ray.uv, w_lo), 0.0).rgb;
        (*held).molecules_hi = textureSampleLevel(
            lm_air_tex, lm_air_samp, vec3<f32>(ray.uv, w_hi), 0.0).rgb;
        (*held).haze_lo = textureSampleLevel(
            lm_air_tex, lm_air_samp, vec3<f32>(ray.uv, w_lo + 0.5), 0.0).rgb;
        (*held).haze_hi = textureSampleLevel(
            lm_air_tex, lm_air_samp, vec3<f32>(ray.uv, w_hi + 0.5), 0.0).rgb;
        (*held).profile_lo = lm_profile[lo].rgb;
        (*held).profile_hi = lm_profile[hi].rgb;
    }
    let w = zf - f32(lo);
    return LmAirAt(mix((*held).molecules_lo, (*held).molecules_hi, w),
                   mix((*held).haze_lo, (*held).haze_hi, w),
                   mix((*held).profile_lo, (*held).profile_hi, w));
}

// The air's light per unit length at height z toward the camera, along a
// camera ray (`ray`: lm_ray_air's, `at`: lm_air_at's at z): its first
// scattering of the beam `beam` (already through the air above) and the
// rest, J times `ratio` (lm_air_ratio).
fn lm_air_light(z: f32, ray: LmRayAir, at: LmAirAt, beam: vec3<f32>,
                ratio: vec3<f32>) -> vec3<f32> {
    let m = lm_molecules(z);
    let h = lm_haze(z) * lm.haze_albedo;
    let first = (m * ray.rayleigh + h * ray.haze) * beam;
    let rest = (m * at.molecules + h * at.haze) * ratio;
    return lm.first_gain * first + lm.even_gain * rest;
}

// Clear air over [ta, tb] along the ray: its light added through the scaled
// transmittance (as a sky behind the cloud is seen), and every transmittance
// dimmed by its optical depth. Steps of at most lm.air_dtau in the densest
// channel's optical depth and lm.air_dz in height, each read at a point
// `jitter` of the way along it. In the box (empty cells) the beam's
// optical depth is lm_tau_sun's; above the profile's top the rest of the
// air is taken in closed form. Returns false when the ray is spent (below
// lm.cutoff) or out of the air.
fn lm_air_segment(origin: vec3<f32>, dir: vec3<f32>, ta: f32, tb: f32,
                  jitter: f32, in_box: bool, ray: LmRayAir,
                  levels: ptr<function, LmAirLevels>,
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
            let tau_rest = lm_air_tau(z, dir.z, MC_FAR);
            let k = lm_molecules(z) + vec3<f32>(lm_haze(z));
            let light = lm_air_light(z, ray, lm_air_at(z, ray, levels),
                                     lm.sun_irradiance * lm_air_sun(z),
                                     vec3<f32>(1.0));
            (*carry).radiance = (*carry).radiance + (*carry).scaled
                * light / max(k, vec3<f32>(1e-30)) * (1.0 - exp(-tau_rest));
            let rest = exp(-tau_rest);
            (*carry).scaled = (*carry).scaled * rest;
            (*carry).thinned = (*carry).thinned * rest;
            (*carry).exact = (*carry).exact * rest;
            return false;
        }
        let k = lm_molecules(z) + vec3<f32>(lm_haze(z));
        let most = max(max(k.x, k.y), k.z);
        let h = min(min(lm.air_dtau / max(most, 1e-12),
                        lm.air_dz / max(abs(dir.z), 1e-6)), tb - t);
        let tm = t + jitter * h;
        let p = origin + dir * tm;
        let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);
        let at = lm_air_at(p.z, ray, levels);
        let light = lm_air_light(p.z, ray, at, beam,
                                 lm_air_grid_ratio(p, at.profile));
        let tau = lm_air_tau(z, dir.z, h);
        // (1 - exp(-tau)) / (tau / h): the step's emission, attenuated over it.
        let held = lm_held(tau / h, h);
        (*carry).radiance = (*carry).radiance + (*carry).scaled * held * light;
        let through = exp(-tau);
        (*carry).scaled = (*carry).scaled * through;
        (*carry).thinned = (*carry).thinned * through;
        (*carry).exact = (*carry).exact * through;
        t = t + h;
        let left = max((*carry).scaled, (*carry).exact);
        // The facets' share does not count: the way on goes as far as
        // one of full weight would. Counted, the sea was 0.02 % darker
        // (2026-12-20).
        if (max(max(left.x, left.y), left.z) < lm.cutoff * (*carry).share) {
            return false;
        }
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
