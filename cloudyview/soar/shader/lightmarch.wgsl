// witness's march: the radiance reaching the camera, from a light bake
// (lightbake.wgsl) that serves every view of its field under its sun.
//
// The forward peak. Half of what a droplet or a crystal scatters (the share
// f, scattering.PEAK_SHARE) goes into a peak a degree or a few wide. Light
// scattered only through the peak is still, to within that width, the sun's
// beam, so it is counted as beam: the beam at a point is
//     D = E exp(-c tau_sun),   c = 1 - omega f
// per channel, tau_sun the optical depth toward the sun: marched for
// lm.near_m, then read from lm_tau's grid beyond (lm_tau_sun), or marched
// all the way with lm.direct_tau. The bake's flux holds
// everything that has scattered at least once, so the part of D that has
// scattered, E (exp(-c tau) - exp(-tau)), is taken out of it, averaged over
// each cell as the bake averages (lm_even).
//
// Along each camera ray through the cloud, every point then gives off:
//
//   - the first scattering of the beam D toward the camera by the whole
//     phase function, forward peak included, so that coronas, glories and
//     bows appear:
//         sigma omega p_disc(Theta) D,
//     Theta the angle between the ray and the sun, p_disc the phase function
//     averaged over the sun's disc (the host's tables). Away from the peak
//     p is (1 - f) times the peak-free rest, which is what November's march
//     scattered (benchmarking/2026-11-28-full-monte-carlo/march_fit.wgsl);
//   - everything else, the flux less the beam's part, spread evenly over
//     4 pi, of which only the share that is not forward-scattered counts:
//         sigma omega (1 - g) phi / (4 pi).
//
// What each leaves out goes on toward the camera as if not scattered. The
// first scattering is seen through the cloud thinned as the beam is, by c
// (a scattering through the peak counts as none); the even part, and the sky
// behind the cloud, through the similarity-scaled cloud, sigma (1 - omega g)
// per channel (Joseph, Wiscombe and Weinman's delta scaling, as in
// November's march). The sun's disc is seen through the exact transmittance.
// lm.through and lm.beam_thinned choose otherwise, for measuring.
//
// Each step's emission is integrated over the step with the step's own
// attenuation, (1 - exp(-k dt)) / k, so that a step through thick cloud
// gives off what a slab of that depth would and not more.
//
// Output: linear radiance per pixel, in the units of the sun's irradiance
// per steradian, the mean of lm.sub x lm.sub rays through the pixel; and the
// mean optical depth of the cloud along those rays, for masks.
//
// shader.assemble_transport("lightmarch.wgsl") joins this file after the
// ocean's module and transport.wgsl. Group 0 binds the field, the ice and,
// at binding 7 (light_tau), lm_tau's grid of the optical depth toward the
// sun.

struct LmParams {
    // The image, the first row of this dispatch (lm_tau: the first field-x
    // plane), and the rays per pixel side.
    image_size: vec2<u32>,
    row_base: u32,
    sub: u32,
    // The flux grid's cells per axis (the bake's), and the seed.
    cell_dims: vec3<u32>,
    seed: u32,
    // A cell's size (m), and the march's step (m).
    cell_size: vec3<f32>,
    step: f32,
    // The sun's irradiance per channel on a plane facing it, and the unit
    // of the flux texture (it holds flux / flux_scale).
    sun_irradiance: vec3<f32>,
    flux_scale: f32,
    // The albedos per channel; whether the field has ice.
    liquid_albedo: vec3<f32>,
    has_ice: u32,
    ice_albedo: vec3<f32>,
    // What the first scattering is seen through: 0 the cloud thinned by c,
    // 1 the similarity-scaled cloud, 2 the exact transmittance.
    through: u32,
    // The phase functions' asymmetry g per channel; whether to draw the
    // sun's disc.
    liquid_g: vec3<f32>,
    sun_disc: u32,
    ice_g: vec3<f32>,
    // Whether the sky is behind the cloud (else black).
    sky_on: u32,
    // One minus the cosine of the sun's angular radius. The transmittance
    // below which a ray stops. Factors on the even and the first terms (1
    // and 1; 0 turns one off). 1: march toward the sun from each point
    // instead of reading the bake's grid.
    sun_one_minus_cos: f32,
    cutoff: f32,
    even_gain: f32,
    first_gain: f32,
    direct_tau: u32,
    // 1: the beam is thinned by c (the head of the file); 0: the exact
    // beam, and the flux as baked. The peak's share f. The light_tau texels
    // per cell side (lm_even).
    beam_thinned: u32,
    peak_share: f32,
    tau_per_cell: u32,
    // How far toward the sun (m) the optical depth is marched before the
    // grid is read (lm_tau_sun). Three spares.
    near_m: f32,
    spare0: u32,
    spare1: u32,
    spare2: u32,
};

@group(2) @binding(0) var<uniform> lm: LmParams;
// The bake's flux (sun and sky together, over lm.flux_scale) per cell, laid
// out as the field's texture is ((cz, cy, cx), texel k of an axis at the
// centre of cell k), and its sampler (repeat in x and y when tiled).
@group(2) @binding(1) var lm_flux: texture_3d<f32>;
@group(2) @binding(2) var lm_flux_samp: sampler;
// The phase functions averaged over the sun's disc (transport.wgsl's
// layout): 0 the droplets', 1 the ice's.
@group(2) @binding(3) var<storage, read> mc_phase: array<vec4<f32>>;
// The bake's majorant grid: a cell's majorant, or minus its empty reach.
@group(2) @binding(4) var<storage, read> lm_majorant: array<f32>;
// The sky's radiance over the upper hemisphere, and its sampler.
@group(2) @binding(5) var lm_sky: texture_2d<f32>;
@group(2) @binding(6) var lm_sky_samp: sampler;
// One vec4 per pixel: radiance, and the rays' mean optical depth.
@group(2) @binding(7) var<storage, read_write> lm_out: array<vec4<f32>>;
// lm_even's output: the flux the even term reads, laid out as lm_flux.
@group(2) @binding(8) var lm_even_out: texture_storage_3d<rgba16float, write>;
// lm_tau's output: the optical depth toward the sun (red) on a grid laid
// out as the field's texture, (nz, ny, nx) texels, texel i at box fraction
// (i + 0.5) / n, which is where volume.wgsl's sample_light_cache reads it.
@group(2) @binding(9) var lm_tau_out: texture_storage_3d<rgba16float, write>;

const LM_FOUR_PI: f32 = 12.566370614359172;
// Past this optical depth toward the sun no beam is left (exp(-c tau) with
// c >= 1 - omega f >= 1/2 is below 1e-55), and the march toward it stops.
const LM_TAU_CAP: f32 = 256.0;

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

// The stretch of a ray inside the field's box (pathtrace.wgsl's pt_span).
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
    let g = (q - u.bmin) / lm_cells_extent();
    let uvw = vec3<f32>(g.z, g.y, g.x);
    return textureSampleLevel(lm_flux, lm_flux_samp, uvw, 0.0).rgb
         * lm.flux_scale;
}

// The extent the flux grid's cells cover (the last cell may overhang the
// box).
fn lm_cells_extent() -> vec3<f32> {
    return vec3<f32>(lm.cell_dims) * lm.cell_size;
}

// How far along d from p (inside the box, wrapped when tiled) the ray stays
// in empty cells: past the cube of cells within the reach of p's cell, or 0
// when p's cell has cloud.
fn lm_empty_run(p: vec3<f32>, d: vec3<f32>) -> f32 {
    let q = wrap_to_domain(p);
    let dims = vec3<i32>(lm.cell_dims);
    let c = clamp(vec3<i32>(floor((q - u.bmin) / lm.cell_size)),
                  vec3<i32>(0), dims - vec3<i32>(1));
    let m = lm_majorant[(u32(c.x) * lm.cell_dims.y + u32(c.y))
                        * lm.cell_dims.z + u32(c.z)];
    if (m > 0.0) {
        return 0.0;
    }
    let k = i32(-m);
    var lo = u.bmin + vec3<f32>(c - vec3<i32>(k)) * lm.cell_size;
    var hi = u.bmin + vec3<f32>(c + vec3<i32>(k + 1)) * lm.cell_size;
    lo.z = max(lo.z, u.bmin.z);
    hi.z = min(hi.z, u.bmax.z);
    if (!PERIODIC_DOMAIN) {
        lo = max(lo, u.bmin);
        hi = min(hi, u.bmax);
    }
    let ahead = select(lo, hi, d > vec3<f32>(0.0));
    var to_face = max((ahead - q) * safe_inv_dir(d), vec3<f32>(0.0));
    to_face = select(to_face, vec3<f32>(MC_FAR), abs(d) <= vec3<f32>(1e-9));
    return min(min(to_face.x, to_face.y), to_face.z);
}

// The optical depth from p along d to where d leaves the field (its top,
// when tiled), by the midpoint rule on steps of lm.step, jumping past empty
// cells: the field is linear between voxel centres, so a step that does not
// cross a centre's plane is exact, and one that does nearly so. No step limit but the cap on the depth itself; a far
// cloud shades as a near one does.
fn lm_tau_toward(p: vec3<f32>, d: vec3<f32>) -> f32 {
    return lm_tau_to(p, d, MC_FAR);
}

// lm_tau_toward, stopping after `limit` (m) along d.
fn lm_tau_to(p: vec3<f32>, d: vec3<f32>, limit: f32) -> f32 {
    let span = lm_span(p, d);
    let t1 = min(span.y, limit);
    var t = max(span.x, 0.0);
    var tau = 0.0;
    for (var n = 0u; n < 16000000u; n = n + 1u) {
        if (t >= t1 || tau > LM_TAU_CAP) {
            break;
        }
        let run = lm_empty_run(p + d * t, d);
        if (run > 0.0) {
            // The far face of the empty cells; a hair past it when rounding
            // leaves the point in the same cell.
            t = t + max(run, 1e-4 * lm.step);
            continue;
        }
        let h = min(lm.step, t1 - t);
        tau = tau + sample_sigma(p + d * (t + 0.5 * h)) * h;
        t = t + h;
    }
    return tau;
}

// The optical depth toward the sun from p as the march reads it: marched
// for the first lm.near_m, then the grid's value where that leaves off. The
// grid interpolates across every shadow edge on the way, a cloud's own
// sunlit face first: on Utah's opening view, against the march all the way
// per point, the grid alone puts 1.5 % of the cloud's pixels off by more
// than 5 %; marching the first 4, 16, 64 voxels, 0.7, 0.13, 0.005 %, at
// 4, 13, 55 times the grid's cost (benchmarking/2026-12-16-witness).
fn lm_tau_sun(p: vec3<f32>) -> f32 {
    let near = lm_tau_to(p, u.sun_dir, lm.near_m);
    if (lm.near_m >= lm_span(p, u.sun_dir).y) {
        return near;
    }
    return near + sample_light_cache(p + u.sun_dir * lm.near_m).r;
}

// The grid of the optical depth toward the sun: one texel per thread over
// (z, y) and the field-x planes from lm.row_base.
@compute @workgroup_size(8, 8, 1)
fn lm_tau(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tex = textureDimensions(lm_tau_out);
    let x = gid.z + lm.row_base;
    if (gid.x >= tex.x || gid.y >= tex.y || x >= tex.z) {
        return;
    }
    let dims = vec3<f32>(f32(tex.z), f32(tex.y), f32(tex.x));
    let g = vec3<f32>(f32(x), f32(gid.y), f32(gid.x));
    let p = u.bmin + ((g + 0.5) / dims) * (u.bmax - u.bmin);
    textureStore(lm_tau_out, vec3<u32>(gid.x, gid.y, x),
                 vec4<f32>(lm_tau_toward(p, u.sun_dir), 0.0, 0.0, 0.0));
}

// (1 - exp(-k dt)) / k, per channel, without cancellation for small k dt.
fn lm_held(k: vec3<f32>, dt: f32) -> vec3<f32> {
    let x = k * dt;
    let series = dt * (1.0 - 0.5 * x + x * x / 6.0);
    return select((1.0 - exp(-x)) / max(k, vec3<f32>(1e-30)), series,
                  x < vec3<f32>(1e-3));
}

// c = 1 - omega f per channel, for a point whose ice share is `ice`.
fn lm_thin(ice: f32) -> vec3<f32> {
    return 1.0 - mix(lm.liquid_albedo, lm.ice_albedo, ice) * lm.peak_share;
}

// The flux the even term reads, per cell: the bake's, less the part of the
// thinned beam that has scattered, E (exp(-c tau) - exp(-tau)), averaged
// over the light_tau texels in the cell. One thread a cell, over (cz, cy)
// and the cells along x.
@compute @workgroup_size(8, 8, 1)
fn lm_even(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = vec3<u32>(gid.z, gid.y, gid.x);         // (x, y, z)
    if (any(cells >= lm.cell_dims)) {
        return;
    }
    let tex = vec3<i32>(textureDimensions(light_tau, 0));   // (z, y, x)
    let per = i32(lm.tau_per_cell);
    let first = vec3<i32>(cells) * per;
    var beam = vec3<f32>(0.0);
    var count = 0.0;
    for (var a = 0; a < per; a = a + 1) {
        for (var b = 0; b < per; b = b + 1) {
            for (var c = 0; c < per; c = c + 1) {
                let j = first + vec3<i32>(a, b, c);
                if (j.x >= tex.z || j.y >= tex.y || j.z >= tex.x) {
                    continue;
                }
                let tau = textureLoad(light_tau, vec3<i32>(j.z, j.y, j.x), 0).r;
                var ice = 0.0;
                if (lm.has_ice != 0u) {
                    let at = u.bmin + (vec3<f32>(j) + 0.5)
                           / vec3<f32>(tex.zyx) * (u.bmax - u.bmin);
                    ice = clamp(ice_fraction_at(at), 0.0, 1.0);
                }
                beam = beam + exp(-lm_thin(ice) * tau) - exp(-tau);
                count = count + 1.0;
            }
        }
    }
    let raw = textureLoad(lm_flux, vec3<i32>(vec3<u32>(gid.x, gid.y, gid.z)), 0).rgb;
    let even = max(raw - lm.sun_irradiance / lm.flux_scale * beam
                   / max(count, 1.0), vec3<f32>(0.0));
    textureStore(lm_even_out, gid, vec4<f32>(even, 0.0));
}

// One ray: (radiance, the cloud's optical depth along it).
fn lm_ray(origin: vec3<f32>, dir: vec3<f32>, jitter: f32) -> vec4<f32> {
    var radiance = vec3<f32>(0.0);
    // The transmittances: the similarity-scaled cloud's and the thinned
    // cloud's, per channel, and the exact one.
    var scaled = vec3<f32>(1.0);
    var thinned = vec3<f32>(1.0);
    var exact = 1.0;
    var depth = 0.0;
    let span = lm_span(origin, dir);
    let t0 = max(span.x, 0.0);
    let t1 = span.y;
    if (t1 > t0) {
        // The scattering angle is the same all along the ray.
        let x = mc_one_minus_dot(dir, u.sun_dir);
        let p_liquid = lm.liquid_albedo * mc_phase_eval(0u, x);
        var p_ice = vec3<f32>(0.0);
        if (lm.has_ice != 0u) {
            p_ice = lm.ice_albedo * mc_phase_eval(1u, x);
        }
        let even_liquid = lm.liquid_albedo * (1.0 - lm.liquid_g);
        let even_ice = lm.ice_albedo * (1.0 - lm.ice_g);
        let forward_liquid = lm.liquid_albedo * lm.liquid_g;
        let forward_ice = lm.ice_albedo * lm.ice_g;
        let dt = lm.step;
        var i = 0.0;
        for (var n = 0u; n < 1000000u; n = n + 1u) {
            let t = t0 + (i + jitter) * dt;
            if (t >= t1) {
                break;
            }
            let p = origin + dir * t;
            let run = lm_empty_run(p, dir);
            if (run > 0.0) {
                // Past the empty cells, to the first step beyond them.
                i = max(i + 1.0, ceil((t + run - t0) / dt - jitter));
                continue;
            }
            i = i + 1.0;
            let sigma = sample_sigma(p);
            if (sigma <= 0.0) {
                continue;
            }
            var ice = 0.0;
            if (lm.has_ice != 0u) {
                ice = clamp(ice_fraction_at(p), 0.0, 1.0);
            }
            var tau_sun = 0.0;
            if (lm.direct_tau != 0u) {
                tau_sun = lm_tau_toward(p, u.sun_dir);
            } else {
                tau_sun = lm_tau_sun(p);
            }
            let c = lm_thin(ice);
            var beam = vec3<f32>(exp(-tau_sun));
            if (lm.beam_thinned != 0u) {
                beam = exp(-c * tau_sun);
            }
            let k = sigma * (1.0 - mix(forward_liquid, forward_ice, ice));
            let even = sigma * mix(even_liquid, even_ice, ice)
                     * lm_flux_at(p) / LM_FOUR_PI;
            let first = sigma * mix(p_liquid, p_ice, ice)
                      * lm.sun_irradiance * beam;
            radiance = radiance + lm.even_gain * scaled * lm_held(k, dt) * even;
            if (lm.through == 0u) {
                radiance = radiance + lm.first_gain * thinned
                         * lm_held(sigma * c, dt) * first;
            } else if (lm.through == 1u) {
                radiance = radiance + lm.first_gain * scaled
                         * lm_held(k, dt) * first;
            } else {
                radiance = radiance + lm.first_gain * exact
                         * lm_held(vec3<f32>(sigma), dt) * first;
            }
            scaled = scaled * exp(-k * dt);
            thinned = thinned * exp(-sigma * c * dt);
            exact = exact * exp(-sigma * dt);
            depth = depth + sigma * dt;
            if (max(max(scaled.x, scaled.y), scaled.z) < lm.cutoff
                && max(max(thinned.x, thinned.y), thinned.z) < lm.cutoff) {
                break;
            }
        }
    }
    if (lm.sky_on != 0u) {
        radiance = radiance + scaled * lm_sky_radiance(dir);
    }
    if (lm.sun_disc != 0u
        && mc_one_minus_dot(dir, u.sun_dir) <= lm.sun_one_minus_cos) {
        radiance = radiance + exact * lm.sun_irradiance
                 / (MC_TWO_PI * lm.sun_one_minus_cos);
    }
    return vec4<f32>(radiance, depth);
}

// The ray through image point `at` (pixels, y = 0 at the top), as
// pathtrace.wgsl aims a camera ray.
fn lm_camera_ray(at: vec2<f32>) -> vec3<f32> {
    let tan_half_fov = u.tan_half_fov;
    let ndc_x = (2.0 * at.x / f32(lm.image_size.x) - 1.0) * tan_half_fov;
    let ndc_y = (1.0 - 2.0 * at.y / f32(lm.image_size.y)) * tan_half_fov
              / u.aspect;
    // @domain: forward plus in-plane offsets of the camera's orthonormal basis
    return normalize(u.cam_forward + ndc_x * u.cam_right + ndc_y * u.cam_up);
}

@compute @workgroup_size(8, 8, 1)
fn lm_pixel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + lm.row_base;
    if (x >= lm.image_size.x || y >= lm.image_size.y) {
        return;
    }
    let pixel = y * lm.image_size.x + x;
    var rng = mc_stream(pixel, 0u, lm.seed);
    let n = max(lm.sub, 1u);
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < n * n; j = j + 1u) {
        // A stratified point of the pixel: cell (j % n, j / n) of an n x n
        // grid, at a random place in it.
        let cell = vec2<f32>(f32(j % n), f32(j / n));
        let at = vec2<f32>(f32(x), f32(y))
               + (cell + vec2<f32>(mc_rand(&rng), mc_rand(&rng))) / f32(n);
        sum = sum + lm_ray(u.cam_origin, lm_camera_ray(at), mc_rand(&rng));
    }
    lm_out[pixel] = sum / f32(n * n);
}
