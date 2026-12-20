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
// November's march). The sun's disc is seen through the exact transmittance,
// all the way to the sun also where the ray is given up before (lm_ray).
// lm.through and lm.beam_thinned choose otherwise, for measuring.
//
// Each step's emission is integrated over the step with the step's own
// attenuation, (1 - exp(-k dt)) / k, so that a step through thick cloud
// gives off what a slab of that depth would and not more.
//
// The air. With lm.air_on the field stands in the bake's air (lightbake.wgsl,
// the head's "The air"): molecules and haze above the black floor z =
// u.surface_z, the sun's irradiance given above them. The beam at a point is
// then also dimmed by the air above it toward the sun (lm_air_sun), and the
// ray goes on past the box, to the floor or out of the air, through air that
// gives off, per unit length,
//   - the first scattering of the beam (the cloud's shadow included, read
//     from lm_tau's grid where the ray toward the sun crosses the box):
//         (beta_m p_Rayleigh + beta_h omega_h p_HG) D,
//     with D as the cloud's march takes it in the box, and outside it the
//     exact beam, exp(-tau_sun): the profile below holds all the light that
//     has scattered, the light through the cloud's peak too;
//   - the rest of the air's light, scattered by each phase function from
//     where it comes: (beta_m J_m + beta_h omega_h J_h), J the light the air
//     scatters toward the camera per unit of its extinction, worked out by
//     the host from the bake's profile of the air by direction (the light
//     averaged over the period at each height; lightbake.wgsl's head) and
//     read from lm_air_tex (lm_air_scattered). In the cells with cloud J
//     is scaled by the cell's flux over the profile's at that height, so
//     that the cloud's shadows and its light are in it, and the profile
//     gives only how the light is spread over directions. Everywhere else
//     up to the air's grid's top (lightbake.wgsl's head) J is scaled the
//     same way by the grid's flux, which is coarse: the box's empty cells
//     keep none, since the bake crosses a cell more than one away from
//     cloud in one step with its neighbours (lb_fly). Over the grid's top
//     level the scale goes to 1, and above it the profile is taken as it
//     is.
// The air dims everything behind it by its optical depth, exactly in every
// transmittance (the air has no peak to thin). Clear air is crossed in
// steps of at most lm.air_dtau in optical depth and lm.air_dz in height; it
// is left behind at the top of the profile, past which its light is taken
// in closed form, the beam and J as at the top, over the rest of the air's
// optical depth. Nothing comes from beyond the air.
//
// Above the grid's top the air is the same in every column, and the cloud
// shades none of it (the ray toward the sun from there leaves the box
// behind). With air, lm.sky_on means that lm_sky holds the air above that
// height by direction instead of a sky (lm_up_fill, which the host runs
// once for the light): a ray rising through it is marched only that far,
// and takes the rest from the table (lm_up_light). The table holds the
// first scattering before its phase function, which is evaluated for each
// ray, so the sun's glow is as sharp as when marched; and the rest of the
// light on J's own azimuth nodes, between which it is as J is. Only its
// rows, in the vertical cosine, are read between values.
//
// The sea. With lm.sea_on the floor is the sea, as the path tracer has it
// (transport.wgsl's sea, which pathtrace.wgsl's pt_meet_sea calls too); in
// air the light was baked over the same sea (lightbake.wgsl's lb_sea), so
// the sea's light reaches the cloud through the bake. A ray that meets the
// sea adds the sun's light off it, the water's body and the facets that
// face halfway between the sun and the ray (mc_sea_sunlit), through the
// air's optical depth toward the sun (lm_air_sun) and the cloud's thinned by
// c, as the tracer's shadow rays thin it: the light the cloud's peak turned
// on its way in comes with the beam (c of the droplets, as the tracer takes
// one c for all). In air the water's body also sends back the diffuse light,
// without a ray of its own: lm.sea_down, the bake's profile's light into the
// water at its lowest level, scaled to the column by the air's grid, times
// the body's way out (lm_meet_sea). Against the path tracer the sea's light
// so is as near as when the body takes a ray of its own on four demos, and
// nearer looking 85 degrees down on congestus (luminance 0.880 of the
// tracer's against 0.853), with a third less noise (2026-12-17). Then the
// ray goes on off a facet drawn among those it sees (mc_sea_onward; in air
// one of LM_SEA_DRAWS such draws, lm_meet_sea); without
// air, as the tracer's path does, either so or out of the water's body, with
// the tracer's chances. That one ray is marched through the air and the
// cloud like a camera ray, in steps of lm.on_step, but without the sun's
// disc, whose light off the sea is the sun's term just added, and with the
// first scattering by the phase function's rest without the peak, (1 - f)
// times the tables at 2 and 3, as the tracer's paths past the camera's first
// scattering take it: the peak's light came in the beam. It carries the
// facet's weight: in cloud it is closed when its transmittance is under
// lm.close_at, as the camera's ray is (the facet's weight does not count
// toward that: lm_ray), and in the air it stops when the weight times its
// transmittance is below lm.cutoff (a higher cutoff for it alone darkened
// the sea by 0.3 to 6 % at 3 times, 2026-12-17, and was left out); the
// share of the draws that gave a way is not counted in that weight
// (LmCarry.share).
// Each of a pixel's rays draws its own facet: the march's rays per pixel
// are the jitter over the slopes. The sea is seen as the sky behind a cloud
// is, through the similarity-scaled cloud.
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
    // below which a ray stops, nothing behind it then added but the sun's
    // disc. Factors on the even and the first terms (1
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
    // grid is read (lm_tau_sun). The most steps lm_tau_to may take: more
    // than the longest path toward the sun in the field needs (the host's).
    // The sea's slopes' total mean square (Cox and Munk's for the wind, the
    // host's), and a pixel's angle (radians) at the picture's middle.
    near_m: f32,
    tau_steps: u32,
    sea_alpha2: f32,
    pixel_angle: f32,
    // The air (lightbake.py's air_description): the molecules' extinction
    // at z = 0 per channel (m^-1) and their scale height (m); the haze's
    // albedo per channel and its extinction at z = 0; its scale height and
    // g; whether there is air; the profile's level height (m).
    rayleigh: vec3<f32>,
    rayleigh_height: f32,
    haze_albedo: vec3<f32>,
    haze: f32,
    haze_height: f32,
    haze_g: f32,
    air_on: u32,
    level_dz: f32,
    // The profile's levels; the largest step through clear air in optical
    // depth (in its densest channel) and in height (m). Whether the floor
    // is the sea (1) or black (0).
    levels: u32,
    air_dtau: f32,
    air_dz: f32,
    sea_on: u32,
    // The air's grid: its low corner and extent in x and y (m, the
    // period's), its top above the floor (m), whether there is one. The
    // flux grid's cells' side in levels (the bake's cell_voxels), which on
    // uneven levels says where they are in height. The first column of
    // this dispatch (lm_pixel).
    grid_lo: vec2<f32>,
    grid_extent: vec2<f32>,
    grid_top: f32,
    grid_on: u32,
    cell_voxels: u32,
    col_base: u32,
    // With air and the sea: the diffuse light into the water at the floor,
    // per channel (lightmarch.sea_down: the profile's at its lowest level,
    // less what the surface reflects), which lm_meet_sea lights the water's
    // body with. The ray on from the sea's step (m; lm.step's for the
    // camera's), as lm_step_near takes it.
    sea_down: vec3<f32>,
    on_step: f32,
    // The tangent of the angle a step through the box is at least as long
    // as, seen from the camera: at a distance t along the light's way to
    // the camera a step is no shorter than t times this (lm_ray), as
    // glimpse's is (march.wgsl, u.view_lod_tan). 0: lm.step and lm.on_step
    // at every distance.
    lod_tan: f32,
    // A ray in cloud is closed (lm_ray) when what it carries is under this
    // share of what its leg began with.
    close_at: f32,
};

@group(2) @binding(0) var<uniform> lm: LmParams;
// The bake's flux (sun and sky together, over lm.flux_scale) per cell, laid
// out as the field's texture is ((cz, cy, cx), texel k of an axis at the
// centre of cell k), and its sampler (repeat in x and y when tiled).
@group(2) @binding(1) var lm_flux: texture_3d<f32>;
@group(2) @binding(2) var lm_flux_samp: sampler;
// The phase functions averaged over the sun's disc (transport.wgsl's
// layout): 0 the droplets', 1 the ice's; and 2 and 3 their rests without
// the forward peak (scattering.PhaseFunction.without_peak), for the ray on
// from the sea.
@group(2) @binding(3) var<storage, read> mc_phase: array<vec4<f32>>;
// The bake's majorant grid: a cell's majorant, or minus its empty reach.
@group(2) @binding(4) var<storage, read> lm_majorant: array<f32>;
// The sky's radiance over the upper hemisphere, and its sampler; with air,
// lm_up_fill's table of the air above the grid's top (the head of the
// file) instead.
@group(2) @binding(5) var lm_sky: texture_2d<f32>;
@group(2) @binding(6) var lm_sky_samp: sampler;
// One vec4 per pixel: radiance, and the rays' mean optical depth.
@group(2) @binding(7) var<storage, read_write> lm_out: array<vec4<f32>>;
// lm_even's output: the flux the even term reads, laid out as lm_flux.
@group(2) @binding(8) var lm_even_out: texture_storage_3d<rgba16float, write>;
// lm_tau's output: the optical depth toward the sun on a grid laid out as
// the field's texture (lm_tau_dims), texel i at box fraction (i + 0.5) / n,
// which is where volume.wgsl's sample_light_cache reads it. Two texels to a
// word in half precision, each row of nz padded to 256 bytes, a slab of
// field-x planes from lm.row_base: the host copies each slab into the
// r16float texture it then binds as light_tau (core WebGPU cannot store
// r16float from a compute shader).
@group(2) @binding(9) var<storage, read_write> lm_tau_out: array<u32>;
// The bake's profile of the air: per level (lm.level_dz from the floor), the
// flux averaged over the period, in the sun's units.
@group(2) @binding(10) var<storage, read> lm_profile: array<vec4<f32>>;
// J (the head of the file) per level, by the direction the scattered light
// travels: x its azimuth from the sun's, 0 to pi, y its vertical cosine, -1
// to 1, texel centres even over each with the ends on the first and last
// (lightmarch.py's air_nodes); z the level, the molecules' lm.levels and then
// the haze's, texel centres at the levels' middles.
@group(2) @binding(11) var lm_air_tex: texture_3d<f32>;
@group(2) @binding(12) var lm_air_samp: sampler;
// The air's grid's flux (x, y, level), and its sampler: x and y repeat when
// the field is tiled and are held at the edge when it is open.
@group(2) @binding(13) var lm_air_grid: texture_3d<f32>;
@group(2) @binding(14) var lm_air_grid_samp: sampler;
// Loops that reached their caps, counted (they must stay 0: the host raises):
// lm_tau_to's, lm_air_segment's, the view ray's in lm_ray, and lm_up_fill's.
// Then, word LM_WRITTEN, the threads of lm_tau that wrote their texels, and
// word LM_EVEN_WRITTEN, lm_even's that wrote their cell: the host holds each
// total against the grid's, since a job the driver ends part-way is
// reported to it as done.
@group(2) @binding(15) var<storage, read_write> lm_capped: array<atomic<u32>, 8>;
const LM_WRITTEN: u32 = 4u;
const LM_EVEN_WRITTEN: u32 = 5u;
// lm_up_fill's output, bound as lm_sky by the march.
@group(2) @binding(16) var lm_up_out: texture_storage_2d<rgba16float, write>;

const LM_FOUR_PI: f32 = 12.566370614359172;
// Past this optical depth toward the sun no beam is left (exp(-c tau) with
// c >= 1 - omega f >= 1/2 is below 1e-55), and the march toward it stops.
const LM_TAU_CAP: f32 = 256.0;
// The most steps of a view ray's march, and of one stretch of it through the
// air (lm_air_segment): far more than a ray to PERIODIC_MAX_RANGE_M needs.
const LM_VIEW_STEPS: u32 = 1000000u;
const LM_AIR_STEPS: u32 = 100000u;
// The most points a long step reads the cloud at (lm_ray).
const LM_LONG_READS: f32 = 2.0;
// lm_up_fill's steps, this many times finer than the march's through clear
// air; and the transmittance at which it ends a ray.
const LM_UP_FINE: f32 = 16.0;
const LM_UP_SPENT: f32 = 1e-6;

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

// How far along d from p (inside the box, wrapped when tiled) the ray stays
// in empty cells: past the cube of cells within the reach of p's cell, or 0
// when p's cell has cloud.
fn lm_empty_run(p: vec3<f32>, d: vec3<f32>) -> f32 {
    let q = wrap_to_domain(p);
    let dims = vec3<i32>(lm.cell_dims);
    var at = vec3<i32>(floor((q - u.bmin) / lm.cell_size));
    if (UNEVEN_LEVELS) {
        at.z = level_cell_z(q.z, lm.cell_voxels);
    }
    let c = clamp(at, vec3<i32>(0), dims - vec3<i32>(1));
    let m = lm_majorant[(u32(c.x) * lm.cell_dims.y + u32(c.y))
                        * lm.cell_dims.z + u32(c.z)];
    if (m > 0.0) {
        return 0.0;
    }
    let k = i32(-m);
    var lo = u.bmin + vec3<f32>(c - vec3<i32>(k)) * lm.cell_size;
    var hi = u.bmin + vec3<f32>(c + vec3<i32>(k + 1)) * lm.cell_size;
    if (UNEVEN_LEVELS) {
        lo.z = level_cell_face_z(c.z - k, lm.cell_voxels);
        hi.z = level_cell_face_z(c.z + k + 1, lm.cell_voxels);
    }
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
// when tiled), by the midpoint rule on steps of lm_step_along, jumping past
// empty cells: the field is linear between voxel centres, so a step that
// does not cross a centre's plane is exact, and one that does nearly so. No
// limit but the cap on the depth itself (a far cloud shades as a near one
// does) and lm.tau_steps, which no path in the field needs: reaching it is
// counted, and the host raises.
fn lm_tau_toward(p: vec3<f32>, d: vec3<f32>) -> f32 {
    return lm_tau_to(p, d, MC_FAR);
}

// The march's step at p, seen from near by: lm.step for a camera ray,
// lm.on_step for the ray on from the sea; on uneven levels a multiple of
// the horizontal voxel, shortened where the levels are closer together than
// that, continuously in height (volume.wgsl level_steps, whose ratio to the
// uniform block's step it takes). The march's step is this and no shorter
// than lm.lod_tan times how far its start is from the camera along the
// light's way to it: a far step is long. Every step still reads the field
// where it stands, so a far cloud is where the field has it, sampled more
// sparsely along the ray: noisier from ray to ray, and a stretch of cloud
// shorter than a step is met by its share of the rays, not by all of them.
fn lm_step_near(p: vec3<f32>, camera: bool) -> f32 {
    var step = select(lm.on_step, lm.step, camera);
    if (UNEVEN_LEVELS) {
        step = step * level_steps_at(p).x / u.dt_view;
    }
    return step;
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

// The march's step at p along d, toward the sun: as many voxels (lm.step
// over the side it is reckoned on, FieldOnDevice.step_voxel) of the
// shortest stretch of d between two faces of a voxel, each side over d's
// component across it, the vertical one on uneven levels the levels'
// spacing at p. Where d crosses the thin side slowly, the steps are longer
// than lm_step_near's: twice on DYCOMS's 5 x 5 x 2.5 m voxels for a sun 30
// degrees up. On the four demos no cloud pixel moves by more than 0.3 %.
// The view ray keeps lm_step_near: there what occludes what is exact, and
// this step moves its optical depth by more than lm_step_near's own error.
fn lm_step_along(p: vec3<f32>, d: vec3<f32>) -> f32 {
    let voxel = (u.bmax - u.bmin) / u.field_dims;
    var side = min(min(voxel.x, voxel.y), voxel.z);
    var tall = voxel.z;
    if (UNEVEN_LEVELS) {
        side = min(voxel.x, voxel.y);
        tall = table_spacing(level_z, u32(u.field_dims.z),
                             level_coord_z(wrap_to_domain(p).z).x);
    }
    let a = max(abs(d), vec3<f32>(1e-9));
    let cross = min(min(voxel.x / a.x, voxel.y / a.y), tall / a.z);
    return lm.step * cross / side;
}

// lm_tau_toward, stopping after `limit` (m) along d.
fn lm_tau_to(p: vec3<f32>, d: vec3<f32>, limit: f32) -> f32 {
    let span = lm_span(p, d);
    let t1 = min(span.y, limit);
    var t = max(span.x, 0.0);
    var tau = 0.0;
    for (var n = 0u; n <= lm.tau_steps; n = n + 1u) {
        if (t >= t1 || tau > LM_TAU_CAP) {
            break;
        }
        if (n == lm.tau_steps) {
            atomicAdd(&lm_capped[0], 1u);
            break;
        }
        let q = p + d * t;
        let run = lm_empty_run(q, d);
        if (run > 0.0) {
            // The far face of the empty cells; a hair past it when rounding
            // leaves the point in the same cell. The hair is at least four
            // of the float spacings of t and of the point. A fixed one
            // (1e-4 of a step) is lost in t's rounding past some 30 km, and
            // where the wrap leaves the point a fraction of a millimetre
            // inside a face (a wide tiled field's seam), t stops: stratified
            // under a sun 4.5 degrees up.
            let big = max(t, max(max(abs(q.x), abs(q.y)), abs(q.z)));
            t = t + max(run, max(1e-4 * lm.step, 4.8e-7 * big));
            continue;
        }
        let h = min(lm_step_along(p + d * t, d), t1 - t);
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
    if (lm.near_m <= 0.0) {
        // Nothing marched first (every tier that flies): the grid alone,
        // without working out where the ray toward the sun leaves the box.
        return sample_light_cache(p).r;
    }
    let near = lm_tau_to(p, u.sun_dir, lm.near_m);
    if (lm.near_m >= lm_span(p, u.sun_dir).y) {
        return near;
    }
    return near + sample_light_cache(p + u.sun_dir * lm.near_m).r;
}

// The grid's texels, (nz, ny, nx) as the field's texture: one per
// lm.cell_voxels / lm.tau_per_cell voxels a side, rounded up.
fn lm_tau_dims() -> vec3<u32> {
    let k = lm.cell_voxels / lm.tau_per_cell;
    return (vec3<u32>(u.field_dims.zyx) + vec3<u32>(k - 1u)) / k;
}

// The grid of the optical depth toward the sun: two texels along z per
// thread, over (z, y) and the slab's field-x planes. Half precision ends at
// 65504, where exp(-tau) is long since 0.
@compute @workgroup_size(8, 8, 1)
fn lm_tau(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tex = lm_tau_dims();
    let x = gid.z + lm.row_base;
    let z0 = 2u * gid.x;
    if (z0 >= tex.x || gid.y >= tex.y || x >= tex.z) {
        return;
    }
    let dims = vec3<f32>(f32(tex.z), f32(tex.y), f32(tex.x));
    var pair = vec2<f32>(0.0);
    for (var k = 0u; k < 2u; k = k + 1u) {
        if (z0 + k < tex.x) {
            let g = vec3<f32>(f32(x), f32(gid.y), f32(z0 + k));
            var p = u.bmin + ((g + 0.5) / dims) * (u.bmax - u.bmin);
            if (UNEVEN_LEVELS) {
                // Texels even in level index, as sample_light_cache reads them.
                p.z = level_frac_height((g.z + 0.5) / dims.z);
            }
            pair[k] = min(lm_tau_toward(p, u.sun_dir), 65504.0);
        }
    }
    let pitch = (tex.x + 127u) / 128u * 64u;
    lm_tau_out[(gid.z * tex.y + gid.y) * pitch + gid.x] = pack2x16float(pair);
    atomicAdd(&lm_capped[LM_WRITTEN], 1u);
}

// --- the air -----------------------------------------------------------------------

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

// The cloud's part of the beam at a point of clear air (the head of the
// file): in the box as the march's beam is, by lm_tau_sun; outside it the
// exact beam, its optical depth read from lm_tau's grid where the ray toward
// the sun meets the box.
fn lm_cloud_beam(p: vec3<f32>, in_box: bool) -> vec3<f32> {
    if (in_box) {
        let tau = lm_tau_sun(p);
        if (lm.beam_thinned != 0u) {
            var ice = 0.0;
            if (lm.has_ice != 0u) {
                ice = clamp(ice_fraction_at(p), 0.0, 1.0);
            }
            return exp(-lm_thin(ice) * tau);
        }
        return vec3<f32>(exp(-tau));
    }
    return vec3<f32>(exp(-lm_tau_from_outside(p)));
}

// The cloud's optical depth toward the sun from p, a point outside the box:
// lm_tau's grid where the ray toward the sun meets the box, or none.
fn lm_tau_from_outside(p: vec3<f32>) -> f32 {
    let span = lm_span(p, u.sun_dir);
    if (span.y > max(span.x, 0.0)) {
        return sample_light_cache(p + u.sun_dir * max(span.x, 0.0)).r;
    }
    return 0.0;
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

// What a ray carries along: its radiance and its transmittances (the
// similarity-scaled cloud's, the thinned cloud's and the exact one, each
// times the air's); and, with MOTION_GUIDE, the motion guide of what the
// camera's leg sees (march.wgsl's: sum w / t, sum w / t^2, sum w, t in
// GUIDE_UNIT_M), w the opacity of the cloud alone along the leg, and the
// floor's. `share` is the part of its transmittances that is no measure of
// how far the ray is worth following: 1, but for the way on from the sea
// in air, where it is the share of the facets drawn that gave a way
// (lm_meet_sea).
struct LmCarry {
    radiance: vec3<f32>,
    scaled: vec3<f32>,
    thinned: vec3<f32>,
    exact: vec3<f32>,
    guide: vec3<f32>,
    share: f32,
};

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

// lm_up_light's table, one row and one of J's azimuth nodes an invocation.
// Row i of n is the vertical cosine (i / (n - 1))^2. Along that direction
// from the grid's top: column 0 the air's transmittance to space; 1 and 2
// the molecules' and the haze's first scattering of the beam, per unit of
// the sun's irradiance and before the phase function; 3 + the node the rest
// of the air's light, J's, toward the camera. The air is marched as
// lm_air_segment marches it above the grid, in steps LM_UP_FINE times
// finer, each read at its middle, and past the profile's top in closed
// form as there.
@compute @workgroup_size(64)
fn lm_up_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lm_up_out);
    let nodes = textureDimensions(lm_air_tex, 0).x;
    let row = gid.x / nodes;
    let node = gid.x % nodes;
    if (row >= dims.y) {
        return;
    }
    let r = f32(row) / f32(dims.y - 1u);
    let mu = r * r;
    // The direction whose lm_air_azimuth is the node's.
    // @domain: lm_sun_azimuth is (1, 0) wherever the sun's own is near zero
    let s = normalize(lm_sun_azimuth());
    let a = MC_PI * f32(node) / f32(nodes - 1u);
    let side = sqrt(max(1.0 - mu * mu, 0.0));
    let dir = vec3<f32>(side * (sin(a) * vec2<f32>(-s.y, s.x) - cos(a) * s),
                        mu);
    let top = u.surface_z + lm.level_dz * f32(lm.levels);
    var z = u.surface_z + lm.grid_top;
    var through = vec3<f32>(1.0);
    var molecules = vec3<f32>(0.0);
    var haze = vec3<f32>(0.0);
    var rest = vec3<f32>(0.0);
    var n = 0u;
    for (; n < LM_AIR_STEPS; n = n + 1u) {
        let k = lm_molecules(z) + vec3<f32>(lm_haze(z));
        let past = z >= top;
        var h = 0.0;
        var tau: vec3<f32>;
        var held: vec3<f32>;
        if (past) {
            tau = lm_air_tau(z, mu, MC_FAR);
            held = (1.0 - exp(-tau)) / max(k, vec3<f32>(1e-30));
        } else {
            let most = max(max(k.x, k.y), k.z);
            h = min(lm.air_dtau / max(most, 1e-12),
                    lm.air_dz / max(mu, 1e-6)) / LM_UP_FINE;
            tau = lm_air_tau(z, mu, h);
            held = lm_held(tau / h, h);
        }
        let zp = z + 0.5 * h * mu;
        let w = through * held;
        let m = lm_molecules(zp);
        let hz = lm_haze(zp) * lm.haze_albedo;
        let sun = lm_air_sun(zp);
        molecules = molecules + w * m * sun;
        haze = haze + w * hz * sun;
        rest = rest + w * (m * lm_air_scattered(zp, dir, 0u)
                           + hz * lm_air_scattered(zp, dir, 1u));
        through = through * exp(-tau);
        if (past || max(max(through.x, through.y), through.z) < LM_UP_SPENT) {
            break;
        }
        z = z + h * mu;
    }
    if (n == LM_AIR_STEPS) {
        atomicAdd(&lm_capped[3], 1u);
    }
    if (node == 0u) {
        textureStore(lm_up_out, vec2<u32>(0u, row), vec4<f32>(through, 1.0));
        textureStore(lm_up_out, vec2<u32>(1u, row), vec4<f32>(molecules, 1.0));
        textureStore(lm_up_out, vec2<u32>(2u, row), vec4<f32>(haze, 1.0));
    }
    textureStore(lm_up_out, vec2<u32>(3u + node, row), vec4<f32>(rest, 1.0));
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
// and a slab of the cells along x from lm.row_base: the host sizes the
// slabs so that no job is long (a driver ends one at 2 s).
@compute @workgroup_size(8, 8, 1)
fn lm_even(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = vec3<u32>(gid.z + lm.row_base, gid.y, gid.x);   // (x, y, z)
    if (any(cells >= lm.cell_dims)) {
        return;
    }
    let texel = vec3<u32>(gid.x, gid.y, cells.x);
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
                    var at = u.bmin + (vec3<f32>(j) + 0.5)
                           / vec3<f32>(tex.zyx) * (u.bmax - u.bmin);
                    if (UNEVEN_LEVELS) {
                        at.z = level_frac_height((f32(j.z) + 0.5)
                                                 / f32(tex.x));
                    }
                    ice = clamp(ice_fraction_at(at), 0.0, 1.0);
                }
                beam = beam + exp(-lm_thin(ice) * tau) - exp(-tau);
                count = count + 1.0;
            }
        }
    }
    let raw = textureLoad(lm_flux, vec3<i32>(texel), 0).rgb;
    var centre = u.bmin.z + (f32(cells.z) + 0.5) * lm.cell_size.z;
    if (UNEVEN_LEVELS) {
        let k = i32(cells.z);
        centre = 0.5 * (level_cell_face_z(k, lm.cell_voxels)
                        + level_cell_face_z(k + 1, lm.cell_voxels));
    }
    let air = lm_air_sun(min(centre, u.bmax.z));
    let even = max(raw - lm.sun_irradiance * air / lm.flux_scale * beam
                   / max(count, 1.0), vec3<f32>(0.0));
    textureStore(lm_even_out, texel, vec4<f32>(even, 0.0));
    atomicAdd(&lm_capped[LM_EVEN_WRITTEN], 1u);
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

// One ray, carrying `held_carry` in and out: what it gathers is added to
// the carry's radiance and its transmittances are dimmed by what it crosses.
// Returns the cloud's optical depth along it (up to where it was closed, if
// it was: lm.close_at), and how far along it met the sea (-1 if it did not). The sun's disc is seen only by a `camera` ray.
// `before` is how far the light has still to go from `origin` to the camera
// (0 for the camera's ray; the camera's way to the sea for the ray on).
fn lm_ray(origin: vec3<f32>, dir: vec3<f32>, jitter: f32, camera: bool,
          before: f32, held_carry: ptr<function, LmCarry>) -> vec2<f32> {
    var carry = *held_carry;
    // What the leg begins with: 1 for the camera's ray, the facet's weight
    // for the ray on from the sea.
    let begun_s = max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z);
    let begun_t = max(max(carry.thinned.x, carry.thinned.y), carry.thinned.z);
    var depth = 0.0;
    let air = lm.air_on != 0u;
    let sea = lm.sea_on != 0u;
    // Where the ray leaves the air: the floor, or (up) wherever the
    // segment finds the air spent, or the grid's top (below).
    var t_end = MC_FAR;
    if ((air || sea) && dir.z < 0.0) {
        t_end = max((u.surface_z - origin.z) / dir.z, 0.0);
    }
    // With the table of the air above the grid's top, a ray rising through
    // that height is marched only up to it (lm_up_light).
    let base = u.surface_z + lm.grid_top;
    let up = air && lm.sky_on != 0u && dir.z > 0.0 && origin.z < base;
    if (up) {
        t_end = (base - origin.z) / dir.z;
    }
    var going = true;
    let span = lm_span(origin, dir);
    let t0 = max(span.x, 0.0);
    let t1 = min(span.y, t_end);
    // The air along this ray (read only with air).
    let ray_air = lm_ray_air(dir);
    var levels: LmAirLevels;
    levels.at = -1;
    // How far along the ray the march has come.
    var t_done = 0.0;
    if (t1 > t0) {
        if (air) {
            going = lm_air_segment(origin, dir, 0.0, t0, jitter, false,
                                   ray_air, &levels, &carry);
        }
        t_done = t0;
        // The scattering angle is the same all along the ray. The ray on
        // from the sea scatters the thinned beam by the rest without the
        // peak (the head of the file).
        let x = mc_one_minus_dot(dir, u.sun_dir);
        let rest = !camera && lm.beam_thinned != 0u;
        let table = select(0u, 2u, rest);
        let share = select(1.0, 1.0 - lm.peak_share, rest);
        let p_liquid = lm.liquid_albedo * share * mc_phase_eval(table, x);
        var p_ice = vec3<f32>(0.0);
        if (lm.has_ice != 0u) {
            p_ice = lm.ice_albedo * share * mc_phase_eval(table + 1u, x);
        }
        let even_liquid = lm.liquid_albedo * (1.0 - lm.liquid_g);
        let even_ice = lm.ice_albedo * (1.0 - lm.ice_g);
        let forward_liquid = lm.liquid_albedo * lm.liquid_g;
        let forward_ice = lm.ice_albedo * lm.ice_g;
        // Step [a, a + dt] is sampled at a + jitter dt; dt is the step at a
        // (lm_step_near, and lm.lod_tan times a's distance if longer), so
        // where the step changes along the ray (uneven levels, and with
        // lm.lod_tan the distance) the steps tile the ray with the sample's
        // place in each the same, and with lm.lod_tan a hop over empty
        // cells ends on that tiling too (lm_hop_end).
        var a = t0;
        // Along the ray, the stretch of cells last found empty (none yet).
        var clear_from = 1.0;
        var clear_to = 0.0;
        for (var n = 0u; going && n <= LM_VIEW_STEPS; n = n + 1u) {
            if (n == LM_VIEW_STEPS) {
                atomicAdd(&lm_capped[2], 1u);
                break;
            }
            let near = lm_step_near(origin + dir * a, camera);
            let dt = max(near, (before + a) * lm.lod_tan);
            // Where a float32 t is so coarse that a step would not move it
            // (some 2^24 steps out), the march through the box ends: only a
            // ray just off level in a tiled field gets that far (dycoms's
            // horizon without air, thousands of km out), and with air it
            // has been spent long before.
            if (a + dt <= a) {
                break;
            }
            let t = a + jitter * dt;
            // A step by lm.lod_tan at least twice the near one reads the
            // cloud at up to LM_LONG_READS points, each 1 / reads of the
            // step on from the last and wrapped within the step, and takes
            // their mean: one point for a long step makes a frame's far
            // cloud all there or all gone, and the mean over frames of what
            // comes through such a step is more than what comes through its
            // mean cloud (benchmarking/2026-12-18-witness-perf/results.md).
            // The step is taken if any of its reads is in cloud, and the
            // light is read once, at the first that is. A step taken only
            // when its first read was in cloud would count a cloud thinner
            // than a step too shallow, by the reads that fell in the empty
            // part of the steps taken.
            var reads = 1.0;
            if (lm.lod_tan > 0.0) {
                reads = clamp(floor(dt / near), 1.0, LM_LONG_READS);
            }
            // The march through the box ends at the first step with no read
            // inside it. (Written so that a step of one read is tested as
            // it was before there were several: its pixels are the same to
            // the bit.)
            if (t >= t1) {
                if (reads < 2.0
                    || a + fract(jitter * reads) / reads * dt >= t1) {
                    break;
                }
            }
            var p = origin + dir * t;
            var run = 0.0;
            var sigma = 0.0;
            if (t < t1) {
                run = lm_empty_run(p, dir);
                if (run <= 0.0) {
                    sigma = sample_sigma(p);
                }
            } else {
                // p is past the box: the light is read at the first read.
                p = origin + dir * (a + fract(jitter * reads) / reads * dt);
            }
            var lit = sigma > 0.0;
            for (var i = 1.0; i < reads; i = i + 1.0) {
                let ti = a + fract(jitter + i / reads) * dt;
                // Not past the box, and not where the cells are known
                // empty: this step's run from p, or the last hop's.
                if (ti >= t1 || (run > 0.0 && ti >= t && ti <= t + run)
                    || (ti >= clear_from && ti <= clear_to)) {
                    continue;
                }
                let pi = origin + dir * ti;
                let here = sample_sigma(pi);
                if (here > 0.0 && !lit) {
                    p = pi;
                    lit = true;
                }
                sigma = sigma + here;
            }
            sigma = sigma / reads;
            if (run > 0.0) {
                if (t > clear_to) {
                    clear_from = t;
                }
                clear_to = t + run;
            }
            if (run > 0.0 && sigma <= 0.0) {
                // Past the empty cells, to the first step beyond them.
                var b = a + dt * max(1.0, ceil(run / dt));
                if (lm.lod_tan > 0.0) {
                    // No step hopped over may have a read past the empty
                    // cells: the hop is shorter by the furthest a read lies
                    // on from a step's first, for the longest step in it.
                    let kept = run - (1.0 - 1.0 / LM_LONG_READS)
                             * (before + t + run) * lm.lod_tan;
                    b = a + dt;
                    if (kept > 0.0) {
                        b = lm_hop_end(a, before + a, near, jitter, kept);
                    }
                }
                t_done = min(b, t1);
                if (air) {
                    going = lm_air_segment(origin, dir, a, t_done, jitter,
                                           true, ray_air, &levels, &carry);
                }
                a = b;
                continue;
            }
            a = a + dt;
            t_done = a;
            var k_air = vec3<f32>(0.0);
            var air_light = vec3<f32>(0.0);
            var sun_air = vec3<f32>(1.0);
            if (air) {
                k_air = lm_molecules(p.z) + vec3<f32>(lm_haze(p.z));
                sun_air = lm_air_sun(p.z);
            }
            if (sigma <= 0.0) {
                if (air) {
                    let beam = lm.sun_irradiance * sun_air
                             * lm_cloud_beam(p, true);
                    let at = lm_air_at(p.z, ray_air, &levels);
                    air_light = lm_air_light(
                        p.z, ray_air, at, beam,
                        lm_air_ratio(lm_flux_at(p), at.profile));
                    carry.radiance = carry.radiance
                                   + carry.scaled * lm_held(k_air, dt) * air_light;
                    let through = exp(-k_air * dt);
                    carry.scaled = carry.scaled * through;
                    carry.thinned = carry.thinned * through;
                    carry.exact = carry.exact * through;
                }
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
            beam = beam * sun_air;
            let flux = lm_flux_at(p);
            if (air) {
                let at = lm_air_at(p.z, ray_air, &levels);
                air_light = lm_air_light(p.z, ray_air, at,
                                         lm.sun_irradiance * beam,
                                         lm_air_ratio(flux, at.profile));
            }
            let k = sigma * (1.0 - mix(forward_liquid, forward_ice, ice)) + k_air;
            let even = sigma * mix(even_liquid, even_ice, ice) * flux / LM_FOUR_PI;
            let first = sigma * mix(p_liquid, p_ice, ice)
                      * lm.sun_irradiance * beam;
            carry.radiance = carry.radiance
                + carry.scaled * lm_held(k, dt) * (lm.even_gain * even + air_light);
            if (lm.through == 0u) {
                carry.radiance = carry.radiance + lm.first_gain * carry.thinned
                         * lm_held(sigma * c + k_air, dt) * first;
            } else if (lm.through == 1u) {
                carry.radiance = carry.radiance + lm.first_gain * carry.scaled
                         * lm_held(k, dt) * first;
            } else {
                carry.radiance = carry.radiance + lm.first_gain * carry.exact
                         * lm_held(vec3<f32>(sigma) + k_air, dt) * first;
            }
            let k_thinned = sigma * c + k_air;
            carry.scaled = carry.scaled * exp(-k * dt);
            carry.thinned = carry.thinned * exp(-k_thinned * dt);
            carry.exact = carry.exact * exp(-(vec3<f32>(sigma) + k_air) * dt);
            if (MOTION_GUIDE && camera) {
                // The step's opacity, the cloud's alone, at its sample's
                // distance.
                let w = exp(-depth) - exp(-(depth + sigma * dt));
                let rho = guide_rho(t);
                carry.guide = carry.guide + vec3<f32>(w * rho, w * rho * rho, w);
            }
            depth = depth + sigma * dt;
            let left_s = max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z);
            let left_t = max(max(carry.thinned.x, carry.thinned.y), carry.thinned.z);
            if (left_s <= lm.close_at * begun_s
                && left_t <= lm.close_at * begun_t) {
                // Deep in cloud, with lm.close_at of the leg's light left:
                // the ray is closed. The rest of it is taken as going on
                // through cloud and light like this point's, where each
                // term's integral is what the ray carries times the term
                // over its extinction (lm_held's limit for a long step):
                // the march's own limit in a uniform medium, in place of
                // steps that would each add under lm.close_at of a term.
                // The share is of what the leg began with, because a ray
                // on from the sea begins with a facet's few per cent and
                // would otherwise be closed just under the cloud's skin,
                // where the cloud beyond is nothing like this point
                // (benchmarking/2026-12-18-witness-perf/results.md).
                carry.radiance = carry.radiance
                    + carry.scaled / k * (lm.even_gain * even + air_light);
                if (lm.through == 0u) {
                    carry.radiance = carry.radiance + lm.first_gain
                        * carry.thinned / (sigma * c + k_air) * first;
                } else if (lm.through == 1u) {
                    carry.radiance = carry.radiance + lm.first_gain
                        * carry.scaled / k * first;
                } else {
                    carry.radiance = carry.radiance + lm.first_gain
                        * carry.exact / (vec3<f32>(sigma) + k_air) * first;
                }
                // The depth is the cloud's up to where the ray fell
                // under its share, not to the end of the step that took it
                // there: a step by lm.lod_tan is long, and a ray the air
                // has all but spent is closed by its first step in cloud.
                depth = depth - sigma * min(dt, min(
                    lm_past(carry.scaled, k, lm.close_at * begun_s),
                    lm_past(carry.thinned, k_thinned, lm.close_at * begun_t)));
                going = false;
                carry.scaled = vec3<f32>(0.0);
            }
        }
    }
    if (air && going) {
        going = lm_air_segment(origin, dir, t_done, t_end, jitter, false,
                               ray_air, &levels, &carry);
        if (going && up) {
            lm_up_light(dir, &carry);
        }
    }
    if (lm.sky_on != 0u && !air) {
        carry.radiance = carry.radiance + carry.scaled * lm_sky_radiance(dir);
    }
    if (camera && lm.sun_disc != 0u
        && mc_one_minus_dot(dir, u.sun_dir) <= lm.sun_one_minus_cos) {
        // The disc is some 46000 times as bright as a sunlit white wall, so
        // what a ray closed in cloud (lm.close_at) or given up in the air
        // (lm.cutoff) has left is not little here.
        // The air before it is taken whole, in closed form, and for such a
        // ray the cloud too, from lm_tau's grid.
        var before_sun = vec3<f32>(select(
            max(depth, lm_tau_from_outside(origin)), depth, going));
        if (air) {
            before_sun = before_sun + lm_air_tau(origin.z, dir.z, MC_FAR);
        }
        carry.radiance = carry.radiance + exp(-before_sun) * lm.sun_irradiance
                 / (MC_TWO_PI * lm.sun_one_minus_cos);
    }
    if (MOTION_GUIDE && camera && going && t_end < MC_FAR) {
        // The floor, the sea's or the black one, takes what the cloud left.
        let w = exp(-depth);
        let rho = guide_rho(t_end);
        carry.guide = carry.guide + vec3<f32>(w * rho, w * rho * rho, w);
    }
    *held_carry = carry;
    // Where the ray met the sea, or -1.
    var t_sea = -1.0;
    if (sea && going && dir.z < 0.0) {
        t_sea = t_end;
    }
    return vec2<f32>(depth, t_sea);
}

// The facets drawn for the way on from the sea in air (lm_meet_sea).
const LM_SEA_DRAWS: u32 = 4u;

// A ray along `dir` meets the sea at `at_sea` carrying `carry`: the sun's
// light off the sea added (the head of the file), and the way on drawn.
// Returns the way on, zero when the ray ends there. In air, the water's
// body sends back the diffuse light without a ray of its own: lm.sea_down,
// scaled to the column by the air's grid, times the body's BRDF toward
// the camera (mc_sea_body's, its way in already in lm.sea_down); the way on
// is then always off a facet. Without air the body takes a ray, as the
// path tracer's does: nothing renders the sea without air (cv.witness and
// the browser bake in air), but it is the march's one clean test of the sea
// against the tracer (test_lightmarch.py: test_the_sea_is_the_tracers and
// the glint under a thin cloud).
fn lm_meet_sea(at_sea: vec3<f32>, dir: vec3<f32>, carry: ptr<function, LmCarry>,
               rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    let toward = -dir;
    let sea = mc_sea_surface(at_sea, dir, true, lm.pixel_angle, lm.sea_alpha2);
    let lit = mc_sea_sunlit(u.water_reflectance, sea.xyz, toward, u.sun_dir,
                            sea.w);
    var c = vec3<f32>(1.0);
    if (lm.beam_thinned != 0u) {
        c = lm_thin(0.0);
    }
    (*carry).radiance = (*carry).radiance + (*carry).scaled * lm.sun_irradiance
        * lm_air_sun(at_sea.z) * exp(-c * lm_tau_from_outside(at_sea)) * lit;
    let share = MC_SEA_REFLECT_SHARE;
    if (lm.air_on != 0u) {
        let body = u.water_reflectance
            * (1.0 - mc_fresnel(max(toward.z, 0.0), MC_WATER_N))
            / ((1.0 - MC_SEA_F0) * MC_PI);
        (*carry).radiance = (*carry).radiance + (*carry).scaled * body
            * lm.sea_down * lm_air_grid_ratio(at_sea, lm_air_profile(at_sea.z));
    }
    var on = McSeaOnward(vec3<f32>(0.0), vec3<f32>(1.0));
    if (lm.air_on != 0u) {
        // The way on is off a facet, and a facet whose reflection goes
        // below the mean plane or the horizon gives none: one draw leaves
        // about one pixel of the sea in twenty without its reflected sky
        // in a frame, a fifth as bright as its mean or less. So
        // LM_SEA_DRAWS facets are drawn and one of those that give a way
        // on is taken, each as likely, with their share of the draws as
        // its weight: the mean of that many of the tracer's draws, with
        // one ray on. Dark now only when every draw fails.
        var found = 0u;
        for (var k = 0u; k < LM_SEA_DRAWS; k = k + 1u) {
            let one = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                                    vec3<f32>(1.0), 1.0, rng);
            let pick = mc_rand(rng);
            if (any(one.dir != vec3<f32>(0.0))) {
                found = found + 1u;
                if (pick * f32(found) < 1.0) {
                    on = one;
                }
            }
        }
        let part = f32(found) / f32(LM_SEA_DRAWS);
        on.thr = on.thr * part;
        // Zero only for a ray that ends here.
        (*carry).share = part;
    } else {
        on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                           vec3<f32>(1.0), share, rng);
    }
    (*carry).scaled = (*carry).scaled * on.thr;
    (*carry).thinned = (*carry).thinned * on.thr;
    (*carry).exact = (*carry).exact * on.thr;
    return on.dir;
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

// One sample of the picture along the camera's ray `dir`: the camera's leg
// and, if it meets the sea, the one ray on from it (upward, so it cannot
// meet the sea again). Its carry, and the optical depth of the cloud along
// the camera's leg.
struct LmSample {
    carry: LmCarry,
    depth: f32,
};

fn lm_sample(dir: vec3<f32>, rng: ptr<function, vec4<u32>>) -> LmSample {
    var carry = LmCarry(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0),
                        vec3<f32>(1.0), vec3<f32>(0.0), 1.0);
    var depth = 0.0;
    var origin = u.cam_origin;
    var d = dir;
    var before = 0.0;
    for (var leg = 0u; leg < 2u; leg = leg + 1u) {
        let met = lm_ray(origin, d, mc_rand(rng), leg == 0u, before, &carry);
        if (leg == 0u) {
            depth = met.x;
        }
        if (met.y < 0.0) {
            break;
        }
        before = before + met.y;
        origin = origin + d * met.y;
        d = lm_meet_sea(origin, d, &carry, rng);
        if (all(d == vec3<f32>(0.0))) {
            break;
        }
    }
    return LmSample(carry, depth);
}

@compute @workgroup_size(8, 8, 1)
fn lm_pixel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + lm.col_base;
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
        let s = lm_sample(lm_camera_ray(at), &rng);
        sum = sum + vec4<f32>(s.carry.radiance, s.depth);
    }
    lm_out[pixel] = sum / f32(n * n);
}

// --- witness on screen ----------------------------------------------------------
//
// The sample of soar's frame (web/soar/witnessscreen.js), in place of
// glimpse's march (march.wgsl fs_main) and into the same targets: one ray
// through the pixel as camera_ray aims it, sub-pixel jitter included, drawn
// from a stream of its own for each frame of the accumulation. The colour is
// the radiance relative to the sun's, radiance x pi over the sun's
// irradiance per channel, as cloudyview/image.py shows a picture; tone-mapped
// as glimpse's is, or linear without TONE_MAP (the exposure meter). The
// guide (MOTION_GUIDE) is the camera leg's (LmCarry).
@fragment
fn lm_screen(@builtin(position) frag_pos: vec4<f32>) -> MarchOut {
    let cr = camera_ray(frag_pos);
    let px = vec2<u32>(frag_pos.xy);
    var rng = mc_stream(px.y * u32(u.image_width) + px.x, cr.frame_index,
                        lm.seed);
    let s = lm_sample(cr.dir, &rng);
    let relative = s.carry.radiance * MC_PI / lm.sun_irradiance;
    var out: MarchOut;
    out.guide = vec4<f32>(0.0);
    if (MOTION_GUIDE) {
        out.guide = vec4<f32>(s.carry.guide, 0.0);
    }
    if (!TONE_MAP) {
        out.color = vec4<f32>(relative, 1.0);
        return out;
    }
    out.color = vec4<f32>(tone_map(relative, u.exposure, u.gamma), 1.0);
    return out;
}
