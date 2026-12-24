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
// all the way under DIRECT_TAU. The bake's flux holds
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
// transmittance (the air has no peak to thin). Its light is taken a cell of
// the ray at a time (LmAirCell): a cell is at most lm.air_dtau in optical
// depth and lm.air_dz in height, and shorter toward the sun (lm_air_open),
// wherever the cloud is and however the march steps through it, and the light,
// which reads four textures, is read once a cell, at a point drawn along it in
// proportion to what the point's light counts for at the camera. The cell's
// mean is its integral at any length; the length is noise against time, and
// most of the noise is the cloud's shadows, which a cell's one point is either
// in or out of. The air is left behind at the top of the profile, past which
// its light is taken in closed form, the beam and J as at the top, over the
// rest of the air's optical depth. Nothing comes from beyond the air.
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
// one of LM_SEA_LOOKS such draws, by what the sea's sky says each has, or no
// ray but the table's light of them all: seasky.wgsl); without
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
// The night. Over the city (CITY) the march is the same and the lights are
// others: city/nightsky.wgsl has them and the night's air, and
// city/cloudlayer.wgsl the entry points, in a module of its own ("citymarch"
// in manifest.json). No air, sea or sky of this file's is on then.
//
// Group 0 binds the field, the ice and, at binding 7 (light_tau), lm_tau's
// grid of the optical depth toward the sun.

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
    // The kinds' albedos (ice.wgsl) per channel; whether the field has shares
    // of ice or rain.
    liquid_albedo: vec3<f32>,
    mixed: u32,
    ice_albedo: vec3<f32>,
    // What the first scattering is seen through: 0 the cloud thinned by c,
    // 1 the similarity-scaled cloud, 2 the exact transmittance.
    through: u32,
    // The phase functions' asymmetry g per channel; whether to draw the
    // sun's disc.
    liquid_g: vec3<f32>,
    sun_disc: u32,
    rain_albedo: vec3<f32>,
    rain_g: vec3<f32>,
    ice_g: vec3<f32>,
    // Whether the sky is behind the cloud (else black).
    sky_on: u32,
    // One minus the cosine of the sun's angular radius. The transmittance
    // below which a ray stops, nothing behind it then added but the sun's
    // disc. Factors on the even and the first terms (1
    // and 1; 0 turns one off).
    sun_one_minus_cos: f32,
    cutoff: f32,
    even_gain: f32,
    first_gain: f32,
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
    // The profile's levels; the longest cell of the air for a ray with all of
    // its light, in optical depth (in its densest channel) and in height (m)
    // (lm_air_open). Whether the floor is the sea (1) or black (0).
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
    // the camera a step is no shorter than t times this (lm_ray). 0: lm.step
    // and lm.on_step at every distance.
    lod_tan: f32,
    // A ray in cloud is closed (lm_ray) when what it carries is under this
    // share of what its leg began with.
    close_at: f32,
    // The sea's sky (lightmarch/seasky.wgsl), with air and the sea: what
    // lm_meet_sea takes from it (LM_SEA_TRACED, LM_SEA_TABLE or
    // LM_SEA_GUIDED), how many azimuths it has, the rays a texel of it is the
    // mean of, the height above the floor (m) of the plane its places lie
    // in, and how far past each side of the field they go, over its extent
    // (0 for a tiled one, which they repeat with).
    sea_sky: u32,
    sea_sky_azimuths: u32,
    sea_sky_rays: u32,
    sea_sky_height: f32,
    sea_sky_margin: f32,
    // How the grid of the optical depth toward the sun lies where it is of
    // lines to the sun (volume.wgsl's SunLines, lm_tau_lines); no levels
    // where it is of places (lm_tau).
    tau_shear: vec2<f32>,
    tau_ring: vec2<f32>,
    tau_past: f32,
    tau_levels: f32,
    // Where the cloud is read from the coarse copies of the field (lm_far;
    // lm_sigma_from): the angle a texel of them may take up, seen from the
    // camera, over the first copy's side, so that a distance times this is how
    // many of its texels wide a read may be (0: the field everywhere); and
    // the field's levels the copy's height stands for.
    far_share: f32,
    far_levels: f32,
};

@group(2) @binding(0) var<uniform> lm: LmParams;
// The bake's flux (sun and sky together, over lm.flux_scale) per cell, laid
// out as the field's texture is ((cz, cy, cx), texel k of an axis at the
// centre of cell k), and its sampler (repeat in x and y when tiled).
@group(2) @binding(1) var lm_flux: texture_3d<f32>;
@group(2) @binding(2) var lm_flux_samp: sampler;
// The phase functions averaged over the sun's disc (transport.wgsl's
// layout), one a kind; and from LM_REST on their rests without the forward
// peak (scattering.PhaseFunction.without_peak), for the ray on from the sea.
const LM_REST: u32 = 3u;
@group(2) @binding(3) var<storage, read> mc_phase: array<vec4<f32>>;
// How far a ray may hop from each of the bake's cells, by the octant of its
// direction (bricks.wgsl's head); texel (z, y, x).
@group(2) @binding(4) var lm_hops: texture_3d<u32>;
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
// which is where volume.wgsl's sample_sun_places reads it. Two texels to a
// word in half precision, each row of nz padded to 256 bytes, a slab of
// field-x planes from lm.row_base: the host copies each slab into the
// r16float texture it then binds as light_tau (core WebGPU cannot store
// r16float from a compute shader). lm_tau_lines writes the same grid by lines
// to the sun, as volume.wgsl's sample_sun_lines reads it.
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
// lm_tau_to's, lm_ray's, and lm_up_fill's.
// Then, word LM_WRITTEN, the threads of lm_tau that wrote their texels, and
// word LM_EVEN_WRITTEN, lm_even's that wrote their cell: the host holds each
// total against the grid's, since a job the driver ends part-way is
// reported to it as done.
@group(2) @binding(15) var<storage, read_write> lm_capped: array<atomic<u32>, 8>;
const LM_WRITTEN: u32 = 4u;
const LM_EVEN_WRITTEN: u32 = 5u;
// lm_up_fill's output, bound as lm_sky by the march.
@group(2) @binding(16) var lm_up_out: texture_storage_2d<rgba16float, write>;
// The sea's sky (lightmarch/seasky.wgsl), read through lm_air_grid_samp, and
// what fills it.
@group(2) @binding(17) var lm_sea_sky: texture_3d<f32>;
@group(2) @binding(18) var lm_sea_sky_out: texture_storage_3d<rgba16float, write>;
// The field's extinction averaged over a few voxels a side, laid out as the
// field's texture is, and each level of it over twice as many
// (web/soar/farcopy.js).
@group(2) @binding(19) var lm_far: texture_3d<f32>;

const LM_FOUR_PI: f32 = 12.566370614359172;
// Past this optical depth toward the sun no beam is left (exp(-c tau) with
// c >= 1 - omega f >= 1/2 is below 1e-55), and the march toward it stops.
const LM_TAU_CAP: f32 = 256.0;
// The most turns of a ray's march (lm_ray), and steps of lm_up_fill's through
// the air: far more than a ray to PERIODIC_MAX_RANGE_M needs.
const LM_VIEW_STEPS: u32 = 1000000u;
const LM_AIR_STEPS: u32 = 100000u;
// What a ray's march is at (lm_ray): finding its next step in cloud, taking
// that step, or on its last stretch of air.
const LM_SEEK: u32 = 0u;
const LM_STEP: u32 = 1u;
const LM_LAST: u32 = 2u;
// The most points a long step reads the cloud at (lm_ray).
const LM_LONG_READS: f32 = 2.0;
// How many times its length near the cloud's face a step may grow to as the
// ray's light is spent (lm_ray): the camera's, and the ray's on from the sea,
// whose steps begin longer.
const LM_GROW: f32 = 8.0;
const LM_GROW_ON: f32 = 2.0;
// What a stretch of cloud adds to a pixel for one read of its light, over the
// sun's irradiance; the least share of a read a step has; and the flux and the
// part of the beam a step is taken to have for that, over the sun's
// irradiance (lm_ray).
const LM_LIT: f32 = 0.002;
const LM_LIT_LEAST: f32 = 0.25;
const LM_LIT_LIKELY: vec2<f32> = vec2<f32>(1.5, 0.5);
// The boxes of empty cells a turn of the march's loop goes over at most
// (lm_empty_ahead).
const LM_HOPS: u32 = 2u;
// How many times as much a ray under lm.cutoff carries where it goes on, one
// time in as many (lm_ray).
const LM_CHANCE: f32 = 4.0;
// The least share of the light a ray may carry for how long its cells of air
// are (lm_air_open).
const LM_AIR_LEAST: f32 = 0.0025;
// The shortest the cells of air are made toward the sun (lm_air_open): this
// part of a tier's, and not under these, High's, in optical depth and in
// height (m).
const LM_AIR_PART: f32 = 0.25;
const LM_AIR_FINEST: vec2<f32> = vec2<f32>(0.05, 500.0);
// The height (m) over which a stretch of air is no longer taken as thinning by
// one exponential (lm_air_stretch).
const LM_AIR_TALL: f32 = 300.0;
// lm_up_fill's steps, at most this in optical depth and this (m) in height; and
// the transmittance at which it ends a ray.
const LM_UP_DTAU: f32 = 0.003125;
const LM_UP_DZ: f32 = 15.625;
const LM_UP_SPENT: f32 = 1e-6;
