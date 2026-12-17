// The path tracer: Monte Carlo transport through the same field, camera and
// sun the march uses. Where the march's lighting is a tuned approximation,
// this follows light paths to whatever depth they run to, so its picture is
// the transport solution for the scene it is given, with noise.
//
// It is not part of the march's module. A host that wants it joins this file
// after the ocean's module and transport.wgsl (shader.py assemble_pathtrace)
// and compiles the compute entry point pt_step. It reads group 0 as the
// march does (the uniform block and the extinction field) and has group 2 to
// itself. What it shares with the light bake (random numbers, directions,
// the phase tables, the air's closed forms, the sea's facets) is in
// transport.wgsl, which also says how one path carries three colours.
//
// The scene, in three colour channels:
//   - the field's extinction (sample_sigma), the same in every channel, and
//     what it is made of: droplets and ice crystals, mixed at each point by
//     the ice's share of the extinction there (ice_fraction_at; all droplets
//     where there is no ice table), each with an albedo (pp.liquid_albedo,
//     pp.ice_albedo) and a tabulated phase function (binding 4) per channel;
//   - the air, everywhere above the floor (below);
//   - the sun, a uniform disc about u.sun_dir, of angular radius theta with
//     1 - cos(theta) = pp.sun_one_minus_cos, that delivers irradiance
//     pp.sun_irradiance on a plane facing it above the atmosphere;
//   - the floor, the plane z = u.surface_z. Where u.surface_enabled it is
//     the sea, out to pp.sea_range along a ray: water with waves. The
//     march's wave tile gives the mean normal of what a ray's footprint
//     covers; the slopes it does not resolve are a Beckmann distribution of
//     facets, of total mean square slope pp.sea_alpha2 (Cox and Munk's for
//     the wind, the host's) less what the tile's normal already shows. Each
//     facet reflects by Fresnel's law for water (PT_WATER_N); what enters
//     the water, 1 - R of it, comes back out of the body of the water
//     diffusely, of reflectance u.water_reflectance at normal incidence and
//     dimmed by 1 - R again on the way out. Without the sea, or past
//     pp.sea_range, a ray that reaches the floor leaves the scene.
// A ray that leaves the scene, upward or through the floor, finds radiance
// pp.escape there: zero, except in a test that wants a furnace.
//
// The estimator. A path starts at the camera and is followed until it leaves
// the scene. Free paths are sampled by delta tracking against a majorant per
// brick of voxels (binding 1), so the collisions that cost a field read are
// as few as the field's own contrast allows. At every scattering event, in
// cloud, in air or at the sea, one shadow ray is sent to a point of the
// sun's disc, its transmittance estimated by ratio tracking on the same
// bricks. The sky is what the paths find by scattering in the air. Nothing
// is counted twice, because the sun's disc is added on leaving only to a path
// that has not scattered.
//
// The forward peak. Half of what a droplet or a crystal scatters goes into a
// peak a degree or a few wide. Followed literally, sunlight that reaches a
// point after passing through such scatterings is found only when a path
// happens to be heading at the sun within the peak's width as it scatters:
// one sample in ten thousand, worth ten thousand others, at any depth and
// anywhere in the picture. With pp.peak_share > 0 that light is gathered
// by every shadow ray instead. A shadow ray then treats scattering through
// the peak as no scattering (its optical depth is scaled by
// pp.shadow_scale = 1 - albedo * peak_share, one number: the share is the
// same in every function and channel, and the albedos differ from 1 by a few
// parts in a million), and what it lights is evaluated with the phase
// function's rest, without the peak. The one
// place the peak itself is evaluated toward the sun is the first
// scattering along a camera ray, where it is not rare: it is the glow
// around the sun, and every sample of a pixel there has it. The path
// itself always scatters by the whole function.
//
// This is the tracer's one approximation, and it concerns only the direct
// beam: light turned by the peak on its way in from the sun is carried
// along the unturned ray, so the sun's light arrives at a point in the
// cloud without the spread of a degree or a few that those scatterings
// give it. Energy is not changed. With pp.peak_share = 0 nothing is
// approximated, and a picture needs many thousand times the samples.
//
// The sun's roulette. Most scatterings of a path through thick cloud are deep
// inside it, where next to none of the sun's light arrives, and their shadow
// rays are most of the walking. With pp.sun_roulette > 0 a shadow ray from a
// scattering is walked only with probability min(1, T / pp.sun_roulette),
// T = exp(-tau) a guess at its transmittance from a grid of optical depths
// toward the sun (binding 8), and carries the reciprocal as its weight when
// it is. The mean is the same for any guess; a good one keeps the noise.
//
// Lanes and tickets. A lane is one path in flight; its state lives in a
// buffer between dispatches, and one dispatch advances every lane by
// pp.steps rounds, whatever the lane is doing: walking its path, walking a
// shadow ray, or starting a new sample. So no lane waits for another's long
// path, and a dispatch has a bounded length whatever the cloud. A round is
// one event, if the lane is at one (a scattering, a ray leaving the box, a
// sample's end and the next one's start), and then up to pp.walk tracker
// steps along the ray it is on, stopping at the next event. The two are kept
// apart because a GPU runs lanes 32 abreast and all of them wait while any
// one runs code the others do not: with one loop for everything, some lane
// of the 32 is at a scattering in nearly every iteration, and every tracker
// step is paid for at a scattering's price. A lane does not belong to a pixel. When its sample ends it takes
// the next ticket from one counter, and the ticket says which pixel and
// which of that pixel's samples it is: the image's pixels in turn for the
// first sample, then again for the second. So the lanes stay busy until
// the last ticket, however unevenly the work falls across the picture; with
// a lane to a pixel, the few pixels with the longest paths would set the
// pace of the whole render at one lane each.
//
// The tail. When the tickets are gone the lanes come to rest one by one, and
// the last paths in flight are the longest. A resting lane still costs what
// its 31 neighbours cost while any of them runs, so the host packs the
// lanes still in flight to the front of a second buffer (pt_pack) each time
// half have come to rest, and dispatches only those.
//
// Far from the field. Positions are float32, and a path that wanders through
// the thin upper air can end up tens of thousands of kilometres from the
// cloud, where a position is good to metres. In the box, the brick a point
// is found in and the cells the field is read from must agree to well
// within a cell, or a read can fall outside its brick's majorant. So a ray
// that would walk the box from far away is started again near it: under
// PERIODIC_DOMAIN every ray starts from the same place in the stored tile
// (pt_aim), and a path's ray that meets the box only beyond PT_FAR_ENTRY_M
// along it starts again where it enters (pt_path). A shadow ray can meet
// the box only from within the box's shadow, whose length is the box's top
// over the sine of the sun's elevation.
//
// The tiled field. Under PERIODIC_DOMAIN the field repeats without end
// along x and y, as the march's does: a ray leaves the cloud by the top or
// the floor of the box only (or after PERIODIC_MAX_RANGE_M, where the tiles
// are taken to stop), a brick is found by its place in the endless grid and
// read by that place wrapped into the one that is stored, and the host
// makes the majorants and the empty reaches across the seams.
//
// The air. Two scatterers whose extinction falls off exponentially with
// height above z = 0, everywhere above the floor: the molecules (Rayleigh's
// phase function, no absorption, an extinction per colour channel) and the
// haze (Henyey and Greenstein's, one extinction for all channels and an
// albedo per channel). Either may be zero, as both are in a furnace test
// without air. Because the air's optical depth along a straight ray has a
// closed form, a path's distance to its next scattering in air is drawn from
// that form when its ray starts and the walk through the bricks is
// untouched: the ray's stretch is cut short at that distance if it falls
// inside the box. The molecules' extinction differs by channel, so the
// distance is drawn for one channel chosen by the path's throughput, and the
// path's throughput takes, per channel, what the stretch really transmits
// (times the channel's extinction, at a scattering by the molecules) over the
// mean of the same under that choice (transport.wgsl's mc_molecule_weight).
// A shadow ray does not scatter in air; what it would collect is multiplied
// by the air's transmittance toward the sun, per channel.
//
// The haze by a field. With pp.haze_field on, the haze is not the same at
// every height's every point: binding 5 holds, over the box, its extinction
// as a share (0 to 1) of pp.haze exp(-z / pp.haze_height), which is then the
// most it can be. A scattering by the haze drawn from that most is real with
// the share as its chance, and otherwise the path goes on as it was going. A
// shadow ray meets the haze the same way, by ratio tracking: at each
// collision drawn from the most, its weight is multiplied by one minus the
// share.
//
// A sample does not depend on that schedule: it has its own random stream,
// seeded from its pixel, its number and pp.seed. Nor does the picture: the
// film sums in integers (fixed point, 64 bits a channel, added atomically),
// so a pixel's sum is the same whatever the order its samples arrive in. A
// round of pp.tickets tickets gives every pixel the same number of samples,
// and the mean over them is unbiased. A mean read while a round is running
// leaves out the paths in flight, which are the long ones: a bias of order
// 1 / samples, gone when the round is.

struct PathParams {
    // The majorant grid: bricks per field axis (x, y, z). Then the rounds a
    // lane takes in one dispatch.
    brick_dims: vec3<u32>,
    steps: u32,
    // One brick's size (m) per field axis. Then the tickets of this round:
    // the image's pixels times the samples each takes in it.
    brick_size: vec3<f32>,
    tickets: u32,
    // The sun's irradiance on a plane facing it, per channel, and one minus
    // the cosine of the disc's angular radius. The disc is small (1 - cos
    // is about 1e-5), and float32 holds this form to seven digits where it
    // holds the cosine itself to a part in 200 of the same quantity; every
    // use of the disc below is written in terms of it.
    sun_irradiance: vec3<f32>,
    sun_one_minus_cos: f32,
    // The single-scattering albedo of the droplets per channel. Then the
    // shadow-ray roulette's threshold (see the ratio tracking in pt_step).
    liquid_albedo: vec3<f32>,
    shadow_roulette: f32,
    // The same for the ice crystals. Then the seed of every random stream.
    ice_albedo: vec3<f32>,
    seed: u32,
    // The image size (px): pixel = y * width + x. Then the distance (m) a
    // brick lookup is taken ahead of the ray's position, so that a point on
    // a brick's face reads the brick being entered. Then the throughput
    // roulette's threshold (see the scattering event in pt_step); 0 for
    // none.
    image_size: vec2<u32>,
    nudge: f32,
    weight_roulette: f32,
    // The number of the round's first sample in every pixel (the samples
    // earlier rounds took). Then how far along a ray the sea is still the
    // sea (m): a ray a hair below level would otherwise meet the plane
    // millions of kilometres off, where float32 positions mean nothing.
    // Then the share of scattered directions drawn about the sun (see the
    // scattering in pt_step); 0 for none. Then the share of the energy in
    // the phase functions' forward peaks (see the top of the file), the same
    // for every function and channel, 0 to follow the peak literally.
    sample_base: u32,
    sea_range: f32,
    aim: f32,
    peak_share: f32,
    // The factor on a shadow ray's optical depth, 1 - albedo * peak_share
    // (the top of the file). The tracker steps of one round (see Lanes, top
    // of the file). The threshold of the sun's roulette, 0 for none. The
    // length of pt_guide's marching step (m).
    shadow_scale: f32,
    walk: u32,
    sun_roulette: f32,
    guide_step: f32,
    // Whether pt_guide starts from the bricks' centres (1) and not their
    // corners (0). How far along its ray pt_guide sums (m); 0 or less for
    // the whole way to the edge of the box. The sea's waves: the facets'
    // total mean square slope, and the angle a pixel spans (radians), which
    // sets how much of the wave tile a camera ray's footprint averages.
    guide_centres: u32,
    guide_reach: f32,
    sea_alpha2: f32,
    pixel_angle: f32,
    // The air (top of the file): the molecules' extinction at z = 0 per
    // channel (m^-1) and its scale height (m). Then the haze's albedo per
    // channel, and its extinction at z = 0 (m^-1): the most it is, where it
    // follows a field.
    rayleigh: vec3<f32>,
    rayleigh_height: f32,
    haze_albedo: vec3<f32>,
    haze: f32,
    // The radiance a ray finds where it leaves the scene, per channel: zero
    // but in a furnace test. Then the haze's scale height (m).
    escape: vec3<f32>,
    haze_height: f32,
    // The haze's phase function's g. Above 0.5: the haze follows the field
    // at binding 5 (top of the file). Above 0.5, for a test: the sun lights
    // a scattering in air as if no cloud stood in its way. Then the voxels
    // (levels, along z) a brick spans on each axis, as bricks.wgsl groups
    // them.
    haze_g: f32,
    haze_field: f32,
    air_unshadowed: f32,
    brick_voxels: u32,
};

// What a lane is doing.
const PT_NEW: u32 = 0u;      // nothing: the next step takes a ticket
const PT_PATH: u32 = 1u;     // walking the path's current ray
const PT_SHADOW: u32 = 2u;   // walking a shadow ray toward the sun
const PT_DONE: u32 = 3u;     // the round's tickets are gone; the lane rests
const PT_END: u32 = 4u;      // the sample is finished and not yet counted
const PT_SCATTER: u32 = 5u;  // the path's ray is at a real collision, at t

struct Lane {
    // The current ray: origin (m) and the distance travelled along it.
    o: vec3<f32>,
    t: f32,
    // Its unit direction, and the optical depth (against the majorants) left
    // before the next tentative collision.
    d: vec3<f32>,
    tau: f32,
    // The path's throughput, and where the current ray leaves the box.
    thr: vec3<f32>,
    t_end: f32,
    // The radiance this sample has collected, and the lane's mode (PT_*).
    radiance: vec3<f32>,
    mode: u32,
    // On a shadow ray: what the sample gains if the sun is reached, and the
    // ray's transmittance weight so far.
    pending: vec3<f32>,
    shadow_t: f32,
    // The direction the path takes when the shadow ray is finished (zero if
    // the path ends there), and the scattering events so far.
    d_next: vec3<f32>,
    depth: u32,
    // The sample's random stream (xoshiro128++).
    rng: vec4<u32>,
    // The sample in flight: its pixel and its number in that pixel. Then,
    // with air: the distance along the path's ray to its next scattering in
    // air (the bits of a float; MC_FAR or more for none), and which
    // scatterer it is (1 the molecules, 2 the haze). On a shadow ray under
    // pp.haze_field the distance is to its next collision with the haze,
    // and the second word is 3 for a ray the cloud does not dim (the test
    // of pp.air_unshadowed).
    pixel: u32,
    sample_index: u32,
    air_t: u32,
    air_kind: u32,
};

// The film: PT_PIXEL_WORDS words per pixel, sums over its finished samples.
// A sum is 64 bits in two words, low then high, or 96 in three.
//   0-1, 2-3, 4-5   red, green, blue radiance, in units of 2^-28
//   6-8             squared luminance, 96 bits in units of 2^-30, for the
//                   standard error. 96 because a pixel showing the sun's
//                   disc squares about 2e8 a sample, which 64 bits would
//                   hold for some 80 samples (pt_add_square).
//   9               samples
//   10-11           scattering events
//   12-13           tentative collisions on path rays
//   14-15           tentative collisions on shadow rays
//   16              tentative collisions where the field exceeded its
//                   brick's majorant. It must stay zero: one means the
//                   majorant grid does not bound the field the texture
//                   holds.
// Integers because a sum of many thousand float32 terms loses the small
// ones, and because integer addition is the same in any order.
const PT_PIXEL_WORDS: u32 = 17u;
const PT_RADIANCE_UNITS: f32 = 268435456.0;     // 2^28
const PT_SQUARE_UNITS: f32 = 1073741824.0;      // 2^30
const PT_2P32: f32 = 4294967296.0;
// The most a squared luminance adds. Far above any sample's (the sun's disc
// is about 1.5e4, 2e8 squared), so only a value gone wrong reaches it, and
// the 96-bit sum takes 7e7 of those before it wraps.
const PT_SQUARE_MOST: f32 = 1e12;

struct PathStatus {
    // The round's next ticket. Lanes that have found the tickets gone. And
    // samples finished.
    next: atomic<u32>,
    done: atomic<u32>,
    samples: atomic<u32>,
    // pt_pack's count of the lanes it has moved.
    packed: atomic<u32>,
    // Tracker steps taken by all lanes, 64 bits in two words, low then
    // high: what a render cost, in the unit the walking is made of.
    steps_low: atomic<u32>,
    steps_high: atomic<u32>,
    // The first tentative collision of the round where the field read above
    // its brick's majorant, so that one can be explained: the number found,
    // then 20 words of the first (pt_record_violation).
    violations: atomic<u32>,
    violation: array<f32, 20>,
};

@group(2) @binding(0) var<uniform> pp: PathParams;
// The majorant of each brick (m^-1), brick (x, y, z) at element
// pt_brick_index's (bricks.wgsl builds it). An empty brick holds zero or
// less: minus the number of bricks beyond it, in every direction, that are
// empty too (bricks outside the grid counting as empty), so a ray in it can
// cross that whole cube of bricks in one step.
@group(2) @binding(1) var<storage, read> pt_majorant: array<f32>;
@group(2) @binding(2) var<storage, read_write> pt_lanes: array<Lane>;
@group(2) @binding(3) var<storage, read_write> pt_film: array<atomic<u32>>;
// The phase tables (transport.wgsl says how they are laid out): table 0
// liquid's whole function, 1 ice's (absent for a field with no ice), and
// where pp.peak_share > 0, 2 and 3 the two functions' rests.
@group(2) @binding(4) var<storage, read> mc_phase: array<vec4<f32>>;
const PT_LIQUID: u32 = 0u;
const PT_ICE: u32 = 1u;
const PT_LIQUID_REST: u32 = 2u;
const PT_ICE_REST: u32 = 3u;
// The haze's share of its most, over the box, stored like the field
// (width = z, height = y, depth = x). Read only where pp.haze_field is on.
@group(2) @binding(5) var pt_haze: texture_3d<f32>;
@group(2) @binding(7) var<storage, read_write> pt_status: PathStatus;
// The sun's roulette's guide: per brick, held like the majorants, an
// optical depth (unscaled) from the brick toward the sun's centre to the
// edge of the box: the least over the brick's eight corners (pt_guide, then
// pt_guide_least), so that a scattering anywhere in the brick is rarely much
// better lit than the guide says. Read only where pp.sun_roulette > 0.
@group(2) @binding(8) var<storage, read> pt_sun_tau: array<f32>;
// pt_guide's output: the optical depth toward the sun from each corner of
// the brick grid, corner (i, j, k) at i + nx (j + ny k), nx and ny the
// corners along x and y (one more than the bricks).
@group(2) @binding(9) var<storage, read_write> pt_guide_out: array<f32>;
// Where pt_pack moves the lanes still in flight.
@group(2) @binding(10) var<storage, read_write> pt_lanes_to: array<Lane>;
// pt_guide_least's output, the buffer pt_step reads as pt_sun_tau.
@group(2) @binding(11) var<storage, read_write> pt_guide_least_out: array<f32>;
// How far along a path's ray its walk through the box may begin (m): float32
// positions there are good to 3 cm (Far from the field, top of the file).
const PT_FAR_ENTRY_M: f32 = 1e5;
// pt_guide is dispatched in rows of this many corners.
const PT_GUIDE_ROW: u32 = 262144u;

const PT_LUM: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// The least a ray's distance is advanced by, as a fraction of the distance:
// four float32 steps at any size, so that an advance is never rounded away
// (pp.nudge alone is, on a ray that has travelled a thousand kilometres).
const PT_ADVANCE: f32 = 4.76837158203125e-07;      // 2^-21

// --- directions -----------------------------------------------------------------

// A direction to a uniformly chosen point of the sun's disc.
fn pt_sun_direction(s: ptr<function, vec4<u32>>) -> vec3<f32> {
    return mc_cone(u.sun_dir, pp.sun_one_minus_cos, s);
}

// Whether the field has ice, and so an ice fraction and an ice table.
fn pt_has_ice() -> bool {
    return mc_phase_present(PT_ICE);
}

// Whether unit direction d points into the sun's disc. For unit vectors
// |d - s|^2 = 2 (1 - cos), so the test needs no cosine near 1.
fn pt_in_sun(d: vec3<f32>) -> bool {
    return mc_one_minus_dot(d, u.sun_dir) <= pp.sun_one_minus_cos;
}

// The solid angle of the sun's disc (sr).
fn pt_sun_solid_angle() -> f32 {
    return MC_TWO_PI * pp.sun_one_minus_cos;
}

// --- the surroundings -----------------------------------------------------------

// The stretch of a ray inside the cloud's box: its near and far distances.
// The box is the field's; tiled, it is the slab between the field's floor
// and top, to PERIODIC_MAX_RANGE_M from where the ray enters it.
fn pt_span(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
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

// The brick a point is in, by its place in the grid: the stored bricks,
// or tiled, the endless grid along x and y.
fn pt_brick(p: vec3<f32>) -> vec3<i32> {
    let dims = vec3<i32>(pp.brick_dims);
    var cell = vec3<i32>(floor((p - u.bmin) / pp.brick_size));
    if (UNEVEN_LEVELS) {
        // Bricks are groups of levels, so on uneven levels their heights
        // differ: brick k holds levels k * brick_voxels on.
        cell.z = i32(floor((level_coord_z(p.z).x + 0.5)
                           / f32(pp.brick_voxels)));
    }
    let inside = clamp(cell, vec3<i32>(0), dims - vec3<i32>(1));
    if (PERIODIC_DOMAIN) {
        return vec3<i32>(cell.xy, inside.z);
    }
    return inside;
}

// The height of the face below z brick k: the layers' edge between its
// first level and the one before (volume.wgsl level_height), beyond the box
// as far as the outermost spacing carries. Only under UNEVEN_LEVELS; even
// bricks are u.bmin.z + k * pp.brick_size.z.
fn pt_brick_face_z(k: i32) -> f32 {
    return level_height(f32(k) * f32(pp.brick_voxels) - 0.5);
}

// A brick's place in the stored grid, as the brick textures take it
// (z, y, x): its own, or tiled, wrapped along x and y.
fn pt_stored(cell: vec3<i32>) -> vec3<i32> {
    if (PERIODIC_DOMAIN) {
        // Floored, in floats (exact at these sizes): the integer remainder
        // of a negative place is not the same on every backend.
        let n = vec2<f32>(pp.brick_dims.xy);
        let c = vec2<f32>(cell.xy);
        let w = vec2<i32>(c - n * floor(c / n));
        return vec3<i32>(cell.z, w.y, w.x);
    }
    return vec3<i32>(cell.z, cell.y, cell.x);
}

// The element of a brick, given as pt_stored gives it, in the per-brick
// buffers: brick (x, y, z) at (x ny + y) nz + z (bricks.wgsl's order).
fn pt_brick_index(stored: vec3<i32>) -> u32 {
    let d = pp.brick_dims;
    return (u32(stored.z) * d.y + u32(stored.y)) * d.z + u32(stored.x);
}

// Point a lane's ray from `origin` along `dir`: the stretch of it inside the
// box, and a fresh optical depth to the first tentative collision. A ray
// that misses the box gets an empty stretch and leaves at its first step.
// Tiled, the ray starts from the same place in the stored tile (Far from the
// field, top of the file).
fn pt_aim(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
          origin: vec3<f32>, dir: vec3<f32>) {
    var start = origin;
    if (PERIODIC_DOMAIN) {
        start = wrap_to_domain(origin);
    }
    let span = pt_span(start, dir);
    let t0 = max(span.x, 0.0);
    (*ln).o = start;
    (*ln).d = dir;
    (*ln).t = t0;
    (*ln).t_end = select(t0, span.y, span.y > t0);
    (*ln).tau = mc_exponential(rng);
}

// Send the lane's shadow ray from `origin` to a point of the sun: `gain` is
// what the sample collects if the ray gets through, and `d_next` where the
// path goes afterwards (zero to end it).
fn pt_shadow(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
             origin: vec3<f32>, sun: vec3<f32>, gain: vec3<f32>,
             d_next: vec3<f32>) {
    pt_aim(ln, rng, origin, sun);
    (*ln).mode = PT_SHADOW;
    (*ln).pending = gain;
    (*ln).shadow_t = 1.0;
    (*ln).d_next = d_next;
    (*ln).air_kind = 0u;
    if (pp.haze_field > 0.5) {
        // The ray's first collision with the haze at its most.
        let t_haze = mc_air_distance(origin.z, sun.z, pp.haze,
                                     pp.haze_height, mc_exponential(rng));
        (*ln).air_t = bitcast<u32>(t_haze);
        if (t_haze <= (*ln).t) {
            (*ln).t_end = (*ln).t;
        } else {
            (*ln).t_end = min((*ln).t_end, t_haze);
        }
    }
}

// The shadow ray of a scattering at `here`, in the cloud: sent as pt_shadow
// sends it, or, under the sun's roulette (top of the file), sent with the
// chance the guide gives it and the reciprocal as its weight. When it is not
// sent the path goes straight on.
fn pt_light(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
            here: vec3<f32>, sun: vec3<f32>, gain: vec3<f32>,
            d_next: vec3<f32>) {
    var weight = 1.0;
    if (pp.sun_roulette > 0.0) {
        let tau = pt_sun_tau[pt_brick_index(pt_stored(pt_brick(here)))];
        // The shadow ray's own optical depth is scaled; so is the guide's.
        let wanted = exp(-pp.shadow_scale * tau) / pp.sun_roulette;
        if (wanted < 1.0) {
            // mc_rand is a multiple of 2^-24, so the chance a comparison
            // with it really gives is one too: the wanted chance rounded
            // up to the next, and never none. The weight is that chance's
            // reciprocal, exactly, and at most 2^24.
            let chance = max(ceil(wanted * 16777216.0), 1.0) * MC_INV_2P24;
            if (mc_rand(rng) >= chance) {
                if (dot(d_next, d_next) > 0.0) {
                    pt_path(ln, rng, here, d_next);
                } else {
                    (*ln).mode = PT_END;
                }
                return;
            }
            weight = 1.0 / chance;
        }
    }
    pt_shadow(ln, rng, here, sun, gain, d_next);
    (*ln).shadow_t = weight;
}

// --- the air --------------------------------------------------------------------

// The haze's extinction at p as a share of pp.haze exp(-z / height).
fn pt_haze_share(p: vec3<f32>) -> f32 {
    if (pp.haze_field < 0.5) {
        return 1.0;
    }
    var f = (wrap_to_domain(p) - u.bmin) / (u.bmax - u.bmin);
    if (UNEVEN_LEVELS) {
        // The share is stored on the field's levels.
        f.z = level_frac_z(p.z);
    }
    let at = vec3<f32>(f.z, f.y, f.x);
    if (PERIODIC_DOMAIN) {
        return textureSampleLevel(pt_haze, vol_wrap_samp, at, 0.0).r;
    }
    return textureSampleLevel(pt_haze, vol_samp, at, 0.0).r;
}

// The air's transmittance from p toward the sun, in direction `sun`: the
// molecules', and the haze's where it has a closed form (under
// pp.haze_field the shadow ray tracks the haze itself).
fn pt_air_to_sun(p: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let molecules = mc_air_mass(p.z, sun.z, pp.rayleigh_height, MC_FAR);
    var haze = 0.0;
    if (pp.haze_field < 0.5) {
        haze = pp.haze * mc_air_mass(p.z, sun.z, pp.haze_height, MC_FAR);
    }
    return exp(-(pp.rayleigh * molecules + vec3<f32>(haze)));
}

// The distance along the lane's ray to its next scattering in air, for the
// molecules (in a channel chosen by the path's throughput, transport.wgsl's
// Colour) and for the haze, the nearer taken and kept in the lane with which
// it is.
fn pt_air_ahead(ln: ptr<function, Lane>,
                rng: ptr<function, vec4<u32>>) -> f32 {
    let channel = mc_pick((*ln).thr, mc_rand(rng));
    let t_molecules = mc_air_distance(
        (*ln).o.z, (*ln).d.z, pp.rayleigh[channel], pp.rayleigh_height,
        mc_exponential(rng));
    let t_haze = mc_air_distance((*ln).o.z, (*ln).d.z, pp.haze,
                                 pp.haze_height, mc_exponential(rng));
    let t_air = min(t_molecules, t_haze);
    (*ln).air_t = bitcast<u32>(t_air);
    (*ln).air_kind = select(1u, 2u, t_haze < t_molecules);
    return t_air;
}

// Start the path's ray from `origin` along `dir`. The distance to its next
// scattering in air is drawn here, for the molecules (in a channel chosen by
// the path's throughput, transport.wgsl's Colour) and for the haze, the
// nearer taken; a ray that would reach it inside the box ends its stretch
// there. The path's throughput must be set before this is called.
fn pt_path(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
           origin: vec3<f32>, dir: vec3<f32>) {
    pt_aim(ln, rng, origin, dir);
    (*ln).mode = PT_PATH;
    var t_air = pt_air_ahead(ln, rng);
    // A ray that comes to the box only far along it, and that the air lets
    // through to there, starts again where it enters (Far from the field,
    // top of the file): the stretch to there is weighed as a stretch the
    // molecules let through, and the air's distance is drawn afresh.
    if (t_air > (*ln).t && (*ln).t > PT_FAR_ENTRY_M
        && (*ln).t_end > (*ln).t) {
        (*ln).thr = mc_molecule_weight(
            (*ln).thr, pp.rayleigh,
            mc_air_mass((*ln).o.z, dir.z, pp.rayleigh_height, (*ln).t),
            false);
        pt_aim(ln, rng, (*ln).o + dir * (*ln).t, dir);
        t_air = pt_air_ahead(ln, rng);
    }
    if (t_air <= (*ln).t) {
        (*ln).t_end = (*ln).t;
    } else {
        (*ln).t_end = min((*ln).t_end, t_air);
    }
}

// Throughput roulette, on whether the path goes on from a scattering (its
// shadow ray is sent either way). A path whose largest weight has fallen
// under the threshold (one that came off the sea, one aimed at the sun, or
// one tens of thousands of scatterings deep) goes on with the matching
// probability at the threshold's weight, or ends: the same mean for a
// fraction of the walking.
fn pt_goes_on(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>) -> bool {
    let weight = max(max((*ln).thr.x, (*ln).thr.y), (*ln).thr.z);
    if (weight >= pp.weight_roulette) {
        return true;
    }
    let goes_on = mc_rand(rng) * pp.weight_roulette < weight;
    (*ln).thr = (*ln).thr * (pp.weight_roulette / weight);
    return goes_on;
}

// A scattering in air where the path's ray ends, by the molecules or by the
// haze (air_kind 1 or 2). As in cloud, one shadow ray to the sun, then a new
// direction from the scatterer's phase function.
fn pt_scatter_in_air(ln: ptr<function, Lane>,
                     rng: ptr<function, vec4<u32>>) {
    let here = (*ln).o + (*ln).d * bitcast<f32>((*ln).air_t);
    let sun = pt_sun_direction(rng);
    let mu = dot((*ln).d, sun);
    let molecules = (*ln).air_kind == 1u;
    var phase: f32;
    if (molecules) {
        phase = mc_rayleigh(mu);
    } else {
        (*ln).thr = (*ln).thr * pp.haze_albedo;
        phase = mc_hg(mu, pp.haze_g);
    }
    (*ln).depth = (*ln).depth + 1u;
    let gain = (*ln).thr * phase * pp.sun_irradiance
             * pt_air_to_sun(here, sun);
    var d_next = vec3<f32>(0.0);
    if (pt_goes_on(ln, rng)) {
        let xi = mc_rand(rng);
        var turn: f32;
        if (molecules) {
            turn = mc_rayleigh_sample(xi);
        } else {
            turn = mc_hg_sample(xi, pp.haze_g);
        }
        d_next = mc_about((*ln).d, turn, MC_TWO_PI * mc_rand(rng));
    }
    pt_shadow(ln, rng, here, sun, gain, d_next);
    if (pp.air_unshadowed > 0.5) {
        (*ln).air_kind = 3u;
    }
}

// --- the sea --------------------------------------------------------------------

// Water's refractive index across the visible, one for every channel: 1.34,
// sea water's at 20 C (Mobley 1994, Light and Water), which changes by under
// 1% from 450 to 650 nm. Its reflectance at normal incidence,
// ((n - 1) / (n + 1))^2. The slope variance of the whole wave tile
// (ocean.wgsl's fif_slope_variance at its last level).
const PT_WATER_N: f32 = 1.34;
const PT_SEA_F0: f32 = 0.0211118;
const PT_SEA_TILE_VARIANCE: f32 = 0.009703;
// The share of paths that go on from the sea by reflection off a facet; the
// rest go on from the water below it.
const PT_SEA_REFLECT_SHARE: f32 = 0.9;

// What the body of the water sends back, per channel, of light that crosses
// the surface on the way in at cosine c_in to the vertical and on the way out
// at c_out: u.water_reflectance at normal incidence, and less toward grazing
// by what the surface reflects instead, each way. Over pi it is the body's
// BRDF. Its light crosses the mean surface, so the cosines are to the
// vertical and not to the wave tile's normal.
fn pt_sea_body(c_in: f32, c_out: f32) -> vec3<f32> {
    return u.water_reflectance * (1.0 - mc_fresnel(c_in, PT_WATER_N))
         * (1.0 - mc_fresnel(c_out, PT_WATER_N)) / (1.0 - PT_SEA_F0);
}

// The path's ray meets the sea, t_sea along it. One shadow ray to the sun,
// lighting the facets that face halfway between it and the viewer and the
// water's body; then the path goes on off a facet drawn from the slopes'
// distribution, or out of the water.
fn pt_meet_sea(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
               t_sea: f32) {
    let at_sea = (*ln).o + (*ln).d * t_sea;
    let sun = pt_sun_direction(rng);
    // The mean normal of the ray's footprint: a camera ray's is its
    // pixel's; any later ray's is taken wide, the whole tile, the same
    // anywhere. A camera ray's own origin may have been moved (pt_aim,
    // pt_path), so where it meets the sea, and how far that is, are
    // reckoned from the camera, as the march reckons them.
    var lod = u.tile_max_lod;
    var tile_xy = at_sea.xy;
    if ((*ln).depth == 0u) {
        let t_camera = (u.surface_z - u.cam_origin.z) / (*ln).d.z;
        tile_xy = u.cam_origin.xy + (*ln).d.xy * t_camera;
        lod = clamp(log2(max(t_camera * pp.pixel_angle / u.tile_cell, 1.0)),
                    0.0, u.tile_max_lod);
    }
    let toward = -(*ln).d;
    var normal = ocean_wave_normal_mipped(tile_xy, lod);
    if (dot(normal, toward) <= 1e-3) {
        normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    let alpha2 = max(pp.sea_alpha2 - (PT_SEA_TILE_VARIANCE
                                      - fif_slope_variance_removed(lod)), 1e-4);
    let n_out = max(dot(normal, toward), 1e-3);
    let seen = mc_facets_visible(n_out, alpha2);
    let up_out = max(toward.z, 0.0);
    let up_sun = max(sun.z, 0.0);
    var lit = pt_sea_body(up_sun, up_out) / MC_PI * up_sun;
    let n_sun = dot(normal, sun);
    if (n_sun > 0.0) {
        // @domain: the sum of two unit vectors less than 180 degrees apart (both above the surface)
        let half = normalize(toward + sun);
        let n_half = max(dot(normal, half), 1e-4);
        lit = lit + vec3<f32>(mc_fresnel(dot(toward, half), PT_WATER_N)
                              * mc_beckmann(n_half, alpha2) * seen
                              * mc_facets_visible(n_sun, alpha2)
                              / (4.0 * n_out));
    }
    let gain = (*ln).thr * pp.sun_irradiance * lit
             * pt_air_to_sun(at_sea, sun);
    var d_next = vec3<f32>(0.0);
    if (mc_rand(rng) < PT_SEA_REFLECT_SHARE) {
        let facet = mc_beckmann_sample(normal, alpha2, rng);
        let out_facet = dot(toward, facet);
        let onward = 2.0 * out_facet * facet - toward;
        let n_on = dot(normal, onward);
        if (out_facet > 0.0 && n_on > 0.0 && onward.z > 1e-4) {
            (*ln).thr = (*ln).thr
                * (mc_fresnel(out_facet, PT_WATER_N) * seen
                   * mc_facets_visible(n_on, alpha2) * out_facet
                   / (n_out * max(dot(normal, facet), 1e-4)
                      * PT_SEA_REFLECT_SHARE));
            // @domain: the reflection of a unit vector in a unit facet normal
            d_next = normalize(onward);
        }
    } else {
        // Out of the water, cosine-weighted about the vertical: the body's
        // value over pi, times the cosine, over the density cos / pi.
        d_next = mc_about(vec3<f32>(0.0, 0.0, 1.0),
                          1.0 - sqrt(max(mc_rand(rng), 0.0)),
                          MC_TWO_PI * mc_rand(rng));
        (*ln).thr = (*ln).thr * pt_sea_body(d_next.z, up_out)
                  / (1.0 - PT_SEA_REFLECT_SHARE);
    }
    (*ln).depth = (*ln).depth + 1u;
    pt_shadow(ln, rng, at_sea, sun, gain, d_next);
}

// Add a 64-bit amount, as two words, to the film's sum at word `at`.
fn pt_add(at: u32, low: u32, high: u32) {
    let before = atomicAdd(&pt_film[at], low);
    // The low word wrapped if it ended below where it started.
    let carry = select(0u, 1u, before + low < before);
    if (high + carry > 0u) {
        atomicAdd(&pt_film[at + 1u], high + carry);
    }
}

// Add a non-negative value to the sum at word `at`, in fixed point with
// `units` (a power of two, at most 2^32) to the unit. The value is split at
// 2^32 / units: both halves are exact in float32.
fn pt_add_value(at: u32, value: f32, units: f32) {
    // A value that is not a number adds nothing (the comparison is false).
    let v = min(select(0.0, value, value >= 0.0), 1e9);
    let split = PT_2P32 / units;
    let high = floor(v / split);
    let low = min((v - high * split) * units, 4294967040.0);
    pt_add(at, u32(low), u32(high));
}

// Add a squared luminance to the film's 96-bit sum at word `at`, three
// words low first, in units of 2^-30 (PT_SQUARE_UNITS). The value is split
// where the words meet, at 2^2 and 2^34: each part is exact in float32,
// since the split only divides the 24 bits a float32 has.
fn pt_add_square(at: u32, value: f32) {
    // A value that is not a number adds nothing (the comparison is false).
    let v = min(select(0.0, value, value >= 0.0), PT_SQUARE_MOST);
    let top = floor(v / 17179869184.0);                     // 2^34
    let rest = v - top * 17179869184.0;
    let mid = floor(rest / 4.0);
    let low = u32(min((rest - mid * 4.0) * PT_SQUARE_UNITS, 4294967040.0));
    let before = atomicAdd(&pt_film[at], low);
    // The low word wrapped if it ended below where it started. mid is at
    // most 2^32 - 2^8 (rest is a float32 below 2^34), so the carry does not
    // wrap it.
    let middle = u32(mid) + select(0u, 1u, before + low < before);
    var high = u32(top);
    if (middle > 0u) {
        let was = atomicAdd(&pt_film[at + 1u], middle);
        high = high + select(0u, 1u, was + middle < was);
    }
    if (high > 0u) {
        atomicAdd(&pt_film[at + 2u], high);
    }
}

// Add a finished sample to its pixel.
fn pt_deposit(pixel: u32, radiance: vec3<f32>) {
    let at = pixel * PT_PIXEL_WORDS;
    pt_add_value(at, radiance.x, PT_RADIANCE_UNITS);
    pt_add_value(at + 2u, radiance.y, PT_RADIANCE_UNITS);
    pt_add_value(at + 4u, radiance.z, PT_RADIANCE_UNITS);
    let lum = dot(radiance, PT_LUM);
    pt_add_square(at + 6u, lum * lum);
    atomicAdd(&pt_film[at + 9u], 1u);
    atomicAdd(&pt_status.samples, 1u);
}

// Keep the round's first violation of a majorant: the point read, the field
// there and the majorant, the ray (origin, direction, the distance it had
// reached before the tracker step and the step's end), the brick as stored
// (z, y, x), the lane's mode and pixel.
fn pt_record_violation(ln: Lane, here: vec3<f32>, sigma: f32, majorant: f32,
                       t_before: f32, t_exit: f32, stored: vec3<i32>) {
    if (atomicAdd(&pt_status.violations, 1u) != 0u) {
        return;
    }
    pt_status.violation[0] = here.x;
    pt_status.violation[1] = here.y;
    pt_status.violation[2] = here.z;
    pt_status.violation[3] = sigma;
    pt_status.violation[4] = majorant;
    pt_status.violation[5] = ln.o.x;
    pt_status.violation[6] = ln.o.y;
    pt_status.violation[7] = ln.o.z;
    pt_status.violation[8] = ln.d.x;
    pt_status.violation[9] = ln.d.y;
    pt_status.violation[10] = ln.d.z;
    pt_status.violation[11] = t_before;
    pt_status.violation[12] = ln.t;
    pt_status.violation[13] = t_exit;
    pt_status.violation[14] = f32(stored.x);
    pt_status.violation[15] = f32(stored.y);
    pt_status.violation[16] = f32(stored.z);
    pt_status.violation[17] = f32(ln.mode);
    pt_status.violation[18] = f32(ln.pixel);
    pt_status.violation[19] = f32(ln.depth);
}

// Add a lane's counts since its last report to its pixel.
fn pt_count(pixel: u32, scatterings: u32, path_tentatives: u32,
            shadow_tentatives: u32, violations: u32) {
    let at = pixel * PT_PIXEL_WORDS;
    if (scatterings > 0u) {
        pt_add(at + 10u, scatterings, 0u);
    }
    if (path_tentatives > 0u) {
        pt_add(at + 12u, path_tentatives, 0u);
    }
    if (shadow_tentatives > 0u) {
        pt_add(at + 14u, shadow_tentatives, 0u);
    }
    if (violations > 0u) {
        atomicAdd(&pt_film[at + 16u], violations);
    }
}

// --- the step -------------------------------------------------------------------

@compute @workgroup_size(64)
fn pt_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    if (lane >= arrayLength(&pt_lanes)) {
        return;
    }
    var ln = pt_lanes[lane];
    if (ln.mode == PT_DONE) {
        return;
    }
    var rng = ln.rng;
    var scatterings = 0u;
    var path_tentatives = 0u;
    var shadow_tentatives = 0u;
    var violations = 0u;
    let dims = vec3<i32>(pp.brick_dims);

    var taken = 0u;
    for (var n = 0u; n < pp.steps; n = n + 1u) {
        // --- the event the lane is at, if it is at one ----------------------
        if (ln.mode == PT_SCATTER) {
            let here = ln.o + ln.d * ln.t;
            let first_event = ln.depth == 0u;
            ln.depth = ln.depth + 1u;
            // The stretch through the molecules that ends here. First, while
            // the throughput is the one its length was drawn under.
            ln.thr = mc_molecule_weight(
                ln.thr, pp.rayleigh,
                mc_air_mass(ln.o.z, ln.d.z, pp.rayleigh_height, ln.t), false);
            // What scatters here is liquid and ice in the proportion of their
            // extinction.
            var ice = 0.0;
            if (pt_has_ice()) {
                ice = clamp(ice_fraction_at(here), 0.0, 1.0);
            }
            // The sunlight it scatters toward the path, per channel: each
            // kind's albedo times its phase function, in that proportion.
            // Toward the sun the function is the whole one at a camera ray's
            // first scattering and the rest alone anywhere else, where the
            // peak's light comes by the shadow rays (top of the file).
            let sun = pt_sun_direction(&rng);
            let turn = mc_one_minus_dot(ln.d, sun);
            let rest = !first_event && pp.peak_share > 0.0;
            var phase: vec3<f32>;
            if (rest) {
                phase = (1.0 - pp.peak_share) * mc_phase_eval(PT_LIQUID_REST, turn);
            } else {
                phase = mc_phase_eval(PT_LIQUID, turn);
            }
            phase = phase * pp.liquid_albedo;
            if (pt_has_ice()) {
                var ice_phase: vec3<f32>;
                if (rest) {
                    ice_phase = (1.0 - pp.peak_share)
                              * mc_phase_eval(PT_ICE_REST, turn);
                } else {
                    ice_phase = mc_phase_eval(PT_ICE, turn);
                }
                phase = mix(phase, ice_phase * pp.ice_albedo, ice);
            }
            let gain = ln.thr * phase * pp.sun_irradiance
                     * pt_air_to_sun(here, sun);

            // The path goes on from one kind of scatterer, chosen by the same
            // proportion, and takes its albedo.
            let table = select(PT_LIQUID, PT_ICE, mc_rand(&rng) < ice);
            ln.thr = ln.thr * select(pp.liquid_albedo, pp.ice_albedo,
                                     table == PT_ICE);

            var d_next = vec3<f32>(0.0);
            if (pt_goes_on(&ln, &rng)) {
                // The new direction, from that kind's phase function in one
                // channel, chosen by the throughput (transport.wgsl, Colour);
                // each channel then takes its own function's value over the
                // density the direction was drawn with. It is drawn about the
                // direction the path came by, or, a share pp.aim of the time,
                // about the direction of the sun: sunlight that the forward
                // peak has turned by a degree lies in a narrow glow about the
                // sun's direction everywhere in the cloud, and only a path
                // heading into that glow collects it at its next scattering.
                // Left to the phase function, a path heads there once in ten
                // thousand scatterings and that one sample carries the light of
                // ten thousand. A path sent at the sun carries a small weight
                // into the large value it meets there; the mean is unchanged.
                let channel = mc_pick(ln.thr, mc_rand(&rng));
                let at_sun = pp.aim > 0.0 && mc_rand(&rng) < pp.aim;
                let about = select(ln.d, u.sun_dir, at_sun);
                let drawn = mc_phase_sample(table, channel, &rng);
                d_next = mc_about(about, drawn.x, MC_TWO_PI * mc_rand(&rng));
                var by_path = drawn.yzw;
                var density = mc_choice_density(ln.thr, by_path);
                if (pp.aim > 0.0) {
                    var by_sun = drawn.yzw;
                    if (at_sun) {
                        by_path = mc_phase_eval(table,
                                                mc_one_minus_dot(d_next, ln.d));
                    } else {
                        by_sun = mc_phase_eval(table,
                                               mc_one_minus_dot(d_next, u.sun_dir));
                    }
                    density = mix(mc_choice_density(ln.thr, by_path),
                                  mc_choice_density(ln.thr, by_sun), pp.aim);
                }
                ln.thr = ln.thr * by_path / max(density, 1e-30);
            }
            pt_light(&ln, &rng, here, sun, gain, d_next);
        } else if ((ln.mode == PT_PATH || ln.mode == PT_SHADOW)
                   && ln.t >= ln.t_end) {
            // The ray has left the box.
            if (ln.mode == PT_SHADOW && pp.haze_field > 0.5
                && ln.shadow_t > 0.0 && bitcast<f32>(ln.air_t) < MC_FAR) {
                // A collision with the haze at its most: the weight takes
                // the chance it was no collision, and the ray goes on from
                // where it has walked to, as far as the next one.
                let t_haze = bitcast<f32>(ln.air_t);
                let at = ln.o + ln.d * t_haze;
                ln.shadow_t = ln.shadow_t * (1.0 - pt_haze_share(at));
                let next = min(t_haze + mc_air_distance(
                    at.z, ln.d.z, pp.haze, pp.haze_height,
                    mc_exponential(&rng)), MC_FAR);
                ln.air_t = bitcast<u32>(next);
                let span = pt_span(ln.o, ln.d);
                let t0 = max(span.x, 0.0);
                let whole = select(t0, span.y, span.y > t0);
                ln.t_end = max(ln.t, min(whole, next));
            } else if (ln.mode == PT_SHADOW) {
                // It reached the sun with weight shadow_t. The path goes on
                // from the same point, or ends there.
                ln.radiance = ln.radiance + ln.pending * ln.shadow_t;
                if (dot(ln.d_next, ln.d_next) > 0.0) {
                    pt_path(&ln, &rng, ln.o, ln.d_next);
                } else {
                    ln.mode = PT_END;
                }
            } else {
                // The path's ray, at the end of its stretch. The floor, if
                // the ray goes down to it.
                var t_floor = MC_FAR;
                if (ln.d.z < 0.0) {
                    t_floor = max((u.surface_z - ln.o.z) / ln.d.z, 0.0);
                }
                // Whether the ray scatters in air before it gets to the
                // floor or out of the atmosphere, and the stretch's weight
                // either way.
                let t_air = bitcast<f32>(ln.air_t);
                let in_air = t_air < t_floor;
                ln.thr = mc_molecule_weight(
                    ln.thr, pp.rayleigh,
                    mc_air_mass(ln.o.z, ln.d.z, pp.rayleigh_height,
                                min(t_air, t_floor)),
                    in_air && ln.air_kind == 1u);
                var no_haze = false;
                if (in_air && ln.air_kind == 2u && pp.haze_field > 0.5) {
                    no_haze = mc_rand(&rng) >= pt_haze_share(
                        ln.o + ln.d * t_air);
                }
                if (no_haze) {
                    // Less haze here than the most it was drawn from, and
                    // this time none: the path goes on as it was going.
                    pt_path(&ln, &rng, ln.o + ln.d * t_air, ln.d);
                } else if (in_air) {
                    pt_scatter_in_air(&ln, &rng);
                } else if (u.surface_enabled > 0.5 && t_floor <= pp.sea_range) {
                    pt_meet_sea(&ln, &rng, t_floor);
                } else {
                    // The ray leaves the scene. The sun's disc, for a path
                    // that has not scattered (a scattered one has had its
                    // shadow rays).
                    ln.radiance = ln.radiance + ln.thr * pp.escape;
                    if (ln.depth == 0u && pt_in_sun(ln.d)) {
                        ln.radiance = ln.radiance + ln.thr * pp.sun_irradiance
                                    / pt_sun_solid_angle();
                    }
                    ln.mode = PT_END;
                }
            }
        }
        if (ln.mode == PT_END) {
            // The sample is finished: it and its counts go to its pixel.
            pt_deposit(ln.pixel, ln.radiance);
            pt_count(ln.pixel, scatterings, path_tentatives,
                     shadow_tentatives, violations);
            scatterings = 0u;
            path_tentatives = 0u;
            shadow_tentatives = 0u;
            violations = 0u;
            ln.mode = PT_NEW;
        }
        if (ln.mode == PT_NEW) {
            // The next ticket, or none if the round's are gone.
            let ticket = atomicAdd(&pt_status.next, 1u);
            if (ticket >= pp.tickets) {
                ln.mode = PT_DONE;
                atomicAdd(&pt_status.done, 1u);
                break;
            }
            let pixels = pp.image_size.x * pp.image_size.y;
            ln.pixel = ticket % pixels;
            ln.sample_index = pp.sample_base + ticket / pixels;
            rng = mc_stream(ln.pixel, ln.sample_index, pp.seed);
            // A uniform point of the pixel, y = 0 at the top of the image.
            let corner = vec2<f32>(f32(ln.pixel % pp.image_size.x),
                                   f32(ln.pixel / pp.image_size.x));
            let at = corner + vec2<f32>(mc_rand(&rng), mc_rand(&rng));
            let tan_half_fov = u.tan_half_fov;
            let ndc_x = (2.0 * at.x / f32(pp.image_size.x) - 1.0)
                      * tan_half_fov;
            let ndc_y = (1.0 - 2.0 * at.y / f32(pp.image_size.y))
                      * tan_half_fov / u.aspect;
            // @domain: forward plus in-plane offsets of the camera's orthonormal basis
            let dir = normalize(u.cam_forward + ndc_x * u.cam_right
                                + ndc_y * u.cam_up);
            ln.thr = vec3<f32>(1.0);
            ln.radiance = vec3<f32>(0.0);
            ln.depth = 0u;
            pt_path(&ln, &rng, u.cam_origin, dir);
        }

        // --- the walk: tracker steps to the lane's next event ---------------
        for (var k = 0u; k < pp.walk; k = k + 1u) {
            if (ln.t >= ln.t_end
                || (ln.mode != PT_PATH && ln.mode != PT_SHADOW)) {
                break;
            }
            taken = taken + 1u;
            // One tracker step: to the next tentative collision, or to the face
            // of the brick the ray is in, whichever comes first.
            let inv = safe_inv_dir(ln.d);
            let ahead = ln.t + max(pp.nudge, ln.t * PT_ADVANCE);
            let probe = ln.o + ln.d * ahead;
            let cell = pt_brick(probe);
            var lo = u.bmin + vec3<f32>(cell) * pp.brick_size;
            var hi = lo + pp.brick_size;
            if (UNEVEN_LEVELS) {
                lo.z = pt_brick_face_z(cell.z);
                hi.z = pt_brick_face_z(cell.z + 1);
            }
            let ta = (lo - ln.o) * inv;
            let tb = (hi - ln.o) * inv;
            let leave = max(ta, tb);
            // Never behind the probe: a ray grazing a face still moves on.
            let t_exit = min(max(min(min(leave.x, leave.y), leave.z), ahead),
                             ln.t_end);
            let majorant = pt_majorant[pt_brick_index(pt_stored(cell))];
            if (majorant <= 0.0) {
                // Empty, and so is everything within -majorant bricks of it:
                // the ray goes to where it leaves that cube. Nothing is sampled
                // on the way, so no sample changes.
                let margin = -majorant * pp.brick_size;
                var skip_lo = lo - margin;
                var skip_hi = hi + margin;
                if (UNEVEN_LEVELS) {
                    let reach = i32(-majorant);
                    skip_lo.z = pt_brick_face_z(cell.z - reach);
                    skip_hi.z = pt_brick_face_z(cell.z + 1 + reach);
                }
                let ca = (skip_lo - ln.o) * inv;
                let cb = (skip_hi - ln.o) * inv;
                let out = max(ca, cb);
                ln.t = min(max(min(min(out.x, out.y), out.z), ahead),
                           ln.t_end);
                continue;
            }
            // A shadow ray's optical depth is scaled (the forward peak, top of
            // the file). The field and its majorant scale together, so the
            // collisions are spaced further apart and a collision's chance of
            // being real is unchanged.
            let rate = majorant * select(1.0, pp.shadow_scale,
                                         ln.mode == PT_SHADOW);
            let room = (t_exit - ln.t) * rate;
            if (room < ln.tau) {
                ln.tau = ln.tau - room;
                ln.t = t_exit;
                continue;
            }
            let t_before = ln.t;
            ln.t = ln.t + ln.tau / rate;
            let here = ln.o + ln.d * ln.t;
            let sigma = sample_sigma(here);
            if (sigma > majorant) {
                violations = violations + 1u;
                pt_record_violation(ln, here, sigma, majorant, t_before,
                                    t_exit, pt_stored(cell));
            }
            ln.tau = mc_exponential(&rng);

            if (ln.mode == PT_SHADOW) {
                // Ratio tracking: each tentative collision multiplies the
                // weight by the chance it was not a real one. Below the
                // roulette threshold the ray is ended, or kept at the threshold
                // with the matching probability, so the weight's mean is kept.
                shadow_tentatives = shadow_tentatives + 1u;
                if (ln.air_kind != 3u) {
                    ln.shadow_t = ln.shadow_t
                                * max(1.0 - sigma / majorant, 0.0);
                }
                if (ln.shadow_t < pp.shadow_roulette) {
                    if (mc_rand(&rng) * pp.shadow_roulette < ln.shadow_t) {
                        ln.shadow_t = pp.shadow_roulette;
                    } else {
                        ln.shadow_t = 0.0;
                        ln.t = ln.t_end;
                    }
                }
                continue;
            }

            path_tentatives = path_tentatives + 1u;
            if (mc_rand(&rng) * majorant >= sigma) {
                continue;
            }
            // A real collision: the path scatters here, at its next event.
            scatterings = scatterings + 1u;
            ln.mode = PT_SCATTER;
            break;
        }
    }

    ln.rng = rng;
    pt_lanes[lane] = ln;
    let steps_before = atomicAdd(&pt_status.steps_low, taken);
    if (steps_before + taken < steps_before) {
        atomicAdd(&pt_status.steps_high, 1u);
    }
    // The counts of the sample in flight, so far. (A lane that has just
    // found the tickets gone has none: its last sample reported its own.)
    pt_count(ln.pixel, scatterings, path_tentatives, shadow_tentatives,
             violations);
}

// --- the sun's roulette's guide ----------------------------------------------

// The optical depth from each corner of the brick grid toward the sun's
// centre, to the edge of the box: the field summed at the midpoints of
// equal steps of about pp.guide_step. The host takes each brick's least
// corner (binding 8). It is a guide and no more: an error in it costs noise
// and never the mean.
@compute @workgroup_size(64)
fn pt_guide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x + gid.y * PT_GUIDE_ROW;
    if (gid.x >= PT_GUIDE_ROW || index >= arrayLength(&pt_guide_out)) {
        return;
    }
    // Corners are one more than the bricks along an axis; centres as many.
    let nx = pp.brick_dims.x + 1u - pp.guide_centres;
    let ny = pp.brick_dims.y + 1u - pp.guide_centres;
    let corner = vec3<u32>(index % nx, (index / nx) % ny, index / (nx * ny));
    // The last bricks of an axis may overhang the box.
    var origin = min(u.bmin + (vec3<f32>(corner)
                               + 0.5 * f32(pp.guide_centres)) * pp.brick_size,
                     u.bmax);
    if (UNEVEN_LEVELS) {
        origin.z = min(level_height(
            (f32(corner.z) + 0.5 * f32(pp.guide_centres))
            * f32(pp.brick_voxels) - 0.5), u.bmax.z);
    }
    var far = max(pt_span(origin, u.sun_dir).y, 0.0);
    if (pp.guide_reach > 0.0) {
        far = min(far, pp.guide_reach);
    }
    let count = u32(ceil(far / pp.guide_step));
    let h = far / f32(max(count, 1u));
    var sum = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        sum = sum + sample_sigma(origin + u.sun_dir * ((f32(i) + 0.5) * h));
    }
    pt_guide_out[index] = sum * h;
}

// The guide per brick: the least of pt_guide's optical depths over the
// brick's eight corners (pp.guide_centres off), at pt_brick_index's element.
@compute @workgroup_size(64)
fn pt_guide_least(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x + gid.y * PT_GUIDE_ROW;
    let d = pp.brick_dims;
    if (gid.x >= PT_GUIDE_ROW || index >= d.x * d.y * d.z) {
        return;
    }
    let x = index / (d.y * d.z);
    let y = (index / d.z) % d.y;
    let z = index % d.z;
    let nx = d.x + 1u;
    let ny = d.y + 1u;
    var least = pt_guide_out[x + nx * (y + ny * z)];
    for (var k = 0u; k < 8u; k = k + 1u) {
        let c = vec3<u32>(x + (k & 1u), y + ((k >> 1u) & 1u),
                          z + ((k >> 2u) & 1u));
        least = min(least, pt_guide_out[c.x + nx * (c.y + ny * c.z)]);
    }
    pt_guide_least_out[index] = least;
}

// --- the tail ------------------------------------------------------------------

// Move a lane that is still in flight to the next free place of the second
// buffer. The host zeroes the count first, and afterwards steps the second
// buffer's first `packed` lanes in place of the first buffer's. The order
// the lanes land in does not matter: nothing depends on which lane carries
// a sample.
@compute @workgroup_size(64)
fn pt_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    if (lane >= arrayLength(&pt_lanes) || pt_lanes[lane].mode == PT_DONE) {
        return;
    }
    let place = atomicAdd(&pt_status.packed, 1u);
    pt_lanes_to[place] = pt_lanes[lane];
}
