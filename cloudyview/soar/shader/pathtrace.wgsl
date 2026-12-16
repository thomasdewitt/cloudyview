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
//   - the sun, a uniform disc about u.sun_dir, of angular radius theta with
//     1 - cos(theta) = pp.sun_one_minus_cos, that delivers irradiance
//     pp.sun_irradiance on a plane facing it;
//   - the sky, a radiance table over the upper hemisphere (binding 5);
//   - the sea, where u.surface_enabled: a plane at u.surface_z, out to
//     pp.sea_range along a ray; a ray that would meet it farther off sees
//     the sky's horizon instead. It is matte, of reflectance
//     u.water_reflectance; or, with pp.sea_alpha2 > 0, water with waves:
//     the march's wave tile gives the mean normal of what a ray's
//     footprint covers, the slopes it does not resolve are a Beckmann
//     distribution of facets (total mean square slope pp.sea_alpha2, less
//     what the tile's normal already shows), each facet reflects by
//     Fresnel's law for water, and what goes into the water comes back as
//     the matte term. The sun lights it through a shadow ray as it lights
//     a scattering in cloud; the sky and the clouds reach it by the path's
//     reflection.
//
// The estimator. A path starts at the camera and is followed until it leaves
// the scene. Free paths are sampled by delta tracking against a majorant per
// brick of voxels (binding 1), so the collisions that cost a field read are
// as few as the field's own contrast allows. At every scattering event one
// shadow ray is sent to a point of the sun's disc, its transmittance
// estimated by ratio tracking on the same bricks. The sky is never sampled:
// a path collects it when it leaves upward, which costs nothing and has no
// shadow ray to lose. Nothing is counted twice, because the sun's disc is
// added on leaving only to a path that has not scattered.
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
// The tiled field. Under PERIODIC_DOMAIN the field repeats without end
// along x and y, as the march's does: a ray leaves the cloud by the top or
// the floor of the box only (or after PERIODIC_MAX_RANGE_M, where the tiles
// are taken to stop), a brick is found by its place in the endless grid and
// read by that place wrapped into the one that is stored, and the host
// makes the majorants and the empty reaches across the seams.
//
// The air. With pp.rayleigh_height > 0 the air is in the scene and the sky
// table is not: two scatterers whose extinction falls off exponentially with
// height above z = 0, the molecules (Rayleigh's phase function, no
// absorption, an extinction per colour channel) and the haze (Henyey and
// Greenstein's, one extinction for all channels). They fill everything
// above the sea, not the box alone, so the sun's irradiance is then the one
// above the atmosphere, the sky is what the paths find by scattering in the
// air, and a path that leaves upward finds nothing. Because the air's
// optical depth along a straight ray has a closed form, a path's distance to
// its next scattering in air is drawn from that form when its ray starts and
// the walk through the bricks is untouched: the ray's stretch is cut short
// at that distance if it falls inside the box. The molecules' extinction
// differs by channel, so the distance is drawn for one channel chosen by the
// path's throughput, and the path's throughput takes, per channel, what the
// stretch really transmits (times the channel's extinction, at a scattering
// by the molecules) over the mean of the same under that choice
// (transport.wgsl's mc_molecule_weight). A shadow ray does not scatter in
// air; what it would collect is multiplied by the air's transmittance
// toward the sun, per channel.
//
// The haze by a field. With pp.haze_field on, the haze is not the same at
// every height's every point: binding 15 holds, over the box, its extinction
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
    // total mean square slope (0 for the matte sea), and the angle a pixel
    // spans (radians), which sets how much of the wave tile a camera ray's
    // footprint averages.
    guide_centres: u32,
    guide_reach: f32,
    sea_alpha2: f32,
    pixel_angle: f32,
    // The air (top of the file): the molecules' extinction at z = 0 per
    // channel (m^-1) and its scale height (m; 0 for no air at all). Then
    // the haze's extinction at z = 0 (m^-1), its scale height (m), its
    // single-scattering albedo and its phase function's g.
    rayleigh: vec3<f32>,
    rayleigh_height: f32,
    haze: f32,
    haze_height: f32,
    haze_albedo: f32,
    haze_g: f32,
    // Above 0.5: the haze follows the field at binding 15 (top of the
    // file). Above 0.5, for a test: the sun lights a scattering in air as if
    // no cloud stood in its way. Then two spares.
    haze_field: f32,
    air_unshadowed: f32,
    spare0: f32,
    spare1: f32,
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
// A sum is 64 bits in two words, low then high.
//   0-1, 2-3, 4-5   red, green, blue radiance, in units of 2^-28
//   6-7             squared luminance, in units of 2^-30 (for the noise
//                   map; a sample brighter than 100 counts as 100, which
//                   only a pixel showing the sun's disc reaches)
//   8               samples
//   9-10            scattering events
//   11-12           tentative collisions on path rays
//   13-14           tentative collisions on shadow rays
//   15              tentative collisions where the field exceeded its
//                   brick's majorant. It must stay zero: one means the
//                   majorant grid does not bound the field the texture
//                   holds.
// Integers because a sum of many thousand float32 terms loses the small
// ones, and because integer addition is the same in any order.
const PT_PIXEL_WORDS: u32 = 16u;
const PT_RADIANCE_UNITS: f32 = 268435456.0;     // 2^28
const PT_SQUARE_UNITS: f32 = 1073741824.0;      // 2^30
const PT_2P32: f32 = 4294967296.0;
const PT_SQUARE_CAP: f32 = 1e4;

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
};

@group(2) @binding(0) var<uniform> pp: PathParams;
// The majorant of each brick (m^-1), stored like the field: width = z,
// height = y, depth = x. Read with textureLoad only. An empty brick holds
// zero or less: minus the number of bricks beyond it, in every direction,
// that are empty too (bricks outside the grid counting as empty), so a ray
// in it can cross that whole cube of bricks in one step.
@group(2) @binding(1) var pt_majorant: texture_3d<f32>;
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
// The sky's radiance over the upper hemisphere: u is azimuth / 2 pi, the
// azimuth measured from +y toward +x, texel centres at (j + 0.5) / width; v
// runs from the horizon (the first row's centre) to the zenith (the last's).
@group(2) @binding(5) var pt_sky: texture_2d<f32>;
// Bilinear; repeat in u, clamp in v.
@group(2) @binding(6) var pt_sky_samp: sampler;
@group(2) @binding(7) var<storage, read_write> pt_status: PathStatus;
// The sun's roulette's guide: per brick, stored like the majorants, an
// optical depth (unscaled) from the brick toward the sun's centre to the
// edge of the box: the least over the brick's eight corners, so that a
// scattering anywhere in the brick is rarely much better lit than the guide
// says. Read only where pp.sun_roulette > 0.
@group(2) @binding(8) var pt_sun_tau: texture_3d<f32>;
// pt_guide's output: the optical depth toward the sun from each corner of
// the brick grid, corner (i, j, k) at i + nx (j + ny k), nx and ny the
// corners along x and y (one more than the bricks).
@group(2) @binding(9) var<storage, read_write> pt_guide_out: array<f32>;
// Where pt_pack moves the lanes still in flight.
@group(2) @binding(10) var<storage, read_write> pt_lanes_to: array<Lane>;
// The haze's share of its most, over the box, stored like the field
// (width = z, height = y, depth = x). Read only where pp.haze_field is on.
@group(2) @binding(15) var pt_haze: texture_3d<f32>;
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

// The sky's radiance in direction d. Below the horizon it is the horizon's.
fn pt_sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(pt_sky, 0));
    let elevation = asin(clamp(d.z, 0.0, 1.0));
    let row = elevation / (0.5 * MC_PI) * (dims.y - 1.0);
    let uv = vec2<f32>(atan2(d.x, d.y) / MC_TWO_PI, (row + 0.5) / dims.y);
    return textureSampleLevel(pt_sky, pt_sky_samp, uv, 0.0).rgb;
}

// Point a lane's ray from `origin` along `dir`: the stretch of it inside the
// box, and a fresh optical depth to the first tentative collision. A ray
// that misses the box gets an empty stretch and leaves at its first step.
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
    let cell = vec3<i32>(floor((p - u.bmin) / pp.brick_size));
    let inside = clamp(cell, vec3<i32>(0), dims - vec3<i32>(1));
    if (PERIODIC_DOMAIN) {
        return vec3<i32>(cell.xy, inside.z);
    }
    return inside;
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

fn pt_aim(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
          origin: vec3<f32>, dir: vec3<f32>) {
    let span = pt_span(origin, dir);
    let t0 = max(span.x, 0.0);
    (*ln).o = origin;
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
        let tau = textureLoad(pt_sun_tau, pt_stored(pt_brick(here)), 0).r;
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

fn pt_air() -> bool {
    return pp.rayleigh_height > 0.0;
}

// The haze's extinction at p as a share of pp.haze exp(-z / height).
fn pt_haze_share(p: vec3<f32>) -> f32 {
    if (pp.haze_field < 0.5) {
        return 1.0;
    }
    let f = (wrap_to_domain(p) - u.bmin) / (u.bmax - u.bmin);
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

// Start the path's ray from `origin` along `dir`. With air, the distance to
// its next scattering in air is drawn here, for the molecules (in a channel
// chosen by the path's throughput, transport.wgsl's Colour) and for the
// haze, the nearer taken; a ray that would reach it inside the box ends its
// stretch there. The path's throughput must be set before this is called.
fn pt_path(ln: ptr<function, Lane>, rng: ptr<function, vec4<u32>>,
           origin: vec3<f32>, dir: vec3<f32>) {
    pt_aim(ln, rng, origin, dir);
    (*ln).mode = PT_PATH;
    if (pt_air()) {
        let channel = mc_pick((*ln).thr, mc_rand(rng));
        let t_molecules = mc_air_distance(
            origin.z, dir.z, pp.rayleigh[channel], pp.rayleigh_height,
            mc_exponential(rng));
        let t_haze = mc_air_distance(origin.z, dir.z, pp.haze,
                                     pp.haze_height, mc_exponential(rng));
        let t_air = min(t_molecules, t_haze);
        (*ln).air_t = bitcast<u32>(t_air);
        (*ln).air_kind = select(1u, 2u, t_haze < t_molecules);
        if (t_air <= (*ln).t) {
            (*ln).t_end = (*ln).t;
        } else {
            (*ln).t_end = min((*ln).t_end, t_air);
        }
    }
}

// --- the sea's waves ------------------------------------------------------------

// Water's reflectance at normal incidence, and the slope variance of the
// whole wave tile (ocean.wgsl's fif_slope_variance at its last level).
const PT_SEA_F0: f32 = 0.02;
const PT_SEA_TILE_VARIANCE: f32 = 0.009703;
// The share of paths that go on from the sea by reflection off a facet; the
// rest go on from the water below it.
const PT_SEA_REFLECT_SHARE: f32 = 0.9;

// Fresnel's reflectance of water for light meeting a facet at the angle
// whose cosine is c (Schlick's form).
fn pt_sea_fresnel(c: f32) -> f32 {
    let k = 1.0 - clamp(c, 0.0, 1.0);
    let k2 = k * k;
    return PT_SEA_F0 + (1.0 - PT_SEA_F0) * k2 * k2 * k;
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

// Add a finished sample to its pixel.
fn pt_deposit(pixel: u32, radiance: vec3<f32>) {
    let at = pixel * PT_PIXEL_WORDS;
    pt_add_value(at, radiance.x, PT_RADIANCE_UNITS);
    pt_add_value(at + 2u, radiance.y, PT_RADIANCE_UNITS);
    pt_add_value(at + 4u, radiance.z, PT_RADIANCE_UNITS);
    let lum = dot(radiance, PT_LUM);
    pt_add_value(at + 6u, min(lum * lum, PT_SQUARE_CAP), PT_SQUARE_UNITS);
    atomicAdd(&pt_film[at + 8u], 1u);
    atomicAdd(&pt_status.samples, 1u);
}

// Add a lane's counts since its last report to its pixel.
fn pt_count(pixel: u32, scatterings: u32, path_tentatives: u32,
            shadow_tentatives: u32, violations: u32) {
    let at = pixel * PT_PIXEL_WORDS;
    if (scatterings > 0u) {
        pt_add(at + 9u, scatterings, 0u);
    }
    if (path_tentatives > 0u) {
        pt_add(at + 11u, path_tentatives, 0u);
    }
    if (shadow_tentatives > 0u) {
        pt_add(at + 13u, shadow_tentatives, 0u);
    }
    if (violations > 0u) {
        atomicAdd(&pt_film[at + 15u], violations);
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
            if (pt_air()) {
                ln.thr = mc_molecule_weight(
                    ln.thr, pp.rayleigh,
                    mc_air_mass(ln.o.z, ln.d.z, pp.rayleigh_height, ln.t),
                    false);
            }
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
            var gain = ln.thr * phase * pp.sun_irradiance;
            if (pt_air()) {
                gain = gain * pt_air_to_sun(here, sun);
            }

            // The path goes on from one kind of scatterer, chosen by the same
            // proportion, and takes its albedo.
            let table = select(PT_LIQUID, PT_ICE, mc_rand(&rng) < ice);
            ln.thr = ln.thr * select(pp.liquid_albedo, pp.ice_albedo,
                                     table == PT_ICE);

            // Throughput roulette, on whether the path goes on from here (its
            // shadow ray is sent either way). A path whose largest weight has
            // fallen under the threshold (one that came off the sea, one aimed
            // at the sun, or one tens of thousands of scatterings deep) goes on
            // with the matching probability at the threshold's weight, or ends:
            // the same mean for a fraction of the walking.
            let weight = max(max(ln.thr.x, ln.thr.y), ln.thr.z);
            var goes_on = true;
            if (weight < pp.weight_roulette) {
                goes_on = mc_rand(&rng) * pp.weight_roulette < weight;
                ln.thr = ln.thr * (pp.weight_roulette / weight);
            }

            var d_next = vec3<f32>(0.0);
            if (goes_on) {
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
                // The path's ray. The sea, if it is there and the ray goes
                // down to it.
                var down = u.surface_enabled > 0.5 && ln.d.z < 0.0
                        && ln.o.z > u.surface_z;
                var t_sea = 0.0;
                if (down) {
                    t_sea = (u.surface_z - ln.o.z) / ln.d.z;
                    // With air the sea needs no range: the air ends the
                    // ray long before float32 gives out.
                    down = t_sea <= pp.sea_range || pt_air();
                }
                // With air: whether the ray scatters in it before it gets
                // to the sea or out of the atmosphere, and the stretch's
                // weight either way.
                var in_air = false;
                if (pt_air()) {
                    let t_air = bitcast<f32>(ln.air_t);
                    let t_stop = select(MC_FAR, t_sea, down);
                    in_air = t_air < t_stop;
                    ln.thr = mc_molecule_weight(
                        ln.thr, pp.rayleigh,
                        mc_air_mass(ln.o.z, ln.d.z, pp.rayleigh_height,
                                    select(t_stop, t_air, in_air)),
                        in_air && ln.air_kind == 1u);
                }
                var no_haze = false;
                if (in_air && ln.air_kind == 2u && pp.haze_field > 0.5) {
                    no_haze = mc_rand(&rng) >= pt_haze_share(
                        ln.o + ln.d * bitcast<f32>(ln.air_t));
                }
                if (no_haze) {
                    // Less haze here than the most it was drawn from, and
                    // this time none: the path goes on as it was going.
                    pt_path(&ln, &rng, ln.o + ln.d * bitcast<f32>(ln.air_t),
                            ln.d);
                } else if (in_air) {
                    // A scattering in air: by the molecules or by the haze.
                    // As in cloud, one shadow ray to the sun, then a new
                    // direction from the scatterer's phase function.
                    let here = ln.o + ln.d * bitcast<f32>(ln.air_t);
                    let sun = pt_sun_direction(&rng);
                    let mu = dot(ln.d, sun);
                    let g = pp.haze_g;
                    var phase: f32;
                    if (ln.air_kind == 1u) {
                        phase = 3.0 / (16.0 * MC_PI) * (1.0 + mu * mu);
                    } else {
                        ln.thr = ln.thr * pp.haze_albedo;
                        // 1 + g^2 - 2 g mu is at least (1 - |g|)^2.
                        let spread = max(1.0 + g * g - 2.0 * g * mu, 1e-12);
                        phase = (1.0 - g * g)
                              / (4.0 * MC_PI * pow(spread, 1.5));
                    }
                    ln.depth = ln.depth + 1u;
                    let gain = ln.thr * phase * pp.sun_irradiance
                             * pt_air_to_sun(here, sun);
                    let weight = max(max(ln.thr.x, ln.thr.y), ln.thr.z);
                    var goes_on = true;
                    if (weight < pp.weight_roulette) {
                        goes_on = mc_rand(&rng) * pp.weight_roulette < weight;
                        ln.thr = ln.thr * (pp.weight_roulette / weight);
                    }
                    var d_next = vec3<f32>(0.0);
                    if (goes_on) {
                        let xi = mc_rand(&rng);
                        var turn: f32;
                        if (ln.air_kind == 1u) {
                            // Rayleigh's: mu^3 + 3 mu = 2 z, z = 2 (2 xi - 1),
                            // by Cardano.
                            let z = 2.0 * (2.0 * xi - 1.0);
                            // @domain: z + sqrt(z^2 + 1) > 0
                            let root = pow(z + sqrt(z * z + 1.0), 1.0 / 3.0);
                            turn = 1.0 - (root - 1.0 / root);
                        } else if (abs(g) < 1e-3) {
                            turn = 2.0 * xi;
                        } else {
                            let r = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
                            turn = 1.0 - (1.0 + g * g - r * r) / (2.0 * g);
                        }
                        d_next = mc_about(ln.d, clamp(turn, 0.0, 2.0),
                                          MC_TWO_PI * mc_rand(&rng));
                    }
                    pt_shadow(&ln, &rng, here, sun, gain, d_next);
                    if (pp.air_unshadowed > 0.5) {
                        ln.air_kind = 3u;
                    }
                } else if (down) {
                    let at_sea = ln.o + ln.d * t_sea;
                    let sun = pt_sun_direction(&rng);
                    var gain = vec3<f32>(0.0);
                    var d_next = vec3<f32>(0.0);
                    if (pp.sea_alpha2 <= 0.0) {
                        // A matte surface: reflectance / pi toward every
                        // direction, lit by the sun's irradiance on its
                        // plane.
                        gain = ln.thr * u.water_reflectance / MC_PI
                             * max(sun.z, 0.0) * pp.sun_irradiance;
                        // The path goes on in a cosine-weighted direction,
                        // which leaves the reflectance as its weight. It is
                        // what brings the sea its skylight, so it is not
                        // rouletted here; a path this faint that goes on to
                        // scatter in cloud meets the throughput roulette
                        // there.
                        ln.thr = ln.thr * u.water_reflectance;
                        d_next = mc_about(
                            vec3<f32>(0.0, 0.0, 1.0),
                            1.0 - sqrt(max(mc_rand(&rng), 0.0)),
                            MC_TWO_PI * mc_rand(&rng));
                    } else {
                        // Water with waves (the top of the file). The mean
                        // normal of the ray's footprint: a camera ray's is
                        // its pixel's; any later ray's is taken wide.
                        var lod = u.tile_max_lod;
                        if (ln.depth == 0u) {
                            lod = clamp(
                                log2(max(t_sea * pp.pixel_angle / u.tile_cell,
                                         1.0)),
                                0.0, u.tile_max_lod);
                        }
                        let toward = -ln.d;
                        var normal = ocean_wave_normal_mipped(at_sea.xy, lod);
                        if (dot(normal, toward) <= 1e-3) {
                            normal = vec3<f32>(0.0, 0.0, 1.0);
                        }
                        let alpha2 = max(
                            pp.sea_alpha2 - (PT_SEA_TILE_VARIANCE
                                - fif_slope_variance_removed(lod)), 1e-4);
                        let n_out = max(dot(normal, toward), 1e-3);
                        let seen = mc_facets_visible(n_out, alpha2);
                        let below = (1.0 - PT_SEA_F0) * u.water_reflectance;
                        // The sun, by the shadow ray: off the facets that
                        // face halfway between it and the viewer, and out
                        // of the water.
                        let n_sun = dot(normal, sun);
                        if (n_sun > 0.0) {
                            // @domain: the sum of two unit vectors less than 180 degrees apart (both above the surface)
                            let half = normalize(toward + sun);
                            let n_half = max(dot(normal, half), 1e-4);
                            let c2 = n_half * n_half;
                            let facets = exp(-(1.0 - c2) / (c2 * alpha2))
                                       / (MC_PI * alpha2 * c2 * c2);
                            let mirror = pt_sea_fresnel(dot(toward, half))
                                       * facets * seen
                                       * mc_facets_visible(n_sun, alpha2)
                                       / (4.0 * n_out);
                            gain = ln.thr * pp.sun_irradiance
                                 * (vec3<f32>(mirror) + below / MC_PI * n_sun);
                        }
                        // The path goes on off a facet drawn from the
                        // slopes' distribution, or out of the water.
                        if (mc_rand(&rng) < PT_SEA_REFLECT_SHARE) {
                            let tan2 = -alpha2 * log(max(1.0 - mc_rand(&rng),
                                                         1e-30));
                            // @domain: 1 + a squared tangent, at least 1
                            let root = sqrt(1.0 + tan2);
                            let facet = mc_about(
                                normal, tan2 / (root * (root + 1.0)),
                                MC_TWO_PI * mc_rand(&rng));
                            let out_facet = dot(toward, facet);
                            let onward = 2.0 * out_facet * facet - toward;
                            let n_on = dot(normal, onward);
                            if (out_facet > 0.0 && n_on > 0.0
                                && onward.z > 1e-4) {
                                ln.thr = ln.thr
                                    * (pt_sea_fresnel(out_facet) * seen
                                       * mc_facets_visible(n_on, alpha2)
                                       * out_facet
                                       / (n_out * max(dot(normal, facet), 1e-4)
                                          * PT_SEA_REFLECT_SHARE));
                                // @domain: the reflection of a unit vector in a unit facet normal
                                d_next = normalize(onward);
                            }
                        } else {
                            ln.thr = ln.thr * below
                                   / (1.0 - PT_SEA_REFLECT_SHARE);
                            d_next = mc_about(
                                vec3<f32>(0.0, 0.0, 1.0),
                                1.0 - sqrt(max(mc_rand(&rng), 0.0)),
                                MC_TWO_PI * mc_rand(&rng));
                        }
                    }
                    ln.depth = ln.depth + 1u;
                    if (pt_air()) {
                        gain = gain * pt_air_to_sun(at_sea, sun);
                    }
                    pt_shadow(&ln, &rng, at_sea, sun, gain, d_next);
                } else {
                    // The sky (with air there is none beyond it); and the
                    // sun's disc, for a path that has not scattered (a
                    // scattered one has had its shadow rays).
                    if (!pt_air()) {
                        ln.radiance = ln.radiance
                                    + ln.thr * pt_sky_radiance(ln.d);
                    }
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
            let ndc_x = (2.0 * at.x / f32(pp.image_size.x) - 1.0)
                      * u.tan_half_fov;
            let ndc_y = (1.0 - 2.0 * at.y / f32(pp.image_size.y))
                      * u.tan_half_fov / u.aspect;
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
            let lo = u.bmin + vec3<f32>(cell) * pp.brick_size;
            let ta = (lo - ln.o) * inv;
            let tb = (lo + pp.brick_size - ln.o) * inv;
            let leave = max(ta, tb);
            // Never behind the probe: a ray grazing a face still moves on.
            let t_exit = min(max(min(min(leave.x, leave.y), leave.z), ahead),
                             ln.t_end);
            let majorant = textureLoad(pt_majorant, pt_stored(cell), 0).r;
            if (majorant <= 0.0) {
                // Empty, and so is everything within -majorant bricks of it:
                // the ray goes to where it leaves that cube. Nothing is sampled
                // on the way, so no sample changes.
                let margin = -majorant * pp.brick_size;
                let ca = (lo - margin - ln.o) * inv;
                let cb = (lo + pp.brick_size + margin - ln.o) * inv;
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
            ln.t = ln.t + ln.tau / rate;
            let here = ln.o + ln.d * ln.t;
            let sigma = sample_sigma(here);
            if (sigma > majorant) {
                violations = violations + 1u;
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
    let origin = min(u.bmin + (vec3<f32>(corner)
                               + 0.5 * f32(pp.guide_centres)) * pp.brick_size,
                     u.bmax);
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
