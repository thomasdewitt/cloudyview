// The light bake: the scalar flux of scattered light in every cell of the
// field, by a forward Monte Carlo walk of photons from the sun and the sky.
//
// witness lights a point by the flux found here, scattered evenly over 4 pi,
// and adds the first scattering of the sun's beam exactly (lightmarch.wgsl).
// So the flux kept here is the light that has scattered at least once: a
// sun photon is tallied from its first real collision on, and its stretch
// before that, the unscattered beam, is not, because the march computes the
// beam itself from the optical depth toward the sun. Skylight has
// scattered in the air already, and is tallied from where it enters.
//
// shader.assemble_transport("lightbake.wgsl") joins this file after the
// ocean's module (the uniform block, the field and the ice fraction of
// group 0) and transport.wgsl (random numbers, directions, the phase
// tables); group 2 is this file's.
//
// Cells. The tally's cells are the bricks of the majorant grid, lb.cell_voxels
// voxels a side: cell k of an axis covers [k, k + 1) cell sizes from the
// box's low corner, and the last one may overhang the box (it is then cut at
// the box's face). A cell holds the majorant of the field over it (the most
// of its voxels and one voxel beyond on each side, which bounds every
// trilinear read inside it), or, empty, minus its reach: the number of cells
// beyond it, in every direction, that are empty too. pathtracer.py's
// brick_majorant and empty_reach say the same in numpy; lb_brick_max and the
// lb_reach passes build it from the texture.
//
// The walk. Free paths are sampled by delta tracking against the cell's
// majorant. Each stretch a photon covers inside a cell adds weight times
// length to that cell: the track-length estimator of the integral of the
// scalar flux over the cell. An empty cell is crossed in one step, and an
// empty cell of reach r >= 2 lets the photon cross the cube of cells within
// r - 1 of it at once, untallied. Every cell of that cube is at least two
// cells from any cloud, so of reach 1 or more, and the march reads the flux
// only where there is cloud, by trilinear interpolation between the centres
// of the cells about a point, which touch the point's cell and so are of
// reach 0. The flux of a cell of reach 1 or more is left incomplete, and the
// host marks it so.
//
// Colour. A photon carries a weight per channel and is one path for all
// three: at a scattering the angle is drawn for one channel, chosen by
// mc_pick, and the weights are multiplied by mc_choice_density's ratio (the
// top of transport.wgsl).
//
// Integer tallies. A lane adds up what its photon leaves in one cell in
// float32 and, on leaving the cell, adds the sum to that cell's counter, one
// per channel, atomically, in fixed point (lb.unit integers per weight
// metre) rounded up or down at random with the photon's own stream. What a
// photon adds and where depends on the photon alone (its stream is seeded by
// its number), and integer addition is the same in any order, so the tally
// does not depend on which lane ran which photon, or when. A counter that
// would wrap is counted in lb_status.overflow, and the host refuses the
// result.
//
// Rounds. A round runs lb.tickets photons, numbered from lb.photon_base, and
// ends when every lane has come to rest. lb_fold then adds each cell's
// counters into running sums (lb_sum_*, in weight metres, so that lb.unit
// may change from one round to the next), and the square of their
// luminance into another, and clears the counters, so the spread between
// rounds gives each cell's noise.
//
// Lanes and tickets are the path tracer's (pathtrace.wgsl): a lane is one
// photon in flight, a dispatch moves every lane lb.steps events, and a lane
// whose photon ends takes the next ticket.
//
// The tiled field. Under PERIODIC_DOMAIN the field repeats along x and y. The
// sun and the sky then enter through the top only; a photon that leaves by a
// side comes back in by the opposite one; it leaves for good by the top or
// the floor. The cells must tile the box in x and y.
//
// The air. With lb.air_on the field stands in the air of atmosphere.Air, as
// in pathtrace.wgsl: molecules and haze everywhere above the floor (the
// plane z = u.surface_z, black), thinning exponentially with height above
// z = 0, met by transport.wgsl's closed forms; the haze has one extinction
// (one relative humidity, for now). There is no sky table then: the sky is
// the sun's light scattered by the air, and it comes with the sun's photons.
// The walk is no longer the box's but the column's: from the floor up
// without end, over the box's footprint and a margin lb.margin of clear air
// about it, wrapped in x and y with the period lb.period (from
// lb.domain_lo). Light that has never been in the box is the clear sky's,
// the same everywhere along x and y, so wrapping it is exact; light that has
// been in the box is not, and in an open field a photon that has been in
// the box and reaches the period's wall is let go there rather than wrapped
// into the box's image. A tiled field has no margin, wraps everything, and
// its column is exact.
//
// A sun photon starts at its first scattering, drawn in closed form along
// the sun's ray from the top of the air at a point uniform over the period,
// or, if that scattering would be below the box's top, on the plane of the
// box's top, still in the beam. A photon leaves by the top when it rises
// with no scattering in air ahead, and ends at the floor. Where the box is,
// its cloud and the air are met together: the distance to a ray's next
// scattering in air is drawn when the ray starts, and the walk through the
// cells stops there.
//
// Colour in the air. The molecules' extinction differs by channel, so a ray's
// distance to its next scattering by them is drawn for one channel, chosen by
// mc_pick from the weight the ray started with (w0), and the weight along the
// ray is mc_molecule_weight of the molecules' mass the photon has crossed
// (mass0, before the ray's start: the whole air above, for a sun photon's
// first ray; then the ray's own, from z0 over s metres). So the weight
// changes along a ray, and every stretch is tallied with its weight at the
// stretch's middle.
//
// The air's profile. The march needs the light in clear air too, where the
// cells keep none, and the bake keeps it as a profile: the light averaged
// over the period at lb.levels heights lb.level_dz apart from the floor, by
// the direction it travels in (LB_MU_BINS bins even in its vertical cosine
// times LB_PHI_BINS even in its azimuth from the sun's, 0 to pi, the two
// sides of the sun's vertical plane together: LB_BINS bins of equal solid
// angle; lb_dir_bin). The haze scatters mostly forward, so the march needs
// where the light comes from and not only how much there is. In lb_level,
// in LB_LEVEL_COPIES copies to spread the atomics; the host sums them. A
// cell's tally adds to the level of the cell's centre, in the bin of the
// direction the photon has as it leaves the cell (one direction for the
// whole of its stay there: exact in clear cells, where a photon scatters
// seldom); every other stretch is cut at the levels' bounds. The same
// buffer counts the weight that leaves by the top, that reaches the floor
// and that is let go at the period's wall, for the host's check that the
// energy adds up.

struct LbParams {
    // Cells per field axis (x, y, z), and the events a lane takes in one
    // dispatch.
    cell_dims: vec3<u32>,
    steps: u32,
    // One cell's size (m) per axis, and the photons of this round.
    cell_size: vec3<f32>,
    tickets: u32,
    // A sun photon's weight per channel, before the change in the box's
    // shadow with its direction within the disc (lb_start_sun). Then the
    // number of this round's first photon.
    sun_weight: vec3<f32>,
    photon_base: u32,
    // The single-scattering albedo of the droplets and of the ice, per
    // channel. Then the seed of every stream, and which light this run
    // carries (0 the sun, 1 the sky).
    liquid_albedo: vec3<f32>,
    seed: u32,
    ice_albedo: vec3<f32>,
    source: u32,
    // 1 when the field has an ice fraction and mc_phase an ice table. 1, for
    // a test, to tally the sun's beam alone, each photon ending at its first
    // real collision. The roulette's threshold on a photon's largest
    // channel (0 for none). Tally integers per weight metre.
    has_ice: u32,
    band0_only: u32,
    weight_roulette: f32,
    unit: f32,
    // One minus the cosine of the sun's angular radius. A sky photon's
    // weight is the sky's radiance times its sampling factor times this.
    // The number of cells. The box's shadow on a plane facing the sun's
    // centre (m^2): a sun photon's weight is scaled by its own direction's
    // shadow over this.
    sun_one_minus_cos: f32,
    sky_scale: f32,
    cells: u32,
    shadow_area: f32,
    // Voxels per cell side. The axis of an lb_reach pass. Two spares.
    cell_voxels: u32,
    axis: u32,
    spare0: u32,
    spare1: u32,
    // The air (atmosphere.Air): the molecules' extinction at z = 0 per
    // channel (m^-1) and their scale height (m); the haze's albedo per
    // channel and its extinction at z = 0; its scale height and its phase
    // function's g; whether there is air (0: the box alone, as without);
    // the clear margin about an open field (m).
    rayleigh: vec3<f32>,
    rayleigh_height: f32,
    haze_albedo: vec3<f32>,
    haze: f32,
    haze_height: f32,
    haze_g: f32,
    air_on: u32,
    margin: f32,
    // The column's period in x and y (m), and its low corner.
    period: vec2<f32>,
    domain_lo: vec2<f32>,
    // The profile's levels: their height (m) and number, and its integers
    // per weight metre. A spare.
    level_dz: f32,
    levels: u32,
    level_unit: f32,
    spare2: u32,
};

// What a lane is doing.
const LB_NEW: u32 = 0u;      // the next event takes a ticket
const LB_FLY: u32 = 1u;      // following its ray
const LB_DONE: u32 = 2u;     // the round's tickets are gone; the lane rests
const LB_SCATTER: u32 = 3u;  // at a real collision, at pos
const LB_AIR: u32 = 4u;      // at a scattering in air, at pos

struct LbLane {
    // Where the photon is, and the optical depth (against the majorants)
    // left before its next tentative collision.
    pos: vec3<f32>,
    tau: f32,
    // Its unit direction of travel, and the lane's mode (LB_*).
    dir: vec3<f32>,
    mode: u32,
    // Its weight per channel, and the cell it is in (x, y, z packed as
    // (x ny + y) nz + z, x and y wrapped into the grid when tiled). pos is
    // always in that cell, to rounding.
    w: vec3<f32>,
    cell: u32,
    // What it has left in one cell and not yet added to the tally, and that
    // cell (LB_NO_CELL for none).
    acc: vec3<f32>,
    acc_cell: u32,
    // Its random stream (xoshiro128++).
    rng: vec4<u32>,
    // Its number; whether its track is tallied (for a sun photon, 0 while
    // it is still in the beam); its real collisions; its events.
    photon: u32,
    tallied: u32,
    scatterings: u32,
    events: u32,
    // With air (the head of the file): the weight its ray started with;
    // which scatterer its next scattering in air is by (LB_KIND_MASK: 1 the
    // molecules, 2 the haze), and LB_BEEN_IN once it has been in the box;
    // the height its ray started at and how far along it it is; the
    // molecules' mass (at their scale height) it crossed before the ray;
    // and how far along the ray its next scattering in air is (MC_FAR:
    // none).
    w0: vec3<f32>,
    air_kind: u32,
    z0: f32,
    s: f32,
    mass0: f32,
    air_t: f32,
};

// The cell of a photon outside the box, in the air.
const LB_NO_CELL: u32 = 0xffffffffu;
const LB_KIND_MASK: u32 = 3u;
const LB_BEEN_IN: u32 = 4u;

struct LbStatus {
    // The round's next ticket. Lanes that found the tickets gone. Photons
    // finished. Counters that would have wrapped (must stay 0). Tentative
    // collisions where the field exceeded its cell's majorant (must stay
    // 0). lb_pack's count. Events taken, 64 bits in two words. Photons cut
    // short at LB_MAX_EVENTS events (reported). The largest counter of the
    // last round, as lb_fold found it (the host keeps it under a quarter of
    // the counters' range by its choice of lb.unit). Two spares.
    next: atomic<u32>,
    done: atomic<u32>,
    finished: atomic<u32>,
    overflow: atomic<u32>,
    violations: atomic<u32>,
    packed: atomic<u32>,
    events_low: atomic<u32>,
    events_high: atomic<u32>,
    cut: atomic<u32>,
    largest: atomic<u32>,
    spare1: u32,
    spare2: u32,
};

@group(2) @binding(0) var<uniform> lb: LbParams;
// Per cell, as the head of the file says: the majorant (m^-1), or minus the
// empty reach. Written by lb_brick_max and lb_reach_finish.
@group(2) @binding(1) var<storage, read_write> lb_majorant: array<f32>;
@group(2) @binding(2) var<storage, read_write> lb_lanes: array<LbLane>;
@group(2) @binding(3) var<storage, read_write> lb_status: LbStatus;
// The round's counters per cell, one buffer a channel: each stays under
// WebGPU's default binding size up to 2^25 cells.
@group(2) @binding(4) var<storage, read_write> lb_tally_r: array<atomic<u32>>;
@group(2) @binding(5) var<storage, read_write> lb_tally_g: array<atomic<u32>>;
@group(2) @binding(6) var<storage, read_write> lb_tally_b: array<atomic<u32>>;
// The phase tables (transport.wgsl): table 0 the droplets', 1 the ice's.
@group(2) @binding(7) var<storage, read> mc_phase: array<vec4<f32>>;
// The sky's radiance over the upper hemisphere (PathTracer.set_sky's table)
// and its sampler (repeat in u, clamp in v).
@group(2) @binding(8) var lb_sky: texture_2d<f32>;
@group(2) @binding(9) var lb_sky_samp: sampler;
// The running sums over rounds (lb_fold): each channel's counters, and the
// square of their luminance.
@group(2) @binding(10) var<storage, read_write> lb_sum_r: array<f32>;
@group(2) @binding(11) var<storage, read_write> lb_sum_g: array<f32>;
@group(2) @binding(12) var<storage, read_write> lb_sum_b: array<f32>;
@group(2) @binding(13) var<storage, read_write> lb_sum_sq: array<f32>;
// The reach passes' distances per cell: each pass reads the first and
// writes the second (the host swaps the buffers between passes).
@group(2) @binding(14) var<storage, read_write> lb_dist_in: array<u32>;
@group(2) @binding(15) var<storage, read_write> lb_dist_out: array<u32>;
// Where lb_pack moves the lanes still in flight.
@group(2) @binding(16) var<storage, read_write> lb_lanes_to: array<LbLane>;
// The air's profile (the head of the file): LB_LEVEL_COPIES copies of
// 3 lb.levels LB_BINS + 9 counters, each level's bins' red, green and blue,
// then the weight per channel that left by the top, that reached the floor
// and that was let go at the period's wall, all in integers per
// lb.level_unit weight metres (the last nine as weight times lb.level_dz).
@group(2) @binding(17) var<storage, read_write> lb_level: array<atomic<u32>>;

const LB_LUM: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// Dispatches of one thread per cell come in rows of this many (2^21: 32768
// workgroups of 64, under the 65535 a dimension may have).
const LB_ROW: u32 = 2097152u;
// The farthest the reach passes look, in cells: empty_reach's cap.
const LB_REACH_CAP: u32 = 32u;
// A photon that takes this many events is ended, and counted (lb_status.cut):
// a guard against a path that would never leave (in a tiled field, one
// running almost level between clouds).
const LB_MAX_EVENTS: u32 = 16777216u;
// Copies of the air's profile, a photon adding to copy (its number mod this),
// and its bins of direction per level (the head of the file).
const LB_LEVEL_COPIES: u32 = 8u;
const LB_MU_BINS: u32 = 24u;
const LB_PHI_BINS: u32 = 16u;
const LB_BINS: u32 = 384u;
const LB_SLOT_TOP: u32 = 0u;
const LB_SLOT_FLOOR: u32 = 3u;
const LB_SLOT_WALL: u32 = 6u;

// --- the sky -----------------------------------------------------------------------

// The sky's radiance arriving from direction `toward` (pointing at the sky);
// none from below the horizon. The table's layout is pathtrace.wgsl's
// pt_sky_radiance.
fn lb_sky_radiance(toward: vec3<f32>) -> vec3<f32> {
    if (toward.z <= 0.0) {
        return vec3<f32>(0.0);
    }
    let dims = vec2<f32>(textureDimensions(lb_sky, 0));
    let elevation = asin(clamp(toward.z, 0.0, 1.0));
    let row = elevation / (0.5 * MC_PI) * (dims.y - 1.0);
    let uv = vec2<f32>(atan2(toward.x, toward.y) / MC_TWO_PI, (row + 0.5) / dims.y);
    return textureSampleLevel(lb_sky, lb_sky_samp, uv, 0.0).rgb;
}

// --- cells -------------------------------------------------------------------------

fn lb_flat(c: vec3<i32>) -> u32 {
    let d = lb.cell_dims;
    return (u32(c.x) * d.y + u32(c.y)) * d.z + u32(c.z);
}

fn lb_unflat(i: u32) -> vec3<i32> {
    let d = lb.cell_dims;
    return vec3<i32>(i32(i / (d.y * d.z)), i32((i / d.z) % d.y), i32(i % d.z));
}

// x mod n for an integer that may be negative, floored: the integer
// remainder of a negative number is not the same on every backend.
fn lb_wrap_index(x: i32, n: i32) -> i32 {
    let f = f32(x);
    let m = f32(n);
    return i32(f - m * floor(f / m));
}

// --- the tally ---------------------------------------------------------------------

fn lb_add(which: u32, cell: u32, value: f32, rng: ptr<function, vec4<u32>>) {
    // Rounded up with the chance of the fraction, so that no amount is lost
    // on average however small.
    let v = u32(floor(value * lb.unit + mc_rand(rng)));
    if (v == 0u) {
        return;
    }
    var before = 0u;
    if (which == 0u) {
        before = atomicAdd(&lb_tally_r[cell], v);
    } else if (which == 1u) {
        before = atomicAdd(&lb_tally_g[cell], v);
    } else {
        before = atomicAdd(&lb_tally_b[cell], v);
    }
    if (before + v < before) {
        atomicAdd(&lb_status.overflow, 1u);
    }
}

// Add what the lane has left in its last cell to the tally.
fn lb_flush(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    if ((*ln).acc_cell != LB_NO_CELL) {
        let cell = (*ln).acc_cell;
        let acc = max((*ln).acc, vec3<f32>(0.0));
        lb_add(0u, cell, acc.x, rng);
        lb_add(1u, cell, acc.y, rng);
        lb_add(2u, cell, acc.z, rng);
        if (lb.air_on != 0u && lb.levels > 0u) {
            let centre = u.bmin.z + (f32(lb_unflat(cell).z) + 0.5) * lb.cell_size.z;
            let k = i32(floor((centre - u.surface_z) / lb.level_dz));
            if (k >= 0 && k < i32(lb.levels)) {
                lb_level_add((*ln).photon, lb_level_slot(u32(k), (*ln).dir),
                             acc, rng);
            }
        }
    }
    (*ln).acc = vec3<f32>(0.0);
    (*ln).acc_cell = LB_NO_CELL;
}

// The photon covers `length` metres of its current cell.
fn lb_cover(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
            length: f32) {
    if ((*ln).tallied == 0u || length <= 0.0) {
        return;
    }
    if ((*ln).acc_cell != (*ln).cell) {
        lb_flush(ln, rng);
        (*ln).acc_cell = (*ln).cell;
    }
    (*ln).acc = (*ln).acc + (*ln).w * length;
}

// The photon is gone: its last cell is added, and the lane takes the next
// ticket at its next event.
fn lb_finish(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    lb_flush(ln, rng);
    (*ln).mode = LB_NEW;
    atomicAdd(&lb_status.finished, 1u);
}

// --- the air ------------------------------------------------------------------------

// Add `value` per channel to the profile's counter `slot` (a level's first, or
// an LB_SLOT_*, past the levels), in the copy of photon `photon`.
// The bin of the profile a photon travelling along d adds to (the head of
// the file): its vertical cosine's, then its azimuth's from the sun's (from
// the x axis when the sun is overhead).
fn lb_dir_bin(d: vec3<f32>) -> u32 {
    let m = min(u32(floor((d.z + 1.0) * 0.5 * f32(LB_MU_BINS))),
                LB_MU_BINS - 1u);
    var s = u.sun_dir.xy;
    if (dot(s, s) < 1e-12) {
        s = vec2<f32>(1.0, 0.0);
    }
    var a = 0.0;
    if (dot(d.xy, d.xy) > 1e-12) {
        a = atan2(abs(d.x * s.y - d.y * s.x), dot(d.xy, s));
    }
    let f = min(u32(floor(a / MC_PI * f32(LB_PHI_BINS))), LB_PHI_BINS - 1u);
    return m * LB_PHI_BINS + f;
}

// The first of the three counters of level k's bin for direction d.
fn lb_level_slot(k: u32, d: vec3<f32>) -> u32 {
    return 3u * (k * LB_BINS + lb_dir_bin(d));
}

fn lb_level_add(photon: u32, slot: u32, value: vec3<f32>,
                rng: ptr<function, vec4<u32>>) {
    let stride = 3u * lb.levels * LB_BINS + 9u;
    let base = (photon % LB_LEVEL_COPIES) * stride + slot;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let v = u32(floor(max(value[c], 0.0) * lb.level_unit + mc_rand(rng)));
        if (v != 0u) {
            let before = atomicAdd(&lb_level[base + c], v);
            if (before + v < before) {
                atomicAdd(&lb_status.overflow, 1u);
            }
        }
    }
}

// The photon's weight per channel `s` metres along its ray, ending there at a
// scattering by the molecules or not (the head of the file: Colour in the
// air).
fn lb_weight_at(ln: ptr<function, LbLane>, s: f32, by_molecules: bool) -> vec3<f32> {
    let mass = (*ln).mass0
        + mc_air_mass((*ln).z0, (*ln).dir.z, lb.rayleigh_height, s);
    return mc_molecule_weight((*ln).w0, lb.rayleigh, mass, by_molecules);
}

// A new ray from where the photon is, along its direction, with the weight it
// has: the distance to its next scattering in air drawn for the molecules
// (for one channel, by mc_pick) and for the haze, the nearer kept.
fn lb_new_ray(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    (*ln).w0 = (*ln).w;
    (*ln).z0 = (*ln).pos.z;
    (*ln).s = 0.0;
    (*ln).mass0 = 0.0;
    (*ln).air_t = MC_FAR;
    if (lb.air_on == 0u) {
        return;
    }
    let mu = (*ln).dir.z;
    let channel = mc_pick((*ln).w0, mc_rand(rng));
    let t_molecules = mc_air_distance((*ln).z0, mu, lb.rayleigh[channel],
                                      lb.rayleigh_height, mc_exponential(rng));
    let t_haze = mc_air_distance((*ln).z0, mu, lb.haze, lb.haze_height,
                                 mc_exponential(rng));
    (*ln).air_t = min(t_molecules, t_haze);
    let kind = select(1u, 2u, t_haze < t_molecules);
    (*ln).air_kind = ((*ln).air_kind & ~LB_KIND_MASK) | kind;
}

// The photon's next `length` metres (from pos, `s` along its ray) added to
// the air's profile, cut at the levels' bounds, each piece with its weight at
// its middle.
fn lb_profile(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
              length: f32) {
    if ((*ln).tallied == 0u || lb.levels == 0u || length <= 0.0) {
        return;
    }
    let dz = (*ln).dir.z;
    let z = (*ln).pos.z - u.surface_z;
    let n = i32(lb.levels);
    if (abs(dz) < 1e-6) {
        let k = i32(floor(z / lb.level_dz));
        if (k >= 0 && k < n && length < 0.5 * MC_FAR) {
            let w = lb_weight_at(ln, (*ln).s + 0.5 * length, false);
            lb_level_add((*ln).photon, lb_level_slot(u32(k), (*ln).dir),
                         w * length, rng);
        }
        return;
    }
    // The level the stretch starts in, taken just ahead along it.
    var k = i32(floor((z + 1e-3 * sign(dz)) / lb.level_dz));
    var t = 0.0;
    if (k >= n) {
        if (dz > 0.0) {
            return;
        }
        t = (lb.level_dz * f32(n) - z) / dz;
        k = n - 1;
    }
    let step = select(-1, 1, dz > 0.0);
    let bin = lb_dir_bin((*ln).dir);
    loop {
        if (t >= length || k < 0 || k >= n) {
            break;
        }
        let bound = lb.level_dz * f32(select(k, k + 1, dz > 0.0));
        let t_next = min((bound - z) / dz, length);
        let piece = t_next - t;
        if (piece > 0.0) {
            let w = lb_weight_at(ln, (*ln).s + t + 0.5 * piece, false);
            lb_level_add((*ln).photon, 3u * (u32(k) * LB_BINS + bin),
                         w * piece, rng);
        }
        t = max(t, t_next);
        k = k + step;
    }
}

// The photon moves `t` metres along its ray, tallied in its cell (in the box
// and its cell is a single one) or in the profile alone; with air its weight
// is the one at the stretch's middle.
fn lb_move(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>, t: f32,
           in_cell: bool) {
    if (lb.air_on != 0u) {
        (*ln).w = lb_weight_at(ln, (*ln).s + 0.5 * t, false);
        if (!in_cell) {
            lb_profile(ln, rng, t);
        }
    }
    if (in_cell) {
        lb_cover(ln, rng, t);
    }
    (*ln).s = (*ln).s + t;
}

// The cell a point of the box (or of its faces, to rounding) is in.
fn lb_cell_of(p: vec3<f32>) -> u32 {
    let dims = vec3<i32>(lb.cell_dims);
    let c = clamp(vec3<i32>(floor((p - u.bmin) / lb.cell_size)),
                  vec3<i32>(0), dims - vec3<i32>(1));
    return lb_flat(c);
}

// The photon ends at the floor (`slot` LB_SLOT_FLOOR), by the top, or at the
// period's wall, with the weight it has there.
fn lb_leave(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
            slot: u32, w: vec3<f32>) {
    lb_level_add((*ln).photon, 3u * lb.levels * LB_BINS + slot,
                 w * lb.level_dz, rng);
    lb_finish(ln, rng);
}

// --- where photons start ------------------------------------------------------------

// Put the photon at p, a point of the box's surface, heading into the box
// along d.
fn lb_place(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
            p: vec3<f32>, d: vec3<f32>) {
    // A point on a high face is in the last cell; a point of a tiled
    // field's top is in the box in x and y, and only rounding could put it
    // out of the grid.
    let dims = vec3<i32>(lb.cell_dims);
    let c = clamp(vec3<i32>(floor((p - u.bmin) / lb.cell_size)),
                  vec3<i32>(0), dims - vec3<i32>(1));
    (*ln).pos = p;
    (*ln).dir = d;
    (*ln).cell = lb_flat(c);
    (*ln).tau = mc_exponential(rng);
    (*ln).mode = LB_FLY;
}

// A point of the box's face normal to `axis` (0 x, 1 y, 2 z), on its high
// side or its low side, uniform over the face.
fn lb_face_point(axis: u32, high: bool, r1: f32, r2: f32) -> vec3<f32> {
    let ext = u.bmax - u.bmin;
    var f = vec3<f32>(r1, r2, 0.0);
    if (axis == 0u) {
        f = vec3<f32>(0.0, r1, r2);
    } else if (axis == 1u) {
        f = vec3<f32>(r1, 0.0, r2);
    }
    var p = u.bmin + f * ext;
    if (high) {
        p[axis] = u.bmax[axis];
    }
    return p;
}

// The areas the box's faces cast on a plane normal to d (by axis), from a
// beam along d: the projections of the faces it lights, the top alone when
// tiled.
fn lb_shadow(d: vec3<f32>) -> vec3<f32> {
    let ext = u.bmax - u.bmin;
    let faces = vec3<f32>(ext.y * ext.z, ext.x * ext.z, ext.x * ext.y);
    if (PERIODIC_DOMAIN) {
        return vec3<f32>(0.0, 0.0, faces.z * abs(d.z));
    }
    return faces * abs(d);
}

// A sun photon: a direction from the disc, and a point uniform over the box's
// shadow in that direction, which is a lit face chosen by its projected area
// and a point uniform on it. Its weight is the sun's, times its own shadow's
// area over the central direction's, which the host's conversion assumes.
fn lb_start_sun(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    let d = -mc_cone(u.sun_dir, lb.sun_one_minus_cos, rng);
    let shadow = lb_shadow(d);
    let total = shadow.x + shadow.y + shadow.z;
    let pick = mc_rand(rng) * total;
    var axis = 2u;
    if (pick < shadow.x) {
        axis = 0u;
    } else if (pick < shadow.x + shadow.y) {
        axis = 1u;
    }
    // A photon heading down enters by the top; one heading along -x by the
    // high x face.
    let r1 = mc_rand(rng);
    let r2 = mc_rand(rng);
    (*ln).w = lb.sun_weight * (total / lb.shadow_area);
    (*ln).tallied = lb.band0_only;
    lb_place(ln, rng, lb_face_point(axis, d[axis] < 0.0, r1, r2), d);
    lb_new_ray(ln, rng);
}

// The height down the sun's ray (direction cosine -mu) at which the optical
// depth from the top of the air of a scatterer of extinction `beta` at
// z = 0 and scale height `height` reaches `tau`: beta height exp(-z /
// height) / mu = tau; -MC_FAR for one that never does.
fn lb_first_height(beta: f32, height: f32, mu: f32, tau: f32) -> f32 {
    if (beta <= 0.0) {
        return -MC_FAR;
    }
    // @domain: beta, height, mu and tau are positive
    return height * log(beta * height / (mu * max(tau, 1e-30)));
}

// With air, a sun photon from the top of the air (the head of the file): its
// first scattering drawn along the sun's ray in closed form, by the molecules
// (for one channel) and by the haze, the higher kept; at a point uniform over
// the period at that height, or on the plane of the box's top, still in the
// beam, when the scattering would be below it. Its weight is the sun's,
// times the period's area across its own direction over the central
// direction's, which is the host's lb.shadow_area.
fn lb_start_sun_air(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    let d = -mc_cone(u.sun_dir, lb.sun_one_minus_cos, rng);
    let mu = max(-d.z, 1e-6);
    (*ln).dir = d;
    (*ln).w = lb.sun_weight * (lb.period.x * lb.period.y * mu / lb.shadow_area);
    (*ln).w0 = (*ln).w;
    (*ln).tallied = 0u;
    (*ln).tau = mc_exponential(rng);
    (*ln).s = 0.0;
    let channel = mc_pick((*ln).w0, mc_rand(rng));
    let z_molecules = lb_first_height(lb.rayleigh[channel], lb.rayleigh_height,
                                      mu, mc_exponential(rng));
    let z_haze = lb_first_height(lb.haze, lb.haze_height, mu,
                                 mc_exponential(rng));
    let first = max(z_molecules, z_haze);
    (*ln).air_kind = select(1u, 2u, z_haze > z_molecules);
    let xy = lb.domain_lo + vec2<f32>(mc_rand(rng), mc_rand(rng)) * lb.period;
    let top = u.bmax.z;
    if (first > top) {
        (*ln).pos = vec3<f32>(xy, first);
        (*ln).z0 = first;
        (*ln).mass0 = lb.rayleigh_height * exp(-first / lb.rayleigh_height) / mu;
        (*ln).air_t = 0.0;
        (*ln).cell = LB_NO_CELL;
        (*ln).mode = LB_AIR;
        return;
    }
    (*ln).pos = vec3<f32>(xy, top);
    (*ln).z0 = top;
    (*ln).mass0 = lb.rayleigh_height * exp(-top / lb.rayleigh_height) / mu;
    (*ln).air_t = MC_FAR;
    if (first > u.surface_z) {
        (*ln).air_t = (top - first) / mu;
    }
    (*ln).cell = LB_NO_CELL;
    if (PERIODIC_DOMAIN || (all(xy >= u.bmin.xy) && all(xy <= u.bmax.xy))) {
        (*ln).cell = lb_cell_of((*ln).pos);
        (*ln).air_kind = (*ln).air_kind | LB_BEEN_IN;
    }
    (*ln).mode = LB_FLY;
}

// A sky photon: a point uniform over the faces the sky comes in by (the top
// and the four sides, or the top alone when tiled), a direction into the box
// with density cos / pi over the inward hemisphere (for a side, over the
// half of it that comes down from the sky, at twice that density: light
// coming up into a side comes from below the horizon, where the sky table
// has none), and the weight radiance x cos / density x the faces' area.
// Returns false for a direction the sky sends nothing along.
fn lb_start_sky(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) -> bool {
    let ext = u.bmax - u.bmin;
    let top = ext.x * ext.y;
    let x_face = ext.y * ext.z;
    let y_face = ext.x * ext.z;
    var sides = 0.0;
    if (!PERIODIC_DOMAIN) {
        sides = 2.0 * (x_face + y_face);
    }
    let total = top + sides;
    let pick = mc_rand(rng) * total;
    let r1 = mc_rand(rng);
    let r2 = mc_rand(rng);
    var p = lb_face_point(2u, true, r1, r2);
    var n = vec3<f32>(0.0, 0.0, -1.0);
    var factor = MC_PI;
    if (pick >= top) {
        let side = pick - top;
        var axis = 1u;
        var high = side >= 2.0 * x_face + y_face;
        if (side < 2.0 * x_face) {
            axis = 0u;
            high = side >= x_face;
        }
        p = lb_face_point(axis, high, r1, r2);
        n = vec3<f32>(0.0);
        n[axis] = select(1.0, -1.0, high);
        factor = 0.5 * MC_PI;
    }
    // @domain: mc_rand is in [0, 1)
    var d = mc_about(n, 1.0 - sqrt(mc_rand(rng)), MC_TWO_PI * mc_rand(rng));
    if (factor < MC_PI) {
        // A side: the half of the hemisphere that comes down.
        d.z = -abs(d.z);
    }
    let radiance = lb_sky_radiance(-d);
    if (max(max(radiance.x, radiance.y), radiance.z) <= 0.0) {
        return false;
    }
    (*ln).w = radiance * (factor * total * lb.sky_scale);
    (*ln).tallied = 1u;
    lb_place(ln, rng, p, d);
    lb_new_ray(ln, rng);
    return true;
}

// --- the walk ----------------------------------------------------------------------

// A real collision at the lane's position: the kind of scatterer by the ice's
// share of the extinction there, its albedo, and a new direction from its
// phase function, the angle drawn for one channel.
fn lb_scatter(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    if (lb.band0_only != 0u) {
        lb_finish(ln, rng);
        return;
    }
    var is_ice = false;
    if (lb.has_ice != 0u) {
        let ice = clamp(ice_fraction_at((*ln).pos), 0.0, 1.0);
        is_ice = mc_rand(rng) < ice;
    }
    let table = select(0u, 1u, is_ice);
    if (lb.air_on != 0u) {
        (*ln).w = lb_weight_at(ln, (*ln).s, false);
    }
    let w0 = (*ln).w;
    let channel = mc_pick(w0, mc_rand(rng));
    let drawn = mc_phase_sample(table, channel, rng);
    var w = w0 * drawn.yzw / max(mc_choice_density(w0, drawn.yzw), 1e-30);
    w = w * select(lb.liquid_albedo, lb.ice_albedo, is_ice);
    (*ln).dir = mc_about((*ln).dir, drawn.x, MC_TWO_PI * mc_rand(rng));
    lb_scattered(ln, rng, w);
}

// After a scattering, with the weight `w` it leaves: the roulette on the
// largest channel, then a new ray.
fn lb_scattered(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
                weight: vec3<f32>) {
    var w = weight;
    (*ln).tallied = 1u;
    (*ln).scatterings = (*ln).scatterings + 1u;
    let most = max(max(w.x, w.y), w.z);
    if (lb.weight_roulette > 0.0 && most < lb.weight_roulette) {
        if (mc_rand(rng) * lb.weight_roulette < most) {
            w = w * (lb.weight_roulette / most);
        } else {
            (*ln).w = w;
            lb_finish(ln, rng);
            return;
        }
    }
    (*ln).w = w;
    (*ln).tau = mc_exponential(rng);
    (*ln).mode = LB_FLY;
    lb_new_ray(ln, rng);
}

// A scattering in air at the lane's position, by the molecules (Rayleigh's
// phase function, no absorption) or the haze (Henyey and Greenstein's, its
// albedo).
fn lb_scatter_air(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    let molecules = ((*ln).air_kind & LB_KIND_MASK) == 1u;
    var w = lb_weight_at(ln, (*ln).s, molecules);
    var turn = 0.0;
    if (molecules) {
        turn = mc_rayleigh_sample(mc_rand(rng));
    } else {
        w = w * lb.haze_albedo;
        turn = mc_hg_sample(mc_rand(rng), lb.haze_g);
    }
    (*ln).dir = mc_about((*ln).dir, turn, MC_TWO_PI * mc_rand(rng));
    lb_scattered(ln, rng, w);
}

// One step of flight: to the next tentative collision in the lane's cell, or
// out of the cell (or of the empty cube about it) into the next. Returns 1
// for a tentative collision where the field exceeded the majorant.
fn lb_fly(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) -> u32 {
    let c = lb_unflat((*ln).cell);
    let m = lb_majorant[(*ln).cell];
    var k = 0;
    if (m <= 0.0) {
        k = max(i32(-m) - 1, 0);
    }
    let cs = lb.cell_size;
    var lo = u.bmin + vec3<f32>(c - vec3<i32>(k)) * cs;
    var hi = u.bmin + vec3<f32>(c + vec3<i32>(k + 1)) * cs;
    lo.z = max(lo.z, u.bmin.z);
    hi.z = min(hi.z, u.bmax.z);
    if (!PERIODIC_DOMAIN) {
        lo = max(lo, u.bmin);
        hi = min(hi, u.bmax);
    }
    let d = (*ln).dir;
    let ahead = select(lo, hi, d > vec3<f32>(0.0));
    var to_face = max((ahead - (*ln).pos) * safe_inv_dir(d), vec3<f32>(0.0));
    to_face = select(to_face, vec3<f32>(MC_FAR), abs(d) <= vec3<f32>(1e-9));
    var axis = 0u;
    if (to_face.y < to_face[axis]) {
        axis = 1u;
    }
    if (to_face.z < to_face[axis]) {
        axis = 2u;
    }
    let t_exit = to_face[axis];
    // With air, the ray's next scattering in air, if it comes first.
    var t_air = MC_FAR;
    if (lb.air_on != 0u) {
        t_air = max((*ln).air_t - (*ln).s, 0.0);
    }

    if (m > 0.0) {
        let t_hit = (*ln).tau / m;
        if (t_hit < t_exit && t_hit < t_air) {
            lb_move(ln, rng, t_hit, true);
            (*ln).pos = (*ln).pos + d * t_hit;
            let sigma = sample_sigma((*ln).pos);
            if (mc_rand(rng) * m < sigma) {
                (*ln).mode = LB_SCATTER;
            } else {
                (*ln).tau = mc_exponential(rng);
            }
            return select(0u, 1u, sigma > m);
        }
    }
    if (t_air < t_exit) {
        lb_move(ln, rng, t_air, k == 0);
        (*ln).pos = (*ln).pos + d * t_air;
        if (m > 0.0) {
            (*ln).tau = (*ln).tau - m * t_air;
        }
        if (k > 0) {
            // Somewhere in the cube (in a tiled field, perhaps past the
            // stored grid's side): the cell it is in now.
            if (PERIODIC_DOMAIN) {
                let ext = u.bmax.xy - u.bmin.xy;
                let q = (*ln).pos;
                (*ln).pos = vec3<f32>(
                    q.xy - floor((q.xy - u.bmin.xy) / ext) * ext, q.z);
            }
            (*ln).cell = lb_cell_of((*ln).pos);
        }
        (*ln).mode = LB_AIR;
        return 0u;
    }
    if (m > 0.0) {
        (*ln).tau = (*ln).tau - m * t_exit;
    }
    lb_move(ln, rng, t_exit, k == 0);
    var p = (*ln).pos + d * t_exit;
    p[axis] = ahead[axis];
    // The next cell: the one across the face crossed, found from the cell
    // index and not from the position, so that rounding cannot hold a
    // photon on a face. Across a cube, the other axes come from the
    // position, held to the cube.
    var next = c;
    next[axis] = c[axis] + select(-(k + 1), k + 1, d[axis] > 0.0);
    if (k > 0) {
        let at = vec3<i32>(floor((p - u.bmin) / cs));
        for (var b = 0u; b < 3u; b = b + 1u) {
            if (b != axis) {
                next[b] = clamp(at[b], c[b] - k, c[b] + k);
            }
        }
    }
    let dims = vec3<i32>(lb.cell_dims);
    (*ln).pos = p;
    if (next.z < 0 || next.z >= dims.z) {
        lb_out(ln, rng);
        return 0u;
    }
    if (PERIODIC_DOMAIN) {
        // Back into the stored grid, and the position by as many whole
        // periods.
        let turns = floor(vec2<f32>(next.xy) / vec2<f32>(dims.xy));
        next = vec3<i32>(lb_wrap_index(next.x, dims.x),
                         lb_wrap_index(next.y, dims.y), next.z);
        (*ln).pos = vec3<f32>(p.xy - turns * (u.bmax.xy - u.bmin.xy), p.z);
    } else if (any(next.xy < vec2<i32>(0)) || any(next.xy >= dims.xy)) {
        lb_out(ln, rng);
        return 0u;
    }
    (*ln).cell = lb_flat(next);
    return 0u;
}

// The photon leaves the box by a face: into the air, or, without air, for
// good.
fn lb_out(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    if (lb.air_on == 0u) {
        lb_finish(ln, rng);
        return;
    }
    lb_flush(ln, rng);
    (*ln).cell = LB_NO_CELL;
}

// One step of flight outside the box, in the air alone: to the ray's next
// scattering in air, the box, the floor or a wall of the period; or out by
// the top, when it rises above the box with nothing ahead.
fn lb_fly_out(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    let p = (*ln).pos;
    let d = (*ln).dir;
    let none_ahead = (*ln).air_t >= 0.5 * MC_FAR;
    if (none_ahead && (abs(d.z) < 1e-9 || (d.z > 0.0 && p.z >= u.bmax.z))) {
        // Nothing more to meet: the rest of the way up is tallied, and the
        // weight is what reaches the top of the air.
        if (d.z > 0.0) {
            lb_profile(ln, rng, MC_FAR);
            lb_leave(ln, rng, LB_SLOT_TOP, lb_weight_at(ln, MC_FAR, false));
        } else {
            lb_leave(ln, rng, LB_SLOT_TOP, (*ln).w);
        }
        return;
    }
    var t = max((*ln).air_t - (*ln).s, 0.0);
    var what = 0u;            // 0 air, 1 floor, 2 box, 3 + axis a wall
    if (d.z < 0.0) {
        let t_floor = max((u.surface_z - p.z) / d.z, 0.0);
        if (t_floor < t) {
            t = t_floor;
            what = 1u;
        }
    }
    // The box, in this period's image.
    let inv = safe_inv_dir(d);
    let a = (u.bmin - p) * inv;
    let b = (u.bmax - p) * inv;
    let t_near = max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z));
    let t_far = min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z));
    if (t_far > max(t_near, 0.0) + 1e-3 && t_near < t) {
        t = max(t_near, 0.0);
        what = 2u;
    }
    for (var axis = 0u; axis < 2u; axis = axis + 1u) {
        if (abs(d[axis]) > 1e-12) {
            let wall = lb.domain_lo[axis]
                + select(0.0, lb.period[axis], d[axis] > 0.0);
            let t_wall = max((wall - p[axis]) / d[axis], 0.0);
            if (t_wall < t) {
                t = t_wall;
                what = 3u + axis;
            }
        }
    }
    lb_profile(ln, rng, t);
    let s_end = (*ln).s + t;
    (*ln).w = lb_weight_at(ln, s_end, false);
    (*ln).s = s_end;
    var q = p + d * t;
    if (what == 0u) {
        (*ln).pos = q;
        (*ln).mode = LB_AIR;
    } else if (what == 1u) {
        (*ln).pos = vec3<f32>(q.xy, u.surface_z);
        lb_leave(ln, rng, LB_SLOT_FLOOR, (*ln).w);
    } else if (what == 2u) {
        (*ln).pos = clamp(q, u.bmin, u.bmax);
        (*ln).cell = lb_cell_of((*ln).pos);
        (*ln).air_kind = (*ln).air_kind | LB_BEEN_IN;
    } else {
        let axis = what - 3u;
        if (!PERIODIC_DOMAIN && ((*ln).air_kind & LB_BEEN_IN) != 0u) {
            (*ln).pos = q;
            lb_leave(ln, rng, LB_SLOT_WALL, (*ln).w);
            return;
        }
        // In again by the opposite wall.
        q[axis] = lb.domain_lo[axis]
            + select(lb.period[axis], 0.0, d[axis] > 0.0);
        (*ln).pos = q;
    }
}

// Move one lane up to lb.steps events. Returns the events taken.
fn lb_walk(lane: u32) -> u32 {
    var ln = lb_lanes[lane];
    if (ln.mode == LB_DONE) {
        return 0u;
    }
    var rng = ln.rng;
    var violations = 0u;
    var taken = 0u;
    for (var n = 0u; n < lb.steps; n = n + 1u) {
        taken = taken + 1u;
        if (ln.mode == LB_NEW) {
            let ticket = atomicAdd(&lb_status.next, 1u);
            if (ticket >= lb.tickets) {
                ln.mode = LB_DONE;
                atomicAdd(&lb_status.done, 1u);
                break;
            }
            ln.photon = lb.photon_base + ticket;
            rng = mc_stream(ln.photon, lb.source, lb.seed);
            ln.acc = vec3<f32>(0.0);
            ln.acc_cell = LB_NO_CELL;
            ln.scatterings = 0u;
            ln.events = 0u;
            if (lb.source == 0u && lb.air_on != 0u) {
                lb_start_sun_air(&ln, &rng);
            } else if (lb.source == 0u) {
                lb_start_sun(&ln, &rng);
            } else if (!lb_start_sky(&ln, &rng)) {
                lb_finish(&ln, &rng);
            }
            continue;
        }
        ln.events = ln.events + 1u;
        if (ln.events >= LB_MAX_EVENTS) {
            atomicAdd(&lb_status.cut, 1u);
            lb_finish(&ln, &rng);
            continue;
        }
        if (ln.mode == LB_SCATTER) {
            lb_scatter(&ln, &rng);
        } else if (ln.mode == LB_AIR) {
            lb_scatter_air(&ln, &rng);
        } else if (ln.cell == LB_NO_CELL) {
            lb_fly_out(&ln, &rng);
        } else {
            violations = violations + lb_fly(&ln, &rng);
        }
    }
    ln.rng = rng;
    lb_lanes[lane] = ln;
    if (violations > 0u) {
        atomicAdd(&lb_status.violations, violations);
    }
    return taken;
}

var<workgroup> lb_wg_events: atomic<u32>;

@compute @workgroup_size(64)
fn lb_step(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(local_invocation_index) li: u32) {
    // Workgroup memory is not reliably zero at the start on every backend.
    if (li == 0u) {
        atomicStore(&lb_wg_events, 0u);
    }
    workgroupBarrier();
    var taken = 0u;
    if (gid.x < arrayLength(&lb_lanes)) {
        taken = lb_walk(gid.x);
    }
    atomicAdd(&lb_wg_events, taken);
    workgroupBarrier();
    if (li == 0u) {
        let total = atomicLoad(&lb_wg_events);
        let before = atomicAdd(&lb_status.events_low, total);
        if (before + total < before) {
            atomicAdd(&lb_status.events_high, 1u);
        }
    }
}

// The tail: move a lane still in flight to the next free place of the second
// buffer (pathtrace.wgsl's pt_pack).
@compute @workgroup_size(64)
fn lb_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    if (lane >= arrayLength(&lb_lanes) || lb_lanes[lane].mode == LB_DONE) {
        return;
    }
    let place = atomicAdd(&lb_status.packed, 1u);
    lb_lanes_to[place] = lb_lanes[lane];
}

// --- the end of a round -------------------------------------------------------------

// Add each cell's counters, in weight metres, to the running sums, and clear
// them; and the round's largest counter to lb_status.largest.
var<workgroup> lb_wg_largest: atomic<u32>;

@compute @workgroup_size(64)
fn lb_fold(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        atomicStore(&lb_wg_largest, 0u);
    }
    workgroupBarrier();
    let i = gid.x + gid.y * LB_ROW;
    var most = 0u;
    if (gid.x < LB_ROW && i < lb.cells) {
        let n = vec3<u32>(atomicLoad(&lb_tally_r[i]), atomicLoad(&lb_tally_g[i]),
                          atomicLoad(&lb_tally_b[i]));
        most = max(max(n.x, n.y), n.z);
        atomicStore(&lb_tally_r[i], 0u);
        atomicStore(&lb_tally_g[i], 0u);
        atomicStore(&lb_tally_b[i], 0u);
        let v = vec3<f32>(n) / lb.unit;
        lb_sum_r[i] = lb_sum_r[i] + v.x;
        lb_sum_g[i] = lb_sum_g[i] + v.y;
        lb_sum_b[i] = lb_sum_b[i] + v.z;
        let lum = dot(v, LB_LUM);
        lb_sum_sq[i] = lb_sum_sq[i] + lum * lum;
    }
    atomicMax(&lb_wg_largest, most);
    workgroupBarrier();
    if (li == 0u) {
        atomicMax(&lb_status.largest, atomicLoad(&lb_wg_largest));
    }
}

// --- the majorants and the empty reach, from the texture ---------------------------

// The field's voxel (x, y, z) as the texture holds it: x and y wrapped when
// tiled, every index otherwise held to the field.
fn lb_voxel(x: i32, y: i32, z: i32, n: vec3<i32>) -> f32 {
    var v = vec3<i32>(clamp(x, 0, n.x - 1), clamp(y, 0, n.y - 1),
                      clamp(z, 0, n.z - 1));
    if (PERIODIC_DOMAIN) {
        v = vec3<i32>(lb_wrap_index(x, n.x), lb_wrap_index(y, n.y), v.z);
    }
    return textureLoad(vol, vec3<i32>(v.z, v.y, v.x), 0).r;
}

// Each cell's majorant: the most of the field over its voxels and one voxel
// beyond each face, times 1 + 1e-5 and one float32 step more (as
// PathTracer.upload_volume rounds brick_majorant's), or 0 for an empty
// cell. Also the reach passes' first distances: 0 for a cell with cloud,
// LB_REACH_CAP + 1 for one without.
@compute @workgroup_size(64)
fn lb_brick_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * LB_ROW;
    if (gid.x >= LB_ROW || i >= lb.cells) {
        return;
    }
    let c = lb_unflat(i);
    let n = vec3<i32>(textureDimensions(vol, 0).zyx);
    let side = i32(lb.cell_voxels);
    let first = c * side - vec3<i32>(1);
    let last = (c + vec3<i32>(1)) * side;
    var most = 0.0;
    for (var x = first.x; x <= last.x; x = x + 1) {
        for (var y = first.y; y <= last.y; y = y + 1) {
            for (var z = first.z; z <= last.z; z = z + 1) {
                most = max(most, lb_voxel(x, y, z, n));
            }
        }
    }
    if (most > 0.0) {
        most = bitcast<f32>(bitcast<u32>(most * 1.00001) + 1u);
    }
    lb_majorant[i] = most;
    lb_dist_out[i] = select(LB_REACH_CAP + 1u, 0u, most > 0.0);
}

// One axis (lb.axis) of the distance to the nearest cell with cloud in
// the chessboard metric (the most of the three axes' offsets), found one
// axis at a time: the least, over cells along the axis, of the greater of
// their distance so far and the offset to them. Distances past the cap are
// held at cap + 1. Cells beyond the grid hold no cloud; when tiled, x and y
// wrap.
@compute @workgroup_size(64)
fn lb_reach(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * LB_ROW;
    if (gid.x >= LB_ROW || i >= lb.cells) {
        return;
    }
    let axis = lb.axis;
    let c = lb_unflat(i);
    let dims = vec3<i32>(lb.cell_dims);
    let cap = i32(LB_REACH_CAP) + 1;
    var best = u32(cap);
    for (var t = -cap; t <= cap; t = t + 1) {
        var q = c;
        q[axis] = q[axis] + t;
        if (q[axis] < 0 || q[axis] >= dims[axis]) {
            if (!PERIODIC_DOMAIN || axis == 2u) {
                continue;
            }
            q[axis] = lb_wrap_index(q[axis], dims[axis]);
        }
        best = min(best, max(lb_dist_in[lb_flat(q)], u32(abs(t))));
    }
    lb_dist_out[i] = best;
}

// An empty cell's value: minus its reach, the distance less one, at most the
// cap (lb_dist_in holds the distance after the last pass).
@compute @workgroup_size(64)
fn lb_reach_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * LB_ROW;
    if (gid.x >= LB_ROW || i >= lb.cells) {
        return;
    }
    if (lb_majorant[i] <= 0.0) {
        let d = lb_dist_in[i];
        lb_majorant[i] = -f32(min(max(d, 1u) - 1u, LB_REACH_CAP));
    }
}
