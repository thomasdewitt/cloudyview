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
// beyond it, in every direction, that are empty too. It is bricks.wgsl's
// grid, which the host builds (bricks.BrickBuilder) with the cells as its
// bricks.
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
// three. At a scattering in cloud the angle is drawn from the mean of the
// three channels' phase functions (a channel at even odds), and every
// channel takes it as its own: the weights then part only by the albedos
// and the air, not by each angle's density under each channel's function,
// which made the flux's colour blotchy where light has scattered often.
// Measured 2026-12-17 against each channel's own function, the way before
// (benchmarking/2026-12-16-witness: blotches.py, score_air.py), at 67
// million photons over the sea at 5 m/s: the picture's colour noise in
// cloud fell 3 to 7 times (R/G 7, B/G 3.5; luminance's by 10 to 25 %);
// against the path tracer the light's sum per channel moved by at most
// 0.75 % on the four tiled demos' eight views (luminance's by 0.1 %) and
// 0.9 % on TWP-ICE's two (0.6 %), and the cells' flux by 0.2 %.
// The march's first scattering keeps each channel's own function.
//
// Integer tallies. A lane adds up what its photon leaves in one cell in
// float32 and, on leaving the cell, adds the sum to that cell's counter, one
// per channel, atomically, in fixed point (lb.unit integers per weight
// metre) rounded up or down at random with the photon's own stream. What a
// photon adds and where depends on the photon alone (its stream is seeded by
// its number), and integer addition is the same in any order, so the tally
// should not depend on which lane ran which photon, or when. It does, in
// the last bits, with ice and the sea together (congestus, 2026-12-17): the
// same photons run one dispatch a batch or 4096 differ in under a tenth of
// a percent of the cells' values, each by a few percent of the cell's
// noise. Not without the ice, nor without the sea, nor on DYCOMS; not when
// the shader also writes out each photon's end (every photon then ends the
// same either way); and one event a dispatch differs too, so it is not the
// loop's unrolling. The cause is not found. Over 8 seeds at 16 million
// photons the sums differ in one seed, by at most 5e-7 of themselves,
// against 1e-4 to 8e-4 between seeds: no bias, measured. A counter that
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
// plane z = u.surface_z: black, or with lb.sea_on the sea), thinning
// exponentially with height above z = 0, met by transport.wgsl's closed
// forms; the haze has one extinction
// (one relative humidity, for now). There is no sky table then: the sky is
// the sun's light scattered by the air, and it comes with the sun's photons.
// The walk is no longer the box's but the column's: from the floor up without
// end, over the box's footprint and a margin lb.margin of clear air about it,
// wrapped in x and y with the period lb.period (from lb.domain_lo). Light that
// has never scattered off the box's cloud (a droplet or an ice crystal,
// lb_scatter; the air's scatterings and the sea's do not count) is the clear
// sky's, the same everywhere along x and y, so wrapping it is exact, but for
// the cloud it crossed without scattering: the box's shadow, carried round to
// the opposite wall. Light that has scattered off cloud is not, and in an open
// field a photon that has and reaches the period's wall is let go there rather
// than wrapped into the box's image. Crossing the box's clear air does not
// count: a box without cloud gives the tiled clear column's light
// (clear_column.py; marked on entering the box, as before 2026-12-17,
// TWP-ICE's box emptied of its cloud held 0.58 to 0.91 of it level by level).
// A tiled field has no margin, wraps everything, and its column is exact.
//
// A sun photon starts at its first scattering, drawn in closed form along
// the sun's ray from the top of the air at a point uniform over the period,
// or, if that scattering would be below the box's top, on the plane of the
// box's top, still in the beam. A photon leaves by the top when it rises
// with no scattering in air ahead, and ends at a black floor. The sea sends
// it on as the path tracer's does (mc_sea_onward: off a facet, or out of the
// water's body), at the slopes' variance lb.sea_alpha2, and the march must
// then draw the same sea (lightmarch.py raises otherwise). Where the box is,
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
// cell with cloud adds its tally to the level of the cell's centre, in the
// bin of the direction the photon has as it leaves the cell; every stretch
// outside the cells with cloud is cut at the levels' bounds. (A cell on
// uneven levels may be taller than several levels: one at the centre
// would put a clear cell's light at the wrong height.) The same
// buffer counts the weight that leaves by the top, that reaches the floor,
// that is let go at the period's wall and that the sea sends back up, for
// the host's check that the energy adds up.
//
// The air's grid. Under a cloud the air's light is not the period's
// average, and the cells keep none where they are empty. So the bake also
// keeps the clear air's flux on a coarse grid over the period: columns
// lb.grid_cell wide from lb.domain_lo, wrapped with the period, on the
// profile's levels up to lb.grid_dims.z of them, in lb_level past the
// profile's words. Every stretch the profile takes below the grid's top is
// cut at the columns' bounds too. A cell with cloud adds none: the march
// reads its own flux there, and the light in a cloud is not the clear air's
// beside it (the host divides by each grid cell's volume outside the cells
// with cloud).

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
    // Voxels per cell side. A spare. 1 when the floor is the sea (with air
    // only), and its slopes' variance (as lightmarch.wgsl's lm.sea_alpha2).
    cell_voxels: u32,
    spare_axis: u32,
    sea_on: u32,
    sea_alpha2: f32,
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
    // The air's grid (the head of the file): its columns' size (m), its
    // integers per weight metre, its first word in lb_level, and its
    // columns along x and y and its levels.
    grid_cell: vec2<f32>,
    grid_unit: f32,
    grid_base: u32,
    grid_dims: vec3<u32>,
    spare4: u32,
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
    // molecules, 2 the haze), and LB_OFF_CLOUD once it has scattered off
    // the box's cloud;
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
const LB_OFF_CLOUD: u32 = 4u;

struct LbStatus {
    // The round's next ticket. Lanes that found the tickets gone. Photons
    // finished. Counters that would have wrapped (must stay 0). Tentative
    // collisions where the field exceeded its cell's majorant (must stay
    // 0). lb_pack's count. Events taken, 64 bits in two words. Photons cut
    // short at LB_MAX_EVENTS events (reported). The largest counter of the
    // last round, as lb_fold found it (the host keeps it under a quarter of
    // the counters' range by its choice of lb.unit). Stretches of air whose
    // tally needed more than LB_PROFILE_PIECES pieces (must stay 0: the host
    // raises). The cells lb_fold folded this round (the host raises unless
    // it is every cell: a job the driver ends part-way is reported done).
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
    capped: atomic<u32>,
    folded: atomic<u32>,
};

@group(2) @binding(0) var<uniform> lb: LbParams;
// Per cell, as the head of the file says: the majorant (m^-1), or minus the
// empty reach (bricks.wgsl's grid).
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
// Where lb_pack moves the lanes still in flight.
@group(2) @binding(16) var<storage, read_write> lb_lanes_to: array<LbLane>;
// The air's profile (the head of the file): LB_LEVEL_COPIES copies of
// 3 lb.levels LB_BINS + 12 counters, each level's bins' red, green and blue,
// then the weight per channel that left by the top, that reached the floor,
// that was let go at the period's wall and that the sea sent back up, all
// in integers per lb.level_unit weight metres (the last twelve as weight
// times lb.level_dz).
@group(2) @binding(17) var<storage, read_write> lb_level: array<atomic<u32>>;

const LB_LUM: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// Dispatches of one thread per cell come in rows of this many (2^21: 32768
// workgroups of 64, under the 65535 a dimension may have).
const LB_ROW: u32 = 2097152u;
// A photon that takes this many events is ended, and counted (lb_status.cut):
// a guard against a path that would never leave (in a tiled field, one
// running almost level between clouds).
const LB_MAX_EVENTS: u32 = 16777216u;
// The most pieces one stretch of air is cut into for its tally (lb_profile):
// past this the rest of it is not tallied, and the host raises.
const LB_PROFILE_PIECES: u32 = 65536u;
// Copies of the air's profile, a photon adding to copy (its number mod this),
// and its bins of direction per level (the head of the file).
const LB_LEVEL_COPIES: u32 = 8u;
const LB_MU_BINS: u32 = 24u;
const LB_PHI_BINS: u32 = 16u;
const LB_BINS: u32 = 384u;
const LB_SLOT_TOP: u32 = 0u;
const LB_SLOT_FLOOR: u32 = 3u;
const LB_SLOT_WALL: u32 = 6u;
const LB_SLOT_SEA: u32 = 9u;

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
// remainder of a negative number is not the same on every backend. Nor is
// a float's quotient: a driver may divide by multiplying with 1 / m (RADV
// does), and for a whole multiple of n the quotient then falls just short
// of a whole number and the result is n, not 0; so a result a period off
// is put back. Exact for |x| under some 2^23.
fn lb_wrap_index(x: i32, n: i32) -> i32 {
    let f = f32(x);
    let m = f32(n);
    var r = i32(f - m * floor(f / m));
    if (r >= n) {
        r = r - n;
    }
    if (r < 0) {
        r = r + n;
    }
    return r;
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
        if (lb.air_on != 0u && lb.levels > 0u && lb_majorant[cell] > 0.0) {
            // A clear cell's stretches went to the profile as they were
            // flown (lb_move).
            let c = lb_unflat(cell);
            var centre = u.bmin + (vec3<f32>(c) + 0.5) * lb.cell_size;
            if (UNEVEN_LEVELS) {
                centre.z = 0.5 * (level_cell_face_z(c.z, lb.cell_voxels)
                                  + level_cell_face_z(c.z + 1, lb.cell_voxels));
            }
            let k = i32(floor((centre.z - u.surface_z) / lb.level_dz));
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

// `value` added to the air's grid in column c (its image in the period, for
// one past the period's side), level k.
fn lb_grid_add(c: vec2<i32>, k: i32, value: vec3<f32>,
               rng: ptr<function, vec4<u32>>) {
    let n = vec2<i32>(lb.grid_dims.xy);
    let cell = (u32(lb_wrap_index(c.x, n.x)) * lb.grid_dims.y
                + u32(lb_wrap_index(c.y, n.y))) * lb.grid_dims.z + u32(k);
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        let v = u32(floor(max(value[ch], 0.0) * lb.grid_unit + mc_rand(rng)));
        if (v != 0u) {
            let before = atomicAdd(&lb_level[lb.grid_base + 3u * cell + ch], v);
            if (before + v < before) {
                atomicAdd(&lb_status.overflow, 1u);
            }
        }
    }
}

// The index of the slab of width `size` from `lo` that x is in, along a ray
// whose component there is d: a point on a bound is in the slab ahead.
fn lb_slab(x: f32, lo: f32, size: f32, d: f32) -> i32 {
    let f = (x - lo) / size;
    return i32(select(floor(f), ceil(f) - 1.0, d < 0.0));
}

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

// Add `value` per channel to the profile's counter `slot` (a level's first, or
// an LB_SLOT_*, past the levels), in the copy of photon `photon`.
fn lb_level_add(photon: u32, slot: u32, value: vec3<f32>,
                rng: ptr<function, vec4<u32>>) {
    let stride = 3u * lb.levels * LB_BINS + 12u;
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
// the air's profile and its grid, cut at the levels' bounds and, below the
// grid's top, the columns', each piece with its weight at its middle. A walk
// on the indices of the level and the column, each bound's distance taken
// from the stretch's start: each step crosses one bound, however long the
// stretch and however near level the ray. (A level and column found afresh
// from the point at each step stall where the point's float spacing over
// |d.z| is more than the step: 40 km up, a ray 6e-4 from level.)
fn lb_profile(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
              length: f32) {
    let d = (*ln).dir;
    // A level ray with no end stays in its level for ever: nothing to tally.
    if ((*ln).tallied == 0u || lb.levels == 0u || length <= 0.0
        || (length >= 0.5 * MC_FAR && abs(d.z) < 1e-6)) {
        return;
    }
    let bin = lb_dir_bin(d);
    let p = (*ln).pos;
    let z0 = p.z - u.surface_z;
    let top = lb.level_dz * f32(lb.levels);
    if (z0 < 0.0 || (z0 >= top && d.z >= 0.0)) {
        return;
    }
    var t = 0.0;
    if (z0 >= top) {
        // From above the profile, down to its top.
        t = (top - z0) / d.z;
    }
    let levels = i32(lb.levels);
    let grid_levels = i32(lb.grid_dims.z);
    var k = clamp(lb_slab(z0 + d.z * t, 0.0, lb.level_dz, d.z), 0, levels - 1);
    // The column, found where the stretch is (or comes down) into the grid.
    var c = vec2<i32>(0);
    var c_found = false;
    var n = 0u;
    loop {
        if (t >= length) {
            return;
        }
        if (n >= LB_PROFILE_PIECES) {
            atomicAdd(&lb_status.capped, 1u);
            return;
        }
        n = n + 1u;
        let in_grid = k < grid_levels;
        if (in_grid && !c_found) {
            let xy = p.xy + d.xy * t;
            c = vec2<i32>(
                lb_slab(xy.x, lb.domain_lo.x, lb.grid_cell.x, d.x),
                lb_slab(xy.y, lb.domain_lo.y, lb.grid_cell.y, d.y));
            c_found = true;
        }
        // The nearest bound ahead: 0 or 1 a column's side, 2 the level's,
        // 3 none before the stretch's end.
        var t_next = length;
        var cross = 3u;
        if (abs(d.z) > 1e-9) {
            let bound = lb.level_dz * f32(select(k, k + 1, d.z > 0.0));
            let tb = (bound - z0) / d.z;
            if (tb < t_next) {
                t_next = tb;
                cross = 2u;
            }
        }
        if (in_grid) {
            for (var axis = 0u; axis < 2u; axis = axis + 1u) {
                if (abs(d[axis]) > 1e-9) {
                    let bound = lb.domain_lo[axis] + lb.grid_cell[axis]
                        * f32(select(c[axis], c[axis] + 1, d[axis] > 0.0));
                    let tb = (bound - p[axis]) / d[axis];
                    if (tb < t_next) {
                        t_next = tb;
                        cross = axis;
                    }
                }
            }
        }
        // Rounding can put a bound a hair behind t: a piece of nothing, and
        // the index moves on.
        let piece = max(t_next - t, 0.0);
        if (piece > 0.0) {
            let w = lb_weight_at(ln, (*ln).s + t + 0.5 * piece, false) * piece;
            lb_level_add((*ln).photon, 3u * (u32(k) * LB_BINS + bin), w, rng);
            if (in_grid) {
                lb_grid_add(c, k, w, rng);
            }
        }
        if (cross == 3u) {
            return;
        }
        t = max(t, t_next);
        if (cross == 2u) {
            k = k + select(-1, 1, d.z > 0.0);
            if (k < 0 || k >= levels) {
                return;
            }
            if (k >= grid_levels) {
                c_found = false;
            }
        } else {
            c[cross] = c[cross] + select(-1, 1, d[cross] > 0.0);
        }
    }
}

// The photon moves `t` metres along its ray, tallied in its cell (in the box
// and its cell is a single one), and in the profile unless that cell has
// cloud; with air its weight is the one at the stretch's middle.
fn lb_move(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>, t: f32,
           in_cell: bool) {
    if (lb.air_on != 0u) {
        (*ln).w = lb_weight_at(ln, (*ln).s + 0.5 * t, false);
        if (!in_cell || lb_majorant[(*ln).cell] <= 0.0) {
            lb_profile(ln, rng, t);
        }
    }
    if (in_cell) {
        lb_cover(ln, rng, t);
    }
    (*ln).s = (*ln).s + t;
}

// The cell p is in, unclamped: in a tiled field perhaps past the stored
// grid's side.
fn lb_cell_at(p: vec3<f32>) -> vec3<i32> {
    var c = vec3<i32>(floor((p - u.bmin) / lb.cell_size));
    if (UNEVEN_LEVELS) {
        c.z = level_cell_z(p.z, lb.cell_voxels);
    }
    return c;
}

// The cell a point of the box (or of its faces, to rounding) is in.
fn lb_cell_of(p: vec3<f32>) -> u32 {
    let dims = vec3<i32>(lb.cell_dims);
    return lb_flat(clamp(lb_cell_at(p), vec3<i32>(0), dims - vec3<i32>(1)));
}

// The photon ends at the floor (`slot` LB_SLOT_FLOOR), by the top, or at the
// period's wall, with the weight it has there.
fn lb_leave(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
            slot: u32, w: vec3<f32>) {
    lb_level_add((*ln).photon, 3u * lb.levels * LB_BINS + slot,
                 w * lb.level_dz, rng);
    lb_finish(ln, rng);
}

// The photon meets the sea at pos (the head of the file): its weight is
// tallied as reaching the floor, and the sea sends it on, that weight
// tallied as the sea's, or ends it.
fn lb_sea(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>) {
    let w = (*ln).w;
    let tail = 3u * lb.levels * LB_BINS;
    lb_level_add((*ln).photon, tail + LB_SLOT_FLOOR, w * lb.level_dz, rng);
    let d = (*ln).dir;
    let sea = mc_sea_surface((*ln).pos, d, false, 0.0, lb.sea_alpha2);
    let on = mc_sea_onward(u.water_reflectance, sea.xyz, -d, sea.w, w,
                           MC_SEA_REFLECT_SHARE, rng);
    if (all(on.dir == vec3<f32>(0.0))) {
        lb_finish(ln, rng);
        return;
    }
    lb_level_add((*ln).photon, tail + LB_SLOT_SEA, on.thr * lb.level_dz, rng);
    (*ln).dir = on.dir;
    lb_scattered(ln, rng, on.thr);
}

// --- where photons start ------------------------------------------------------------

// Put the photon at p, a point of the box's surface, heading into the box
// along d.
fn lb_place(ln: ptr<function, LbLane>, rng: ptr<function, vec4<u32>>,
            p: vec3<f32>, d: vec3<f32>) {
    // A point on a high face is in the last cell; a point of a tiled
    // field's top is in the box in x and y, and only rounding could put it
    // out of the grid.
    (*ln).pos = p;
    (*ln).dir = d;
    (*ln).cell = lb_cell_of(p);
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
// share of the extinction there, its albedo, and a new direction from the
// mean of its three channels' phase functions (Colour, at the top).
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
    (*ln).air_kind = (*ln).air_kind | LB_OFF_CLOUD;
    if (lb.air_on != 0u) {
        (*ln).w = lb_weight_at(ln, (*ln).s, false);
    }
    // A channel at even odds: the angle then follows the mean of the three
    // phase functions, which every channel takes as its own (Colour, above).
    let drawn = mc_phase_sample(table, min(u32(mc_rand(rng) * 3.0), 2u), rng);
    let w = (*ln).w * select(lb.liquid_albedo, lb.ice_albedo, is_ice);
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
    if (UNEVEN_LEVELS) {
        lo.z = level_cell_face_z(c.z - k, lb.cell_voxels);
        hi.z = level_cell_face_z(c.z + k + 1, lb.cell_voxels);
    }
    // The outermost cells end on the box's own faces, exactly. A face
    // computed from the cell's index can round to just inside the box; a
    // photon leaving there at a shallow angle would still have box ahead of
    // it, enter it again and leave again, without end.
    let past = c + vec3<i32>(k + 1) >= vec3<i32>(lb.cell_dims);
    let first = c - vec3<i32>(k) <= vec3<i32>(0);
    lo.z = select(lo.z, u.bmin.z, first.z);
    hi.z = select(hi.z, u.bmax.z, past.z);
    if (!PERIODIC_DOMAIN) {
        lo = select(lo, u.bmin, first);
        hi = select(hi, u.bmax, past);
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
        let at = lb_cell_at(p);
        for (var b = 0u; b < 3u; b = b + 1u) {
            if (b != axis) {
                next[b] = clamp(at[b], c[b] - k, c[b] + k);
            }
        }
    }
    let dims = vec3<i32>(lb.cell_dims);
    (*ln).pos = p;
    if (PERIODIC_DOMAIN) {
        // Back into the stored grid, and the position by as many whole
        // periods: on the way out by the top or the floor too, where the
        // air takes the photon from the period's walls.
        // The periods counted from the wrapped cell, in whole numbers: a
        // float's quotient need not agree with lb_wrap_index (it says why).
        let inside = vec2<i32>(lb_wrap_index(next.x, dims.x),
                               lb_wrap_index(next.y, dims.y));
        let turns = vec2<f32>((next.xy - inside) / dims.xy);
        next = vec3<i32>(inside, next.z);
        (*ln).pos = vec3<f32>(p.xy - turns * (u.bmax.xy - u.bmin.xy), p.z);
    } else if (any(next.xy < vec2<i32>(0)) || any(next.xy >= dims.xy)) {
        lb_out(ln, rng);
        return 0u;
    }
    if (next.z < 0 || next.z >= dims.z) {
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
        if (lb.sea_on != 0u) {
            lb_sea(ln, rng);
        } else {
            lb_leave(ln, rng, LB_SLOT_FLOOR, (*ln).w);
        }
    } else if (what == 2u) {
        (*ln).pos = clamp(q, u.bmin, u.bmax);
        (*ln).cell = lb_cell_of((*ln).pos);
    } else {
        let axis = what - 3u;
        if (!PERIODIC_DOMAIN && ((*ln).air_kind & LB_OFF_CLOUD) != 0u) {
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
var<workgroup> lb_wg_folded: atomic<u32>;

@compute @workgroup_size(64)
fn lb_fold(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        atomicStore(&lb_wg_largest, 0u);
        atomicStore(&lb_wg_folded, 0u);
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
        atomicAdd(&lb_wg_folded, 1u);
    }
    atomicMax(&lb_wg_largest, most);
    workgroupBarrier();
    if (li == 0u) {
        atomicMax(&lb_status.largest, atomicLoad(&lb_wg_largest));
        atomicAdd(&lb_status.folded, atomicLoad(&lb_wg_folded));
    }
}
