// Water on the camera's lens after it flies through cloud: the drops, and what
// they do. lens/view.wgsl, which is joined after this file, draws them.
//
// The two are a module of their own, without the field's shared files. What
// they need of the field is one texel a frame, lens/air.wgsl's: how cloudy it
// is at the camera, and how much of the sun gets there.
//
// A lens holds up to LENS_DROPS drops, each a pool of water with a place on
// the glass, a radius, a shape and a speed. Lengths are in screen heights,
// about the middle of the picture, x right and y down. In cloud droplets land
// everywhere and grow; two that touch become one; one that is too heavy for
// the glass to hold runs down, takes up what it meets, and leaves small beads
// behind it. In clear air no more land, the small ones dry, and the glass
// loses its hold of the large ones over some seconds, so that a lens clears by
// running as well as by drying.
//
// Time goes in steps of LENS_STEP, and a frame is as many of them as fit
// (the hosts' lens clock), so the drops are the same whatever the frame rate.
// Drops are drawn on from the last step at their speed (`since`). Every choice
// is a hash of the drop's slot and the step's number.
//
// A step is three dispatches, each reading what the one before left:
//   cs_begin   the step's number, and the tallies cleared
//   cs_meet    for each drop, the larger one it touches, if any
//   cs_move    the drops after the step, into the other buffer

const LENS_DROPS: u32 = 2048u;
const LENS_WORDS: u32 = 64u;            // LENS_DROPS / 32
const LENS_STEP: f32 = 1.0 / 60.0;      // s
const LENS_NONE: u32 = 0xffffffffu;

// Landing, in cloud.
const LENS_LAND: f32 = 0.45;            // 1/s: how soon an empty slot is filled
const LENS_R_LAND: f32 = 0.0007;        // the least that lands
const LENS_R_LAND_MAX: f32 = 0.0060;    // the most
const LENS_GROW: f32 = 0.0010;          // screen heights a second
// Drying, in clear air: the small ones first.
const LENS_DRY: f32 = 0.00035;          // screen heights a second, and
const LENS_DRY_SMALL: f32 = 1.6e-6;     // this over the radius
const LENS_R_MIN: f32 = 0.0006;         // less than this is no drop
// Running.
const LENS_HOLD: f32 = 0.0145;          // the radius the glass just holds
const LENS_HOLD_CLEAR: f32 = 0.50;      // times that, long after the cloud
const LENS_HOLD_FADE: f32 = 4.0;        // s
const LENS_RUNNING: f32 = 0.80;         // times that for one already running
const LENS_SPEED: f32 = 0.11;           // screen heights a second
const LENS_SPEED_MAX: f32 = 0.6;
const LENS_DRAWN: f32 = 0.55;           // radii a fast one is longer by, behind
// Two drops touch where their edges are this near, in radii.
const LENS_TOUCH: f32 = 0.92;

struct LensFrame {
    aspect: f32,        // the picture's width over its height
    focal: f32,         // the camera's focal length, in screen heights
    down: f32,          // how much of gravity is along the glass, 0 to 1
    pixel: f32,         // a pixel of the output, in screen heights
    // Unit, toward the sun: right, down and forward of the camera.
    sun: vec3<f32>,
    glint: f32,         // how bright the sun is in a drop, in display values
    since: f32,         // s since the last whole step
}

struct Drop {
    at: vec2<f32>,
    r: f32,             // the radius of a round drop of its water; 0: none
    v: f32,             // screen heights a second, down
    // How far from round: ((x, y), (y, -x)) is what is added to the unit
    // matrix to give the squares of its half-axes, over r^2.
    shape: vec2<f32>,
    trail: f32,         // how much farther it runs before it leaves a bead
    look: f32,          // 0 to 1, its own: its outline
}

struct LensHead {
    step: u32,
    alive: atomic<u32>,
    hold: f32,          // what LENS_HOLD is times, from 1 down to _CLEAR
    cloud: f32,         // the air's, for the hosts to read
    // A bit a slot: those that are empty, and drops that leave a bead now.
    empty: array<atomic<u32>, LENS_WORDS>,
    beads: array<atomic<u32>, LENS_WORDS>,
}

@group(0) @binding(0) var<uniform> lens: LensFrame;
@group(0) @binding(1) var lens_air: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> head: LensHead;
@group(0) @binding(3) var<storage, read> drops: array<Drop>;
@group(0) @binding(4) var<storage, read_write> after: array<Drop>;
@group(0) @binding(5) var<storage, read_write> meets: array<u32>;

// Four uniforms in [0, 1) from three integers.
fn lens_hash(a: u32, b: u32, c: u32) -> vec4<f32> {
    var v = vec4<u32>(a, b, c, a ^ (b * 2654435769u)) * 1664525u + 1013904223u;
    v.x += v.y * v.w;  v.y += v.z * v.x;  v.z += v.x * v.y;  v.w += v.y * v.z;
    v = v ^ (v >> vec4<u32>(16u));
    v.x += v.y * v.w;  v.y += v.z * v.x;  v.z += v.x * v.y;  v.w += v.y * v.z;
    return vec4<f32>(v >> vec4<u32>(8u)) * (1.0 / 16777216.0);
}

// Smooth noise over the glass, two at once, each -1 to 1, a lattice cell wide.
fn lens_glass(p: vec2<f32>, salt: u32) -> vec2<f32> {
    let c = floor(p);
    let f = p - c;
    let w = f * f * (3.0 - 2.0 * f);
    let i = vec2<u32>(vec2<i32>(c) + vec2<i32>(4096));
    let a = mix(lens_hash(i.x, i.y, salt).xy, lens_hash(i.x + 1u, i.y, salt).xy, w.x);
    let b = mix(lens_hash(i.x, i.y + 1u, salt).xy, lens_hash(i.x + 1u, i.y + 1u, salt).xy, w.x);
    return 2.0 * mix(a, b, w.y) - 1.0;
}

// A drop's half-width along unit `n`, in its radii (to first order).
fn lens_reach(shape: vec2<f32>, n: vec2<f32>) -> f32 {
    let along = shape.x * (n.x * n.x - n.y * n.y) + 2.0 * shape.y * n.x * n.y;
    return sqrt(max(1.0 + along, 0.1));
}

// How much a running drop is drawn out, 0 to 1.
fn lens_run(v: f32) -> f32 {
    return 1.0 - exp(-v / 0.18);
}

// Where one ends behind, from its middle, in its radii. A fast one is drawn to
// a corner there, and the beads it leaves come off that.
fn lens_behind(v: f32) -> f32 {
    return 1.0 + LENS_DRAWN * lens_run(v);
}

// How far aside a drop at `at` runs for each length down.
fn lens_aside(at: vec2<f32>) -> f32 {
    return 0.35 * lens_glass(at / vec2<f32>(0.05, 0.08), 23u).x
        + 0.21 * lens_glass(at / vec2<f32>(0.016, 0.022), 24u).y;
}

// The bead that `slot` leaves at `step`: its radius over the drop's, how far
// aside it lies (radii), how far the drop runs to the next (radii).
fn lens_bead(slot: u32, step: u32) -> vec3<f32> {
    let h = lens_hash(slot, step, 71u);
    return vec3<f32>(0.10 + 0.24 * h.x * h.x, 0.3 * (h.y - 0.5), 0.35 + 1.9 * h.z * h.z);
}

@compute @workgroup_size(1)
fn cs_begin() {
    head.step += 1u;
    atomicStore(&head.alive, 0u);
    let cloud = textureLoad(lens_air, vec2<i32>(0), 0).x;
    head.cloud = cloud;
    let to = select(LENS_HOLD_CLEAR, 1.0, cloud > 0.0);
    let fade = select(LENS_HOLD_FADE, 0.5, cloud > 0.0);
    // A new buffer is zeros: a lens that has never been wet holds as in cloud.
    let was = select(head.hold, 1.0, head.hold == 0.0);
    head.hold = to + (was - to) * exp(-LENS_STEP / fade);
    for (var k = 0u; k < LENS_WORDS; k++) {
        atomicStore(&head.empty[k], 0u);
        atomicStore(&head.beads[k], 0u);
    }
}

@compute @workgroup_size(64)
fn cs_meet(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let d = drops[i];
    meets[i] = LENS_NONE;
    if (d.r <= 0.0) {
        atomicOr(&head.empty[i / 32u], 1u << (i % 32u));
        return;
    }
    atomicAdd(&head.alive, 1u);
    if (d.v > 0.0 && d.trail <= 0.0) {
        atomicOr(&head.beads[i / 32u], 1u << (i % 32u));
    }
    var largest = 0.0;
    for (var j = 0u; j < LENS_DROPS; j++) {
        let r = drops[j].r;
        // Of two the same size the first is the larger.
        if (r < d.r || r <= largest || (r == d.r && j >= i)) { continue; }
        let to = drops[j].at - d.at;
        let far = dot(to, to);
        let round = r + d.r;
        if (far > 2.6 * round * round) { continue; }
        let n = to / sqrt(max(far, 1e-12));
        let reach = LENS_TOUCH * (r * lens_reach(drops[j].shape, n) + d.r * lens_reach(d.shape, n));
        if (far < reach * reach) {
            largest = r;
            meets[i] = j;
        }
    }
}

// The slot of the k-th drop that leaves a bead now, or LENS_NONE.
fn lens_kth_bead(k: u32) -> u32 {
    var left = k;
    for (var w = 0u; w < LENS_WORDS; w++) {
        var bits = atomicLoad(&head.beads[w]);
        let n = countOneBits(bits);
        if (left >= n) { left -= n; continue; }
        for (; left > 0u; left--) { bits = bits & (bits - 1u); }
        return w * 32u + countTrailingZeros(bits);
    }
    return LENS_NONE;
}

// How many slots before `i` are empty.
fn lens_empty_before(i: u32) -> u32 {
    var n = 0u;
    for (var w = 0u; w < i / 32u; w++) { n += countOneBits(atomicLoad(&head.empty[w])); }
    return n + countOneBits(atomicLoad(&head.empty[i / 32u]) & ((1u << (i % 32u)) - 1u));
}

// What an empty slot becomes: a bead some drop leaves, or one that lands.
fn lens_new(i: u32) -> Drop {
    var d: Drop;
    let from_slot = lens_kth_bead(lens_empty_before(i));
    if (from_slot != LENS_NONE) {
        let p = drops[from_slot];
        let bead = lens_bead(from_slot, head.step);
        d.r = p.r * bead.x;
        let back = p.r * lens_behind(p.v) + 0.8 * d.r;
        d.at = p.at - back * vec2<f32>(lens_aside(p.at), 1.0) + vec2<f32>(p.r * bead.y, 0.0);
        d.shape = vec2<f32>(-0.45 * bead.x / 0.34, 0.0);
        d.look = lens_hash(i, head.step, 5u).x;
        if (d.r < LENS_R_MIN) { d.r = 0.0; }
        return d;
    }
    let h = lens_hash(i, head.step, 1u);
    if (h.x >= head.cloud * LENS_LAND * LENS_STEP) { return d; }
    let g = lens_hash(i, head.step, 2u);
    d.at = vec2<f32>((h.y - 0.5) * lens.aspect, h.z - 0.5);
    d.r = min(LENS_R_LAND / sqrt(max(1.0 - h.w, 1e-6)), LENS_R_LAND_MAX);
    d.look = g.x;
    return d;
}

@compute @workgroup_size(64)
fn cs_move(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    var d = drops[i];
    if (d.r <= 0.0) {
        after[i] = lens_new(i);
        return;
    }
    // Taken up by a larger one, unless that is itself taken up now.
    if (meets[i] != LENS_NONE) {
        if (meets[meets[i]] == LENS_NONE) {
            d.r = 0.0;
            after[i] = d;
            return;
        }
    } else {
        // And what it takes up: volumes add, about their common middle, and
        // the new shape has the second moments of the two.
        var volume = d.r * d.r * d.r;
        var middle = vec2<f32>(0.0);
        var second = 0.25 * d.r * d.r * volume * vec3<f32>(1.0 + d.shape.x, d.shape.y, 1.0 - d.shape.x);
        var taken = false;
        for (var j = 0u; j < LENS_DROPS; j++) {
            if (meets[j] != i) { continue; }
            let o = drops[j];
            let m = o.r * o.r * o.r;
            let to = o.at - d.at;
            volume += m;
            middle += m * to;
            second += m * (0.25 * o.r * o.r * vec3<f32>(1.0 + o.shape.x, o.shape.y, 1.0 - o.shape.x)
                           + vec3<f32>(to.x * to.x, to.x * to.y, to.y * to.y));
            taken = true;
        }
        if (taken) {
            middle /= volume;
            second = second / volume
                - vec3<f32>(middle.x * middle.x, middle.x * middle.y, middle.y * middle.y);
            d.at += middle;
            d.r = pow(max(volume, 0.0), 1.0 / 3.0);
            let whole = 0.5 * (second.x + second.z);
            d.shape = vec2<f32>(0.5 * (second.x - second.z), second.y) / whole;
            d.shape *= min(1.0, 0.6 / max(length(d.shape), 1e-6));
        }
    }
    // Landing on it, and drying.
    let own = lens_hash(i, 0u, 3u);
    if (head.cloud > 0.0) {
        d.r += head.cloud * LENS_GROW * (0.15 + 2.6 * own.x * own.x * own.x) * LENS_STEP;
    } else {
        d.r -= (LENS_DRY + LENS_DRY_SMALL / d.r) * LENS_STEP;
    }
    // Running. The glass holds better in some places than in others.
    let glass = lens_glass(d.at / 0.045, 11u);
    var hold = LENS_HOLD * head.hold * (1.0 + 0.35 * glass.x) / sqrt(max(lens.down, 1e-3));
    if (d.v > 0.0) { hold *= LENS_RUNNING; }
    let over = d.r * d.r / (hold * hold) - 1.0;
    let to = min(LENS_SPEED * max(over, 0.0) * lens.down, LENS_SPEED_MAX);
    d.v += (to - d.v) * (1.0 - exp(-LENS_STEP / 0.10));
    if (to == 0.0 && d.v < 0.006) { d.v = 0.0; }
    if (d.v > 0.0) {
        if (d.trail <= 0.0) {
            let bead = lens_bead(i, head.step);
            d.r *= pow(max(1.0 - bead.x * bead.x * bead.x, 0.0), 1.0 / 3.0);
            d.trail = d.r * bead.z;
        }
        let go = d.v * LENS_STEP;
        d.at += go * vec2<f32>(lens_aside(d.at), 1.0);
        d.trail -= go;
    }
    // A pool settles toward round, all the way only if it runs.
    let much = length(d.shape);
    let stays = select(min(much, 0.22), 0.0, d.v > 0.0);
    let settle = exp(-LENS_STEP / select(0.8, 0.12, d.v > 0.0));
    if (much > stays) { d.shape *= (stays + (much - stays) * settle) / much; }

    let out = max(abs(d.at.x) - 0.5 * lens.aspect, d.at.y - 0.5);
    if (!(d.r >= LENS_R_MIN) || out > 3.0 * d.r) { d.r = 0.0; }
    after[i] = d;
}
