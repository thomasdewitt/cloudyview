// The drops of lens/water.wgsl as they are seen: each a cap of water on the
// glass, and the scene behind refracted by it.
//
// They are drawn over the finished picture, after the accumulation, so that a
// held view converges whatever the lens does, and a lens with no drop on it
// changes nothing. A ray through a drop leaves it up to 41 degrees from where
// it was going, so a drop shows a wide view of the scene, upside down: sky
// below, and sea above. Past the critical angle, near a steep edge, nothing
// comes through, and the edge is dark. All of that is the refraction of a cap;
// what is tuned is its contact angle and how soft its outline is, the lens
// being nearer than the focus.
//
// The scene in a drop is a hundred times smaller than on the screen, so it is
// read from a small copy of the picture (fs_small, then fs_smaller for each
// level under it), which holds no more than a drop can show.

const LENS_WATER_N: f32 = 1.333;
const LENS_SMALL: vec2<f32> = vec2<f32>(128.0, 72.0);
const LENS_SMALL_LAST: f32 = 4.0;       // the small copy's last level
const LENS_SOFT: f32 = 0.0014;          // half the outline's width
const LENS_EDGE: f32 = 52.0;            // degrees: the contact angle,
const LENS_EDGE_SAG: f32 = 10.0;        // more below and less above, when large
const LENS_CURVE: f32 = 0.7;            // of a ray's lean, how far the glass leans with it
const LENS_SUN_WIDE: f32 = 0.03;        // rad: the sun's spark, the least
const LENS_DARK: f32 = 0.45;            // of what is around it, where none comes through

@group(0) @binding(6) var lens_small: texture_2d<f32>;
@group(0) @binding(7) var lens_samp: sampler;

struct LensFull {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> LensFull {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    var out: LensFull;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

// The picture at LENS_SMALL: 8 x 8 of the texels under each of its own.
@fragment
fn fs_small(in: LensFull) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(lens_small, 0));
    let corner = floor(in.uv * LENS_SMALL) / LENS_SMALL;
    var sum = vec3<f32>(0.0);
    for (var k = 0; k < 64; k++) {
        let at = corner + (vec2<f32>(f32(k % 8), f32(k / 8)) + 0.5) / (8.0 * LENS_SMALL);
        sum += textureLoad(lens_small, vec2<i32>(at * size), 0).rgb;
    }
    return vec4<f32>(sum / 64.0, 1.0);
}

// The level under the one bound.
@fragment
fn fs_smaller(in: LensFull) -> @location(0) vec4<f32> {
    return textureSampleLevel(lens_small, lens_samp, in.uv, 0.0);
}

struct Seen {
    @builtin(position) position: vec4<f32>,
    @location(0) p: vec2<f32>,                          // from its middle
    @location(1) screen: vec2<f32>,                     // both in screen heights
    @location(2) @interpolate(flat) r: f32,
    @location(3) @interpolate(flat) shape: vec2<f32>,
    @location(4) @interpolate(flat) run: f32,
    @location(5) @interpolate(flat) look: f32,
}

@vertex
fn vs_drop(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> Seen {
    var out: Seen;
    let d = drops[i];
    out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);       // off the screen
    if (d.r <= 0.0) { return out; }
    let corner = vec2<f32>(f32(vi & 1u), f32((vi >> 1u) & 1u));
    let run = lens_run(d.v);
    let wide = d.r * 1.15 * sqrt(1.0 + length(d.shape)) + 2.0 * LENS_SOFT;
    let p = mix(vec2<f32>(-wide, -wide * lens_behind(d.v)), vec2<f32>(wide), corner);
    let at = d.at + vec2<f32>(0.0, d.v * lens.since);
    out.p = p;
    // One that runs aside leans that way.
    out.screen = at + p + vec2<f32>(p.y * run * lens_aside(d.at), 0.0);
    out.position = vec4<f32>(2.0 * out.screen.x / lens.aspect, -2.0 * out.screen.y, 0.0, 1.0);
    out.r = d.r;
    out.shape = d.shape;
    out.run = run;
    out.look = d.look;
    return out;
}

// The drop at a fragment: premultiplied colour, and how much it covers.
@fragment
fn fs_drop(in: Seen) -> @location(0) vec4<f32> {
    let r = in.r;
    // Into a frame where the drop is a unit disc: a runner is longer behind and
    // narrows there; then the ellipse (a matrix's inverse square
    // root, by its axes).
    var p = in.p / r;
    if (p.y < 0.0) {
        let back = -p.y / (1.0 + LENS_DRAWN * in.run);
        p = vec2<f32>(p.x * (1.0 + 0.40 * in.run * back * back), -back);
    }
    let much = length(in.shape);
    if (much > 1e-4) {
        let long = 1.0 / sqrt(max(1.0 + much, 0.1));
        let short = 1.0 / sqrt(max(1.0 - much, 0.1));
        let e = in.shape / much;
        p = 0.5 * (long + short) * p
            + 0.5 * (long - short) * vec2<f32>(e.x * p.x + e.y * p.y, e.y * p.x - e.x * p.y);
    }
    var rho = length(p);
    let c = p / max(rho, 1e-5);
    // The outline is not a circle: the water stops where the glass lets it.
    let c2 = vec2<f32>(c.x * c.x - c.y * c.y, 2.0 * c.x * c.y);
    let c3 = vec2<f32>(c2.x * c.x - c2.y * c.y, c2.x * c.y + c2.y * c.x);
    let c5 = vec2<f32>(c3.x * c2.x - c3.y * c2.y, c3.x * c2.y + c3.y * c2.x);
    let a = 6.2831853 * vec3<f32>(in.look, fract(in.look * 7.31), fract(in.look * 19.7));
    let large = smoothstep(0.0025, 0.012, r);
    let uneven = (0.02 + 0.06 * large) * (1.0 - 0.6 * in.run);
    rho /= 1.0 + uneven * (dot(c2, vec2<f32>(cos(a.x), sin(a.x)))
                           + 0.8 * dot(c3, vec2<f32>(cos(a.y), sin(a.y)))
                           + 0.35 * dot(c5, vec2<f32>(cos(a.z), sin(a.z))));
    let soft = min((LENS_SOFT + 0.5 * lens.pixel) / r, 0.5);
    let cover = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, rho);
    if (cover <= 0.0) { discard; }

    // The cap's normal there. Its slope grows from none in the middle to the
    // contact angle at the edge, steeper below where a large drop hangs.
    let edge = radians(LENS_EDGE + LENS_EDGE_SAG * large * c.y);
    let s = min(rho, 1.0) * sin(edge);
    let upright = vec3<f32>(c * s, sqrt(max(1.0 - s * s, 0.0)));
    // The glass is curved, as a front lens is: seen from behind its middle, it
    // leans with the ray. A flat one would be met so slantwise toward the edges
    // of a wide view that half of each drop there went dark. The drop's normal
    // is turned as the glass's is, from +z.
    // @domain: the focal length is positive
    let glass = normalize(vec3<f32>(LENS_CURVE * in.screen, lens.focal));
    let turn = vec3<f32>(-glass.y, glass.x, 0.0);
    let normal = upright + cross(turn, upright)
        + cross(turn, cross(turn, upright)) / (1.0 + glass.z);
    // In through the glass, out through the cap.
    // @domain: the focal length is positive
    let ray = normalize(vec3<f32>(in.screen, lens.focal));
    let inside = refract(ray, -glass, 1.0 / LENS_WATER_N);
    let outside = refract(inside, -normal, LENS_WATER_N);
    let footprint = lens.pixel * lens.focal * 1.5 / r;
    let here = in.screen / vec2<f32>(lens.aspect, 1.0) + 0.5;
    var colour = LENS_DARK * textureSampleLevel(lens_small, lens_samp, here, 3.0).rgb;
    let through = dot(outside, outside);
    if (through > 0.0) {
        let ci = dot(inside, normal);
        let ct = dot(outside, normal);
        let across = (LENS_WATER_N * ci - ct) / (LENS_WATER_N * ci + ct);
        let along = (ci - LENS_WATER_N * ct) / (ci + LENS_WATER_N * ct);
        let passed = 1.0 - 0.5 * (across * across + along * along);
        let to = outside.xy * lens.focal / max(outside.z, 0.05);
        let uv = clamp(to / vec2<f32>(lens.aspect, 1.0) + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
        let level = clamp(log2(max(footprint * LENS_SMALL.y, 1.0)), 0.0, LENS_SMALL_LAST);
        colour = mix(colour, textureSampleLevel(lens_small, lens_samp, uv, level).rgb, passed);
        // The sun, which is a point at this size.
        let wide = max(LENS_SUN_WIDE, 0.9 * lens.pixel / r);
        let spread = LENS_SUN_WIDE / wide;
        let lit = textureLoad(lens_air, vec2<i32>(0), 0).y;
        colour += lens.glint * lit * passed * spread * spread
            * exp(-(1.0 - dot(outside, lens.sun)) / (wide * wide));
    }
    return vec4<f32>(min(colour, vec3<f32>(1.0)) * cover, cover);
}
