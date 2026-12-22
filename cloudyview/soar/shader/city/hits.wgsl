// The hit buffer: what a pixel's ray met, as the city's passes hand it on
// (passes.wgsl says which pass writes which).
//
// A hit is four words: the distance t (an f32's bits; 1e30 for none), the
// block it belongs to (two 16-bit integers: the city frame's indices run a
// trace's length past the tile on either side), the kind with a flag above
// it, and the normal, octahedral in two 16-bit fractions (exact along the
// axes, which every box is on). The position is not stored: it is the ray at
// t, computed as the trace computed it.

// What a pass reads: the hits, what the wet street's reflected rays met and
// those rays, and the radiance they bring.
@group(1) @binding(3) var city_hits: texture_2d<u32>;
@group(1) @binding(4) var city_mirror_hits: texture_2d<u32>;
@group(1) @binding(5) var city_mirror_rays: texture_2d<u32>;
@group(1) @binding(6) var city_reflected: texture_2d<f32>;

const CITY_HIT_NONE: u32 = 0xffffu;       // the kind of a miss
const CITY_HIT_NEAR_RELIEF: u32 = 0x10000u;
const CITY_HIT_ADDS: u32 = 0x20000u;      // a reflected miss that adds light

fn city_oct_pack(n: vec3<f32>) -> u32 {
    let s = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(s, 1e-20);
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0),
                                       p >= vec2<f32>(0.0));
    }
    return pack2x16snorm(p);
}

fn city_oct_unpack(w: u32) -> vec3<f32> {
    let p = unpack2x16snorm(w);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let k = max(-n.z, 0.0);
    n = vec3<f32>(n.xy + select(vec2<f32>(k), vec2<f32>(-k),
                                p >= vec2<f32>(0.0)), n.z);
    // @domain: |p| <= 1 on each axis, so the octahedron's point is never 0
    return normalize(n);
}

fn city_hit_pack(h: CityHit, flag: u32) -> vec4<u32> {
    if (!h.hit) {
        return vec4<u32>(bitcast<u32>(1e30), 0u, CITY_HIT_NONE | flag, 0u);
    }
    return vec4<u32>(bitcast<u32>(h.t),
                     (bitcast<u32>(h.cell.x) & 0xffffu)
                         | (bitcast<u32>(h.cell.y) << 16u),
                     u32(h.kind) | flag, city_oct_pack(h.normal));
}

fn city_hit_kind(w: vec4<u32>) -> u32 {
    return w.z & 0xffffu;
}

fn city_hit_near_relief(w: vec4<u32>) -> bool {
    return (w.z & CITY_HIT_NEAR_RELIEF) != 0u;
}

fn city_hit_unpack(w: vec4<u32>, o: vec3<f32>, dir: vec3<f32>) -> CityHit {
    var h: CityHit;
    h.t = bitcast<f32>(w.x);
    h.hit = city_hit_kind(w) != CITY_HIT_NONE;
    h.kind = i32(city_hit_kind(w));
    h.cell = vec2<i32>(bitcast<i32>(w.y << 16u) >> 16u,
                       bitcast<i32>(w.y) >> 16u);
    h.pos = o + h.t * dir;
    h.normal = city_oct_unpack(w.w);
    return h;
}

// A hit's distance as a depth: a power of two times it, so a 32-bit float
// depth buffer orders hits exactly as their distances do. The trace ends at
// CITY_TRACE_RANGE, under half of the scale; a miss is the far plane.
fn city_hit_depth(t: f32) -> f32 {
    return min(t * 1.52587890625e-5, 1.0);   // 2^-16
}

// The classes a shading draw is made for, and the depth each is marked at
// (city_class_depth: sixteenths, exact in any depth format). The manifest's
// class draws name them by number.
const CITY_CLASS_NONE: u32 = 0u;
const CITY_CLASS_GROUND: u32 = 1u;
const CITY_CLASS_FACADE: u32 = 2u;       // a wall as a plain face
const CITY_CLASS_ROOF: u32 = 3u;         // roofs, masts and beacons
const CITY_CLASS_RELIEF: u32 = 4u;       // the facade shell
const CITY_CLASS_SKYWAY: u32 = 5u;
const CITY_CLASS_ROOFTOPWORKS: u32 = 6u;
const CITY_CLASS_SKYBRIDGES: u32 = 7u;
const CITY_CLASS_STREETLIFE: u32 = 8u;
const CITY_CLASS_MANHOLESTEAM: u32 = 9u;
const CITY_CLASS_INDUSTRY: u32 = 10u;
const CITY_CLASS_FURNITURE: u32 = 11u;
const CITY_CLASS_MIRROR_ADDS: u32 = 12u;  // a reflected ray that met nothing

fn city_class_depth(c: u32) -> f32 {
    return f32(c) / 16.0;
}

// A kind no class claims is a bug: it goes to the roofs' draw, which paints
// it magenta (city_shade_roof).
fn city_class(hit: vec4<u32>) -> u32 {
    let kind = city_hit_kind(hit);
    if (kind == CITY_HIT_NONE) {
        return select(CITY_CLASS_NONE, CITY_CLASS_MIRROR_ADDS,
                      (hit.z & CITY_HIT_ADDS) != 0u);
    }
    if (kind == 0u) { return CITY_CLASS_GROUND; }
    if (kind == 1u) { return CITY_CLASS_FACADE; }
    if (kind >= u32(CITY_KIND_SHELL)) { return CITY_CLASS_RELIEF; }
    switch (kind / 100u) {
        case 1u: { return CITY_CLASS_STREETLIFE; }
        case 2u: { return CITY_CLASS_SKYWAY; }
        case 5u: { return CITY_CLASS_SKYBRIDGES; }
        case 6u: { return CITY_CLASS_ROOFTOPWORKS; }
        case 7u: { return CITY_CLASS_INDUSTRY; }
        case 8u: { return CITY_CLASS_FURNITURE; }
        case 9u: { return CITY_CLASS_MANHOLESTEAM; }
        default: { return CITY_CLASS_ROOF; }
    }
}

// --- the reflected hits ---------------------------------------------------
//
// The mirror's pass writes them; the draws that shade them read them back
// with the ground hit they start from. Beside the hit, four words of what
// shading it takes: the reflected ray's direction (octahedral), its weight
// and its lobe's width as half floats, and the radiance the mirror adds by
// itself, as half floats.
struct CityMirrorOut {
    @location(0) hit: vec4<u32>,
    @location(1) ray: vec4<u32>,
}

fn city_mirror_pack(o: CityWetReflection) -> CityMirrorOut {
    let adds = any(o.add > vec3<f32>(0.0));
    return CityMirrorOut(
        city_hit_pack(o.hit, select(0u, CITY_HIT_ADDS, adds)),
        vec4<u32>(city_oct_pack(o.r),
                  pack2x16float(vec2<f32>(o.weight, o.alpha)),
                  pack2x16float(o.add.xy),
                  pack2x16float(vec2<f32>(o.add.z, 0.0))));
}

// The reflection at pixel xy as city_wet_reflection found it, for the ground
// hit at t_ground along the pixel's ray.
fn city_mirror_unpack(xy: vec2<i32>, cr: CameraRay) -> CityWetReflection {
    let t = bitcast<f32>(textureLoad(city_hits, xy, 0).x);
    let hit = textureLoad(city_mirror_hits, xy, 0);
    let ray = textureLoad(city_mirror_rays, xy, 0);
    let weight_alpha = unpack2x16float(ray.y);
    var o: CityWetReflection;
    o.add = vec3<f32>(unpack2x16float(ray.z), unpack2x16float(ray.w).x);
    o.weight = weight_alpha.x;
    o.alpha = weight_alpha.y;
    o.ro = city_mirror_origin(city_camera_origin() + t * cr.dir);
    o.r = city_oct_unpack(ray.x);
    o.hit = city_hit_unpack(hit, o.ro, o.r);
    let spread = 0.5 * o.alpha * o.hit.t;
    o.fp = cr.pixel_angle * (t + o.hit.t) + spread;
    // The texture under the lobe, filtered over its footprint on the true
    // pixel's terms.
    o.fp_filter = filter_pixel_angle() * (t + o.hit.t) + spread;
    return o;
}
