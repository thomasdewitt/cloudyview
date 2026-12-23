// --- the roof surface ---------------------------------------------------------
// What a flat roof is covered in, building by building: black membrane
// (bitumen, EPDM), grey gravel ballast, or a white coating (the "cool
// roof"), the share of each about what an aerial of a city shows. Membrane
// goes down in sheets, a tone apart, with a darker lapped seam between: the
// pattern's mean is exactly 1, so past a few pixels the roof is its own
// albedo and nothing else. A white roof is what makes a roof legible from
// the air at night: it takes the city's glow.
const CITY_ROOF_BLACK: f32 = 0.070;
const CITY_ROOF_GRAVEL: f32 = 0.150;
const CITY_ROOF_WHITE: f32 = 0.420;
const CITY_ROOF_SEAM_W: f32 = 0.06;
const CITY_ROOF_SEAM_K: f32 = 0.55;       // a seam's albedo against its sheet
fn city_roof_albedo(cc: CityCell, h: CityHit, fp: f32) -> f32 {
    if (cc.land_use != CITY_USE_URBAN) {
        return CITY_ROOF_ALBEDO;
    }
    let r = city_rand4(cc.seed ^ vec2<u32>(0x4c957f2du, 0x2c1b3c6du));
    var base = CITY_ROOF_BLACK;
    if (r.x > 0.75) {
        base = CITY_ROOF_WHITE;
    } else if (r.x > 0.45) {
        return CITY_ROOF_GRAVEL;   // ballast: no sheets to see
    }
    // Sheets 1-3 m wide along the roof's long axis, each its own tone in
    // [0.88, 1.12], seams darker; normalised so the mean over a sheet's
    // pitch is 1.
    let w = 1.0 + 2.0 * r.y;
    let along_x = (cc.b1max.x - cc.b1min.x) > (cc.b1max.y - cc.b1min.y);
    let across = select(h.pos.x, h.pos.y, along_x) / w;
    let i = floor(across);
    let tone = 0.88 + 0.24 * city_u01(pcg2d(vec2<u32>(
        cc.seed.x ^ (bitcast<u32>(i32(i)) * 0x9e3779b9u), cc.seed.y)).x);
    let fs = CITY_ROOF_SEAM_W / w;
    let seam = select(1.0, CITY_ROOF_SEAM_K, fract(across) < fs);
    let norm = 1.0 / (1.0 - fs * (1.0 - CITY_ROOF_SEAM_K));
    let pattern = tone * seam * norm;
    // The tones average to 1 over sheets and the seam over a pitch, so the
    // dissolve is to 1 itself.
    return base * mix(pattern, 1.0, smoothstep(0.08, 0.5 * w, fp));
}

// What a shading draw looks at: a hit, its block, and the ray that met it. fp
// is the pixel's footprint at the hit (m/px): the analytic LOD that dissolves
// windows and lamp pools into their means once they are sub-pixel, so the far
// city is smooth glow rather than shimmer. fp is the footprint the city's LOD
// runs on; fp_filter the true pixel's (or a reflection lobe's), which a
// surface's texture is filtered over; direct is false for a surface seen in a
// reflection.
struct CityLook {
    h: CityHit,
    cc: CityCell,
    o: vec3<f32>,
    dir: vec3<f32>,
    fp: f32,
    fp_filter: f32,
    direct: bool,
}

// Surface radiance at a hit, before fog: a function for each of the core's
// classes (hits.wgsl), and for a component's class the component's own
// (cc_*_shade). A shading draw (passes.wgsl) calls its class's by name. One
// function for all, told the class by a constant, draws the same picture and
// compiles for minutes: a compiler is then handed the whole city for each of
// the fifteen draws, and drops all but one class of it only once it has read,
// inlined and folded the rest.

fn city_shade_ground(k: CityLook) -> vec3<f32> {   // see THE STREET SURFACE
    return city_ground_radiance(k.h.pos, k.h.cell, k.cc, k.dir, k.fp);
}

// The city's glow over a hit, and the light a surface there gets from it.
fn city_local_glow(h: CityHit) -> f32 {
    return city_glow_sample(h.pos.xy, 3.0);
}

fn city_fill(local_glow: f32) -> vec3<f32> {
    return CITY_SKYGLOW * (0.5 + 1.5 * local_glow);
}

fn city_shade_relief(k: CityLook) -> vec3<f32> {
    let local_glow = city_local_glow(k.h);
    return city_shell_shade(k.h, k.cc, k.dir, k.fp, city_fill(local_glow),
                            local_glow);
}

fn city_shade_facade(k: CityLook) -> vec3<f32> {   // flat: past the shell
    let f = city_face_at_mass(k.cc, k.h.pos, k.h.normal);
    return city_facade_flat(k.cc, f, k.h, k.dir, k.fp, k.fp_filter, k.direct,
                            city_fill(city_local_glow(k.h)));
}

fn city_shade_roof(k: CityLook) -> vec3<f32> {   // roofs, masts and beacons
    let h = k.h;
    let cc = k.cc;
    let fill = city_fill(city_local_glow(h));
    let moon = u.sun_dir;
    if (h.kind == 4) {   // beacon
        return CITY_BEACON_COLOR;
    }
    if (h.kind == 3) {   // mast steel
        return 0.05 * fill
               + 0.04 * CITY_MOONLIGHT * max(dot(h.normal, moon), 0.0);
    }
    if (h.kind == 2) {   // roof
        var alb = city_roof_albedo(cc, h, k.fp_filter);
        // Parapet ring: the roof edge catches the street glow from below.
        // The ring belongs to whichever tier this roof is — pick the box
        // whose top the hit sits on.
        var rmin = cc.b1min.xy;
        var rmax = cc.b1max.xy;
        if (cc.tiers >= 2 && h.pos.z > cc.b2min.z + 0.5) {
            rmin = cc.b2min.xy;
            rmax = cc.b2max.xy;
        }
        if (cc.tiers >= 3 && h.pos.z > cc.b3min.z + 0.5) {
            rmin = cc.b3min.xy;
            rmax = cc.b3max.xy;
        }
        // A roof above the summit is a crown's: no ring on it (the draw
        // that would say where its edge is costs more than the ring).
        if (h.pos.z > cc.height + 0.5) {
            rmin = vec2<f32>(-1e30);
            rmax = vec2<f32>(1e30);
        }
        let din = min(
            min(h.pos.x - rmin.x, rmax.x - h.pos.x),
            min(h.pos.y - rmin.y, rmax.y - h.pos.y)
        );
        if (din < 1.2) {
            alb = alb * 2.2;
        }
        let base = alb * (fill + CITY_MOONLIGHT * max(moon.z, 0.0));
        return base + cc_roof_detail(cc, h, k.fp, k.fp_filter, k.dir,
                                     k.direct, base);
    }
    // A kind no class claims is a bug, and this is its colour.
    return vec3<f32>(1.0, 0.0, 1.0);
}

// Night ground-fog: extinction toward the hit plus in-scattered city glow.
// The glow source is the mip under the midpoint of the path, coarsened with
// distance — the fog over downtown is orange, the fog over the outskirts is
// barely there.
// The fog's transmittance alone: what a reflection seen THROUGH the
// primary path's fog is multiplied by (city_fog is affine in radiance).
fn city_fog_trans(o: vec3<f32>, dir: vec3<f32>, t_hit: f32,
                  hit_pos: vec3<f32>) -> f32 {
    let z0 = max(o.z, 0.0);
    let z1 = max(hit_pos.z, 0.0);
    let mu = dir.z;
    var tau: f32;
    if (abs(mu) > 1e-6) {
        tau = CITY_FOG_BETA * (CITY_FOG_H / mu)
              * (exp(-z0 / CITY_FOG_H) - exp(-z1 / CITY_FOG_H));
    } else {
        tau = CITY_FOG_BETA * t_hit * exp(-z0 / CITY_FOG_H);
    }
    return exp(-max(tau, 0.0));
}

fn city_fog(radiance: vec3<f32>, o: vec3<f32>, dir: vec3<f32>,
            t_hit: f32, hit_pos: vec3<f32>) -> vec3<f32> {
    let ab = city_fog_ab(o, dir, t_hit, hit_pos);
    return radiance * ab.x + ab.yzw;
}

// The fog as the affine map it is on the surface's radiance: fogged =
// radiance * x + yzw (transmittance, in-scatter). The flat facade needs it
// to average what the eye is shown rather than what the wall emits.
fn city_fog_ab(o: vec3<f32>, dir: vec3<f32>, t_hit: f32,
               hit_pos: vec3<f32>) -> vec4<f32> {
    let ftrans = city_fog_trans(o, dir, t_hit, hit_pos);
    let mid = mix(o.xy, hit_pos.xy, 0.6);
    // @domain: t_hit >= 0
    let lod = 5.0 + log2(1.0 + t_hit / 2000.0);
    // Clamped: over the megatower district the raw mip runs to ~3x the
    // p99.5 level, and unclamped it bleaches the whole frame sepia.
    let glow = min(city_glow_sample(mid, lod), 1.2);
    let in_scatter = (1.0 - ftrans)
        * (CITY_FOG_GLOW * (CITY_FOG_GLOW_AMP * glow) + CITY_FOG_BASE);
    return vec4<f32>(ftrans, in_scatter);
}
