// The lights of the night: what lies behind the clouds over the city, and what
// falls on them.
//
// Three lights fall on a cloud: the moon's beam, the sky's own light, and the
// city's glow from below. The quick light (quicklight/params.wgsl) is made for
// one of each, white and of unit strength, in a colour channel each: the moon in
// the red, a sky even over all directions in the green, a floor glowing evenly
// in the blue. The march gives them their colours and strengths here, and the
// floor's light the glow of the district the point stands over: the city does
// not repeat with the field, so what lights one copy of a cloud from below is
// not what lights the next.

// The strengths, as the radiance of a white surface facing the moon, of the
// sky, and of a street as bright as the brightest districts'.
const NIGHT_MOON: vec3<f32> = vec3<f32>(0.075, 0.102, 0.17);
const NIGHT_SKY: vec3<f32> = vec3<f32>(0.006, 0.008, 0.014);
const NIGHT_FLOOR: vec3<f32> = vec3<f32>(1.0, 0.36, 0.085);

// Only glow above the citywide background lights a cloud base, so a base
// over ordinary sprawl stays moonlit and one over a bright district turns
// amber. The night clouds are dark enough that even a small warm pedestal
// would show on all of them.
const CITY_UPLIGHT_GLOW_BIAS: f32 = 0.25;
// The glow saturates as g / (HALF + g). The brightest district's glow is
// several times an ordinary bright district's, and a linear scale strong
// enough to warm an ordinary cloud base would bleach the whole sky over the
// brightest.
const CITY_UPLIGHT_GLOW_HALF: f32 = 2.5;

// The city's glow about the place xy (world metres), a mean over some `width`
// (m), as a share of NIGHT_FLOOR.
fn city_glow_share(xy: vec2<f32>, width: f32) -> f32 {
    // @domain: a positive max over u.tile_cell, the surface tile's cell size (> 0)
    let lod = clamp(log2(max(width, u.tile_cell) / u.tile_cell),
                    1.0, u.tile_max_lod);
    let g = max(city_glow_sample(city_fold_xy(xy), lod)
                - CITY_UPLIGHT_GLOW_BIAS, 0.0);
    return g / (CITY_UPLIGHT_GLOW_HALF + g);
}

// The flux at p from the three lights' (the channels of `each`). What a
// cloud sees of the city is about as wide as it is high.
fn night_flux(each: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    return each.r * NIGHT_MOON + each.g * NIGHT_SKY
         + each.b * city_glow_share(p.xy, p.z - u.surface_z) * NIGHT_FLOOR;
}

// The night's air, even at every height (u.haze): the light a thing at
// distance t loses to it, and what it gives instead (rgb), and the share of the
// thing's own light that is left (a).
const NIGHT_AIR: vec3<f32> = vec3<f32>(0.012, 0.014, 0.022);
fn night_air(t: f32) -> vec4<f32> {
    let left = exp(-u.haze * t);
    return vec4<f32>((1.0 - left) * NIGHT_AIR, left);
}

// How far a cloud is seen through it: to where a fiftieth of its light is left.
fn night_air_reach() -> f32 {
    return 3.912023 / max(u.haze, 1e-9);
}

// Night sky.
const CITY_NIGHT_HORIZON: vec3<f32> = vec3<f32>(0.006, 0.007, 0.012);
const CITY_NIGHT_ZENITH: vec3<f32> = vec3<f32>(0.0008, 0.0011, 0.0024);
const CITY_SKYGLOW_DOME: vec3<f32> = vec3<f32>(0.90, 0.50, 0.24);
const CITY_SKYGLOW_DOME_AMP: f32 = 0.050;
const CITY_SKYGLOW_DOME_DIST: f32 = 3000.0;
const CITY_SKYGLOW_DOME_SCALE: f32 = 0.09; // e-folding in dir.z
const CITY_STAR_GRID: f32 = 160.0;
const CITY_STAR_FRAC: f32 = 0.10;
const CITY_STAR_RADIUS: f32 = 0.16;  // in star-grid cells
const CITY_STAR_AMP: f32 = 0.05;
// Moon: drawn ~4x the true angular radius — at flight FOV the true disc is
// an unreadable dot, and the crescent is the shot. The crescent's own sun
// sits mostly behind the disc (phase angle ~120 deg) and a little
// below-right, which is what makes the lit limb a waxing crescent rather
// than a half. Earthshine kept near-invisible: an exposed night render
// lifts it fast, and a glowing dark side reads as a full moon in fog.
const CITY_MOON_SIN_R: f32 = 0.018;
const CITY_MOON_DISC: vec3<f32> = vec3<f32>(4.0, 4.1, 4.35);
const CITY_MOON_EARTHSHINE: f32 = 0.005;
const CITY_MOON_TERMINATOR_SOFT: f32 = 0.14;
const CITY_MOON_HALO_G: f32 = 0.78;
const CITY_MOON_HALO_AMP: f32 = 0.008;
const CITY_MOON_BLOOM_W: f32 = 0.0008;
const CITY_MOON_BLOOM: vec3<f32> = vec3<f32>(0.20, 0.22, 0.26);

// The night sky: its smooth light and the points in it.
fn night_sky_radiance(dir: vec3<f32>, moon: vec3<f32>) -> vec3<f32> {
    return night_sky_smooth(dir, moon) + night_sky_points(dir, moon);
}

// The sky's smooth light: a gradient, the city's own glow dome at the skyline,
// and the halo and bloom about the moon.
fn night_sky_smooth(dir: vec3<f32>, moon: vec3<f32>) -> vec3<f32> {
    let zc = clamp(dir.z, 0.0, 1.0);
    var col = mix(CITY_NIGHT_HORIZON, CITY_NIGHT_ZENITH, pow(zc, 0.55));

    // Skyline glow dome: sample the city ahead of the sightline.
    // Into the city frame, through the one entry the trace itself uses.
    let probe_xy = city_camera_origin().xy + dir.xy * CITY_SKYGLOW_DOME_DIST;
    let dome = city_glow_sample(probe_xy, 7.0);
    col = col + CITY_SKYGLOW_DOME * (CITY_SKYGLOW_DOME_AMP * dome)
                * exp(-max(dir.z, 0.0) / CITY_SKYGLOW_DOME_SCALE);

    // The moon's halo and tight bloom.
    let cm = dot(dir, moon);
    let g_h = CITY_MOON_HALO_G;
    let dh = 1.0 + g_h * g_h - 2.0 * g_h * cm;
    let one_minus_gh = 1.0 - g_h;
    let halo = (one_minus_gh * one_minus_gh * one_minus_gh)
        // @domain: d = 1 + g^2 - 2 g cos >= (1 - |g|)^2 >= 0 for |cos| <= 1 (Henyey-Greenstein)
        / max(pow(dh, 1.5), 1e-6);
    col = col + CITY_MOON_HALO_AMP * halo * vec3<f32>(0.75, 0.80, 0.95);
    if (cm > 0.0) {
        let a = CITY_MOON_BLOOM_W / ((1.0 - cm) + CITY_MOON_BLOOM_W);
        col = col + a * CITY_MOON_BLOOM;
    }
    return col;
}

// The stars, and the moon's disc: a crescent in the direction the moonlight
// comes from (u.sun_dir).
fn night_sky_points(dir: vec3<f32>, moon: vec3<f32>) -> vec3<f32> {
    var col = vec3<f32>(0.0);
    // Stars: hashed cells on the dominant-axis cube face, faded into the
    // horizon haze and small enough that subpixel jitter antialiases them.
    let ad = abs(dir);
    var uv: vec2<f32>;
    var face: i32;
    if (ad.z >= ad.x && ad.z >= ad.y) {
        uv = dir.xy / ad.z;
        face = 0;
    } else if (ad.x >= ad.y) {
        uv = dir.yz / ad.x;
        face = 1;
    } else {
        uv = dir.xz / ad.y;
        face = 2;
    }
    let sc = uv * CITY_STAR_GRID;
    let cid = vec2<i32>(floor(sc));
    let sh = city_rand4(pcg2d(vec2<u32>(
        bitcast<u32>(cid.x * 3 + face),
        bitcast<u32>(cid.y)
    )));
    if (sh.x < CITY_STAR_FRAC) {
        let spos = vec2<f32>(cid) + vec2<f32>(0.15) + 0.70 * sh.yz;
        let d = length(sc - spos);
        if (d < CITY_STAR_RADIUS) {
            // @domain: a hash draw, in [0, 1)
            let b = pow(sh.w, 4.0) * (1.0 - d / CITY_STAR_RADIUS);
            col = col + vec3<f32>(0.9, 0.95, 1.0)
                * (CITY_STAR_AMP * b * smoothstep(0.05, 0.25, dir.z));
        }
    }

    let cm = dot(dir, moon);
    let off = dir - moon * cm;
    let sin_r = length(off);
    if (cm > 0.0 && sin_r < CITY_MOON_SIN_R) {
        let r = sin_r / CITY_MOON_SIN_R;
        // The frame's helper axis swaps for x near the zenith, where
        // z x moon would vanish (as the sun's frame does).
        let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0),
                        abs(moon.z) > 0.9);
        // @domain: up is swapped for x when |moon.z| > 0.9: never parallel to moon
        let t1 = normalize(cross(up, moon));
        let t2 = cross(moon, t1);
        let a1 = dot(off, t1) / CITY_MOON_SIN_R;
        let a2 = dot(off, t2) / CITY_MOON_SIN_R;
        let c = sqrt(max(1.0 - r * r, 0.0));
        let n = a1 * t1 + a2 * t2 - c * moon;
        // @domain: a combination of an orthonormal frame with a nonzero coefficient (t1, t2, moon)
        let l = normalize(0.82 * t1 - 0.20 * t2 + 0.55 * moon);
        let lit = smoothstep(
            0.0, CITY_MOON_TERMINATOR_SOFT, dot(n, l));
        let edge = smoothstep(1.0, 0.97, r);
        col = col + CITY_MOON_DISC * edge
              * (lit + CITY_MOON_EARTHSHINE);
    }
    return col;
}
