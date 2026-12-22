// witness's march: the sea's sky, a table of the light that comes down on
// the sea.
//
// What the sea shows is the sky and the cloud above it, blurred by its
// facets: seen from a pixel their slopes spread the way on over some twenty
// degrees and more, so one ray off one facet is a noisy sample of a smooth
// thing. The table holds that thing: the radiance a ray going up from the
// sea gathers (the way on, lm_ray without the sun's disc), by where the ray
// goes and along what direction. It belongs to a light, not to a view, and
// is filled once for one, the first time a view has the sea in it.
//
// A ray is filed by where it crosses a plane lm.sea_sky_height above the
// floor, about where the cloud begins, and not by where it left the sea: two
// rays along directions a little apart that cross there at one place see the
// same cloud, however far off they left the sea, so that between two of the
// table's directions the cloud is in its place and not doubled. Texel
// (x, y, z): the place, over the field's extent (repeating with it when it
// is tiled), and z = ring (azimuths + 1) + azimuth, the azimuths' last the
// first again. Ring i of n has the vertical cosine lm_sea_sky_up(i / (n - 1)),
// close by the horizon. The colour is the radiance over lm.flux_scale.
//
// Each texel is the mean of lm.sea_sky_rays rays through its place's square
// and its directions' cell, marched as the way on from the sea is but in
// steps of the angle lm.lod_tan, which the cell is many of.
//
// lm_meet_sea uses it in one of two ways, by lm.sea_sky:
//
//   LM_SEA_TABLE   the light of LM_SEA_LOOKS facets read from the table, and
//                  no ray: what soar flies with. It is the table's blur away
//                  from the real reflection and costs no march.
//   LM_SEA_GUIDED  as many facets drawn, and one ray traced off one of them,
//                  taken with a chance in proportion to the light the table
//                  has for it, and weighted by their mean over its own. The
//                  table then only says where to look: the mean over draws
//                  is the traced facet's exactly, whatever is in it, and the
//                  noise is what the ray finds that the table had not. What
//                  a held view, a still and a video take.
//
// LM_SEA_TRACED reads no table (a light without air has none): one facet by
// its own chances, as the tracer draws it, for tests.
//
// Off an open field's edge there is no cell to read: a way on that crosses
// the plane outside the field's extent is traced in both.

const LM_SEA_TRACED: u32 = 0u;
const LM_SEA_TABLE: u32 = 1u;
const LM_SEA_GUIDED: u32 = 2u;
// The facets drawn. One alone would leave about one pixel of the sea in
// twenty without its reflected sky in a frame, where the facet's reflection
// goes below the mean plane or the horizon.
const LM_SEA_LOOKS: u32 = 8u;

// The table's lowest ring, as the square root of its vertical cosine: 0.23
// degrees up. A lower ray reads this ring where it itself would cross the
// plane if it rose as fast.
const LM_SEA_SKY_LOW: f32 = 0.0632;

// The vertical cosine at `f` of the way up the rings, 0 to 1.
fn lm_sea_sky_up(f: f32) -> f32 {
    let r = mix(LM_SEA_SKY_LOW, 1.0, clamp(f, 0.0, 1.0));
    return r * r;
}

// The table's light for a ray from `at_sea` along `dir`, up: the radiance,
// and 1 in w where the table holds the ray's place (0 off an open field).
fn lm_sea_sky_at(at_sea: vec3<f32>, dir: vec3<f32>) -> vec4<f32> {
    let dims = vec3<f32>(textureDimensions(lm_sea_sky, 0));
    let columns = f32(lm.sea_sky_azimuths) + 1.0;
    let rings = dims.z / columns;
    let up = max(dir.z, LM_SEA_SKY_LOW * LM_SEA_SKY_LOW);
    let place = at_sea.xy + dir.xy * (lm.sea_sky_height / up);
    let uv = (place - u.bmin.xy) / (u.bmax.xy - u.bmin.xy);
    // atan2 of a ray straight up is any azimuth, and there all are the same.
    let around = fract(atan2(dir.y, dir.x + select(0.0, 1e-20, dir.x == 0.0))
                       / MC_TWO_PI) * (columns - 1.0);
    // @domain: up is at least LM_SEA_SKY_LOW squared
    let ring = (sqrt(up) - LM_SEA_SKY_LOW) / (1.0 - LM_SEA_SKY_LOW)
             * (rings - 1.0);
    let lo = min(floor(ring), rings - 2.0);
    let at = lo * columns + around + 0.5;
    let a = textureSampleLevel(lm_sea_sky, lm_air_grid_samp,
                               vec3<f32>(uv, at / dims.z), 0.0).rgb;
    let b = textureSampleLevel(lm_sea_sky, lm_air_grid_samp,
                               vec3<f32>(uv, (at + columns) / dims.z), 0.0).rgb;
    let inside = PERIODIC_DOMAIN
        || (all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)));
    return vec4<f32>(mix(a, b, ring - lo) * lm.flux_scale,
                     select(0.0, 1.0, inside));
}

// The way on from the sea by the table (the head of the file). `sea` is
// mc_sea_surface's normal and slope variance there. In LM_SEA_TABLE the
// light of the facets drawn is added to the carry; the way on is zero when
// nothing is left to trace.
fn lm_sea_by_table(at_sea: vec3<f32>, sea: vec4<f32>, toward: vec3<f32>,
                   carry: ptr<function, LmCarry>,
                   draws: ptr<function, LmDraws>) -> vec3<f32> {
    var light = vec3<f32>(0.0);
    var on = McSeaOnward(vec3<f32>(0.0), vec3<f32>(1.0));
    var whole = 0.0;
    var kept = 1.0;
    let pick = lm_lattice((*draws).place.w, (*draws).index, LM_LATTICE_PICK);
    var left = pick;
    for (var k = 0u; k < LM_SEA_LOOKS; k = k + 1u) {
        let i = (*draws).index * LM_SEA_LOOKS + k;
        let one = mc_sea_off_facet(
            sea.xyz, toward, sea.w, vec3<f32>(1.0), 1.0,
            lm_lattice((*draws).place.y, i, LM_LATTICE_2.x),
            lm_lattice((*draws).place.z, i, LM_LATTICE_2.y));
        if (all(one.dir == vec3<f32>(0.0))) {
            continue;
        }
        let sky = lm_sea_sky_at(at_sea, one.dir);
        if (lm.sea_sky == LM_SEA_TABLE && sky.w > 0.0) {
            light = light + one.thr * sky.rgb;
            continue;
        }
        // A reservoir of one, each way on's chance its light's share: the
        // number that decided one draw, stretched over what it left open,
        // decides the next.
        let w = max(dot(one.thr * sky.rgb, LM_LUMINANCE),
                    1e-9 * lm.flux_scale);
        whole = whole + w;
        let chance = w / whole;
        if (left < chance) {
            on = one;
            kept = w;
            left = left / chance;
        } else {
            left = (left - chance) / max(1.0 - chance, 1e-9);
        }
    }
    let looks = f32(LM_SEA_LOOKS);
    (*carry).radiance = (*carry).radiance + (*carry).scaled * light / looks;
    if (all(on.dir == vec3<f32>(0.0))) {
        return on.dir;
    }
    // Their mean over its own.
    let part = whole / (kept * looks);
    (*carry).share = part;
    (*carry).scaled = (*carry).scaled * on.thr * part;
    (*carry).thinned = (*carry).thinned * on.thr * part;
    (*carry).exact = (*carry).exact * on.thr * part;
    return on.dir;
}

// The table's fill: a texel an invocation, a slab of its z from lm.row_base.
@compute @workgroup_size(4, 4, 1)
fn lm_sea_sky_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lm_sea_sky_out);
    let texel = vec3<u32>(gid.xy, gid.z + lm.row_base);
    if (any(texel >= dims)) {
        return;
    }
    let columns = lm.sea_sky_azimuths + 1u;
    let ring = texel.z / columns;
    let rings = dims.z / columns;
    // The last azimuth is the first again, by the same rays.
    let spoke = (texel.z % columns) % lm.sea_sky_azimuths;
    var rng = mc_stream((ring * columns + spoke) * dims.y + texel.y, texel.x,
                        lm.seed);
    let place = rng;
    var sum = vec3<f32>(0.0);
    for (var j = 0u; j < lm.sea_sky_rays; j = j + 1u) {
        let at = (vec2<f32>(texel.xy)
                  + vec2<f32>(lm_lattice(place.x, j, LM_LATTICE_4.x),
                              lm_lattice(place.y, j, LM_LATTICE_4.y)))
               / vec2<f32>(dims.xy);
        let up = lm_sea_sky_up((f32(ring) - 0.5
                                + lm_lattice(place.z, j, LM_LATTICE_4.z))
                               / f32(rings - 1u));
        let a = MC_TWO_PI * (f32(spoke) - 0.5
                             + lm_lattice(place.w, j, LM_LATTICE_4.w))
              / f32(lm.sea_sky_azimuths);
        let dir = vec3<f32>(sqrt(max(1.0 - up * up, 0.0))
                            * vec2<f32>(cos(a), sin(a)), up);
        // From the sea, back along the way from the plane.
        let over = u.bmin.xy + at * (u.bmax.xy - u.bmin.xy);
        let origin = vec3<f32>(over - dir.xy * (lm.sea_sky_height / up),
                               u.surface_z);
        var carry = LmCarry(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0),
                            vec3<f32>(1.0), vec3<f32>(0.0), 1.0);
        lm_ray(origin, dir, mc_rand(&rng), false, 0.0, &carry);
        sum = sum + carry.radiance;
    }
    textureStore(lm_sea_sky_out, texel,
                 vec4<f32>(sum / (f32(lm.sea_sky_rays) * lm.flux_scale), 0.0));
    atomicAdd(&lm_capped[LM_EVEN_WRITTEN], 1u);
}
