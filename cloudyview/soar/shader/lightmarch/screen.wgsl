// witness's march: the camera's rays, and the entry points that draw them:
// lm_pixel into a buffer, lm_screen into soar's frame.

// The ray through image point `at` (pixels, y = 0 at the top), as
// pathtrace.wgsl aims a camera ray.
fn lm_camera_ray(at: vec2<f32>) -> vec3<f32> {
    let tan_half_fov = u.tan_half_fov;
    let ndc_x = (2.0 * at.x / f32(lm.image_size.x) - 1.0) * tan_half_fov;
    let ndc_y = (1.0 - 2.0 * at.y / f32(lm.image_size.y)) * tan_half_fov
              / u.aspect;
    // @domain: forward plus in-plane offsets of the camera's orthonormal basis
    return normalize(u.cam_forward + ndc_x * u.cam_right + ndc_y * u.cam_up);
}

// One sample of the picture along the camera's ray `dir`: the camera's leg
// and, if it meets the sea, the one ray on from it (upward, so it cannot
// meet the sea again). Its carry, and the optical depth of the cloud along
// the camera's leg.
struct LmSample {
    carry: LmCarry,
    depth: f32,
};

fn lm_sample(dir: vec3<f32>, draws: ptr<function, LmDraws>) -> LmSample {
    var carry = LmCarry(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0),
                        vec3<f32>(1.0), vec3<f32>(0.0), 1.0);
    var depth = 0.0;
    var origin = u.cam_origin;
    var d = dir;
    var before = 0.0;
    for (var leg = 0u; leg < 2u; leg = leg + 1u) {
        // The two legs' steps begin at two places of one axis, half of it
        // apart.
        let jitter = lm_lattice((*draws).place.x + leg * 0x80000000u,
                                (*draws).index, LM_LATTICE_1);
        let met = lm_ray(origin, d, jitter, leg == 0u, before, &carry);
        if (leg == 0u) {
            depth = met.x;
        }
        if (met.y < 0.0) {
            break;
        }
        before = before + met.y;
        origin = origin + d * met.y;
        d = lm_meet_sea(origin, d, &carry, draws);
        if (all(d == vec3<f32>(0.0))) {
            break;
        }
    }
    return LmSample(carry, depth);
}

@compute @workgroup_size(8, 8, 1)
fn lm_pixel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + lm.col_base;
    let y = gid.y + lm.row_base;
    if (x >= lm.image_size.x || y >= lm.image_size.y) {
        return;
    }
    let pixel = y * lm.image_size.x + x;
    var rng = mc_stream(pixel, 0u, lm.seed);
    var draws = LmDraws(mc_stream(pixel, 1u, lm.seed),
                        mc_stream(pixel, LM_PLACE, lm.seed), 0u);
    let n = max(lm.sub, 1u);
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < n * n; j = j + 1u) {
        // A stratified point of the pixel: cell (j % n, j / n) of an n x n
        // grid, at a random place in it.
        let cell = vec2<f32>(f32(j % n), f32(j / n));
        let at = vec2<f32>(f32(x), f32(y))
               + (cell + vec2<f32>(mc_rand(&rng), mc_rand(&rng))) / f32(n);
        draws.index = j;
        let s = lm_sample(lm_camera_ray(at), &draws);
        sum = sum + vec4<f32>(s.carry.radiance, s.depth);
    }
    lm_out[pixel] = sum / f32(n * n);
}

// The sample of soar's frame (web/soar/witnessscreen.js), in place of
// glimpse's march (march.wgsl fs_main) and into the same targets: one ray
// through the pixel as camera_ray aims it, sub-pixel jitter included, drawn
// from a stream of its own for each frame of the accumulation. The colour is
// the radiance relative to the sun's, radiance x pi over the sun's
// irradiance per channel, as cloudyview/image.py shows a picture; tone-mapped
// as glimpse's is, or linear without TONE_MAP (the exposure meter). The
// guide (MOTION_GUIDE) is the camera leg's (LmCarry).
@fragment
fn lm_screen(@builtin(position) frag_pos: vec4<f32>) -> MarchOut {
    let cr = camera_ray(frag_pos);
    let px = vec2<u32>(frag_pos.xy);
    let pixel = px.y * u32(u.image_width) + px.x;
    var draws = LmDraws(mc_stream(pixel, cr.frame_index, lm.seed),
                        mc_stream(pixel, LM_PLACE, lm.seed), cr.frame_index);
    let s = lm_sample(cr.dir, &draws);
    let relative = s.carry.radiance * MC_PI / lm.sun_irradiance;
    var out: MarchOut;
    out.guide = vec4<f32>(0.0);
    if (MOTION_GUIDE) {
        out.guide = vec4<f32>(s.carry.guide, 0.0);
    }
    if (!TONE_MAP) {
        out.color = vec4<f32>(relative, 1.0);
        return out;
    }
    out.color = vec4<f32>(tone_map(relative, u.exposure, u.gamma), 1.0);
    return out;
}
