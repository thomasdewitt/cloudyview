// Water on the camera's lens after it flies through cloud. The look is
// lens.wgsl's, drawn by each host after the accumulation and never into the
// accumulated image. This pass integrates its state, one texel, once per
// presented frame: x = wetness w in [0, 1], y = w*, the level it is heading
// for at the present extinction, z and w = 0. The host puts the step's dt in
// u.lens_dt: the live view's wall-clock frame time (parked or not: the lens
// keeps wetting in cloud and drying out of it while the camera hovers), or a
// video's frame interval. Stills pass no state and are dry.
//
// The wetting law, with sigma the cloud's extinction at the camera (the haze
// is not in it):
//
//   dw/dt = K_WET f (1 - w) - k_dry (1 - f) w,  f = 1 - exp(-sigma L_WET),
//   k_dry = K_DRY in cloud, K_DRY_CLEAR in clear air.
//
// It is linear in w at constant f, so one step of any length is exact:
//
//   w(t + dt) = w* + (w - w*) exp(-a dt),
//   a = K_WET f + k_dry (1 - f),  w* = K_WET f / a.
//
// One step of 2 dt equals two of dt at constant f, so a replay at another
// frame rate sees the same wetness wherever the extinction at the camera
// changes slowly against the frame interval (f is taken at the step's end).
// Dense cloud (f ~ 1) wets the lens in a few seconds; thin cloud only to a
// low level, slowly.
//
// "Clear air" is where the in-cloud law's level, K_WET f / (K_WET f + K_DRY
// (1 - f)), is under LENS_DRY_FLOOR, the wetness that counts as dry anyway:
// f below ~6.7e-4, sigma below ~2.2e-5 m^-1. The test is not sigma == 0
// because a field's clear air can carry a faint positive tail, and the
// camera samples sigma trilinearly. There the lens drains at K_DRY_CLEAR,
// reaching 5% in 5 s. tests/renderer/test_lens_water.py holds the same law in numpy.
const LENS_L_WET: f32 = 30.0;       // m of cloud path that fogs the lens
const LENS_K_WET: f32 = 0.6;        // 1/s
const LENS_K_DRY: f32 = 0.2;        // 1/s, in cloud
const LENS_K_DRY_CLEAR: f32 = 0.6;  // 1/s, in clear air
const LENS_DRY_FLOOR: f32 = 0.002;  // below this, and drying: exactly dry

@fragment
fn fs_lens_state(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<f32> {
    // The previous state.
    let prev = textureLoad(surface_plain, vec2<i32>(0, 0), 0);
    let dt = max(u.lens_dt, 0.0);
    // A NaN extinction reads as none. A comparison with NaN is false, so the
    // select is defined where max(NaN, 0) is left to the implementation.
    let s_raw = sample_sigma(u.cam_origin);
    let sigma = select(0.0, s_raw, s_raw > 0.0);
    let f = 1.0 - exp(-sigma * LENS_L_WET);
    // Clear air: the in-cloud law's level would count as dry. Its
    // denominator is >= min(K_WET, K_DRY) > 0.
    let w_first = LENS_K_WET * f / (LENS_K_WET * f + LENS_K_DRY * (1.0 - f));
    let k_dry = select(LENS_K_DRY_CLEAR, LENS_K_DRY, w_first >= LENS_DRY_FLOOR);
    let a = LENS_K_WET * f + k_dry * (1.0 - f);   // >= min(K_WET, K_DRY) > 0
    let w_star = LENS_K_WET * f / a;
    var w = w_star + (prev.x - w_star) * exp(-a * dt);
    // Dry is exactly 0, so that a dry lens draws nothing at all (lens.wgsl).
    // A state that is not a number starts again dry.
    w = select(w, 0.0, w < LENS_DRY_FLOOR && w_star < LENS_DRY_FLOOR);
    w = select(0.0, w, w >= 0.0);
    return vec4<f32>(w, w_star, 0.0, 0.0);
}
