// The air at the camera, for the water on its lens (lens/water.wgsl): one
// texel, drawn once a frame. x is how fast the lens wets, 0 to 1: the share of
// light that LENS_L_WET of the cloud at the camera would take out, rain counted
// as cloud of as much water. (The haze is not in it.) y is how much of the sun's
// light gets to the camera through the cloud, for its spark in the drops.

const LENS_L_WET: f32 = 30.0;           // m
// The water in rain over that in cloud of the same extinction: as their
// effective radii, 600 um and 10.
const LENS_RAIN: f32 = 60.0;
// Less than this is clear air, and exactly 0: a field's clear air can carry a
// faint positive tail, and a lens in it has to dry.
const LENS_FAINT: f32 = 7e-4;
const LENS_SUN_STEPS: i32 = 192;
const LENS_SUN_FAR: f32 = 60000.0;      // m

@fragment
fn fs_lens_air() -> @location(0) vec4<f32> {
    // A NaN extinction reads as none. A comparison with NaN is false, so the
    // select is defined where max(NaN, 0) is left to the implementation.
    let s = sample_sigma(u.cam_origin)
          * dot(kinds_at(u.cam_origin), vec3<f32>(1.0, 1.0, LENS_RAIN));
    let f = 1.0 - exp(-select(0.0, s, s > 0.0) * LENS_L_WET);

    // To the top of the field, in steps that grow with distance.
    let top = max(u.bmax.z - u.cam_origin.z, 0.0);
    let far = min(top / max(u.sun_dir.z, 1e-3), LENS_SUN_FAR);
    var tau = 0.0;
    var before = 0.0;
    for (var k = 1; k <= LENS_SUN_STEPS; k++) {
        let x = f32(k) / f32(LENS_SUN_STEPS);
        let t = far * x * x;
        let there = sample_sigma(u.cam_origin + 0.5 * (before + t) * u.sun_dir);
        tau += select(0.0, there, there > 0.0) * (t - before);
        before = t;
    }
    let lit = select(0.0, exp(-tau), u.sun_dir.z > 0.0);
    return vec4<f32>(select(0.0, f, f >= LENS_FAINT), lit, 0.0, 0.0);
}
