// witness's march: where a ray meets the sea (lightmarch/params.wgsl's head,
// "The sea").

// The facets drawn for the way on from the sea in air (lm_meet_sea).
const LM_SEA_DRAWS: u32 = 4u;

// A ray along `dir` meets the sea at `at_sea` carrying `carry`: the sun's
// light off the sea added (the head of the file), and the way on drawn.
// Returns the way on, zero when the ray ends there. In air, the water's
// body sends back the diffuse light without a ray of its own: lm.sea_down,
// scaled to the column by the air's grid, times the body's BRDF toward
// the camera (mc_sea_body's, its way in already in lm.sea_down); the way on
// is then always off a facet. Without air the body takes a ray, as the
// path tracer's does: nothing renders the sea without air (cv.witness and
// the browser bake in air), but it is the march's one clean test of the sea
// against the tracer (test_lightmarch.py: test_the_sea_is_the_tracers and
// the glint under a thin cloud).
fn lm_meet_sea(at_sea: vec3<f32>, dir: vec3<f32>, carry: ptr<function, LmCarry>,
               rng: ptr<function, vec4<u32>>) -> vec3<f32> {
    let toward = -dir;
    let sea = mc_sea_surface(at_sea, dir, true, lm.pixel_angle, lm.sea_alpha2);
    let lit = mc_sea_sunlit(u.water_reflectance, sea.xyz, toward, u.sun_dir,
                            sea.w);
    var c = vec3<f32>(1.0);
    if (lm.beam_thinned != 0u) {
        c = lm_thin(0.0);
    }
    (*carry).radiance = (*carry).radiance + (*carry).scaled * lm.sun_irradiance
        * lm_air_sun(at_sea.z) * exp(-c * lm_tau_from_outside(at_sea)) * lit;
    let share = MC_SEA_REFLECT_SHARE;
    if (lm.air_on != 0u) {
        let body = u.water_reflectance
            * (1.0 - mc_fresnel(max(toward.z, 0.0), MC_WATER_N))
            / ((1.0 - MC_SEA_F0) * MC_PI);
        (*carry).radiance = (*carry).radiance + (*carry).scaled * body
            * lm.sea_down * lm_air_grid_ratio(at_sea, lm_air_profile(at_sea.z));
    }
    var on = McSeaOnward(vec3<f32>(0.0), vec3<f32>(1.0));
    if (lm.air_on != 0u) {
        // The way on is off a facet, and a facet whose reflection goes
        // below the mean plane or the horizon gives none: one draw leaves
        // about one pixel of the sea in twenty without its reflected sky
        // in a frame, a fifth as bright as its mean or less. So
        // LM_SEA_DRAWS facets are drawn and one of those that give a way
        // on is taken, each as likely, with their share of the draws as
        // its weight: the mean of that many of the tracer's draws, with
        // one ray on. Dark now only when every draw fails.
        var found = 0u;
        for (var k = 0u; k < LM_SEA_DRAWS; k = k + 1u) {
            let one = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                                    vec3<f32>(1.0), 1.0, rng);
            let pick = mc_rand(rng);
            if (any(one.dir != vec3<f32>(0.0))) {
                found = found + 1u;
                if (pick * f32(found) < 1.0) {
                    on = one;
                }
            }
        }
        let part = f32(found) / f32(LM_SEA_DRAWS);
        on.thr = on.thr * part;
        // Zero only for a ray that ends here.
        (*carry).share = part;
    } else {
        on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                           vec3<f32>(1.0), share, rng);
    }
    (*carry).scaled = (*carry).scaled * on.thr;
    (*carry).thinned = (*carry).thinned * on.thr;
    (*carry).exact = (*carry).exact * on.thr;
    return on.dir;
}
