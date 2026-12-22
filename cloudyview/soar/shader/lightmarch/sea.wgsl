// witness's march: where a ray meets the sea (lightmarch/params.wgsl's head,
// "The sea").

// A ray along `dir` meets the sea at `at_sea` carrying `carry`: the sun's
// light off the sea added (the head of the file), and the way on drawn.
// Returns the way on, zero when the ray ends there. In air, the water's
// body sends back the diffuse light without a ray of its own: lm.sea_down,
// scaled to the column by the air's grid, times the body's BRDF toward
// the camera (mc_sea_body's, its way in already in lm.sea_down); the way on
// is then always off a facet, by the sea's sky (seasky.wgsl) or, in
// LM_SEA_TRACED, by the facets' own chances. Without air the body takes a
// ray, as the path tracer's does: nothing renders the sea without air
// (cv.witness and the browser bake in air), but it is the march's one clean
// test of the sea against the tracer (test_lightmarch.py:
// test_the_sea_is_the_tracers and the glint under a thin cloud).
fn lm_meet_sea(at_sea: vec3<f32>, dir: vec3<f32>, carry: ptr<function, LmCarry>,
               draws: ptr<function, LmDraws>) -> vec3<f32> {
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
    if (lm.air_on != 0u) {
        let body = u.water_reflectance
            * (1.0 - mc_fresnel(max(toward.z, 0.0), MC_WATER_N))
            / ((1.0 - MC_SEA_F0) * MC_PI);
        (*carry).radiance = (*carry).radiance + (*carry).scaled * body
            * lm.sea_down * lm_air_grid_ratio(at_sea, lm_air_profile(at_sea.z));
    }
    if (lm.air_on != 0u && lm.sea_sky != LM_SEA_TRACED) {
        return lm_sea_by_table(at_sea, sea, toward, carry, draws);
    }
    // The tracer's own draw: off a facet, by the facets' chances, or without
    // air out of the water too.
    var rng = (*draws).rng;
    let on = mc_sea_onward(u.water_reflectance, sea.xyz, toward, sea.w,
                           vec3<f32>(1.0),
                           select(MC_SEA_REFLECT_SHARE, 1.0, lm.air_on != 0u),
                           &rng);
    (*draws).rng = rng;
    (*carry).scaled = (*carry).scaled * on.thr;
    (*carry).thinned = (*carry).thinned * on.thr;
    (*carry).exact = (*carry).exact * on.thr;
    return on.dir;
}
