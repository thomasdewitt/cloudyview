// witness's march: one ray through the cloud and the air about it.

// What a ray carries along: its radiance; its transmittance, the
// similarity-scaled cloud's times the air's; the cloud's optical depth it has
// come through, each kind's part (ice.wgsl), which tells the
// transmittance the first scattering is seen through from that one
// (lm_first_more); and, with MOTION_GUIDE, the motion guide of what the
// camera's leg sees (guide.wgsl's: sum w / t, sum w / t^2, sum w, t in
// GUIDE_UNIT_M), w the opacity of the cloud alone along the leg, and the
// floor's. `share` is the part of its transmittance that is no measure of
// how far the ray is worth following: 1, but for the way on from the sea
// in air, where it is the share of the facets drawn that gave a way
// (lm_meet_sea).
//
// (These, and what else lm_ray keeps from turn to turn, are few on purpose: a
// card runs as many rays side by side as it has registers for, and what a turn
// needs that can be worked out again is not kept.)
struct LmCarry {
    radiance: vec3<f32>,
    scaled: vec3<f32>,
    cloud: vec3<f32>,
    guide: vec3<f32>,
    share: f32,
};

// The cloud's optical depth so far, of every kind.
fn lm_depth(carry: LmCarry) -> f32 {
    return carry.cloud.x + carry.cloud.y + carry.cloud.z;
}

// By how much the cloud's extinction for the first scattering is over the
// similarity-scaled one, over the exact one: for the cloud thinned by c
// (lm.through 0), as it is (1), or exact (2). Never under 0: a phase
// function's mean cosine is more than its peak's share.
fn lm_first_more(albedo: vec3<f32>, g: vec3<f32>) -> vec3<f32> {
    if (lm.through == 0u) {
        return albedo * (g - lm.peak_share);
    }
    return select(albedo * g, vec3<f32>(0.0), lm.through == 1u);
}

// Table k's phase function at 1 - cos x; nothing for a kind the field has not.
fn lm_phase(k: u32, x: f32) -> vec3<f32> {
    if (!mc_phase_present(k)) {
        return vec3<f32>(0.0);
    }
    return mc_phase_eval(k, x);
}

// One ray, carrying `held_carry` in and out: what it gathers is added to
// the carry's radiance and its transmittance is dimmed by what it crosses.
// (Closed in cloud, lm.close_at, it has the depth up to where it was.)
// Returns how far along it met the sea, or -1. The sun's disc is seen only by
// a `camera` ray.
// `before` is how far the light has still to go from `origin` to the camera
// (0 for the camera's ray; the camera's way to the sea for the ray on). `reach`
// is how far along it is followed at most: MC_FAR, or by night to the city
// (city/cloudlayer.wgsl).
fn lm_ray(origin: vec3<f32>, dir: vec3<f32>, reach: f32, jitter: f32,
          camera: bool, before: f32,
          held_carry: ptr<function, LmCarry>) -> f32 {
    var carry = *held_carry;
    // What the leg begins with: 1 for the camera's ray, the facet's weight
    // for the ray on from the sea.
    // @domain: held over 0, since the step's length divides by it
    let begun_s = max(max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z),
                      1e-30);
    let air = lm.air_on != 0u;
    let sea = lm.sea_on != 0u;
    // Where the ray leaves the air: the floor, or (up) wherever the
    // segment finds the air spent, or the grid's top (below).
    var t_end = reach;
    if ((air || sea) && dir.z < 0.0) {
        t_end = max((u.surface_z - origin.z) / dir.z, 0.0);
    }
    // With the table of the air above the grid's top, a ray rising through
    // that height is marched only up to it (lm_up_light).
    let base = u.surface_z + lm.grid_top;
    let up = air && lm.sky_on != 0u && dir.z > 0.0 && origin.z < base;
    if (up) {
        t_end = (base - origin.z) / dir.z;
    }
    let span = lm_span(origin, dir);
    let t0 = max(span.x, 0.0);
    let t1 = min(span.y, t_end);
    // The scattering angle is the same all along the ray. The ray on
    // from the sea scatters the thinned beam by the rest without the
    // peak (the head of the file).
    let x = mc_one_minus_dot(dir, u.sun_dir);
    let rest = !camera && lm.beam_thinned != 0u;
    let table = select(0u, LM_REST, rest);
    let share = select(1.0, 1.0 - lm.peak_share, rest);
    // Of each kind, a column: its albedo times its phase function, and times
    // the parts of a scattering that are even and forward.
    let albedo = lm_albedos();
    let phase = mat3x3<f32>(albedo[0] * share * lm_phase(table, x),
                            albedo[1] * share * lm_phase(table + 1u, x),
                            albedo[2] * share * lm_phase(table + 2u, x));
    let even = mat3x3<f32>(albedo[0] * (1.0 - lm.liquid_g),
                           albedo[1] * (1.0 - lm.ice_g),
                           albedo[2] * (1.0 - lm.rain_g));
    let forward = mat3x3<f32>(albedo[0] * lm.liquid_g, albedo[1] * lm.ice_g,
                              albedo[2] * lm.rain_g);
    // What the first scattering is seen through is thinner than what the ray
    // carries by this, times the kind's extinction.
    let more = mat3x3<f32>(lm_first_more(albedo[0], lm.liquid_g),
                           lm_first_more(albedo[1], lm.ice_g),
                           lm_first_more(albedo[2], lm.rain_g));
    // Where the air's J is read along this ray, and its open cell.
    let air_uv = lm_air_uv(dir);
    // How much brighter than evenly the haze sends the beam to the camera; the
    // ray on from the sea takes its cells as they are (lm_air_open).
    let haze_sends = select(1.0, 4.0 * MC_PI * mc_hg(1.0 - x, lm.haze_g), camera);
    var cell = LmAirCell(0.0, 0.0, vec3<f32>(0.0), bitcast<u32>(jitter),
                         jitter);
    // How far along the ray the air has been taken. The march goes ahead over
    // empty cells, and the air follows, a cell of its own a turn: what is
    // left of the last when the march has come to cloud, which waits for it.
    var aired = 0.0;
    if (air) {
        lm_air_open(origin.z, dir.z, 0.0, carry.scaled, haze_sends, &cell);
    }
    // One loop does it all, each turn at most one of each kind of work, in
    // this order: finding the ray's next step in cloud, taking a stretch of
    // the air, the step's light, and the light of a cell of the air that is
    // full. The rays of a tile run together, and one that needs the light of
    // an air's cell waits for every other place in the code where one is
    // read; so each kind of read has one place
    // (benchmarking/2026-12-21-overnight/march.md).
    //
    // Step [a, a + dt] is sampled at a + jitter dt; dt is the step at a
    // (lm_step_near, and lm.lod_tan times a's distance if longer), so
    // where the step changes along the ray (uneven levels, and with
    // lm.lod_tan the distance) the steps tile the ray with the sample's
    // place in each the same, and with lm.lod_tan a hop over empty
    // cells ends on that tiling too (lm_hop_end).
    var stage = select(LM_LAST, LM_SEEK, t1 > t0);
    var going = true;
    var a = t0;
    // The step in cloud the ray has come to (LM_STEP): its length, where along
    // the ray its light is read, and the extinction there.
    var dt = 0.0;
    var t = 0.0;
    var sigma = 0.0;
    // The steps' shares of a read of the light, since the last read.
    var lit_due = fract(jitter * 4093.0);
    // How far along the ray the cells last found empty go. (They begin before
    // any read of a later step.)
    var clear_to = 0.0;
    for (var n = 0u; going; n = n + 1u) {
        if (n == LM_VIEW_STEPS) {
            atomicAdd(&lm_capped[1], 1u);
            break;
        }
        if (stage == LM_SEEK) {
            // The less of the leg's light is left, the longer the step: by
            // the root of it, which is the step's length that costs the
            // least for a given noise (a step's part of the noise goes as
            // the light left times a power of its length). A ray's first
            // steps in cloud, where its outline is, are the tier's.
            let left = max(max(carry.scaled.x, carry.scaled.y),
                           carry.scaled.z);
            let near = lm_step_near(origin + dir * a, camera)
                     * clamp(inverseSqrt(max(left / begun_s, 1e-6)), 1.0,
                             select(LM_GROW_ON, LM_GROW, camera));
            dt = max(near, (before + a) * lm.lod_tan);
            t = a + jitter * dt;
            // A step by lm.lod_tan at least twice the near one reads the
            // cloud at up to LM_LONG_READS points, each 1 / reads of the
            // step on from the last and wrapped within the step, and takes
            // their mean: one point for a long step makes a frame's far
            // cloud all there or all gone, and the mean over frames of what
            // comes through such a step is more than what comes through its
            // mean cloud (benchmarking/2026-12-18-witness-perf/results.md).
            // The step is taken if any of its reads is in cloud, and the
            // light is read once, at the first that is. A step taken only
            // when its first read was in cloud would count a cloud thinner
            // than a step too shallow, by the reads that fell in the empty
            // part of the steps taken.
            var reads = 1.0;
            if (lm.lod_tan > 0.0) {
                reads = clamp(floor(dt / near), 1.0, LM_LONG_READS);
            }
            // The march through the box ends at the first step with no read
            // inside it. (Written so that a step of one read is tested as
            // it was before there were several: its pixels are the same to
            // the bit.) And where a float32 t is so coarse that a step would
            // not move it (some 2^24 steps out): only a ray just off level in
            // a tiled field gets that far (dycoms's horizon without air,
            // thousands of km out), and with air it has been spent long
            // before.
            if (a + dt <= a
                || (t >= t1 && (reads < 2.0
                    || a + fract(jitter * reads) / reads * dt >= t1))) {
                stage = LM_LAST;
            } else {
                let own = t;
                var run = 0.0;
                // Whether the cells ahead are empty is not asked while the ray
                // is in cloud: the step after its last there finds out.
                let inside = sigma > 0.0;
                sigma = 0.0;
                if (own < t1) {
                    if (!inside) {
                        run = lm_empty_ahead(origin, dir, own, t1);
                    }
                    if (run <= 0.0) {
                        sigma = lm_sigma_from(origin + dir * own, before + own);
                    }
                }
                var lit = sigma > 0.0;
                for (var i = 1.0; i < reads; i = i + 1.0) {
                    let ti = a + fract(jitter + i / reads) * dt;
                    // Not past the box, and not where the cells are known
                    // empty: this step's run from p, or the last hop's.
                    if (ti >= t1 || (run > 0.0 && ti >= own && ti <= own + run)
                        || ti <= clear_to) {
                        continue;
                    }
                    let here = lm_sigma_from(origin + dir * ti, before + ti);
                    if (here > 0.0 && !lit) {
                        t = ti;
                        lit = true;
                    }
                    sigma = sigma + here;
                }
                sigma = sigma / reads;
                if (run > 0.0) {
                    clear_to = own + run;
                }
                if (sigma > 0.0) {
                    stage = LM_STEP;
                } else if (run > 0.0) {
                    // Past the empty cells, to the first step beyond them.
                    var b = a + dt * max(1.0, ceil(run / dt));
                    if (lm.lod_tan > 0.0) {
                        // No step hopped over may have a read past the empty
                        // cells: the hop is shorter by the furthest a read
                        // lies on from a step's first, for the longest step
                        // in it.
                        let kept = run - (1.0 - 1.0 / LM_LONG_READS)
                                 * (before + own + run) * lm.lod_tan;
                        b = a + dt;
                        if (kept > 0.0) {
                            b = lm_hop_end(a, before + a, near, jitter, kept);
                        }
                    }
                    a = b;
                } else {
                    a = a + dt;
                }
            }
        }
        if (air) {
            // Up to the step in cloud, or the ray's end; and while the march
            // goes ahead, each cell it has left behind.
            let due = min(cell.end, select(t_end, a, stage == LM_STEP));
            if (aired < due && (stage != LM_SEEK || a >= cell.end)) {
                aired = lm_air_stretch(origin, dir, aired, due, &cell, &carry);
            }
        }
        if (stage == LM_STEP && (!air || aired >= a)) {
            let p = origin + dir * t;
            var here = LmAirHere(vec3<f32>(0.0), vec3<f32>(0.0));
            if (air) {
                here = lm_air_here(p.z);
            }
            let k_air = here.k;
            let kinds = lm_kinds(p);
            let c = lm_thin(kinds);
            let k = sigma * (1.0 - forward * kinds) + k_air;
            let k_first = k + sigma * (more * kinds);
            // What the step holds of each: its length seen through itself,
            // times what the ray carries.
            let seen = exp(-(more * carry.cloud));
            var held = carry.scaled * lm_held(k, dt);
            var held_first = carry.scaled * seen * lm_held(k_first, dt);
            let spent = exp(-k * dt);
            let left_first = carry.scaled * seen * exp(-k_first * dt);
            let came = carry.scaled;
            carry.scaled = carry.scaled * spent;
            if (MOTION_GUIDE && camera) {
                // The step's opacity, the cloud's alone, at its sample's
                // distance.
                let depth = lm_depth(carry);
                let w = exp(-depth) - exp(-(depth + sigma * dt));
                let rho = guide_rho(t);
                carry.guide = carry.guide + vec3<f32>(w * rho, w * rho * rho, w);
            }
            carry.cloud = carry.cloud + sigma * dt * kinds;
            a = a + dt;
            aired = a;
            stage = LM_SEEK;
            let left_s = max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z);
            if (left_s <= lm.close_at * begun_s) {
                // Deep in cloud, with lm.close_at of the leg's light left:
                // the ray is closed. (What the first scattering is seen
                // through has fallen as far before.) The rest of it is taken as going on
                // through cloud and light like this point's, where each
                // term's integral is what the ray carries times the term
                // over its extinction (lm_held's limit for a long step):
                // the march's own limit in a uniform medium, in place of
                // steps that would each add under lm.close_at of a term.
                // The share is of what the leg began with, because a ray
                // on from the sea begins with a facet's few per cent and
                // would otherwise be closed just under the cloud's skin,
                // where the cloud beyond is nothing like this point
                // (benchmarking/2026-12-18-witness-perf/results.md).
                held = held + carry.scaled / k;
                held_first = held_first + left_first / k_first;
                // The depth is the cloud's up to where the ray fell
                // under its share, not to the end of the step that took it
                // there: a step by lm.lod_tan is long, and a ray the air
                // has all but spent is closed by its first step in cloud.
                carry.cloud.x = carry.cloud.x - sigma * min(dt,
                    lm_past(carry.scaled, k, lm.close_at * begun_s));
                going = false;
                carry.scaled = vec3<f32>(0.0);
            }
            // What the step sends on for a flux of 1, and for the whole beam.
            var of_flux = held * (lm.even_gain * sigma / LM_FOUR_PI)
                        * (even * kinds);
            var of_beam = held_first * (lm.first_gain * sigma)
                        * (phase * kinds) * exp(-here.sun);
            if (CITY) {
                // The night's air before the step, over what of the picture
                // the step takes up.
                let night = night_air(t);
                of_flux = of_flux * night.a;
                of_beam = of_beam * night.a;
                carry.radiance = carry.radiance
                               + (came - carry.scaled) * night.rgb;
            }
            // The light there is read only so often where a step adds little to
            // the pixel, and counts for as many steps then: `share` is a
            // read's part that a step has, and one is due whenever the shares
            // have added up to one more. They go by the ray's way alone, not by
            // what was read, so that the mean over the draws is that of reading
            // at every step. The cloud is read at every step.
            // @domain: held at LM_LIT_LEAST, over 0
            let share = clamp(dot(vec2<f32>(of_flux.y, of_beam.y), LM_LIT_LIKELY)
                              / LM_LIT, LM_LIT_LEAST, 1.0);
            lit_due = lit_due + share;
            if (lit_due >= 1.0) {
                lit_due = lit_due - 1.0;
                let tau_sun = lm_tau_sun(p);
                let thin = select(vec3<f32>(1.0), c, lm.beam_thinned != 0u);
                var flux = lm_flux_at(p);
                var beam = lm.sun_irradiance;
                if (CITY) {
                    flux = night_flux(flux, p);
                    beam = NIGHT_MOON * MC_PI;
                }
                var sends = of_flux * flux + of_beam * beam * exp(-thin * tau_sun);
                if (camera && u.ice_mode > 0.5) {
                    sends = ice_hue(sends, kinds.y);
                }
                carry.radiance = carry.radiance + sends / share;
            }
            if (air) {
                lm_air_gather(held * k_air, t, &cell);
            }
        }
        // The ray's end: the box's for one without air, or t_end. (A ray out
        // of the air has gone all of its way: MC_FAR.)
        let last = stage == LM_LAST && (!air || aired >= t_end);
        if (air && (aired >= cell.end || last || !going)) {
            lm_air_close(origin, dir, vec2<f32>(t0, t1), air_uv, &cell,
                         &carry);
            // A ray with less than lm.cutoff left goes on one time in
            // LM_CHANCE, with that many times as much, so that the mean is
            // what it would be if all went on. (Given up there, as until
            // 2026-12-21, the rays on from the sea made it 0.2 to 0.6 %
            // darker, by how many cells they were cut into.) The facets' share
            // does not count: the way on goes as far as one of full weight
            // would.
            if (!last && going && max(max(carry.scaled.x, carry.scaled.y),
                                      carry.scaled.z)
                                  < lm.cutoff * carry.share) {
                if (lm_air_draw(&cell) * LM_CHANCE < 1.0) {
                    carry.scaled = carry.scaled * LM_CHANCE;
                } else {
                    going = false;
                }
            }
            lm_air_open(origin.z + dir.z * aired, dir.z, aired, carry.scaled,
                        haze_sends, &cell);
        }
        if (last) {
            break;
        }
    }
    if (air && going && up) {
        lm_up_light(dir, &carry);
    }
    if (lm.sky_on != 0u && !air) {
        carry.radiance = carry.radiance + carry.scaled * lm_sky_radiance(dir);
    }
    let depth = lm_depth(carry);
    if (camera && lm.sun_disc != 0u
        && mc_one_minus_dot(dir, u.sun_dir) <= lm.sun_one_minus_cos) {
        // The disc is some 46000 times as bright as a sunlit white wall, so
        // what a ray closed in cloud (lm.close_at) or given up in the air
        // (lm.cutoff) has left is not little here.
        // The air before it is taken whole, in closed form, and for such a
        // ray the cloud too, from lm_tau's grid.
        var before_sun = vec3<f32>(select(
            max(depth, lm_tau_from_outside(origin)), depth, going));
        if (air) {
            before_sun = before_sun + lm_air_tau(origin.z, dir.z, MC_FAR);
        }
        carry.radiance = carry.radiance + exp(-before_sun) * lm.sun_irradiance
                 / (MC_TWO_PI * lm.sun_one_minus_cos);
    }
    if (MOTION_GUIDE && !CITY && camera && going && t_end < MC_FAR) {
        // The floor, the sea's or the black one, takes what the cloud left.
        // (The city's is told by fs_over_clouds.)
        let w = exp(-depth);
        let rho = guide_rho(t_end);
        carry.guide = carry.guide + vec3<f32>(w * rho, w * rho * rho, w);
    }
    *held_carry = carry;
    // Where the ray met the sea, or -1.
    var t_sea = -1.0;
    if (sea && going && dir.z < 0.0) {
        t_sea = t_end;
    }
    return t_sea;
}
