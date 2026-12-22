// witness's march: one ray through the cloud and the air about it.

// What a ray carries along: its radiance and its transmittances (the
// similarity-scaled cloud's, the thinned cloud's and the exact one, each
// times the air's); and, with MOTION_GUIDE, the motion guide of what the
// camera's leg sees (march.wgsl's: sum w / t, sum w / t^2, sum w, t in
// GUIDE_UNIT_M), w the opacity of the cloud alone along the leg, and the
// floor's. `share` is the part of its transmittances that is no measure of
// how far the ray is worth following: 1, but for the way on from the sea
// in air, where it is the share of the facets drawn that gave a way
// (lm_meet_sea).
struct LmCarry {
    radiance: vec3<f32>,
    scaled: vec3<f32>,
    thinned: vec3<f32>,
    exact: vec3<f32>,
    guide: vec3<f32>,
    share: f32,
};

// One ray, carrying `held_carry` in and out: what it gathers is added to
// the carry's radiance and its transmittances are dimmed by what it crosses.
// Returns the cloud's optical depth along it (up to where it was closed, if
// it was: lm.close_at), and how far along it met the sea (-1 if it did not). The sun's disc is seen only by a `camera` ray.
// `before` is how far the light has still to go from `origin` to the camera
// (0 for the camera's ray; the camera's way to the sea for the ray on).
fn lm_ray(origin: vec3<f32>, dir: vec3<f32>, jitter: f32, camera: bool,
          before: f32, held_carry: ptr<function, LmCarry>) -> vec2<f32> {
    var carry = *held_carry;
    // What the leg begins with: 1 for the camera's ray, the facet's weight
    // for the ray on from the sea.
    // @domain: held over 0, since the step's length divides by it
    let begun_s = max(max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z),
                      1e-30);
    let begun_t = max(max(carry.thinned.x, carry.thinned.y), carry.thinned.z);
    var depth = 0.0;
    let air = lm.air_on != 0u;
    let sea = lm.sea_on != 0u;
    // Where the ray leaves the air: the floor, or (up) wherever the
    // segment finds the air spent, or the grid's top (below).
    var t_end = MC_FAR;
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
    let table = select(0u, 2u, rest);
    let share = select(1.0, 1.0 - lm.peak_share, rest);
    let p_liquid = lm.liquid_albedo * share * mc_phase_eval(table, x);
    var p_ice = vec3<f32>(0.0);
    if (lm.has_ice != 0u) {
        p_ice = lm.ice_albedo * share * mc_phase_eval(table + 1u, x);
    }
    let even_liquid = lm.liquid_albedo * (1.0 - lm.liquid_g);
    let even_ice = lm.ice_albedo * (1.0 - lm.ice_g);
    let forward_liquid = lm.liquid_albedo * lm.liquid_g;
    let forward_ice = lm.ice_albedo * lm.ice_g;
    // The air along this ray (read only with air), and its open cell.
    let ray_air = lm_ray_air(dir);
    var cell = LmAirCell(0.0, 0.0, vec3<f32>(0.0), bitcast<u32>(jitter),
                         jitter);
    // How far along the ray the air has been taken, and how far it is to be
    // before the march goes on: the march goes over empty cells first, and
    // takes the air of all it went over at once, when it comes to cloud or to
    // the end of the air's cell.
    var aired = 0.0;
    var wanted = 0.0;
    if (air) {
        wanted = select(t_end, t0, t1 > t0);
        lm_air_open(origin.z, dir.z, 0.0, carry.scaled, &cell);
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
    // the ray and where in the field it is read, and the extinction there.
    var dt = 0.0;
    var t = 0.0;
    var p = origin;
    var sigma = 0.0;
    // Along the ray, the stretch of cells last found empty (none yet).
    var clear_from = 1.0;
    var clear_to = 0.0;
    for (var n = 0u; going; n = n + 1u) {
        if (n == LM_VIEW_STEPS) {
            atomicAdd(&lm_capped[1], 1u);
            break;
        }
        if (stage == LM_SEEK && aired >= wanted) {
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
                wanted = t_end;
            } else {
                p = origin + dir * t;
                var run = 0.0;
                sigma = 0.0;
                if (t < t1) {
                    run = lm_empty_run(p, dir);
                    if (run <= 0.0) {
                        sigma = sample_sigma(p);
                    }
                } else {
                    // p is past the box: the light is read at the first read.
                    p = origin + dir * (a + fract(jitter * reads) / reads * dt);
                }
                var lit = sigma > 0.0;
                for (var i = 1.0; i < reads; i = i + 1.0) {
                    let ti = a + fract(jitter + i / reads) * dt;
                    // Not past the box, and not where the cells are known
                    // empty: this step's run from p, or the last hop's.
                    if (ti >= t1 || (run > 0.0 && ti >= t && ti <= t + run)
                        || (ti >= clear_from && ti <= clear_to)) {
                        continue;
                    }
                    let pi = origin + dir * ti;
                    let here = sample_sigma(pi);
                    if (here > 0.0 && !lit) {
                        p = pi;
                        lit = true;
                    }
                    sigma = sigma + here;
                }
                sigma = sigma / reads;
                if (run > 0.0) {
                    if (t > clear_to) {
                        clear_from = t;
                    }
                    clear_to = t + run;
                }
                if (sigma > 0.0) {
                    stage = LM_STEP;
                    wanted = a;
                } else if (run > 0.0) {
                    // Past the empty cells, to the first step beyond them.
                    var b = a + dt * max(1.0, ceil(run / dt));
                    if (lm.lod_tan > 0.0) {
                        // No step hopped over may have a read past the empty
                        // cells: the hop is shorter by the furthest a read
                        // lies on from a step's first, for the longest step
                        // in it.
                        let kept = run - (1.0 - 1.0 / LM_LONG_READS)
                                 * (before + t + run) * lm.lod_tan;
                        b = a + dt;
                        if (kept > 0.0) {
                            b = lm_hop_end(a, before + a, near, jitter, kept);
                        }
                    }
                    a = b;
                    if (air && a >= cell.end) {
                        wanted = min(a, t1);
                    }
                } else {
                    a = a + dt;
                }
            }
        }
        if (air && aired < wanted) {
            aired = lm_air_stretch(origin, dir, aired, min(cell.end, wanted),
                                   &cell, &carry);
        }
        if (stage == LM_STEP && (!air || aired >= a)) {
            var here = LmAirHere(vec3<f32>(0.0), vec3<f32>(0.0));
            if (air) {
                here = lm_air_here(p.z);
            }
            let k_air = here.k;
            var ice = 0.0;
            if (lm.has_ice != 0u) {
                ice = clamp(ice_fraction_at(p), 0.0, 1.0);
            }
            var tau_sun = 0.0;
            if (lm.direct_tau != 0u) {
                tau_sun = lm_tau_toward(p, u.sun_dir);
            } else {
                tau_sun = lm_tau_sun(p);
            }
            let c = lm_thin(ice);
            // The beam, through the cloud and the air above.
            var thin = vec3<f32>(1.0);
            if (lm.beam_thinned != 0u) {
                thin = c;
            }
            let beam = exp(-(thin * tau_sun + here.sun));
            let flux = lm_flux_at(p);
            let k = sigma * (1.0 - mix(forward_liquid, forward_ice, ice)) + k_air;
            let k_thinned = sigma * c + k_air;
            let k_exact = vec3<f32>(sigma) + k_air;
            let even = lm.even_gain * sigma * mix(even_liquid, even_ice, ice)
                     * flux / LM_FOUR_PI;
            let first = lm.first_gain * sigma * mix(p_liquid, p_ice, ice)
                      * lm.sun_irradiance * beam;
            // What the step holds of each: its length seen through itself,
            // times what the ray carries.
            var held = carry.scaled * lm_held(k, dt);
            var held_first = held;
            if (lm.through == 0u) {
                held_first = carry.thinned * lm_held(k_thinned, dt);
            } else if (lm.through == 2u) {
                held_first = carry.exact * lm_held(k_exact, dt);
            }
            carry.scaled = carry.scaled * exp(-k * dt);
            carry.thinned = carry.thinned * exp(-k_thinned * dt);
            if (lm.through == 2u) {
                carry.exact = carry.exact * exp(-k_exact * dt);
            }
            if (MOTION_GUIDE && camera) {
                // The step's opacity, the cloud's alone, at its sample's
                // distance.
                let w = exp(-depth) - exp(-(depth + sigma * dt));
                let rho = guide_rho(t);
                carry.guide = carry.guide + vec3<f32>(w * rho, w * rho * rho, w);
            }
            depth = depth + sigma * dt;
            a = a + dt;
            aired = a;
            wanted = a;
            stage = LM_SEEK;
            let left_s = max(max(carry.scaled.x, carry.scaled.y), carry.scaled.z);
            let left_t = max(max(carry.thinned.x, carry.thinned.y), carry.thinned.z);
            if (left_s <= lm.close_at * begun_s
                && left_t <= lm.close_at * begun_t) {
                // Deep in cloud, with lm.close_at of the leg's light left:
                // the ray is closed. The rest of it is taken as going on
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
                if (lm.through == 0u) {
                    held_first = held_first + carry.thinned / k_thinned;
                } else if (lm.through == 1u) {
                    held_first = held_first + carry.scaled / k;
                } else {
                    held_first = held_first + carry.exact / k_exact;
                }
                // The depth is the cloud's up to where the ray fell
                // under its share, not to the end of the step that took it
                // there: a step by lm.lod_tan is long, and a ray the air
                // has all but spent is closed by its first step in cloud.
                depth = depth - sigma * min(dt, min(
                    lm_past(carry.scaled, k, lm.close_at * begun_s),
                    lm_past(carry.thinned, k_thinned, lm.close_at * begun_t)));
                going = false;
                carry.scaled = vec3<f32>(0.0);
            }
            carry.radiance = carry.radiance + held * even + held_first * first;
            if (air) {
                lm_air_gather(held * k_air, t, &cell);
            }
        }
        // The ray's end: the box's for one without air, or t_end. (A ray out
        // of the air has gone all of its way: MC_FAR.)
        let last = stage == LM_LAST && (!air || aired >= wanted);
        if (air && (aired >= cell.end || last || !going)) {
            lm_air_close(origin, dir, vec2<f32>(t0, t1), ray_air, &cell,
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
                    carry.thinned = carry.thinned * LM_CHANCE;
                    carry.exact = carry.exact * LM_CHANCE;
                } else {
                    going = false;
                }
            }
            lm_air_open(origin.z + dir.z * aired, dir.z, aired, carry.scaled,
                        &cell);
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
    if (MOTION_GUIDE && camera && going && t_end < MC_FAR) {
        // The floor, the sea's or the black one, takes what the cloud left.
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
    return vec2<f32>(depth, t_sea);
}
