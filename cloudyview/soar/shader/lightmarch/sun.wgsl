// witness's march: the cloud's optical depth toward the sun, marched, or read
// from lm_tau's grid (lightmarch/grids.wgsl).

// The optical depth from p along d to where d leaves the field (its top,
// when tiled), by the midpoint rule on steps of lm_step_along, jumping past
// empty cells: the field is linear between voxel centres, so a step that
// does not cross a centre's plane is exact, and one that does nearly so. No
// limit but the cap on the depth itself (a far cloud shades as a near one
// does) and lm.tau_steps, which no path in the field needs: reaching it is
// counted, and the host raises.
fn lm_tau_toward(p: vec3<f32>, d: vec3<f32>) -> f32 {
    return lm_tau_to(p, d, MC_FAR);
}

// The march's step at p along d, toward the sun: as many voxels (lm.step
// over the side it is reckoned on, FieldOnDevice.step_voxel) of the
// shortest stretch of d between two faces of a voxel, each side over d's
// component across it, the vertical one on uneven levels the levels'
// spacing at p. Where d crosses the thin side slowly, the steps are longer
// than lm_step_near's: twice on DYCOMS's 5 x 5 x 2.5 m voxels for a sun 30
// degrees up. On the four demos no cloud pixel moves by more than 0.3 %.
// The view ray keeps lm_step_near: there what occludes what is exact, and
// this step moves its optical depth by more than lm_step_near's own error.
// In the nest the step is lm_step_near's.
fn lm_step_along(p: vec3<f32>, d: vec3<f32>) -> f32 {
    if (NESTED && in_nest_box(wrap_to_domain(p))) {
        return lm.step * level_step_share(p);
    }
    let voxel = (u.bmax - u.bmin) / u.field_dims;
    var side = min(min(voxel.x, voxel.y), voxel.z);
    var tall = voxel.z;
    if (UNEVEN_LEVELS) {
        side = min(voxel.x, voxel.y);
        tall = table_spacing(level_z, u32(u.field_dims.z),
                             level_coord_z(wrap_to_domain(p).z).x);
    }
    let a = max(abs(d), vec3<f32>(1e-9));
    let cross = min(min(voxel.x / a.x, voxel.y / a.y), tall / a.z);
    return lm.step * cross / side;
}

// lm_tau_toward, stopping after `limit` (m) along d.
fn lm_tau_to(p: vec3<f32>, d: vec3<f32>, limit: f32) -> f32 {
    let span = lm_span(p, d);
    let t1 = min(span.y, limit);
    var t = max(span.x, 0.0);
    var tau = 0.0;
    for (var n = 0u; n <= lm.tau_steps; n = n + 1u) {
        if (t >= t1 || tau > LM_TAU_CAP) {
            break;
        }
        if (n == lm.tau_steps) {
            atomicAdd(&lm_capped[0], 1u);
            break;
        }
        let q = p + d * t;
        let run = lm_empty_run(q, d);
        if (run > 0.0) {
            // The far face of the empty cells; a hair past it when rounding
            // leaves the point in the same cell. The hair is at least four
            // of the float spacings of t and of the point. A fixed one
            // (1e-4 of a step) is lost in t's rounding past some 30 km, and
            // where the wrap leaves the point a fraction of a millimetre
            // inside a face (a wide tiled field's seam), t stops: stratified
            // under a sun 4.5 degrees up.
            let big = max(t, max(max(abs(q.x), abs(q.y)), abs(q.z)));
            t = t + max(run, max(1e-4 * lm.step, 4.8e-7 * big));
            continue;
        }
        let h = min(lm_step_along(p + d * t, d), t1 - t);
        tau = tau + sample_sigma(p + d * (t + 0.5 * h)) * h;
        t = t + h;
    }
    return tau;
}

// The grid of the optical depth toward the sun at p.
fn lm_tau_grid(p: vec3<f32>) -> f32 {
    return sample_sun_grid(p, SunLines(lm.tau_shear, lm.tau_ring, lm.tau_past,
                                       lm.tau_levels));
}

// The optical depth toward the sun from p as the march reads it: marched
// for the first lm.near_m, then the grid's value where that leaves off. The
// grid interpolates across every shadow edge on the way, a cloud's own
// sunlit face first: on Utah's opening view, against the march all the way
// per point, the grid alone puts 1.5 % of the cloud's pixels off by more
// than 5 %; marching the first 4, 16, 64 voxels, 0.7, 0.13, 0.005 %, at
// 4, 13, 55 times the grid's cost (benchmarking/2026-12-16-witness).
//
// DIRECT_TAU is a switch and not a parameter: tested here at each read, with
// the march in the program, it cost Medium and High 12 to 17 % of a frame on
// an RTX 5080 (benchmarking/2026-12-21-overnight/march.md).
fn lm_tau_sun(p: vec3<f32>) -> f32 {
    if (DIRECT_TAU) {
        return lm_tau_toward(p, u.sun_dir);
    }
    if (lm.near_m <= 0.0) {
        // Nothing marched first (every tier that flies): the grid alone,
        // without working out where the ray toward the sun leaves the box.
        return lm_tau_grid(p);
    }
    let near = lm_tau_to(p, u.sun_dir, lm.near_m);
    if (lm.near_m >= lm_span(p, u.sun_dir).y) {
        return near;
    }
    return near + lm_tau_grid(p + u.sun_dir * lm.near_m);
}

// The cloud's part of the beam at a point of clear air (the head of the
// file): in the box as the march's beam is, by lm_tau_sun; outside it the
// exact beam, its optical depth read from lm_tau's grid where the ray toward
// the sun meets the box. There is no cloud at the point to say what the cloud
// on the way is made of, so it is thinned as droplets are; as crystals it would
// be the same to 2e-6, as rain to 9e-5 (the albedos are 1 to within twice that,
// lm_thin).
fn lm_cloud_beam(p: vec3<f32>, in_box: bool) -> vec3<f32> {
    if (in_box) {
        let tau = lm_tau_sun(p);
        if (lm.beam_thinned != 0u) {
            return exp(-lm_thin(ALL_DROPLETS) * tau);
        }
        return vec3<f32>(exp(-tau));
    }
    return vec3<f32>(exp(-lm_tau_from_outside(p)));
}

// The cloud's optical depth toward the sun from p, a point outside the box:
// lm_tau's grid where the ray toward the sun meets the box, or none; marched
// under DIRECT_TAU.
fn lm_tau_from_outside(p: vec3<f32>) -> f32 {
    if (DIRECT_TAU) {
        return lm_tau_toward(p, u.sun_dir);
    }
    let span = lm_span(p, u.sun_dir);
    if (span.y > max(span.x, 0.0)) {
        return lm_tau_grid(p + u.sun_dir * max(span.x, 0.0));
    }
    return 0.0;
}
