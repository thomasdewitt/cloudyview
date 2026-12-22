// witness's march: the passes that run once for a light, before any view:
// the grid of the optical depth toward the sun (lm_tau, or lm_tau_lines), the
// flux the even term reads (lm_even), and the table of the air above the air's
// grid (lm_up_fill).

// The grid's texels, (nz, ny, nx) as the field's texture: one per
// lm.cell_voxels / lm.tau_per_cell voxels a side, rounded up.
fn lm_tau_dims() -> vec3<u32> {
    let k = lm.cell_voxels / lm.tau_per_cell;
    return (vec3<u32>(u.field_dims.zyx) + vec3<u32>(k - 1u)) / k;
}

// The grid of the optical depth toward the sun: two texels along z per
// thread, over (z, y) and the slab's field-x planes. Half precision ends at
// 65504, where exp(-tau) is long since 0.
@compute @workgroup_size(8, 8, 1)
fn lm_tau(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tex = lm_tau_dims();
    let x = gid.z + lm.row_base;
    let z0 = 2u * gid.x;
    if (z0 >= tex.x || gid.y >= tex.y || x >= tex.z) {
        return;
    }
    let dims = vec3<f32>(f32(tex.z), f32(tex.y), f32(tex.x));
    var pair = vec2<f32>(0.0);
    for (var k = 0u; k < 2u; k = k + 1u) {
        if (z0 + k < tex.x) {
            let g = vec3<f32>(f32(x), f32(gid.y), f32(z0 + k));
            var p = u.bmin + ((g + 0.5) / dims) * (u.bmax - u.bmin);
            p.z = lm_tau_height(z0 + k, tex.x);
            pair[k] = min(lm_tau_toward(p, u.sun_dir), 65504.0);
        }
    }
    let pitch = (tex.x + 127u) / 128u * 64u;
    lm_tau_out[(gid.z * tex.y + gid.y) * pitch + gid.x] = pack2x16float(pair);
    atomicAdd(&lm_capped[LM_WRITTEN], 1u);
}

// The height of level k of that grid's n.
fn lm_tau_height(k: u32, n: u32) -> f32 {
    let f = (f32(k) + 0.5) / f32(n);
    if (UNEVEN_LEVELS) {
        // Texels even in level index, as sample_light_cache reads them.
        return level_frac_height(f);
    }
    return u.bmin.z + f * (u.bmax.z - u.bmin.z);
}

// The same grid by lines to the sun: a thread marches one line down from the
// box's top, and each texel of its column is the depth so far, which is the
// depth from that texel's own place along its own straight line to the sun,
// in lm_tau_to's steps. What the texels of a line share is marched once, where
// lm_tau marches it again for each of them. Columns are over (y, x) and the
// slab's field-x planes; sample_sun_lines says where a texel is.
@compute @workgroup_size(8, 8, 1)
fn lm_tau_lines(@builtin(global_invocation_id) gid: vec3<u32>) {
    let past = select(2u, 0u, PERIODIC_DOMAIN);
    let tex = lm_tau_dims() + vec3<u32>(0u, past, past);
    let column = vec2<u32>(gid.y + lm.row_base, gid.x);      // (x, y)
    if (column.x >= tex.z || column.y >= tex.y) {
        return;
    }
    let row = (gid.y * tex.y + gid.x) * ((tex.x + 127u) / 128u * 64u);
    let ring = vec2<f32>(tex.zy);
    let edge = 0.5 * f32(past);
    let texel = (u.bmax.xy - u.bmin.xy) / (ring - 2.0 * edge);
    let down = -u.sun_dir;
    var tau = 0.0;
    var clear = 0.0;                 // how much further down has no cloud
    var above = u.bmax.z;
    var turn = vec2<f32>(0.0);
    var word = 0u;
    var steps = 0u;
    for (var i = 0u; i < tex.x; i = i + 1u) {
        let k = tex.x - 1u - i;
        let z = lm_tau_height(k, tex.x);
        let c = vec2<f32>(column) + 0.5 - edge
              + lm.tau_shear * (z - u.bmin.z);
        let turns = floor((c + edge) / ring);
        if (!PERIODIC_DOMAIN && any(turns != turn)) {
            // Another line, which enters the box on the sun's side.
            tau = 0.0;
            clear = 0.0;
        }
        turn = turns;
        // From the level above down to this one, or what of it is in the box.
        let far = (above - z) / u.sun_dir.z;
        let start = vec3<f32>(u.bmin.xy + (c - turns * ring) * texel, z)
                  - down * far;
        var s = 0.0;
        var end = far;
        if (!PERIODIC_DOMAIN) {
            let span = ray_box(start, safe_inv_dir(down));
            s = max(span.x, 0.0);
            end = min(span.y, far);
        }
        for (; s < end && tau <= LM_TAU_CAP && steps < lm.tau_steps;
             steps = steps + 1u) {
            if (clear > 0.0) {
                let over = min(clear, end - s);
                s = s + over;
                clear = clear - over;
                continue;
            }
            let q = start + down * s;
            let run = lm_empty_run(q, down);
            if (run > 0.0) {
                // A hair past the far face at least, as lm_tau_to's.
                clear = max(run, 1e-4 * lm.step);
                continue;
            }
            let h = min(lm_step_along(q, down), end - s);
            tau = tau + sample_sigma(q + down * (0.5 * h)) * h;
            s = s + h;
        }
        above = z;
        let packed = pack2x16float(vec2<f32>(min(tau, 65504.0), 0.0));
        if ((k & 1u) == 1u) {
            word = packed << 16u;
        } else {
            lm_tau_out[row + k / 2u] = word | packed;
            word = 0u;
        }
    }
    if (steps == lm.tau_steps) {
        atomicAdd(&lm_capped[0], 1u);
    }
    atomicAdd(&lm_capped[LM_WRITTEN], (tex.x + 1u) / 2u);
}

// lm_up_light's table, one row and one of J's azimuth nodes an invocation.
// Row i of n is the vertical cosine (i / (n - 1))^2. Along that direction
// from the grid's top: column 0 the air's transmittance to space; 1 and 2
// the molecules' and the haze's first scattering of the beam, per unit of
// the sun's irradiance and before the phase function; 3 + the node the rest
// of the air's light, J's, toward the camera. The air is marched in fine
// steps (LM_UP_DTAU, LM_UP_DZ), each read at its middle, and past the
// profile's top in closed form: its light per unit of its extinction as at
// the top, over the rest of its optical depth.
@compute @workgroup_size(64)
fn lm_up_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lm_up_out);
    let nodes = textureDimensions(lm_air_tex, 0).x;
    let row = gid.x / nodes;
    let node = gid.x % nodes;
    if (row >= dims.y) {
        return;
    }
    let r = f32(row) / f32(dims.y - 1u);
    let mu = r * r;
    // The direction whose lm_air_azimuth is the node's.
    // @domain: lm_sun_azimuth is (1, 0) wherever the sun's own is near zero
    let s = normalize(lm_sun_azimuth());
    let a = MC_PI * f32(node) / f32(nodes - 1u);
    let side = sqrt(max(1.0 - mu * mu, 0.0));
    let dir = vec3<f32>(side * (sin(a) * vec2<f32>(-s.y, s.x) - cos(a) * s),
                        mu);
    let top = u.surface_z + lm.level_dz * f32(lm.levels);
    var z = u.surface_z + lm.grid_top;
    var through = vec3<f32>(1.0);
    var molecules = vec3<f32>(0.0);
    var haze = vec3<f32>(0.0);
    var rest = vec3<f32>(0.0);
    var n = 0u;
    for (; n < LM_AIR_STEPS; n = n + 1u) {
        let k = lm_molecules(z) + vec3<f32>(lm_haze(z));
        let past = z >= top;
        var h = 0.0;
        var tau: vec3<f32>;
        var held: vec3<f32>;
        if (past) {
            tau = lm_air_tau(z, mu, MC_FAR);
            held = (1.0 - exp(-tau)) / max(k, vec3<f32>(1e-30));
        } else {
            let most = max(max(k.x, k.y), k.z);
            h = min(LM_UP_DTAU / max(most, 1e-12), LM_UP_DZ / max(mu, 1e-6));
            tau = lm_air_tau(z, mu, h);
            held = lm_held(tau / h, h);
        }
        let zp = z + 0.5 * h * mu;
        let w = through * held;
        let m = lm_molecules(zp);
        let hz = lm_haze(zp) * lm.haze_albedo;
        let sun = lm_air_sun(zp);
        molecules = molecules + w * m * sun;
        haze = haze + w * hz * sun;
        rest = rest + w * (m * lm_air_scattered(zp, dir, 0u)
                           + hz * lm_air_scattered(zp, dir, 1u));
        through = through * exp(-tau);
        if (past || max(max(through.x, through.y), through.z) < LM_UP_SPENT) {
            break;
        }
        z = z + h * mu;
    }
    if (n == LM_AIR_STEPS) {
        atomicAdd(&lm_capped[2], 1u);
    }
    if (node == 0u) {
        textureStore(lm_up_out, vec2<u32>(0u, row), vec4<f32>(through, 1.0));
        textureStore(lm_up_out, vec2<u32>(1u, row), vec4<f32>(molecules, 1.0));
        textureStore(lm_up_out, vec2<u32>(2u, row), vec4<f32>(haze, 1.0));
    }
    textureStore(lm_up_out, vec2<u32>(3u + node, row), vec4<f32>(rest, 1.0));
}

// The flux the even term reads, per cell: the bake's, less the part of the
// thinned beam that has scattered, E (exp(-c tau) - exp(-tau)), averaged
// over the light_tau texels in the cell. One thread a cell, over (cz, cy)
// and a slab of the cells along x from lm.row_base: the host sizes the
// slabs so that no job is long (a driver ends one at 2 s).
@compute @workgroup_size(8, 8, 1)
fn lm_even(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cells = vec3<u32>(gid.z + lm.row_base, gid.y, gid.x);   // (x, y, z)
    if (any(cells >= lm.cell_dims)) {
        return;
    }
    let texel = vec3<u32>(gid.x, gid.y, cells.x);
    let tex = vec3<i32>(lm_tau_dims());                     // (z, y, x)
    let ring = vec2<f32>(textureDimensions(light_tau, 0).zy);
    let past = select(1.0, 0.0, PERIODIC_DOMAIN);
    let per = i32(lm.tau_per_cell);
    let first = vec3<i32>(cells) * per;
    var beam = vec3<f32>(0.0);
    var count = 0.0;
    for (var a = 0; a < per; a = a + 1) {
        for (var b = 0; b < per; b = b + 1) {
            for (var c = 0; c < per; c = c + 1) {
                let j = first + vec3<i32>(a, b, c);
                if (j.x >= tex.z || j.y >= tex.y || j.z >= tex.x) {
                    continue;
                }
                var held = j.xy;
                if (lm.tau_lines != 0u) {
                    // The line nearest the place at its level.
                    let height = lm_tau_height(u32(j.z), u32(tex.x)) - u.bmin.z;
                    let line = vec2<f32>(j.xy) + 0.5 + past
                             - lm.tau_shear * height;
                    held = vec2<i32>(line - floor(line / ring) * ring);
                }
                let tau = textureLoad(light_tau,
                                      vec3<i32>(j.z, held.y, held.x), 0).r;
                var ice = 0.0;
                if (lm.has_ice != 0u) {
                    var at = u.bmin + (vec3<f32>(j) + 0.5)
                           / vec3<f32>(tex.zyx) * (u.bmax - u.bmin);
                    if (UNEVEN_LEVELS) {
                        at.z = level_frac_height((f32(j.z) + 0.5)
                                                 / f32(tex.x));
                    }
                    ice = clamp(ice_fraction_at(at), 0.0, 1.0);
                }
                beam = beam + exp(-lm_thin(ice) * tau) - exp(-tau);
                count = count + 1.0;
            }
        }
    }
    let raw = textureLoad(lm_flux, vec3<i32>(texel), 0).rgb;
    var centre = u.bmin.z + (f32(cells.z) + 0.5) * lm.cell_size.z;
    if (UNEVEN_LEVELS) {
        let k = i32(cells.z);
        centre = 0.5 * (level_cell_face_z(k, lm.cell_voxels)
                        + level_cell_face_z(k + 1, lm.cell_voxels));
    }
    let air = lm_air_sun(min(centre, u.bmax.z));
    let even = max(raw - lm.sun_irradiance * air / lm.flux_scale * beam
                   / max(count, 1.0), vec3<f32>(0.0));
    textureStore(lm_even_out, texel, vec4<f32>(even, 0.0));
    atomicAdd(&lm_capped[LM_EVEN_WRITTEN], 1u);
}
