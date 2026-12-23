// The quick light's air (quicklight/params.wgsl): the light scattered in the
// air over the sea, plane-parallel, with the cloud in it on average.
//
// ql_sky holds the radiance by level (ql.level_dz thick, from the floor) and
// by the bin of the direction light travels in, the light bake's profile's
// bins: QL_MU even in the vertical cosine, times QL_PHI even in the azimuth
// from the sun's, 0 to pi, the two sides of the sun's vertical plane
// together. As the bake's, it is the mean over the level and the bin of the
// light that has scattered at least once, off the air, the sea or the cloud.
//
// The cloud comes in through ql_mean, the averages over the period that the
// gather makes at each level and sector (gather.wgsl, ql_profile): the light
// C the cloud sends that way, the share T of what is beyond the cloud that
// is left, the share B of the sun's beam. In clear sky C = 0, T = B = 1.
//
// One iteration is ql_scatter and then ql_transport:
//   J(z, w)  = sum over bins of ql_sky(z, w') p(w', w), for the molecules and
//              the haze, plus the first scattering of the sun's beam times B;
//   ql_sky   = C + J carried along each direction through the levels, from
//              space down and from the sea up, exactly for J even over a
//              level, and dimmed by T as the levels pass through the cloud.
// Each iteration adds an order of scattering; the air's optical depth is
// about 0.3, so ten leave well under a thousandth. ql_open is J carried so
// without the cloud's dimming, and without C: what a ray that has got
// through the cloud meets beyond it. ql_kernel is the two phase functions
// between bins and ql_first the beam's first scattering, made once by
// ql_kernel_fill and ql_first_fill, as ql_sea is by ql_sea_fill.

@group(2) @binding(1) var<storage, read_write> ql_sky: array<vec4<f32>>;
@group(2) @binding(2) var<storage, read_write> ql_source: array<vec4<f32>>;
@group(2) @binding(3) var<storage, read_write> ql_kernel: array<vec2<f32>>;
@group(2) @binding(16) var<storage, read_write> ql_open: array<vec4<f32>>;
// The phase functions toward each bin from the beam, averaged over the bin.
@group(2) @binding(17) var<storage, read_write> ql_first: array<vec2<f32>>;
// Per level and sector C (rgb) and T (a), and after a level's sectors the
// light still about the beam, D* - D (rgb), and B (a).
@group(2) @binding(18) var<storage, read_write> ql_mean: array<vec4<f32>>;

// What the sea sends into each bin going up (rows) of the light in each bin
// going down, and in the row's last of the sun's beam (ql_sea_fill).
@group(2) @binding(21) var<storage, read_write> ql_sea: array<vec4<f32>>;

const QL_SUB: u32 = 6u;        // points per bin side in the kernel
const QL_SUB_MU: u32 = 6u;     // vertical cosines per bin in the transport
const QL_SEA_SUB: u32 = 6u;    // points per side of a bin the sea sends into

fn ql_bin_mu(m: u32, part: f32) -> f32 {
    return (f32(m) + part) * 2.0 / f32(QL_MU) - 1.0;
}

fn ql_bin_phi(f: u32, part: f32) -> f32 {
    return (f32(f) + part) * MC_PI / f32(QL_PHI);
}

// Both phase functions, the molecules' and the haze's, at the cosine c of
// the angle turned through.
fn ql_phases(c: f32) -> vec2<f32> {
    return vec2<f32>(mc_rayleigh(c), mc_hg(c, ql.haze_g));
}

// ql_kernel[in * QL_BINS + out]: the mean over the bins of the phase
// functions times a bin's solid angle (both sides of the sun's plane). In this
// order the lanes of ql_scatter, a bin out each, read side by side; the other
// way round each reads a row of its own, 15 times as slow on an integrated
// Radeon.
// Scaled so that what a bin sends out sums to what it scattered.
@compute @workgroup_size(64)
fn ql_kernel_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let into = gid.x + gid.y * 64u * 256u;
    if (into >= QL_BINS * QL_BINS) {
        return;
    }
    let b_in = into / QL_BINS;
    let b_out = into % QL_BINS;
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < QL_SUB * QL_SUB; i = i + 1u) {
        let part = (vec2<f32>(f32(i / QL_SUB), f32(i % QL_SUB)) + 0.5)
                 / f32(QL_SUB);
        // The outgoing bin's points are the ingoing ones turned about, so
        // that all pairs of a point's two coordinates are met.
        let mu_in = ql_bin_mu(b_in / QL_PHI, part.x);
        let a_in = ql_bin_phi(b_in % QL_PHI, part.y);
        for (var j = 0u; j < 9u; j = j + 1u) {
            let q = (vec2<f32>(f32(j / 3u), f32(j % 3u)) + 0.5) / 3.0;
            let mu_out = ql_bin_mu(b_out / QL_PHI, q.x);
            let a_out = ql_bin_phi(b_out % QL_PHI, q.y);
            let side = sqrt(max((1.0 - mu_in * mu_in) * (1.0 - mu_out * mu_out), 0.0));
            sum = sum + ql_phases(mu_in * mu_out + side * cos(a_in - a_out))
                      + ql_phases(mu_in * mu_out + side * cos(a_in + a_out));
        }
    }
    let solid = QL_FOUR_PI / f32(QL_BINS);
    ql_kernel[into] = sum * solid / f32(18u * QL_SUB * QL_SUB);
}

fn ql_level_z(level: u32) -> f32 {
    return (f32(level) + 0.5) * ql.level_dz;
}

@compute @workgroup_size(64)
fn ql_first_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= QL_BINS) {
        return;
    }
    var p = vec2<f32>(0.0);
    for (var i = 0u; i < QL_SUB * QL_SUB; i = i + 1u) {
        let part = (vec2<f32>(f32(i / QL_SUB), f32(i % QL_SUB)) + 0.5)
                 / f32(QL_SUB);
        let d = ql_direction(ql_bin_mu(b / QL_PHI, part.x),
                             ql_bin_phi(b % QL_PHI, part.y));
        p = p + ql_phases(-dot(d, u.sun_dir));
    }
    ql_first[b] = p / f32(QL_SUB * QL_SUB);
}

// ql_mean at a level: a sector's C and T, or (`s` past the sectors) the
// light about the beam and B. Above the air's grid there is no cloud.
fn ql_mean_at(level: u32, s: u32) -> vec4<f32> {
    if (level >= ql.grid_dims.z) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return ql_mean[level * (ql_sectors() + 1u) + s];
}

// ql_mean for a clear sky.
@compute @workgroup_size(64)
fn ql_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < ql.grid_dims.z * (ql_sectors() + 1u)) {
        ql_mean[gid.x] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
}

@compute @workgroup_size(64)
fn ql_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= QL_BINS || gid.y >= ql.levels) {
        return;
    }
    let at = gid.x + gid.y * QL_BINS;
    var molecules = vec3<f32>(0.0);
    var haze = vec3<f32>(0.0);
    for (var b = 0u; b < QL_BINS; b = b + 1u) {
        let k = ql_kernel[b * QL_BINS + gid.x];
        let l = ql_sky[gid.y * QL_BINS + b].rgb;
        molecules = molecules + k.x * l;
        haze = haze + k.y * l;
    }
    let z = ql_level_z(gid.y);
    let beam = ql_beam(z) * ql_mean_at(gid.y, ql_sectors()).a;
    molecules = molecules + ql_first[gid.x].x * beam;
    haze = haze + ql_first[gid.x].y * beam;
    ql_source[at] = vec4<f32>(
        ql_molecules(z) * molecules + ql_haze(z) * ql.haze_albedo * haze, 0.0);
}

// ql_sea: off the facets and out of the water, by mc_sea_sunlit's BRDF, the
// mean over both bins. A low sun's image in the sea is narrower than a bin, and
// near the horizon the BRDF changes within one: at the bins' middles alone the
// sea sent up a quarter of a 12 degree sun's light and twice the sky's.
@compute @workgroup_size(64)
fn ql_sea_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let into = gid.x + gid.y * 64u * 256u;
    let row = QL_BINS / 2u + 1u;
    if (into >= row * (QL_BINS / 2u)) {
        return;
    }
    if (ql.sea_alpha2 <= 0.0) {
        ql_sea[into] = vec4<f32>(0.0);
        return;
    }
    let up = vec3<f32>(0.0, 0.0, 1.0);
    let b_out = QL_BINS / 2u + into / row;
    let b_in = into % row;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < QL_SEA_SUB * QL_SEA_SUB; i = i + 1u) {
        let part = (vec2<f32>(f32(i / QL_SEA_SUB), f32(i % QL_SEA_SUB)) + 0.5)
                 / f32(QL_SEA_SUB);
        let out = ql_direction(ql_bin_mu(b_out / QL_PHI, part.x),
                               ql_bin_phi(b_out % QL_PHI, part.y));
        if (b_in == row - 1u) {
            sum = sum + mc_sea_sunlit(u.water_reflectance, up, out, u.sun_dir,
                                      ql.sea_alpha2);
            continue;
        }
        for (var j = 0u; j < 9u; j = j + 1u) {
            let q = (vec2<f32>(f32(j / 3u), f32(j % 3u)) + 0.5) / 3.0;
            let mu = ql_bin_mu(b_in / QL_PHI, q.x);
            let a = ql_bin_phi(b_in % QL_PHI, q.y);
            sum = sum + (mc_sea_sunlit(u.water_reflectance, up, out,
                                       -ql_direction(mu, a), ql.sea_alpha2)
                         + mc_sea_sunlit(u.water_reflectance, up, out,
                                         -ql_direction(mu, -a), ql.sea_alpha2))
                      * QL_FOUR_PI / f32(18u * QL_BINS);
        }
    }
    ql_sea[into] = vec4<f32>(sum / f32(QL_SEA_SUB * QL_SEA_SUB), 0.0);
}

// By night, the radiance of the sky and of the floor (params.wgsl).
const QL_NIGHT_SKY: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
const QL_NIGHT_FLOOR: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);

// The light the sea sends into the bin b (up). The radiance coming down is the
// lowest level's.
fn ql_floor(b: u32) -> vec3<f32> {
    if (CITY) {
        return QL_NIGHT_FLOOR / ql.flux_scale;
    }
    let row = QL_BINS / 2u + 1u;
    let at = (b - QL_BINS / 2u) * row;
    var sum = ql_beam(0.0) * ql_mean_at(0u, ql_sectors()).a * ql_sea[at + row - 1u].rgb;
    for (var i = 0u; i < QL_BINS / 2u; i = i + 1u) {
        sum = sum + ql_sea[at + i].rgb * ql_sky[i].rgb;
    }
    return sum;
}

// The mean of ql_mean over the two sectors, one a side of the sun's plane,
// that bin b is in.
fn ql_mean_bin(level: u32, b: u32) -> vec4<f32> {
    let m = b / QL_PHI;
    let f = b % QL_PHI;
    return 0.5 * (ql_mean_at(level, ql_sector_of(m, f, false))
                + ql_mean_at(level, ql_sector_of(m, f, true)));
}

// The bins going down (ql.colour 0), then those going up (1), which start
// from what the first sent to the sea.
@compute @workgroup_size(16)
fn ql_transport(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x + ql.colour * (QL_BINS / 2u);
    if (gid.x >= QL_BINS / 2u) {
        return;
    }
    let m = b / QL_PHI;
    let n = ql.levels;
    let rising = m >= QL_MU / 2u;
    // The light still about the beam, spread as one scattering spreads it.
    for (var level = 0u; level < n; level = level + 1u) {
        let about = ql_mean_at(level, ql_sectors()).rgb * ql_first[b].y;
        ql_sky[level * QL_BINS + b] = vec4<f32>(about, 0.0);
        ql_open[level * QL_BINS + b] = vec4<f32>(0.0);
    }
    var off_sea = vec3<f32>(0.0);
    if (rising) {
        off_sea = ql_floor(b);
    }
    for (var s = 0u; s < QL_SUB_MU; s = s + 1u) {
        let mu = ql_bin_mu(m, (f32(s) + 0.5) / f32(QL_SUB_MU));
        var l = vec3<f32>(0.0);
        if (rising) {
            l = off_sea;
        } else {
            // The air above the levels, its light per unit of extinction as
            // at their top.
            let z = f32(n) * ql.level_dz;
            let zt = ql_level_z(n - 1u);
            let kt = ql_molecules(zt) + vec3<f32>(ql_haze(zt));
            l = ql_source[(n - 1u) * QL_BINS + b].rgb / kt
              * (1.0 - exp(-ql_air_tau(z, -mu, MC_FAR)));
            if (CITY) {
                l = QL_NIGHT_SKY / ql.flux_scale;
            }
        }
        // l goes on through the cloud, clear past it, and `cloud` is the
        // light of the cloud itself above its last level.
        var clear = l;
        var cloud = vec3<f32>(0.0);
        var before = 1.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let level = select(n - 1u - i, i, rising);
            let z = ql_level_z(level);
            let k = ql_molecules(z) + vec3<f32>(ql_haze(z));
            let tau = max(k * ql.level_dz / abs(mu), vec3<f32>(1e-7));
            let j = ql_source[level * QL_BINS + b].rgb / k;
            let through = exp(-tau);
            // 1 - (1 - e^-tau) / tau, by its series where tau is small.
            let kept = select(1.0 - (1.0 - through) / tau,
                              0.5 * tau - tau * tau / 6.0, tau < vec3<f32>(1e-2));
            var mean = mix(l, j, kept);
            if (level < ql.grid_dims.z) {
                let here = ql_mean_bin(level, b);
                l = l * min(here.a / max(before, 1e-6), 1.0);
                before = here.a;
                cloud = here.rgb;
                mean = mix(l, j, kept) + cloud;
            } else {
                mean = mean + cloud * (1.0 - kept);
                cloud = cloud * through;
            }
            let at = level * QL_BINS + b;
            ql_sky[at] = ql_sky[at] + vec4<f32>(mean / f32(QL_SUB_MU), 0.0);
            ql_open[at] = ql_open[at]
                        + vec4<f32>(mix(clear, j, kept) / f32(QL_SUB_MU), 0.0);
            l = l * through + j * (1.0 - through);
            clear = clear * through + j * (1.0 - through);
        }
    }
}
