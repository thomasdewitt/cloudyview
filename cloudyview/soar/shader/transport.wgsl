// Monte Carlo transport: what the path tracer (pathtrace.wgsl), the light
// bake and witness's march share. shader.py's assemble_transport(program)
// joins this file after the ocean's module and before the program, so it may
// call what the module has (the sea's functions, at the end, do) and the
// program may call anything here.
//
// What a program must declare, at any group and binding:
//
//   var<storage, read> mc_phase: array<vec4<f32>>;     the phase tables
//
// and nothing else: every other function here takes plain values, and none
// but the sea's reads a uniform, a lane or a texture.
//
// Colour. Everything is three channels, red, green and blue, each a band
// 0.05 um wide centred on 0.65, 0.55 and 0.45 um (cloudyview.radiance). A
// path carries one throughput per channel and is sampled as one path for
// all three. Where a choice depends on the channel (a scattering angle from
// a phase function that differs by channel, a free path through molecules
// whose extinction does), the channel it is drawn for is chosen with
// probability proportional to the path's throughput in that channel
// (mc_pick), and each channel's throughput is then multiplied by its own
// value over the mean of the three values under that choice
// (mc_choice_density). That leaves the sum of the three throughputs as it
// was. With nothing else changing them, the path's density is then the mean
// of the three channels' own densities, and no channel's throughput is ever
// more than three times what a path drawn for that channel alone would
// carry, however many scatterings deep: the same as choosing one channel for
// the whole path at its start and weighting each by the balance heuristic,
// without carrying anything more than the throughput.

const MC_PI: f32 = 3.141592653589793;
const MC_TWO_PI: f32 = 6.283185307179586;
const MC_INV_2P24: f32 = 5.9604644775390625e-08;   // 2^-24
// A distance that stands for no end.
const MC_FAR: f32 = 1e30;

// --- random numbers -----------------------------------------------------------

fn mc_rotl(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

// The next 32 bits of a xoshiro128++ stream.
fn mc_next(s: ptr<function, vec4<u32>>) -> u32 {
    var v = *s;
    let result = mc_rotl(v.x + v.w, 7u) + v.x;
    let shifted = v.y << 9u;
    v.z = v.z ^ v.x;
    v.w = v.w ^ v.y;
    v.y = v.y ^ v.z;
    v.x = v.x ^ v.w;
    v.z = v.z ^ shifted;
    v.w = mc_rotl(v.w, 11u);
    *s = v;
    return result;
}

// A uniform draw in [0, 1): 24 bits, every value a float32 holds exactly.
fn mc_rand(s: ptr<function, vec4<u32>>) -> f32 {
    return f32(mc_next(s) >> 8u) * MC_INV_2P24;
}

// A draw from the unit exponential distribution: the optical depth to the
// next collision. 1 - mc_rand is in (0, 1], at least 2^-24.
fn mc_exponential(s: ptr<function, vec4<u32>>) -> f32 {
    return -log(max(1.0 - mc_rand(s), 1e-30));
}

// PCG's output permutation after one step of its generator: a bijection of
// the 32-bit integers.
fn mc_mix(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// The stream of one sample: `a` and `b` say which (a pixel and its sample's
// number, or a photon's number and its batch), `seed` which render. Each
// goes through a bijection into a word of its own, so two different
// (a, b, seed) never start from the same state; a few steps then spread
// each word into the others. The fourth word is a nonzero constant, which
// keeps the state off xoshiro's one fixed point.
fn mc_stream(a: u32, b: u32, seed: u32) -> vec4<u32> {
    var s = vec4<u32>(mc_mix(a), mc_mix(b ^ 0x9e3779b9u),
                      mc_mix(seed ^ 0x85ebca6bu), 0x6a09e667u);
    for (var i = 0u; i < 8u; i = i + 1u) {
        mc_next(&s);
    }
    return s;
}

// --- directions -----------------------------------------------------------------

// The direction at azimuth `phi` about the unit axis `n` and at the polar
// angle whose cosine is 1 - one_minus_mu, in the branchless orthonormal
// basis of Duff et al. (2017). The angle comes as one minus its cosine
// because that is what a small angle is known by: the sine is taken from it
// as sqrt(x (2 - x)), which keeps the digits that sqrt(1 - mu^2) loses near
// mu = 1, where the phase functions' forward peaks and the sun's disc live.
fn mc_about(n: vec3<f32>, one_minus_mu: f32, phi: f32) -> vec3<f32> {
    let mu = 1.0 - one_minus_mu;
    let sign_z = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign_z + n.z);
    let b = n.x * n.y * a;
    let tangent = vec3<f32>(1.0 + sign_z * n.x * n.x * a, sign_z * b,
                            -sign_z * n.x);
    let bitangent = vec3<f32>(b, sign_z + n.y * n.y * a, -n.y);
    let sin_theta = sqrt(max(one_minus_mu * (2.0 - one_minus_mu), 0.0));
    // @domain: a unit vector's components in an orthonormal basis
    return normalize(sin_theta * cos(phi) * tangent
                     + sin_theta * sin(phi) * bitangent + mu * n);
}

// A direction to a uniformly chosen point of a disc about unit `axis` of
// angular radius theta, 1 - cos(theta) = one_minus_cos: the sun's.
fn mc_cone(axis: vec3<f32>, one_minus_cos: f32,
           s: ptr<function, vec4<u32>>) -> vec3<f32> {
    return mc_about(axis, mc_rand(s) * one_minus_cos, MC_TWO_PI * mc_rand(s));
}

// 1 - cos of the angle between two unit vectors, as |a - b|^2 / 2: no
// cosine near 1 is formed.
fn mc_one_minus_dot(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let off = a - b;
    return 0.5 * dot(off, off);
}

// --- colour ---------------------------------------------------------------------

// The channel a choice is drawn for: each with probability proportional to
// `weights` (a path's throughput), from the uniform draw `xi`. A path with
// no throughput left draws for red.
fn mc_pick(weights: vec3<f32>, xi: f32) -> u32 {
    let w = max(weights, vec3<f32>(0.0));
    let at = xi * (w.x + w.y + w.z);
    if (at < w.x) {
        return 0u;
    }
    if (at < w.x + w.y || w.z <= 0.0) {
        return 1u;
    }
    return 2u;
}

// The density a choice made by mc_pick under `weights` has, where drawing
// for channel c has density densities[c]: their mean, weighted by the
// chance of each channel. A path's throughput is multiplied by each
// channel's own density over this.
fn mc_choice_density(weights: vec3<f32>, densities: vec3<f32>) -> f32 {
    let w = max(weights, vec3<f32>(0.0));
    return dot(w, densities) / max(w.x + w.y + w.z, 1e-30);
}

// --- the phase tables ------------------------------------------------------------

// mc_phase, all of it vec4 rows of float32 (integers are stored as their
// bits, bitcast):
//
//   row 0           x: the number of tables, n.
//   rows 1 .. n     table k at row 1 + k: x, its first row; y, its number of
//                   nodes (0 for a table that is absent); z, the first row
//                   of its index. Bits.
//   each table      two rows per node, from forward scattering to backward
//                   at any spacing:
//                     (1 - mu, P_red, P_green, P_blue)
//                     (C_red, C_green, C_blue, 0)
//                   mu the cosine of the scattering angle (1 - mu is 0 at the
//                   first node and 2 at the last); P the phase function there
//                   (sr^-1, integrating to 1 over the sphere, linear in mu
//                   between nodes); C its integral over the sphere from the
//                   first node to this one (1 at the last). The node is kept
//                   as 1 - mu because a forward peak is a fraction of a
//                   degree wide, and that is the variable that resolves it
//                   in float32.
//   each index      MC_PHASE_BINS bins, two rows each, saying where in the
//                   table to look:
//                     (angle_lo, angle_hi, red_lo, red_hi)
//                     (green_lo, green_hi, blue_lo, blue_hi)
//                   node numbers counted from the table's first, as floats.
//                   Bin j's angle pair brackets every node position with
//                   j <= MC_PHASE_BINS sqrt((1 - mu) / 2) < j + 1 (sin of
//                   half the angle, so that bins are about even in angle);
//                   each channel's pair brackets every value c of its
//                   cumulative column with j <= MC_PHASE_BINS c < j + 1. The
//                   search that follows is then a step or two.
//
// cloudyview/soar/pathtracer.py phase_buffer() writes it.
const MC_PHASE_BINS: u32 = 1024u;

// Table k: its first row, its nodes, and its index's first row.
fn mc_phase_table(k: u32) -> vec3<u32> {
    return bitcast<vec3<u32>>(mc_phase[1u + k].xyz);
}

// Whether table k is there.
fn mc_phase_present(k: u32) -> bool {
    return k < bitcast<u32>(mc_phase[0].x) && mc_phase_table(k).y > 0u;
}

// Node i of a table whose first row is `first`: its first row, then its
// second.
fn mc_node(first: u32, i: u32) -> vec4<f32> {
    return mc_phase[first + 2u * i];
}

fn mc_node_cdf(first: u32, i: u32) -> vec4<f32> {
    return mc_phase[first + 2u * i + 1u];
}

// Table k's phase function per channel (sr^-1) at the scattering angle whose
// cosine is 1 - x.
fn mc_phase_eval(k: u32, x: f32) -> vec3<f32> {
    let t = mc_phase_table(k);
    let bin = min(u32(sqrt(max(0.5 * x, 0.0)) * f32(MC_PHASE_BINS)),
                  MC_PHASE_BINS - 1u);
    let bracket = mc_phase[t.z + 2u * bin].xy;
    var lo = u32(bracket.x);
    var hi = u32(bracket.y);
    for (var i = 0u; i < 24u; i = i + 1u) {
        if (hi - lo <= 1u) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (mc_node(t.x, mid).x <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = mc_node(t.x, lo);
    let b = mc_node(t.x, hi);
    let f = clamp((x - a.x) / max(b.x - a.x, 1e-30), 0.0, 1.0);
    return mix(a.yzw, b.yzw, f);
}

// A scattering angle drawn from table k's phase function in `channel`,
// exactly: the interval by bisection on that channel's cumulative column,
// then the place in it by inverting the integral of a density that is linear
// across the interval. Returns (1 - mu, the function there in all three
// channels), the second being what mc_phase_eval would give at that angle.
fn mc_phase_sample(k: u32, channel: u32,
                   s: ptr<function, vec4<u32>>) -> vec4<f32> {
    let t = mc_phase_table(k);
    let wanted = mc_rand(s) * mc_node_cdf(t.x, t.y - 1u)[channel];
    let bin = min(u32(wanted * f32(MC_PHASE_BINS)), MC_PHASE_BINS - 1u);
    // The bin's rows: (angle, red) then (green, blue).
    let first_row = mc_phase[t.z + 2u * bin];
    let second_row = mc_phase[t.z + 2u * bin + 1u];
    var bracket = second_row.zw;
    if (channel == 0u) {
        bracket = first_row.zw;
    } else if (channel == 1u) {
        bracket = second_row.xy;
    }
    var lo = u32(bracket.x);
    var hi = u32(bracket.y);
    for (var i = 0u; i < 24u; i = i + 1u) {
        if (hi - lo <= 1u) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (mc_node_cdf(t.x, mid)[channel] <= wanted) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = mc_node(t.x, lo);
    let b = mc_node(t.x, hi);
    let h = b.x - a.x;
    // Densities in 1 - mu: the phase function times the 2 pi of azimuth.
    let p0 = MC_TWO_PI * a[1u + channel];
    let p1 = MC_TWO_PI * b[1u + channel];
    let need = max(wanted - mc_node_cdf(t.x, lo)[channel], 0.0);
    // need = p0 d + (p1 - p0) d^2 / (2 h), solved in the form that does not
    // cancel when the density is flat.
    let slope = (p1 - p0) / max(h, 1e-30);
    let root = sqrt(max(p0 * p0 + 2.0 * slope * need, 0.0));
    let d = clamp(2.0 * need / max(p0 + root, 1e-30), 0.0, h);
    let f = clamp(d / max(h, 1e-30), 0.0, 1.0);
    return vec4<f32>(a.x + d, mix(a.yzw, b.yzw, f));
}

// --- the air --------------------------------------------------------------------
//
// Two scatterers whose extinction falls off exponentially with height above
// z = 0: the molecules (Rayleigh's phase function, no absorption, an
// extinction per channel) and the haze (Henyey and Greenstein's, one
// extinction for all channels). Their optical depth along a straight ray has
// a closed form, so a free path through them is drawn from it.

// The integral of exp(-z / height) along a ray that starts at height z0 with
// vertical direction cosine mu, over its first s metres (MC_FAR: all of it).
// Times an extinction at z = 0 it is an optical depth.
fn mc_air_mass(z0: f32, mu: f32, height: f32, s: f32) -> f32 {
    let k = exp(-z0 / height);
    if (s >= MC_FAR) {
        if (mu <= 0.0) {
            return MC_FAR;
        }
        return k * height / mu;
    }
    let x = mu * s / height;
    if (abs(x) < 1e-3) {
        return k * s * (1.0 - x * (0.5 - x / 6.0));
    }
    return k * height / mu * (1.0 - exp(-x));
}

// Its inverse: how far along the ray the optical depth of a scatterer of
// extinction `beta` at z = 0 reaches `tau`; MC_FAR if it never does.
fn mc_air_distance(z0: f32, mu: f32, beta: f32, height: f32,
                   tau: f32) -> f32 {
    let local = beta * exp(-z0 / height);
    if (local <= 0.0) {
        return MC_FAR;
    }
    let flat = tau / local;
    let q = flat * mu / height;
    if (abs(q) < 1e-3) {
        return min(flat * (1.0 + q * (0.5 + q / 3.0)), MC_FAR);
    }
    if (q >= 1.0) {
        return MC_FAR;
    }
    // @domain: q < 1 here
    return min(-height / mu * log(1.0 - q), MC_FAR);
}

// What a stretch of a path's ray through the molecules does to its
// throughput `thr`, when the stretch's length was drawn for a channel chosen
// by mc_pick(thr): `beta` the molecules' extinction at z = 0 per channel,
// `mass` the stretch's mc_air_mass at their scale height, `scattered`
// whether it ends at a scattering by them. Each channel takes what the
// stretch really transmits (times its extinction, at a scattering) over the
// same averaged over the choice. The exponents are taken from the least of
// the three extinctions, which cancels and keeps the terms from underflowing
// together.
fn mc_molecule_weight(thr: vec3<f32>, beta: vec3<f32>, mass: f32,
                      scattered: bool) -> vec3<f32> {
    let least = min(min(beta.x, beta.y), beta.z);
    var through = exp(-(beta - vec3<f32>(least)) * mass);
    if (scattered) {
        through = through * beta;
    }
    return thr * through / max(mc_choice_density(thr, through), 1e-30);
}

// Rayleigh's phase function (sr^-1) at scattering cosine mu.
fn mc_rayleigh(mu: f32) -> f32 {
    return 3.0 / (16.0 * MC_PI) * (1.0 + mu * mu);
}

// A scattering angle from it, as 1 - mu, from the uniform draw xi:
// mu^3 + 3 mu = 2 z with z = 2 (2 xi - 1), by Cardano.
fn mc_rayleigh_sample(xi: f32) -> f32 {
    let z = 2.0 * (2.0 * xi - 1.0);
    // @domain: z + sqrt(z^2 + 1) > 0
    let root = pow(z + sqrt(z * z + 1.0), 1.0 / 3.0);
    return clamp(1.0 - (root - 1.0 / root), 0.0, 2.0);
}

// Henyey and Greenstein's phase function (sr^-1) at scattering cosine mu.
fn mc_hg(mu: f32, g: f32) -> f32 {
    // 1 + g^2 - 2 g mu is at least (1 - |g|)^2.
    let spread = max(1.0 + g * g - 2.0 * g * mu, 1e-12);
    return (1.0 - g * g) / (4.0 * MC_PI * pow(spread, 1.5));
}

// A scattering angle from it, as 1 - mu, from the uniform draw xi.
fn mc_hg_sample(xi: f32, g: f32) -> f32 {
    if (abs(g) < 1e-3) {
        return 2.0 * xi;
    }
    let r = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
    return clamp(1.0 - (1.0 + g * g - r * r) / (2.0 * g), 0.0, 2.0);
}

// --- a rough water surface --------------------------------------------------------
//
// Facets whose slopes are Beckmann's distribution of mean square slope alpha2
// (Cox and Munk's measurements of the sea are such a distribution), each
// reflecting by Fresnel's law.

// The share of unpolarised light that a facet reflects when the light meets
// it at the angle whose cosine is c, from air into a medium of refractive
// index n > 1: Fresnel's equations, whole.
fn mc_fresnel(c: f32, n: f32) -> f32 {
    let ci = clamp(c, 0.0, 1.0);
    // The cosine of the refracted ray: sin^2 of it is (1 - ci^2) / n^2.
    let ct = sqrt(max(1.0 - (1.0 - ci * ci) / (n * n), 0.0));
    let s = (ci - n * ct) / (ci + n * ct);
    let p = (n * ci - ct) / (n * ci + ct);
    return 0.5 * (s * s + p * p);
}

// The share of the facets that a direction at cosine c from the mean normal
// sees unshadowed (Smith's, for Beckmann's slopes, in Walter et al.'s
// rational form).
fn mc_facets_visible(c: f32, alpha2: f32) -> f32 {
    let cc = clamp(c, 1e-4, 1.0);
    let tangent = sqrt(max(1.0 - cc * cc, 0.0)) / cc;
    if (tangent <= 1e-6) {
        return 1.0;
    }
    let a = 1.0 / (sqrt(max(alpha2, 1e-8)) * tangent);
    if (a >= 1.6) {
        return 1.0;
    }
    return (3.535 * a + 2.181 * a * a) / (1.0 + 2.276 * a + 2.577 * a * a);
}

// Beckmann's density of facet normals (sr^-1 of normal, projected on the
// mean plane) at a normal whose cosine from the mean normal is c.
fn mc_beckmann(c: f32, alpha2: f32) -> f32 {
    let c2 = max(c * c, 1e-8);
    let a2 = max(alpha2, 1e-8);
    return exp(-(1.0 - c2) / (c2 * a2)) / (MC_PI * a2 * c2 * c2);
}

// erf, within 1.5e-7 (Abramowitz and Stegun 7.1.26).
fn mc_erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * abs(x));
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                     - 0.284496736) * t + 0.254829592) * t) * exp(-x * x);
    return select(-y, y, x >= 0.0);
}

const MC_INV_SQRT_PI: f32 = 0.5641895835477563;

// The inverse of erf on (-1, 1) (Giles 2012, single precision).
fn mc_erfinv(x: f32) -> f32 {
    var w = -log(max((1.0 - x) * (1.0 + x), 1e-30));
    var p: f32;
    if (w < 5.0) {
        w = w - 2.5;
        p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        p = 1.50140941 + p * w;
    } else {
        // @domain: w is 5 or more in this branch
        w = sqrt(w) - 3.0;
        p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        p = 2.83297682 + p * w;
    }
    return p * x;
}

// Smith's share of the facets seen from cosine c, as mc_facets_visible,
// but exactly: the share mc_beckmann_visible draws by.
fn mc_facets_visible_exact(c: f32, alpha2: f32) -> f32 {
    let cc = clamp(c, 1e-4, 1.0);
    let tangent = sqrt(max(1.0 - cc * cc, 0.0)) / cc;
    if (tangent <= 1e-6) {
        return 1.0;
    }
    let a = 1.0 / (sqrt(max(alpha2, 1e-8)) * tangent);
    let lambda = 0.5 * (mc_erf(a) - 1.0)
               + exp(-a * a) * MC_INV_SQRT_PI / (2.0 * a);
    return 1.0 / (1.0 + lambda);
}

// Beckmann's slopes (of unit roughness) that a direction at angle theta from
// the mean normal sees, in proportion to how much of each it sees, the
// direction's azimuth along +x: Heitz and d'Eon's (2014) sampling, by the
// numerical inversion of its x part that Mitsuba uses. u1 and u2 in [0, 1).
fn mc_visible_slopes(theta: f32, u1: f32, u2: f32) -> vec2<f32> {
    if (theta < 1e-4) {
        let r = sqrt(max(-log(max(1.0 - u1, 1e-30)), 0.0));
        return r * vec2<f32>(cos(MC_TWO_PI * u2), sin(MC_TWO_PI * u2));
    }
    let tan_t = tan(theta);
    let cot_t = 1.0 / tan_t;
    let inv_sqrt_pi = MC_INV_SQRT_PI;
    // The x part's distribution, in erf's domain, is inverted between lo
    // and hi from a fitted first guess, by Newton's steps kept in the
    // bracket.
    var lo = -1.0;
    var hi = mc_erf(cot_t);
    let x = max(u1, 1e-6);
    let fit = 1.0 + theta * (-0.876 + theta * (0.4265 - 0.0594 * theta));
    var b = hi - (1.0 + hi) * pow(max(1.0 - x, 0.0), fit);
    let norm = 1.0 / (1.0 + hi + inv_sqrt_pi * tan_t * exp(-cot_t * cot_t));
    for (var it = 0u; it < 9u; it = it + 1u) {
        if (!(b >= lo && b <= hi)) {
            b = 0.5 * (lo + hi);
        }
        let inv = mc_erfinv(b);
        let value = norm * (1.0 + b + inv_sqrt_pi * tan_t * exp(-inv * inv))
                  - x;
        if (abs(value) < 1e-5) {
            break;
        }
        if (value > 0.0) {
            hi = b;
        } else {
            lo = b;
        }
        b = b - value / (norm * (1.0 - inv * tan_t));
    }
    return vec2<f32>(mc_erfinv(b), mc_erfinv(2.0 * max(u2, 1e-6) - 1.0));
}

// A facet normal about the unit mean normal `n`, drawn among the facets a
// direction `o` sees, in proportion to how much of each it sees: density
// mc_beckmann(m.n) max(o.m, 0) / (o.n) times mc_facets_visible_exact(o.n)
// over m, for slope variance alpha2. o is above the mean plane.
fn mc_beckmann_visible(n: vec3<f32>, o: vec3<f32>, alpha2: f32, u1: f32,
                       u2: f32) -> vec3<f32> {
    let c = dot(o, n);
    var tx = o - c * n;
    let s = length(tx);
    if (s > 1e-6) {
        tx = tx / s;
    } else {
        // @domain: a unit vector across a unit normal not along it
        tx = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0),
                                       vec3<f32>(0.0, 0.0, 1.0),
                                       abs(n.z) < 0.9)));
    }
    let ty = cross(n, tx);
    let alpha = sqrt(max(alpha2, 1e-8));
    // The slopes of unit roughness for o stretched by alpha, then scaled.
    let slope = alpha * mc_visible_slopes(atan2(alpha * s, c), u1, u2);
    // @domain: the mean normal plus a tangent offset, never zero
    return normalize(n - slope.x * tx - slope.y * ty);
}

// --- the sea ---------------------------------------------------------------------
//
// The sea where a ray meets it, as the path tracer and witness's march both
// take it: the wave tile's mean normal over the ray's footprint (ocean.wgsl),
// the wind's unresolved slopes below it as Beckmann facets, and the water's
// body under them. Unlike the rest of this file, these read the wave tile and
// the uniform block's surface rows.

// Water's refractive index across the visible, one for every channel: 1.34,
// sea water's at 20 C (Mobley 1994, Light and Water), which changes by under
// 1% from 450 to 650 nm. Its reflectance at normal incidence,
// ((n - 1) / (n + 1))^2. The slope variance of the whole wave tile
// (ocean.wgsl's sea_variance_at at its last level).
const MC_WATER_N: f32 = 1.34;
const MC_SEA_F0: f32 = 0.0211118;
const MC_SEA_TILE_VARIANCE: f32 = 0.0158;
// How much wider than a pixel a camera ray's look at the waves is. At 1.5 one
// ray a pixel is about as noisy as over the sea before these waves, and the
// waves still show more (benchmarking/2026-12-23-better-sea/results.md).
const MC_SEA_FOOTPRINT: f32 = 1.5;
// The share of rays that go on from the sea by reflection off a facet; the
// rest go on from the water below it (mc_sea_onward).
const MC_SEA_REFLECT_SHARE: f32 = 0.9;

// What the body of the water sends back, per channel, of light that crosses
// the surface on the way in at cosine c_in to the vertical and on the way out
// at c_out: `water` (u.water_reflectance) at normal incidence, and less
// toward grazing by what the surface reflects instead, each way. Over pi it
// is the body's BRDF. Its light crosses the mean surface, so the cosines are
// to the vertical and not to the wave tile's normal.
fn mc_sea_body(water: vec3<f32>, c_in: f32, c_out: f32) -> vec3<f32> {
    return water * (1.0 - mc_fresnel(c_in, MC_WATER_N))
         * (1.0 - mc_fresnel(c_out, MC_WATER_N)) / (1.0 - MC_SEA_F0);
}

// The sea at `at_sea`, met by a ray along `d`: the mean normal of the ray's
// footprint (xyz) and the variance of the slopes below it (w), the wind's
// total `sea_alpha2` less what the tile resolves at that footprint. A camera
// ray's footprint is MC_SEA_FOOTPRINT times its pixel's, `pixel_angle` across
// (radians); any later ray's is taken wide, the whole tile, the same anywhere.
// A camera ray's own origin may have been moved (pathtrace.wgsl's pt_aim,
// pt_path), so where it meets the sea, and how far that is, are reckoned from
// the camera.
fn mc_sea_surface(at_sea: vec3<f32>, d: vec3<f32>, camera: bool,
                  pixel_angle: f32, sea_alpha2: f32) -> vec4<f32> {
    var lod = u.tile_max_lod + SEA_LONG_LEVELS;
    var tile_xy = at_sea.xy;
    if (camera) {
        let t_camera = (u.surface_z - u.cam_origin.z) / d.z;
        tile_xy = u.cam_origin.xy + d.xy * t_camera;
        lod = clamp(log2(max(MC_SEA_FOOTPRINT * t_camera * pixel_angle
                             / u.tile_cell, 1.0)),
                    0.0, u.tile_max_lod + SEA_LONG_LEVELS);
    }
    let waves = sea_waves(tile_xy, lod);
    // @domain: 1 or more long
    var normal = normalize(vec3<f32>(-waves.slope, 1.0));
    if (dot(normal, -d) <= 1e-3) {
        normal = vec3<f32>(0.0, 0.0, 1.0);
    }
    // The slopes no tile holds follow the long waves as the short ones do.
    let alpha2 = max((sea_alpha2 - MC_SEA_TILE_VARIANCE) * waves.gain
                     + waves.variance, 1e-4);
    return vec4<f32>(normal, alpha2);
}

// What the sea of mean normal `normal` and slope variance `alpha2` sends
// toward `toward` of the sun's irradiance from `sun`, per steradian: the
// water's body, and the facets that face halfway between the two.
fn mc_sea_sunlit(water: vec3<f32>, normal: vec3<f32>, toward: vec3<f32>,
                 sun: vec3<f32>, alpha2: f32) -> vec3<f32> {
    let n_out = max(dot(normal, toward), 1e-3);
    let seen = mc_facets_visible(n_out, alpha2);
    let up_out = max(toward.z, 0.0);
    let up_sun = max(sun.z, 0.0);
    var lit = mc_sea_body(water, up_sun, up_out) / MC_PI * up_sun;
    let n_sun = dot(normal, sun);
    if (n_sun > 0.0) {
        // @domain: the sum of two unit vectors less than 180 degrees apart (both above the surface)
        let half = normalize(toward + sun);
        let n_half = max(dot(normal, half), 1e-4);
        lit = lit + vec3<f32>(mc_fresnel(dot(toward, half), MC_WATER_N)
                              * mc_beckmann(n_half, alpha2) * seen
                              * mc_facets_visible(n_sun, alpha2)
                              / (4.0 * n_out));
    }
    return lit;
}

// The way on from the sea for a ray that came in along -toward, carrying
// `thr`: with the chance `reflect_share` (MC_SEA_REFLECT_SHARE, or 1 for a
// caller that takes the water's body otherwise) off a facet drawn among
// those the ray sees (mc_beckmann_visible), otherwise out of the water,
// cosine-weighted about the vertical. Off a facet the weight is Fresnel's
// reflectance times the share of the facets the way on sees, near even from
// draw to draw (and the ratio of mc_facets_visible's rational form to the
// exact one the draw follows, within half a percent of 1). The direction
// (zero when the reflection goes below the mean plane or the horizon, and
// the ray ends) and what the ray carries on.
struct McSeaOnward {
    dir: vec3<f32>,
    thr: vec3<f32>,
};

fn mc_sea_onward(water: vec3<f32>, normal: vec3<f32>, toward: vec3<f32>,
                 alpha2: f32, thr: vec3<f32>, reflect_share: f32,
                 rng: ptr<function, vec4<u32>>) -> McSeaOnward {
    if (mc_rand(rng) < reflect_share) {
        let u1 = mc_rand(rng);
        return mc_sea_off_facet(normal, toward, alpha2, thr, reflect_share,
                                u1, mc_rand(rng));
    }
    // The body's value over pi, times the cosine, over the density cos / pi.
    var on: McSeaOnward;
    on.dir = mc_about(vec3<f32>(0.0, 0.0, 1.0),
                      1.0 - sqrt(max(mc_rand(rng), 0.0)),
                      MC_TWO_PI * mc_rand(rng));
    on.thr = thr * mc_sea_body(water, on.dir.z, max(toward.z, 0.0))
           / (1.0 - reflect_share);
    return on;
}

// mc_sea_onward's way off a facet, the one the two numbers u1 and u2 (0 to 1)
// pick.
fn mc_sea_off_facet(normal: vec3<f32>, toward: vec3<f32>, alpha2: f32,
                    thr: vec3<f32>, reflect_share: f32, u1: f32,
                    u2: f32) -> McSeaOnward {
    var on = McSeaOnward(vec3<f32>(0.0), thr);
    let n_out = max(dot(normal, toward), 1e-3);
    let facet = mc_beckmann_visible(normal, toward, alpha2, u1, u2);
    let out_facet = dot(toward, facet);
    let onward = 2.0 * out_facet * facet - toward;
    let n_on = dot(normal, onward);
    if (out_facet > 0.0 && n_on > 0.0 && onward.z > 1e-4) {
        on.thr = thr
            * (mc_fresnel(out_facet, MC_WATER_N)
               * mc_facets_visible(n_out, alpha2)
               * mc_facets_visible(n_on, alpha2)
               / (mc_facets_visible_exact(n_out, alpha2) * reflect_share));
        // @domain: the reflection of a unit vector in a unit facet normal
        on.dir = normalize(onward);
    }
    return on;
}
