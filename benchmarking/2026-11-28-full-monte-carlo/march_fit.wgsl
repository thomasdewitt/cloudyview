// march_fit.py's marcher: joined after the path tracer's module, whose
// uniform block, field and sky it reads. A camera ray is marched through the
// full-resolution field in equal steps, in the similarity-scaled cloud: the
// extinction is taken as (1 - albedo g) of the field's, g the phase
// function's mean cosine, and scattering as even in all directions. What a
// step then emits is the light there, as a scalar flux (a texture of two,
// the sun's and the sky's), over 4 pi. Not a renderer: a test of what a
// lighting that knows only a scalar flux at each point can show.

struct MarchFit {
    // A position's fraction of the box, times the scale plus the offset, is
    // its coordinate in the light texture. Then the step (m).
    light_scale: vec3<f32>,
    step: f32,
    // Then the cloud's single-scattering albedo.
    light_offset: vec3<f32>,
    albedo: f32,
    // The sun's irradiance, and the liquid phase function's g.
    sun_rgb: vec3<f32>,
    g_liquid: f32,
    // The sky's colour at the sun's luminance, and the ice function's g.
    sky_rgb: vec3<f32>,
    g_ice: f32,
    // The first pixel of this dispatch, and spares.
    first: u32,
    spare0: u32,
    spare1: u32,
    spare2: u32,
};

@group(2) @binding(11) var<uniform> mf: MarchFit;
@group(2) @binding(12) var mf_light: texture_3d<f32>;
@group(2) @binding(13) var mf_samp: sampler;
@group(2) @binding(14) var<storage, read_write> mf_out: array<vec4<f32>>;

const MF_SUB: u32 = 2u;                         // rays a pixel, along each axis
const MF_EVEN: f32 = 0.07957747154594767;       // 1 / (4 pi)
const MF_MAX_STEPS: u32 = 20000u;

@compute @workgroup_size(64)
fn mf_march(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = mf.first + gid.x;
    if (pixel >= pp.image_size.x * pp.image_size.y) {
        return;
    }
    let box = u.bmax - u.bmin;
    var sum = vec3<f32>(0.0);
    var through = 0.0;
    for (var sub = 0u; sub < MF_SUB * MF_SUB; sub = sub + 1u) {
        let corner = vec2<f32>(f32(pixel % pp.image_size.x),
                               f32(pixel / pp.image_size.x));
        let at = corner + (vec2<f32>(f32(sub % MF_SUB), f32(sub / MF_SUB))
                           + 0.5) / f32(MF_SUB);
        let ndc_x = (2.0 * at.x / f32(pp.image_size.x) - 1.0) * u.tan_half_fov;
        let ndc_y = (1.0 - 2.0 * at.y / f32(pp.image_size.y))
                  * u.tan_half_fov / u.aspect;
        // @domain: forward plus in-plane offsets of the camera's orthonormal basis
        let dir = normalize(u.cam_forward + ndc_x * u.cam_right
                            + ndc_y * u.cam_up);
        let span = ray_box(u.cam_origin, safe_inv_dir(dir));
        let t0 = max(span.x, 0.0);
        var radiance = vec3<f32>(0.0);
        var trans = 1.0;
        if (span.y > t0) {
            let count = min(u32(ceil((span.y - t0) / mf.step)), MF_MAX_STEPS);
            let ds = (span.y - t0) / f32(count);
            for (var i = 0u; i < count; i = i + 1u) {
                let p = u.cam_origin + dir * (t0 + (f32(i) + 0.5) * ds);
                let sigma = sample_sigma(p);
                if (sigma <= 0.0) {
                    continue;
                }
                var g = mf.g_liquid;
                if (pp.ice_nodes > 0u) {
                    g = mix(mf.g_liquid, mf.g_ice,
                            clamp(ice_fraction_at(p), 0.0, 1.0));
                }
                let scaled = 1.0 - mf.albedo * g;
                let stopped = 1.0 - exp(-scaled * sigma * ds);
                let c = (p - u.bmin) / box * mf.light_scale + mf.light_offset;
                let light = textureSampleLevel(
                    mf_light, mf_samp, vec3<f32>(c.z, c.y, c.x), 0.0).rg;
                let source = mf.albedo * (1.0 - g) / scaled * MF_EVEN
                           * (mf.sun_rgb * light.r + mf.sky_rgb * light.g);
                radiance = radiance + trans * stopped * source;
                trans = trans * (1.0 - stopped);
                if (trans < 1e-4) {
                    break;
                }
            }
        }
        // Behind the cloud: the sky, or below the horizon a black sea.
        if (dir.z >= 0.0) {
            radiance = radiance + trans * pt_sky_radiance(dir);
        }
        sum = sum + radiance;
        through = through + trans;
    }
    let n = f32(MF_SUB * MF_SUB);
    mf_out[pixel] = vec4<f32>(sum / n, through / n);
}
