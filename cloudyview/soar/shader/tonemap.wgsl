// The camera: linear radiance to display values, and the inverse.
//
// First each channel of the light is held at what the camera can hold,
// SATURATION. Then, with e = exposure * light, w the white point
// (u.white_point) and
// y = luminance(e), the curve is extended Reinhard,
//
//     per channel:        m = e (1 + e / w^2) / (1 + e)
//     chroma preserving:  m = e (1 + y / w^2) / (1 + y)
//
// mixed by k = TONE_MAP_SHOULDER * smoothstep(1, 3, y), then
//
//     display = 0.5 + c (clamp(m, 0, 1)^(1 / gamma) - 0.5),
//
// clamped to [0, 1] again,
//
// c the contrast (u.contrast; 1.0 is the identity). The white point
// is the exposed radiance that displays as 1.0: plain Reinhard e / (1 + e)
// only reaches 1 at infinity, which holds sunlit cloud faces under a grey
// ceiling. For e << w^2 the curve is plain Reinhard.
//
// The gamma (u.gamma) is the only display encoding there is. The
// output target must be a plain unorm format, never an sRGB one, or the
// encoding would be applied twice.

// The most light a channel holds, in units of a sunlit white wall's. The
// sun's disc is some 46000 of them, and more in a few dozen pixels than in all
// the rest of a picture, so what goes by a picture's brightest pixels (the
// automatic exposure) would go by the disc alone. The cloud, the sky and the
// sea stay under it, all but the glow within about a degree of the sun, and at
// every setting of the camera it shows as white or nearly
// (tests/renderer/test_tone_unmap.py).
const SATURATION: f32 = 30.0;

// How far bright regions (y > 1) move from the per-channel curve toward the
// chroma-preserving one. Per-channel compression desaturates highlights
// toward grey; the other keeps the beam's colour in them. Sky and shadow
// (y < 1) take the per-channel curve alone.
const TONE_MAP_SHOULDER: f32 = 0.35;

// The white point that says a picture is not for the screen yet: the browser
// holds a still's light through the curve at it, for the picture to be made
// from later, at settings of its own (web/soar/negative.js). Nothing is clamped
// at 1 then. A saturated colour in the shoulder passes 1 well below the white
// point, and would come back paler at a lower exposure.
const HELD_WHITE_POINT: f32 = 100.0;

fn tone_map_most() -> vec3<f32> {
    return vec3<f32>(select(1.0, 1e4, u.white_point >= HELD_WHITE_POINT));
}

fn tone_map(hdr: vec3<f32>, exposure: f32, gamma: f32) -> vec3<f32> {
    let exposed = min(hdr, vec3<f32>(SATURATION)) * exposure;
    let wp = u.white_point;
    let w2 = wp * wp;
    let per_channel = exposed * (1.0 + exposed / w2) / (1.0 + exposed);
    let y = dot(exposed, vec3<f32>(0.2126, 0.7152, 0.0722));
    let chroma_preserving = exposed * (1.0 + y / w2) / (1.0 + y);
    let k = TONE_MAP_SHOULDER * smoothstep(1.0, 3.0, y);
    let mapped = mix(per_channel, chroma_preserving, k);
    let encoded = pow(clamp(mapped, vec3<f32>(0.0), tone_map_most()),
                      vec3<f32>(1.0 / gamma));
    let c = u.contrast;
    return clamp(vec3<f32>(0.5) + (encoded - vec3<f32>(0.5)) * c,
                 vec3<f32>(0.0), tone_map_most());
}

// tone_map inverted: the linear radiance a display value came from. The live
// steam (fs_steam_live) needs it to composite in linear light onto an image
// accumulated in display values.
//
// It is exact wherever tone_map is invertible. What tone_map's clamps
// discarded does not come back: a channel over SATURATION returns that, a channel whose curve reached 1 (at the
// white point, or below it for a saturated colour in the shoulder, where the
// chroma-preserving curve overshoots) returns the radiance at which it
// reached 1, and under contrast > 1 a value clipped to 0 or 1 returns the
// edge of the clip.
//
// Below the shoulder (y < 1) the curve is per channel and inverts in closed
// form. In the shoulder, y fixes the mix k and the chroma gain
// g = (1 + y / w^2) / (1 + y), and with them every channel, so the unknown
// is the one y that reproduces itself. It is found by bisection, because a
// fixed-point iteration on y can oscillate there.
fn tone_unmap(display: vec3<f32>, exposure: f32, gamma: f32) -> vec3<f32> {
    let c = u.contrast;
    let encoded = clamp((display - vec3<f32>(0.5)) / c + vec3<f32>(0.5),
                        vec3<f32>(0.0), tone_map_most());
    let m = pow(encoded, vec3<f32>(gamma));
    let w2 = u.white_point * u.white_point;
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let e0 = tone_unmap_channels(m, 0.0, 1.0, w2);
    if (dot(e0, lum) < 1.0) {
        return e0 / exposure;
    }
    // y lies in [1, y_hi]. With M the largest m, 1 at least, and k at most
    // TONE_MAP_SHOULDER, the per-channel part alone bounds e by the value at
    // which the plain curve reaches M / (1 - TONE_MAP_SHOULDER).
    let most = max(max(m.x, m.y), max(m.z, 1.0));
    var lo = 1.0;
    var hi = tone_unmap_channels(vec3<f32>(most / (1.0 - TONE_MAP_SHOULDER)),
                                 0.0, 1.0, w2).x;
    for (var i: i32 = 0; i < 24; i = i + 1) {
        let y = 0.5 * (lo + hi);
        let k = TONE_MAP_SHOULDER * smoothstep(1.0, 3.0, y);
        let e = tone_unmap_channels(m, k, (1.0 + y / w2) / (1.0 + y), w2);
        if (dot(e, lum) > y) {
            lo = y;
        } else {
            hi = y;
        }
    }
    let y = 0.5 * (lo + hi);
    let k = TONE_MAP_SHOULDER * smoothstep(1.0, 3.0, y);
    return tone_unmap_channels(m, k, (1.0 + y / w2) / (1.0 + y), w2)
        / exposure;
}

// Each channel's exposed e from (1 - k) e (1 + e/w2)/(1 + e) + k g e = m,
// with the shoulder's mix k and chroma gain g held fixed. Multiplying through
// by (1 + e) gives a e^2 + b e - m = 0 with a = (1 - k)/w2 + k g > 0 and
// b = (1 - k) + k g - m. The root e >= 0 is taken in the form that does not
// cancel for either sign of b; the textbook form loses a dark value to 0 in
// float32.
fn tone_unmap_channels(m: vec3<f32>, k: f32, g: f32, w2: f32) -> vec3<f32> {
    let a = (1.0 - k) / w2 + k * g;
    let b = vec3<f32>((1.0 - k) + k * g) - m;
    // @domain: a square plus 4 a m, with a > 0 and m >= 0
    let q = sqrt(b * b + 4.0 * a * m);
    return select((q - b) / (2.0 * a), 2.0 * m / (q + b), b > vec3<f32>(0.0));
}
