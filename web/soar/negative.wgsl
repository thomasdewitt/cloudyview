// A picture from the light a render left (negative.js), at any settings of the
// camera. Compiled after tonemap.wgsl, which reads its curve from `u`: here
// one that is set to either of two.

struct Curve {
    exposure: f32,
    gamma: f32,
    white_point: f32,
    contrast: f32,
};

struct Developing {
    // The curve the light is held through, and the picture's.
    held: Curve,
    wanted: Curve,
    // 1.0 where what is held is the light itself, through no curve.
    linear: f32,
};

@group(0) @binding(0) var<uniform> developing: Developing;
@group(0) @binding(1) var held: texture_2d<f32>;

var<private> u: Curve;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_take(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(held, vec2<i32>(at.xy), 0).rgb, 1.0);
}

@fragment
fn fs_develop(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    var light = textureLoad(held, vec2<i32>(at.xy), 0).rgb;
    if (developing.linear < 0.5) {
        u = developing.held;
        light = tone_unmap(light, u.exposure, u.gamma);
    }
    u = developing.wanted;
    let shown = tone_map(light, u.exposure, u.gamma);
    return vec4<f32>(dither_present(shown, floor(at.xy)), 1.0);
}
