// The night city is not in this module: what the march calls of it, with
// neutral bodies. Each is reached only under `if (CITY)`.
const NIGHT_MOON: vec3<f32> = vec3<f32>(0.0);

fn night_flux(each: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    return each;
}
fn night_air(t: f32) -> vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
