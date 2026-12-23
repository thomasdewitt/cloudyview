// The veil: the city's steam, which can show against the sky and have cloud in
// front of it or behind, and so is no part of the surface's own picture.

// What the veil's pass writes and fs_over_clouds reads back at group 1 binding 2:
// premultiplied radiance and opacity as half floats, and the composite depth
// as a full f32 (it runs to tens of kilometres). The target is a uint format, so the bits are stored as
// packed. Opacity (1 - transmittance) is stored and not transmittance: a
// half float rounds any transmittance above ~0.99976 to exactly 1, which
// would cut a faint plume's fringe off at a hard edge, while 1 - T keeps
// its full relative precision near zero.
fn veil_pack(rgb: vec3<f32>, trans: f32, t: f32) -> vec4<u32> {
    return vec4<u32>(pack2x16float(rgb.xy),
                     pack2x16float(vec2<f32>(rgb.z, 1.0 - trans)),
                     bitcast<u32>(t), 0u);
}

// Whether the steam is left out of the veil and drawn after the
// accumulation by fs_steam_live (u.steam_live), where it keeps moving over a
// parked, converging picture. Otherwise the veil holds it.
fn city_steam_live() -> bool {
    return u.steam_live > 0.5;
}

// No veil: nothing scattered in, everything let through.
fn veil_none() -> vec4<u32> {
    return veil_pack(vec3<f32>(0.0), 1.0, 1e30);
}

struct Veil {
    rgb: vec3<f32>,
    trans: f32,
    t: f32,
}

fn veil_unpack(v: vec4<u32>) -> Veil {
    let rg = unpack2x16float(v.x);
    let bt = unpack2x16float(v.y);
    return Veil(vec3<f32>(rg, bt.x), 1.0 - bt.y, bitcast<f32>(v.z));
}
