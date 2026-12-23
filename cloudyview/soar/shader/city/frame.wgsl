// The city's frame, and what is read of its tile from anywhere in it.

// World xy into the canonical city frame: the offset removed, then folded
// into the primary tile. Everything tile-periodic is invariant under the
// fold; the one pattern whose period does not divide the tile (skyway's
// 24-block route lattice — 1024 is not a multiple of 24) is pinned by it to
// one canonical alignment, so live flight and replay agree there too.
fn city_fold_xy(xy: vec2<f32>) -> vec2<f32> {
    let t = u.tile_extent;
    let q = (xy - u.surface_offset) / t;
    return t * (q - floor(q));
}

// The camera in the city frame — the ONE place a ray enters it. city_trace,
// the sky-dome glow probe and any component that needs the view origin all
// take it from here, so the frame cannot be entered two different ways.
fn city_camera_origin() -> vec3<f32> {
    return vec3<f32>(city_fold_xy(u.cam_origin.xy), u.cam_origin.z);
}

// The glow field: mean lit density over 2^lod blocks, read with the repeat
// sampler so the tile wraps. Never below mip 1: the tile's r is the raw
// density at mip 0 (heights) and the land-use-weighted glow from mip 1 up
// (tools/export_web_assets.py), so the clamp is here, not a convention. This
// is the one number the fog, the sky dome and the light on the clouds all
// share. `xy` is in the CITY FRAME (city_fold_xy), whose origin IS the tile's
// origin, so the uv is simply the coordinate over the extent: which
// district sits where is decided entirely by the offset the host wrote.
fn city_glow_sample(xy: vec2<f32>, lod: f32) -> f32 {
    let uv = xy / u.tile_extent;
    let l = clamp(lod, 1.0, u.tile_max_lod);
    return textureSampleLevel(ocean_normals, ocean_samp, uv, l).r;
}

fn city_rand4(s: vec2<u32>) -> vec4<f32> {
    let a = pcg2d(s);
    let b = pcg2d(a);
    return vec4<f32>(city_u01(a.x), city_u01(a.y),
                     city_u01(b.x), city_u01(b.y));
}
