// The sea's waves.
//
// The wave field: a static FIF (fractionally integrated flux) tile, 1024^2
// texels of 0.1 m (102.4 m, repeated), stored as unit normals with
// box-filtered mips at binding 3. A pixel reads the mip its footprint
// covers. What that mip averaged away is handed back as slope variance, to
// the facets (transport.wgsl's sea).

// The slope variance each mip level has removed from the tile's normals:
// none at level 0, and by the top level the tile's whole variance (an RMS
// slope of 0.098). The table belongs to the tile and changes with it. It is
// a switch and not a const array because a module-scope array indexed at run
// time costs the program a private variable.
fn fif_slope_variance(k: i32) -> f32 {
    switch k {
        case 0: { return 0.000000; }
        case 1: { return 0.000523; }
        case 2: { return 0.001609; }
        case 3: { return 0.003032; }
        case 4: { return 0.004580; }
        case 5: { return 0.006378; }
        case 6: { return 0.008571; }
        case 7: { return 0.009524; }
        case 8: { return 0.009662; }
        case 9: { return 0.009699; }
        default: { return 0.009703; }
    }
}

// The table, linearly interpolated at a fractional mip level.
fn fif_slope_variance_removed(lod: f32) -> f32 {
    let l0 = clamp(floor(lod), 0.0, 10.0);
    let l1 = min(l0 + 1.0, 10.0);
    let f = clamp(lod - l0, 0.0, 1.0);
    return mix(fif_slope_variance(i32(l0)), fif_slope_variance(i32(l1)), f);
}

// The tile's normal at one mip level. The tile is read at
// (world - surface offset) / extent; the half-texel shift puts texel i's
// centre at i cells.
fn ocean_normal_mip_sample(world_xy: vec2<f32>, level: f32) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(ocean_normals, i32(level)));
    let coord = (world_xy - u.surface_offset) / u.tile_extent
        + 0.5 / dims;
    return textureSampleLevel(ocean_normals, ocean_samp, coord, level).rgb;
}

// The footprint's mean normal at a fractional mip: the two levels blended.
fn ocean_wave_normal_mipped(world_xy: vec2<f32>, lod: f32) -> vec3<f32> {
    let level0 = floor(lod);
    let level1 = min(level0 + 1.0, u.tile_max_lod);
    let f = lod - level0;
    var n = ocean_normal_mip_sample(world_xy, level0);
    if (level1 > level0 && f > 0.0) {
        n = mix(n, ocean_normal_mip_sample(world_xy, level1), f);
    }
    // @domain: every texel of every mip has z >= 0.923 (the tile's bytes), and filtering and the mip mix are convex
    return normalize(n);
}

// Added to the mip level a pixel's footprint selects.
const OCEAN_MIP_BIAS: f32 = -0.5;
