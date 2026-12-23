// The sea's waves.
//
// The wave field: a wind sea at 5 m/s over a faint swell, still, as slopes
// (tools/ocean_waves.py). One periodic tile at binding 3 holds two layers of
// it: the waves under 9 m in its red and green, 1024^2 texels of 0.1 m (102.4
// m), and the longer ones in its blue and alpha, the same texels read
// SEA_LONG_RATIO times as wide (1638.4 m, the period the hosts fold
// u.surface_offset at). Each has box-filtered mips. A pixel reads the mips its
// footprint covers, one filtered read a layer. What they averaged away is
// handed back as slope variance, to the facets (transport.wgsl's sea).
//
// The short waves are steeper on the long waves' forward faces and flatter
// behind them, as the wind's ripples are on a swell: their slope variance goes
// as 1 + SEA_MODULATION times the long waves' slope along the wind. Its mean is
// 1, so the sea's variance is what it was; and as the long waves do not repeat
// with the short tile, neither does what is seen of the short ones.
const SEA_LONG_RATIO: f32 = 16.0;
const SEA_LONG_LEVELS: f32 = 4.0;                 // log2(SEA_LONG_RATIO)
const SEA_WIND: vec2<f32> = vec2<f32>(0.848048, 0.529919);
const SEA_MODULATION: f32 = 5.0;

// The slope variance each mip level has removed from a layer, x the short
// waves' and y the long ones': none at level 0, and by the top level all of
// it. The tables belong to the tile and change with it. They are a switch and
// not a const array because a module-scope array indexed at run time costs the
// program a private variable.
fn sea_variance_at(k: i32) -> vec2<f32> {
    switch k {
        case 0: { return vec2<f32>(0.000000, 0.000000); }
        case 1: { return vec2<f32>(0.002359, 0.000342); }
        case 2: { return vec2<f32>(0.005122, 0.001254); }
        case 3: { return vec2<f32>(0.007812, 0.002187); }
        case 4: { return vec2<f32>(0.010336, 0.002406); }
        case 5: { return vec2<f32>(0.012267, 0.002440); }
        case 6: { return vec2<f32>(0.013255, 0.002455); }
        case 7: { return vec2<f32>(0.013329, 0.002457); }
        case 8: { return vec2<f32>(0.013342, 0.002457); }
        case 9: { return vec2<f32>(0.013344, 0.002457); }
        default: { return vec2<f32>(0.013344, 0.002457); }
    }
}

// The tables at a fractional mip level of the short waves, and the long waves'
// SEA_LONG_LEVELS below it.
fn sea_variance_removed(lod: f32) -> vec2<f32> {
    let at = clamp(vec2<f32>(lod, lod - SEA_LONG_LEVELS), vec2<f32>(0.0),
                   vec2<f32>(10.0));
    let lo = min(floor(at), vec2<f32>(9.0));
    let short = mix(sea_variance_at(i32(lo.x)).x,
                    sea_variance_at(i32(lo.x) + 1).x, at.x - lo.x);
    let long = mix(sea_variance_at(i32(lo.y)).y,
                   sea_variance_at(i32(lo.y) + 1).y, at.y - lo.y);
    return vec2<f32>(short, long);
}

// The waves over a footprint of 2^lod short texels at `world_xy`: their mean
// slope, the slope variance the footprint averaged away, and what the variance
// of every slope too short for the tile is multiplied by there.
struct SeaWaves {
    slope: vec2<f32>,
    variance: f32,
    gain: f32,
};

fn sea_waves(world_xy: vec2<f32>, lod: f32) -> SeaWaves {
    // The half texel puts texel i's centre at i cells, at every level.
    let half_texel = 0.5 / vec2<f32>(textureDimensions(ocean_normals, 0));
    let q = (world_xy - u.surface_offset) / u.tile_extent;
    let short = textureSampleLevel(ocean_normals, ocean_samp, q + half_texel,
                                   lod).rg;
    let long = textureSampleLevel(ocean_normals, ocean_samp,
                                  q / SEA_LONG_RATIO + half_texel,
                                  lod - SEA_LONG_LEVELS).ba;
    let gain = max(1.0 + SEA_MODULATION * dot(long, SEA_WIND), 0.1);
    let removed = sea_variance_removed(lod);
    return SeaWaves(long + sqrt(gain) * short, removed.y + gain * removed.x,
                    gain);
}
