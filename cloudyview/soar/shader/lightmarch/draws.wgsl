// witness's march: the random numbers of a picture's samples.
//
// What a sample draws, it draws evenly: number `index` of an axis is
//     place + index alpha   (mod 1),
// place the pixel's own and alpha the axis's, so a pixel's samples, over one
// frame's rays or over a flight's frames, lie on a lattice (Roberts 2018, "The
// unreasonable effectiveness of quasirandom sequences") and not where
// independent numbers fall. The mean of n of them comes closer to the
// integral by near 1/n where it is smooth, and any run of them is as even as
// any other, which is what a history of the last few frames needs. In whole
// words (mod 2^32), so that the millionth sample is placed as finely as the
// first.
//
// A sample keeps only what its numbers are made from, and makes them where it
// draws: they would lie by through the whole march (lightmarch/ray.wgsl's
// LmCarry says why that costs).
struct LmDraws {
    pixel: u32,
    // The sample's stream of independent numbers, and which of the pixel's
    // samples it is.
    stream: u32,
    index: u32,
};

// Independent numbers (transport.wgsl's stream), for what has no axis.
fn lm_draws_rng(draws: LmDraws) -> vec4<u32> {
    return mc_stream(draws.pixel, draws.stream, lm.seed);
}

// The pixel's place on each axis: the camera leg's steps and the way on's (x),
// the facets' two (y, z), which facet (w).
fn lm_draws_place(draws: LmDraws) -> vec4<u32> {
    return mc_stream(draws.pixel, LM_PLACE, lm.seed);
}

// The stream a pixel's places come from, apart from those of its frames.
const LM_PLACE: u32 = 0xffffffffu;

// The axes' alphas, over 2^-32: one number by the golden ratio, two and four
// by the generalised one of their dimension.
const LM_LATTICE_1: u32 = 2654435769u;
const LM_LATTICE_2: vec2<u32> = vec2<u32>(3242174889u, 2447445414u);
const LM_LATTICE_4: vec4<u32> = vec4<u32>(3679390609u, 3152041523u,
                                          2700274806u, 2313257605u);
const LM_LATTICE_PICK: u32 = 3518319155u;

fn lm_lattice(place: u32, index: u32, alpha: u32) -> f32 {
    // The top 24 bits, so that no number rounds to 1.
    return f32((place + index * alpha) >> 8u) * MC_INV_2P24;
}

const LM_LUMINANCE: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
