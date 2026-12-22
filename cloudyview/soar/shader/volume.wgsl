// The volume: the ray/box intersection, reading extinction from the field's
// one or two levels by hardware trilinear filtering, reading the baked sun
// optical depth, and the density gradient that the cloud shading uses as a
// surface normal.
//
// The density texture is r32float or filterable r16float. Either reads as
// texture_3d<f32>; half floats change only storage and bandwidth.
//
// What sets the march's cost, for anyone changing it:
// - It is bound by texture latency and by the size of the compiled fragment
//   program, not by the number of fetches. fs_main compiles as one kernel,
//   so code added to it costs every pixel whether or not its branch runs,
//   and a change has to be timed on scenes it does not touch as well.
// - Cloud fields are mostly empty, but skipping the empty samples does not
//   pay: the per-step bookkeeping that finds out a sample is empty costs
//   more than the fetch it saves.
// - The sparseness is used at load instead, where the empty sky is cropped
//   off the field (web/soar/zcrop.js) and nothing is asked per sample.

// Slab-method intersection of a ray with the outer box. Returns
// (t_near, t_far); the ray misses when t_near > t_far.
fn ray_box(origin: vec3<f32>, inv_dir: vec3<f32>) -> vec2<f32> {
    let t0 = (u.bmin - origin) * inv_dir;
    let t1 = (u.bmax - origin) * inv_dir;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_near = max(max(tmin.x, tmin.y), tmin.z);
    let t_far = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(t_near, t_far);
}

// ray_box's inv_dir for a direction that may lie along an axis. 1 / 0 is an
// infinity, and WGSL leaves an expression that produces one indeterminate:
// an implementation may assume it never happens, so the slab test's result
// would depend on the compiler. A component of 1e30 does what the infinity
// was meant to: an origin inside that axis's slab is not constrained by it,
// and an origin outside it misses.
fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(select(1e30, 1.0 / d.x, abs(d.x) > 1e-9),
                     select(1e30, 1.0 / d.y, abs(d.y) > 1e-9),
                     select(1e30, 1.0 / d.z, abs(d.z) > 1e-9));
}

// One level's sample, with the march step sizes that level asks for.
struct LevelSample {
    sigma: f32,
    dt_view: f32,
    dt_light: f32,
    in_nest: bool,
}

// A level's grid size in field axis order (nx, ny, nz). The texture is
// stored transposed, (width = nz, height = ny, depth = nx), and holds the
// field alone, with no border texels.
fn level_data_dims(t: texture_3d<f32>) -> vec3<f32> {
    let tex_dims = vec3<f32>(textureDimensions(t, 0));
    return vec3<f32>(tex_dims.z, tex_dims.y, tex_dims.x);
}

// --- the heights of the levels ----------------------------------------------
//
// Level i of a field sits at its own height, and the field is linear in
// height between neighbouring levels; the box runs half a layer beyond the
// outermost levels (cloudyview/levels.py). The 3D textures hold the levels
// evenly in g, the data coordinate along z in which level i is at g = i.
// These turn a height into g and back. Under UNEVEN_LEVELS they read the
// level's height table (bindings 9 and 10), one texel each and exactly;
// otherwise g is the straight line through the box. x and y are always
// straight lines.

// g and dg/dz (levels per metre) at height z, from a level's height table,
// for its box from `bottom` to `top`: levels.py height_table's layout.
fn table_coord_z(tab: texture_2d<f32>, z: f32, bottom: f32,
                 top: f32) -> vec2<f32> {
    let size = textureDimensions(tab, 0);
    let bins = size.x * (size.y - 1u);
    let at = (z - bottom) / (top - bottom) * f32(bins);
    let k = u32(clamp(floor(at), 0.0, f32(bins - 1u)));
    let t = textureLoad(tab, vec2<u32>(k % size.x, k / size.x), 0);
    let slope = select(t.w, t.z, z < t.x);
    return vec2<f32>(t.y + (z - t.x) * slope, slope);
}

// g and dg/dz at height z in the outer level. 1 / dg/dz is the thickness
// of the layer there.
fn level_coord_z(z: f32) -> vec2<f32> {
    if (UNEVEN_LEVELS) {
        return table_coord_z(level_z, z, u.bmin.z, u.bmax.z);
    }
    let n = u.field_dims.z;
    return vec2<f32>((z - u.bmin.z) / (u.bmax.z - u.bmin.z) * n - 0.5,
                     n / (u.bmax.z - u.bmin.z));
}

// The same in the nest.
fn nest_coord_z(z: f32) -> vec2<f32> {
    if (UNEVEN_LEVELS) {
        return table_coord_z(nest_level_z, z, u.nest_bmin.z, u.nest_bmax.z);
    }
    let n = f32(textureDimensions(nest_vol, 0).x);
    return vec2<f32>(
        (z - u.nest_bmin.z) / (u.nest_bmax.z - u.nest_bmin.z) * n - 0.5,
        n / (u.nest_bmax.z - u.nest_bmin.z));
}

// The height of data coordinate g in the outer level: level_coord_z
// inverted, from the height table's last row.
fn level_height(g: f32) -> f32 {
    let n = u32(u.field_dims.z);
    if (UNEVEN_LEVELS) {
        let row = textureDimensions(level_z, 0).y - 1u;
        let i = u32(clamp(floor(g), 0.0, f32(n - 1u)));
        let t = textureLoad(level_z, vec2<u32>(i, row), 0);
        let f = g - f32(i);
        return t.x + f * select(t.y, t.z, f < 0.0);
    }
    return u.bmin.z + (g + 0.5) / f32(n) * (u.bmax.z - u.bmin.z);
}

// The outer box's fraction along z counted in levels: 0 at the bottom face,
// 1 at the top, each level's layer an equal share. A texture that covers
// the outer box with texels even in level index (the light cache, the ice
// fraction, the tracer's haze share) reads z at this times its depth.
fn level_frac_z(z: f32) -> f32 {
    let n = u.field_dims.z;
    return (level_coord_z(z).x + 0.5) / n;
}

// The height at fraction f of the outer box counted in levels:
// level_frac_z inverted.
fn level_frac_height(f: f32) -> f32 {
    let n = u.field_dims.z;
    return level_height(f * n - 0.5);
}

// Cells of `per` levels a side, as witness's bake and march tally light
// in (the path tracer's bricks are the same, pathtrace.wgsl pt_brick): on
// uneven levels each is as tall as its own levels. The cell holding height
// z in the outer level, unclamped.
fn level_cell_z(z: f32, per: u32) -> i32 {
    return i32(floor((level_coord_z(z).x + 0.5) / f32(per)));
}

// The height of the face below cell k of `per` levels: the edge between
// its first level's layer and the one before, beyond the box as far as the
// outermost spacing carries.
fn level_cell_face_z(k: i32, per: u32) -> f32 {
    return level_height(f32(k) * f32(per) - 0.5);
}

// Voxel size (m) of whichever level is active at the sample point p: along
// z, the thickness of the layer p is in.
fn level_voxel_size(p: vec3<f32>, in_nest: bool) -> vec3<f32> {
    if (NESTED && in_nest) {
        var nest_voxel = (u.nest_bmax - u.nest_bmin)
            / level_data_dims(nest_vol);
        if (UNEVEN_LEVELS) {
            nest_voxel.z = 1.0 / nest_coord_z(p.z).y;
        }
        return nest_voxel;
    }
    var voxel = (u.bmax - u.bmin) / u.field_dims;
    if (UNEVEN_LEVELS) {
        voxel.z = 1.0 / level_coord_z(p.z).y;
    }
    return voxel;
}

// Fold a world point into the outer tile. The whole scene, nest included, is
// one periodic tile, so this runs before any level test: every copy of the
// domain then carries a copy of the nest at the same place within it.
fn wrap_to_domain(p: vec3<f32>) -> vec3<f32> {
    if (!PERIODIC_DOMAIN) {
        return p;
    }
    let extent = u.bmax.xy - u.bmin.xy;
    let g = fract((p.xy - u.bmin.xy) / extent);
    return vec3<f32>(u.bmin.xy + g * extent, p.z);
}

// Whether an already-wrapped point lies in the nest's box.
fn in_nest_box(q: vec3<f32>) -> bool {
    if (!NESTED) {
        return false;
    }
    return all(q >= u.nest_bmin) && all(q <= u.nest_bmax);
}

// The window that fades a level to zero across the half cell outside its
// outermost cell centres.
//
// g is the data coordinate along one axis of N cells (cell centre i at
// g = i). Clamp-to-edge sampling returns the outermost value, v_0 for g < 0
// and v_{N-1} for g > N - 1. Times this window that is v_0 (g + 1) on
// [-1, 0] and v_{N-1} (N - g) on [N - 1, N]: a linear ramp from the
// outermost value down to zero, which is what trilinear filtering against a
// ring of zero texels would return. Trilinear filtering is separable, so the
// windows of the three axes multiply and the identity holds at edges and
// corners too.
//
// Computing the ramp rather than storing the ring keeps the texture at the
// field's own size. A ring would add two texels per axis, and a 2048-cell
// axis would then exceed the 3D texture size WebGPU guarantees (2048).
fn edge_taper(g: f32, n: f32) -> f32 {
    return clamp(min(g + 1.0, n - g), 0.0, 1.0);
}

// Extinction (m^-1) from one level, by hardware trilinear filtering.
//
// The box extends half a cell beyond the outermost cell centres, so cell
// centre i sits at box fraction (i + 0.5) / N. data_g = fraction * N - 0.5
// is the data coordinate (cell i at data_g = i), and the normalized texture
// coordinate (data_g + 0.5) / N is the box fraction itself. The swizzle is
// the texture's (width = nz, height = ny, depth = nx) transposition.
//
// `periodic_level` picks how the lateral edges behave. A doubly periodic
// outer level wraps: the repeat sampler takes the far face as the trilinear
// partner across the seam, corners included. Every nest, and a non-periodic
// outer level, tapers to zero at its own boundary (edge_taper), which is
// also how a nest blends into the coarse field around it. The vertical is
// never periodic and always tapers.
//
// Under UNEVEN_LEVELS the z data coordinate comes from the level's height
// table `zt` (table_coord_z) and is no longer the box fraction; the taper
// is the same in it.
fn sample_level(t: texture_3d<f32>, zt: texture_2d<f32>, q: vec3<f32>,
                bmin: vec3<f32>, bmax: vec3<f32>, periodic_level: bool) -> f32 {
    let tex_dims = vec3<f32>(textureDimensions(t, 0));
    let dims = vec3<f32>(tex_dims.z, tex_dims.y, tex_dims.x);
    var data_g = ((q - bmin) / (bmax - bmin)) * dims - 0.5;
    if (UNEVEN_LEVELS) {
        data_g.z = table_coord_z(zt, q.z, bmin.z, bmax.z).x;
    }
    let tex_coord = vec3<f32>(
        data_g.z + 0.5,
        data_g.y + 0.5,
        data_g.x + 0.5
    ) / tex_dims;
    let taper_z = edge_taper(data_g.z, dims.z);
    if (periodic_level) {
        return textureSampleLevel(t, vol_wrap_samp, tex_coord, 0.0).r * taper_z;
    }
    let taper = edge_taper(data_g.x, dims.x) * edge_taper(data_g.y, dims.y)
              * taper_z;
    return textureSampleLevel(t, vol_samp, tex_coord, 0.0).r * taper;
}

// The baked light cache at p: x = optical depth to the sun, y = optical
// depth of the cloud overhead (the sky probe's). Under LIGHT_CACHE one read
// of it stands in for light_march_tau and for the sky probe's march on cloud
// samples. The sun value is for the sun's central direction with no
// quadrature jitter, so it carries no solar-disc penumbra; trilinear
// filtering is its only softening.
//
// The read is at the point's fraction of the box, whose first and last texels
// are half a texel inside its faces (see fs_bake_light), with sample_level's
// lateral wrap in a periodic domain. There is no edge taper: tau is not
// extinction, and ramping it to zero at the domain edge would let sunlight into
// the boundary column. Clamp-to-edge is right on the vertical: above the top
// slice tau is ~0, and below the bottom slice the nearest baked value is the
// best available.
//
// Do not ask light_tau its size here. This function used to multiply the
// fraction by textureDimensions(light_tau) and divide by it again, and an
// RTX 5080 (driver 620.73.04) then hung within seconds in some of the programs
// that read it (benchmarking/2026-12-21-overnight/quick-light.md, "What hung
// the card").
fn sample_light_cache(p: vec3<f32>) -> vec2<f32> {
    let q = wrap_to_domain(p);
    var at = (q - u.bmin) / (u.bmax - u.bmin);
    if (UNEVEN_LEVELS) {
        at.z = level_frac_z(q.z);
    }
    if (PERIODIC_DOMAIN) {
        return textureSampleLevel(light_tau, vol_wrap_samp, at.zyx, 0.0).rg;
    }
    return textureSampleLevel(light_tau, vol_samp, at.zyx, 0.0).rg;
}

// How a grid of lines to the sun lies (sample_sun_lines): the texels a line
// goes in x and y toward the sun per metre of height, the grid's texels in x and
// y, those of them past each side of a field that is not tiled, and its levels.
// The host hands the size over: to ask light_tau for it (textureDimensions) and
// sample it by the answer hangs an RTX 5080.
struct SunLines {
    shear: vec2<f32>,
    ring: vec2<f32>,
    past: f32,
    levels: f32,
};

// The optical depth toward the sun at p from a grid of lines to it
// (lightmarch/grids.wgsl, lm_tau_lines), bound as light_tau: a column of its
// texels along z is not over one place but on one straight line to the sun, so
// a texel lies `shear` texels in x and y further against the sun's side per
// metre of height than sample_light_cache's would. The filter's four lines at
// a level are the ones round p, and its two levels are up and down the line
// p itself is on: a shadow is read along its own edge. Tiled, the lines
// repeat with the field. Otherwise the columns are a ring longer than the box
// is wide by `past` texels on each side, in which the line that has left the
// box on one side makes room for one that enters on the other: as many as a
// line crosses between two levels and one for the filter, so that a point by a
// wall finds both levels of its own line, the one past the wall too.
fn sample_sun_lines(p: vec3<f32>, grid: SunLines) -> f32 {
    let q = wrap_to_domain(p);
    let wide = grid.ring - 2.0 * grid.past;
    // From the low corner, in texels; and the same along the lines.
    let side = (q.xy - u.bmin.xy) / (u.bmax.xy - u.bmin.xy) * wide;
    let at = (side + grid.past - grid.shear * (q.z - u.bmin.z)) / grid.ring;
    var z = sun_line_level(q.z);
    if (!PERIODIC_DOMAIN) {
        // Where p's line comes in or goes out by a side of the box between
        // its two levels, it gathers its depth between the levels only as far
        // as the side: what is past it is clear.
        if (any(min(side, wide - side) < vec2<f32>(grid.past - 1.0))) {
            let span = ray_box(q, safe_inv_dir(u.sun_dir)) * u.sun_dir.z;
            let own = z * grid.levels - 0.5;
            let below = floor(own);
            let enters = max(sun_line_level(q.z + min(span.x, 0.0)) * grid.levels - 0.5,
                             below);
            let leaves = min(sun_line_level(q.z + max(span.y, 0.0)) * grid.levels - 0.5,
                             below + 1.0);
            let part = clamp((own - enters) / max(leaves - enters, 1e-4), 0.0, 1.0);
            z = (below + part + 0.5) / grid.levels;
        }
    }
    return textureSampleLevel(light_tau, vol_wrap_samp,
                              vec3<f32>(z, at.y, at.x), 0.0).r;
}

// The share of the grid's levels that lies below height z in the box.
fn sun_line_level(z: f32) -> f32 {
    if (UNEVEN_LEVELS) {
        return level_frac_z(z);
    }
    return (z - u.bmin.z) / (u.bmax.z - u.bmin.z);
}

// The optical depth toward the sun at p from the grid of it (light_tau) as the
// host had it filled: by lines to the sun, or with no levels of those by places.
fn sample_sun_grid(p: vec3<f32>, grid: SunLines) -> f32 {
    if (grid.levels > 0.0) {
        return sample_sun_lines(p, grid);
    }
    return sample_light_cache(p).r;
}

// Extinction (m^-1) from the outer level stored as bricks (FIELD_BRICKS;
// fieldbricks.wgsl says how): what sample_level returns from the one texture
// of every voxel, read from the bricks that hold cloud.
//
// The data coordinate is sample_level's. It is wrapped along a tiled axis
// and held to the outermost voxel centres along the others, which is what
// the repeat and clamp samplers do; the read is then made inside the brick
// of its lower corner. The taper is sample_level's.
//
// Not bit for bit sample_level's value: the filter's weights are rounded
// from a coordinate in the atlas, not in the field. On three fields the
// pictures agreed to 4 parts in a million of their mean
// (benchmarking/2026-12-17-field-bricks).
fn sample_field_bricks(q: vec3<f32>) -> f32 {
    let dims = u.field_dims;
    var g = ((q - u.bmin) / (u.bmax - u.bmin)) * dims - 0.5;
    if (UNEVEN_LEVELS) {
        g.z = table_coord_z(level_z, q.z, u.bmin.z, u.bmax.z).x;
    }
    var taper = edge_taper(g.z, dims.z);
    if (PERIODIC_DOMAIN) {
        g.x = g.x - floor(g.x / dims.x) * dims.x;
        g.y = g.y - floor(g.y / dims.y) * dims.y;
        // The subtraction can round up to the period itself.
        if (g.x >= dims.x) { g.x = 0.0; }
        if (g.y >= dims.y) { g.y = 0.0; }
    } else {
        taper = taper * edge_taper(g.x, dims.x) * edge_taper(g.y, dims.y);
        g.x = clamp(g.x, 0.0, dims.x - 1.0);
        g.y = clamp(g.y, 0.0, dims.y - 1.0);
    }
    g.z = clamp(g.z, 0.0, dims.z - 1.0);
    return field_bricks_at(g) * taper;
}

// Extinction from a chosen level at an already-wrapped point.
fn sample_sigma_pinned(q: vec3<f32>, in_nest: bool) -> f32 {
    if (NESTED && in_nest) {
        return sample_level(nest_vol, nest_level_z, q, u.nest_bmin,
                            u.nest_bmax, false);
    }
    if (FIELD_BRICKS) {
        return sample_field_bricks(q);
    }
    return sample_level(vol, level_z, q, u.bmin, u.bmax, PERIODIC_DOMAIN);
}

// Extinction at a world point: the finest level that covers it.
fn sample_sigma(p: vec3<f32>) -> f32 {
    let q = wrap_to_domain(p);
    return sample_sigma_pinned(q, in_nest_box(q));
}

// The spacing of the levels in height table `tab` (n levels) at data
// coordinate g, continuous: each level's mean distance to its neighbours,
// from the table's last row, linear in g between levels and held beyond the
// outermost.
fn table_spacing(tab: texture_2d<f32>, n: u32, g: f32) -> f32 {
    let row = textureDimensions(tab, 0).y - 1u;
    let x = clamp(g, 0.0, f32(n - 1u));
    let i = u32(floor(x));
    let a = textureLoad(tab, vec2<u32>(i, row), 0);
    let b = textureLoad(tab, vec2<u32>(min(i + 1u, n - 1u), row), 0);
    return 0.5 * mix(a.y + a.z, b.y + b.z, x - f32(i));
}

// The march steps of the level at q, a point already folded into the domain:
// xy = (view, light). The hosts size the steps by the level's smallest
// voxel. Under UNEVEN_LEVELS that is the horizontal voxel, and the steps
// shorten where the levels are closer together than it, so each height is
// marched about as finely as an even grid of the local spacing would be.
//
// The spacing is taken continuous in height, not the thickness of the layer
// q is in. A march whose step jumped at every level would not be the
// shifted grid its jitter assumes: a ray climbing from a thin layer into a
// thicker one samples the bottom of the thicker one only, with steps of its
// thickness, and an image accumulated over many frames converges on that
// layering rather than on the cloud. Along a vertical ray through
// TWP-ICE's levels at the default step factor, the expected weight given
// to each height ran from 0.4 to 2.0 of its due with steps per layer, and
// stays within 2 percent with steps continuous in height.
fn level_steps(q: vec3<f32>, nested_here: bool) -> vec2<f32> {
    var steps = vec2<f32>(u.dt_view, u.dt_light);
    if (NESTED && nested_here) {
        steps = vec2<f32>(u.nest_dt_view, u.nest_dt_light);
    }
    if (UNEVEN_LEVELS) {
        var spacing: f32;
        var across: f32;
        if (NESTED && nested_here) {
            spacing = table_spacing(nest_level_z,
                                    textureDimensions(nest_vol, 0).x,
                                    nest_coord_z(q.z).x);
            let voxel = (u.nest_bmax - u.nest_bmin)
                / level_data_dims(nest_vol);
            across = min(voxel.x, voxel.y);
        } else {
            spacing = table_spacing(level_z, u32(u.field_dims.z),
                                    level_coord_z(q.z).x);
            let voxel = (u.bmax - u.bmin) / u.field_dims;
            across = min(voxel.x, voxel.y);
        }
        steps = steps * min(1.0, spacing / across);
    }
    return steps;
}

// level_steps at a world point, without reading sigma: for a march that
// sizes its jitter by the step it starts with.
fn level_steps_at(p: vec3<f32>) -> vec2<f32> {
    let q = wrap_to_domain(p);
    return level_steps(q, in_nest_box(q));
}

// sample_sigma, with the active level's step sizes.
fn sample_level_at(p: vec3<f32>) -> LevelSample {
    let q = wrap_to_domain(p);
    let nested_here = in_nest_box(q);
    var s: LevelSample;
    s.in_nest = nested_here;
    s.sigma = sample_sigma_pinned(q, nested_here);
    let steps = level_steps(q, nested_here);
    s.dt_view = steps.x;
    s.dt_light = steps.y;
    return s;
}

// One tap of a gradient stencil. `pin` keeps the tap on the level `pin_nest`
// names instead of choosing the level at the tap. The one-voxel fine stencil
// pins: crossing into the coarse field mid-stencil would difference the
// change of resolution rather than the cloud. The coarse stencil does not:
// its radius routinely leaves the nest, and there the parent field is a
// better reading than the nest's taper to zero.
fn sigma_tap(p: vec3<f32>, pin: bool, pin_nest: bool) -> f32 {
    if (NESTED && pin) {
        return sample_sigma_pinned(wrap_to_domain(p), pin_nest);
    }
    return sample_sigma(p);
}

// Central-difference gradient of sigma (m^-2), half-width h (m) per axis.
fn sigma_gradient_at_radius(p: vec3<f32>, h: vec3<f32>,
                            pin: bool, pin_nest: bool) -> vec3<f32> {
    let sxp = sigma_tap(p + vec3<f32>(h.x, 0.0, 0.0), pin, pin_nest);
    let sxm = sigma_tap(p - vec3<f32>(h.x, 0.0, 0.0), pin, pin_nest);
    let syp = sigma_tap(p + vec3<f32>(0.0, h.y, 0.0), pin, pin_nest);
    let sym = sigma_tap(p - vec3<f32>(0.0, h.y, 0.0), pin, pin_nest);
    let szp = sigma_tap(p + vec3<f32>(0.0, 0.0, h.z), pin, pin_nest);
    let szm = sigma_tap(p - vec3<f32>(0.0, 0.0, h.z), pin, pin_nest);
    return vec3<f32>(
        (sxp - sxm) / (2.0 * h.x),
        (syp - sym) / (2.0 * h.y),
        (szp - szm) / (2.0 * h.z)
    );
}

// One component of the coarse gradient, borrowed from the fine gradient
// where the two stencils have the same radius on that axis. The coarse
// radius is floored at the fine one, so for a near sample (under the cone
// stencil, one closer than a voxel / tan(theta)) the coarse pair of taps is
// the fine pair: the same two points, differenced over the same radius.
// Borrowing saves two texture reads per axis.
//
// The fine taps are pinned to the sample's level and the coarse ones are
// not, so under NESTED the fine component stands in only if neither tap
// lands across the nest boundary.
fn coarse_gradient_component(p: vec3<f32>, offset: vec3<f32>, h: f32,
                             same_radius: bool, fine_component: f32,
                             in_nest: bool) -> f32 {
    var borrow = same_radius;
    if (NESTED && borrow) {
        borrow = in_nest_box(wrap_to_domain(p + offset)) == in_nest
              && in_nest_box(wrap_to_domain(p - offset)) == in_nest;
    }
    if (borrow) {
        return fine_component;
    }
    let sp = sigma_tap(p + offset, false, in_nest);
    let sm = sigma_tap(p - offset, false, in_nest);
    return (sp - sm) / (2.0 * h);
}

// The density gradient at a cloud sample, which the shading uses as the
// local surface normal (outward normal = -grad / |grad|). Returns
// xyz = the gradient and w = a confidence, |grad| h / sigma: the relative
// change of sigma across the stencil radius h, near 0 in a uniform interior
// and of order 1 at an edge.
//
// Two stencils are blended. The fine one, of radius
// GRADIENT_SHADING_RADIUS_VOXELS, resolves the voxel-scale skin. The coarse
// one gives the shape of the billow. The two unit normals are summed with
// weights (1 - w) and w, w = GRADIENT_SHADING_COARSE_WEIGHT, each times a
// smoothstep of its own confidence, so xyz is a direction and not a
// gradient in m^-2. The callers use only its direction.
//
// Without FINE_GRADIENT only the coarse stencil is taken: six reads for up
// to twelve, and a normal with the billow's shape and not the skin's
// voxel-scale texture. That is the cheapest tier's, whose pixels are too
// coarse to show that texture.
fn sigma_gradient(p: vec3<f32>, sigma: f32, sample_distance_m: f32,
                  in_nest: bool) -> vec4<f32> {
    if (!FINE_GRADIENT) {
        let only_h = max(vec3<f32>(sample_distance_m * CONE_STENCIL_TAN),
                         level_voxel_size(p, in_nest)
                             * GRADIENT_SHADING_RADIUS_VOXELS);
        let only_grad = sigma_gradient_at_radius(p, only_h, false, in_nest);
        let only_len = length(only_grad);
        let only_conf = (
            only_len * min(min(only_h.x, only_h.y), only_h.z)
        ) / (sigma + 1e-4);
        var n = vec3<f32>(0.0);
        if (only_len > 1e-12) {
            n = smoothstep(GRADIENT_SHADING_CONF_START,
                           GRADIENT_SHADING_CONF_FULL, only_conf)
                * only_grad / only_len;
        }
        return vec4<f32>(n, only_conf);
    }
    let voxel = level_voxel_size(p, in_nest);
    let fine_h = voxel * GRADIENT_SHADING_RADIUS_VOXELS;
    let fine_grad = sigma_gradient_at_radius(p, fine_h, true, in_nest);
    let fine_len = length(fine_grad);
    let fine_conf = (
        fine_len * min(min(fine_h.x, fine_h.y), fine_h.z)
    ) / (sigma + 1e-4);

    // The coarse radius is sample_distance_m * tan(theta): a fixed angle, so
    // the normal is taken at the scale the pixel sees, and near samples
    // converge on the fine stencil.
    var coarse_h = max(vec3<f32>(sample_distance_m * CONE_STENCIL_TAN),
                       voxel * GRADIENT_SHADING_RADIUS_VOXELS);
    coarse_h = max(coarse_h, fine_h);
    var coarse_grad: vec3<f32>;
    if (any(coarse_h == fine_h)) {
        coarse_grad = vec3<f32>(
            coarse_gradient_component(p, vec3<f32>(coarse_h.x, 0.0, 0.0),
                                      coarse_h.x, coarse_h.x == fine_h.x,
                                      fine_grad.x, in_nest),
            coarse_gradient_component(p, vec3<f32>(0.0, coarse_h.y, 0.0),
                                      coarse_h.y, coarse_h.y == fine_h.y,
                                      fine_grad.y, in_nest),
            coarse_gradient_component(p, vec3<f32>(0.0, 0.0, coarse_h.z),
                                      coarse_h.z, coarse_h.z == fine_h.z,
                                      fine_grad.z, in_nest)
        );
    } else {
        coarse_grad = sigma_gradient_at_radius(p, coarse_h, false, in_nest);
    }
    let coarse_len = length(coarse_grad);
    let coarse_conf = (
        coarse_len * min(min(coarse_h.x, coarse_h.y), coarse_h.z)
    ) / (sigma + 1e-4);

    let fine_gate = smoothstep(
        GRADIENT_SHADING_CONF_START, GRADIENT_SHADING_CONF_FULL, fine_conf
    );
    let coarse_gate = smoothstep(
        GRADIENT_SHADING_CONF_START, GRADIENT_SHADING_CONF_FULL, coarse_conf
    );
    let fine_w = (1.0 - GRADIENT_SHADING_COARSE_WEIGHT) * fine_gate;
    let coarse_w = GRADIENT_SHADING_COARSE_WEIGHT * coarse_gate;

    var blended = vec3<f32>(0.0);
    if (fine_len > 1e-12) {
        blended = blended + fine_w * fine_grad / fine_len;
    }
    if (coarse_len > 1e-12) {
        blended = blended + coarse_w * coarse_grad / coarse_len;
    }
    return vec4<f32>(blended, max(fine_conf, coarse_conf));
}
