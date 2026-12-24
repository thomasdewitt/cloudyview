// The volume: the ray/box intersection, reading extinction from the field's
// one or two levels by hardware trilinear filtering, and reading the grid of the
// optical depth toward the sun.
//
// The density texture is r32float or filterable r16float. Either reads as
// texture_3d<f32>; half floats change only storage and bandwidth.

// How far a ray is followed over a tiled field (m): beyond the geometric
// horizon from any height a camera flies at.
const PERIODIC_MAX_RANGE_M: f32 = 4.0e5;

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
// the outer box with texels even in level index (the grid of places, the ice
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

// The optical depth toward the sun at p from a grid of places (light_tau):
// a texel is at its own fraction of the box, the first and last half a texel
// inside its faces. Laterally it wraps in a periodic domain, as sample_level
// does. There is no edge taper: the depth is not extinction, and ramping it to
// zero at the domain's edge would let sunlight into the boundary column.
//
// Do not ask light_tau its size here. This function used to multiply the
// fraction by textureDimensions(light_tau) and divide by it again, and an
// RTX 5080 (driver 620.73.04) then hung within seconds in some of the programs
// that read it (benchmarking/2026-12-21-overnight/quick-light.md, "What hung
// the card").
fn sample_sun_places(p: vec3<f32>) -> f32 {
    let q = wrap_to_domain(p);
    var at = (q - u.bmin) / (u.bmax - u.bmin);
    if (UNEVEN_LEVELS) {
        at.z = level_frac_z(q.z);
    }
    if (PERIODIC_DOMAIN) {
        return textureSampleLevel(light_tau, vol_wrap_samp, at.zyx, 0.0).r;
    }
    return textureSampleLevel(light_tau, vol_samp, at.zyx, 0.0).r;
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
// metre of height than sample_sun_places' would. The filter's four lines at
// a level are the ones round p, and its two levels are up and down the line
// p itself is on: a shadow is read along its own edge. Under a low sun the two
// are far apart on that line, and the depth between them is not even: read so,
// near cloud had a band for every level (congestus under a sun 6 degrees up,
// 96 m from level to level). A line that crosses more than a texel between p's
// levels is followed for one texel of that, and each level is read there
// (benchmarking/2026-12-23-low-sun/results.md). Tiled, the lines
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
    let g = level_coord_z(q.z);
    var z = (g.x + 0.5) / u.field_dims.z;
    let own = z * grid.levels - 0.5;
    let below = floor(own);
    var by_a_wall = false;
    if (!PERIODIC_DOMAIN) {
        // Where p's line comes in or goes out by a side of the box between
        // its two levels, it gathers its depth between the levels only as far
        // as the side: what is past it is clear.
        by_a_wall = any(min(side, wide - side) < vec2<f32>(grid.past - 1.0));
        if (by_a_wall) {
            let span = ray_box(q, safe_inv_dir(u.sun_dir)) * u.sun_dir.z;
            let enters = max(sun_line_level(q.z + min(span.x, 0.0)) * grid.levels - 0.5,
                             below);
            let leaves = min(sun_line_level(q.z + max(span.y, 0.0)) * grid.levels - 0.5,
                             below + 1.0);
            let part = clamp((own - enters) / max(leaves - enters, 1e-4), 0.0, 1.0);
            z = (below + part + 0.5) / grid.levels;
        }
    }
    // The height from one of the grid's levels to the next, at p.
    let gap = u.field_dims.z / (grid.levels * g.y);
    let crossed = max(abs(grid.shear.x), abs(grid.shear.y)) * gap;
    if (crossed > 1.0 && !by_a_wall
        && below >= 0.0 && below + 1.0 < grid.levels) {
        let up = (vec2<f32>(below, below + 1.0) - own) * gap
               * (1.0 - 1.0 / crossed);
        let low = at - grid.shear * up.x / grid.ring;
        let high = at - grid.shear * up.y / grid.ring;
        return mix(
            textureSampleLevel(light_tau, vol_wrap_samp, vec3<f32>(
                (below + 0.5) / grid.levels, low.y, low.x), 0.0).r,
            textureSampleLevel(light_tau, vol_wrap_samp, vec3<f32>(
                (below + 1.5) / grid.levels, high.y, high.x), 0.0).r,
            own - below);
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
    return sample_sun_places(p);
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

// A level's shortest voxel side a march's step is reckoned on: on uneven
// levels the horizontal one, since the levels' spacing changes with height.
fn level_side(voxel: vec3<f32>) -> f32 {
    if (UNEVEN_LEVELS) {
        return min(voxel.x, voxel.y);
    }
    return min(min(voxel.x, voxel.y), voxel.z);
}

// How long a march's step is at p, over its step in the outer level's own
// voxels (level_side): shorter where the levels are closer together than a
// voxel is wide, so that each height is marched about as finely as an even
// grid of the local spacing would be, and in the nest by its voxels.
//
// The spacing is taken continuous in height, not the thickness of the layer
// p is in. A march whose step jumped at every level would not be the
// shifted grid its jitter assumes: a ray climbing from a thin layer into a
// thicker one samples the bottom of the thicker one only, with steps of its
// thickness, and an image accumulated over many frames converges on that
// layering rather than on the cloud. Along a vertical ray through
// TWP-ICE's levels at the default step factor, the expected weight given
// to each height ran from 0.4 to 2.0 of its due with steps per layer, and
// stays within 2 percent with steps continuous in height.
fn level_step_share(p: vec3<f32>) -> f32 {
    if (!NESTED && !UNEVEN_LEVELS) {
        return 1.0;
    }
    let q = wrap_to_domain(p);
    let outer = level_side((u.bmax - u.bmin) / u.field_dims);
    if (NESTED && in_nest_box(q)) {
        var side = level_side((u.nest_bmax - u.nest_bmin)
                              / level_data_dims(nest_vol));
        if (UNEVEN_LEVELS) {
            side = min(side, table_spacing(nest_level_z,
                                           textureDimensions(nest_vol, 0).x,
                                           nest_coord_z(q.z).x));
        }
        return side / outer;
    }
    if (UNEVEN_LEVELS) {
        return min(1.0, table_spacing(level_z, u32(u.field_dims.z),
                                      level_coord_z(q.z).x) / outer);
    }
    return 1.0;
}
