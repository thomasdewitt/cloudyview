// The city's blocks as the passes read them: a table of what stands on each
// block, a pyramid of how high it stands, and the walk of a ray over them.
//
// What a block carries is worked out from the tile (city_build in
// layout.wgsl: some fifteen hashes, the lot's owner and a dozen branches),
// and a ray meets a hundred blocks. So the host works the whole tile out
// once, when the scene opens (cs_city_table), and every pass reads the
// answer. The table is the city: horizontal places are kept to 1/128 m,
// which is the spacing of float32 at the tile's far edge, and heights as
// whole storeys, so nothing is approximated that the numbers did not
// already round.

@group(2) @binding(0) var<storage, read> city_table: array<vec4<u32>>;
@group(2) @binding(1) var<storage, read> city_tops: array<f32>;
@group(2) @binding(2) var<storage, read_write> city_table_out: array<vec4<u32>>;
@group(2) @binding(3) var<storage, read_write> city_tops_out: array<f32>;

// --- the table ----------------------------------------------------------------
//
// Four vec4<u32> a block, row by row of the tile:
//
//   0.x  the lot word's back, span and own (12 bits), the streets (8), the
//        land use (2), tiers - 1 (2), the archetype (3), mast?, frustum?,
//        the crown's kind (2)
//   0.y  the lot's density and rank, half floats
//   0.z  tops: tier 1's top | tier 2's foot       in storeys, or half metres
//   0.w        tier 2's top | tier 3's foot       under a warehouse
//   1.x        tier 3's top | the frustum's scale (unorm)
//   1.y  the mast's height, in 1/128 m | the crown's, in storeys
//   1.zw, 2.xy, 2.zw, 3.xy, 3.zw  the footprints of tier 1, tier 2, tier 3,
//        the crown and the mast: low corner, high corner, each x | y in
//        1/128 m from the lot's corner
//
// A frustum stands in tier 3's place, which it leaves free.
const CITY_BLOCK_GRID: f32 = 128.0;
const CITY_WAREHOUSE_STEP: f32 = 0.5;

fn city_blocks_n() -> i32 {
    return i32(textureDimensions(ocean_normals, 0).x);
}

fn city_pack_u16(a: f32, b: f32) -> u32 {
    let q = vec2<u32>(clamp(floor(vec2<f32>(a, b) + 0.5), vec2<f32>(0.0),
                            vec2<f32>(65535.0)));
    return q.x | (q.y << 16u);
}

fn city_unpack_u16(w: u32) -> vec2<f32> {
    return vec2<f32>(f32(w & 0xffffu), f32(w >> 16u));
}

fn city_pack_place(p: vec2<f32>, lot: vec2<f32>) -> u32 {
    let q = (p - lot) * CITY_BLOCK_GRID;
    return city_pack_u16(q.x, q.y);
}

fn city_unpack_place(w: u32, lot: vec2<f32>) -> vec2<f32> {
    return lot + city_unpack_u16(w) * (1.0 / CITY_BLOCK_GRID);
}

fn city_block_step(land_use: i32) -> f32 {
    return select(CITY_FLOOR_H, CITY_WAREHOUSE_STEP,
                  land_use == CITY_USE_INDUSTRIAL);
}

// The block as the table keeps it. `lot` is the tile's own lot word.
fn city_block_pack(c: CityCell, cr: CityCrown, lot: u32)
        -> array<vec4<u32>, 4> {
    let per = 1.0 / city_block_step(c.land_use);
    let third = c.has_frustum;
    let lo3 = select(c.b3min, c.fmin, third);
    let hi3 = select(c.b3max, c.fmax, third);
    let word = (lot & 0xfffu) | (c.streets << 12u)
        | (u32(c.land_use) << 20u) | (u32(c.tiers - 1) << 22u)
        | (u32(c.arch) << 24u) | (select(0u, 1u, c.has_mast) << 27u)
        | (select(0u, 1u, third) << 28u) | (u32(cr.kind) << 29u);
    let l = c.lot_min;
    // An unbuilt block, and a crown or mast that is not there, keep zeros.
    var crown = vec2<u32>(0u);
    if (cr.kind != 0) {
        crown = vec2<u32>(city_pack_place(cr.lo, l),
                          city_pack_place(cr.hi, l));
    }
    var mast = vec2<u32>(0u);
    if (c.has_mast) {
        mast = vec2<u32>(city_pack_place(c.mast_min.xy, l),
                         city_pack_place(c.mast_max.xy, l));
    }
    return array<vec4<u32>, 4>(
        vec4<u32>(word, pack2x16float(vec2<f32>(c.density, c.rank)),
                  city_pack_u16(c.b1max.z * per, c.b2min.z * per),
                  city_pack_u16(c.b2max.z * per, lo3.z * per)),
        vec4<u32>(city_pack_u16(hi3.z * per, c.fscale * 65535.0),
                  city_pack_u16((c.mast_max.z - c.mast_min.z)
                                    * CITY_BLOCK_GRID,
                                (cr.z1 - cr.z0) * per),
                  city_pack_place(c.b1min.xy, l),
                  city_pack_place(c.b1max.xy, l)),
        vec4<u32>(city_pack_place(c.b2min.xy, l),
                  city_pack_place(c.b2max.xy, l),
                  city_pack_place(lo3.xy, l), city_pack_place(hi3.xy, l)),
        vec4<u32>(crown, mast));
}

// Everything the march and the shader need to know about block ci: the
// table's row, and what can be had from it without a hash (city_style adds
// what takes one).
fn city_block(ci: vec2<i32>) -> CityCell {
    let n = city_blocks_n();
    let at = u32(((ci.y & (n - 1)) * n + (ci.x & (n - 1))) * 4);
    let r0 = city_table[at];
    let r1 = city_table[at + 1u];
    let r2 = city_table[at + 2u];
    let r3 = city_table[at + 3u];
    var c: CityCell;
    c.cell = ci;
    let cell = u.tile_cell;
    let w = r0.x;
    let back = vec2<i32>(i32(w & 3u), i32((w >> 2u) & 3u));
    let span = vec2<i32>(i32((w >> 4u) & 3u), i32((w >> 6u) & 3u))
               + vec2<i32>(1);
    let own = vec2<i32>(i32((w >> 8u) & 3u), i32((w >> 10u) & 3u));
    let base = ci - back;
    c.merged = span.x > 1 || span.y > 1;
    c.streets = (w >> 12u) & 0xffu;
    c.land_use = i32((w >> 20u) & 3u);
    c.built = c.land_use == CITY_USE_URBAN
           || c.land_use == CITY_USE_INDUSTRIAL;
    let wo = city_tile_cell(base + own);
    c.seed = pcg2d(vec2<u32>(bitcast<u32>(wo.x), bitcast<u32>(wo.y)));
    let dr = unpack2x16float(r0.y);
    c.density = dr.x;
    c.rank = dr.y;
    let plot = city_plot(base, span);
    c.lot_min = vec2<f32>(base) * cell;
    c.lot_max = vec2<f32>(base + span) * cell;
    c.plot_min = c.lot_min + plot.xy;
    c.plot_max = c.lot_max - plot.zw;

    c.tiers = i32((w >> 22u) & 3u) + 1;
    c.arch = i32((w >> 24u) & 7u);
    c.has_mast = ((w >> 27u) & 1u) != 0u;
    c.has_frustum = ((w >> 28u) & 1u) != 0u;
    c.crown_kind = i32((w >> 29u) & 3u);
    let l = c.lot_min;
    let step = city_block_step(c.land_use);
    let z1 = city_unpack_u16(r0.z) * step;   // tier 1's top, tier 2's foot
    let z2 = city_unpack_u16(r0.w) * step;   // tier 2's top, tier 3's foot
    let z3 = f32(r1.x & 0xffffu) * step;     // tier 3's top
    let lo3 = vec3<f32>(city_unpack_place(r2.z, l), z2.y);
    let hi3 = vec3<f32>(city_unpack_place(r2.w, l), z3);
    c.b1min = vec3<f32>(city_unpack_place(r1.z, l), CITY_GROUND_Z);
    c.b1max = vec3<f32>(city_unpack_place(r1.w, l), z1.x);
    c.b2min = vec3<f32>(city_unpack_place(r2.x, l), z1.y);
    c.b2max = vec3<f32>(city_unpack_place(r2.y, l), z2.x);
    c.b3min = lo3;
    c.b3max = hi3;
    c.fmin = lo3;
    c.fmax = hi3;
    c.fscale = f32(r1.x >> 16u) * (1.0 / 65535.0);
    c.height = max(max(z1.x, z2.x), z3);
    let up = city_unpack_u16(r1.y);
    c.mast_min = vec3<f32>(city_unpack_place(r3.z, l), c.height);
    c.mast_max = vec3<f32>(city_unpack_place(r3.w, l),
                           c.height + up.x * (1.0 / CITY_BLOCK_GRID));
    c.crown_lo = city_unpack_place(r3.x, l);
    c.crown_hi = city_unpack_place(r3.y, l);
    c.crown_z1 = c.height + select(up.y * CITY_FLOOR_H, CITY_CROWN_PAD_T,
                                   c.crown_kind == 2);
    c.top_z = max(max(c.height, c.mast_max.z),
                  select(0.0, c.crown_z1, c.crown_kind != 0));
    return c;
}

fn city_cell(ci: vec2<i32>) -> CityCell {
    var c = city_block(ci);
    city_style(&c);
    return c;
}

// --- making it ------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn cs_city_table(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(city_blocks_n());
    if (id.x >= n || id.y >= n) {
        return;
    }
    let ci = vec2<i32>(id.xy);
    let c = city_build(ci);
    let cr = city_crown_draw(c, ci);
    let row = city_block_pack(
        c, cr, city_word(textureLoad(ocean_normals, ci, 0).b));
    let at = id.y * n + id.x;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        city_table_out[4u * at + k] = row[k];
    }
    // How high it stands, a centimetre over for the rounding above.
    var top = 0.0;
    if (c.built) {
        top = max(c.height, select(0.0, c.mast_max.z, c.has_mast)) + 0.01;
        if (cr.kind != 0) {
            top = max(top, cr.z1 + 0.01);
        }
    }
    city_tops_out[at] = top;
}

// The pyramid over the tops: level 0 a value a block, and each level after
// it the highest of the four under it, all in one array, level after level.
// Where level L starts, of a tile of n blocks a side whose level is m = n >> L
// a side: 4/3 (n^2 - m^2), the levels before it.
fn city_tops_at(n: i32, m: i32) -> i32 {
    return (4 * (n * n - m * m)) / 3;
}

// One level, one workgroup an entry: the host dispatches m by m.
@compute @workgroup_size(1)
fn cs_city_tops(@builtin(global_invocation_id) id: vec3<u32>,
                @builtin(num_workgroups) size: vec3<u32>) {
    let n = city_blocks_n();
    let m = i32(size.x);
    let q = vec2<i32>(id.xy);
    let under = city_tops_at(n, 2 * m) + 2 * q.y * 2 * m + 2 * q.x;
    city_tops_out[city_tops_at(n, m) + q.y * m + q.x] =
        max(max(city_tops_out[under], city_tops_out[under + 1]),
            max(city_tops_out[under + 2 * m],
                city_tops_out[under + 2 * m + 1]));
}

// --- the walk ----------------------------------------------------------------------
//
// Every pass that follows a ray over the blocks does it here: from t_cur to
// t_end, block by block in order, and only the blocks whose top (and `pad`
// over it) the ray comes down to. The others are crossed at the coarsest
// level of the pyramid that the ray clears, so a view to the horizon takes
// a few tens of steps where a walk of single blocks took hundreds. Exact: a
// block is passed over only if all the ray's stretch above it is higher than
// anything that stands on it.
const CITY_WALK_LEVELS: i32 = 6;       // up to 64 blocks at a stride
const CITY_WALK_MAX: i32 = 512;

struct CityWalk {
    o: vec3<f32>,
    dir: vec3<f32>,
    inv3: vec3<f32>,
    ci: vec2<i32>,     // the block the walk is at
    level: i32,        // the level to look at it from; -1: just visited
    t_cur: f32,        // where the ray comes into it
    t_exit: f32,       // and leaves it, or t_end if that is sooner
    t_end: f32,
    t_last: f32,       // no block entered from here on is visited
}

// The walk of the ray from t0 to t_end, under CITY_SLAB_TOP: the stretch over
// it holds nothing. An empty stretch gives a walk that visits nothing. The
// block t0 lies in is walked from its own edge (or the slab's top), so what a
// block is handed does not depend on where the walk began.
fn city_walk(o: vec3<f32>, dir: vec3<f32>, t0: f32, t_end: f32) -> CityWalk {
    var w: CityWalk;
    w.o = o;
    w.dir = dir;
    w.inv3 = city_inv_dir(dir);
    let slab = city_t_under(o, dir, CITY_SLAB_TOP);
    let t_from = max(t0, slab.x);
    let cell = u.tile_cell;
    w.ci = vec2<i32>(floor((o.xy + t_from * dir.xy) / cell));
    let edge = (vec2<f32>(w.ci + select(vec2<i32>(1), vec2<i32>(0),
                                        dir.xy > vec2<f32>(0.0))) * cell
                - o.xy) * w.inv3.xy;
    let entry = select(vec2<f32>(0.0), edge, abs(dir.xy) > vec2<f32>(1e-9));
    w.t_cur = min(max(slab.x, max(entry.x, entry.y)), t_from);
    w.t_end = select(-1.0, min(t_end, slab.y), t_from < t_end);
    w.t_last = w.t_end;
    w.t_exit = w.t_cur;
    w.level = 2;
    return w;
}

// The stretch of the ray under height z: (from, to), empty if from > to.
fn city_t_under(o: vec3<f32>, dir: vec3<f32>, z: f32) -> vec2<f32> {
    let t = (z - o.z) / select(1e-9, dir.z, abs(dir.z) > 1e-9);
    if (o.z > z) {
        return vec2<f32>(select(1e30, t, dir.z < 0.0), 1e30);
    }
    return vec2<f32>(0.0, select(1e30, t, dir.z > 0.0));
}

// The next block to visit, in w.ci, w.t_cur and w.t_exit; false when the walk
// is done.
fn city_walk_next(w: ptr<function, CityWalk>, pad: f32) -> bool {
    let cell = u.tile_cell;
    let n = city_blocks_n();
    let o = (*w).o;
    let dir = (*w).dir;
    let inv = (*w).inv3.xy;
    let t_end = (*w).t_end;
    let t_last = (*w).t_last;
    let up = vec2<bool>(dir.x > 0.0, dir.y > 0.0);
    var ci = (*w).ci;
    var t_cur = (*w).t_cur;
    var level = max((*w).level, 0);
    var leave = (*w).level < 0;
    for (var i: i32 = 0; i < CITY_WALK_MAX; i = i + 1) {
        if (t_cur >= t_last) {
            return false;
        }
        // The block of 2^level blocks a side that ci is in, and where the
        // ray leaves it.
        let node = ci >> vec2<u32>(u32(level));
        let lo = node << vec2<u32>(u32(level));
        let hi = lo + vec2<i32>(1 << u32(level));
        let t_out = select(vec2<f32>(1e30),
                           (vec2<f32>(select(lo, hi, up)) * cell - o.xy) * inv,
                           abs(dir.xy) > vec2<f32>(1e-9));
        let t_exit = min(t_out.x, t_out.y);
        if (!leave) {
            let z = o.z + dir.z * vec2<f32>(t_cur, min(t_exit, t_end));
            let m = n >> u32(level);
            let at = node & vec2<i32>(m - 1);
            let top = city_tops[city_tops_at(n, m) + at.y * m + at.x];
            if (min(z.x, z.y) <= top + pad) {
                if (level == 0) {
                    (*w).ci = ci;
                    (*w).t_cur = t_cur;
                    (*w).t_exit = min(t_exit, t_end);
                    (*w).level = -1;
                    return true;
                }
                level = level - 1;
                continue;
            }
        }
        leave = false;
        // Over the edge it leaves by, onto the block beyond; along the edge
        // the ray only ever moves on.
        let p = vec2<i32>(floor((o.xy + t_exit * dir.xy) / cell));
        let on = select(clamp(p, lo, ci), clamp(p, ci, hi - 1), up);
        let beyond = select(lo - 1, hi, up);
        ci = select(vec2<i32>(on.x, beyond.y), vec2<i32>(beyond.x, on.y),
                    t_out.x < t_out.y);
        t_cur = max(t_cur, t_exit);
        // Out of the four this one belongs to: look from one level higher.
        if (level < CITY_WALK_LEVELS
            && any((ci >> vec2<u32>(u32(level + 1)))
                   != (node >> vec2<u32>(1u)))) {
            level = level + 1;
        }
    }
    return false;
}
