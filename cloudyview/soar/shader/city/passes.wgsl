// The night city's passes: a small deferred renderer.
//
// The city is an opaque surface traced in closed form, and everything it can
// be made of (facades, streets, six kinds of prop) takes some hundred
// thousand instructions to trace and shade. As one shader that spills
// registers on every GPU, and on the ones with few of them (an Apple M1) the
// spilling was most of the frame. So it is drawn in small passes, each a
// pipeline of its own holding only its own code, over a HIT BUFFER: what each
// pixel's ray met, and nothing about how it looks.
//
//   1  walls      fs_city_walls: the buildings as plain boxes, and the ground
//   2  things     what stands proud of them or in front: fs_city_carry copies
//                 pass 1's hit, fs_city_relief puts the facade's relief in its
//                 place, and each kind of prop is a draw of its own. The
//                 nearest wins by the depth test, the depth being the
//                 distance itself (city_hit_depth).
//   3  sort       fs_city_sort writes each hit's CLASS (city_class) as depth
//   4  mirror     fs_city_mirror, over the ground's pixels: the wet street's
//                 reflected ray and what that ray meets
//   5  sort       the same for the reflected hits
//   6  reflected  their radiance, a draw per class
//   7  shade      the picture: a draw per class, the ground adding pass 6
//   8  veil       fs_city_veil: the steam
//
// The clouds are marched over that (cloudlayer.wgsl), and the picture drawn of
// the two.
//
// A shading draw touches its own class's pixels only: the host draws it with
// the viewport's depth range closed on the class's depth and the depth test
// at "equal", so the GPU throws the others out before any shader runs. The
// list of passes and draws, and the textures between them, is in
// ../manifest.json; soar/passgraph.py and web/soar/passgraph.js run it.
//
// Every ray is walked over the blocks the same way, through a table of what
// stands on each and a pyramid of how high (blocks.wgsl).
//
// THE CITY FRAME: world xy minus the surface offset, folded into the
// primary tile (city_camera_origin, the one entry). The whole city (the DDA,
// every cell index and pcg2d seed, plot slabs, street lines, component
// routes, hit positions, the fog's glow probe) runs in this frame, and
// because the city is a pure function of it, the frame's whole-tile
// ambiguity is invisible. t values are translation-invariant, so depth
// compositing against the cloud march needs no conversion.

// Pass 1. The hit, and in its flag whether the ray entered a building's
// relief envelope within the shell's reach before it: the only pixels the
// facade shell can change (fs_city_relief leaves the others at once).
@fragment
fn fs_city_walls(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<u32> {
    let cr = camera_ray(frag_pos);
    let city_o = city_camera_origin();
    let h = city_trace(city_o, cr.dir, 0.0, CITY_TRACE_RANGE);
    let t_lim = min(select(1e30, h.t, h.hit),
                    city_shell_reach(city_o, cr.dir, cr.pixel_angle));
    let near = city_shell_on_wall(h, t_lim)
               || city_shell_envelope(city_o, cr.dir, t_lim);
    return city_hit_pack(h, select(0u, CITY_HIT_NEAR_RELIEF, near));
}

// Pass 2: every draw reads pass 1's hit and writes what it finds nearer.
struct CityHitOut {
    @location(0) hit: vec4<u32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_city_carry(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    let hit = textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0);
    return CityHitOut(hit, city_hit_depth(bitcast<f32>(hit.x)));
}

// A prop's hit, or nothing (the draw's pixel is dropped).
fn city_thing_out(h: CityHit) -> CityHitOut {
    if (!h.hit) {
        discard;
    }
    return CityHitOut(city_hit_pack(h, 0u), city_hit_depth(h.t));
}

// The facade shell, traced where the walls' pass marked the ray as within
// its reach. That pass (city_trace) found t_prev, the nearest thing along
// the ray with every building a plain box; this walks the same cells again,
// but only as far as min(t_prev, the shell's reach), testing each building's
// box inflated by its relief. A building that yields a nearer hit — relief standing proud
// of a wall the ray would have missed or met later — replaces t_prev; so
// does the building that OWNED t_prev (its own wall or roof), whose shell
// may put the hit deeper (the glass behind a reveal) or keep it where it was.
// Everything else that pass found stands. Returns the hit that
// replaces t_prev, or no hit when t_prev stands.
const CITY_SHELL_REFINE_MAX_CELLS: i32 = 64;
// How far along this ray the block walk reaches before its cell cap: the
// shell's reach ends there too. Only a narrow view at a high resolution
// with the view-step LOD at 0 ever sees it (4K at a 12 degree fov: 90 m
// cells, about 4.8 km); per ray, continuous in direction, since each step
// covers cell / (|dx| + |dy|).
fn city_shell_cap(o: vec3<f32>, dir: vec3<f32>) -> f32 {
    var t0 = 0.0;
    if (o.z > CITY_SLAB_TOP && dir.z < -1e-7) {
        t0 = (CITY_SLAB_TOP - o.z) / dir.z;
    }
    return t0 + f32(CITY_SHELL_REFINE_MAX_CELLS - 2) * u.tile_cell
                / max(abs(dir.x) + abs(dir.y), 1e-6);
}

// The relief's fade to flat before the cap: 0 until the last quarter, 1 at it.
fn city_shell_cap_fade(t: f32, t_cap: f32) -> f32 {
    return smoothstep(0.75 * t_cap, t_cap, t);
}

// The shell's reach along a ray: its footprint limit, or the walk's cap.
fn city_shell_reach(o: vec3<f32>, dir: vec3<f32>, pixel_angle: f32) -> f32 {
    return min(CITY_SHELL_FP_FLAT / max(pixel_angle, 1e-9),
               city_shell_cap(o, dir));
}

// Does the ray enter this building's relief envelope (every tier's box grown
// by CITY_SHELL_OUT_MAX) by t_lim? Everything the shell can return for it —
// relief, glass, its plain slab — lies inside.
fn city_shell_enters(o: vec3<f32>, inv3: vec3<f32>, cc: CityCell,
                     t_lim: f32) -> bool {
    let grow = vec3<f32>(CITY_SHELL_OUT_MAX, CITY_SHELL_OUT_MAX, 0.0);
    for (var k: i32 = 0; k < cc.tiers; k = k + 1) {
        let bx = city_tier_box(cc, k);
        let hg = city_box_hit(o, inv3, bx.bmin - grow, bx.bmax + grow);
        if (hg.x <= hg.y && hg.y > 0.0 && max(hg.x, 0.0) <= t_lim) {
            return true;
        }
    }
    if (cc.crown_kind == 1) {
        let cb = city_crown_box(cc);
        let hc = city_box_hit(o, inv3, cb.bmin - grow, cb.bmax + grow);
        return hc.x <= hc.y && hc.y > 0.0 && max(hc.x, 0.0) <= t_lim;
    }
    return false;
}

// A plain hit on a building's wall, inside the shell's reach, is inside that
// building's envelope, which the ray entered strictly before it: the 1.5 m
// the envelope stands out from the wall. Most marked pixels are these, and
// they need no walk. (The z bounds are open: a hit on a box edge is left to
// the walk.)
fn city_shell_on_wall(h: CityHit, t_lim: f32) -> bool {
    if (!h.hit || h.kind != 1 || h.t >= t_lim) {
        return false;
    }
    let cc = city_block(h.cell);
    if (!cc.built || cc.land_use == CITY_USE_INDUSTRIAL) {
        return false;
    }
    let grow = CITY_SHELL_OUT_MAX - 0.01;
    // A wall hit above the roof is a crown's (the mast is kind 3): inside
    // the crown's envelope, as a tier's wall is inside its own.
    if (h.pos.z > cc.height + 0.01 && cc.crown_kind == 1) {
        return true;
    }
    for (var k: i32 = 0; k < cc.tiers; k = k + 1) {
        let bx = city_tier_box(cc, k);
        if (all(h.pos.xy > bx.bmin.xy - grow)
            && all(h.pos.xy < bx.bmax.xy + grow)
            && h.pos.z > bx.bmin.z && h.pos.z < bx.bmax.z) {
            return true;
        }
    }
    return false;
}

// Does the ray enter any building's relief envelope (its boxes grown by the
// deepest relief, CITY_SHELL_OUT_MAX) before t_lim? Only such a pixel can
// hold a shell hit.
fn city_shell_envelope(o: vec3<f32>, dir: vec3<f32>, t_lim: f32) -> bool {
    var w = city_walk(o, dir, 0.0, t_lim);
    while (city_walk_next(&w, 0.0)) {
        let cc = city_block(w.ci);
        if (cc.built && cc.land_use != CITY_USE_INDUSTRIAL
            && city_shell_enters(o, w.inv3, cc, t_lim)) {
            return true;
        }
    }
    return false;
}

fn city_shell_refine(o: vec3<f32>, dir: vec3<f32>, pixel_angle: f32,
                     t_prev: f32) -> CityHit {
    var res: CityHit;
    res.hit = false;
    res.t = 1e30;
    // Past this every box is its plain slab, which the walls' pass has done.
    let t_cap = city_shell_cap(o, dir);
    let t_reach = min(t_prev, city_shell_reach(o, dir, pixel_angle));
    var w = city_walk(o, dir, 0.0, t_reach);
    let inv3 = w.inv3;
    var best = CityBoxHit(1e30, vec3<f32>(0.0), -1);
    var best_cell = w.ci;
    var owns_prev = false;
    while (w.t_exit < best.t && city_walk_next(&w, 0.0)) {
        let ci = w.ci;
        var cc = city_block(ci);
        // Industrial walls are the industry component's (city-layout's):
        // cladding, dock doors and their own relief. The shell leaves them.
        if (cc.built && cc.land_use != CITY_USE_INDUSTRIAL
            && city_shell_enters(o, inv3, cc, min(best.t, t_reach))) {
            city_style(&cc);
            let st = city_shell_style(cc);
            let cb = city_crown_box(cc);
            for (var k: i32 = 0; k < CITY_CROWN_TIER + 1; k = k + 1) {
                if (!city_mass_has(cc, cb, k)) {
                    continue;
                }
                let bx = city_mass_box(cc, cb, k);
                let bh = city_building_box(o, dir, inv3, t_cap, bx.bmin,
                                           bx.bmax, cc, k, st, pixel_angle);
                if (bh.kind >= 0 && bh.t < best.t) {
                    best = bh;
                    best_cell = ci;
                    // Did this building own the walls' pass's hit? Its core
                    // slab entry is computed exactly as that pass did.
                    let hc = city_box_hit(o, inv3, bx.bmin, bx.bmax);
                    owns_prev = hc.x <= hc.y && hc.x > 0.0
                                && abs(hc.x - t_prev) <= 1e-5 * t_prev;
                }
            }
        }
    }
    // Only a shell hit changes anything: a plain one is what t_prev already
    // is. A shell hit stands if it is nearer, or if it belongs to the
    // building whose wall t_prev was.
    if (best.kind >= CITY_KIND_SHELL
        && (best.t < t_prev || owns_prev)) {
        res.hit = true;
        res.t = best.t;
        res.pos = o + best.t * dir;
        res.normal = best.normal;
        res.kind = best.kind;
        res.cell = best_cell;
    }
    return res;
}

// The relief over pass 1's walls. Its own draw, because the shell's registers
// would otherwise be paid by every step of the walls' DDA, and it walks only
// the few cells within the shell's reach. Its hit takes the wall's place
// whether nearer or deeper (the glass behind a reveal), so the host draws it
// with the depth test at "always", before the props.
@fragment
fn fs_city_relief(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    let packed = textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0);
    if (!city_hit_near_relief(packed)) {
        discard;   // no relief envelope on this ray (fs_city_walls)
    }
    let cr = camera_ray(frag_pos);
    return city_thing_out(city_shell_refine(city_camera_origin(), cr.dir,
                                            cr.pixel_angle,
                                            bitcast<f32>(packed.x)));
}

// --- the props ------------------------------------------------------------

// The first of one component's per-block props the ray meets short of t_max
// (`which`, a constant at every call, so that each draw holds its own
// component's code alone). The whole prop budget lives inside
// CITY_PROP_RANGE: the far city never pays for a garbage can. Within it a
// component is asked only about the blocks where the ray comes down to its
// things: under a height of its own, or to within `pad` of the block's top,
// and only about blocks the ray enters before the last of them has faded
// out (city_props_drawn says the same of a block for the roofs' far means).
fn city_walk_props(o: vec3<f32>, dir: vec3<f32>, t_max: f32, which: i32)
        -> CityHit {
    var res: CityHit;
    res.hit = false;
    res.t = 1e30;
    var under = CITY_SLAB_TOP;
    var pad = 0.0;
    var reach = CITY_PROP_RANGE;
    if (which == CC_ROOFTOPWORKS) {
        pad = cc_rooftopworks_HEADROOM;
    } else if (which == CC_SKYBRIDGES) {
        under = cc_skybridges_Z_HI;
    } else if (which == CC_STREETLIFE) {
        under = cc_streetlife_Z_GATE;
        pad = under;
        reach = min(reach, cc_streetlife_POLE_FAR_FP / cc_streetlife_pa());
    } else if (which == CC_MANHOLESTEAM) {
        under = cc_manholesteam_STACK_H;
        pad = under;
        reach = min(reach, cc_manholesteam_FP_END / lod_pixel_angle());
    } else {
        pad = cc_industry_YARD_TOP;
    }
    let band = city_t_under(o, dir, under);
    var w = city_walk(o, dir, band.x, min(t_max, band.y));
    w.t_last = min(w.t_last, reach);
    while (city_walk_next(&w, pad)) {
        let h = cc_cell_props_trace(o, dir, w.inv3, w.t_cur, w.t_exit, w.ci,
                                    city_cell(w.ci), which);
        if (h.hit && h.t < t_max && h.t <= w.t_exit + 1e-3) {
            return h;
        }
    }
    return res;
}

fn city_props_draw(frag_pos: vec4<f32>, which: i32) -> CityHitOut {
    let t_max = bitcast<f32>(textureLoad(city_hits, vec2<i32>(frag_pos.xy),
                                         0).x);
    return city_thing_out(city_walk_props(city_camera_origin(),
                                          camera_ray(frag_pos).dir, t_max,
                                          which));
}

@fragment
fn fs_city_rooftopworks(@builtin(position) frag_pos: vec4<f32>)
        -> CityHitOut {
    return city_props_draw(frag_pos, CC_ROOFTOPWORKS);
}

@fragment
fn fs_city_skybridges(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    return city_props_draw(frag_pos, CC_SKYBRIDGES);
}

@fragment
fn fs_city_streetlife(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    return city_props_draw(frag_pos, CC_STREETLIFE);
}

@fragment
fn fs_city_manholesteam(@builtin(position) frag_pos: vec4<f32>)
        -> CityHitOut {
    return city_props_draw(frag_pos, CC_MANHOLESTEAM);
}

@fragment
fn fs_city_industry(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    return city_props_draw(frag_pos, CC_INDUSTRY);
}

// Geometry independent of the block grid (the elevated highways).
@fragment
fn fs_city_skyway(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    let dir = camera_ray(frag_pos).dir;
    return city_thing_out(cc_extra_trace(city_camera_origin(), dir,
                                         city_inv_dir(dir)));
}

// --- the street -------------------------------------------------------------
//
// What belongs to the street alone: the furniture standing on it
// (fs_city_furniture), the wet reflection off it (fs_city_mirror) and the
// steam over it (fs_city_veil), which goes to the VEIL so it shows against
// the sky and in front of any wall. Each looks no further than
// city_near_reach.
const CITY_NEAR_TOP: f32 = 15.0;     // the tallest near thing: a plume
const CITY_NEAR_RANGE: f32 = 400.0;  // past the steam's cutoff
const CITY_FURNITURE_TOP: f32 = 3.0; // an open dumpster lid on the kerb
// The near_props contract (SPEC.md): no hook draws anything where the props'
// footprint, max(0.35 pixel_angle, true_pixel_angle) * t, exceeds this. The
// wall lane's fade ends there (streetfurniture WALL_FAR), and the parked
// cars the furniture draw owns (pixel_angle * t < 0.5) end well short of it.
const CITY_NEAR_FP: f32 = 0.75;

// How far along the ray the street's draws look: the steam's fixed range, or
// the props' footprint-bound one, whichever is longer. At high resolution the
// props reach well past CITY_NEAR_RANGE (at 1440p, fov 70, the cars' switch
// to boxes sits ~900 m out and the reach ~1370 m).
fn city_near_reach(cr: CameraRay) -> f32 {
    return max(CITY_NEAR_RANGE,
               CITY_NEAR_FP / max(0.35 * cr.pixel_angle,
                                  cr.true_pixel_angle));
}

// The first of the street's furniture (the near_props hooks) the ray meets
// short of t_max. It stands below CITY_FURNITURE_TOP, so only the stretch of
// the ray under it is walked: at eye level a ray climbing into the sky leaves
// it within metres, and one from above enters it just short of the street.
fn city_walk_furniture(o: vec3<f32>, dir: vec3<f32>, t_max: f32) -> CityHit {
    var res: CityHit;
    res.hit = false;
    res.t = 1e30;
    let band = city_t_under(o, dir, CITY_FURNITURE_TOP);
    var w = city_walk(o, dir, band.x, min(t_max, band.y));
    while (city_walk_next(&w, CITY_FURNITURE_TOP)) {
        let h = cc_near_props_trace(o, dir, w.inv3, w.t_cur, w.t_exit, w.ci,
                                    city_cell(w.ci));
        if (h.hit && h.t <= w.t_exit + 1e-3) {
            return h;
        }
    }
    return res;
}

@fragment
fn fs_city_furniture(@builtin(position) frag_pos: vec4<f32>) -> CityHitOut {
    let cr = camera_ray(frag_pos);
    let city_o = city_camera_origin();
    let t_prev = bitcast<f32>(textureLoad(city_hits, vec2<i32>(frag_pos.xy),
                                          0).x);
    let t_near = min(t_prev, city_near_reach(cr));
    if (!(city_t_low(city_o, cr.dir) < t_near)) {
        discard;
    }
    return city_thing_out(city_walk_furniture(city_o, cr.dir, t_near));
}

// --- the sort -------------------------------------------------------------

@fragment
fn fs_city_sort(@builtin(position) frag_pos: vec4<f32>)
        -> @builtin(frag_depth) f32 {
    let hit = textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0);
    return city_class_depth(city_class(hit));
}

// --- the wet street's reflection --------------------------------------------

// Where a reflection can be traced at all: past CITY_REFL_LOD the wet
// street's reflection is its environment mean, measured at under 1e-4 of
// display brightness on the wide views (base 8e-5, horizon 3e-5), while
// evaluating the ground material again for every distant ground pixel just to
// weight it cost ~12% on the horizon view. So it is left out, and the
// stand-in only fades the traced reflection out across the hand-off band.
@fragment
fn fs_city_mirror(@builtin(position) frag_pos: vec4<f32>) -> CityMirrorOut {
    let cr = camera_ray(frag_pos);
    let t = bitcast<f32>(textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0).x);
    var o: CityWetReflection;   // zeroed: nothing to add, no hit
    if (cr.pixel_angle * t < CITY_REFL_LOD.y) {
        o = city_wet_reflection(city_camera_origin(), cr.dir, t,
                                cr.pixel_angle, cr.frame_index,
                                cr.strat_pixel);
    }
    return city_mirror_pack(o);
}

// The radiance the street reflects, a draw per class of what the reflected
// ray met; one that met nothing adds the mirror's own share alone
// (fs_city_mirror_adds). city_wet_reflection's hits are buildings and
// ground, so there are three more.
fn city_mirror_at(frag_pos: vec4<f32>) -> CityWetReflection {
    return city_mirror_unpack(vec2<i32>(frag_pos.xy), camera_ray(frag_pos));
}

fn city_mirror_look(m: CityWetReflection) -> CityLook {
    return CityLook(m.hit, city_cell(m.hit.cell), m.ro, m.r, m.fp,
                    m.fp_filter, false);
}

// `rgb`, what the reflected ray sees, as the street adds it.
fn city_mirrored(m: CityWetReflection, rgb: vec3<f32>) -> vec4<f32> {
    let l = city_fog(rgb, m.ro, m.r, m.hit.t, m.hit.pos);
    return vec4<f32>(m.add + m.weight * l, 1.0);
}

@fragment
fn fs_city_mirror_adds(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    return vec4<f32>(city_mirror_at(p).add, 1.0);
}

@fragment
fn fs_city_mirror_ground(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let m = city_mirror_at(p);
    return city_mirrored(m, city_shade_ground(city_mirror_look(m)));
}

@fragment
fn fs_city_mirror_facade(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let m = city_mirror_at(p);
    return city_mirrored(m, city_shade_facade(city_mirror_look(m)));
}

@fragment
fn fs_city_mirror_roof(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let m = city_mirror_at(p);
    return city_mirrored(m, city_shade_roof(city_mirror_look(m)));
}

// --- the picture ------------------------------------------------------------
//
// Fogged radiance and distance, what the march composites. Pixels no draw
// touches keep the clear value: nothing, at t = 1e30.

fn city_look(frag_pos: vec4<f32>) -> CityLook {
    let cr = camera_ray(frag_pos);
    let o = city_camera_origin();
    let h = city_hit_unpack(textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0),
                            o, cr.dir);
    return CityLook(h, city_cell(h.cell), o, cr.dir, cr.pixel_angle * h.t,
                    filter_pixel_angle() * h.t, true);
}

// `rgb`, the hit's radiance, as the eye is shown it.
fn city_seen(k: CityLook, rgb: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(city_fog(rgb, k.o, k.dir, k.h.t, k.h.pos), k.h.t);
}

@fragment
fn fs_city_shade_ground(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    let seen = city_seen(k, city_shade_ground(k));
    let wet = textureLoad(city_reflected, vec2<i32>(p.xy), 0).rgb;
    return vec4<f32>(seen.rgb + wet, seen.a);
}

@fragment
fn fs_city_shade_facade(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, city_shade_facade(k));
}

@fragment
fn fs_city_shade_roof(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, city_shade_roof(k));
}

@fragment
fn fs_city_shade_relief(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, city_shade_relief(k));
}

@fragment
fn fs_city_shade_skyway(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_skyway_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_rooftopworks(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_rooftopworks_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_skybridges(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_skybridges_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_streetlife(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_streetlife_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_manholesteam(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_manholesteam_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_industry(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_industry_shade(k.h, k.cc, k.dir, k.fp));
}

@fragment
fn fs_city_shade_furniture(@builtin(position) p: vec4<f32>)
        -> @location(0) vec4<f32> {
    let k = city_look(p);
    return city_seen(k, cc_streetfurniture_shade(k.h, k.cc, k.dir, k.fp));
}

// --- the steam ----------------------------------------------------------------

// The steam in front of whatever is there, or of nothing: over the sky the
// veil is all that shows of it. The live view draws its steam after the
// accumulation (fs_steam_live); the veil then only marks the depth it goes in
// at, so the picture notes the cloud's transmittance there.
@fragment
fn fs_city_veil(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<u32> {
    let cr = camera_ray(frag_pos);
    let city_o = city_camera_origin();
    let t = bitcast<f32>(textureLoad(city_hits, vec2<i32>(frag_pos.xy), 0).x);
    let t_low = city_t_low(city_o, cr.dir);
    if (!(t_low < min(t, city_near_reach(cr)))) {
        return veil_none();
    }
    if (city_steam_live()) {
        return veil_pack(vec3<f32>(0.0), 1.0, t_low);
    }
    let med = cc_media(city_o, cr.dir, city_inv_dir(cr.dir), t,
                       cr.pixel_angle,
                       city_frame_rand(cr.strat_pixel, cr.frame_index,
                                       CITY_RAND_MEDIA).x);
    return veil_pack(med.rgb, med.a, t_low);
}

// Where a ray from the camera first comes down to CITY_NEAR_TOP (0 from
// below it, 1e30 for a ray that never does): the depth the veil goes in at.
fn city_t_low(city_o: vec3<f32>, dir: vec3<f32>) -> f32 {
    var t_low = 0.0;
    if (city_o.z > CITY_NEAR_TOP) {
        t_low = select(1e30, (city_o.z - CITY_NEAR_TOP) / -dir.z, dir.z < 0.0);
    }
    return t_low;
}

// The steam's slab tests take 1/dir with an axis-parallel component at 1e30.
fn city_inv_dir(dir: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(select(1e30, 1.0 / dir.x, abs(dir.x) > 1e-9),
                     select(1e30, 1.0 / dir.y, abs(dir.y) > 1e-9),
                     select(1e30, 1.0 / dir.z, abs(dir.z) > 1e-9));
}

// The live view's steam. A parked view converges by averaging frames of one
// frozen scene, and steam in those frames would either freeze with them or,
// with the clock running, smear the average. So the live view leaves the steam
// out of them (city_steam_live: the veil then holds only its depth) and draws
// it here, once per presented frame, at the scene clock, onto the accumulated
// image, as the lens water is.
//
// Group 1: binding 0 is the final surface (t in w), binding 1 the accumulated
// image `acc`: display values, since the one host that draws this pass always
// tone-maps; alpha the cloud's transmittance T_f from the camera to the veil's
// depth, as fs_over_clouds noted it. The
// steam is marched at the live clock exactly as the veil's pass marches it
// (cc_media, to the same surface, from the same depth), but once per
// presented frame, so instead of the accumulation's many offsets of its
// march it averages STEAM_LIVE_SAMPLES, stratified over the offset's range
// from a start fixed per pixel: a parked view shows the steam moving through
// a still, fine dither rather than a fresh grain every frame (one offset
// alone is a coarse grain). In linear light, with B the
// accumulated image's radiance and
// S, T_s the steam's in-scattered radiance and transmittance,
//     L = B (1 - T_f (1 - T_s)) + T_f S.
// The exact composite is C_f + T_f S + T_s (B - C_f), C_f the cloud
// radiance in front of the steam; with no cloud in front (T_f = 1, C_f = 0)
// and behind a cloud that hides it (T_f = 0) the two agree. In between this
// takes the share of B arriving from behind the veil's depth to be T_f, as
// though the cloud in front glowed like the scene behind it. What else is
// inexact here, and only here (stills and videos march the steam):
//   - B is tone_unmap of an AVERAGE of tone-mapped samples, not the average
//     radiance: a pixel whose samples differ (a window edge behind the
//     steam) is dimmed through the curve at its mean display value;
//   - T_f is averaged apart from the radiance it belongs to;
//   - a background past the curve's 1 (a lamp head, or a saturated colour
//     in the shoulder) reads as that clip, so steam in front of it dims it
//     more than it should;
//   - under contrast > 1 a background the contrast clipped to black has
//     lost its radiance: a channel displayed at exactly 0 is taken as black
//     (B = 0, the clip's low end, where thin steam then reads as itself)
//     rather than as the clip's edge, which would make a plume over the
//     night sky larger and greyer than the still's;
//     a dark background just above the clip keeps its inverse;
//   - the steam takes the LAST sample's ray and surface depth, so its edge
//     along a silhouette is one sample's, not the average's.
// A pixel with no steam returns acc untouched, bit for bit.
const STEAM_LIVE_SAMPLES: u32 = 4u;
@fragment
fn fs_steam_live(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<f32> {
    let acc = textureLoad(surface_plain, vec2<i32>(frag_pos.xy), 0);
    // The image may be finer than the grid the surface was traced on (a
    // host's reprojected history): the surface's depth is then read at the
    // pixel under this one. With the two the same size that is this pixel,
    // exactly.
    let scale = vec2<f32>(textureDimensions(surface_buf, 0))
        / vec2<f32>(textureDimensions(surface_plain, 0));
    let t_surf = textureLoad(surface_buf, vec2<i32>(frag_pos.xy * scale), 0).w;
    let cr = camera_ray(frag_pos);
    let dir = cr.dir;
    let city_o = city_camera_origin();
    let t_low = city_t_low(city_o, dir);
    if (!(t_low < min(t_surf, city_near_reach(cr)))) {
        return acc;
    }
    let inv = city_inv_dir(dir);
    let start = city_frame_rand(cr.strat_pixel, 0u, CITY_RAND_MEDIA).x;
    var med = vec4<f32>(0.0);
    for (var k: u32 = 0u; k < STEAM_LIVE_SAMPLES; k = k + 1u) {
        med = med + cc_media(city_o, dir, inv, t_surf, cr.pixel_angle,
                             (f32(k) + start) / f32(STEAM_LIVE_SAMPLES));
    }
    med = med / f32(STEAM_LIVE_SAMPLES);
    if (med.a >= 1.0 && all(med.rgb == vec3<f32>(0.0))) {
        return acc;
    }
    let exposure = u.exposure;
    let gamma = u.gamma;
    let t_front = acc.a;
    let b = select(tone_unmap(acc.rgb, exposure, gamma), vec3<f32>(0.0),
                   acc.rgb <= vec3<f32>(0.0));
    let l = b * (1.0 - t_front * (1.0 - med.a)) + t_front * med.rgb;
    return vec4<f32>(tone_map(l, exposure, gamma), acc.a);
}

// What the wet street at distance t along the view ray reflects, through the
// view path's fog (city_fog is affine, so it enters times that path's
// transmittance). One microfacet sample per frame (city_wet_lobe); the
// reflected ray is traced PLAIN — buildings and ground, no component hooks —
// and a lobe carrying under CITY_REFL_RR is traced only by Russian
// roulette. What the puddles lose is the parked cars, the poles, the skyway
// and the furniture; the lamps they would have shown are city_lamp_glint's,
// analytically, in the ground's own shading.
// The reflection's four draws per pixel and frame — the GGX normal (x, y),
// the lobe (z) and the roulette (w) — as one 4-D R-sequence over the frames
// (Roberts 2018: alpha_k = phi_4^-k, phi_4 the real root of x^5 = x + 1),
// rotated per pixel by an integer hash (strat_seed). A parked view's frames
// then stratify all four together, and the lobe and the roulette stay
// independent of each other, which the estimator's 1/p weights need (two
// draws on one 1-D lattice would not be). White noise (city_frame_rand)
// drew them before; the sky probe's jitter still does.
// x runs nearly in step with the subpixel offset's y for ~25 frames
// (STRAT_ALPHA_2, a step 0.020 off), but the two share no integrand (a
// microfacet normal against a subpixel position), so early in a parked
// accumulation the pair samples near a diagonal of its square and converges
// regardless: the first 8 frames' error is 8 % lower than white draws' all the
// same.
const CITY_REFL_R4: vec4<f32> = vec4<f32>(0.8566748838545029, 0.7338918566271260,
                                          0.6287067210378086, 0.5385972572236101);
const STRAT_STREAM_CITY_REFLECT: u32 = 9u;
fn city_refl_rand(pixel: vec2<u32>, frame: u32) -> vec4<f32> {
    let a = strat_seed(pixel, STRAT_STREAM_CITY_REFLECT);
    let b = pcg2d(a);
    return fract(f32(frame) * CITY_REFL_R4
                 + vec4<f32>(vec2<f32>(a), vec2<f32>(b)) * STRAT_INV_2P32);
}

// The wet street's reflection at the ground hit t along dir, short of the
// shade of what it sees: a draw of its own makes that (city_mirrored) and adds
// weight * its fogged radiance to add.
struct CityWetReflection {
    add: vec3<f32>,      // what is added without a shade: the environment
                         // estimate, and the fogged sky on a traced miss
    hit: CityHit,        // the traced hit to shade, if any
    weight: f32,         // what its fogged radiance is added at
    ro: vec3<f32>,       // the reflected ray's origin and direction
    r: vec3<f32>,
    alpha: f32,          // the lobe's GGX width
    fp: f32,             // CityLook's fp and fp_filter for the hit
    fp_filter: f32,      // (city_mirror_unpack works them out)
}

// Where the reflected ray starts: a hair above the ground it leaves.
fn city_mirror_origin(ground: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(ground.xy, ground.z + 0.02);
}

fn city_wet_reflection(city_o: vec3<f32>, dir: vec3<f32>, t: f32,
                       pixel_angle: f32, frame_index: u32,
                       strat_pixel: vec2<u32>) -> CityWetReflection {
    var o: CityWetReflection;   // zeroed: nothing to add, no hit
    let pos = city_o + t * dir;
    let cell = vec2<i32>(floor(pos.xy / u.tile_cell));
    let cc = city_cell(cell);
    let paved = city_ground_paved(cc, cell, pos.xy);
    if (city_ground_is_lot(paved, cc)) {
        return o;   // yards and scrub are dry dirt
    }
    let h = CityHit(true, t, pos, vec3<f32>(0.0, 0.0, 1.0), 0, cell);
    let fp = pixel_angle * t;
    let g = city_ground(pos.xy, cell, cc, fp);
    let rnd = city_refl_rand(strat_pixel, frame_index);
    let lobe = city_wet_lobe(h, g, dir, pixel_angle, rnd.xyz);
    if (!lobe.ok) {
        return o;
    }
    let w = lobe.w * city_fog_trans(city_o, dir, t, pos);
    o.add = (w * lobe.blend) * lobe.env;
    // Russian roulette on what is left to trace: a lobe whose weight is
    // under CITY_REFL_RR (a steep view, a damp film, a far pixel) is traced
    // with probability w / RR and counted RR / w times over when it is.
    let wt = w * (1.0 - lobe.blend);
    let p_tr = min(wt / CITY_REFL_RR, 1.0);
    if (wt > 0.0 && rnd.w < p_tr) {
        let ro = city_mirror_origin(pos);
        let hr = city_trace(ro, lobe.r, 0.0, CITY_REFL_RANGE);
        if (!hr.hit) {
            // Fogged over the range it searched, as a hit at the range
            // would have been.
            let far = ro + CITY_REFL_RANGE * lobe.r;
            let l = city_fog(city_reflect_sky(u.cam_origin + t * dir, lobe.r,
                                              city_frame_rand(strat_pixel,
                                                              frame_index,
                                                              CITY_RAND_REFLECT).w),
                             ro, lobe.r, CITY_REFL_RANGE, far);
            o.add = o.add + (wt / p_tr) * l;
        } else {
            o.hit = hr;
            o.weight = wt / p_tr;
            o.r = lobe.r;
            o.alpha = lobe.alpha;
        }
    }
    return o;
}
