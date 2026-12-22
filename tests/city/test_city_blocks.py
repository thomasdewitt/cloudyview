"""The city's block table is the city, and the walk over it misses nothing.

city/blocks.wgsl keeps what stands on each block in a table worked out once,
and walks a ray over the blocks by a pyramid of their tops. Two things could
go wrong without showing: a block read from the table that is not the block
the tile describes, and a building the walk hops over.

1. The table's row is city_build's block, for blocks drawn over the whole
   tile and past its edges: every field that is a number of things exactly,
   every place to the spacing the table keeps (1/128 m) and float32's own at
   the tile's far edge.
2. city_trace meets, at the same distance, what a plain walk does that visits
   every block in turn and looks at no tops.

Needs a real GPU; skips cleanly without one.
"""

import numpy as np
import pytest

pytest.importorskip("wgpu")

from tests.city.probe import CityProbe, require_city, sweep_view

# (the worst horizontal place, the worst height, fields that differ,
#  1 a building / 2 an empty lot)
ROW = """
    let px = vec2<u32>(u32(clamp(0.5 + 0.7 * dir.x, 0.0, 1.0) * 4096.0),
                       u32(clamp(0.5 + 1.4 * dir.z, 0.0, 0.999) * 4096.0));
    let n = city_blocks_n();
    let h = pcg2d(px);
    // Over the tile and a quarter of it on every side.
    let ci = vec2<i32>(h % vec2<u32>(u32(n + n / 2))) - vec2<i32>(n / 4);
    let a = city_block(ci);
    let b = city_build(ci);
    let crown = city_crown_draw(b, ci);
    var wrong = 0.0;
    wrong += select(1.0, 0.0, a.built == b.built);
    wrong += select(1.0, 0.0, a.land_use == b.land_use);
    wrong += select(1.0, 0.0, a.streets == b.streets);
    wrong += select(1.0, 0.0, a.merged == b.merged);
    wrong += select(1.0, 0.0, all(a.seed == b.seed));
    wrong += select(1.0, 0.0, abs(a.density - b.density) < 1e-3);
    wrong += select(1.0, 0.0, abs(a.rank - b.rank) < 1e-3);
    var xy = abs(vec4<f32>(a.lot_min, a.lot_max)
                 - vec4<f32>(b.lot_min, b.lot_max));
    xy = max(xy, abs(vec4<f32>(a.plot_min, a.plot_max)
                     - vec4<f32>(b.plot_min, b.plot_max)));
    var z = 0.0;
    if (b.built) {
        wrong += select(1.0, 0.0, a.tiers == b.tiers);
        wrong += select(1.0, 0.0, a.arch == b.arch);
        wrong += select(1.0, 0.0, a.has_mast == b.has_mast);
        wrong += select(1.0, 0.0, a.has_frustum == b.has_frustum);
        wrong += select(1.0, 0.0, a.crown_kind == crown.kind);
        z = abs(a.height - b.height);
        for (var k: i32 = 0; k < b.tiers; k = k + 1) {
            let p = city_tier_box(a, k);
            let q = city_tier_box(b, k);
            xy = max(xy, abs(vec4<f32>(p.bmin.xy, p.bmax.xy)
                             - vec4<f32>(q.bmin.xy, q.bmax.xy)));
            z = max(z, max(abs(p.bmin.z - q.bmin.z),
                           abs(p.bmax.z - q.bmax.z)));
        }
        if (b.has_frustum) {
            xy = max(xy, abs(vec4<f32>(a.fmin.xy, a.fmax.xy)
                             - vec4<f32>(b.fmin.xy, b.fmax.xy)));
            z = max(z, max(abs(a.fmin.z - b.fmin.z),
                           abs(a.fmax.z - b.fmax.z)));
            wrong += select(1.0, 0.0, abs(a.fscale - b.fscale) < 1e-4);
        }
        if (b.has_mast) {
            xy = max(xy, abs(vec4<f32>(a.mast_min.xy, a.mast_max.xy)
                             - vec4<f32>(b.mast_min.xy, b.mast_max.xy)));
            z = max(z, abs(a.mast_max.z - b.mast_max.z));
        }
        if (crown.kind != 0) {
            xy = max(xy, abs(vec4<f32>(a.crown_lo, a.crown_hi)
                             - vec4<f32>(crown.lo, crown.hi)));
            z = max(z, abs(a.crown_z1 - crown.z1));
        }
        // And nothing on it stands over the pyramid's value.
        let at = vec2<i32>(ci.x & (n - 1), ci.y & (n - 1));
        wrong += select(1.0, 0.0,
                        city_tops[at.y * n + at.x]
                            >= max(b.height, select(0.0, crown.z1,
                                                    crown.kind != 0)));
    }
    return vec4<f32>(max(max(xy.x, xy.y), max(xy.z, xy.w)), z, wrong,
                     select(2.0, 1.0, b.built));
"""
# Half the table's spacing, and float32's at the far edge of the tile's
# neighbourhood twice over (each side of the comparison rounds its own).
MAX_XY = 0.5 / 128 + 2 / 128
MAX_Z = 0.5 / 128 + 1e-3

# (the distance by city_trace, by the plain walk; the blocks that one passed)
WALK = """
    let h = city_trace(city_o, dir, 0.0, CITY_TRACE_RANGE);
    let cell = u.tile_cell;
    let inv3 = city_inv_dir(dir);
    var best = 1e30;
    if (dir.z < -1e-9) {
        best = (CITY_GROUND_Z - city_o.z) / dir.z;
    }
    best = min(best, 1.001 * CITY_TRACE_RANGE);
    var ci = vec2<i32>(floor(city_o.xy / cell));
    let up = dir.xy > vec2<f32>(0.0);
    let step = select(vec2<i32>(-1), vec2<i32>(1), up);
    var t = 0.0;
    var n = 0;
    for (; n < 8000 && t < best; n = n + 1) {
        let c = city_block(ci);
        if (c.built) {
            var k = 0;
            for (; k < c.tiers; k = k + 1) {
                let b = city_tier_box(c, k);
                let s = city_box_hit(city_o, inv3, b.bmin, b.bmax);
                if (s.x <= s.y && s.x > 0.0) { best = min(best, s.x); }
            }
            if (c.has_frustum) {
                let f = city_frustum_hit(city_o, dir, c.fmin, c.fmax,
                                         c.fscale);
                if (f.t_near <= f.t_far && f.t_near > 0.0) {
                    best = min(best, f.t_near);
                }
            }
            if (c.has_mast) {
                let s = city_box_hit(city_o, inv3, c.mast_min, c.mast_max);
                if (s.x <= s.y && s.x > 0.0) { best = min(best, s.x); }
            }
            if (c.crown_kind == 1) {
                let s = city_box_hit(city_o, inv3,
                                     vec3<f32>(c.crown_lo, c.height),
                                     vec3<f32>(c.crown_hi, c.crown_z1));
                if (s.x <= s.y && s.x > 0.0) { best = min(best, s.x); }
            }
        }
        // The next block, by which of its two far edges comes first.
        let edge = (vec2<f32>(ci + select(vec2<i32>(0), vec2<i32>(1), up))
                    * cell - city_o.xy) * inv3.xy;
        if (edge.x < edge.y) {
            ci.x = ci.x + step.x;
            t = edge.x;
        } else {
            ci.y = ci.y + step.y;
            t = edge.y;
        }
    }
    return vec4<f32>(select(1e30, h.t, h.hit),
                     select(1e30, best, best <= CITY_TRACE_RANGE), f32(n),
                     f32(h.kind));
"""
# (x, y, z in the tile; azimuth, elevation, field of view)
VIEWS = {
    "horizon": (46000.0, 46000.0, 260.0, 20.0, 0.0, 70.0),
    "street": (28081.0, 51500.0, 2.2, 0.0, 4.0, 90.0),
    "rooftops": (19500.0, 71000.0, 900.0, 45.0, -20.0, 70.0),
    "down": (19500.0, 71000.0, 3000.0, 0.0, -89.0, 60.0),
    # Across the tile's edge.
    "edge": (300.0, 91900.0, 400.0, 315.0, -3.0, 70.0),
}
SIZE = (320, 180)


@pytest.fixture(scope="module")
def city():
    require_city()
    return CityProbe()


@pytest.mark.gpu
def test_the_table_is_the_tile(city):
    out = city.run(sweep_view((640, 360)), ROW).reshape(-1, 4)
    built = out[out[:, 3] == 1.0]
    assert len(built) > 50000 and (out[:, 3] == 2.0).sum() > 1000
    assert out[:, 2].max() == 0.0, (
        f"{int((out[:, 2] > 0).sum())} blocks differ in a field")
    assert out[:, 0].max() <= MAX_XY, out[:, 0].max()
    assert out[:, 1].max() <= MAX_Z, out[:, 1].max()


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(VIEWS))
def test_the_walk_hops_over_nothing(city, name):
    x, y, z, az, el, fov = VIEWS[name]
    off = city.state.city_tile_offset_m
    out = city.run(sweep_view(
        SIZE, camera_position=[x + off[0], y + off[1], z], azimuth=az,
        elevation=el, fov=fov), WALK).reshape(-1, 4).astype(np.float64)
    ours, plain = out[:, 0], out[:, 1]
    same = np.abs(ours - plain) <= 1e-3 + 1e-6 * np.minimum(plain, 1e6)
    share = 1.0 - same.mean()
    print(f"{name}: {share:.5%} of rays differ, up to {out[:, 2].max():.0f} "
          f"blocks a ray, {(plain < 1e30).mean():.0%} hit")
    assert (plain < 1e30).mean() > 0.3
    assert share <= 1e-4, name
