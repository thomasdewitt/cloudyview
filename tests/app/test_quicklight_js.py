"""web/soar/quicklight.js against cloudyview/soar/quicklight.py, under node:
the settings the two hosts share, the volume and multigrid's levels for a
range of fields, and every pass of a light, in order, with its groups, its
parameters and its cost. tests/renderer/test_quicklight_browser.py makes the
light in both.
"""

import shutil

import pytest

from cloudyview.soar import quicklight as ql
from tests.app.test_witness_js import WEB, run_node

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

SETTINGS = ["SIDES", "Z_MOST", "VOLUME_CELLS", "TAPS", "CLEAR_SIGMA", "ROUNDS",
            "ORDERS", "CYCLES", "COARSEST_RELAXATIONS", "DIRECTIONS", "REACH",
            "PROFILE_POINTS", "COPIES", "COLUMNS_MOST", "BUDGET_S",
            "SLOT"]

# (voxels, extent in m): a stratocumulus slab, a deep field, a long one, one
# with fewer voxels than the volume's fewest cells, and one of odd sides.
FIELDS = [((640, 640, 140), (32000.0, 32000.0, 1400.0)),
          ((256, 256, 64), (25600.0, 25600.0, 18000.0)),
          ((1500, 100, 80), (150000.0, 10000.0, 16000.0)),
          ((16, 12, 9), (1600.0, 1200.0, 900.0)),
          ((333, 97, 51), (20000.0, 7777.0, 4100.0))]


def js(body, payload):
    return run_node(f'const QL = await import("{(WEB / "quicklight.js").as_uri()}");\n'
                    + body, payload)


def test_the_settings_are_the_same():
    theirs = js("console.log(JSON.stringify(Object.fromEntries("
                "INPUT.map((n) => [n, QL[n]]))));", SETTINGS)
    for name in SETTINGS:
        ours = getattr(ql, name)
        assert theirs[name] == (list(ours) if isinstance(ours, tuple) else ours), name


def test_the_passes_are_the_same():
    asks = []
    for (shape, extent), sectors in zip(FIELDS, (48, 48, 16, 48, 16)):
        dims = ql.volume_dims(shape, extent)
        cells = [-(-n // 4) for n in shape]
        asks.append(dict(shape=shape, extent=extent, cells=cells, sectors=sectors,
                         grid=[max(round(extent[0] / 1000), 1),
                               max(round(extent[1] / 1000), 1), 17]))
        asks[-1]["ours"] = [
            [list(dims)], [list(n) for n in ql.multigrid_levels(dims)],
            [[p.entry, [*p.groups, 1, 1][:3], p.params, list(p.copies) or None]
             for p in ql._passes(dims, tuple(cells), tuple(asks[-1]["grid"]), sectors)],
            [p.cost for p in ql._passes(dims, tuple(cells),
                                        tuple(asks[-1]["grid"]), sectors)]]
    theirs = js("""
        console.log(JSON.stringify(INPUT.map((a) => {
          const dims = QL.volumeDims(a.shape, a.extent);
          const all = QL.passes(dims, a.cells, a.grid, a.sectors);
          return [[dims], QL.multigridLevels(dims),
                  all.map((p) => [p.entry, p.groups, p.params, p.copies]),
                  all.map((p) => p.cost)];
        })));""", [{k: v for k, v in a.items() if k != "ours"} for a in asks])
    for a, b in zip(asks, theirs):
        assert a["ours"][:3] == b[:3], a["shape"]
        assert a["ours"][3] == pytest.approx(b[3], rel=1e-12)
