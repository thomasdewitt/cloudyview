"""web/soar/pathtracer.js against cloudyview/soar/pathtracer.py, under node.

The browser's path tracer runs the same shader as the Python host; what can
drift is what each host hands it. So this holds, byte for byte, the
parameter block (pathParams against path_params), the phase tables
(phaseBuffer from a phase package against phase_buffer) and the constants
the two share, with even levels and with uneven (whose height table
test_levels_js.py holds). No GPU, no browser: test_pathtrace_browser.py
runs the two side by side. Skips without node.
"""

import base64
import json
import os
import shutil
import subprocess
import textwrap

import numpy as np
import pytest

from cloudyview import atmosphere, radiance, scattering
from cloudyview.soar import pathtracer as pt
from cloudyview.soar import shader

from tests.conftest import REPO

PATHTRACER_JS = REPO / "web" / "soar" / "pathtracer.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def run_node(body: str, payload) -> dict:
    """Run `body` as an ES module under node with `payload` as INPUT."""
    js = (f'import * as PT from "{PATHTRACER_JS.as_uri()}";\n'
          'import { readFileSync } from "node:fs";\n'
          'const INPUT = JSON.parse(readFileSync(process.env.INPUT_FILE, '
          '"utf8"));\n' + textwrap.dedent(body))
    path = REPO / "temp" / f"pathtracer_js_{os.getpid()}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload))
    try:
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js], capture_output=True,
            text=True, cwd=REPO, env={**os.environ, "INPUT_FILE": str(path)})
    finally:
        path.unlink()
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


def test_the_constants_are_pythons():
    got = run_node("""
        console.log(JSON.stringify(Object.fromEntries(
          INPUT.map((k) => [k, PT[k]]))));
    """, ["LANE_NBYTES", "PIXEL_WORDS", "RADIANCE_UNITS",
          "SQUARE_UNITS", "STATUS_WORDS", "VIOLATION_WORDS", "STATUS_NBYTES",
          "VIOLATION_FIELDS", "WORKGROUP", "DEFAULT_LANES",
          "DEFAULT_SEA_RANGE_M", "MAX_ROUND_TICKETS", "GUIDE_ROW",
          "GUIDE_STEP_VOXELS", "PACK_SHARE", "PACK_FLOOR", "PHASE_BINS",
          "SUN_HALF_ANGLE_DEG", "LUM", "COX_MUNK",
          "SEA_TILE_SLOPE_VARIANCE", "WIND_RANGE_M_S", "SUN_IRRADIANCE",
          "PHASE_PACKAGE_SCHEMA"])
    for name, value in got.items():
        want = getattr(radiance if name == "SUN_IRRADIANCE" else pt, name)
        if isinstance(want, np.ndarray) or isinstance(want, (tuple, list)):
            want = list(np.asarray(want).tolist())
        assert value == want, name


AIRS = {
    "none": atmosphere.Air.none(),
    "hazy": atmosphere.Air(haze_dry=5e-5, relative_humidity=0.8),
    "field": atmosphere.Air(
        haze_dry=3e-5,
        relative_humidity=np.linspace(0.3, 0.99, 24).reshape(2, 3, 4)),
}

CASES = [
    # (label, path_params arguments over BASE)
    ("default", {}),
    ("tiled_sea", {"sea": True, "wind_speed": 6.5}),
    ("ice", {"ice_coalbedo": "ice"}),
    ("no_peak", {"peak_share": 0.0}),
    ("hazy", {"air": "hazy", "sea": True, "wind_speed": 1.33}),
    ("haze_field", {"air": "field", "sun_roulette": 0.0}),
    ("furnace", {"sun_irradiance": (0.0, 0.0, 0.0),
                 "escape_radiance": (1.0, 1.0, 1.0)}),
    ("odd", {"shape": (23, 19, 30), "brick": 3, "render_size": (37, 11),
             "fov": 0.15, "seed": 4294967295, "steps": 7, "walk": 1,
             "aim": 0.25, "sea_range_m": 5e4, "air_unshadowed": True,
             "sun_half_angle_deg": 0.5, "shadow_roulette": 0.0,
             "weight_roulette": 0.05}),
    # Uneven levels: the bricks' heights differ, and the nudge and the
    # guide's step follow the thinnest brick and layer.
    ("uneven", {"z_levels": (35.0 + np.cumsum(
        np.r_[10.0, 20.0 * 1.06 ** np.arange(39)])).tolist()}),
    ("uneven_odd", {"shape": (23, 19, 30), "brick": 3, "z_levels": (
        500.0 + np.cumsum(np.r_[3.0, np.linspace(6.0, 400.0, 29)])).tolist()}),
]

BASE = dict(shape=(64, 48, 40), bmin=(-3200.0, -2400.0, 35.0),
            bmax=(3200.0, 2400.0, 4035.0), brick=4, render_size=(320, 200),
            fov=60.0, liquid_coalbedo="liquid", ice_coalbedo=None,
            peak_share=scattering.PEAK_SHARE, sea=False, wind_speed=None,
            air="none", sun_irradiance=radiance.SUN_IRRADIANCE,
            escape_radiance=(0.0, 0.0, 0.0),
            sun_half_angle_deg=pt.SUN_HALF_ANGLE_DEG, shadow_roulette=0.1,
            weight_roulette=0.1, aim=0.0, sun_roulette=0.3, seed=0,
            steps=64, walk=4, sea_range_m=None, air_unshadowed=False,
            z_levels=None)


def case_arguments(extra):
    args = {**BASE, **extra}
    args["liquid_coalbedo"] = [float(v) for v in scattering.liquid().coalbedo]
    if args["ice_coalbedo"] == "ice":
        args["ice_coalbedo"] = [float(v) for v in scattering.ice().coalbedo]
    args["air"] = pt.air_numbers(AIRS[args["air"]])
    return args


CAMEL = {"render_size": "renderSize", "liquid_coalbedo": "liquidCoalbedo",
         "ice_coalbedo": "iceCoalbedo", "peak_share": "peakShare",
         "wind_speed": "windSpeed", "sun_irradiance": "sunIrradiance",
         "escape_radiance": "escapeRadiance",
         "sun_half_angle_deg": "sunHalfAngleDeg",
         "shadow_roulette": "shadowRoulette",
         "weight_roulette": "weightRoulette", "sun_roulette": "sunRoulette",
         "sea_range_m": "seaRangeM", "air_unshadowed": "airUnshadowed",
         "z_levels": "zLevels"}


def test_the_parameter_block_is_pythons():
    payload = {label: {CAMEL.get(k, k): (list(v) if isinstance(v, tuple)
                                         else v)
                       for k, v in case_arguments(extra).items()}
               for label, extra in CASES}
    got = run_node("""
        const out = {};
        const layout = PT.paramsLayout(INPUT.source);
        for (const [label, args] of Object.entries(INPUT.cases)) {
          const { params, scale } = PT.pathParams(layout, args);
          out[label] = [Buffer.from(params.buffer).toString("base64"), scale];
        }
        console.log(JSON.stringify(out));
    """, {"cases": payload, "source": shader.assemble_program("pathtrace")})
    for label, extra in CASES:
        want, scale = pt.path_params(**case_arguments(extra))
        theirs = np.frombuffer(base64.b64decode(got[label][0]), np.uint32)
        ours = want.view(np.uint32)
        bad = np.nonzero(ours != theirs)[0]
        assert bad.size == 0, (label, [(int(i), want[i],
                                        theirs.view(np.float32)[i])
                                       for i in bad])
        assert got[label][1] == scale, label


def test_the_wind_is_required_with_the_sea_in_both():
    args = {CAMEL.get(k, k): (list(v) if isinstance(v, tuple) else v)
            for k, v in case_arguments({"sea": True}).items()}
    got = run_node("""
        try { PT.pathParams(PT.paramsLayout(INPUT.source), INPUT.args);
              console.log(JSON.stringify("no error")); }
        catch (e) { console.log(JSON.stringify(String(e.message))); }
    """, {"args": args, "source": shader.assemble_program("pathtrace")})
    assert "wind speed" in got
    with pytest.raises(ValueError, match="wind speed"):
        pt.path_params(**case_arguments({"sea": True}))


@pytest.mark.parametrize("ice", [False, True])
@pytest.mark.parametrize("rests", [False, True])
def test_the_phase_buffer_is_pythons(ice, rests):
    liquid, crystals = scattering.liquid(), scattering.ice()
    share = scattering.PEAK_SHARE
    data, meta = pt.phase_package(liquid, crystals, share)
    got = run_node("""
        const data = new Float32Array(
          Buffer.from(INPUT.data, "base64").buffer.slice(0));
        const rows = PT.phaseBuffer({ meta: INPUT.meta, data },
                                    { ice: INPUT.ice, rests: INPUT.rests });
        console.log(JSON.stringify(Buffer.from(rows.buffer).toString("base64")));
    """, {"data": base64.b64encode(data.tobytes()).decode(), "meta": meta,
          "ice": ice, "rests": rests})
    want = pt.phase_buffer([
        liquid, crystals if ice else None,
        liquid.without_peak(share) if rests else None,
        crystals.without_peak(share) if ice and rests else None])
    assert base64.b64decode(got) == want.tobytes()


def test_the_shipped_phase_package_is_the_tables():
    """web/soar/phase/default is what tools/phase_package.py makes from
    phase_tables.npz today."""
    import gzip
    import json

    from cloudyview import scattering
    from cloudyview.soar.pathtracer import phase_package
    from tests.conftest import REPO
    folder = REPO / "web/soar/phase"
    data, meta = phase_package(scattering.liquid(), scattering.ice(),
                               scattering.PEAK_SHARE)
    shipped = json.loads((folder / "default.json").read_text())
    assert {k: shipped[k] for k in meta} == meta
    assert gzip.decompress((folder / shipped["file"]).read_bytes()) == data.tobytes()
