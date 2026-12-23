"""web/soar/lightbake.js and lightmarch.js against cloudyview/soar/
lightbake.py and lightmarch.py, under node.

The browser's bake and march run the same shaders as the Python hosts;
what can drift is what each host hands them and what it makes of what they
give back. So this holds, without a GPU or a browser, the constants the
hosts share, the phase tables, the air, and the arithmetic each host does on
the CPU: the cells' volumes, the air's column and grid, its clear volumes,
the profile, the light the air scatters (J), and the cap on the march
toward the sun. test_witness_browser.py runs the two side by side on a GPU.
Skips without node.
"""

import base64
import json
import math
import os
import shutil
import subprocess
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from cloudyview import levels, scattering
from cloudyview.atmosphere import Air
from cloudyview.soar import lightbake as lb
from cloudyview.soar import lightmarch as lm
from cloudyview.soar import pathtracer as pt
from cloudyview.soar import seasky, shader

from tests.conftest import REPO
from tests.phase_package import phase_package

WEB = REPO / "web" / "soar"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def run_node(body: str, payload) -> dict:
    """Run `body` as an ES module under node, with lightbake.js as LB,
    lightmarch.js as LM, pathtracer.js as PT, seasky.js as SK and `payload`
    as INPUT."""
    js = (f'import * as LB from "{(WEB / "lightbake.js").as_uri()}";\n'
          f'import * as LM from "{(WEB / "lightmarch.js").as_uri()}";\n'
          f'import * as PT from "{(WEB / "pathtracer.js").as_uri()}";\n'
          f'import * as SK from "{(WEB / "seasky.js").as_uri()}";\n'
          'import { readFileSync } from "node:fs";\n'
          'const INPUT = JSON.parse(readFileSync(process.env.INPUT_FILE, '
          '"utf8"));\n'
          # A small Buffer is a view into node's shared pool: copy its own
          # bytes out.
          'const bytes = (s) => { const b = Buffer.from(s, "base64"); '
          'return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };\n'
          'const b64 = (s) => new Float64Array(bytes(s));\n'
          'const out = (a) => Buffer.from(a.buffer, a.byteOffset, '
          'a.byteLength).toString("base64");\n' + textwrap.dedent(body))
    path = REPO / "temp" / f"witness_js_{os.getpid()}.json"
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


def b64(array) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def unb64(text, dtype):
    return np.frombuffer(base64.b64decode(text), dtype)


def test_the_constants_are_pythons():
    bake = ["CELL_VOXELS", "LANE_NBYTES", "STATUS_NBYTES",
            "WORKGROUP", "ROW", "DEFAULT_LANES", "STEPS", "MAX_ROUND_PHOTONS",
            "PACK_SHARE", "PACK_FLOOR", "UNIT_HEADROOM", "UNIT_TARGET",
            "UNIT_CEILING", "LEVEL_DZ", "LEVELS", "LEVEL_COPIES",
            "COUNTER_HALF", "CUT_SHARE_MAX", "MU_BINS", "PHI_BINS",
            "LEVEL_TAIL",
            "LEVEL_HEADROOM_M", "GRID_M", "GRID_MAX", "GRID_HEADROOM_M",
            "GRID_CLEAR_MIN"]
    march = ["STEP_VOXELS", "TAU_DIVISOR", "NEAR_VOXELS",
             "SUB", "CUTOFF", "CLOSE_AT", "AIR_DTAU", "AIR_DZ", "PERIODIC_MAX_RANGE_M",
             "SUN_MARCH_MAX_VOXELS", "CAPPED", "BIN_POINTS", "J_MU_NODES", "J_PHI_NODES", "UP_ROWS"]
    sky = {"places": "PLACES", "azimuths": "AZIMUTHS", "rings": "RINGS",
           "rays": "RAYS", "lodDegrees": "LOD_DEGREES",
           "stepVoxels": "STEP_VOXELS", "nearVoxels": "NEAR_VOXELS",
           "plane": "PLANE", "openMargin": "OPEN_MARGIN",
           "openPlaces": "OPEN_PLACES"}
    got = run_node("""
        console.log(JSON.stringify({
          seaSky: SK.SEA_SKY, seaModes: SK.SEA_MODES,
          bake: Object.fromEntries(INPUT.bake.map((k) => [k, LB[k]])),
          march: Object.fromEntries(INPUT.march.map((k) => [k, LM[k]])),
          defaults: [LB.DEFAULT_PHOTONS, LB.DEFAULT_ROUNDS] }));
    """, {"bake": bake, "march": march})
    for module, names in ((lb, "bake"), (lm, "march")):
        for name, value in got[names].items():
            want = getattr(module, name)
            if isinstance(want, tuple):
                want = list(want)
            assert value == want, name
    assert got["seaSky"] == {k: getattr(seasky, v) for k, v in sky.items()}
    assert tuple(got["seaModes"]) == seasky.MODES
    import importlib
    witness = importlib.import_module("cloudyview.witness")
    assert got["defaults"] == [witness.DEFAULT_PHOTONS, witness.DEFAULT_ROUNDS]


# What a field is made of but droplets: (ice, rain).
MIXES = [(False, False), (True, False), (False, True), (True, True)]


@pytest.fixture(scope="module")
def package():
    data, meta = phase_package()
    return {"data": base64.b64encode(data.tobytes()).decode(), "meta": meta}


def scatterers(ice, rain):
    return (scattering.liquid(), scattering.ice() if ice else None,
            scattering.rain() if rain else None)


@pytest.mark.parametrize("ice, rain", MIXES)
def test_the_phase_tables_are_pythons(package, ice, rain):
    """The march's tables: each kind's averaged over the sun's disc, then their
    rests. The bake's are in the hash of the test below."""
    got = run_node("""
        const data = new Float32Array(
          Buffer.from(INPUT.data, "base64").buffer.slice(0));
        const pkg = { meta: INPUT.meta, data };
        console.log(JSON.stringify(out(PT.phaseBufferOf(pkg, INPUT.wanted))));
    """, {**package, "wanted": [
        f"{kind}_{table}" if there else None for table in ("disc", "rest")
        for kind, there in (("liquid", True), ("ice", ice), ("rain", rain))]})
    kinds = scatterers(ice, rain)
    half = package["meta"]["sun_half_angle_deg"]
    assert half == pt.SUN_HALF_ANGLE_DEG
    want = pt.phase_buffer(
        [p and lm.disc_averaged(p, half) for p in kinds]
        + [p and p.without_peak(scattering.PEAK_SHARE) for p in kinds])
    assert base64.b64decode(got) == want.tobytes()


@pytest.mark.parametrize("ice, rain", MIXES)
def test_the_phase_is_named_as_python_names_it(package, ice, rain):
    """describePhase is lightbake.describe_phase: a lighting made by either
    host is read by the other's march."""
    got = run_node("""
        const data = new Float32Array(
          Buffer.from(INPUT.data, "base64").buffer.slice(0));
        console.log(JSON.stringify(await LB.describePhase(
          { meta: INPUT.meta, data }, INPUT.shares)));
    """, {**package, "shares": {"ice": ice, "rain": rain}})
    assert got == lb.describe_phase(scatterers(ice, rain))


def test_a_missing_table_is_named(package):
    meta = dict(package["meta"])
    meta["tables"] = [t for t in meta["tables"] if t["name"] != "liquid_disc"]
    got = run_node("""
        try {
          PT.phaseBufferOf({ meta: INPUT.meta, data: new Float32Array(4) },
                           ["liquid_disc"]);
          console.log(JSON.stringify("no error"));
        } catch (e) { console.log(JSON.stringify(e.message)); }
    """, {"data": "", "meta": meta})
    assert 'no table "liquid_disc"' in got


def test_the_package_carries_the_asymmetry(package):
    meta = package["meta"]
    assert meta["liquid_asymmetry"] == scattering.liquid().asymmetry.tolist()
    assert meta["ice_asymmetry"] == scattering.ice().asymmetry.tolist()


RAIN_COALBEDO, RAIN_G = [1.7e-4, 2.5e-5, 1.5e-5], [0.88, 0.881, 0.883]
AIR_DESC = lb.air_description(Air(haze_dry=4e-5, relative_humidity=0.85))


@pytest.mark.parametrize("ice, rain", MIXES)
@pytest.mark.parametrize("air", [None, "profile", "grid"])
@pytest.mark.parametrize("sea", [False, True])
def test_the_march_parameters_are_pythons(ice, rain, air, sea):
    """marchParams against lightmarch.march_params, word for word, on the
    same plain numbers (odd ones, so that no word is right by accident).
    Over the sea, the light into the water comes with air and only then, in
    both; the ray on from the sea has a step of its own there, and the
    steps grow with distance."""
    down = None if air is None else [0.0123, 0.04567, 0.0789]
    args = dict(
        size=[333, 177], sub=3, seed=12345, cell_dims=[17, 13, 9],
        cell_size=[61.7, 59.3, 47.1], cell_voxels=8, tau_divisor=2,
        step_voxel=23.3, step_voxels=0.7, near_voxels=13.0, tau_steps=98765,
        sun_irradiance=[1588.0, 1859.0, 1891.0], sun_half_angle_deg=0.2665,
        sky_on=True, liquid_coalbedo=[1e-4, 3e-4, 7e-4],
        liquid_asymmetry=[0.86, 0.857, 0.853],
        ice_coalbedo=[2e-4, 5e-4, 9e-4] if ice else None,
        ice_asymmetry=[0.75, 0.76, 0.77] if ice else None, mixed=ice or rain,
        rain_coalbedo=RAIN_COALBEDO if rain else None,
        rain_asymmetry=RAIN_G if rain else None,
        through=2, sun_disc=False, beam_thinned=False,
        even_gain=0.93, first_gain=1.07,
        sea={"wind_speed": 6.3, "fov": 57.0, "down": down} if sea else None,
        on_step_voxels=2.9 if sea else None,
        lod_degrees=1.3 if sea else 0.0,
        close_at=0.0123 if sea else lm.CLOSE_AT,
        tau_lines=lm.SunLines((0.0123, -0.0456), (37, 29), 3, 17) if sea else None,
        sea_sky=({"sea_sky": 2, "sea_sky_azimuths": 32, "sea_sky_rays": 4,
                  "sea_sky_height": 602.5, "sea_sky_margin": 0.375} if sea and air else None),
        air=None if air is None else {
            "desc": AIR_DESC, "level_dz": 125.0, "levels": 97,
            "air_dtau": 0.05, "air_dz": 250.0, "grid_top": 3812.5,
            "grid": None if air == "profile" else {
                "lo": [-1234.5, -987.25], "cell": [312.5, 287.5],
                "dims": [23, 19, 31]}})
    want = lm.march_params(**args)
    js = {
        "size": args["size"], "sub": 3, "seed": 12345,
        "cellDims": args["cell_dims"], "cellSize": args["cell_size"],
        "cellVoxels": 8, "tauDivisor": 2, "stepVoxel": 23.3,
        "stepVoxels": 0.7, "nearVoxels": 13.0, "tauSteps": 98765,
        "sunIrradiance": args["sun_irradiance"], "sunHalfAngleDeg": 0.2665,
        "skyOn": True, "liquidCoalbedo": args["liquid_coalbedo"],
        "liquidAsymmetry": args["liquid_asymmetry"],
        "iceCoalbedo": args["ice_coalbedo"],
        "iceAsymmetry": args["ice_asymmetry"], "mixed": ice or rain, "through": 2,
        "rainCoalbedo": args["rain_coalbedo"],
        "rainAsymmetry": args["rain_asymmetry"],
        "sunDisc": False, "beamThinned": False,
        "evenGain": 0.93, "firstGain": 1.07,
        "peakShare": scattering.PEAK_SHARE,
        "sea": None if not sea else {"windSpeed": 6.3, "fov": 57.0,
                                     "down": down},
        "onStepVoxels": 2.9 if sea else None,
        "lodDegrees": 1.3 if sea else 0.0,
        **({"closeAt": 0.0123} if sea else {}),
        "seaSky": args["sea_sky"], 
        "tauLines": args["tau_lines"] and args["tau_lines"]._asdict(),
        "air": None if air is None else {
            "desc": AIR_DESC, "levelDz": 125.0, "levels": 97,
            "airDtau": 0.05, "airDz": 250.0, "gridTop": 3812.5,
            "grid": None if air == "profile" else {
                "lo": [-1234.5, -987.25], "cell": [312.5, 287.5],
                "dims": [23, 19, 31]}}}
    got = run_node("""
        const { source, ...args } = INPUT;
        const layout = LM.paramsLayout(source);
        const tried = (args) => { try { LM.marchParams(layout, args); return "drawn"; }
                                  catch (e) { return `refused: ${e.message}`; } };
        const wrong = args.sea && { ...args,
          sea: { ...args.sea, down: args.air ? null : [1, 2, 3] } };
        console.log(JSON.stringify({ p: out(LM.marchParams(layout, args)),
                                     wrong: wrong ? tried(wrong) : null }));
    """, {**js, "source": shader.assemble("lightmarch")})
    np.testing.assert_array_equal(unb64(got["p"], np.uint32),
                                  want.view(np.uint32))
    if sea:
        with pytest.raises(ValueError, match="light into the water"):
            lm.march_params(**{**args, "sea": {
                **args["sea"], "down": None if air else [1.0, 2.0, 3.0]}})
        assert got["wrong"].startswith("refused") and \
            "light into the water" in got["wrong"]


@pytest.mark.parametrize("ice, rain", MIXES)
@pytest.mark.parametrize("wind_speed", [None, 5.0, 11.25])
def test_the_bake_parameters_are_pythons(ice, rain, wind_speed):
    """bakeParams and roundParams against lightbake.bake_params and
    round_params, word for word: over a black floor and over the sea."""
    air = {"desc": AIR_DESC, "margin": 4321.5, "period": [25600.0, 12800.0],
           "domain_lo": [-500.25, 250.75], "level_dz": 125.0, "levels": 97,
           "grid_cell": [312.5, 287.5], "grid_dims": [23, 19, 31]}
    base = lb.bake_params(
        cell_dims=[17, 13, 9], cell_size=[61.7, 59.3, 47.1], cells=1989,
        cell_voxels=8, sun_irradiance=[1588.0, 1859.0, 1891.0],
        liquid_coalbedo=[1e-4, 3e-4, 7e-4],
        ice_coalbedo=[2e-4, 5e-4, 9e-4] if ice else None, mixed=ice or rain,
        rain_coalbedo=RAIN_COALBEDO if rain else None,
        seed=4242, band0_only=False, weight_roulette=0.125,
        sun_half_angle_deg=0.2665, sky_area=6.5536e8, sun_area=7.1e8,
        air=air, wind_speed=wind_speed)
    rounds = {k: lb.round_params(base, source=k, per_round=1 << 20,
                                 first=3 << 20, unit=3.5e-6,
                                 level_unit=1.25e-7, grid_unit=6.0e-8,
                                 steps=7)
              for k in lb.SOURCES}
    got = run_node("""
        const layout = LB.paramsLayout(INPUT.source);
        const p = LB.bakeParams(layout, INPUT.bake);
        const rounds = INPUT.sources.map((source) => out(LB.roundParams(
          layout, p.slice(), { source, ...INPUT.round })));
        console.log(JSON.stringify({ rounds }));
    """, {"bake": {
        "cellDims": [17, 13, 9], "cellSize": [61.7, 59.3, 47.1],
        "cells": 1989, "cellVoxels": 8,
        "sunIrradiance": [1588.0, 1859.0, 1891.0],
        "liquidCoalbedo": [1e-4, 3e-4, 7e-4],
        "iceCoalbedo": [2e-4, 5e-4, 9e-4] if ice else None, "mixed": ice or rain,
        "rainCoalbedo": RAIN_COALBEDO if rain else None,
        "seed": 4242, "weightRoulette": 0.125, "sunHalfAngleDeg": 0.2665,
        "skyArea": 6.5536e8, "sunArea": 7.1e8, "air": AIR_DESC,
        "margin": 4321.5, "period": [25600.0, 12800.0],
        "domainLo": [-500.25, 250.75], "levelDz": 125.0, "levels": 97,
        "gridCell": [312.5, 287.5], "gridDims": [23, 19, 31],
        "windSpeed": wind_speed},
        "sources": list(range(len(lb.SOURCES))),
        "round": {"perRound": 1 << 20, "first": 3 << 20, "unit": 3.5e-6,
                  "levelUnit": 1.25e-7, "gridUnit": 6.0e-8, "steps": 7},
        "source": shader.assemble("lightbake")})
    for k, words in zip(lb.SOURCES, got["rounds"]):
        np.testing.assert_array_equal(unb64(words, np.uint32),
                                      rounds[k].view(np.uint32), err_msg=k)


@pytest.mark.parametrize("haze_dry, rh", [(5e-5, 0.8), (0.0, 0.0),
                                          (3e-5, 0.97)])
def test_the_air_is_pythons(haze_dry, rh):
    got = run_node("""
        console.log(JSON.stringify(LB.witnessAir(INPUT)));
    """, {"hazeDry": haze_dry, "relativeHumidity": rh})
    assert got == lb.air_description(Air(haze_dry=haze_dry,
                                         relative_humidity=rh))


def test_the_dot_and_round_are_numpys():
    rng = np.random.default_rng(0)
    vectors = rng.uniform(0.0, 3000.0, (200, 3))
    halves = [0.5, 1.5, 2.5, 3.5, 10.5, 2.4999999999999996, 7.0, 2.6]
    got = run_node("""
        const L = [0.2126, 0.7152, 0.0722];
        console.log(JSON.stringify({
          dots: INPUT.vectors.map((v) => LB.dot3(v, L)),
          rounds: INPUT.halves.map(LB.roundHalfEven) }));
    """, {"vectors": vectors.tolist(), "halves": halves})
    want = [float(np.asarray(v) @ lb.LUM) for v in vectors]
    assert got["dots"] == want
    assert got["rounds"] == [round(v) for v in halves]


def fake_baker(shape, bmin, bmax, z_levels=None, periodic=False,
               majorants=None):
    """A stand-in LightBaker for its CPU methods: no GPU."""
    voxel = tuple((b - a) / n for a, b, n in zip(bmin, bmax, shape))
    field = SimpleNamespace(shape=shape, bmin=tuple(bmin), bmax=tuple(bmax),
                            voxel=voxel, periodic=periodic,
                            z_levels=None, uneven=False)
    if z_levels is not None:
        field.z_levels = np.asarray(z_levels, np.float64)
        field.uneven = True
    # The march's step and the least of it, as lightbake.py has them.
    field.step_voxel = min(voxel[:2] if field.uneven else voxel)
    field.finest = (min(1.0, lm.levels.thinnest(field.z_levels) / field.step_voxel)
                    if field.uneven else 1.0)
    field.cell_faces_z = lambda per, count: lb.FieldOnDevice.cell_faces_z(
        field, per, count)
    c = lb.CELL_VOXELS
    dims = tuple(-(-n // c) for n in shape)
    return SimpleNamespace(
        field=field, cell_voxels=c, cell_dims=dims,
        cells=int(np.prod(dims)), cell_size=tuple(v * c for v in voxel),
        majorants=lambda: majorants.reshape(dims))


def uneven_levels():
    z = 410.0 + np.cumsum(np.r_[0.0, 20.0 * 1.095 ** np.arange(23)])
    return z, z[0] - 0.5 * (z[1] - z[0]), z[-1] + 0.5 * (z[-1] - z[-2])


FIELDS = {
    "even": dict(shape=(34, 24, 18), bmin=[0.0, 0.0, 500.0],
                 bmax=[3400.0, 2400.0, 2300.0], z_levels=None),
    "uneven": dict(shape=(32, 32, 24), bmin=[0.0, 0.0, uneven_levels()[1]],
                   bmax=[3200.0, 3200.0, uneven_levels()[2]],
                   z_levels=uneven_levels()[0].tolist()),
}


@pytest.mark.parametrize("name", list(FIELDS))
def test_the_cells_and_the_air_grid_are_pythons(name):
    """Cell volumes, the column and its grid, and the grid's clear volumes,
    from majorants with cloud in some cells."""
    f = FIELDS[name]
    dims = tuple(-(-n // lb.CELL_VOXELS) for n in f["shape"])
    rng = np.random.default_rng(1)
    majorants = np.where(rng.uniform(size=dims) < 0.3,
                         rng.uniform(1e-3, 1e-2, dims), -1.0).astype(np.float32)
    sun = (160.0, 30.0)
    margin = f["bmax"][2] / math.tan(math.radians(sun[1]))
    got = run_node("""
        const f = INPUT.field;
        const geom = LB.cellGeometry({ shape: f.shape, bmin: f.bmin, bmax: f.bmax,
                                       periodic: false });
        const field = { bmin: f.bmin, bmax: f.bmax, zLevels: f.z_levels };
        const col = LB.airColumn({ bmin: f.bmin, bmax: f.bmax, periodic: false,
                                   margin: INPUT.margin, sunAzimuth: INPUT.sun[0],
                                   sunElevation: INPUT.sun[1] });
        const maj = new Float32Array(bytes(INPUT.majorants));
        const clear = LB.gridClear(field, geom, maj, {
          gridDims: col.gridDims, gridCell: col.gridCell,
          domainLo: col.domainLo, levelDz: LB.LEVEL_DZ });
        console.log(JSON.stringify({
          geom, volumes: out(LB.cellVolumes(field, geom)),
          col, clear: out(clear) }));
    """, {"field": f, "margin": margin, "sun": sun,
          "majorants": b64(majorants)})
    fake = fake_baker(f["shape"], f["bmin"], f["bmax"], f["z_levels"],
                      majorants=majorants)
    assert got["geom"]["cellDims"] == list(fake.cell_dims)
    assert got["geom"]["cellSize"] == list(fake.cell_size)
    np.testing.assert_array_equal(unb64(got["volumes"], np.float64),
                                  lb.LightBaker.cell_volumes(fake).reshape(-1))
    # The column, as LightBaker.bake makes it.
    ext = np.subtract(f["bmax"], f["bmin"])
    toward = lb.sun_direction(*sun)
    period = ext[:2] + 2.0 * margin
    grid_xy = [int(min(max(round(v / lb.GRID_M), 1), lb.GRID_MAX))
               for v in period]
    grid_cell = period / np.asarray(grid_xy)
    grid_dims = (*grid_xy, int(min(lb.LEVELS, math.ceil(
        (f["bmax"][2] + lb.GRID_HEADROOM_M) / lb.LEVEL_DZ))))
    col = got["col"]
    assert col["period"] == period.tolist()
    assert col["domainLo"] == (np.asarray(f["bmin"][:2]) - margin).tolist()
    assert col["sunArea"] == float(period[0] * period[1] * toward[2])
    assert col["gridCell"] == grid_cell.tolist()
    assert col["gridDims"] == list(grid_dims)
    want = lb.LightBaker._grid_clear(
        fake, grid_dims, grid_cell, np.asarray(f["bmin"][:2]) - margin,
        lb.LEVEL_DZ).reshape(-1)
    # Python sums the overlaps in float32 at one step; this host in float64.
    np.testing.assert_allclose(unb64(got["clear"], np.float64), want,
                               rtol=1e-6, atol=1e-6 * want.max())


def test_the_profile_is_pythons():
    rng = np.random.default_rng(2)
    levels, rounds = 12, 5
    words = 3 * levels * lb.MU_BINS * lb.PHI_BINS + lb.LEVEL_TAIL
    rows = np.floor(rng.uniform(0, 2e6, (rounds, words))) / 37.25
    period = (9000.0, 7000.0)
    got = run_node("""
        const rows = INPUT.rows.map(b64);
        const p = LB.profileOf(rows, { levels: INPUT.levels, levelDz: 250.0,
                                       perWeight: INPUT.perWeight,
                                       period: INPUT.period });
        console.log(JSON.stringify({ profile: out(p.profile),
                                     se: out(p.profileSe),
                                     radiance: out(p.profileRadiance),
                                     leaving: p.leaving }));
    """, {"rows": [b64(r) for r in rows], "levels": levels,
          "perWeight": 0.31, "period": period})
    mean, se, radiance, leaving = lb.LightBaker._profile(
        rows, levels, 250.0, 0.31, period)
    np.testing.assert_array_equal(unb64(got["radiance"], np.float32),
                                  radiance.reshape(-1))
    np.testing.assert_allclose(unb64(got["profile"], np.float32),
                               mean.reshape(-1), rtol=2e-7)
    np.testing.assert_allclose(unb64(got["se"], np.float32), se, rtol=1e-6)
    assert got["leaving"] == leaving


def test_the_airs_light_is_pythons():
    rng = np.random.default_rng(3)
    levels = 6
    radiance = rng.uniform(0.0, 3.0, (levels, lb.MU_BINS, lb.PHI_BINS, 3))
    got = run_node("""
        const [m, h] = LM.airScattered(b64(INPUT.radiance), INPUT.levels, 0.7);
        console.log(JSON.stringify([out(m), out(h)]));
    """, {"radiance": b64(radiance), "levels": levels})
    want = lm.air_scattered(radiance, 0.7)
    for theirs, ours in zip(got, want):
        np.testing.assert_allclose(unb64(theirs, np.float64), ours.reshape(-1),
                                   rtol=1e-12)
        # As the texture holds them: the same halves.
        np.testing.assert_array_equal(
            unb64(theirs, np.float64).astype(np.float16),
            ours.reshape(-1).astype(np.float16))


@pytest.mark.parametrize("name", list(FIELDS))
@pytest.mark.parametrize("periodic", [False, True])
def test_the_cap_toward_the_sun_is_pythons(name, periodic):
    f = FIELDS[name]
    fake = fake_baker(f["shape"], f["bmin"], f["bmax"], f["z_levels"],
                      periodic=periodic)
    got = run_node("""
        const f = INPUT.field;
        console.log(JSON.stringify(INPUT.steps.map((s) => LM.tauSteps({
          bmin: f.bmin, bmax: f.bmax, periodic: INPUT.periodic,
          sunElevation: 3.0, stepVoxel: INPUT.stepVoxel, finest: INPUT.finest, stepVoxels: s,
          cellSize: INPUT.cellSize, cellVoxels: 4, zLevels: f.z_levels }))));
    """, {"field": f, "periodic": periodic, "steps": [0.5, 0.25, 1.0],
          "stepVoxel": fake.field.step_voxel, "finest": fake.field.finest,
          "cellSize": fake.cell_size})
    marcher = SimpleNamespace(field=fake.field, baker=fake,
                              light=SimpleNamespace(sun_elevation=3.0))
    assert got == [lm.LightMarcher._tau_steps(marcher, s)
                   for s in (0.5, 0.25, 1.0)]


SUNS = [(100.0, 51.5), (277.0, 2.0), (0.0, 89.9), (45.0, 0.05), (180.0, 90.0)]


@pytest.mark.parametrize("name", list(FIELDS))
@pytest.mark.parametrize("periodic", [False, True])
def test_the_longest_path_toward_the_sun_is_pythons(name, periodic):
    """sunPathVoxels against LightMarcher.sun_path_voxels, for suns high,
    low, straight up and along an axis, tiled or not, on even and uneven
    levels."""
    f = FIELDS[name]
    fake = fake_baker(f["shape"], f["bmin"], f["bmax"], f["z_levels"],
                      periodic=periodic)
    got = run_node("""
        const f = INPUT.field;
        console.log(JSON.stringify(INPUT.suns.map(([az, el]) => LM.sunPathVoxels({
          bmin: f.bmin, bmax: f.bmax, periodic: INPUT.periodic, sunAzimuth: az,
          sunElevation: el, stepVoxel: INPUT.stepVoxel, finest: INPUT.finest }))));
    """, {"field": f, "periodic": periodic, "suns": SUNS,
          "stepVoxel": fake.field.step_voxel, "finest": fake.field.finest})
    want = [lm.LightMarcher.sun_path_voxels(SimpleNamespace(
        field=fake.field, light=SimpleNamespace(sun_azimuth=az, sun_elevation=el)))
        for az, el in SUNS]
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_march_on_screen_is_never_direct():
    """The screen's programs hold no march to the sun from every point
    (DIRECT_TAU): asked for one, screenParams says so."""
    got = run_node("""
        const said = [{ directTau: true }, {}].map((opts) => {
          const m = { floorWind: null, params: () => "drawn" };
          try { return LM.LightMarcher.prototype.screenParams.call(m, 64, opts); }
          catch (err) { return err.message; }
        });
        console.log(JSON.stringify(said));
    """, {})
    assert "directTau is for render()" in got[0] and got[1] == "drawn"


def test_no_march_toward_the_sun_past_its_bound_in_the_browser():
    """As lightmarch.py's render: a march all the way, or a near march, past
    SUN_MARCH_MAX_VOXELS is refused, in params, which the app's frame and
    render both go through, and names what to do instead; the app's own
    near march of 16 is not. Python's test's field: tiled, 3.2 km thick
    under a sun 2 degrees up, 25 m voxels, is 3,668 voxels."""
    got = run_node("""
        const reach = LM.sunPathVoxels({ bmin: [0, 0, 0], bmax: [400, 400, 3200],
          periodic: true, sunAzimuth: 277, sunElevation: 2, stepVoxel: 25, finest: 1 });
        const tries = [{ directTau: true }, { nearVoxels: LM.SUN_MARCH_MAX_VOXELS + 1 },
                       { nearVoxels: 16 }, { directTau: true, short: true },
                       { nearVoxels: 1e6, short: true }];
        const said = tries.map(({ short, ...opts }) => {
          // A stand-in marcher: the bound is checked before anything else.
          const m = { field: {}, light: {}, sunPathVoxels: () => short ? 1999 : reach };
          try { LM.LightMarcher.prototype.params.call(m, [16, 16], opts); return null; }
          catch (err) { return err.message; }
        });
        console.log(JSON.stringify({ reach, said }));
    """, {})
    assert got["reach"] == pytest.approx(
        3200.0 / math.sin(math.radians(2.0)) / 25.0, rel=1e-12)
    refused = [m for m in got["said"] if m and "SUN_MARCH_MAX_VOXELS" in m]
    assert len(refused) == 2
    assert all("nearVoxels = 128" in m and "tauDivisor: 1" in m for m in refused)
    assert "march 3668 voxels" in refused[0] and "march 2001 voxels" in refused[1]
    # Within the bound, params goes on (and the stand-in fails further on).
    assert all(m is None or "SUN_MARCH_MAX_VOXELS" not in m
               for m in got["said"][2:])


def stand_in_light(*, periodic=False, ice=True, wind_speed=None):
    """A BakedLight of random numbers in air, as a bake would give one: for
    the file's tests, which need no GPU. Over a black floor, or the sea at
    `wind_speed`."""
    from cloudyview.soar.lightbake import BakedLight
    rng = np.random.default_rng(5)
    cells, levels, grid = (5, 4, 3), 7, (6, 5, 9)
    return BakedLight(
        sun=rng.uniform(0.0, 900.0, (*cells, 3)).astype(np.float32),
        sun_se=np.zeros((*cells, 3), np.float32), sky=None, sky_se=None,
        complete=np.ones(cells, bool), cell_voxels=4, shape=(20, 16, 12),
        bmin=(0.0, -5.0, 25.0), bmax=(2000.0, 1595.0, 1225.0),
        periodic=periodic, fingerprint="f" * 64, sun_azimuth=100.0,
        sun_elevation=51.5, sun_half_angle_deg=0.2665,
        sun_irradiance=(1800.0, 1900.0, 1700.0), sky_fingerprint=None,
        phase="a" * 64, photons={"sun": 1 << 20},
        stats={"sun": {"photons": 1 << 20, "rounds": 8}, "seed": 3},
        ice=("plates", "rough") if ice else None,
        air=lb.air_description(Air(haze_dry=4e-5, relative_humidity=0.7)),
        margin=None if periodic else 1500.0, level_dz=250.0,
        profile=rng.uniform(0.0, 1500.0, (levels, 3)),
        profile_se=np.zeros(levels),
        profile_radiance=rng.uniform(0.0, 200.0, (levels, lb.MU_BINS,
                                                  lb.PHI_BINS, 3)),
        air_grid=rng.uniform(0.0, 1500.0, (*grid, 3)).astype(np.float32),
        air_grid_se=np.zeros(grid, np.float32),
        air_grid_cell=(1000.0, 1000.0), air_grid_lo=(-1500.0, -1505.0),
        wind_speed=wind_speed)


DEMO = {"id": "stand-in",
        "volume": {"file": "volume.bin.gz", "bytes": 1234,
                   "bytes_uncompressed": 20 * 16 * 12 * 2,
                   "crc32": 3735928559},
        "ice": {"file": "ice.bin.gz", "bytes": 99,
                "bytes_uncompressed": 20 * 16 * 12, "crc32": 12345}}


def test_the_light_into_the_water_is_pythons():
    """lightmarch.js fresnel, seaDownWeights and seaDown against
    lightmarch.py's: the weights to 1e-14, and the words the march gets
    (float32) to the bit."""
    rng = np.random.default_rng(5)
    radiance = rng.uniform(0.0, 3.0, (6, lb.MU_BINS, lb.PHI_BINS, 3))
    cosines = np.r_[-0.5, 0.0, 1e-9, rng.uniform(0.0, 1.0, 37), 1.0, 1.5]
    got = run_node("""
        console.log(JSON.stringify({
          fresnel: out(Float64Array.from(INPUT.cosines, (c) => LM.fresnel(c))),
          weights: out(LM.seaDownWeights(INPUT.muBins)),
          down: LM.seaDown(b64(INPUT.radiance)) }));
    """, {"radiance": b64(radiance), "cosines": cosines.tolist(),
          "muBins": lb.MU_BINS})
    np.testing.assert_allclose(unb64(got["fresnel"], np.float64),
                               lm.fresnel(cosines), rtol=1e-14, atol=0)
    np.testing.assert_allclose(unb64(got["weights"], np.float64),
                               lm.sea_down_weights(lb.MU_BINS), rtol=1e-14,
                               atol=0)
    want = lm.sea_down(radiance)
    np.testing.assert_allclose(got["down"], want, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(
        np.asarray(got["down"], np.float32).view(np.uint32),
        want.astype(np.float32).view(np.uint32))


@pytest.mark.parametrize("wind_speed", [None, 5.0])
def test_a_light_file_reads_back_in_both_hosts(tmp_path, wind_speed):
    """The arrays to the bit, and what the light was made for, its floor
    among it."""
    from cloudyview.soar import lightfile
    light = stand_in_light(wind_speed=wind_speed)
    block = lightfile.write_light(tmp_path / "light.bin.gz", light, demo=DEMO)
    packed = (tmp_path / "light.bin.gz").read_bytes()
    assert block["bytes"] == len(packed)
    header, arrays = lightfile.read_light(tmp_path / "light.bin.gz")
    want = lightfile.march_arrays(light)
    for name, values in want.items():
        np.testing.assert_array_equal(arrays[name], values)
        assert arrays[name].dtype == values.dtype
    got = run_node("""
        import("node:zlib").then(({ gunzipSync }) => {
          const raw = gunzipSync(Buffer.from(INPUT.packed, "base64"));
          return import(INPUT.lightfile).then((LF) => {
            const l = LF.parseLight(new Uint8Array(raw));
            const { flux, j, grid, profile, header, ...rest } = l;
            console.log(JSON.stringify({ rest, sections: {
              flux: out(flux), j: out(j), grid: out(grid),
              profile: out(profile) } }));
          });
        });
    """, {"packed": base64.b64encode(packed).decode(),
          "lightfile": (WEB / "lightfile.js").as_uri()})
    for name, values in want.items():
        dtype = np.uint16 if values.dtype == np.float16 else values.dtype
        np.testing.assert_array_equal(
            unb64(got["sections"][name], dtype),
            values.reshape(-1).view(dtype))
    rest = got["rest"]
    assert rest["shape"] == list(light.shape)
    assert rest["cellDims"] == list(light.sun.shape[:3])
    assert rest["levels"] == light.profile.shape[0]
    assert rest["airGridDims"] == list(light.air_grid.shape[:3])
    assert rest["air"] == light.air
    assert rest["floor"] == ({"kind": "black"} if wind_speed is None else
                             {"kind": "sea", "wind_speed": wind_speed})
    assert header["floor"] == rest["floor"]
    # The light into the water, which the file cannot make again: float64.
    assert rest["seaDown"] == header["sea_down"] == [
        float(v) for v in lm.sea_down(light.profile_radiance)]
    assert (rest["photons"], rest["rounds"], rest["seed"]) == (1 << 20, 8, 3)
    assert (rest["hasIce"], rest["hasRain"]) == (True, False)
    assert rest["demo"] == DEMO


@pytest.mark.parametrize("change, why", [
    (None, None),
    (("volume", "bytes", 1235), "volume file"),
    (("ice", None, None), "ice"),
    (("rain", {"file": "rain.bin.gz"}, None), "rain"),
    (("trailer", "volume", 1), "volume CRC-32"),
    (("periodic", None, True), "tiling"),
    # Even heights say what the box says already; others are another field's.
    (("volume", "z_levels", "even"), None),
    (("volume", "z_levels", "uneven"), "levels"),
    # A demo stored as bricks, whose field is the atlas's file: right, and a
    # lighting made when the demo was one volume.
    (("bricks", "file", "volume.bin.gz"), None),
    (("bricks", "file", "bricks.bin.gz"), "volume file"),
])
def test_a_light_names_its_demo(tmp_path, change, why):
    """requireDemo: the field and the demo's files, sizes and CRC-32s."""
    from cloudyview.soar import lightfile
    light = stand_in_light()
    lightfile.write_light(tmp_path / "light.bin.gz", light, demo=DEMO)
    meta = {"periodic": False,
            "volume": {"shape_xyz": list(light.shape),
                       "bmin": list(light.bmin), "bmax": list(light.bmax),
                       **{k: DEMO["volume"][k] for k in
                          ("file", "bytes", "bytes_uncompressed")}},
            "ice": {k: DEMO["ice"][k] for k in
                    ("file", "bytes", "bytes_uncompressed")}}
    trailers = {"volume": {"bytes": 1234, "crc32": 3735928559},
                "ice": None}
    if change is not None:
        key, field, value = change
        if key == "trailer":
            trailers["volume"]["crc32"] += value
        elif key == "bricks":
            volume = meta["volume"]
            volume["bricks"] = {
                k: volume.pop(k)
                for k in ("file", "bytes", "bytes_uncompressed")}
            volume["bricks"][field] = value
        elif key == "periodic":
            meta["periodic"] = value
        elif field == "z_levels":
            n = light.shape[2]
            z = levels.even_levels(n, light.bmin[2], light.bmax[2])
            meta["volume"]["z_levels"] = [
                float(v) + (value == "uneven" and k == n // 2)
                * 0.3 * (z[1] - z[0]) for k, v in enumerate(z)]
        elif value is None:
            meta[key] = field
        else:
            meta[key][field] = value
    got = run_node("""
        import("node:zlib").then(({ gunzipSync }) => import(INPUT.lightfile)
          .then((LF) => {
            const l = LF.parseLight(new Uint8Array(gunzipSync(
              Buffer.from(INPUT.packed, "base64"))));
            try {
              LF.requireDemo(l, INPUT.meta, INPUT.trailers);
              console.log(JSON.stringify(null));
            } catch (e) { console.log(JSON.stringify(e.message)); }
          }));
    """, {"packed": base64.b64encode(
              (tmp_path / "light.bin.gz").read_bytes()).decode(),
          "lightfile": (WEB / "lightfile.js").as_uri(), "meta": meta,
          "trailers": trailers})
    if why is None:
        assert got is None
    else:
        assert got is not None and why in got and "another version" in got


def test_a_gzip_files_trailer_is_read_off_the_wire(tmp_path):
    """gzipTrailerTap sees what lightfile.gzip_trailer reads from the file's
    end, with the bytes coming in pieces, and passes them on whole."""
    import gzip
    from cloudyview.soar import lightfile
    raw = np.random.default_rng(3).integers(0, 40, 300_000, np.uint8).tobytes()
    path = tmp_path / "volume.bin.gz"
    path.write_bytes(gzip.compress(raw, mtime=0))
    got = run_node("""
        const LF = await import(INPUT.lightfile);
        const file = new Uint8Array(bytes(INPUT.file));
        const tap = LF.gzipTrailerTap();
        let at = 0;
        const source = new ReadableStream({ pull(c) {
          if (at >= file.length) { c.close(); return; }
          c.enqueue(file.slice(at, at + 7001)); at += 7001; } });
        const inflated = new Uint8Array(await new Response(source
          .pipeThrough(tap.stream).pipeThrough(new DecompressionStream("gzip")))
          .arrayBuffer());
        console.log(JSON.stringify({ length: inflated.length, trailer: tap.trailer() }));
    """, {"file": base64.b64encode(path.read_bytes()).decode(),
          "lightfile": (WEB / "lightfile.js").as_uri()})
    assert got["length"] == len(raw)
    assert got["trailer"] == lightfile.gzip_trailer(path)


def test_a_demo_names_its_lightings(tmp_path):
    """demoLights: write_light's block as meta.json's "lights" carries it,
    none for a demo without, and a refusal for a format it does not read, or
    where only one of the lighting and the field has ice."""
    from cloudyview.soar import lightfile
    block = lightfile.write_light(tmp_path / "light.bin.gz", stand_in_light(),
                                  demo=DEMO)
    got = run_node("""
        const LF = await import(INPUT.lightfile);
        const tried = (meta) => {
          try { return LF.demoLights(meta); } catch (e) { return e.message; } };
        const ice = { file: "ice.bin.gz" };
        const { ice: kind, ...iceless } = INPUT.block;
        console.log(JSON.stringify([tried({}), tried({ ice, lights: [INPUT.block] }),
          tried({ ice, lights: [{ ...INPUT.block, format: "cloudyview.witness.light.2" }] }),
          tried({ ice, lights: [{ ...INPUT.block, compression: "zstd" }] }),
          tried({ ice, lights: [iceless] }), tried({ lights: [INPUT.block] }),
          tried({ lights: [iceless] })]));
    """, {"block": block, "lightfile": (WEB / "lightfile.js").as_uri()})
    assert got[0] == [] and got[1] == [block]
    assert "cloudyview.witness.light.2" in got[2] and "gzip" in got[3]
    assert "ice crystals" in got[4] and "ice crystals" in got[5]
    assert [set(b) for b in got[6]] == [set(block) - {"ice"}]


def test_the_address_says_which_renderer():
    """?renderer=glimpse|witness, or null where it does not say, which is the
    mode's to answer (test_renderer_by_mode.py); anything else is refused,
    not flown as one of them."""
    got = run_node("""
        const W = await import(INPUT.witnessing);
        const K = await import(INPUT.constants);
        const tried = (q) => { try { return W.wantedRenderer(q); }
                               catch (e) { return `refused: ${e.message}`; } };
        console.log(JSON.stringify([K.DEFAULT_RENDERER, tried(""),
          tried("?renderer=witness"), tried("?renderer=glimpse"),
          tried("?renderer=behold")]));
    """, {"witnessing": (WEB / "viewer" / "witnessing.js").as_uri(),
          "constants": (WEB / "constants.js").as_uri()})
    default, *asked = got
    assert default in ("glimpse", "witness")
    assert asked[:3] == [None, "witness", "glimpse"]
    assert asked[3].startswith("refused") and "behold" in asked[3]


def test_the_page_says_which_floor():
    """?witnessFloor=sea|black, else the sea; anything else is refused."""
    got = run_node("""
        const W = await import(INPUT.witnessing);
        const tried = (q) => { try { return W.wantedWitnessFloor(q); }
                               catch (e) { return `refused: ${e.message}`; } };
        console.log(JSON.stringify([tried(""), tried("?witnessFloor=black"),
          tried("?witnessFloor=sea"), tried("?witnessFloor=land")]));
    """, {"witnessing": (WEB / "viewer" / "witnessing.js").as_uri()})
    assert got[:3] == ["sea", "black", "sea"]
    assert got[3].startswith("refused") and "land" in got[3]


def test_a_new_sun_is_lit_as_the_case_was():
    """The sun screen's lighting (witnessscreen.js lightingRecipe) changes
    the sun, the photons and the air's dry haze, the reader's, and nothing
    else: the humidity, levels, rounds, seed and the sun's irradiance of the
    lighting held, whose air is made again by this page and held to it. The ice
    crystals are the reader's, and have to be said, null for a field with none.
    Without one, what cloudyview.witness's bake_volume takes. The clear air
    about an untiled field follows the sun as bake_volume sets it; a tiled
    one has none. A sun on or below the horizon, a lighting whose air this
    page makes differently, no dry haze, and photons that are not a whole
    number of rounds are refused."""
    from cloudyview import scene as cv_scene
    from cloudyview.witness import DEFAULT_ROUNDS
    from cloudyview.radiance import SUN_IRRADIANCE

    air = Air(haze_dry=7e-5, relative_humidity=0.6)
    like_air = lb.air_description(air)
    like = {"air": like_air, "levelDz": 125.0, "levels": 320,
            "photons": 1 << 24, "rounds": 4, "seed": 3,
            "sunIrradiance": [1500.0, 1800.0, 1900.0]}
    bmax = [20475.0, 20475.0, 3875.0]
    got = run_node("""
        const S = await import(INPUT.screen);
        const plates = { habit: "plate", roughness: "smooth" };
        const tried = (args) => {
          try { return S.lightingRecipe({ crystals: plates, ...args }); }
          catch (e) { return `refused: ${e.message}`; } };
        const sun = { azimuth: 250.0, elevation: 30.0 };
        const off = { ...INPUT.like, air: { ...INPUT.like.air, haze: 1e-4 } };
        const sea = S.witnessWind("sea");
        console.log(JSON.stringify({
          like: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                        photons: 1_000_000, hazeDry: 7e-5, like: INPUT.like }),
          hazier: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                          photons: 1_000_000, hazeDry: 1.25e-4, like: INPUT.like }),
          open: tried({ sun, periodic: false, bmax: INPUT.bmax, windSpeed: sea,
                        photons: 1_000_000, hazeDry: 7e-5, like: INPUT.like }),
          none: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: null,
                        photons: 100_000_000, hazeDry: INPUT.defaultHaze }),
          low: tried({ sun: { azimuth: 0, elevation: 0 }, periodic: true,
                       bmax: INPUT.bmax, windSpeed: sea, photons: 1_000_000,
                       hazeDry: 7e-5 }),
          off: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                       photons: 1_000_000, hazeDry: 7e-5, like: off }),
          hazeless: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                            photons: 1_000_000, like: INPUT.like }),
          floorless: tried({ sun, periodic: true, bmax: INPUT.bmax,
                             photons: 1_000_000, hazeDry: 7e-5 }),
          photonless: tried({ sun, periodic: true, bmax: INPUT.bmax,
                              windSpeed: sea, hazeDry: 7e-5 }),
          uneven: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                          photons: 1_000_002, hazeDry: 7e-5, like: INPUT.like }),
          iceless: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                           photons: 1_000_000, hazeDry: 7e-5, crystals: null }),
          unsaid: tried({ sun, periodic: true, bmax: INPUT.bmax, windSpeed: sea,
                          photons: 1_000_000, hazeDry: 7e-5, crystals: undefined }),
        }));
    """, {"screen": (WEB / "witnessscreen.js").as_uri(), "like": like,
          "bmax": bmax, "defaultHaze": cv_scene.DEFAULT_HAZE})
    r = got["like"]
    assert (r["sunAzimuth"], r["sunElevation"]) == (250.0, 30.0)
    # Over the floor witness draws: the sea at behold's default wind.
    assert r["windSpeed"] == cv_scene.DEFAULT_WIND_SPEED
    assert got["none"]["windSpeed"] is None
    assert got["floorless"].startswith("refused") and "floor" in got["floorless"]
    assert r["air"] == like_air
    assert r["crystals"] == {"habit": "plate", "roughness": "smooth"}
    assert got["iceless"]["crystals"] is None
    assert got["unsaid"].startswith("refused") and "crystals" in got["unsaid"]
    # Another dry haze, at the held lighting's humidity.
    assert got["hazier"]["air"] == lb.air_description(
        Air(haze_dry=1.25e-4, relative_humidity=0.6))
    assert got["hazeless"].startswith("refused") and "haze_dry" in got["hazeless"]
    assert r["margin"] == 0.0
    for key in ("levelDz", "levels", "rounds", "seed", "sunIrradiance"):
        assert r[key] == like[key], key
    assert r["photons"] == 1_000_000
    # bake_volume's margin: as far as the box's top casts its shadow.
    assert got["open"]["margin"] == pytest.approx(
        bmax[2] / math.tan(math.radians(30.0)), rel=1e-15)
    n = got["none"]
    assert n["air"] == lb.air_description(Air(
        haze_dry=cv_scene.DEFAULT_HAZE,
        relative_humidity=cv_scene.DEFAULT_RELATIVE_HUMIDITY))
    assert (n["photons"], n["rounds"], n["seed"]) == (
        100_000_000, DEFAULT_ROUNDS, 0)
    assert (n["levelDz"], n["levels"]) == (lb.LEVEL_DZ, lb.LEVELS)
    assert n["sunIrradiance"] == list(SUN_IRRADIANCE)
    assert got["low"].startswith("refused") and "horizon" in got["low"]
    assert got["off"].startswith("refused") and "air" in got["off"]
    # 1,000,002 is not a whole number of the lighting held's 4 rounds.
    for key in ("photonless", "uneven"):
        assert got[key].startswith("refused") and "rounds" in got[key], key


def test_the_sun_screen_offers_one_ten_and_a_hundred_million_photons():
    """witnessscreen.js PHOTON_CHOICES: exactly a million, ten million and a
    hundred million, each a whole number of the default rounds; the default
    both hosts bake with is the middle one, and the demos' ready-made
    lightings are made at the top one (tools/demo_light.py)."""
    import importlib.util
    from cloudyview.witness import DEFAULT_PHOTONS, DEFAULT_ROUNDS

    got = run_node("""
        const S = await import(INPUT.screen);
        console.log(JSON.stringify(S.PHOTON_CHOICES));
    """, {"screen": (WEB / "witnessscreen.js").as_uri()})
    assert got == [1_000_000, 10_000_000, 100_000_000]
    assert all(n % DEFAULT_ROUNDS == 0 for n in got)
    assert DEFAULT_PHOTONS == got[1]
    spec = importlib.util.spec_from_file_location(
        "demo_light", REPO / "tools" / "demo_light.py")
    demo_light = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_light)
    assert demo_light.DEMO_PHOTONS == got[2]


def test_the_wait_is_never_promised_short():
    """witnessscreen.js lightingWait, the sun screen's wait for a count of
    photons from the case's computations here. None: nothing said. A count
    computed: its mean time, "about". One count only: its time for fewer
    photons, and for more its time outside the walk with the walk scaled,
    "at most". Between two counts: the lesser of those, "at most". Beyond
    them: the line through the two nearest, "about", never under the time
    outside the walk. The times measured on congestus
    (benchmarking/2026-12-17-browser-lighting/results.md) are never
    promised short. Times that fall with more photons, as where the first
    computation waited for the shaders, go by the nearest count alone. Times
    that are not a computation's are refused."""
    # congestus over the sea, sun 200/40: photons, seconds in all, the walk's.
    measured = {1_000_000: (3.74, 2.20), 10_000_000: (8.43, 6.48),
                100_000_000: (40.78, 39.02)}
    counts = list(measured)
    run = lambda n, t, w: {"photons": n, "seconds": t, "walkSeconds": w}
    sets = {name: [run(n, *measured[n]) for n in ns] for name, ns in {
        "1": [counts[0]], "10": [counts[1]], "100": [counts[2]],
        "1+10": counts[:2], "1+100": [counts[0], counts[2]],
        "10+100": counts[1:]}.items()}
    cases = {f"congestus {k}": (v, counts) for k, v in sets.items()}
    cases.update({
        "none": ([], [1_000_000]),
        # Exactly 2 s + 0.5 s a million beyond 10 M; 10 M twice.
        "line": ([run(1_000_000, 2.5, 1.0), run(10_000_000, 7.0, 5.0),
                  run(10_000_000, 7.0, 5.0)], [100_000_000]),
        # The line through these falls to -1 s at a million: the time
        # outside the walk, 2 s, is the least said.
        "floor": ([run(10_000_000, 8.0, 6.0), run(100_000_000, 98.0, 96.0)],
                  [1_000_000]),
        "bad": ([run(1_000_000, 1.0, 2.0)], [1_000_000]),
        "flat": ([run(1_000_000, 3.0, 2.0), run(2_000_000, 2.0, 1.0)],
                 [4_000_000]),
    })
    got = run_node("""
        const S = await import(INPUT.screen);
        const tried = (runs, n) => { try { return S.lightingWait(runs, n); }
                                     catch (e) { return `refused: ${e.message}`; } };
        const waits = {};
        for (const [k, [runs, counts]] of Object.entries(INPUT.cases)) {
          waits[k] = counts.map((n) => tried(runs, n));
        }
        console.log(JSON.stringify(waits));
    """, {"screen": (WEB / "witnessscreen.js").as_uri(), "cases": cases})
    # Never short of what congestus took, whatever was computed before.
    for name in sets:
        for n, wait in zip(counts, got[f"congestus {name}"]):
            assert wait["seconds"] >= measured[n][0] - 1e-12, (name, n, wait)
    assert got["congestus 10"] == [
        {"seconds": 8.43, "kind": "at most"}, {"seconds": 8.43, "kind": "about"},
        {"seconds": pytest.approx(1.95 + 6.48 * 10, rel=1e-12), "kind": "at most"}]
    # Between a million and a hundred million: the million's walk scaled.
    assert got["congestus 1+100"][1] == {
        "seconds": pytest.approx(1.54 + 2.20 * 10, rel=1e-12), "kind": "at most"}
    assert got["none"] == [None]
    assert got["line"] == [{"seconds": pytest.approx(52.0, rel=1e-12),
                            "kind": "about"}]
    assert got["floor"] == [{"seconds": pytest.approx(2.0, rel=1e-12),
                             "kind": "about"}]
    assert got["flat"] == [{"seconds": pytest.approx(3.0, rel=1e-12),
                            "kind": "at most"}]
    assert got["bad"][0].startswith("refused")


def test_a_block_of_allocations_that_fails_is_let_go_and_said():
    """gpu.js openAllocations and closeAllocations, on a stand-in device:
    the scopes are pushed and popped in pairs; an out-of-memory error or a
    rejection destroys what the block made and throws AllocationFailed,
    naming it; with neither, what was made is returned whole."""
    got = run_node("""
        const G = await import(INPUT.gpu);
        const device = (validation, oom) => {
          const stack = [];
          return { stack, pushErrorScope: (kind) => stack.push(kind),
                   popErrorScope: async () => {
                     const kind = stack.pop();
                     return kind === "validation" ? validation
                          : kind === "out-of-memory" ? oom : "unbalanced"; } };
        };
        const made = () => [0, 1].map(() => ({ gone: false,
                                               destroy() { this.gone = true; } }));
        const run = async (validation, oom) => {
          const d = device(validation, oom);
          const things = made();
          G.openAllocations(d);
          const pushed = [...d.stack];
          try {
            const back = await G.closeAllocations(d, "the test's buffers", 2e9, things);
            return { pushed, left: d.stack.length, back: back === things,
                     gone: things.map((t) => t.gone) };
          } catch (e) {
            return { pushed, left: d.stack.length, failed: e.name, message: e.message,
                     isAllocationFailed: e instanceof G.AllocationFailed,
                     gone: things.map((t) => t.gone) };
          }
        };
        console.log(JSON.stringify({
          fine: await run(null, null),
          oom: await run(null, { message: "no memory" }),
          rejected: await run({ message: "bad size" }, null) }));
    """, {"gpu": (WEB / "gpu.js").as_uri()})
    for case in got.values():
        assert case["pushed"] == ["out-of-memory", "validation"]
        assert case["left"] == 0
    assert got["fine"]["back"] and got["fine"]["gone"] == [False, False]
    for key, words in (("oom", "out of memory"), ("rejected", "rejected")):
        case = got[key]
        assert case["isAllocationFailed"], key
        assert words in case["message"] and "the test's buffers" in case["message"]
        assert case["gone"] == [True, True], key
    assert "2.00 GB" in got["oom"]["message"]


def test_a_lighting_is_drawn_only_over_its_own_floor():
    """lightbake.js requireFloor, BakedLight.require_floor's twin: a black
    floor's lighting over black, the sea's over the sea at its own wind, and
    nothing else; a floor the file names but witness does not know is
    refused when it is read (lightmarch.js floorWind)."""
    got = run_node("""
        const tried = (f) => { try { f(); return "drawn"; }
                               catch (e) { return `refused: ${e.message}`; } };
        console.log(JSON.stringify({
          black: tried(() => LB.requireFloor(null, null)),
          sea: tried(() => LB.requireFloor(5.0, 5.0)),
          blackUnderSea: tried(() => LB.requireFloor(null, 5.0)),
          seaUnderBlack: tried(() => LB.requireFloor(5.0, null)),
          otherWind: tried(() => LB.requireFloor(5.0, 9.0)),
          winds: [LM.floorWind({ kind: "black" }),
                  LM.floorWind({ kind: "sea", wind_speed: 5.0 })],
          land: tried(() => LM.floorWind({ kind: "land" })),
          floorOf: [LM.floorOf(null), LM.floorOf(5.0)],
        }));
    """, {})
    assert got["black"] == got["sea"] == "drawn"
    assert got["blackUnderSea"] == ("refused: this lighting was made over a "
                                    "black floor; witness here draws the sea "
                                    "at 5 m/s")
    assert got["seaUnderBlack"].startswith("refused") and "black" in got["seaUnderBlack"]
    assert got["otherWind"].startswith("refused") and "9 m/s" in got["otherWind"]
    assert got["winds"] == [None, 5.0]
    assert got["land"].startswith("refused") and "land" in got["land"]
    # lightfile.floor_of's two shapes.
    assert got["floorOf"] == [{"kind": "black"},
                              {"kind": "sea", "wind_speed": 5.0}]


def test_both_hosts_lay_the_grid_toward_the_sun_the_same():
    """sun_lines: a line crosses at most LINES_SHEAR texels between two
    levels, for which the grid under a low sun has twice the levels and half
    the texels one way, over again, and no more texels than before (but for
    rounding up); the same numbers in both hosts, on even levels and on
    uneven ones, whose widest spacing decides, tiled or not: past an open
    field's sides the grid has a texel more than a line crosses between two
    levels."""
    from types import SimpleNamespace
    uneven = [10.0, 40.0, 75.0, 130.0, 200.0, 290.0, 400.0]
    cases = [dict(shape=[64, 48, 33], bmin=[-100.0, 20.0, 0.0],
                  bmax=[1500.0, 1220.0, 825.0], z=None, periodic=True),
             dict(shape=[2048, 2020, 64], bmin=[0.0, 0.0, 0.0],
                  bmax=[204800.0, 202000.0, 6400.0], z=None, periodic=False),
             dict(shape=[40, 30, 7], bmin=[0.0, 0.0, 0.0],
                  bmax=[2000.0, 1500.0, 455.0], z=uneven, periodic=False)]
    asks = [(c, d, az, el) for c in cases for d in (1, 2)
            for az in (0.0, 65.0, 211.0) for el in (1.0, 5.0, 12.0, 20.0, 47.0, 90.0)]
    want = [lm.sun_lines(SimpleNamespace(
        shape=c["shape"], bmin=c["bmin"], bmax=c["bmax"],
        periodic=c["periodic"], uneven=c["z"] is not None, z_levels=c["z"]), d, az, el)
        for c, d, az, el in asks]
    got = run_node("""
        console.log(JSON.stringify({ limit: LM.LINES_SHEAR,
          shears: INPUT.map((a) => LM.sunLines(a)) }));
    """, [dict(shape=c["shape"], bmin=c["bmin"], bmax=c["bmax"], zLevels=c["z"],
               periodic=c["periodic"],
               tauDivisor=d, sunAzimuth=az, sunElevation=el)
          for c, d, az, el in asks])
    assert got["limit"] == lm.LINES_SHEAR
    # Texels past the sides of an open field 2048 wide fit no texture; at half
    # resolution they do.
    for (c, d, az, el), w in zip(asks, want):
        if c["shape"][0] == 2048 and el == 47.0:
            assert (w is None) == (d == 1), (c["shape"], d)
    assert any(w is None for w in want) and any(w is not None for w in want)
    for (c, d, az, el), ours, theirs in zip(asks, want, got["shears"]):
        assert (ours is None) == (theirs is None), (d, az, el)
        if ours is not None:
            nx, ny, nz = (-(-n // d) for n in c["shape"])
            gap = (max(np.diff(c["z"])) if c["z"]
                   else (c["bmax"][2] - c["bmin"][2]) / c["shape"][2])
            crossed = (max(map(abs, ours.shear)) * gap * c["shape"][2]
                       / ours.levels)
            assert crossed <= lm.LINES_SHEAR
            assert ours.past == (0 if c["periodic"]
                                 else 1 + math.ceil(crossed))
            inner = [n - 2 * ours.past for n in ours.ring]
            halved = math.log2(ours.levels / nz)
            assert halved == round(halved) and halved == (
                round(math.log2(nx / inner[0])) + round(math.log2(ny / inner[1])))
            assert (halved == 0) or el < 25
            np.testing.assert_allclose(theirs["shear"], ours.shear, rtol=1e-13,
                                       atol=1e-18)
            assert (theirs["ring"], theirs["past"], theirs["levels"]) == (
                list(ours.ring), ours.past, ours.levels)
            assert (ours.past == 0) == c["periodic"]
