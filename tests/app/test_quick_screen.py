"""glimpse in the browser, under node: which light is made when
(web/soar/quickscreen.js), with a stand-in for the marcher and the light;
which light draws (renderer/quick.js); what is compiled once
(programcache.js); and what the Python host shares with it, the tiers' march. The light itself is tests/renderer/test_quicklight_browser.py's.
"""

import shutil

import pytest

from cloudyview.soar import tiers
from tests.app.test_witness_js import WEB, run_node

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")

SCREEN = f'''
const {{ QuickScreen }} = await import("{(WEB / "quickscreen.js").as_uri()}");
const DRAFT = 4;
// A screen lit for azimuth 0 from its tier's grid, whose work waits for tick().
const waiting = [];
const tick = async () => {{
  for (let i = 0; i < 20; i++) await null;
  waiting.shift()?.();
  for (let i = 0; i < 20; i++) await null;
}};
const view = (sunAzimuth, haze = 1) => ({{ sunAzimuth, sunElevation: 30, haze }});
function screen(tauDivisor = 2) {{
  const s = Object.create(QuickScreen.prototype);
  const log = [];
  const marcher = (divisor) => ({{
    tauDivisor: divisor, geom: {{ cellVoxels: DRAFT }}, destroy() {{}},
    async beside(light, phase, how) {{
      const next = marcher(how.sameTau ? divisor : how.tauDivisor);
      log.push(`${{light.sunAzimuth}}/${{light.haze}} from ${{next.tauDivisor}}`
               + (how.sameTau ? " kept" : ""));
      await new Promise((go) => waiting.push(go));
      how.onProgress(0.5);
      return next;
    }} }});
  Object.assign(s, {{
    scene: {{ readBy: (work) => work }},
    marcher: marcher(tauDivisor), log, _lit: view(0), _asked: view(0), _failed: null,
    _gridWanted: tauDivisor, _gridFailed: null, _gridRun: null, _seaRun: null,
    _outline: async (light) => ({{ light }}), _bindGrid() {{}}, _fillSea() {{}},
    _draft: false,
    async _light(m, light, {{ draft }}) {{
      if (light.sunAzimuth === 666) throw new Error("no light");
      if (draft) log.push(`${{log.pop()}}, a draft`);
    }} }});
  return s;
}}
'''


def test_a_dragged_sun_has_every_light_finished_and_then_the_newest():
    got = run_node(SCREEN + '''
        const s = screen();
        s.under(view(10)); await tick();            // begun, and done
        const first = s._lit.sunAzimuth;
        // Three more while the tier's grid for 10 is under way.
        for (const a of [20, 30, 40]) s.under(view(a));
        const during = s.under(view(40)).sunAzimuth;
        for (let i = 0; i < 8; i++) await tick();
        console.log(JSON.stringify({ first, during, log: s.log, lit: s._lit.sunAzimuth,
                                     divisor: s.tauDivisor, still: s.gridFilling }));
        ''', None)
    assert got["first"] == 10
    assert got["during"] == 10                  # drawn in the light in hand
    assert got["log"] == ["10/1 from 4, a draft", "10/1 from 2",  # left for the newer
                          "40/1 from 4, a draft", "40/1 from 2"]
    assert (got["lit"], got["divisor"], got["still"]) == (40, 2, False)


def test_another_haze_keeps_the_grid():
    got = run_node(SCREEN + '''
        const s = screen();
        s.under(view(0, 0.5));
        for (let i = 0; i < 4; i++) await tick();
        console.log(JSON.stringify({ log: s.log, lit: s._lit.haze }));
        ''', None)
    assert got == {"log": ["0/0.5 from 2 kept"], "lit": 0.5}


def test_a_tier_of_the_coarsest_grid_has_its_drafts_made_better_too():
    got = run_node(SCREEN + '''
        const s = screen(DRAFT);
        s.under(view(10)); await tick();
        const draft = s.litFor(view(10));
        s.under(view(10, 0.5)); await tick();       // the draft's finish left for it
        for (let i = 0; i < 4; i++) await tick();
        console.log(JSON.stringify({ draft, log: s.log, lit: s.litFor(view(10, 0.5)) }));
        ''', None)
    assert got["draft"] is False and got["lit"] is True
    assert got["log"] == ["10/1 from 4, a draft", "10/1 from 4 kept",
                          "10/0.5 from 4 kept, a draft", "10/0.5 from 4 kept"]


def test_a_still_waits_for_its_own_light_and_no_draft():
    got = run_node(SCREEN + '''
        const s = screen();
        let ready = false;
        const wait = s.lightFor(view(50)).then(() => { ready = true; });
        await tick();
        const draft = [s._lit.sunAzimuth, s.tauDivisor, s.litFor(view(50)), ready];
        await tick(); await tick(); await wait;
        console.log(JSON.stringify({ draft, end: [s._lit.sunAzimuth, s.tauDivisor,
                                                  s.litFor(view(50)), ready] }));
        ''', None)
    assert got == {"draft": [50, 4, False, False], "end": [50, 2, True, True]}


def test_a_light_that_fails_is_said_once_and_the_old_one_stays():
    got = run_node(SCREEN + '''
        const s = screen();
        const said = [];
        s.onLight = (err) => said.push(err?.message ?? null);
        s.under(view(666)); await tick();
        s.under(view(666)); await tick();
        const still = await s.lightFor(view(666)).then(() => "lit", (e) => e.message);
        const lit = s._lit.sunAzimuth;
        s.under(view(5)); for (let i = 0; i < 4; i++) await tick();
        console.log(JSON.stringify({ said, still, lit, log: s.log, then: s._lit.sunAzimuth }));
        ''', None)
    assert got["said"][0] == "no light" and got["said"].count("no light") == 1
    assert "could not be made" in got["still"]
    assert got["lit"] == 0 and got["then"] == 5
    assert got["log"] == ["666/1 from 4", "5/1 from 4, a draft", "5/1 from 2"]


def test_work_cut_off_by_leaving_is_no_failure():
    got = run_node(SCREEN + '''
        const s = screen(); const said = [];
        s.onLight = (err) => { if (err) said.push(err.message); };
        // What a buffer destroyed under a read answers.
        s._light = async () => { s._destroyed = true; throw new Error("unmapped"); };
        s.under(view(10));
        const end = s._gridRun.then(() => "over", (err) => err.message);
        await tick();
        console.log(JSON.stringify({ said, end: await end }));
        ''', None)
    assert got == {"said": [], "end": "over"}


def test_which_light_draws():
    """Glimpse's own light, wherever the view is, or witness's where it is on.
    A view is lit once glimpse's light is of the field as it is: with its nest
    or without, tiled or not, and not still in the making."""
    got = run_node(f'''
        const {{ quick }} = await import("{(WEB / "renderer/quick.js").as_uri()}");
        const made = {{ name: "quick", litFor: () => true, field: {{}} }};
        const of = (more) => {{
          const r = Object.create(quick);
          Object.assign(r, {{ scene: {{}}, quick: made, witness: {{ name: "witness" }},
                              witnessActive: false }}, more);
          return r;
        }};
        console.log(JSON.stringify({{
          drawn: [of({{}}), of({{ witnessActive: true }})].map((r) => r.screen.name),
          unlit: [{{ _refitting: Promise.resolve() }}, {{ periodic: true }},
                  {{ scene: {{ nest: {{}} }} }}].map((o) => of(o).litFor({{}})),
          settled: of({{}}).litFor({{}}) }}));
        ''', None)
    assert got["drawn"] == ["quick", "witness"]
    assert got["unlit"] == [False] * 3 and got["settled"] is True


FAR = SCREEN + f"""
const {{ quick }} = await import("{(WEB / "renderer/quick.js").as_uri()}");
const {{ quality }} = await import("{(WEB / "renderer/quality.js").as_uri()}");
globalThis.GPUShaderStage = {{ FRAGMENT: 2 }};
globalThis.GPUBufferUsage = globalThis.GPUTextureUsage = new Proxy({{}}, {{ get: () => 1 }});
let made = 0, let_go = 0, bound = 0, full = false;
const fence = [];
const pump = async () => {{
  for (let i = 0; i < 400; i++) {{ await null; fence.splice(0).forEach((go) => go()); }} }};
const device = {{
  queue: {{ writeBuffer() {{}}, submit() {{}},
            onSubmittedWorkDone: () => new Promise((go) => fence.push(go)) }},
  pushErrorScope() {{}}, popErrorScope: async () => (full ? {{ message: "full" }} : null),
  createShaderModule: () => ({{}}), createBindGroupLayout: () => ({{}}),
  createPipelineLayout: () => ({{}}), createRenderPipelineAsync: async () => ({{}}),
  createBuffer: () => ({{ destroy() {{}} }}), createBindGroup: () => ({{}}),
  createTexture: () => {{ made += 1; return {{ createView: () => ({{}}),
                                               destroy() {{ let_go += 1; }} }}; }},
  createCommandEncoder: () => ({{ finish: () => ({{}}), beginRenderPass: () => ({{
    setPipeline() {{}}, setBindGroup() {{}}, draw() {{}}, end() {{}} }}) }}) }};
// A renderer as far as the copies are its business, on a field of `shape`.
const renderer = (shape = [32, 32, 9], scene = {{}}) => {{
  const s = screen();
  Object.assign(s, {{ device, field: {{ far: null, store: {{ shape, bricks: null, view: {{}} }} }},
                      _farWanted: false, _farRun: null, farFailed: false, _destroyed: false,
                      _bindGrid() {{ bound += 1; }} }});
  const r = Object.create(Object.defineProperties({{}}, {{
    ...Object.getOwnPropertyDescriptors(quality), ...Object.getOwnPropertyDescriptors(quick) }}));
  return Object.assign(r, {{ scene: {{ shape, ...scene }}, quick: s, witnessActive: false,
    _offline: null, reproject: {{ on: true }}, applied: 0,
    _applyEffectiveQuality() {{ this.applied += 1; }}, _resetAccumulation() {{}} }});
}};
const at = (r) => [r.quick.field.far !== null, r.quick.farMaking];
"""


def test_the_far_copies_are_made_for_a_kept_tier_that_reads_them():
    """Not while the app only tries a tier, not for one that reads none, and let
    go once the flight is at one; a capture's tier changes nothing."""
    got = run_node(FAR + """
        const r = renderer(), o = {};
        r.setQualityTier("minimal", null, { trying: true }); await pump();
        o.trying = [...at(r), made];
        r.keepTier(); o.making = [...at(r), r.cardShared]; await pump();
        o.kept = [...at(r), made, bound];
        r.setQualityTier("low", null, { trying: true }); r.keepTier(); await pump();
        o.low = [...at(r), made];                 // the same ones
        r._offline = {}; r.setQualityTier("high"); await pump();
        o.capture = at(r);
        r._offline = null; r.setQualityTier("medium"); await pump();
        o.above = [...at(r), let_go];
        r.setQualityTier("low"); r.setQualityTier("high"); await pump();
        o.unwanted = [...at(r), made - let_go];   // begun, and left
        console.log(JSON.stringify(o));
        """, None)
    assert got["trying"] == [False, False, 0]
    assert got["making"] == [False, True, True]
    assert got["kept"] == [True, False, 1, 1]
    assert got["low"] == [True, False, 1]
    assert got["capture"] == [True, False]
    assert got["above"] == [False, False, 1]
    assert got["unwanted"] == [False, False, 0]


def test_a_field_without_far_copies_is_flown_as_witness_flies_it():
    """Its sides no whole texels, a nest in it, the night city, witness drawing,
    or no room for them, which is said once and not tried again."""
    got = run_node(FAR + """
        const { farCopyShape } = await import("%s");
        const lod = (r) => [r.flownTier("low").witness.lodDegrees, r._tierFlightScale("low")];
        const none = [renderer([33, 32, 9]), renderer(undefined, { nest: {} }),
                      Object.assign(renderer(undefined, { city: {} }), { reproject: { on: false } }),
                      Object.assign(renderer(), { witnessActive: true })].map(lod);
        const said = []; console.error = (m) => said.push(m);
        const r = renderer(); const before = lod(r);
        full = true; r.setQualityTier("low"); await pump();
        const after = lod(r), scale = r.flightRenderScale;
        full = false; r.setQualityTier("low"); await pump();
        console.log(JSON.stringify({ none, before, after, scale, said, far: at(r),
          shapes: [[540, 540, 88], [640, 640, 140], [2048, 2048, 385], [6, 6, 3], [5, 4, 4]]
            .map((s) => farCopyShape(s)) }));
        """ % (WEB / "farcopy.js").as_uri(), None)
    assert got["none"] == [[1.2, 0.25]] * 4
    assert got["before"] == [2.4, 0.3]
    assert got["after"] == [1.2, 0.25] and got["scale"] == 0.25
    assert len(got["said"]) == 1 and "coarse copies" in got["said"][0]
    assert got["far"] == [False, False]
    assert got["shapes"] == [
        {"per": 2, "size": [44, 270, 270], "copies": 2},
        {"per": 2, "size": [72, 320, 320], "copies": 3},
        {"per": 4, "size": [100, 512, 512], "copies": 3},
        {"per": 2, "size": [4, 3, 3], "copies": 1}, None]


def test_a_program_is_compiled_once_a_device_and_again_after_a_failure():
    got = run_node(f'''
        const {{ once, formKey }} = await import("{(WEB / "programcache.js").as_uri()}");
        const a = {{}}, b = {{}};
        let n = 0;
        const make = async () => ++n;
        const values = [await once(a, "x", make), await once(a, "x", make),
                        await once(b, "x", make), await once(a, "y", make)];
        let tries = 0;
        const failing = async () => {{ if (++tries === 1) throw new Error("lost"); return tries; }};
        const first = await once(a, "z", failing).catch((e) => e.message);
        const keys = new Set();
        for (const periodic of [0, 1]) for (const uneven of [0, 1]) for (const bricks of [0, 1]) {{
          keys.add(formKey({{ periodic: !!periodic, uneven: !!uneven, bricks: !!bricks }}));
        }}
        console.log(JSON.stringify({{ values, first, second: await once(a, "z", failing),
                                      keys: keys.size }}));
        ''', None)
    assert got == {"values": [1, 1, 2, 3], "first": "lost", "second": 2, "keys": 8}


def test_a_still_marches_as_the_browsers_tier_does():
    """And at "max", a still's recipe here, as the browser's witness stills do."""
    names = {"step_voxels": "stepVoxels", "on_step_voxels": "onStepVoxels",
             "near_voxels": "nearVoxels", "close_at": "closeAt", "grid": "grid"}
    voxels = [10 ** 6, 57344000, 134217728, 268435456, 5 * 10 ** 8, 2 * 10 ** 9]
    got = run_node(f'''
        const K = await import("{(WEB / "constants.js").as_uri()}");
        console.log(JSON.stringify({{
          march: {{ max: K.WITNESS_STILL, ...Object.fromEntries(
            Object.entries(K.QUALITY_PRESETS).map(([tier, p]) => [tier, p.witness])) }},
          divisors: Object.fromEntries(K.WITNESS_GRID_RULES
            .map((rule) => [rule, INPUT.map((n) => K.witnessGridDivisor(rule, n))])) }}));
        ''', voxels)
    for tier, preset in tiers.QUALITY_PRESETS.items():
        theirs = got["march"][tier]
        for ours, name in names.items():
            assert preset["march"][ours] == theirs[name], (tier, ours)
    for rule, divisors in got["divisors"].items():
        assert [tiers.grid_divisor(rule, n) for n in voxels] == divisors, rule
