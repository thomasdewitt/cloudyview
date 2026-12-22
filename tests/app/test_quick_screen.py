"""glimpse by day in the browser, under node: which light is made when
(web/soar/quickscreen.js), with a stand-in for the marcher and the light;
which scenes have one (renderer/quick.js); what is compiled once
(programcache.js); and what the Python host shares with it, the haze and the
tiers' march. The light itself is tests/renderer/test_quicklight_browser.py's.
"""

import shutil

import pytest

from cloudyview import atmosphere
from cloudyview.soar import look, tiers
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
    async beside(light, how) {{
      const next = marcher(how.sameTau ? divisor : how.tauDivisor);
      log.push(`${{light.sunAzimuth}}/${{light.haze}} from ${{next.tauDivisor}}`
               + (how.sameTau ? " kept" : ""));
      await new Promise((go) => waiting.push(go));
      how.onProgress(0.5);
      return next;
    }} }});
  Object.assign(s, {{
    marcher: marcher(tauDivisor), log, _lit: view(0), _asked: view(0), _failed: null,
    _gridWanted: tauDivisor, _gridFailed: null, _gridRun: null, _seaRun: null,
    _outline: (asked) => asked, _bindGrid() {{}}, _fillSea() {{}},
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


def test_which_march_draws():
    """The night city, a nest and ice detection keep glimpse's own march; witness
    where it is on comes first."""
    got = run_node(f'''
        const {{ quick }} = await import("{(WEB / "renderer/quick.js").as_uri()}");
        const made = {{ name: "quick", litFor: () => true }};
        const of = (more) => {{
          const r = Object.create(quick);
          Object.assign(r, {{ scene: {{}}, quick: made, witness: {{ name: "witness" }},
                              witnessActive: false, iceModeActive: false }}, more);
          return r;
        }};
        const drawn = (more) => of(more).screen?.name ?? null;
        console.log(JSON.stringify({{
          drawn: [drawn({{}}), drawn({{ witnessActive: true }}), drawn({{ iceModeActive: true }})],
          day: of({{}}).glimpseIsQuick,
          city: of({{ scene: {{ city: true }} }}).glimpseIsQuick,
          nest: of({{ scene: {{ nested: true, nest: {{}} }} }}).glimpseIsQuick,
          retiling: of({{ _retiling: Promise.resolve() }}).litFor({{}}),
          settled: of({{}}).litFor({{}}) }}));
        ''', None)
    assert got["drawn"] == ["quick", "witness", None]
    assert (got["day"], got["city"], got["nest"]) == (True, False, False)
    assert (got["retiling"], got["settled"]) == (False, True)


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


def test_one_haze_in_both_hosts():
    dry = [0.0, 5e-6, 2e-5, 5e-5, 1.5e-4]
    settings = [look.haze_of_dry(v) for v in dry]
    for v, h in zip(dry, settings):
        assert look.dry_of_haze(h) == pytest.approx(v, rel=1e-9, abs=1e-12)
    got = run_node(f'''
        const H = await import("{(WEB / "hazescale.js").as_uri()}");
        console.log(JSON.stringify({{ dry: INPUT.map(H.dryOfHaze), day: H.dryOfHaze(H.DAY_HAZE),
          km: H.kmOfAir({{ hazeDry: 5e-5, relativeHumidity: 0.8 }}) }}));
        ''', settings)
    assert got["dry"] == pytest.approx(dry, rel=1e-9, abs=1e-12)
    assert got["day"] == pytest.approx(atmosphere.DEFAULT_HAZE, rel=1e-9)
    assert got["km"] == pytest.approx(9.4, abs=0.05)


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
