"""One web tree an arm: the app as it is, its shader with one thing taken out.

The text replaced is the shaders' at 25f67a1."""
import os, shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2]; OUT=R/"temp/lighter-flight/arms"
SH=R/"cloudyview/soar/shader"
shutil.rmtree(OUT, ignore_errors=True)
def once(t,a,b):
    assert t.count(a)==1,(t.count(a),a); return t.replace(a,b)
A="lightmarch/air.wgsl"; Y="lightmarch/ray.wgsl"; S="lightmarch/sea.wgsl"; F="lightmarch/field.wgsl"; C="lightmarch/screen.wgsl"
no_shafts=[(A,"let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);",
               "let beam = lm.sun_irradiance * lm_air_sun(p.z);"),
           (A,"""    let level = lm_air_profile(p.z);
    var ratio: vec3<f32>;
    if (in_box && lm_cell_at(wrap_to_domain(p)).hops == 0u) {
        ratio = lm_air_ratio(lm_flux_at(p), level);
    } else {
        ratio = lm_air_grid_ratio(p, level);
    }
""","    let ratio = vec3<f32>(1.0);\n")]
no_airlight=[(A,"    let p = origin + dir * (*cell).at;\n    let in_box",
  "    (*carry).radiance = (*carry).radiance + (*cell).weight * 1e-6;\n    (*cell).weight = vec3<f32>(0.0);\n"
  "    if (lm.levels != 0u) {\n        return;\n    }\n    let p = origin + dir * (*cell).at;\n    let in_box")]
no_halos=[(Y,"mc_phase_eval(table, x)","vec3<f32>(mc_hg(1.0 - x, 0.85))"),
          (Y,"mc_phase_eval(table + 1u, x)","vec3<f32>(mc_hg(1.0 - x, 0.85))")]
sea_no_sky=[(S,"        return lm_sea_by_table(at_sea, sea, toward, carry, draws);",
               "        return vec3<f32>(0.0);")]
sea_none=[(C,"        if (t_sea < 0.0) {\n            break;\n        }\n","        if (t_sea < 0.0 || true) {\n            break;\n        }\n")]
no_multi=[(F,"    return textureSampleLevel(lm_flux, lm_flux_samp, uvw, 0.0).rgb\n         * lm.flux_scale;",
             "    return vec3<f32>(uvw.x * 0.0 + 1.0) * lm.flux_scale;")]
P="lightmarch/params.wgsl"; Q="lightmarch/seasky.wgsl"
# The haze shaded only by the air's own coarse grid: no shafts' edges, but dark under a deck.
soft=[(A,"let beam = lm.sun_irradiance * lm_air_sun(p.z) * lm_cloud_beam(p, in_box);",""),
      (A,no_shafts[1][1],"""    let level = lm_air_profile(p.z);
    let ratio = lm_air_grid_ratio(p, level);
    let beam = lm.sun_irradiance * lm_air_sun(p.z) * min(ratio, vec3<f32>(1.0));
""")]
looks2=[(Q,"const LM_SEA_LOOKS: u32 = 8u;","const LM_SEA_LOOKS: u32 = 2u;")]
lit=[(P,"const LM_LIT: f32 = 0.002;","const LM_LIT: f32 = 0.008;"),(P,"const LM_LIT_LEAST: f32 = 0.25;","const LM_LIT_LEAST: f32 = 0.1;")]
grow=[(P,"const LM_GROW: f32 = 8.0;","const LM_GROW: f32 = 32.0;")]
ARMS={"base":[],"no_shafts":no_shafts,"soft":soft,"no_airlight":no_airlight,"no_halos":no_halos,
      "sea_no_sky":sea_no_sky,"sea_none":sea_none,"no_multi":no_multi,"looks2":looks2,"lit":lit,"grow":grow,
      "yours":no_shafts+no_halos+sea_no_sky,"bound":no_airlight+no_halos+sea_none+no_multi,
      "mix":soft+looks2+lit}
for name,subs in ARMS.items():
    soar=OUT/name/"soar"; soar.mkdir(parents=True)
    for p in (R/"web/soar").iterdir():
        if p.name not in ("shader","demos"): os.symlink(p,soar/p.name)
    shutil.copytree(SH,soar/"shader")
    for f,a,b in subs:
        q=soar/"shader"/f; q.write_text(once(q.read_text(),a,b))
print(*ARMS)
