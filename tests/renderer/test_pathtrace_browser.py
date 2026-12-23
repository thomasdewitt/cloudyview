"""behold in the browser against behold in Python: the same scenes, seeds and
parameters through web/soar/pathtracer.js in Chrome and through
cloudyview/soar/pathtracer.py under wgpu, and the films they fill compared.

The shader is one file and the hosts hand it the same parameters
(tests/app/test_pathtracer_js.py holds that, byte for byte). What can still
differ is the compiler: Chrome's Tint and wgpu's naga turn the same WGSL into
different SPIR-V, and a float rounded one way in one and the other way in
the other sends a path elsewhere. So the films are compared word for word,
and where a scene's films are not the same, each pixel's mean is held to the
other host's within their noise and the image's mean within a fraction of
a percent.

Needs a GPU for wgpu, node, and a Chrome with --remote-debugging-port
(CLOUDYVIEW_CDP_PORT, default 9333) and a hardware WebGPU adapter;
tools/tint_check.mjs gives the command. Without them it does not run, and the
run says so (tests/chrome.py).
"""

import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cloudyview import ice_share, levels, scattering
from cloudyview.atmosphere import Air
from cloudyview.soar import pathtracer as pt
from cloudyview.soar.uniforms import SceneState, ViewState, pack_uniforms
from tests import chrome
from tests.phase_package import phase_package


def clouds(shape, seed):
    """Lumps of cloud in clear air, with empty bricks."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    x, y, z = np.meshgrid(*(np.arange(n) + 0.5 for n in shape), indexing="ij")
    sigma = np.zeros(shape)
    for _ in range(6):
        c = rng.uniform(0, 1, 3) * np.array(shape)
        r = rng.uniform(2.0, 5.0)
        sigma += rng.uniform(0.005, 0.05) * np.exp(
            -((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / r ** 2)
    return np.where(sigma > 2e-3, sigma, 0.0).astype(np.float32)


def scenes():
    """The scenes, as both hosts take them."""
    out = []
    shape = (32, 24, 16)
    state = SceneState(bmin=[0.0, 0.0, 500.0], bmax=[3200.0, 2400.0, 2100.0],
                       periodic=False, ocean_enabled=True)
    view = ViewState(camera_position=[1600.0, -2500.0, 300.0], azimuth=5.0,
                     elevation=10.0, fov=70.0, output_size=(48, 32),
                     render_size=(48, 32), sun_azimuth=160.0,
                     sun_elevation=30.0)
    out.append(dict(
        label="boxed, the sea, hazy air, as bricks", periodic=False,
        bricks=True, shape=shape,
        sigma=clouds(shape, 1), ice=None, state=state, view=view,
        peak_share=scattering.PEAK_SHARE, spp=32,
        air=Air(haze_dry=4e-5, relative_humidity=0.7),
        render=dict(wind_speed=6.0, seed=3), browser={}))
    shape = (32, 32, 16)
    rng = np.random.default_rng(2)
    state = SceneState(bmin=[0.0, 0.0, 300.0], bmax=[3200.0, 3200.0, 1900.0],
                       periodic=True, ocean_enabled=False)
    view = ViewState(camera_position=[1000.0, 200.0, 2600.0], azimuth=40.0,
                     elevation=-35.0, fov=80.0, output_size=(40, 40),
                     render_size=(40, 40), sun_azimuth=250.0,
                     sun_elevation=45.0)
    out.append(dict(
        label="tiled, ice, humid haze, small rounds and lanes",
        periodic=True, shape=shape, sigma=clouds(shape, 2),
        ice=rng.uniform(0.0, 1.0, shape).astype(np.float32), state=state,
        view=view, peak_share=scattering.PEAK_SHARE, spp=24,
        air=Air(haze_dry=3e-5, relative_humidity=rng.uniform(
            0.4, 0.97, shape)),
        render=dict(seed=11),
        browser=dict(roundSpp=8, lanes=8192, checkpoints=True)))
    state = SceneState(bmin=[0.0, 0.0, 300.0], bmax=[3200.0, 3200.0, 1900.0],
                       periodic=True, ocean_enabled=True)
    view = ViewState(camera_position=[1600.0, 1600.0, 120.0], azimuth=0.0,
                     elevation=30.0, fov=50.0, output_size=(32, 32),
                     render_size=(32, 32), sun_azimuth=0.0,
                     sun_elevation=40.0)
    out.append(dict(
        label="tiled, the peak whole, no air", periodic=True, shape=shape,
        sigma=clouds(shape, 3), ice=None, state=state, view=view,
        peak_share=0.0, spp=32, air=Air.none(),
        render=dict(wind_speed=12.0, seed=5, sun_roulette=0.0), browser={}))
    # Uneven levels, 20 m apart at the bottom and 160 m at the top: the
    # height tables, the bricks' uneven planes, the guide, and the ice and
    # the haze read on the levels.
    shape = (32, 32, 24)
    z = 410.0 + np.cumsum(np.r_[0.0, 20.0 * 1.095 ** np.arange(23)])
    bottom = z[0] - 0.5 * (z[1] - z[0])
    top = z[-1] + 0.5 * (z[-1] - z[-2])
    rng = np.random.default_rng(4)
    state = SceneState(bmin=[0.0, 0.0, bottom], bmax=[3200.0, 3200.0, top],
                       periodic=True, ocean_enabled=True)
    view = ViewState(camera_position=[600.0, -400.0, 250.0], azimuth=30.0,
                     elevation=15.0, fov=75.0, output_size=(40, 32),
                     render_size=(40, 32), sun_azimuth=110.0,
                     sun_elevation=35.0)
    out.append(dict(
        label="uneven levels, tiled, ice and rain per block, humid haze, the "
              "sea, as bricks",
        bricks=True, z_levels=z.tolist(),
        periodic=True, shape=shape, sigma=clouds(shape, 4),
        ice=rng.integers(0, 256, ice_share.coarse_shape(shape),
                         dtype=np.uint8),
        rain=rng.integers(0, 256, ice_share.coarse_shape(shape),
                          dtype=np.uint8), state=state,
        view=view, peak_share=scattering.PEAK_SHARE, spp=24,
        air=Air(haze_dry=4e-5, relative_humidity=rng.uniform(
            0.4, 0.97, shape)),
        render=dict(wind_speed=4.0, seed=8), browser={}))
    # A finer field inside, on uneven levels of its own in a field of even
    # ones: its texture and height table, the majorants of the two, and the
    # outer one's share of ice.
    shape, fine = (32, 32, 16), (24, 40, 30)
    z = 710.0 + np.cumsum(np.r_[0.0, 12.0 * 1.04 ** np.arange(29)])
    inner = SimpleNamespace(
        sigma=clouds(fine, 6),
        bmin=[820.0, 930.0, z[0] - 0.5 * (z[1] - z[0])],
        bmax=[1420.0, 1930.0, z[-1] + 0.5 * (z[-1] - z[-2])], z=z)
    rng = np.random.default_rng(7)
    state = SceneState(bmin=[0.0, 0.0, 300.0], bmax=[3200.0, 3200.0, 1900.0],
                       periodic=True, ocean_enabled=True, nested=True,
                       nest_bmin=inner.bmin, nest_bmax=inner.bmax)
    view = ViewState(camera_position=[1100.0, -200.0, 900.0], azimuth=5.0,
                     elevation=2.0, fov=60.0, output_size=(40, 32),
                     render_size=(40, 32), sun_azimuth=130.0,
                     sun_elevation=50.0)
    out.append(dict(
        label="a finer field inside, on uneven levels, tiled, ice, the sea",
        periodic=True, shape=shape, sigma=clouds(shape, 5), nest=inner,
        ice=rng.uniform(0.0, 1.0, shape).astype(np.float32), state=state,
        view=view, peak_share=scattering.PEAK_SHARE, spp=24,
        air=Air(haze_dry=3e-5, relative_humidity=0.7),
        render=dict(wind_speed=5.0, seed=13), browser={}))
    return out


def js_state(s: SceneState) -> dict:
    return dict(bmin=list(s.bmin), bmax=list(s.bmax), periodic=s.periodic,
                oceanZ=s.ocean_z,
                oceanReflectance=list(s.ocean_reflectance),
                oceanFifDx=s.ocean_fif_dx,
                oceanTileExtent=s.ocean_tile_extent,
                oceanEnabled=s.ocean_enabled, oceanMaxLod=s.ocean_max_lod,
                nested=s.nested, **({} if not s.nested else dict(
                    nestBmin=list(s.nest_bmin), nestBmax=list(s.nest_bmax))))


def js_view(v: ViewState) -> dict:
    return dict(camera={"position": list(v.camera_position),
                        "azimuth": v.azimuth, "elevation": v.elevation,
                        "fov": v.fov},
                outputSize=list(v.output_size),
                renderSize=list(v.render_size), sunAzimuth=v.sun_azimuth,
                sunElevation=v.sun_elevation, toneMapGamma=v.tone_map_gamma)


def b64(array) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def shares_of(c):
    """The texture of the shares, as the card holds it."""
    return ice_share.shares_texels(c["ice"], c.get("rain"), c["shape"])


def browser_case(c) -> dict:
    nz = c["shape"][2]
    nest = c.get("nest")
    z = c.get("z_levels")
    if z is None:
        z = (c["state"].bmin[2] + (np.arange(nz) + 0.5) * (
            c["state"].bmax[2] - c["state"].bmin[2]) / nz).tolist()
    camel = {"wind_speed": "windSpeed", "sun_roulette": "sunRoulette"}
    trace = {camel.get(k, k): v for k, v in c["render"].items()}
    trace["air"] = pt.air_numbers(c["air"])
    share = c["air"].haze_share()
    if trace["air"]["haze_field"]:
        trace["hazeShare"] = {"data": b64(share.astype(np.float16)),
                              "shape": list(share.shape)}
    trace.update({k: v for k, v in c["browser"].items()
                  if k != "checkpoints"})
    return dict(
        label=c["label"], periodic=c["periodic"], shape=list(c["shape"]),
        sigma=b64(c["sigma"].astype(np.float16)), bricks=c.get("bricks"),
        shares=None if c["ice"] is None and c.get("rain") is None else dict(
            ice=c["ice"] is not None, rain=c.get("rain") is not None,
            data=b64(shares_of(c)), shape=list(shares_of(c).shape)),
        zLevels=list(z), brick=4,
        unevenLevels=levels.uneven(z) or (
            nest is not None and levels.uneven(nest.z)),
        nest=None if nest is None else dict(
            sigma=b64(nest.sigma.astype(np.float16)),
            shape=list(nest.sigma.shape), bmin=list(nest.bmin),
            bmax=list(nest.bmax), zLevels=list(nest.z)),
        sea=c["state"].ocean_enabled,
        state=js_state(c["state"]), view=js_view(c["view"]),
        peakShare=c["peak_share"], spp=c["spp"], trace=trace,
        checkpoints=bool(c["browser"].get("checkpoints")))


def python_render(c):
    tracer = pt.PathTracer(periodic=c["periodic"])
    tracer.upload_volume(c["sigma"], ice_fraction=c["ice"],
                         rain_fraction=c.get("rain"), brick=4,
                         z_levels=c.get("z_levels"), bricks=c.get("bricks"),
                         nest=c.get("nest"),
                         box=(c["state"].bmin, c["state"].bmax))
    tracer.set_phase(scattering.liquid(),
                     scattering.ice() if c["ice"] is not None else None,
                     scattering.rain() if c.get("rain") is not None else None,
                     peak_share=c["peak_share"])
    return tracer, tracer.render(c["state"], c["view"], spp=c["spp"],
                                 air=c["air"], **c["render"])


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    chrome.needed(gpu=True)
    cases = scenes()
    data, meta = phase_package()
    work = tmp_path_factory.mktemp("browser")
    (work / "in.json").write_text(json.dumps({
        "phase": {"meta": meta, "data": b64(data)},
        "cases": [browser_case(c) for c in cases]}))
    chrome.run_tool("pathtrace_parity.mjs", "--input", work / "in.json",
                    "--output", work / "out.json", timeout=900)
    browser = json.loads((work / "out.json").read_text())["results"]
    out = {}
    for c in cases:
        tracer, r = python_render(c)
        out[c["label"]] = (c, tracer, r, browser[c["label"]])
    return out


LABELS = [c["label"] for c in scenes()]


def words(text, dtype=np.uint32):
    return np.frombuffer(base64.b64decode(text), dtype)


@pytest.mark.parametrize("label", LABELS)
def test_the_hosts_hand_the_shader_the_same(both, label):
    """The same uniform block, majorants and parameters (all but the round's
    tickets and first sample, which the browser's smaller rounds change)."""
    c, tracer, r, b = both[label]
    np.testing.assert_array_equal(
        words(b["uniforms"], np.float32),
        pack_uniforms(c["state"], c["view"],
                      field=tracer._store.shape).reshape(-1))
    np.testing.assert_array_equal(words(b["majorants"], np.float32),
                                  tracer.majorants().reshape(-1))
    params, _ = pt.path_params(
        shape=c["shape"], bmin=c["state"].bmin, bmax=c["state"].bmax, brick=4,
        render_size=c["view"].render_size, fov=c["view"].fov,
        liquid_coalbedo=scattering.liquid().coalbedo,
        ice_coalbedo=None if c["ice"] is None else scattering.ice().coalbedo,
        rain_coalbedo=None if c.get("rain") is None
        else scattering.rain().coalbedo,
        peak_share=c["peak_share"], sea=c["state"].ocean_enabled,
        wind_speed=c["render"].get("wind_speed"),
        air=pt.air_numbers(c["air"]),
        sun_irradiance=pt.radiance.SUN_IRRADIANCE,
        escape_radiance=(0.0, 0.0, 0.0),
        sun_half_angle_deg=pt.SUN_HALF_ANGLE_DEG, shadow_roulette=0.1,
        weight_roulette=0.1, aim=0.0,
        sun_roulette=c["render"].get("sun_roulette", 0.3),
        seed=c["render"]["seed"], steps=64, walk=4, sea_range_m=None,
        air_unshadowed=False,
        z_levels=c.get("z_levels"))
    theirs = words(b["params"])
    keep = np.ones(params.size, bool)
    members = pt.params_layout().members
    for name in ("steps", "tickets", "sample_base"):
        keep[members[name].word] = False
    np.testing.assert_array_equal(theirs[keep], params.view(np.uint32)[keep])


@pytest.mark.parametrize("label", LABELS)
def test_the_films_agree(both, label):
    c, _, r, b = both[label]
    assert b["complete"] and r.complete
    assert b["violations"] == 0 and r.violations == 0
    assert b["spp"] == c["spp"] and (r.film[..., 9] == c["spp"]).all()
    assert np.all(r.mean @ pt.LUM >= 0) and np.mean(r.mean @ pt.LUM) > 0
    assert b["progress"]["rising"]
    assert b["progress"]["last"] == b["progress"]["total"]
    if c["browser"].get("checkpoints"):
        assert b["checkpoints"] == c["spp"] // c["browser"]["roundSpp"] - 1
    theirs = words(b["film"]).reshape(r.film.shape)
    same = np.all(theirs == r.film, axis=-1)
    print(f"{label}: {same.mean():.1%} of pixels the same to the bit")
    if same.all():
        return
    # Not the same film: the same picture, to the noise.
    resolved = pt.resolve_film(theirs, max(pt.radiance.SUN_IRRADIANCE))
    lum_py = r.mean @ pt.LUM
    lum_js = resolved["mean"] @ pt.LUM
    z = (lum_js - lum_py) / np.sqrt(r.luminance_se ** 2
                                    + resolved["luminance_se"] ** 2 + 1e-30)
    assert np.mean(np.abs(z) > 4) < 0.002, np.sort(np.abs(z).ravel())[-10:]
    se_mean = np.sqrt((r.luminance_se ** 2).sum()) / lum_py.size
    assert abs(lum_js.mean() - lum_py.mean()) < 4 * np.sqrt(2) * se_mean


def test_a_stop_keeps_the_last_round_and_resumes(both):
    """Stopped in its second round, a trace gives the film at its first
    round's end; carried on from there, or from a checkpoint, it fills the
    film the unbroken trace fills; and a checkpoint will not carry on a
    trace with another seed, nor one from a film laid out otherwise."""
    label = "tiled, ice, humid haze, small rounds and lanes"
    c, _, _, b = both[label]
    assert b["resumed"]["same"]
    s = b["stopped"]
    assert not s["complete"] and s["spp"] == c["browser"]["roundSpp"]
    assert s["atCheckpoint"] and s["restSame"]
    assert "another scene" in s["refused"]
    assert "16 words a pixel" in s["refusedOld"], s["refusedOld"]
