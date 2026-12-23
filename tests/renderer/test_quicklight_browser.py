"""The quick light in the browser (web/soar/quicklight.js) against Python's
(cloudyview/soar/quicklight.py): the same fields, suns and air through both
hosts, and what they make compared: the parameters word for word, and the
light, what the march reads of it, and a picture in it closely.

Each field is lit under two suns, the second from a draft's few directions
(quickscreen.js) and beside the first as the app makes it (LightMarcher.beside), so this also holds that a light made beside another
is the light made alone, as Python makes each.

Needs what test_witness_browser.py needs.
"""

import json
import math

import numpy as np
import pytest

from cloudyview import ice_share, scattering
from cloudyview.atmosphere import Air
from cloudyview.radiance import SUN_IRRADIANCE
from cloudyview.soar import lightbake as lb
from cloudyview.soar import lightmarch as lm
from cloudyview.soar import quicklight as ql
from cloudyview.soar.uniforms import ViewState
from tests import chrome
from tests.phase_package import phase_package
from tests.renderer.test_witness_browser import b64, clouds, js_view, words

WIND = 7.0
HUMIDITY = 0.8
DRAFT = (4, 4)


def cases():
    shape = (48, 40, 24)
    z = 410.0 + np.cumsum(np.r_[0.0, 20.0 * 1.095 ** np.arange(23)])
    bottom, top = z[0] - 0.5 * (z[1] - z[0]), z[-1] + 0.5 * (z[-1] - z[-2])
    ice, rain = np.random.default_rng(4).integers(
        0, 256, (2, *ice_share.coarse_shape(shape)), dtype=np.uint8)
    return {
        "open": dict(
            periodic=False, shape=shape, bmin=[0.0, 0.0, 500.0],
            bmax=[4800.0, 4000.0, 2900.0], z_levels=None,
            sigma=clouds(shape, 1), ice=None, rain=None,
            asks=[(160.0, 30.0, 4e-5, ql.DIRECTIONS), (200.0, 55.0, 1e-5, DRAFT)],
            camera=([2400.0, -3500.0, 700.0], 5.0, 8.0, 60.0)),
        "tiled, uneven levels, ice and rain": dict(
            periodic=True, shape=shape, bmin=[0.0, 0.0, float(bottom)],
            bmax=[4800.0, 4000.0, float(top)], z_levels=z.tolist(),
            sigma=clouds(shape, 4), ice=ice, rain=rain,
            asks=[(250.0, 45.0, 5e-5, ql.DIRECTIONS), (80.0, 12.0, 5e-5, DRAFT),
                  (80.0, 12.0, 2e-5, ql.DIRECTIONS)],
            camera=([1000.0, 200.0, 2600.0], 40.0, -35.0, 80.0))}


def view_of(c, azimuth, elevation) -> ViewState:
    position, az, el, fov = c["camera"]
    return ViewState(camera_position=position, azimuth=az, elevation=el,
                     fov=fov, output_size=(48, 40), render_size=(48, 40),
                     sun_azimuth=azimuth, sun_elevation=elevation)


def margin(c, elevation) -> float:
    return 0.0 if c["periodic"] else (
        c["bmax"][2] / math.tan(math.radians(elevation)))


def python_lights(c):
    field = lb.FieldOnDevice(c["sigma"], bmin=c["bmin"], bmax=c["bmax"],
                             periodic=c["periodic"], ice_fraction=c["ice"],
                             rain_fraction=c["rain"],
                             z_levels=c["z_levels"])
    baker = lb.LightBaker(field)
    quick = ql.QuickLight(baker)
    phases = dict(liquid=scattering.liquid(),
                  ice=scattering.ice() if c["ice"] is not None else None,
                  rain=scattering.rain() if c["rain"] is not None else None)
    out = []
    for azimuth, elevation, haze, directions in c["asks"]:
        light = quick.outline(
            sun_azimuth=azimuth, sun_elevation=elevation,
            sun_irradiance=SUN_IRRADIANCE, wind_speed=WIND,
            air=Air(haze_dry=haze, relative_humidity=HUMIDITY),
            margin=margin(c, elevation), **phases)
        march = lm.LightMarcher(baker, light, lit=False, **phases)
        params = ql.quick_params(
            light, dims=ql.volume_dims(field.shape,
                                       np.subtract(field.bmax, field.bmin)),
            bmin=field.bmin, bmax=field.bmax, mixed=c["ice"] is not None,
            tau_lines=march.tau_lines, directions=directions,
            **{f"{k}_{what}": getattr(v, what, None)
               for k, v in phases.items() for what in ("coalbedo", "asymmetry")})
        light = quick.fill(light, march, directions=directions, **phases)
        march.take(light)
        picture = march.render(view_of(c, azimuth, elevation),
                               wind_speed=WIND, seed=1)
        out.append((params, light, march, picture))
    return out


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    chrome.needed(gpu=True)
    data, meta = phase_package()
    work = tmp_path_factory.mktemp("quicklight")

    def browser_case(label, c):
        shares = ice_share.shares_texels(c["ice"], c["rain"], c["shape"])
        return dict(
            label=label, periodic=c["periodic"], shape=list(c["shape"]),
            bmin=c["bmin"], bmax=c["bmax"], zLevels=c["z_levels"],
            sigma=b64(c["sigma"].astype(np.float16)),
            shares=shares if shares is None else dict(
                ice=c["ice"] is not None, rain=c["rain"] is not None,
                data=b64(shares), shape=list(shares.shape)), windSpeed=WIND,
            asks=[dict(sunAzimuth=a, sunElevation=e, hazeDry=h,
                       margin=margin(c, e), directions=d)
                  for a, e, h, d in c["asks"]],
            view=js_view(view_of(c, *c["asks"][0][:2])))
    (work / "in.json").write_text(json.dumps({
        "phase": {"meta": meta, "data": b64(data)},
        "cases": [browser_case(label, c) for label, c in cases().items()]}))
    chrome.run_tool("quicklight_parity.mjs", "--input", work / "in.json",
                    "--output", work / "out.json", timeout=300)
    browser = json.loads((work / "out.json").read_text())["results"]
    return {label: list(zip(python_lights(c), browser[label]))
            for label, c in cases().items()}


@pytest.mark.parametrize("label", cases())
def test_the_hosts_hand_the_quick_light_the_same(both, label):
    for (params, _, _, _), b in both[label]:
        np.testing.assert_array_equal(words(b["params"]),
                                      np.asarray(params).view(np.uint32))


def halves(text, dims):
    """A texture (dims[2], dims[1], dims[0]) of four halves, without the
    fourth, as (dims..., 3)."""
    return words(text, np.float16).reshape(*dims, 4)[..., :3].astype(np.float64)


def close(theirs, ours, what, *, most=1e-3):
    """Within `most` of each other in the mean over the values that matter,
    those over a hundredth of the largest, and none of those five times as far."""
    theirs, ours = np.asarray(theirs, float), np.asarray(ours, float)
    assert theirs.shape == ours.shape, what
    keep = ours > 0.01 * ours.max()
    off = np.abs(theirs[keep] / ours[keep] - 1.0)
    print(f"{what}: mean {off.mean():.2e}, most {off.max():.2e}")
    assert off.mean() < most and off.max() < 5 * most, what


@pytest.mark.parametrize("label", cases())
def test_the_quick_lights_agree(both, label):
    for (_, light, march, _), b in both[label]:
        scale = float(np.asarray(light.sun_irradiance) @ lb.LUM)
        close(halves(b["flux"], light.sun.shape[:3]) * scale, light.sun, "flux")
        close(halves(b["grid"], light.air_grid.shape[2::-1]).transpose(2, 1, 0, 3),
              light.air_grid, "the air's grid")
        close(words(b["profile"], np.float32).reshape(light.profile.shape),
              light.profile, "profile")
        close(b["seaDown"], lm.sea_down(light.profile_radiance), "sea")
        j = np.concatenate(lm.air_scattered(light.profile_radiance,
                                            light.air["haze_g"]))
        close(words(b["j"], np.float16).reshape(j.shape), j, "air's light")


@pytest.mark.parametrize("label", cases())
def test_the_pictures_in_them_agree(both, label):
    for (_, _, _, picture), b in both[label]:
        close(words(b["radiance"], np.float32).reshape(picture.radiance.shape),
              picture.radiance, "picture")


@pytest.mark.parametrize("label", cases())
def test_no_job_is_long(both, label):
    """A job on the card is short enough for the frames between them, and the
    whole for a sun that is being moved: on any card the jobs are cut to
    BUDGET_S by the last one's time."""
    for _, b in both[label]:
        print(f"{label}: {len(b['jobs'])} jobs, longest {max(b['jobs']):.3f} s; "
              f"{b['seconds']}")
        assert max(b["jobs"]) < 0.25
