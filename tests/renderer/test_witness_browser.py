"""witness in the browser against witness in Python: the same fields, suns,
air and seeds through web/soar/lightbake.js and lightmarch.js in Chrome and
through cloudyview/soar/lightbake.py and lightmarch.py under wgpu, and what
they make compared.

The shaders are one file each and the hosts hand them the same parameters,
which this holds word for word. The bake's counters are integers added in
any order, so where the two compilers (Chrome's Tint, wgpu's naga) round
every float the same way, the two lights are the same to the bit; where
they do not, a photon goes elsewhere, and each cell's flux is held to the
other host's within their noise. The air's profile and grid are summed on
the CPU in float64 by each host, in orders that differ in the last bit, so
they are held to a few float32 ulps.

Needs a GPU for wgpu, node, and a Chrome with --remote-debugging-port
(CLOUDYVIEW_CDP_PORT, default 9333) and a hardware WebGPU adapter;
tools/tint_check.mjs gives the command. Without them it does not run, and the
run says so (tests/chrome.py).
"""

import base64
import gzip
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cloudyview import ice_share, radiance, scattering
from cloudyview.atmosphere import Air
from cloudyview.soar import lightbake as lb
from cloudyview.soar import lightfile
from cloudyview.soar import lightmarch as lm
from cloudyview.soar.uniforms import ViewState, pack_uniforms
from tests import chrome
from tests.phase_package import phase_package


def clouds(shape, seed):
    """Lumps of cloud in clear air, with empty cells."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*(np.arange(n) + 0.5 for n in shape), indexing="ij")
    sigma = np.zeros(shape)
    for _ in range(6):
        c = rng.uniform(0, 1, 3) * np.array(shape)
        r = rng.uniform(2.0, 5.0)
        sigma += rng.uniform(0.005, 0.05) * np.exp(
            -((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / r ** 2)
    return np.where(sigma > 2e-3, sigma, 0.0).astype(np.float32)


def cases():
    out = []
    shape = (32, 24, 16)
    bmin, bmax = [0.0, 0.0, 500.0], [3200.0, 2400.0, 2100.0]
    sun = (160.0, 30.0)
    out.append(dict(
        label="open, hazy air", periodic=False, shape=shape, bmin=bmin,
        bmax=bmax, z_levels=None, sigma=clouds(shape, 1), ice=None,
        air=(4e-5, 0.7), sun=sun,
        bake=dict(margin=bmax[2] / math.tan(math.radians(sun[1])),
                  photons=1 << 20, rounds=4, seed=3),
        browser={},
        views=[dict(camera=([1600.0, -2500.0, 300.0], 5.0, 10.0, 70.0),
                    size=(48, 32), march=dict(seed=2)),
               # The same view with the air above the grid marched, not read
               # from its table (lm_up_fill).
               dict(camera=([1600.0, -2500.0, 300.0], 5.0, 10.0, 70.0),
                    size=(48, 32), march=dict(seed=2, up=False)),
               # And with the march to the sun from every point, a program of
               # its own (DIRECT_TAU).
               dict(camera=([1600.0, -2500.0, 300.0], 5.0, 10.0, 70.0),
                    size=(48, 32), march=dict(seed=2, direct_tau=True)),
               dict(camera=([1600.0, 1200.0, 3500.0], 180.0, -60.0, 60.0),
                    size=(32, 32), march=dict(sub=1, near_voxels=0.0))]))
    # The same field lit over the sea, whose light reaches the cloud and the
    # air, and drawn over it: the sea's glint past the cloud, and the cloud.
    # A million photons, as the sun screen's counts are, not a power of two.
    out.append(dict(
        label="open, over the sea, as bricks", periodic=False, bricks=True,
        shape=shape, bmin=bmin,
        bmax=bmax, z_levels=None, sigma=clouds(shape, 1), ice=None,
        air=(4e-5, 0.7), sun=sun,
        bake=dict(margin=bmax[2] / math.tan(math.radians(sun[1])),
                  photons=1_000_000, rounds=4, seed=3, wind_speed=5.0),
        browser={},
        # The first as the lower tiers fly it: the ray on from the sea at
        # four times the view's step, and the steps growing with distance.
        views=[dict(camera=([1600.0, 4500.0, 1800.0], 160.0, -25.0, 70.0),
                    size=(48, 32), march=dict(seed=7, wind_speed=5.0,
                                              on_step_voxels=2.0,
                                              lod_degrees=1.2)),
               dict(camera=([1600.0, -2500.0, 300.0], 5.0, 10.0, 70.0),
                    size=(48, 32), march=dict(seed=2, wind_speed=5.0,
                                              close_at=0.05))]))
    # Uneven levels, 20 m apart at the bottom and 160 m at the top, tiled,
    # with ice and rain one value per 2 x 2 x 2 voxels as the demos ship it
    # (cloudyview/ice_share.py), and few lanes, so that the lanes are
    # packed; over the sea.
    shape = (32, 32, 24)
    z = 410.0 + np.cumsum(np.r_[0.0, 20.0 * 1.095 ** np.arange(23)])
    bottom = z[0] - 0.5 * (z[1] - z[0])
    top = z[-1] + 0.5 * (z[-1] - z[-2])
    rng = np.random.default_rng(4)
    out.append(dict(
        label="tiled, uneven levels, ice and rain, humid haze, few lanes, as bricks",
        bricks=True,
        periodic=True, shape=shape, bmin=[0.0, 0.0, bottom],
        bmax=[3200.0, 3200.0, top], z_levels=z.tolist(),
        sigma=clouds(shape, 4),
        ice=rng.integers(0, 256, ice_share.coarse_shape(shape),
                         dtype=np.uint8),
        rain=rng.integers(0, 256, ice_share.coarse_shape(shape),
                          dtype=np.uint8),
        air=(3e-5, 0.9), sun=(250.0, 45.0),
        bake=dict(photons=1 << 18, rounds=4, seed=11, lanes=8192,
                  wind_speed=9.0),
        browser=dict(lanes=8192),
        # test_a_light_from_a_file_is_drawn_the_same's limit for this case,
        # and why.
        file_limit=1e-5,
        views=[dict(camera=([1000.0, 200.0, 2600.0], 40.0, -35.0, 80.0),
                    size=(40, 40),
                    march=dict(seed=5, step_voxels=0.25, wind_speed=9.0)),
               dict(camera=([1600.0, 1600.0, 3000.0], 250.0, -40.0, 70.0),
                    size=(32, 32), march=dict(seed=9, wind_speed=9.0))]))
    # A finer field inside, on uneven levels of its own in a field of even
    # ones, tiled: its texture and height table, and the majorants of the two.
    shape, fine = (32, 32, 16), (24, 40, 30)
    z = 710.0 + np.cumsum(np.r_[0.0, 12.0 * 1.04 ** np.arange(29)])
    nest = SimpleNamespace(
        sigma=clouds(fine, 6),
        bmin=[820.0, 930.0, z[0] - 0.5 * (z[1] - z[0])],
        bmax=[1420.0, 1930.0, z[-1] + 0.5 * (z[-1] - z[-2])], z=z)
    out.append(dict(
        label="a finer field inside, on uneven levels, tiled, over the sea",
        periodic=True, shape=shape, bmin=[0.0, 0.0, 300.0],
        bmax=[3200.0, 3200.0, 1900.0], z_levels=None, sigma=clouds(shape, 5),
        nest=nest, ice=None, air=(3e-5, 0.7), sun=(130.0, 50.0),
        bake=dict(photons=1 << 19, rounds=4, seed=13, wind_speed=5.0),
        browser={},
        views=[dict(camera=([1100.0, -200.0, 900.0], 5.0, 2.0, 60.0),
                    size=(48, 32), march=dict(seed=5, wind_speed=5.0)),
               dict(camera=([1100.0, 1400.0, 2600.0], 20.0, -70.0, 50.0),
                    size=(32, 32), march=dict(seed=9, wind_speed=5.0))]))
    return out


def b64(array) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()


def words(text, dtype=np.uint32):
    return np.frombuffer(base64.b64decode(text), dtype)


def shares_of(c):
    """The texture of the shares, as the card holds it."""
    return ice_share.shares_texels(c["ice"], c.get("rain"), c["shape"])


def browser_case(c, light_file=None) -> dict:
    bake = {CAMEL.get(k, k): v for k, v in c["bake"].items() if k != "lanes"}
    bake.update(c["browser"])
    bake.update(sunAzimuth=c["sun"][0], sunElevation=c["sun"][1],
                hazeDry=c["air"][0], relativeHumidity=c["air"][1])
    return dict(
        label=c["label"], periodic=c["periodic"], shape=list(c["shape"]),
        bmin=c["bmin"], bmax=c["bmax"], zLevels=c["z_levels"],
        sigma=b64(c["sigma"].astype(np.float16)), bricks=c.get("bricks"),
        nest=None if c.get("nest") is None else dict(
            sigma=b64(c["nest"].sigma.astype(np.float16)),
            shape=list(c["nest"].sigma.shape), bmin=list(c["nest"].bmin),
            bmax=list(c["nest"].bmax), zLevels=list(c["nest"].z)),
        shares=None if c["ice"] is None and c.get("rain") is None else dict(
            ice=c["ice"] is not None, rain=c.get("rain") is not None,
            data=b64(shares_of(c)), shape=list(shares_of(c).shape)),
        bake=bake, lightFile=light_file, views=[
            dict(view=js_view(view_of(c, v)),
                 march={CAMEL.get(k, k): val for k, val in v["march"].items()})
            for v in c["views"]])


CAMEL = {"near_voxels": "nearVoxels", "step_voxels": "stepVoxels",
         "wind_speed": "windSpeed", "on_step_voxels": "onStepVoxels",
         "lod_degrees": "lodDegrees", "close_at": "closeAt",
         "direct_tau": "directTau"}


def view_of(c, v) -> ViewState:
    position, azimuth, elevation, fov = v["camera"]
    return ViewState(camera_position=position, azimuth=azimuth,
                     elevation=elevation, fov=fov, output_size=v["size"],
                     render_size=v["size"], sun_azimuth=c["sun"][0],
                     sun_elevation=c["sun"][1])


def js_view(v: ViewState) -> dict:
    return dict(camera={"position": list(v.camera_position),
                        "azimuth": v.azimuth, "elevation": v.elevation,
                        "fov": v.fov},
                outputSize=list(v.output_size),
                renderSize=list(v.render_size), sunAzimuth=v.sun_azimuth,
                sunElevation=v.sun_elevation, toneMapGamma=v.tone_map_gamma)


def crystals_and_rain(c) -> dict:
    return dict(ice=scattering.ice() if c["ice"] is not None else None,
                rain=scattering.rain() if c.get("rain") is not None else None)


def python_bake(c):
    field = lb.FieldOnDevice(c["sigma"], bmin=c["bmin"], bmax=c["bmax"],
                             periodic=c["periodic"], ice_fraction=c["ice"],
                             rain_fraction=c.get("rain"),
                             z_levels=c["z_levels"], bricks=c.get("bricks"),
                             nest=c.get("nest"))
    baker = lb.LightBaker(field)
    written = []
    write = baker._write_params
    baker._write_params = lambda p: (written.append(p.copy()), write(p))[1]
    light = baker.bake(
        sun_azimuth=c["sun"][0], sun_elevation=c["sun"][1],
        sun_irradiance=radiance.SUN_IRRADIANCE, liquid=scattering.liquid(),
        **crystals_and_rain(c),
        air=Air(haze_dry=c["air"][0], relative_humidity=c["air"][1]),
        **c["bake"])
    march = lm.LightMarcher(baker, light, liquid=scattering.liquid(),
                            **crystals_and_rain(c))
    views = [march.render(view_of(c, v), **v["march"]) for v in c["views"]]
    return field, baker, light, written, march, views


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    chrome.needed(gpu=True)
    data, meta = phase_package()
    work = tmp_path_factory.mktemp("witness")
    python, files = {}, {}
    for c in cases():
        python[c["label"]] = baked = python_bake(c)
        light = baked[2]
        if c.get("nest") is not None:       # a file's light is of one field
            files[c["label"]] = None
            continue
        files[c["label"]] = base64.b64encode(gzip.compress(
            lightfile.light_bytes(light, z_levels=c["z_levels"]))).decode()
    (work / "in.json").write_text(json.dumps({
        "phase": {"meta": meta, "data": b64(data)},
        "cases": [browser_case(c, files[c["label"]]) for c in cases()]}))
    chrome.run_tool("witness_parity.mjs", "--input", work / "in.json",
                    "--output", work / "out.json", timeout=900)
    browser = json.loads((work / "out.json").read_text())["results"]
    return {c["label"]: (c, python[c["label"]], browser[c["label"]])
            for c in cases()}


LABELS = [c["label"] for c in cases()]
# What each round sets: the events a dispatch takes, the round's photons and
# first photon, the source, and the three units.
OF_THE_ROUND = ("steps", "tickets", "photon_base", "source", "unit",
                "level_unit", "grid_unit")


@pytest.mark.parametrize("label", LABELS)
def test_the_hosts_hand_the_bake_the_same(both, label):
    """The same uniform block, majorants, and parameters: all words but the
    round's, and those as the first round sets them."""
    c, (field, baker, light, written, _, _), b = both[label]
    view = ViewState(camera_position=list(field.bmin), azimuth=0.0,
                     elevation=0.0, fov=40.0, output_size=(64, 64),
                     render_size=(64, 64), sun_azimuth=c["sun"][0],
                     sun_elevation=c["sun"][1])
    np.testing.assert_array_equal(
        words(b["uniforms"], np.float32),
        pack_uniforms(field.scene_state(), view,
                      field=field.store.shape).reshape(-1))
    np.testing.assert_array_equal(words(b["majorants"], np.float32),
                                  baker.majorants().reshape(-1))
    # The page's grid with each pass cut into submits of 64 cells
    # (bricks.js SUBMIT_READS): the same words.
    assert baker.cells > 2 * 64
    np.testing.assert_array_equal(words(b["majorantsCut"]),
                                  words(b["majorants"]))
    theirs = words(b["params"])
    ours = written[-1].view(np.uint32)
    keep = np.ones(ours.size, bool)
    members = lb.params_layout().members
    for name in OF_THE_ROUND:
        keep[members[name].word] = False
    np.testing.assert_array_equal(theirs[keep], ours[keep])


@pytest.mark.parametrize("label", LABELS)
def test_the_lights_agree(both, label):
    c, (field, baker, light, written, _, _), b = both[label]
    assert b["stats"]["violations"] == 0
    assert b["progress"]["rising"]
    assert b["progress"]["last"] == b["progress"]["total"]
    assert b["air"] == light.air
    assert b["windSpeed"] == light.wind_speed
    assert tuple(b["airGridDims"]) == light.air_grid.shape[:3]
    assert tuple(b["airGridCell"]) == light.air_grid_cell
    assert tuple(b["airGridLo"]) == light.air_grid_lo
    assert b["margin"] == light.margin
    assert (b["ice"] if b["ice"] is None else tuple(b["ice"])) == light.ice
    assert b["phase"] == light.phase
    np.testing.assert_array_equal(words(b["complete"], np.uint8),
                                  light.complete.reshape(-1))
    assert b["stats"]["units"] == light.stats["sun"]["units"]
    sun = words(b["sun"], np.float32).reshape(light.sun.shape)
    same = np.all(sun == light.sun, axis=-1)
    print(f"{label}: {same.mean():.1%} of cells' flux the same to the bit")
    if not same.all():
        se = np.sqrt(light.sun_se ** 2 + words(b["sunSe"], np.float32)
                     .reshape(light.sun_se.shape) ** 2) + 1e-30
        z = np.abs((sun - light.sun) @ lb.LUM) / se
        assert np.mean(z[light.complete] > 4) < 0.002
    for name, ours in (("profile", light.profile),
                       ("profileRadiance", light.profile_radiance),
                       ("airGrid", light.air_grid)):
        theirs = words(b[name], np.float32).reshape(ours.shape)
        np.testing.assert_allclose(theirs, ours, rtol=3e-7, atol=0,
                                   err_msg=name)


@pytest.mark.parametrize("label", LABELS)
def test_the_hosts_hand_the_march_the_same(both, label):
    """The same grids of the optical depth toward the sun and of how far a
    ray may hop, and for each view the same uniform block and parameters (but
    the row a dispatch starts at)."""
    c, (field, baker, light, _, march, _), b = both[label]
    np.testing.assert_array_equal(words(b["hops"]),
                                  march.read_hops().reshape(-1))
    np.testing.assert_array_equal(words(b["tau"], np.float32),
                                  march.read_tau().reshape(-1))
    for v, theirs in zip(c["views"], b["views"]):
        view = view_of(c, v)
        np.testing.assert_array_equal(
            words(theirs["uniforms"], np.float32),
            pack_uniforms(field.scene_state(), view,
                      field=field.store.shape).reshape(-1))
        table = march.sea_sky
        assert (table is not None) == ("wind_speed" in v["march"]
                                       and light.air is not None)
        # direct_tau says which program marches, and is in no parameter.
        said = {k: x for k, x in v["march"].items() if k != "direct_tau"}
        ours = march._params(view.output_size, fov=view.fov,
                             sea_sky=table and table.params("guided"),
                             **{"sub": lm.SUB, "step_voxels": lm.STEP_VOXELS,
                                "seed": 0, **said})
        np.testing.assert_array_equal(words(theirs["params"]),
                                      ours.view(np.uint32))


# The march draws, at every stretch of air it gathers, whether the stretch's
# point takes the place of the one its cell of the air holds (lm_air_gather). A
# draw within rounding of that choice falls one way under one compiler and the
# other way under the other, and the cell's light is then read somewhere else:
# as good a sample, but not the same one. These are the share of a picture's
# pixels that may differ so, and by how much of its largest value (seen on the
# RTX 5080, 2026-12-21: 1 of 1600, by 1e-4 of it).
OTHER_DRAW_SHARE = 2e-3
OTHER_DRAW_MOST = 1e-2


def assert_the_same_but_for_draws(theirs, ours, limit, what):
    """Every channel within `limit` (an array like `ours`), but in
    OTHER_DRAW_SHARE of the pixels, and there within OTHER_DRAW_MOST of the
    picture's largest value."""
    off = np.abs(theirs - ours)
    other = np.any(off > limit, axis=-1)
    assert other.mean() <= OTHER_DRAW_SHARE, (what, other.mean(), off.max())
    assert off.max() <= OTHER_DRAW_MOST * ours.max(), (what, off.max())


@pytest.mark.parametrize("label", LABELS)
def test_the_pictures_agree(both, label):
    c, (_, _, _, _, _, views), b = both[label]
    for v, ours, theirs in zip(c["views"], views, b["views"]):
        h, w = ours.radiance.shape[:2]
        radiance = words(theirs["radiance"], np.float32).reshape(h, w, 3)
        same = np.all(radiance == ours.radiance, axis=-1)
        print(f"{label}, {v['camera']}: {same.mean():.1%} of pixels the same "
              f"to the bit")
        assert_the_same_but_for_draws(
            radiance, ours.radiance,
            1e-4 * ours.radiance + 1e-6 * ours.radiance.max(),
            (label, v["camera"]))


@pytest.mark.parametrize("label", LABELS)
def test_the_bands_of_a_picture_are_the_picture(both, label):
    """The march on screen as a frame draws it (lm_screen, tone mapped, with
    the motion guide), in bands of 1, 3 and 5 pairs of rows spread over the
    picture, each band a submit of its own (web/soar/bands.js): the sample
    and the guide are the ones drawn in one pass, to the byte. A pixel's ray
    does not depend on the scissor it is drawn under. The screen has no
    march to the sun from every point (direct_tau)."""
    c, _, b = both[label]
    flown = [v for v in c["views"] if not v["march"].get("direct_tau")]
    assert len(b["bands"]) == len(flown)
    for v, r in zip(flown, b["bands"]):
        assert tuple(r["size"]) == tuple(v["size"])
        # The comparison says something: a picture of many values, and the
        # same when drawn whole a second time.
        assert r["values"] > 100, (label, v["camera"], r)
        assert r["again"], (label, v["camera"])
        assert r["bands"] == {"1": True, "3": True, "5": True}, (
            label, v["camera"], r)
        assert r["pairs"] > 5


@pytest.mark.parametrize("label", [c["label"] for c in cases()
                                   if c.get("nest") is None])
def test_a_light_from_a_file_is_drawn_the_same(both, label):
    """Python's light written to a file (lightfile.py) and read in the
    browser (lightfile.js) holds what the browser's own light holds, to the
    byte, and draws Python's pictures: to within a millionth of the picture's
    largest value in each channel, but for a draw that falls the other way
    (OTHER_DRAW_SHARE). Tint and naga compile the march to results that differ
    in the last place in some pixels (2026-12-17, the sea's facets: at most
    1.5e-5 at 135, in up to 2.3 % of pixels; since the air is taken in cells
    of its own, 2026-12-21, over a black floor too: as much, in 1 to 2 %).
    What the march is handed is held to the bit by
    test_the_hosts_hand_the_march_the_same, so this loses nothing a host
    could hide behind.

    The tiled case is held to a hundred-thousandth instead (its
    `file_limit`). Since dc302ea, which gave the march its step by angle
    and a hop's end on that tiling (lightmarch/field.wgsl lm_hop_end), the hosts
    differ on the RTX 5080 in the last places of 15 to 30 % of its pixels
    where 1.7 % did before, by at most 9e-6 of the largest value (2026-12-21).
    It is how the loop is compiled and not the arithmetic: counting the hop's
    steps in products with no log or exp, the hop's count taken out of its
    sum, and the step left alone where the angle is 0 each gave the same
    pixels (2026-12-19). Which expression the two compilers round apart was
    not found. On the Radeon 610M, both hosts on that card, the case passed at
    1e-6 then."""
    c, (_, _, light, _, _, views), b = both[label]
    assert b["fileSame"] == {"flux": True, "j": True, "grid": True,
                             "profile": True}
    assert b["fileFloor"] == lightfile.floor_of(light) == b["floor"]
    for v, ours, theirs in zip(c["views"], views, b["fileViews"]):
        h, w = ours.radiance.shape[:2]
        radiance = words(theirs["radiance"], np.float32).reshape(h, w, 3)
        most = ours.radiance.reshape(-1, 3).max(axis=0)
        off = np.abs(radiance - ours.radiance) / most
        print(f"{label}, {v['camera']}: off by at most {off.max():.1e} of "
              f"the largest value, {np.any(off > 1e-6, axis=-1).mean():.2%} "
              f"of pixels by over 1e-6")
        assert_the_same_but_for_draws(radiance, ours.radiance,
                                      c.get("file_limit", 1e-6) * most,
                                      (label, v["camera"]))


@pytest.mark.parametrize("label", [c["label"] for c in cases() if c.get("views")])
def test_the_page_refuses_a_grid_with_a_slab_not_written(both, label):
    """A job the driver ends part-way is reported to the page as done (its
    slabs once left 612 of 640 planes unwritten with no error). With the
    first slab's job left out of a change of grid (setTauDivisor), the fill
    throws by lm_tau's count of what it wrote, and the marcher keeps the
    grid, the even light and the divisor it had."""
    short = both[label][2]["shortFill"]
    assert short["jobs"] >= 1
    assert "pairs of texels were written" in short["threw"]
    assert short["kept"] is True


@pytest.mark.parametrize("label", [c["label"] for c in cases() if c.get("views")])
def test_the_page_refuses_an_even_light_not_written(both, label):
    """With the even term's jobs left out the page throws by lm_even's
    count of the cells it wrote. The pass is in more than one job, none of
    them the whole of it (on a weak card the whole was most of a second)."""
    short = both[label][2]["shortEven"]
    assert short["jobs"] >= 2
    assert "0 of its" in short["threw"]
    assert "cells were written" in short["threw"]


@pytest.mark.parametrize("label", [c["label"] for c in cases() if c.get("views")])
def test_a_change_of_grid_is_cancelled_during_the_even_pass(both, label):
    """Cancel is heard between the even pass's jobs as between the fill's
    slabs (on Utah on an integrated card the pass is over a second), and
    the marcher keeps the grid, the even light and the divisor it had."""
    cancel = both[label][2]["evenCancel"]
    assert cancel["threw"] == "cancelled in the even pass"
    assert cancel["heard"] == 1
    assert cancel["kept"] is True


@pytest.mark.parametrize("label", [c["label"] for c in cases()])
def test_the_page_refuses_a_round_not_folded(both, label):
    """With lb_fold's jobs left out the page's bake throws by the fold's
    count of the cells it folded, in its first round."""
    short = both[label][2]["shortFold"]
    assert "0 of the" in short and "cells were folded in round 0" in short
