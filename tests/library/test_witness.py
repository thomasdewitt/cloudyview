"""witness and bake (cloudyview/witness.py): one bake, many views and
exposures; a saved light; the GPU copy kept between calls; what is refused;
and the command line."""

import dataclasses
import importlib

import numpy as np
import pytest

import cloudyview as cv
from cloudyview import scene

# The package attribute is the function; the module holds bake, release, cli.
W = importlib.import_module("cloudyview.witness")
H = importlib.import_module("cloudyview.held")
develop = importlib.import_module("cloudyview.develop")

PHOTONS = 1 << 20
SIZE = (32, 24)


def small_cloud(scale=1.0):
    """A block of droplets with ice above it, over 1.6 km."""
    n = 16
    x = y = 100.0 * (np.arange(n) + 0.5)
    z = 100.0 * (np.arange(40) + 0.5)
    lwc = np.zeros((n, n, 40), np.float32)
    lwc[4:12, 4:12, 10:20] = 0.5 * scale
    iwc = np.zeros_like(lwc)
    iwc[4:12, 4:12, 17:24] = 0.05
    return cv.CloudField(lwc=lwc, iwc=iwc, x=x, y=y, z=z)


def write_cloud(path):
    """small_cloud() as a NetCDF file, in kg/kg."""
    from netCDF4 import Dataset
    field = small_cloud()
    with Dataset(path, "w") as ds:
        for name, values in (("x", field.x), ("y", field.y), ("z", field.z)):
            ds.createDimension(name, len(values))
            v = ds.createVariable(name, "f8", (name,))
            v.units = "m"
            v[:] = values
        for name, values in (("qc", field.lwc), ("qi", field.iwc)):
            v = ds.createVariable(name, "f4", ("x", "y", "z"))
            v.units = "kg/kg"
            v[:] = values * 1e-3


@pytest.fixture(autouse=True)
def let_go():
    yield
    W.release()


@pytest.fixture(scope="module")
def baked():
    field = small_cloud()
    light = cv.bake(field, photons=PHOTONS, sun_azimuth=200.0,
                    sun_elevation=40.0)
    yield field, light
    W.release()


@pytest.mark.gpu
def test_one_bake_gives_many_views_and_each_view_many_pictures(baked):
    field, light = baked
    seen = []
    fresh = cv.bake(field, photons=PHOTONS, sun_azimuth=200.0,
                    sun_elevation=40.0,
                    progress=lambda done, s: seen.append(done))
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert np.array_equal(fresh.sun, light.sun)            # same seed

    a = cv.witness(field, cv.Camera(azimuth=30, elevation=20), light=light,
                   size=SIZE)
    march = H._held.march
    b = cv.witness(field, cv.Camera(azimuth=200, elevation=5), light=light,
                   size=SIZE)
    assert H._held.march is march                          # not rebuilt
    for view in (a, b):
        assert isinstance(view, cv.RadianceImage)
        assert view.radiance.shape == (SIZE[1], SIZE[0], 3)
        assert np.all(np.isfinite(view.radiance))
        assert view.radiance.min() >= 0
        assert view.standard_error is None
    assert not np.array_equal(a.radiance, b.radiance)
    dark, bright = cv.to_image(a, 0.5), cv.to_image(a, 4.0)
    assert dark.mean() < bright.mean()

    m = a.metadata
    assert m["renderer"] == "witness"
    assert m["sun"] == {"azimuth": 200.0, "elevation": 40.0}
    assert (m["haze"], m["relative_humidity"]) == (
        scene.DEFAULT_HAZE, scene.DEFAULT_RELATIVE_HUMIDITY)
    assert m["ice"] == ["8 columns", "moderate"]
    assert (m["ocean"], m["wind_speed"]) == (True, scene.DEFAULT_WIND_SPEED)
    assert m["periodic"] is False
    assert (m["photons"], m["seed"]) == (PHOTONS, 0)
    assert m["camera"]["azimuth"] == 30


@pytest.mark.gpu
def test_a_saved_light_gives_the_picture_the_one_in_memory_gives(baked,
                                                                 tmp_path):
    field, light = baked
    camera = cv.Camera(azimuth=60, elevation=15)
    here = cv.witness(field, camera, light=light, size=SIZE)
    light.save(tmp_path / "light.npz")
    W.release()
    loaded = cv.load_light(tmp_path / "light.npz")
    assert loaded.ice == ("8 columns", "moderate")
    there = cv.witness(small_cloud(), camera, light=loaded, size=SIZE)
    assert np.array_equal(here.radiance, there.radiance)
    assert here.metadata == there.metadata | {"seconds":
                                              here.metadata["seconds"]}


@pytest.mark.gpu
def test_witness_without_a_light_bakes_one(baked):
    field, light = baked
    camera = cv.Camera(azimuth=10)
    given = cv.witness(field, camera, light=light, size=SIZE)
    own = cv.witness(field, camera, size=SIZE, photons=PHOTONS,
                     sun_azimuth=200.0, sun_elevation=40.0)
    assert np.array_equal(given.radiance, own.radiance)


@pytest.mark.gpu
def test_a_field_changed_in_place_is_its_old_self_until_release(baked):
    _, light = baked
    field = small_cloud()
    camera = cv.Camera(azimuth=10)
    before = cv.witness(field, camera, light=light, size=SIZE)
    field.lwc *= 2.0
    again = cv.witness(field, camera, light=light, size=SIZE)
    assert np.array_equal(before.radiance, again.radiance)
    W.release()
    with pytest.raises(ValueError, match="another field"):
        cv.witness(field, camera, light=light, size=SIZE)


@pytest.mark.gpu
@pytest.mark.parametrize("asked, says", [
    (dict(sun_elevation=30.0), "baked for the sun"),
    (dict(sun_azimuth=10.0), "baked for the sun"),
    (dict(haze=2e-5), "other air"),
    (dict(relative_humidity=0.5), "other air"),
    (dict(ice_habit="plate"), "baked with the ice"),
    (dict(ice_roughness="smooth"), "baked with the ice"),
    (dict(wind_speed=9.0), "over the sea at 5.0 m/s"),
    (dict(ocean=False), "asks for a black floor"),
    (dict(periodic=True), "does not tile"),
    (dict(photons=1 << 22), "photons is the bake's"),
    (dict(seed=3, margin=100.0), "margin, seed are the bake's"),
])
def test_a_light_refuses_what_it_was_not_baked_for(baked, asked, says):
    field, light = baked
    with pytest.raises(ValueError, match=says):
        cv.witness(field, light=light, size=SIZE, **asked)


@pytest.mark.gpu
def test_a_light_given_its_own_values_is_taken(baked):
    field, light = baked
    view = cv.witness(field, light=light, size=SIZE, sun_azimuth=200.0,
                      sun_elevation=40.0, haze=light.air["haze_dry"],
                      relative_humidity=0.8, ice_habit="8 columns",
                      ocean=True, wind_speed=5.0, periodic=False)
    assert view.metadata["sun"]["elevation"] == 40.0


@pytest.mark.gpu
def test_a_light_for_another_field_is_refused(baked):
    _, light = baked
    with pytest.raises(ValueError, match="another field"):
        cv.witness(small_cloud(scale=2.0), light=light, size=SIZE)


@pytest.mark.gpu
def test_a_light_witness_cannot_march_is_refused(baked):
    field, light = baked
    with pytest.raises(ValueError, match="without air"):
        cv.witness(field, light=dataclasses.replace(light, air=None),
                   size=SIZE)
    with pytest.raises(ValueError, match="not one of scattering's habits"):
        cv.witness(field, light=dataclasses.replace(light, ice="custom"),
                   size=SIZE)


def test_the_bake_refuses_a_humidity_field_and_a_sun_below_the_horizon():
    field = small_cloud()
    with pytest.raises(ValueError, match="one relative humidity"):
        cv.bake(field, relative_humidity=np.full(field.shape, 0.5))
    with pytest.raises(ValueError, match="above the horizon"):
        cv.bake(field, sun_elevation=0.0)


@pytest.mark.gpu
def test_the_sea_is_seen_and_lights_the_cloud_and_can_be_left_out(baked):
    field, sea = baked
    black = cv.bake(field, photons=PHOTONS, sun_azimuth=200.0,
                    sun_elevation=40.0, ocean=False)
    assert (sea.wind_speed, black.wind_speed) == (5.0, None)
    assert black.sun.sum() < sea.sun.sum()
    down = cv.Camera(position=(0, 0, 0.9), elevation=-60)
    over_sea = cv.witness(field, down, light=sea, size=SIZE)
    over_black = cv.witness(field, down, light=black, size=SIZE)
    assert over_black.metadata["ocean"] is False
    assert over_black.metadata["wind_speed"] is None
    assert over_black.radiance.sum() < over_sea.radiance.sum()
    with pytest.raises(ValueError, match="over a black floor"):
        cv.witness(field, light=black, size=SIZE, ocean=True)


def test_witness_has_no_nest():
    with pytest.raises(TypeError):
        cv.witness(small_cloud(), nest=small_cloud())


# The command line.

def test_the_command_leaves_unset_flags_to_the_library(monkeypatch):
    asked = {}
    monkeypatch.setattr(W, "main", lambda filename, output, **kw:
                        asked.update(filename=filename, **kw))
    W.cli(["cloud.nc", "--light", "l.npz", "--camera-azimuth", "90",
           "--size", "64", "48"])
    assert asked["filename"] == "cloud.nc" and asked["light"] == "l.npz"
    assert asked["save_light"] is None and asked["size"] == (64, 48)
    assert asked["camera"]["azimuth"] == 90.0
    for name in ("sun_azimuth", "sun_elevation", "haze", "relative_humidity",
                 "ice_habit", "ice_roughness", "ocean", "wind_speed",
                 "periodic", "photons",
                 "margin", "air_grid_m", "seed"):
        assert asked[name] is None, name


def test_the_command_refuses_an_old_glimpse_command(capsys):
    with pytest.raises(SystemExit):
        W.cli(["cloud.nc", "--size", "600", "400", "--quality", "high"])
    err = capsys.readouterr().err
    assert ("--quality belongs to glimpse, which is what witness used to be "
            "called: run this as glimpse cloud.nc --size 600 400 --quality "
            "high") in err
    with pytest.raises(SystemExit):
        W.cli(["cloud.nc", "--lod=0.5"])
    assert "--lod belongs to glimpse" in capsys.readouterr().err


def test_the_command_takes_a_light_or_saves_one_not_both(capsys):
    with pytest.raises(SystemExit):
        W.cli(["cloud.nc", "--light", "a.npz", "--save-light", "b.npz"])
    assert "not allowed with" in capsys.readouterr().err


@pytest.mark.gpu
def test_the_command_bakes_saves_reuses_and_develops(tmp_path, monkeypatch):
    path = tmp_path / "cloud.nc"
    write_cloud(path)
    out = tmp_path / "out"
    light = tmp_path / "cloud.light.npz"
    common = [str(path), "--output", str(out), "--size", *map(str, SIZE)]
    W.cli(common + ["--photons", str(PHOTONS), "--sun-elevation", "40",
                    "--save-light", str(light), "--radiance"])
    first = cv.load_radiance(out / "witness_cloud.npz")
    assert light.exists() and (out / "witness_cloud.png").exists()
    assert first.metadata["photons"] == PHOTONS

    W.release()
    W.cli(common + ["--light", str(light), "--camera-azimuth", "90",
                    "--exposure", "2", "--radiance",
                    "-o", str(out / "east.png")])
    # A name ending in .png is the picture's own, and the first is left be.
    assert (out / "east.png").is_file()
    assert np.array_equal(cv.load_radiance(out / "witness_cloud.npz").radiance,
                          first.radiance)
    turned = cv.load_radiance(out / "east.npz")
    assert turned.metadata["sun"]["elevation"] == 40.0
    assert turned.metadata["camera"]["azimuth"] == 90.0
    assert not np.array_equal(first.radiance, turned.radiance)

    from PIL import Image
    pictures = []
    for exposure in ("0.5", "4"):
        png = tmp_path / f"e{exposure}.png"
        develop.cli([str(out / "witness_cloud.npz"), "--exposure", exposure,
                     "-o", str(png)])
        pictures.append(np.asarray(Image.open(png)).astype(float))
    assert pictures[0].mean() < pictures[1].mean()

    with pytest.raises(ValueError, match="baked for the sun"):
        W.cli(common + ["--light", str(light), "--sun-elevation", "30"])
