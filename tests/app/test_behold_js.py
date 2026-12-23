"""web/soar/behold.js against its Python, under node: the air a capture
traces in (atmosphere.py, pathtracer.air_numbers); and web/soar/highlight.js,
what every renderer's automatic exposure goes by, against image.py's. No GPU. Skips without node."""

import json
import os
import shutil
import subprocess
import textwrap

import numpy as np
import pytest

from cloudyview import atmosphere, image
from cloudyview.radiance import SUN_IRRADIANCE
from cloudyview.soar import pathtracer as pt

from tests.conftest import REPO

BEHOLD_JS = REPO / "web" / "soar" / "behold.js"
DEVELOPING_JS = REPO / "web" / "soar" / "viewer" / "developing.js"
HIGHLIGHT_JS = REPO / "web" / "soar" / "highlight.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def run_node(body: str, payload):
    js = (f'import * as B from "{BEHOLD_JS.as_uri()}";\n'
          'import { readFileSync } from "node:fs";\n'
          'const INPUT = JSON.parse(readFileSync(process.env.INPUT_FILE, '
          '"utf8"));\n' + textwrap.dedent(body))
    path = REPO / "temp" / f"behold_js_{os.getpid()}.json"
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
    import importlib
    behold = importlib.import_module("cloudyview.behold")
    got = run_node("""
        console.log(JSON.stringify(Object.fromEntries(INPUT.map((k) => [k, B[k]]))));
    """, ["RAYLEIGH", "RAYLEIGH_HEIGHT_M", "HAZE_HEIGHT_M", "HAZE_ALBEDO",
          "HAZE_G", "HAZE_GROWTH", "RH_CAP", "DEFAULT_HAZE",
          "DEFAULT_RELATIVE_HUMIDITY", "DEFAULT_WIND_SPEED"])
    for name in ("DEFAULT_HAZE", "DEFAULT_RELATIVE_HUMIDITY",
                 "DEFAULT_WIND_SPEED"):
        assert got.pop(name) == getattr(behold, name), name
    for name, value in got.items():
        want = getattr(atmosphere, name)
        assert value == (list(want) if isinstance(want, tuple) else want), name


@pytest.mark.parametrize("haze, humidity", [
    (5e-5, 0.8), (0.0, 0.5), (1e-4, 0.0), (3e-5, 0.98), (3e-5, 0.999)])
def test_the_air_is_air_numbers(haze, humidity):
    got = run_node("""
        console.log(JSON.stringify(B.airNumbers(INPUT)));
    """, {"hazeDry": haze, "relativeHumidity": humidity})
    want = pt.air_numbers(atmosphere.Air(haze_dry=haze,
                                         relative_humidity=humidity))
    most = got.pop("haze_most")
    assert most == pytest.approx(want.pop("haze_most"), rel=1e-15, abs=0)
    assert got == want


@pytest.mark.parametrize("brightness, shape", [
    (4.0, (50, 80)),         # so bright the meter stops at its floor
    (1.0, (90, 160)),        # a bright picture: the meter darkens it
    (0.05, (73, 101)),       # a dim one: up to the cap
    (0.25, (37, 61)),        # in between, and pixels not a multiple of 100
    (1e-3, (1, 1)),          # one pixel
])
def test_the_exposure_is_image_pys(brightness, shape):
    """The exposure the panel meters is image.auto_exposure's, on the same
    float32 radiance behold's CLI meters."""
    rng = np.random.default_rng(int(brightness * 1000) + shape[0])
    radiance = (rng.uniform(0.0, 1.0, shape + (3,)) ** 4
                * 30000.0 * brightness).astype(np.float32)
    got = run_node(f"""
        import {{ exposureOf }} from "{DEVELOPING_JS.as_uri()}";
        import {{ highlight }} from "{HIGHLIGHT_JS.as_uri()}";
        console.log(JSON.stringify(
          exposureOf(highlight(Float32Array.from(INPUT.mean), {{ scale: INPUT.scale }}),
                     INPUT.whitePoint)));
    """, {"mean": radiance.ravel().astype(float).tolist(), "whitePoint": 15.0,
          "scale": (np.pi / np.asarray(SUN_IRRADIANCE)).tolist()})
    want = image.auto_exposure(image.RadianceImage(radiance), 15.0)
    assert got == pytest.approx(want, rel=1e-12, abs=0)


def test_the_suns_disc_does_not_set_the_exposure():
    """A few pixels of the disc, some 46000 walls bright, count as SATURATION
    each: the same view with the disc behind something small is exposed alike.
    And padded rows, as the page's meter reads them, are metered as packed."""
    rng = np.random.default_rng(5)
    wall = np.asarray(SUN_IRRADIANCE) / np.pi
    radiance = (rng.uniform(0.0, 2.0, (108, 192, 1)) * wall).astype(np.float32)
    without = image.auto_exposure(image.RadianceImage(radiance))
    radiance[50, 100:102] = 46000 * wall
    sun = image.auto_exposure(image.RadianceImage(radiance))
    assert without == image.AUTO_LIMITS[1] and sun == without
    padded = np.full((108, 256, 4), 1e9, np.float32)
    padded[:, :192, :3] = radiance
    got = run_node(f"""
        import {{ highlight }} from "{HIGHLIGHT_JS.as_uri()}";
        const {{ scale }} = INPUT;
        console.log(JSON.stringify([
          highlight(Float32Array.from(INPUT.packed), {{ scale }}),
          highlight(Float32Array.from(INPUT.padded),
                    {{ scale, stride: 4, width: 192, row: 1024 }})]));
    """, {"scale": (1 / wall).tolist(), "packed": radiance.ravel().astype(float).tolist(),
          "padded": padded.ravel().astype(float).tolist()})
    assert got[0] == got[1] < 2.5


def test_no_light_is_black_at_the_default():
    """image.auto_exposure raises on a picture with no light; the panel keeps
    to the default exposure."""
    radiance = np.zeros((4, 5, 3), np.float32)
    with pytest.raises(ValueError, match="no light"):
        image.auto_exposure(image.RadianceImage(radiance))
    got = run_node(f"""
        import * as K from "{(BEHOLD_JS.parent / "constants.js").as_uri()}";
        import {{ exposureOf }} from "{DEVELOPING_JS.as_uri()}";
        import {{ highlight }} from "{HIGHLIGHT_JS.as_uri()}";
        const none = highlight(new Float32Array(60));
        console.log(JSON.stringify([none, exposureOf(none, 15) - K.DEFAULT_EXPOSURE]));
    """, None)
    assert got == [0, 0]


@pytest.mark.parametrize("nest", [None, "/run/inner"])
def test_the_saved_command_is_this_render(monkeypatch, nest):
    """The PNG's reproduction command, read by behold's own CLI, asks for
    the render the browser made: its file, view, air, samples and look, and
    the finer field that was in it, though the app has since let that go."""
    import importlib
    import shlex
    from tests.conftest import REPO as repo
    beholding = (repo / "web" / "soar" / "viewer" / "beholding.js").as_uri()
    commands = (repo / "web" / "soar" / "viewer" / "commands.js").as_uri()
    run = {"size": [320, 180], "spp": 1024, "done": 512, "status": "stopped",
           "seed": 0, "haze": 7.5e-5, "humidity": 0.62, "wind": 3.25,
           "relative": [0.125, -0.5, -0.875], "sun": [135.0, 22.5],
           "state": {"periodic": True},
           "view": {"camera": {"azimuth": 270.0, "elevation": -3.5,
                               "fov": 60.0}},
           "camera": {"exposure": 2.5, "gamma": 1.66, "whitePoint": 15.0,
                      "contrast": 1.1},
           "nest": nest and {"name": nest}}
    got = run_node(f"""
        import {{ beholding }} from "{beholding}";
        import {{ commands }} from "{commands}";
        const app = {{}};
        for (const m of [beholding, commands]) {{
          Object.defineProperties(app, Object.getOwnPropertyDescriptors(m));
        }}
        app.scene = {{ sourceName: "my cloud.nc", liquidVar: "QC", nest: null,
                      groupPath: INPUT.nest && "/run/outer" }};
        console.log(JSON.stringify(app.beholdMetadata(INPUT)));
    """, run)
    asked = {}
    behold = importlib.import_module("cloudyview.behold")
    monkeypatch.setattr(behold, "main",
                        lambda filename, output, **kw: asked.update(
                            filename=filename, **kw))
    behold.cli(shlex.split(got["reproduction_command"])[1:])
    assert asked["filename"] == "my cloud.nc"
    assert asked["camera"] == {"position": [0.125, -0.5, -0.875],
                               "azimuth": 270.0, "elevation": -3.5,
                               "fov": 60.0}
    assert (asked["spp"], asked["size"], asked["seed"]) == (1024, (320, 180), 0)
    assert (asked["sun_azimuth"], asked["sun_elevation"]) == (135.0, 22.5)
    assert (asked["haze"], asked["relative_humidity"], asked["wind_speed"]) \
        == (7.5e-5, 0.62, 3.25)
    assert asked["periodic"] and asked["ocean"]
    picture = asked["picture"]
    assert (picture.exposure, picture.gamma, picture.white_point,
            picture.contrast) == (2.5, 1.66, 15.0, 1.1)
    assert asked["load"]["liquid_water_var"] == "QC"
    assert asked["nest_group"] == nest == got["render"]["nest"]
    assert asked["load"].get("dataset_group") == (nest and "/run/outer")
    assert got["render"]["renderer"] == "behold-web"
    assert (got["render"]["spp"], got["render"]["spp_asked"],
            got["render"]["complete"]) == (512, 1024, False)
