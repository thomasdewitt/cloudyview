"""web/soar/behold.js against its Python, under node: the air a capture
traces in (atmosphere.py, pathtracer.air_numbers) and the picture made of
what it traced (image.py). No GPU. Skips without node."""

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
          "HAZE_G", "HAZE_GROWTH", "RH_CAP", "TONE_MAP_SHOULDER",
          "DEFAULT_HAZE", "DEFAULT_RELATIVE_HUMIDITY", "DEFAULT_WIND_SPEED"])
    assert got.pop("TONE_MAP_SHOULDER") == image.TONE_MAP_SHOULDER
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


def test_the_picture_is_image_pys():
    """Relative radiance (radiance pi / SUN_IRRADIANCE) through the tone
    curve, as image.to_image makes a picture at a given exposure."""
    rng = np.random.default_rng(2)
    radiance = np.concatenate([
        rng.uniform(0.0, 800.0, (200, 3)),          # sky and shade
        rng.uniform(800.0, 30000.0, (200, 3)),      # sunlit cloud, the shoulder
        np.zeros((1, 3)), np.full((1, 3), 1e7)])
    looks = [dict(exposure=4.0, gamma=1.66, whitePoint=15.0, contrast=1.0),
             dict(exposure=1.3, gamma=2.2, whitePoint=6.0, contrast=1.4)]
    got = run_node("""
        const { mean, looks } = INPUT;
        console.log(JSON.stringify(looks.map((look) =>
          Array.from(B.beholdPicture(mean, mean.length / 3, 1, look)))));
    """, {"mean": radiance.ravel().tolist(), "looks": looks})
    relative = radiance * (np.pi / np.asarray(SUN_IRRADIANCE))
    for look, rgba in zip(looks, got):
        want = image.tone_map(relative, look["exposure"], look["gamma"],
                              look["whitePoint"], look["contrast"])
        rgba = np.asarray(rgba, np.float64).reshape(-1, 4)
        assert np.all(rgba[:, 3] == 255)
        # Rounded to nearest: within half a level, and a level apart only
        # where the value sits on a half.
        assert np.max(np.abs(rgba[:, :3] - want * 255)) <= 0.5 + 1e-9


def test_the_saved_command_is_this_render(monkeypatch):
    """The PNG's reproduction command, read by behold's own CLI, asks for
    the render the browser made: its file, view, air, samples and look."""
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
           "look": {"exposure": 2.5, "gamma": 1.66, "whitePoint": 15.0,
                    "contrast": 1.1}}
    got = run_node(f"""
        import {{ beholding }} from "{beholding}";
        import {{ commands }} from "{commands}";
        const app = {{}};
        for (const m of [beholding, commands]) {{
          Object.defineProperties(app, Object.getOwnPropertyDescriptors(m));
        }}
        app.scene = {{ sourceName: "my cloud.nc", groupPath: null,
                      liquidVar: "QC" }};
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
    assert got["render"]["renderer"] == "behold-web"
    assert (got["render"]["spp"], got["render"]["spp_asked"],
            got["render"]["complete"]) == (512, 1024, False)
