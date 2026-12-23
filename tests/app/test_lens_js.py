"""The lens's two hosts, cloudyview/soar/lens.py and web/soar/renderer/lens.js,
step its water at the same times and hand the shader the same frame."""

import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from cloudyview.soar import lens as L
from cloudyview.soar.uniforms import SceneState, ViewState, pack_uniforms
from tests.conftest import REPO

LENS_JS = REPO / "web" / "soar" / "renderer" / "lens.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def node(body: str, given):
    script = (f'const M = await import("{LENS_JS.as_uri()}");\n'
              f"const given = {json.dumps(given)};\n{body}")
    return json.loads(subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True, check=True).stdout)


def test_the_clocks_take_the_same_steps():
    dts = [1 / 60, 1 / 30, 1 / 24, 0.0, 0.1, 1 / 144, 0.0167, 0.5] * 20
    clock = L.LensClock()
    here = [[clock.advance(dt), clock.since] for dt in dts]
    there = node("""const clock = new M.LensClock();
        console.log(JSON.stringify(given.map((dt) => [clock.advance(dt), clock.since])));""",
                 dts)
    assert here == there


@pytest.mark.parametrize("azimuth, elevation, fov", [
    (30.0, 0.0, 70.0), (200.0, -90.0, 100.0), (310.0, 41.0, 20.0)])
def test_the_frames_are_the_same(azimuth, elevation, fov):
    size = (1920, 1080)
    u = pack_uniforms(
        SceneState(bmin=(0.0,) * 3, bmax=(1000.0,) * 3),
        ViewState(camera_position=[500.0] * 3, azimuth=azimuth,
                  elevation=elevation, fov=fov, output_size=size,
                  render_size=size, sun_azimuth=235.0, sun_elevation=33.0),
        field=(16, 16, 16))
    u = np.asarray(u, np.float32).reshape(-1, 4)
    here = np.frombuffer(L.pack_frame(u, size[1], 0.004, L.GLINT).tobytes(),
                         np.float32)
    f = node("""console.log(JSON.stringify(
        M.lensFrame(new Float32Array(given), 1080, 0.004, 2.0)));""",
             u.ravel().tolist())
    there = L.FRAME.pack(**{**f, "sun": tuple(f["sun"])})
    np.testing.assert_allclose(
        here, np.frombuffer(there.tobytes(), np.float32), rtol=1e-6, atol=1e-7)


def test_the_constants_are_the_same():
    js = LENS_JS.read_text()
    value = lambda name: float(re.search(rf"^const {name} = ([\d.]+);", js, re.M)[1])
    assert value("GLINT") == L.GLINT
    assert value("GLINT_NIGHT") == L.GLINT_NIGHT
    assert value("STEPS_PER_SECOND") == L.STEPS_PER_SECOND
    assert value("DROP_BYTES") == L.DROP_BYTES
    named = dict(re.findall(r"(\w+): (\d)", js.split("const BINDING = {")[1].split("}")[0]))
    assert {k: int(v) for k, v in named.items()} == L.BINDINGS
