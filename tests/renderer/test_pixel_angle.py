"""One pixel's angle, defined once: 2 tan(hfov/2) / render width.

fov is the HORIZONTAL field of view (camera.py), and camera_ray's pixels are
square (ndc_y carries tan(hfov/2) / aspect), so a pixel subtends
2 tan(hfov/2) / w both across and up. The sea's two LOD rules divided by the
image HEIGHT instead (ocean found it, 2026-11-08), so at 16:9 every sea mip
took a pixel as 16/9 its true size, 0.83 of a mip too coarse, from the first
port of the ocean on. Every other surface already used the width.

Two pins:
  * the shader: the only expression that turns tan(hfov/2) into a pixel
    angle is true_pixel_angle(); every surface and component calls it (or
    lod_pixel_angle(), its max with the least angle the tier resolves the
    city at), so the next one cannot grow its own rule; and the image height
    is read only where a pixel's ray is placed;
  * the hosts: the march and the path tracer are handed the angle with their
    parameters, which both packers of each reckon from the width.
"""

import re

from tests.conftest import REPO, shader_paths

SOAR = REPO / "cloudyview" / "soar"
SOURCES = shader_paths()
PIXEL_ANGLE = "2.0 * u.tan_half_fov / u.image_width"


def _code(path):
    return re.sub(r"//[^\n]*", "", path.read_text())


def test_tan_half_fov_becomes_a_pixel_angle_in_one_place():
    defs, strays = [], []
    for path in SOURCES:
        for n, line in enumerate(_code(path).splitlines(), 1):
            if "u.tan_half_fov" not in line:
                continue
            if PIXEL_ANGLE in line:
                defs.append((path.name, n))
            elif not re.fullmatch(r"\s*let tan_half_fov = u\.tan_half_fov;",
                                  line):
                strays.append((path.name, n, line.strip()))
    assert strays == [], (
        "a pixel angle (or footprint) computed from u.tan_half_fov outside "
        f"true_pixel_angle(); call it instead: {strays}")
    assert len(defs) == 1, defs
    body = re.search(r"fn true_pixel_angle\(\) -> f32 \{([^}]*)\}",
                     _code(SOAR / "shader" / "camera.wgsl"))
    assert body and PIXEL_ANGLE in body.group(1)


def test_the_image_height_is_read_only_to_place_the_ray():
    """A footprint written over the height without u.tan_half_fov would
    slip past the lint above; u.image_height has one reader, camera_ray."""
    readers = []
    for path in SOURCES:
        code = _code(path)
        for m in re.finditer(r"u\.image_height\b", code):
            fn = re.findall(r"\bfn (\w+)\(", code[:m.start()])
            readers.append((path.name, fn[-1] if fn else None))
    assert readers == [("camera.wgsl", "camera_ray")], readers


def test_the_hosts_take_the_width():
    found = []
    for path in (*sorted(SOAR.glob("*.py")),
                 *sorted((REPO / "web" / "soar").glob("*.js"))):
        for m in re.finditer(r"pixel_angle\"?\]? = (.+)$", path.read_text(), re.M):
            found.append((path.name, re.sub(r"math\.|Math\.|;", "", m.group(1))))
    assert found == [
        ("lightmarch.py", '2.0 * tan(0.5 * radians(sea["fov"])) / size[0]'),
        ("pathtracer.py", "2.0 * tan(0.5 * radians(fov)) / w"),
        ("lightmarch.js", "2.0 * tan(0.5 * radians(sea.fov)) / size[0]"),
        ("pathtracer.js", "2.0 * tan(0.5 * radians(fov)) / w")]
