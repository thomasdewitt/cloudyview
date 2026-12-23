"""The shader's numbers about the sea tile, held to the tile's bytes.

ocean.wgsl carries what was measured from cloudyview/soar/ocean/: the slope
variance each mip level removed from the tile's short waves and from its long
ones (sea_variance_at), which the facets' lobe hands back; transport.wgsl and the
path tracer's hosts carry their total. None is derived at run time, so a new
tile (tools/export_web_assets.py ocean) would leave them silently stale. Here
they are measured again on the CPU, with what the shader takes for granted of the
two layers: that they are slopes of mean 0, and how much wider the long one is.
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np

from cloudyview.soar.pathtracer import SEA_TILE_SLOPE_VARIANCE
from cloudyview.soar.shader import SHADER_DIR
from cloudyview.soar.surfaces import (SURFACE_DIRS, SURFACE_FRAME_TILES,
                                      decode_surface_level,
                                      surface_level_files)
from cloudyview.soar.uniforms import SceneState

from tests.conftest import ShaderModule

OCEAN_DIR = SURFACE_DIRS["ocean"]

SHADER = ShaderModule("ocean")
REPO = Path(__file__).resolve().parents[2]


def _levels():
    meta = json.loads((OCEAN_DIR / "meta.json").read_text())
    out = []
    for k, name in enumerate(surface_level_files(meta)):
        n = max(1, meta["n"] >> k)
        raw = gzip.decompress((OCEAN_DIR / name).read_bytes())
        texels = np.frombuffer(decode_surface_level(raw, n, meta), np.float16)
        out.append(texels.reshape(n, n, 4).astype(np.float64))
    return out


def _mean_square_slopes(level):
    """Of the short waves (channels 0, 1) and the long ones (2, 3)."""
    return [float(np.mean(np.sum(level[..., c:c + 2] ** 2, axis=-1)))
            for c in (0, 2)]


def _shader_table():
    body = re.search(r"fn sea_variance_at\(k: i32\) -> vec2<f32> \{(.*?)\n\}",
                     SHADER.read_text(), re.S).group(1)
    pair = r"\{ return vec2<f32>\(([0-9.]+), ([0-9.]+)\); \}"
    cases = {int(k): (float(a), float(b)) for k, a, b in
             re.findall(rf"case (\d+): {pair}", body)}
    a, b = re.search(rf"default: {pair}", body).groups()
    return [cases.get(k, (float(a), float(b))) for k in range(max(cases) + 2)]


def test_the_slope_variance_table_is_the_tiles():
    levels = _levels()
    table = _shader_table()
    assert len(table) == len(levels)
    slopes = np.array([_mean_square_slopes(lv) for lv in levels])
    # The shader states six decimals.
    np.testing.assert_allclose(table, slopes[0] - slopes, atol=5.1e-7, rtol=0)


def test_the_tiles_whole_variance_is_what_the_hosts_take_off_the_winds():
    whole = sum(_mean_square_slopes(_levels()[0]))
    transport = (SHADER_DIR / "transport.wgsl").read_text()
    stated = float(re.search(r"MC_SEA_TILE_VARIANCE: f32 = ([0-9.]+);",
                             transport).group(1))
    script = (REPO / "web/soar/pathtracer.js").read_text()
    browser = float(re.search(r"SEA_TILE_SLOPE_VARIANCE = ([0-9.]+);",
                              script).group(1))
    assert stated == browser == SEA_TILE_SLOPE_VARIANCE
    assert abs(whole - stated) < 1e-5


def test_both_layers_are_slopes_of_mean_zero():
    """A mean would tilt the whole sea, and its sun's glint with it."""
    assert np.abs(_levels()[-1]).max() < 1e-3


def test_the_long_layer_repeats_with_the_surfaces_frame():
    """The hosts fold where the tile sits at the frame's period, which has to be
    a whole number of the long layer's."""
    ratio = float(re.search(r"const SEA_LONG_RATIO: f32 = ([0-9.]+);",
                            SHADER.read_text()).group(1))
    levels = float(re.search(r"const SEA_LONG_LEVELS: f32 = ([0-9.]+);",
                             SHADER.read_text()).group(1))
    assert SURFACE_FRAME_TILES["ocean"] % ratio == 0
    assert 2.0 ** levels == ratio


def test_the_scene_defaults_are_the_tiles():
    """SceneState's row 9 defaults are the sea tile's numbers (glimpse and
    the parity tests lean on it), so a new tile must move them too."""
    meta = json.loads((OCEAN_DIR / "meta.json").read_text())
    state = SceneState(bmin=(0, 0, 0), bmax=(1, 1, 1), dt_view=1, dt_light=1)
    assert (state.ocean_fif_dx, state.ocean_tile_extent, state.ocean_max_lod) \
        == (meta["dx_m"], meta["tile_extent_m"], meta["mips"] - 1)
