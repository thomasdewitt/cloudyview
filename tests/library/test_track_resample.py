"""`soar TRACK.json` reads what the browser wrote, and resamples it the same.

The resampler exists twice — web/soar/track.js for the in-tab video,
cloudyview/track.py for the desktop one — and a track is meant to render to
the same frames from either. So the Python port is pinned against the real
JavaScript, run under node on the same synthetic track: every column of every
frame agrees to floating-point noise, including the periodic folds and the
azimuth unwrap.

The header reader is pinned on the schema soar writes today: every render
setting comes from the header, a header with no city block is a day scene,
odd capture sizes snap to even, and a missing key names itself.

The resample tests skip without node; the header tests need nothing.
"""

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from cloudyview import track as tr
from cloudyview.soar.surfaces import surface_period_m

from tests.conftest import REPO

TRACK_JS = REPO / "web" / "soar" / "track.js"

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not TRACK_JS.exists(),
    reason="needs node and web/soar/track.js")


def _synthetic_samples(seed: int = 7):
    """A hand-flown-looking track: irregular timing, a cloud-period crossing
    in x, a north crossing in azimuth, a tile crossing in sx."""
    rng = np.random.default_rng(seed)
    n = 60
    t = np.cumsum(rng.uniform(0.010, 0.030, n))
    t[0] = 0.0
    x = np.linspace(0.6, 1.5, n)                       # crosses +1 -> wraps
    x = (x + 1.0) % 2.0 - 1.0
    y = 0.2 * np.sin(np.linspace(0, 3, n))
    z = np.linspace(0.1, 0.4, n)
    az = (350.0 + np.linspace(0, 25, n)) % 360.0       # through north
    el = 10.0 * np.cos(np.linspace(0, 2, n))
    fov = np.full(n, 100.0)
    sx = (0.9 + np.linspace(0, 0.3, n)) % 1.0          # tile crossing
    sy = 0.4 + 0.05 * np.sin(np.linspace(0, 4, n))
    # The scene clock: runs with the flight from wherever it stood, and held
    # for a stretch (a pause) — the column carries it either way.
    clock = 812.25 + t.copy()
    clock[30:36] = clock[30]
    clock[36:] -= clock[36] - clock[30]
    samples = np.stack([t, x, y, z, az, el, fov, sx, sy, clock], axis=1)
    # A duplicated timestamp, as a stalled frame writes one.
    samples[10, 0] = samples[9, 0]
    return samples


def _js_resample(samples, fps, periodic=True, linear_position=False):
    script = textwrap.dedent(f"""
        import {{ resampleTrack }} from "{TRACK_JS.as_uri()}";
        const frames = resampleTrack({json.dumps(samples.tolist())}, {fps},
                                     {{ periodic: {str(periodic).lower()},
                                        linearPosition:
                                          {str(linear_position).lower()} }});
        console.log(JSON.stringify(frames));
    """)
    out = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@needs_node
@pytest.mark.parametrize("linear_position", [False, True])
def test_python_resample_matches_track_js(linear_position):
    samples = _synthetic_samples()
    fps = 30.0
    py = tr.resample_track(samples, fps, periodic=True,
                           linear_position=linear_position)
    js = _js_resample(samples, fps, linear_position=linear_position)
    assert len(py) == len(js) == tr.frame_count_between(
        samples[0, 0], samples[-1, 0], fps)
    for p, j in zip(py, js):
        assert p.t == pytest.approx(j["t"], abs=1e-12)
        np.testing.assert_allclose(p.position, j["position"], atol=1e-12)
        assert p.azimuth == pytest.approx(j["azimuth"], abs=1e-9)
        assert p.elevation == pytest.approx(j["elevation"], abs=1e-12)
        assert p.fov == pytest.approx(j["fov"], abs=1e-12)
        np.testing.assert_allclose(
            p.surface_position, j["surfacePosition"], atol=1e-12)
        assert 0.0 <= p.surface_position[0] < 1.0
        assert p.scene_time == pytest.approx(j["sceneTime"], abs=1e-9)
        assert -1.0 <= p.position[0] < 1.0


def test_a_city_track_with_knocks_loads_and_replays(tmp_path):
    """The scene-clock column and the city's top-level knocks. The knocks ride
    beside the samples, on the flight's clock, and this render reads no
    further than accepting them; the city replays with linear positions and
    the clock resamples."""
    samples = _synthetic_samples()
    _, loaded, _ = tr.load_track(_write(
        tmp_path, samples, knocks=[[float(samples[20, 0]), 0.7, 1, 0.8, 0],
                                   [float(samples[40, 0]), 0.3, -1, 0.5, 1]]))
    assert loaded.shape == samples.shape
    frames = tr.resample_track(loaded, 30.0, periodic=True,
                               linear_position=True)
    clocks = [f.scene_time for f in frames]
    assert clocks[0] == pytest.approx(samples[0, 9])
    assert samples[0, 9] <= min(clocks) and max(clocks) <= samples[-1, 9]
    assert all(b >= a - 1e-9 for a, b in zip(clocks, clocks[1:]))


def _write(tmp_path, samples, **changed):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"schema": tr.TRACK_SCHEMA,
                                "header": {"schema": tr.HEADER_SCHEMA},
                                "surface_period_m": 1638.4,
                                "samples": [list(row) for row in samples],
                                **changed}))
    return path


def test_a_track_that_is_not_one_is_refused(tmp_path):
    good = _synthetic_samples()
    for changed, why in [
            ({"schema": "cloudyview.track.v3"}, "schema 'cloudyview.track.v3'"),
            ({"samples": [[0.0] * 10, [1.0] * 9]}, "10-column"),
            ({"samples": [[0.0] * 9, [1.0] * 9]}, "10-column"),
            ({"samples": [[0.0] * 10]}, "not enough"),
            ({"surface_period_m": None}, "surface period"),
            ({"surface_period_m": 0}, "surface period"),
            ({"surface_period_m": "1638.4"}, "surface period")]:
        with pytest.raises(ValueError, match=why):
            tr.load_track(_write(tmp_path, changed.pop("samples", good), **changed))
    with pytest.raises(ValueError, match="distinct"):
        tr.resample_track(np.zeros((3, 10)), 30.0)


# --- the surface period ----------------------------------------------------

def test_a_track_carries_its_surface_period(tmp_path):
    _, _, period = tr.load_track(_write(tmp_path, _synthetic_samples()))
    assert period == 1638.4


@pytest.mark.parametrize("surface", ["city", "ocean"])
def test_a_track_at_another_period_is_refused(tmp_path, monkeypatch, surface):
    """A flight read at another period would land in the wrong place, and is
    refused before its field is read."""
    import cloudyview.field
    monkeypatch.setattr(cloudyview.field, "load", None)
    monkeypatch.setattr(tr.shutil, "which", lambda name: "/usr/bin/" + name)
    path = _write(tmp_path, _synthetic_samples(), surface_period_m=2300.0,
                  header=_header(tmp_path, surface=surface))
    with pytest.raises(RuntimeError, match=f"{surface} whose frame folds at 2300 m"):
        tr.render_track(path, tmp_path / "out.mp4")


def test_the_sea_folds_at_sixteen_tiles():
    """The sea's frame is 16 of its 102.4 m tiles, the city's its tile
    (soar/surfaces.py SURFACE_FRAME_TILES)."""
    assert surface_period_m("ocean", {"tile_extent_m": 102.4}) \
        == pytest.approx(1638.4, rel=1e-12)
    assert surface_period_m("city", {"tile_extent_m": 92160.0}) == 92160.0


def _fast_sea_track(period, speed=1500.0, fps=20.0, n=40):
    """A straight flight over the sea at `speed` m/s, one sample a frame at
    `fps` — the recorder's rate when the tab runs slow — with sx the
    surface position as a fraction of `period`."""
    t = np.arange(n) / fps
    s_m = 37.0 + speed * t
    cols = [t, np.full(n, 0.1), np.full(n, 0.2), np.full(n, 0.3),
            np.full(n, 90.0), np.full(n, -10.0), np.full(n, 70.0),
            np.mod(s_m / period, 1.0), np.full(n, 0.25), np.zeros(n)]
    return np.stack(cols, axis=1), speed


def _replayed_path_error(period):
    samples, speed = _fast_sea_track(period)
    frames = tr.resample_track(samples, 60.0, linear_position=True)
    t = np.array([f.t for f in frames])
    got = np.array([f.surface_position[0] for f in frames]) * period
    want = np.mod(37.0 + speed * t, period)
    d = np.abs(got - want)
    return float(np.max(np.minimum(d, period - d)))


def test_a_fast_sea_track_replays_without_sliding():
    """At 1500 m/s a 20 fps recording steps 75 m a sample. The resampler
    unwraps sx at half the period, so over the sea's 1638.4 m frame (819 m)
    the replayed water follows the flight; at one 102.4 m tile (51 m) the
    same flight unwraps the wrong way and the sea slides — the control, so
    this test can fail."""
    assert _replayed_path_error(1638.4) < 1e-6
    assert _replayed_path_error(102.4) > 10.0


# --- the header ------------------------------------------------------------

def _header(tmp_path, *, surface="city", size=(1920, 961)):
    field = tmp_path / "demo.nc"
    field.write_bytes(b"")
    h = {
        "schema": tr.HEADER_SCHEMA,
        "source": {"path": str(field), "ice_path": None,
                   "liquid_var": "QC", "ice_var": None},
        "camera": {"position": [0, 0, 0.2], "azimuth": 181.2,
                   "elevation": 14.5, "fov": 100},
        "sun": {"azimuth": 181, "elevation": 20},
        "render": {
            "renderer": "soar-web", "size": list(size), "tier": "custom",
            "quality": "max", "periodic": True, "accumulate_frames": 32,
            "tone_map_gamma": 1.66, "tone_map_white_point": 15,
            "contrast": 1, "haze_dry": 3e-5, "haze_height_dependent": False,
            "ice": ["plate", "smooth"],
            "exposure": 3.88, "lod_strength": 0.01, "lens_water": True,
        },
    }
    if surface == "city":
        h["city"] = {"position_m": [1, 2, 3],
                     "tile_offset_m": [75330.0, -17010.0],
                     "tile_extent_m": 92160.0,
                     "surface_offset_m": [79780.0, 47970.0]}
    return h


def test_settings_come_from_the_header(tmp_path):
    s = tr.settings_from_header(_header(tmp_path))
    assert s.size == (1920, 960)              # odd height snapped, as H.264 needs
    assert s.fps == tr.DEFAULT_VIDEO_FPS
    assert s.quality == "max"                 # Custom names its preset here
    assert s.periodic is True
    assert (s.sun_azimuth, s.sun_elevation) == (181.0, 20.0)
    assert s.exposure == 3.88 and s.lod_strength == 0.01
    assert s.haze == 3e-5 and s.haze_height_dependent is False
    assert s.ice == ("plate", "smooth")
    assert s.lens_water is True
    assert s.liquid_var == "QC" and s.ice_var is None
    assert s.surface == "city"
    assert s.city_tile_offset_m == (75330.0, -17010.0)


def test_overrides_and_day_scene(tmp_path):
    s = tr.settings_from_header(_header(tmp_path, surface="ocean"),
                                size=(640, 361), fps=24, quality="low")
    assert s.surface == "ocean" and s.city_tile_offset_m is None
    assert s.size == (640, 360) and s.fps == 24.0 and s.quality == "low"


def test_missing_field_and_missing_keys_are_named(tmp_path):
    h = _header(tmp_path)
    h["source"]["path"] = str(tmp_path / "elsewhere.nc")
    with pytest.raises(FileNotFoundError, match="--field"):
        tr.settings_from_header(h)
    for key in ("exposure", "haze_dry", "ice", "lod_strength", "lens_water"):
        h = _header(tmp_path)
        del h["render"][key]
        with pytest.raises(ValueError, match=f"'{key}'"):
            tr.settings_from_header(h)
    h = _header(tmp_path)
    with pytest.raises(ValueError, match="unknown quality"):
        tr.settings_from_header(h, quality="ultra")


def test_surface_offset_folds_like_the_browser():
    tile = 92160.0
    # fold(origin) first, surface position subtracted after; every result
    # lands in [0, tile) whatever the signs.
    off = tr.surface_offset_for((-1000.0, 200000.0), (5000.0, 100.0), tile)
    assert off == (tr.fold_tile(tr.fold_tile(-1000.0, tile) - 5000.0, tile),
                   tr.fold_tile(tr.fold_tile(200000.0, tile) - 100.0, tile))
    assert all(0.0 <= v < tile for v in off)
    # Zero drift is the literal 0.0 (the day goldens' argument).
    assert tr.surface_offset_for((1234.5, -67.0), (1234.5, tile - 67.0), tile) \
        == (0.0, 0.0)


def test_cli_help_needs_no_gpu():
    # The `soar` this environment installed, beside its interpreter, not the
    # first one on PATH: a stale user-site install's ~/.local/bin/soar (an
    # entry point from before soar was a browser app) shadowed the venv's
    # whenever the suite ran without `uv run` putting .venv/bin first.
    soar = Path(sys.executable).with_name("soar")
    assert soar.is_file(), f"no soar entry point beside {sys.executable}"
    out = subprocess.run([str(soar), "--help"], capture_output=True,
                         text=True)
    assert out.returncode == 0
    assert "--field" in out.stdout and "--quality" in out.stdout


def test_a_coarse_demo_track_loads_the_grid_it_flew(monkeypatch, tmp_path):
    """marine-congestus-coarse's header names the FINE file and the block
    average the demo was made with; the re-render loads that grid, and the
    header of any other flight (no key) loads the file as read."""
    loads = []

    class Loaded(Exception):
        pass

    def fake_load(path, **kwargs):
        loads.append(kwargs)
        raise Loaded               # the render itself is not this test's

    import cloudyview.field
    monkeypatch.setattr(cloudyview.field, "load", fake_load)
    monkeypatch.setattr(tr.shutil, "which", lambda name: "/usr/bin/" + name)
    for coarsen in (2, None):
        header = _header(tmp_path, surface="ocean")
        if coarsen:
            header["source"]["coarsen"] = coarsen
        assert tr.settings_from_header(header).coarsen == coarsen
        path = _write(tmp_path, _synthetic_samples(), header=header)
        payload = json.loads(path.read_text())
        with pytest.raises(Loaded):
            tr.render_track(path, tmp_path / "out.mp4")
        assert loads[-1]["coarsen"] == coarsen
    # The CLI's own --coarsen is the caller's choice and wins over the
    # header's: `soar track.json --coarsen 1` replays the fine file.
    header["source"]["coarsen"] = 2
    payload["header"] = header
    path.write_text(json.dumps(payload))
    with pytest.raises(Loaded):
        tr.render_track(path, tmp_path / "out.mp4",
                        load_kwargs={"coarsen": 1})
    assert loads[-1]["coarsen"] == 1
    # A nest inside a coarsened field is refused before anything loads.
    header["source"]["coarsen"] = 2
    payload["header"] = header
    path.write_text(json.dumps(payload))
    n = len(loads)
    with pytest.raises(ValueError, match="nest-group"):
        tr.render_track(path, tmp_path / "out.mp4", nest_group="/nest")
    assert len(loads) == n


def test_lens_water_comes_from_the_header(tmp_path):
    for flown_with in (True, False):
        header = _header(tmp_path)
        header["render"]["lens_water"] = flown_with
        assert tr.settings_from_header(header).lens_water is flown_with
