"""Pytest configuration and fixtures for CloudyView render tests."""

import os
from pathlib import Path

# One thread for numpy's linear algebra, before anything imports numpy: the
# tests' matrices are small, and one is as fast as 32 on them. With 32 in each of
# several workers (-n), they wait on one another for minutes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pytest

# =============================================================================
# Path Configuration
# =============================================================================

# The repository root. Tests sit in sub-packages of tests/ (library/, app/,
# renderer/, city/, lint/, tooling/), so a test computing this from its own
# __file__ would need to know its depth; they import it from here instead.
REPO = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = Path(__file__).parent / "reference_images"

# =============================================================================
# Test Data Files
# =============================================================================

TEST_DATA_FILES = {
    "TWPICE_256": DATA_DIR / "TWPICE_subvolume_256x256_5km.nc",
    "TWPICE_128": DATA_DIR / "TWPICE_subvolume_128x128_5km.nc",
}

# =============================================================================
# Soar / glimpse look regression
# =============================================================================
#
# The glimpse CLI and the browser's soar app run the same WGSL shader, so one
# set of golden images pins the look of both. These eight cameras are the
# frozen judge views of the lighting loop (cloudyview-lighting-harness/
# views.json). They are copied here rather than read from that repo so the
# test suite stands on its own; the two lists are a contract and must be
# edited together, or renders stop being comparable across the loop.

SOAR_REFERENCE_DIR = REFERENCE_DIR / "soar_witness"
SOAR_DATA_FILE = DATA_DIR / "TWPICE_subvolume_256x256_5km.nc"

SOAR_VIEWS = {
    "v1_thick_backlit":  {"camera_position": [-0.1, -0.2, 0.1],  "azimuth": 20,  "elevation": 8,   "fov": 70},
    "v2_under_base":     {"camera_position": [0.2, 0.55, -0.85], "azimuth": 20,  "elevation": 25,  "fov": 80},
    "v3_thin_field":     {"camera_position": [-0.45, -0.5, 0.0], "azimuth": 300, "elevation": 8,   "fov": 70},
    "v4_overview_south": {"camera_position": [0.0, -1.0, 0.7],   "azimuth": 0,   "elevation": 2,   "fov": 90},
    "v5_high_oblique":   {"camera_position": [-0.5, -0.8, 2.2],  "azimuth": 30,  "elevation": -25, "fov": 70},
    "v6_thick_lit":      {"camera_position": [0.3, 1.7, 0.35],   "azimuth": 180, "elevation": 2,   "fov": 75},
    "v7_low_sun":        {"camera_position": [1.6, 0.2, 0.5],    "azimuth": 270, "elevation": -2,  "fov": 75,
                          "sun_azimuth": 250, "sun_elevation": 9},
    "v8_ocean_lod":      {"camera_position": [0.0, 0.0, 3.0],    "azimuth": 180, "elevation": -55, "fov": 70},
}

# The harness renders these at 960x540; the references are half that in each
# axis. RMSE is essentially resolution-independent for a look change, so the
# smaller images discriminate just as well while keeping eight PNGs that get
# re-baked from time to time down to ~1.8 MB of git history per bake.
#
# Stated, not inherited: a golden set whose inputs follow a default stops
# comparing against what it was baked from the moment that default moves.
SOAR_RENDER_SETTINGS = {
    "size": (640, 360),
    "accumulate": 64,
    "periodic": True,
    "sun_azimuth": 20.0,
    "sun_elevation": 55.0,
    "exposure": 4.0,
    "haze": 1e-5,
    "quality": "high",
}

# Measured on the bake machine (RTX 5080, Vulkan, driver 595.80) at the
# settings above, worst view of the eight:
#
#   two independent renders, separate processes ..  RMSE 0.00000  max 0.00000
#   accumulate 64 -> 32 (same look, resampled) ...  RMSE 0.00401  max 0.06667
#   exposure +2% .................................  RMSE 0.00341  max 0.00392
#   exposure +5% .................................  RMSE 0.00748  max 0.01176
#   tone-map gamma +1% ...........................  RMSE 0.20949  max 0.23137
#
# There is no run-to-run Monte Carlo noise to absorb. The shader seeds its
# sampling on the frame index and the dither on a fixed seed, so a rerun on
# this machine is bit-identical -- the top row is a measurement, not a
# rounding. The tolerance is instead sized against the resampling row, the
# closest available stand-in for another GPU accumulating the same passes in
# another order, and set below the smallest look change worth catching.
#
# The gap between those two is real but narrow, so be honest about what this
# cannot see: a change smaller than roughly a 3% exposure nudge is
# indistinguishable here from a sampling difference. Gamma, sun angle, phase
# function and ocean changes all land orders of magnitude above the line;
# a hairline exposure trim would not.
SOAR_RMSE_THRESHOLD = 0.006
# RMSE is the real gate. This catches the localized change RMSE dilutes: a few
# hundred pixels moving a long way (the sun disc, the horizon line) rather
# than every pixel moving a little.
SOAR_MAX_DIFF_THRESHOLD = 0.12


def soar_gpu_adapter():
    """Return an adapter that can actually render these views, else None.

    A software rasterizer (llvmpipe, SwiftShader) is deliberately reported as
    None rather than used: the references are baked on real hardware, and a
    CPU adapter would produce a slow render of a subtly different image, which
    is worse than an honest skip.

    The probe goes as far as requesting a device, because enumerating an
    adapter is not evidence that one can be used. With Vulkan unavailable,
    wgpu falls back to an OpenGL adapter that reports the real GPU and then
    fails at device creation ("parent device is lost") -- which, checked any
    later than here, surfaces as a pile of confusing test failures instead of
    a skip.
    """
    try:
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception:
        return None
    if adapter is None:
        return None
    info = adapter.info
    if str(info.get("adapter_type", "")).lower() in ("cpu", "software"):
        return None
    if "llvmpipe" in str(info.get("device", "")).lower():
        return None
    try:
        adapter.request_device_sync()
    except Exception:
        return None
    return adapter


def build_soar_level(nc_path=None):
    """The test field as glimpse puts it on the card (a NestedLevel)."""
    import cloudyview as cv
    from cloudyview.glimpse import _field_level

    nc_path = Path(nc_path or SOAR_DATA_FILE)
    return _field_level(cv.load(str(nc_path)), nc_path.stem)


def render_soar_view(field, view):
    """Render one frozen view of `field`, returning float RGB in [0, 1]."""
    import cloudyview as cv

    sun = {k: view[k] for k in ("sun_azimuth", "sun_elevation") if k in view}
    return cv.glimpse(field, cv.Camera(
        position=view["camera_position"], azimuth=view["azimuth"],
        elevation=view["elevation"], fov=view.get("fov", 70.0)),
        **{**SOAR_RENDER_SETTINGS, **sun})


# =============================================================================
# Pytest Configuration
# =============================================================================

def shader_paths():
    """Every WGSL file of the shader, each once."""
    from cloudyview.soar import shader
    return sorted(shader.SHADER_DIR.rglob("*.wgsl"))


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


# The browser suite (tests/ui) drives a Chrome on the graphics card for many
# minutes, and needs both. It runs when it is named, and is said to have been
# left out when it is not: a test that skips in silence is worse than none.

UI_SUITE = Path(__file__).parent / "ui"
_LEFT_OUT = pytest.StashKey[bool]()


def pytest_ignore_collect(collection_path, config):
    if collection_path != UI_SUITE:
        return None
    named = (Path(arg.split("::")[0]).resolve() for arg in config.args)
    if any(path.is_relative_to(UI_SUITE) for path in named):
        return None
    config.stash[_LEFT_OUT] = True
    return True


# How the reason begins where a test of the browser's own code did not run
# (tests/chrome.py).
BROWSER_NOT_RUN = "the browser was not run: "


def browser_tests_left_out(reports):
    """{why: how many} of the skipped tests that needed the browser."""
    count = {}
    for report in reports:
        _, found, why = str(report.longrepr[2]).partition(BROWSER_NOT_RUN)
        if found:
            count[why] = count.get(why, 0) + 1
    return count


def pytest_terminal_summary(terminalreporter, config):
    left_out = browser_tests_left_out(terminalreporter.stats.get("skipped", []))
    for why, n in left_out.items():
        terminalreporter.write_line(
            f"{n} test{'s' if n > 1 else ''} of the browser's renderers and "
            f"shaders did not run: {why}. CLOUDYVIEW_REQUIRE_BROWSER=1 makes "
            "that a failure.")
    if config.stash.get(_LEFT_OUT, False):
        terminalreporter.write_line(
            "tests/ui, the browser suite, was not run. By itself: uv run --extra dev "
            "--with playwright==1.61.0 python -m pytest tests/ui")
