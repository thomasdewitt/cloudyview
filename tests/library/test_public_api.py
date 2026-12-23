"""Tests for the library-first public API: cv.load / CloudField, cv.Camera,
and the render functions cv.peek / cv.glimpse / cv.behold."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import cloudyview as cv

# The package attributes peek/glimpse/behold are the render functions;
# the CLI modules are imported explicitly where needed.
peek_mod = importlib.import_module("cloudyview.peek")
glimpse_mod = importlib.import_module("cloudyview.glimpse")

from tests.conftest import TEST_DATA_FILES


def _twpice_path() -> Path:
    data_file = TEST_DATA_FILES["TWPICE_128"]
    if not data_file.exists():
        pytest.skip(f"Data file not found: {data_file}")
    return data_file


# =============================================================================
# Synthetic SAM LPT-style split-file pair (one variable per file, singleton
# time dimension, empty units attribute — mirrors real SAM 3D output).
# =============================================================================

def _write_sam_style(path: Path, var: str, values: np.ndarray,
                     z_offset: float = 0.0) -> None:
    nx, ny, nz = values.shape
    ds = xr.Dataset(
        {
            var: (
                ("time", "x", "y", "z"),
                values[np.newaxis].astype(np.float32),
                {"units": "", "long_name": ""},
            )
        },
        coords={
            "time": ("time", np.array([20.01], dtype=np.float32)),
            "x": ("x", (100.0 + 200.0 * np.arange(nx)).astype(np.float32)),
            "y": ("y", (100.0 + 200.0 * np.arange(ny)).astype(np.float32)),
            "z": ("z", (25.0 + z_offset + 50.0 * np.arange(nz)).astype(np.float32)),
        },
    )
    ds.to_netcdf(path)


@pytest.fixture
def sam_split_pair(tmp_path):
    rng = np.random.default_rng(0)
    qc = rng.random((4, 3, 5)).astype(np.float32)
    qi = (0.1 * rng.random((4, 3, 5))).astype(np.float32)
    qc_path = tmp_path / "TEST_LPT_3D_QC_0000000600.nc"
    qi_path = tmp_path / "TEST_LPT_3D_QI_0000000600.nc"
    _write_sam_style(qc_path, "QC", qc)
    _write_sam_style(qi_path, "QI", qi)
    return qc_path, qi_path, qc, qi


# =============================================================================
# cv.load / CloudField
# =============================================================================

def test_load_single_file():
    field = cv.load(str(_twpice_path()))

    assert isinstance(field, cv.CloudField)
    assert field.lwc.dtype == np.float32
    assert field.lwc.ndim == 3
    nx, ny, nz = field.shape
    assert (len(field.x), len(field.y), len(field.z)) == (nx, ny, nz)
    assert field.liquid_var == "QC"
    assert field.source.endswith(_twpice_path().name)
    # TWPICE subvolume has no ice variable
    assert field.iwc is None
    assert field.ice_source is None


def test_load_split_files(sam_split_pair):
    qc_path, qi_path, qc, qi = sam_split_pair

    field = cv.load(qc_path, ice=qi_path)

    assert field.liquid_var == "QC"
    assert field.ice_var == "QI"
    assert field.lwc.dtype == np.float32
    assert field.iwc is not None and field.iwc.dtype == np.float32
    np.testing.assert_array_equal(field.lwc, qc)
    np.testing.assert_array_equal(field.iwc, qi)
    # singleton time dropped, dims standardized
    assert field.shape == (4, 3, 5)
    np.testing.assert_allclose(field.z, 25.0 + 50.0 * np.arange(5))
    assert field.source.endswith("QC_0000000600.nc")
    assert field.ice_source.endswith("QI_0000000600.nc")


def test_load_split_ice_is_required_in_ice_file(sam_split_pair, tmp_path):
    qc_path, _, qc, _ = sam_split_pair
    # A file with no recognizable ice variable
    not_ice = tmp_path / "TEST_LPT_3D_U_0000000600.nc"
    _write_sam_style(not_ice, "U", qc)

    with pytest.raises(ValueError, match="ice water variable"):
        cv.load(qc_path, ice=not_ice)


def test_load_split_grid_mismatch_raises(sam_split_pair, tmp_path):
    qc_path, _, _, qi = sam_split_pair
    shifted = tmp_path / "TEST_LPT_3D_QI_shifted.nc"
    _write_sam_style(shifted, "QI", qi, z_offset=10.0)  # different z grid

    with pytest.raises(ValueError, match="z-coordinate"):
        cv.load(qc_path, ice=shifted)


def test_load_explicit_var_overrides(sam_split_pair):
    qc_path, qi_path, _, _ = sam_split_pair

    field = cv.load(qc_path, ice=qi_path,
                    liquid_water_var="QC", ice_water_var="QI")
    assert field.liquid_var == "QC" and field.ice_var == "QI"

    with pytest.raises(ValueError):
        cv.load(qc_path, liquid_water_var="NOT_A_VAR")


def test_cloudfield_direct_construction_validates():
    lwc = np.zeros((2, 3, 4), dtype=np.float64)  # coerced to float32
    x = np.arange(2.0)
    y = np.arange(3.0)
    z = np.arange(4.0)
    field = cv.CloudField(lwc=lwc, x=x, y=y, z=z)
    assert field.lwc.dtype == np.float32

    with pytest.raises(ValueError, match="iwc shape"):
        cv.CloudField(lwc=lwc, x=x, y=y, z=z, iwc=np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="coordinate"):
        cv.CloudField(lwc=lwc, x=np.arange(5.0), y=y, z=z)


def test_cloudfield_normalizes_descending_coordinates():
    lwc = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    iwc = lwc + 100.0
    field = cv.CloudField(
        lwc=lwc,
        iwc=iwc,
        x=np.array([10.0, 0.0]),
        y=np.array([20.0, 10.0, 0.0]),
        z=np.array([300.0, 200.0, 100.0, 0.0]),
    )

    np.testing.assert_array_equal(field.x, [0.0, 10.0])
    np.testing.assert_array_equal(field.y, [0.0, 10.0, 20.0])
    np.testing.assert_array_equal(field.z, [0.0, 100.0, 200.0, 300.0])
    np.testing.assert_array_equal(field.lwc, lwc[::-1, ::-1, ::-1])
    np.testing.assert_array_equal(field.iwc, iwc[::-1, ::-1, ::-1])


# =============================================================================
# cv.Camera
# =============================================================================

def test_camera_defaults():
    cam = cv.Camera()
    assert cam.position == (0.0, 0.0, -0.999)
    assert cam.azimuth == 0.0
    assert cam.elevation == 35.0
    assert cam.fov == 100.0


def test_camera_validation():
    with pytest.raises(ValueError):
        cv.Camera(position=(0.0, 0.0))
    with pytest.raises(ValueError):
        cv.Camera(elevation=120.0)
    with pytest.raises(ValueError):
        cv.Camera(fov=0.0)


def test_camera_basis_orthonormal():
    cam = cv.Camera(azimuth=37.0, elevation=20.0)
    forward, right, up = cam.basis()
    for v in (forward, right, up):
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(forward, right), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(forward, up), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(right, up), 0.0, atol=1e-12)


def test_camera_basis_continuous_through_vertical():
    # Regression (2026-07-17): the old up-reference flip within ~2.5° of
    # vertical snapped the view (and flight frame) when looking straight
    # up or down. The right vector must stay the analytic horizontal
    # (cos az, -sin az, 0) at every elevation, including exactly ±90.
    for az in (0.0, 45.0, 200.0):
        expected = np.array(
            [np.cos(np.deg2rad(az)), -np.sin(np.deg2rad(az)), 0.0]
        )
        prev = None
        for el in (0.0, 60.0, 87.0, 89.0, 89.9, 90.0, -90.0):
            _, right, _ = cv.Camera(azimuth=az, elevation=el).basis()
            np.testing.assert_allclose(right, expected, atol=1e-12)
            if prev is not None:
                assert np.linalg.norm(right - prev) < 1e-9
            prev = right


# =============================================================================
# cv.peek
# =============================================================================

def test_peek_shape_and_range(sam_split_pair):
    qc_path, qi_path, _, _ = sam_split_pair
    field = cv.load(qc_path, ice=qi_path)
    albedo = cv.peek(field)
    assert albedo.shape == (3, 4)  # (ny, nx)
    assert albedo.dtype == np.float32
    assert np.all(albedo >= 0) and np.all(albedo < 1)


def test_peek_matches_cli_albedo(monkeypatch, tmp_path):
    """The CLI's plotted albedo must be exactly cv.peek(field)."""
    data_file = _twpice_path()
    captured = {}

    def fake_plot_optical_depth(optical_depth_2d, **kwargs):
        captured["albedo"] = np.array(optical_depth_2d, copy=True)
        Path(kwargs["output_path"]).write_bytes(b"fake")
        return None, None

    monkeypatch.setattr("cloudyview.image.plot_optical_depth",
                        fake_plot_optical_depth)

    peek_mod.main(str(data_file), output=str(tmp_path))

    library_albedo = cv.peek(cv.load(str(data_file)))
    np.testing.assert_array_equal(captured["albedo"], library_albedo)


def test_a_picture_goes_in_a_folder_or_by_its_own_name(tmp_path):
    """Every command's --output: a name ending in .png was once made a folder
    of by peek and glimpse, and a file by witness and behold."""
    from cloudyview.image import picture_path
    assert picture_path(str(tmp_path / "renders"), "peek_cloud") == (
        tmp_path / "renders" / "peek_cloud.png")
    assert (tmp_path / "renders").is_dir()
    assert picture_path(str(tmp_path / "new" / "top.png"), "peek_cloud") == (
        tmp_path / "new" / "top.png")
    assert not (tmp_path / "new" / "top.png").exists()
    assert picture_path(None, "peek_cloud") == Path("peek_cloud.png")

    top = tmp_path / "top.png"
    peek_mod.main(str(_twpice_path()), output=str(top))
    assert top.is_file()


# =============================================================================
# cv.glimpse
# =============================================================================

@pytest.mark.slow
def test_glimpse_returns_image():
    field = cv.load(str(_twpice_path()))
    img = cv.glimpse(field, camera=cv.Camera(), size=(30, 20))
    assert img.shape == (20, 30, 3)
    assert np.all(np.isfinite(img))
    assert img.min() >= 0.0 and img.max() <= 1.0


# =============================================================================
# cv.behold
# =============================================================================

def _small_cloud():
    n = 16
    x = y = 100.0 * (np.arange(n) + 0.5)
    z = 100.0 * (np.arange(40) + 0.5)
    lwc = np.zeros((n, n, 40), np.float32)
    lwc[4:12, 4:12, 10:20] = 0.5
    iwc = np.zeros_like(lwc)
    iwc[4:12, 4:12, 17:24] = 0.05
    return cv.CloudField(lwc=lwc, iwc=iwc, x=x, y=y, z=z)


@pytest.mark.gpu
def test_behold_gives_radiance_that_makes_many_pictures():
    seen = []
    view = cv.behold(_small_cloud(), cv.Camera(elevation=20), spp=8,
                     size=(32, 24), progress=lambda done, s: seen.append(done))
    assert isinstance(view, cv.RadianceImage)
    assert view.radiance.shape == (24, 32, 3)
    assert np.all(np.isfinite(view.radiance)) and view.radiance.min() >= 0
    assert view.metadata["ice"] is not None
    assert seen and seen == sorted(seen) and seen[-1] <= 1.0
    dark, light = cv.to_image(view, 0.5), cv.to_image(view, 4.0)
    assert dark.shape == (24, 32, 3) and dark.mean() < light.mean()


@pytest.mark.gpu
def test_behold_same_seed_same_picture():
    kw = dict(camera=cv.Camera(elevation=20), spp=4, size=(16, 12))
    a, b = (cv.behold(_small_cloud(), seed=3, **kw) for _ in range(2))
    assert np.array_equal(a.radiance, b.radiance)
    c = cv.behold(_small_cloud(), seed=4, **kw)
    assert not np.array_equal(a.radiance, c.radiance)


def test_behold_keeps_the_cloud_on_its_own_levels():
    """Uneven levels: behold and witness take the extinction glimpse made, on
    the field's own levels at their own heights, with the ice's share of each
    level and the humidity cut to the same band (scene.cloud)."""
    import importlib
    from cloudyview import optical_depth, scene
    level_of = importlib.import_module("cloudyview.glimpse")._field_level
    field = _small_cloud()
    field.z = np.cumsum(np.linspace(40.0, 160.0, 40))
    level = level_of(field, "single")
    assert level.uneven
    np.testing.assert_array_equal(level.z, field.z[10:24])
    humidity = np.linspace(0.1, 0.9, field.lwc.size).reshape(field.shape)
    (sigma, share, *_, rain), rh = scene.cloud(field, level, humidity)
    assert rain is None
    assert sigma is level.sigma
    np.testing.assert_array_equal(rh, humidity[..., 10:24])
    # The share is one value per 2 x 2 x 2 voxels of the band, counted from
    # its floor (ice_share.py). Ice alone from level 20 (index 10 in the
    # band, block 5), liquid alone below 17 (index 7, so to block 2).
    assert share.dtype == np.uint8 and share.shape == (8, 8, 7), share.shape
    column = share[3, 3]
    assert np.all(column[:3] == 0)
    assert np.all((column[3:5] > 0) & (column[3:5] < 255))
    assert np.all(column[5:] == 255)
    # A mixed block is its voxels' ice over their whole, by extinction.
    air = optical_depth.air_density(field.z[18:20])
    ice = float(optical_depth.ice_mass_extinction(30.0)) * np.sum(
        field.iwc[6:8, 6:8, 18:20] * air)
    liquid = float(optical_depth.liquid_mass_extinction(10.0)) * np.sum(
        field.lwc[6:8, 6:8, 18:20] * air)
    assert abs(column[4] - 255 * ice / (ice + liquid)) <= 0.51
    assert np.all(share[0, 0] == 0)

    field.iwc[:] = 0
    assert scene.cloud(field, level_of(field, "single"), 0.8)[0].ice is None


@pytest.mark.parametrize("with_ice", [False, True])
def test_rain_is_drawn_and_has_its_share(with_ice):
    """Rain adds its own extinction to the cloud's, is looked for where it
    falls below the cloud, and is told from droplets and ice in each block."""
    import importlib
    from cloudyview import optical_depth, scene
    level_of = importlib.import_module("cloudyview.glimpse")._field_level
    field = _small_cloud()
    if not with_ice:
        field.iwc = None
    dry = level_of(field, "single")
    lowest = int(np.argmax(field.lwc.any(axis=(0, 1))))
    field.rwc = np.zeros_like(field.lwc)
    field.rwc[6:10, 6:10, lowest - 6:lowest + 2] = 1.5      # g/kg
    level = level_of(field, "single")
    assert level.bmin[2] < dry.bmin[2] - 4 * (field.z[1] - field.z[0])
    volume, _ = scene.cloud(field, level, 0.8)
    assert (volume.ice is None) == (not with_ice)
    # The cloud was cropped to the rain's foot: find the band by its floor.
    k0 = int(np.argmin(np.abs(field.z - (level.bmin[2]
                                         + 0.5 * (field.z[1] - field.z[0])))))
    k = lowest - 4 - k0
    air = optical_depth.air_density(field.z[lowest - 4])
    np.testing.assert_allclose(
        np.asarray(volume.sigma, np.float64)[7, 7, k],
        optical_depth.rain_extinction(1.5 * air), rtol=2e-3)
    blocks = np.arange(volume.rain.shape[2]) * 2 + k0
    column = volume.rain[3, 3]
    assert np.all(column[(blocks >= lowest - 6) & (blocks + 2 <= lowest)] == 255)
    within = column[(blocks >= lowest) & (blocks + 2 <= lowest + 2)]
    assert np.all((within > 0) & (within < 255))
    assert np.all(column[blocks >= lowest + 4] == 0)


def test_even_levels_need_no_table():
    from cloudyview import levels
    assert not levels.uneven(np.arange(50.0, 1000.0, 100.0))
    assert not levels.uneven(None)
    assert levels.uneven(np.cumsum(np.linspace(40.0, 160.0, 40)))


# =============================================================================
# cv.save_image
# =============================================================================

def test_save_image_roundtrip(tmp_path):
    from PIL import Image
    img = np.zeros((4, 6, 3))
    img[..., 0] = 1.0   # pure red
    out = tmp_path / "img.png"
    cv.save_image(img, str(out))
    loaded = np.array(Image.open(out))
    assert loaded.shape == (4, 6, 3)
    assert loaded[..., 0].min() == 255 and loaded[..., 1].max() == 0


# =============================================================================
# cv.quantize_uint8 — the dithered 8-bit encode
# =============================================================================

def test_quantize_uint8_preserves_mean_and_kills_the_contours():
    """A shallow ramp is the case the dither exists for.

    Undithered, the rounding error is a deterministic function of the value,
    so it is constant along an iso-contour and jumps a level across it — that
    is the banding. Dithered, the error must be noise: zero mean, and no
    structure left once the noise is averaged down.
    """
    h, w = 256, 512
    ramp = np.linspace(0.30, 0.34, w)
    img = np.repeat(ramp[None, :, None], h, axis=0).repeat(3, axis=2)
    truth = img * 255.0

    plain = cv.quantize_uint8(img, dither=False).astype(float)
    dithered = cv.quantize_uint8(img).astype(float)

    # Mean brightness is preserved to well under a hundredth of a level.
    assert abs((dithered - truth).mean()) < 0.01
    # Column-averaging kills white noise but not a contour; the dithered
    # residual must land near the noise floor and far below the plain one.
    col = lambda q: (q - truth).mean(axis=(0, 2)).std()  # noqa: E731
    assert col(dithered) < 0.25 * col(plain)


def test_quantize_uint8_leaves_the_rails_exact():
    """A clipped highlight or a true black must not pick up dither speckle."""
    img = np.zeros((32, 32, 3))
    img[..., 0] = 1.0
    img[..., 1] = 2.0      # over-range: clips to white
    q = cv.quantize_uint8(img)
    assert q[..., 0].min() == 255 and q[..., 1].min() == 255
    assert q[..., 2].max() == 0


def test_quantize_uint8_is_reproducible():
    img = np.random.default_rng(3).random((16, 24, 3))
    assert np.array_equal(cv.quantize_uint8(img), cv.quantize_uint8(img))
