"""Pictures: from radiance to display values, the 8-bit encode and PNG save,
peek's top-view plot, and the render metadata a PNG can carry.

Every renderer's radiance (radiance.py) becomes a picture here and nowhere
else: to_image() applies an exposure and the tone curve. The curve is the one
in soar/shader/tonemap.wgsl, which says what it does; this is its Python copy,
and tests/renderer/test_tone_unmap.py holds the two together."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors

from .camera import Camera
from .radiance import SUN_IRRADIANCE, RadianceImage

LUMINANCE = np.array((0.2126, 0.7152, 0.0722))

# The most light a channel of the camera holds, in units of a sunlit white
# wall's (SATURATION in tonemap.wgsl, which says why).
SATURATION = 30.0

# The tone curve's defaults, and how far highlights move to the curve that
# keeps their colour (TONE_MAP_SHOULDER in tonemap.wgsl).
DEFAULT_GAMMA = 1.66
DEFAULT_WHITE_POINT = 30.0
DEFAULT_CONTRAST = 1.0
TONE_MAP_SHOULDER = 0.35

# The automatic exposure's rule, as the app has it (web/soar/constants.js,
# AUTO_EXPOSURE_*, which says why): AUTO_KEY over the square root of the view's
# log-average luminance, within AUTO_LIMITS, taken over about AUTO_CELLS cells
# of the picture, none of which counts for less than AUTO_DARKEST.
AUTO_KEY = 2.3
AUTO_LIMITS = (1.0, 16.0)
AUTO_DARKEST = 1e-4
AUTO_CELLS = 64 * 36


def relative_radiance(view: RadianceImage) -> np.ndarray:
    """Radiance in units of a sunlit white wall's: a matte surface of
    reflectance 1 facing the sun, above the air, is 1 in every channel. This
    is what an exposure multiplies, and it makes the sun's own colour white.
    """
    return view.radiance * (np.pi / np.asarray(SUN_IRRADIANCE))


def auto_exposure(view: RadianceImage) -> float:
    """The exposure the app's automatic exposure would settle on."""
    return metered(relative_radiance(view))


def metered(light: np.ndarray) -> float:
    """auto_exposure of the linear light itself, (height, width, 3). A picture
    of more pixels than the meter has cells is averaged into those first, so
    that a view is exposed alike whatever its size and its noise."""
    y = np.minimum(light, SATURATION) @ LUMINANCE
    if not y.max() > 0:
        raise ValueError("the image holds no light, so there is nothing to "
                         "set an exposure by; give one")
    height, width = y.shape
    scale = np.sqrt(AUTO_CELLS / (width * height))
    rows, columns = (min(n, max(1, int(np.floor(n * scale + 0.5))))
                     for n in (height, width))
    cell = ((np.arange(height) * rows // height)[:, None] * columns
            + np.arange(width) * columns // width).ravel()
    mean = np.bincount(cell, y.ravel()) / np.bincount(cell)
    bright = np.exp(np.log(np.maximum(mean, AUTO_DARKEST)).mean())
    return float(np.clip(AUTO_KEY / np.sqrt(bright), *AUTO_LIMITS))


def tone_map(scene, exposure: float, gamma: float = DEFAULT_GAMMA,
             white_point: float = DEFAULT_WHITE_POINT,
             contrast: float = DEFAULT_CONTRAST) -> np.ndarray:
    """Linear (..., 3) values to display values in [0, 1]: tonemap.wgsl's
    tone_map."""
    e = np.minimum(np.asarray(scene, np.float64), SATURATION) * exposure
    w2 = white_point ** 2
    per_channel = e * (1.0 + e / w2) / (1.0 + e)
    y = (e @ LUMINANCE)[..., None]
    keeps_colour = e * (1.0 + y / w2) / (1.0 + y)
    t = np.clip((y - 1.0) / 2.0, 0.0, 1.0)
    k = TONE_MAP_SHOULDER * t * t * (3.0 - 2.0 * t)
    mapped = per_channel + (keeps_colour - per_channel) * k
    encoded = np.clip(mapped, 0.0, 1.0) ** (1.0 / gamma)
    return np.clip(0.5 + (encoded - 0.5) * contrast, 0.0, 1.0)


def to_image(view: RadianceImage, exposure: Optional[float] = None,
             gamma: float = DEFAULT_GAMMA,
             white_point: float = DEFAULT_WHITE_POINT,
             contrast: float = DEFAULT_CONTRAST) -> np.ndarray:
    """A picture of a radiance image: (height, width, 3) values in [0, 1].

    Parameters
    ----------
    view : RadianceImage
        From witness, behold or load_radiance.
    exposure : float, optional
        What the light is multiplied by; twice as much is one stop brighter.
        At 1 a sunlit white wall is 1 going into the tone curve. Default:
        auto_exposure(view). Give one number to compare several views.
    gamma, white_point, contrast : float
        The display gamma, the exposed light that shows as white, and the
        contrast about mid-grey after the gamma.
    """
    if not isinstance(view, RadianceImage):
        raise TypeError("to_image takes a RadianceImage, as the renderers "
                        f"return; got {type(view).__name__}")
    if exposure is None:
        exposure = auto_exposure(view)
    for name, value in (("exposure", exposure), ("gamma", gamma),
                        ("white_point", white_point), ("contrast", contrast)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive; got {value}")
    return tone_map(relative_radiance(view), exposure, gamma, white_point,
                    contrast).astype(np.float32)


def quantize_uint8(
    image: np.ndarray,
    dither: bool = True,
    seed: Optional[int] = 0,
) -> np.ndarray:
    """Encode a float RGB image (values in [0, 1]) to 8-bit, with dither.

    The renderers accumulate in float and their output is smooth: a sky
    gradient, a stretch of open water, the flank of a cloud. Rounding such a
    ramp to 8 bits draws its iso-contours — the quantization error is a
    *deterministic* function of the value, so it is constant along a contour
    and jumps by a level across it, which the eye reads as Mach banding. No
    amount of renderer work removes that; it is made at the encode.

    The cure is to decorrelate the error from the signal by adding ~1 LSB of
    zero-mean noise before rounding (TPDF: the sum of two uniforms, which is
    what makes the error's *variance* signal-independent as well as its mean,
    so the ramp carries an even grain instead of a modulated one). The
    amplitude is below perception on its own — the render's own Monte Carlo
    grain is an order of magnitude larger — and the mean is preserved exactly,
    so nothing about the image's brightness or look changes.

    Two details that matter:

    - The rounding is round-to-nearest, not truncation. Truncation is a
      uniform -0.5 LSB bias, i.e. every image half a level dark; with a
      symmetric dither it would also defeat the dither's zero mean.
    - The dither tapers to zero within one level of the 0 and 255 rails, so a
      clipped highlight or a true black stays exactly clipped rather than
      picking up speckle. Clipping the dithered value instead would reintroduce
      a bias exactly where there is no quantization error to hide.

    Parameters
    ----------
    image : ndarray
        Float image; values outside [0, 1] are clipped.
    dither : bool, optional
        Set False for a bit-exact, noise-free encode (still round-to-nearest).
    seed : int or None, optional
        Seed for the dither. Fixed by default so renders stay reproducible;
        pass None to draw from OS entropy.

    Returns
    -------
    ndarray of uint8, same shape as `image`.
    """
    # float32 throughout: 24 bits of mantissa over a 0..255 range is eight
    # orders of magnitude more than an 8-bit encode can use, and it halves the
    # cost of drawing one dither sample per subpixel.
    v = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0) * np.float32(255)
    if dither:
        rng = np.random.default_rng(seed)
        tpdf = rng.random(v.shape, dtype=np.float32)
        tpdf -= rng.random(v.shape, dtype=np.float32)
        # Full amplitude everywhere except within one level of the rails,
        # where a clipped highlight or a true black must stay exact.
        v = v + tpdf * np.clip(np.minimum(v, np.float32(255) - v), 0.0, 1.0)
    return np.clip(np.rint(v), 0.0, 255.0).astype(np.uint8)


def picture_path(output: Optional[str], name: str) -> Path:
    """Where a command writes its picture, the folder made if it is not there:
    `<name>.png` in the folder `output` (none: here), or `output` itself where
    that ends in .png."""
    path = Path(output or ".")
    if path.suffix != ".png":
        path = path / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_image(
    image: np.ndarray,
    output_path: str,
    dither: bool = True,
    seed: Optional[int] = 0,
) -> None:
    """Save a float RGB image (values in [0, 1]) as an 8-bit PNG.

    Companion to the library render functions (`cv.glimpse`, `cv.behold`),
    which return arrays and never write files themselves. See
    :func:`quantize_uint8` for the encode, which is dithered.
    """
    from PIL import Image as PILImage

    PILImage.fromarray(quantize_uint8(image, dither=dither, seed=seed)).save(
        str(output_path))

# Cloud color scheme for optical depth visualization.
#
# This is turbulon-analysis's albedo-field ramp
# (fractal-analysis/scripts/plot_albedo_fields.py), adopted here so a peek
# and a paper figure of the same field are the same picture. Not a two-stop
# interpolation from a violet-leaning blue like #3A4AA6, which reads as a
# colour scheme rather than as water.
#
# The stops matter as much as the endpoints: the ramp is deliberately monotone
# in lightness, so the field reads as cloud over ocean rather than as a
# two-colour map. Interpolating straight from the deep blue to white — which
# is what changing only the clear-sky colour would give — passes through a
# washed mid-blue that neither end asked for.
sky_blue = '#061a3c'          # clear sky, i.e. deep ocean seen from above
cloud_colors = matplotlib.colors.LinearSegmentedColormap.from_list(
    'cloud_colors',
    [
        (0.00, sky_blue),
        (0.18, '#123f74'),
        (0.38, '#2f74ac'),
        (0.60, '#79b0d6'),
        (0.80, '#c6ddee'),
        (1.00, '#ffffff'),
    ]
)

# The one warm thing in the frame: the camera marker and its field of view.
# Shared with the app's chrome — soar's --hot and the landing page's --amber
# are this same value — so the overlay reads as annotation rather than as
# part of the field, whichever end of the cloud ramp it happens to cross.
ACCENT = '#e8834a'


def plot_optical_depth(
    optical_depth_2d: np.ndarray,
    output_path: Optional[str] = None,
    cmap=None,
    label_dirs: bool = False,
    camera_overlay: Optional[Dict[str, Any]] = None,
    print_save: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot 2D column optical depth from above.

    Parameters
    ----------
    optical_depth_2d : ndarray (ny, nx)
        2D optical depth field
    output_path : str, optional
        Path to save figure (PNG). Required - no display.
    cmap : matplotlib.colors.Colormap, optional
        Colormap (default: cloud_colors, sky blue to white)
    label_dirs : bool, optional
        If True, label N/S/W/E sections of domain (default: False)
    camera_overlay : dict, optional
        Optional camera/FOV annotation with keys:
        - 'camera_xy': (x, y) camera position in image pixel coordinates
        - 'fov_endpoints': list of (x, y) endpoints for FOV rays
        - 'circle_radius': optional radius in pixels; if provided, draws
          a circle instead of FOV rays/dot (for zenith/nadir ambiguity)
    print_save : bool, optional
        If True, print saved filepath (default: True)

    Returns
    -------
    fig, ax
        Matplotlib figure and axes objects
    """
    if cmap is None:
        cmap = cloud_colors

    ny, nx = optical_depth_2d.shape

    # Create figure with domain aspect ratio preserved.
    # Keep the longer image side at 2048 px for consistent output quality.
    dpi = 150
    long_side_px = 2048
    if nx >= ny:
        width_px = long_side_px
        height_px = max(1, int(round(long_side_px * ny / nx)))
    else:
        height_px = long_side_px
        width_px = max(1, int(round(long_side_px * nx / ny)))

    figsize = (width_px / dpi, height_px / dpi)
    fig = plt.figure(figsize=figsize, dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])

    # Plot with no axes/labels
    ax.imshow(
        optical_depth_2d,
        cmap=cmap,
        origin='lower',
        interpolation='nearest',
        vmin=0,
        vmax=1,
        aspect='auto',
    )
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_autoscale_on(False)
    ax.axis('off')

    # Add directional labels if requested
    if label_dirs:
        # Font size scaled to image size (roughly 10% of domain width)
        fontsize = max(12, int(nx / 10))
        bbox_props = dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', linewidth=1.5)

        # East (+x, right) - center right, very close to edge
        ax.text(nx - 5, ny / 2, 'E', fontsize=fontsize, color='black',
                ha='right', va='center', bbox=bbox_props, weight='bold')

        # West (-x, left) - center left, very close to edge
        ax.text(5, ny / 2, 'W', fontsize=fontsize, color='black',
                ha='left', va='center', bbox=bbox_props, weight='bold')

        # North (+y, top) - top center, very close to edge
        ax.text(nx / 2, ny - 5, 'N', fontsize=fontsize, color='black',
                ha='center', va='top', bbox=bbox_props, weight='bold')

        # South (-y, bottom) - bottom center, very close to edge
        ax.text(nx / 2, 5, 'S', fontsize=fontsize, color='black',
                ha='center', va='bottom', bbox=bbox_props, weight='bold')

    # Optional camera and field-of-view overlay
    if camera_overlay is not None:
        cam_x, cam_y = camera_overlay['camera_xy']
        fov_endpoints = camera_overlay.get('fov_endpoints', [])
        circle_radius = camera_overlay.get('circle_radius')
        # Constants in points, not functions of the grid. The image is always
        # `long_side_px` on its long side whatever the field's shape, so a
        # size like `max(nx, ny) / 900` would grow the annotation with the
        # number of cells while the picture it sits on stays the same size —
        # a 4096-cell field would get a marker twice the weight of a
        # 1024-cell one for no reason the viewer could see. Roughly a 2 px
        # line and an 17 px dot at 2048 px: enough to find, thin enough not
        # to cover the structure it is pointing at, which 3 px lines do.
        linewidth = 1.0

        if circle_radius is not None:
            circle = plt.Circle(
                (cam_x, cam_y),
                float(circle_radius),
                fill=False,
                edgecolor=ACCENT,
                linewidth=linewidth,
                alpha=0.95,
                clip_on=True,
                zorder=4,
            )
            ax.add_patch(circle)
        else:
            marker_size = 70.0

            for end_x, end_y in fov_endpoints:
                ax.plot(
                    [cam_x, end_x],
                    [cam_y, end_y],
                    color=ACCENT,
                    linewidth=linewidth,
                    alpha=0.95,
                    solid_capstyle='round',
                    clip_on=True,
                    zorder=4,
                )

            # Ringed in the clear-sky blue rather than in white. The marker
            # sits wherever the camera happens to be, which is as often on a
            # white cloud top as on open water, and a white ring vanishes on
            # the first of those. The dark end of the ramp holds against both
            # and belongs to the picture.
            ax.scatter(
                [cam_x],
                [cam_y],
                s=marker_size,
                c=ACCENT,
                edgecolors=sky_blue,
                linewidths=max(0.6, linewidth * 0.5),
                clip_on=True,
                zorder=5,
            )

    # Save (required)
    if not output_path:
        raise ValueError("output_path is required - no display mode")
    plt.savefig(output_path, dpi=dpi, pad_inches=0)
    if print_save:
        print(f"  ✓ Saved {output_path}")
    plt.close(fig)

    return fig, ax


# --- a soar still's metadata -----------------------------------------------------

# soar writes how a still was made (the source file, camera, sun, renderer
# and the command that reproduces it) into this PNG text chunk.
PNG_TEXT_KEY = "cloudyview.render_metadata"


def read_metadata(path: str | Path) -> dict[str, Any]:
    """The metadata soar embedded in the still at `path`."""
    from PIL import Image

    with Image.open(path) as image:
        raw = image.info.get(PNG_TEXT_KEY)
    if raw is None:
        raise KeyError(f"{path!s} has no {PNG_TEXT_KEY!r} PNG metadata chunk.")
    return json.loads(raw)


def camera_from_metadata(metadata: Mapping[str, Any]) -> Camera:
    """The Camera a still was taken with, from its metadata."""
    c = metadata["camera"]
    return Camera(position=tuple(c["position"]), azimuth=c["azimuth"],
                  elevation=c["elevation"], fov=c["fov"])
