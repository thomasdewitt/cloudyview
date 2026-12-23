"""The sea's waves: two periodic layers of slopes, made from a measured wave
spectrum.

The wind's waves follow Elfouhaily, Chapron, Katsaros and Vandemark (1997, J.
Geophys. Res. 102, 15781), the omnidirectional curvature spectrum and its
spreading in direction, for a wind of WIND_M_S blowing for long: at 5 m/s the
energy peaks at waves 23 m long. A faint swell from another direction lies
under them. Phases are random, and the crests are then sharpened by the
horizontal motion of the water in each wave (Gerstner's, to first order).

One patch cannot hold both a 0.2 m ripple and a 150 m swell, so the spectrum is
split at SPLIT_M between two patches of n texels a side: SHORT, of cell dx, and
LONG, of cell LONG_RATIO dx. The shader reads and adds the two (ocean.wgsl).
"""

import numpy as np
from scipy.ndimage import map_coordinates

G = 9.81
WIND_M_S = 5.0
WIND_TOWARD_DEG = 32.0     # from +x, toward +y; off the axes of the patches
SPLIT_M = 9.0              # shorter waves in the short layer, longer in the long
LONG_RATIO = 16
SWELL_LENGTH_M = 120.0
SWELL_HEIGHT_M = 0.45      # significant height, 4 standard deviations
SWELL_TOWARD_DEG = 85.0
SHARPEN = 0.8              # of the full Gerstner displacement


def wind_sea(k: np.ndarray):
    """Elfouhaily's spectrum at wavenumber k (rad/m): the variance of height
    per wavenumber S(k) (m^3), and the spreading Delta(k) of
    (1 + Delta cos 2 phi) / (2 pi)."""
    u = WIND_M_S
    omega = 0.84                                    # fully developed
    kp = G * (omega / u) ** 2
    c = np.sqrt(G / k * (1.0 + (k / 370.0) ** 2))
    cp = np.sqrt(G / kp)
    cd = (0.8 + 0.065 * u) * 1e-3
    friction = np.sqrt(cd) * u
    # The long waves: Pierson and Moskowitz's shape with JONSWAP's peak.
    sigma = 0.08 * (1.0 + 4.0 * omega ** -3)
    peak = 1.7 ** np.exp(-(np.sqrt(k / kp) - 1.0) ** 2 / (2.0 * sigma ** 2))
    onset = np.exp(-1.25 * (kp / k) ** 2)
    fall = onset * peak * np.exp(
        -omega / np.sqrt(10.0) * (np.sqrt(k / kp) - 1.0))
    low = 0.5 * 6e-3 * np.sqrt(omega) * cp / c * fall
    # The short ones, with the long ones' onset: the paper's own form of this
    # branch does not fall off toward long waves and gives them a height.
    cm = 0.23
    am = 1e-2 * (1.0 + np.log(friction / cm) if friction < cm
                 else 1.0 + 3.0 * np.log(friction / cm))
    high = 0.5 * max(am, 0.0) * cm / c * onset * np.exp(-0.25 * (k / 370.0 - 1.0) ** 2)
    delta = np.tanh(np.log(2.0) / 4.0 + 4.0 * (c / cp) ** 2.5
                    + 0.13 * friction / cm * (cm / c) ** 2.5)
    return (low + high) / k ** 3, delta


def _layer(n: int, dx: float, longest: float, shortest: float,
           swell: bool, rng: np.random.Generator):
    """(slope_x, slope_y, height) of the waves between two lengths on an n x n
    periodic patch, float64, rows y and columns x."""
    f = 2.0 * np.pi * np.fft.fftfreq(n, dx)
    kx, ky = np.meshgrid(f, f)
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    s, delta = wind_sea(k)
    angle = np.arctan2(ky, kx) - np.radians(WIND_TOWARD_DEG)
    density = s / k * (1.0 + delta * np.cos(2.0 * angle)) / (2.0 * np.pi)
    if swell:
        k0 = 2.0 * np.pi / SWELL_LENGTH_M
        a = np.radians(SWELL_TOWARD_DEG)
        along = kx * np.cos(a) + ky * np.sin(a)
        across = -kx * np.sin(a) + ky * np.cos(a)
        bump = np.exp(-0.5 * ((np.abs(along) - k0) / (0.30 * k0)) ** 2
                      - 0.5 * (across / (0.40 * k0)) ** 2)
        dk = (2.0 * np.pi / (n * dx)) ** 2
        density = density + bump * (SWELL_HEIGHT_M / 4.0) ** 2 / (
            bump.sum() * dk)
    density[(k > 2.0 * np.pi / shortest) | (k <= 2.0 * np.pi / longest)] = 0.0
    density[0, 0] = 0.0
    # White noise shaped by the spectrum: real by construction.
    noise = np.fft.fft2(rng.standard_normal((n, n)))
    h = noise * np.sqrt(density) * (2.0 * np.pi / dx)
    back = lambda F: np.real(np.fft.ifft2(F))
    height = back(h)
    fields = [back(1j * kx * h), back(1j * ky * h)]
    # Water in a wave moves toward its crest: the point seen at x came from a,
    # x = a + D(a). Solved by iteration, then the slope carried over with the
    # map's Jacobian.
    dx_, dy_ = (SHARPEN * back(1j * q / k * h) for q in (kx, ky))
    dxx, dyy, dxy = (SHARPEN * back(-p * q / k * h)
                     for p, q in ((kx, kx), (ky, ky), (kx, ky)))
    rows, cols = np.mgrid[0:n, 0:n].astype(np.float64)
    at = lambda F, r, c: map_coordinates(F, (r, c), order=3, mode="grid-wrap")
    r, c = rows, cols
    for _ in range(12):
        r, c = rows - at(dy_, r, c) / dx, cols - at(dx_, r, c) / dx
    sx, sy = (at(F, r, c) for F in fields)
    a11, a22, a12 = 1.0 + at(dxx, r, c), 1.0 + at(dyy, r, c), at(dxy, r, c)
    det = a11 * a22 - a12 * a12
    if det.min() <= 0.2:
        raise ValueError(f"the waves fold over (Jacobian {det.min():.2f}); "
                         "SHARPEN is too large")
    return ((a22 * sx - a12 * sy) / det, (a11 * sy - a12 * sx) / det, height)


def make_waves(n: int, dx: float, seed: int, verbose: bool = True):
    """The two layers as (n, n, 4) float32: short slope x, y, long slope x, y,
    each of mean 0. A slope is the height's rise per metre toward +x or +y."""
    rng = np.random.default_rng(seed)
    wide = LONG_RATIO * dx
    layers = [_layer(n, dx, SPLIT_M, 2.0 * dx, False, rng),
              _layer(n, wide, n * wide, SPLIT_M, True, rng)]
    out = np.empty((n, n, 4), np.float32)
    for i, (sx, sy, height) in enumerate(layers):
        out[..., 2 * i] = sx - sx.mean()
        out[..., 2 * i + 1] = sy - sy.mean()
        if verbose:
            print(f"  {('short', 'long')[i]:5} layer: patch "
                  f"{n * (dx, wide)[i]:.1f} m, significant height "
                  f"{4 * height.std():.2f} m, mean square slope "
                  f"{(sx ** 2 + sy ** 2).mean():.6f}, steepest "
                  f"{np.hypot(sx, sy).max():.2f}")
    return out
