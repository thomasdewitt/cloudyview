#!/usr/bin/env python
"""Bake the cloud phase functions: cloudyview/phase_tables.npz.

    uv run python tools/make_phase_tables.py [--ice-dir DIR]
                                             [--only liquid rain ice]

For liquid droplets, for rain and for nine ice crystal types at three surface
roughnesses, per colour channel: the phase function P (sr^-1, integrating to
1 over the sphere) and one minus the single-scattering albedo. It is what the
post "How Soar works" describes; cloudyview/scattering.py reads it. With --only,
the others stay in the file as they are.

A colour channel is a band BAND_WIDTH wide centred on CENTERS (red, green,
blue): the sum over N_BAND evenly spaced wavelengths, each weighted by the
scattering cross section there (a flat spectrum across the band).

Liquid: Lorenz-Mie theory as in Bohren & Huffman (1983), averaged over a gamma
distribution of droplet radius with effective radius R_EFF (<r^3> / <r^2>) and
standard deviation R_STD:
    P = sum_lambda int S11 n dr / k^2  /  sum_lambda int C_sca n dr
with S11 = (|S1|^2 + |S2|^2) / 2 (their 4.74, 4.77), a_n and b_n in the form
of their 4.88, and C_sca, C_ext from their 4.61, 4.62. The refractive index of
water is Hale & Querry (1973, Appl. Opt. 12, 555-563, 25 C), interpolated
linearly.

Rain: the same theory for the sizes of Marshall & Palmer (1948, J. Meteor. 5,
165-166), whose number falls exponentially with diameter, at effective radius
RAIN_R_EFF. The drops are taken as spheres; the large ones are flattened as they
fall, which dims the sides of a real bow least and its top most.

Ice: the single-scattering database of Yang et al. (2013, J. Atmos. Sci. 70,
330-347) with the improvements of Bi & Yang (2017, JQSRT 189, 228-237), Zenodo
record 5348402 (CC BY 4.0), cut to visible wavelengths: 27 files, 374 MB, not
in git (--ice-dir). Each crystal type is averaged over a gamma distribution of
its maximum dimension, weighted by the scattering cross section. The
distribution's standard deviation is D_REL of its mean, and its mean is the
one that gives every type the effective diameter D_EFF = 1.5 <V> / <A>, V the
volume and A the projected area. D_EFF is twice the effective radius the
extinction formula takes for ice. The database holds the single-scattering
albedo in single precision, so one minus it is good to about 6e-8.
"""
import argparse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "cloudyview" / "phase_tables.npz"
ICE_DIR = (Path.home() / "code-and-data/cloudyview/temp/ice-phase-2026-12-09"
           / "yang2013_v2_visible")

CENTERS = [0.65, 0.55, 0.45]                           # um: red, green, blue
BAND_WIDTH, N_BAND = 0.05, 5                           # um; wavelengths per band
WATER = np.array([                                     # Hale & Querry 1973: wavelength (um), n, k
    [0.425, 1.338, 1.30e-9], [0.450, 1.337, 1.02e-9], [0.475, 1.336, 9.35e-10], [0.500, 1.335, 1.00e-9],
    [0.525, 1.334, 1.32e-9], [0.550, 1.333, 1.96e-9], [0.575, 1.333, 3.60e-9], [0.600, 1.332, 1.09e-8],
    [0.625, 1.332, 1.39e-8], [0.650, 1.331, 1.64e-8], [0.675, 1.331, 2.23e-8]])
R_EFF, R_STD = 10.0, 1.0                               # um, droplet radius
R_MEAN = (R_EFF + np.sqrt(R_EFF ** 2 - 8 * R_STD ** 2)) / 2   # a gamma distribution has r_eff = mean + 2 std^2 / mean
RAIN_R_EFF = 600.0                                     # um: 0.64 g/m^3 of rain (optical_depth.rain_effective_radius)
D_EFF, D_REL = 60.0, 0.2                               # um, effective diameter; std / mean of maximum dimension
HABITS = ['single_column', 'hollow_column', 'plate', 'droxtal', 'SBR', 'HBR', '8_columns', '5_plates', '10_plates']
ROUGH = {'0': 'Rough000', '0.03': 'Rough003', '0.5': 'Rough050'}       # sigma -> the database's folder


def band(center):
    """The wavelengths that stand for one band: the middles of N_BAND equal slices of it."""
    return np.round(center + BAND_WIDTH * ((np.arange(N_BAND) + 0.5) / N_BAND - 0.5), 6)


def water_index(lam):
    return np.interp(lam, WATER[:, 0], WATER[:, 1]) + 1j * np.interp(lam, WATER[:, 0], WATER[:, 2])


def sphere_integral(theta, p):
    """int P dOmega, with P linear in the cosine between angles, which is how
    the renderers read a table."""
    mu = np.cos(theta)
    return 2 * np.pi * np.sum(0.5 * (p[1:] + p[:-1]) * (mu[:-1] - mu[1:]))


def gamma_density(x, mean, std):
    """Gamma distribution with this mean and standard deviation, not normalized."""
    shape, scale = (mean / std) ** 2, std ** 2 / mean
    log = (shape - 1) * np.log(x) - x / scale           # in logarithms: a narrow distribution overflows otherwise
    return np.exp(log - log.max())


# ---------------------------------------------------------------- liquid: Lorenz-Mie
def mie_coefficients(x, m):
    """a_n, b_n (Bohren & Huffman 4.88) for size parameters x (array) and refractive index m.

    Returns arrays of shape (len(x), n_max), n = 1 .. n_max, zero beyond each x's own cutoff
    n_stop = x + 4 x^(1/3) + 2.
    """
    x = np.asarray(x, np.float64)
    n_stop = np.floor(x + 4 * x ** (1 / 3) + 2).astype(int)
    n_max = int(n_stop.max())
    mx = m * x
    # logarithmic derivative D_n(mx), downward
    n_start = int(max(n_max, np.abs(mx).max())) + 16
    d = np.zeros((n_start + 1, x.size), complex)
    for n in range(n_start, 0, -1):
        d[n - 1] = n / mx - 1 / (d[n] + n / mx)
    # Riccati-Bessel psi_n(x) and chi_n(x), upward; xi_n = psi_n - i chi_n
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    a = np.zeros((x.size, n_max), complex)
    b = np.zeros((x.size, n_max), complex)
    with np.errstate(over='ignore', invalid='ignore'):
        for n in range(1, n_max + 1):
            psi = (2 * n - 1) / x * psi1 - psi0
            chi = (2 * n - 1) / x * chi1 - chi0
            xi, xi1 = psi - 1j * chi, psi1 - 1j * chi1
            fa, fb = d[n] / m + n / x, m * d[n] + n / x
            live = n <= n_stop
            a[:, n - 1] = np.where(live, (fa * psi - psi1) / (fa * xi - xi1), 0)
            b[:, n - 1] = np.where(live, (fb * psi - psi1) / (fb * xi - xi1), 0)
            psi0, psi1, chi0, chi1 = psi1, psi, chi1, chi
    return a, b


def angular_functions(theta, n_max):
    """pi_n and tau_n (Bohren & Huffman 4.47), shape (n_max, len(theta))."""
    mu = np.cos(theta)
    pi = np.zeros((n_max, theta.size))
    tau = np.zeros((n_max, theta.size))
    p0, p1 = np.zeros_like(mu), np.ones_like(mu)
    for n in range(1, n_max + 1):
        pi[n - 1], tau[n - 1] = p1, n * mu * p1 - (n + 1) * p0
        p0, p1 = p1, ((2 * n + 1) * mu * p1 - (n + 1) * p0) / n
    return pi, tau


def mie(x, m, theta):
    """S11(theta), without its 1/k^2, and the efficiencies Q_sca and Q_ext, per size parameter."""
    a, b = mie_coefficients(x, m)
    n = np.arange(1, a.shape[1] + 1)
    pi, tau = angular_functions(theta, a.shape[1])
    w = (2 * n + 1) / (n * (n + 1))
    s1 = (a * w) @ pi + (b * w) @ tau
    s2 = (a * w) @ tau + (b * w) @ pi
    s11 = 0.5 * (np.abs(s1) ** 2 + np.abs(s2) ** 2)
    q_sca = 2 / x ** 2 * ((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum(1)
    q_ext = 2 / x ** 2 * ((2 * n + 1) * (a + b).real).sum(1)
    return s11, q_sca, q_ext


def check_mie():
    # the worked example of Bohren & Huffman's appendix A: m = 1.55, x = 5.213
    theta = np.radians(np.linspace(0, 180, 3601))
    x = np.array([2 * np.pi * 0.525 / 0.6328])
    s11, q_sca, q_ext = mie(x, 1.55 + 0j, theta)
    assert abs(2 * np.trapezoid(s11[0] * np.sin(theta), theta) / x[0] ** 2 / q_sca[0] - 1) < 1e-4   # int S11 dOmega / k^2 = C_sca
    q_back = 4 * s11[0, -1] / x[0] ** 2
    print('Mie check (Bohren & Huffman: 3.10543, 3.10543, 2.92534):', q_sca[0], q_ext[0], q_back)
    assert abs(q_sca[0] - 3.10543) < 2e-5 and abs(q_ext[0] - 3.10543) < 2e-5 and abs(q_back - 2.92534) < 2e-5


def water(theta_deg, r, n_r, block, bands=None):
    """The phase function and the albedo, per band, of water drops of radius r
    (um), n_r of each, `block` of them at a time to bound memory."""
    theta = np.radians(theta_deg)
    out, albedo = [], []
    for lams in (bands or [band(c) for c in CENTERS]):
        s11 = np.zeros(theta.size)                      # sum over the band of int S11 n dr / k^2
        c_sca = c_ext = 0.0
        for lam in lams:
            k, m = 2 * np.pi / lam, water_index(lam)
            for lo in range(0, r.size, block):
                rr, nn = r[lo:lo + block], n_r[lo:lo + block]
                s, q_sca, q_ext = mie(k * rr, m, theta)
                s11 += (s * nn[:, None]).sum(0) / k ** 2
                c_sca += (q_sca * np.pi * rr ** 2 * nn).sum()
                c_ext += (q_ext * np.pi * rr ** 2 * nn).sum()
        p = s11 / c_sca
        norm = sphere_integral(theta, p)
        assert abs(norm - 1) < 2e-3, f'water near {lams.mean()} um integrates to {norm}'
        out.append(p / norm)
        albedo.append(c_sca / c_ext)
    return out, albedo


def liquid(theta_deg, r_mean=R_MEAN, r_std=R_STD, bands=None):
    r = np.arange(0.5, 30.0005, 0.005)                  # um; the distribution is negligible outside
    return water(theta_deg, r, gamma_density(r, r_mean, r_std), 400, bands)


def rain(theta_deg, r_eff=RAIN_R_EFF, n=300):
    # exp(-3 r / r_eff) has <r^3> / <r^2> = r_eff. 0.2 % of its area is in drops
    # smaller than these and 0.004 % in larger. Half as many radii move the
    # table by 1 to 4 % rms between angles, which is the ripple of single sizes.
    r = np.geomspace(50.0, 3000.0, n)
    return water(theta_deg, r, np.exp(-3 * r / r_eff) * np.gradient(r), 25)


def mean_dimension(dmax, volume, area):
    """The mean maximum dimension (um) whose size distribution has the
    effective diameter D_EFF."""
    def effective(mean):
        n = gamma_density(dmax, mean, D_REL * mean)
        return 1.5 * np.trapezoid(volume * n, dmax) / np.trapezoid(area * n, dmax)

    lo, hi = 5.0, 3000.0
    assert effective(lo) < D_EFF < effective(hi)
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if effective(mid) < D_EFF else (lo, mid)
    return float(np.sqrt(lo * hi))


def ice(habit, folder, ice_dir):
    path = Path(ice_dir) / f'{habit}_{folder}_visible.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path}: the visible-wavelength cut of the ice database is missing')
    z = np.load(path)
    theta_deg, dmax = z['angle_deg'].astype(np.float64), z['dmax_um']
    theta = np.radians(theta_deg)
    mean = mean_dimension(dmax, z['volume_um3'][0], z['area_um2'][0])
    n_d = gamma_density(dmax, mean, D_REL * mean)
    out, coalbedo = [], []
    for center in CENTERS:
        num, sca, absorbed, ext = np.zeros(theta.size), 0.0, 0.0, 0.0
        for lam in band(center):
            j = int(np.abs(z['wavelength_um'] - lam).argmin())
            assert abs(z['wavelength_um'][j] - lam) < 1e-6, f'{lam} um is not on the database grid'
            c_ext = z['qext'][j] * z['area_um2'][j] * n_d
            w = c_ext * z['ssa'][j]
            num += np.trapezoid(z['p11'][j].astype(np.float64) * w[:, None], dmax, axis=0)
            sca += np.trapezoid(w, dmax)
            absorbed += np.trapezoid(c_ext * (1 - z['ssa'][j].astype(np.float64)), dmax)
            ext += np.trapezoid(c_ext, dmax)
        p = num / (4 * np.pi * sca)
        norm = sphere_integral(theta, p)
        assert abs(norm - 1) < 2e-3, f'{habit} {folder} near {center} um integrates to {norm}'
        out.append(p / norm)
        coalbedo.append(absorbed / ext)
    return theta_deg, out, coalbedo, mean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ice-dir', default=ICE_DIR, type=Path)
    ap.add_argument('--only', nargs='+', choices=['liquid', 'rain', 'ice'], default=['liquid', 'rain', 'ice'])
    args = ap.parse_args()
    check_mie()
    tables = {'centers_um': np.array(CENTERS), 'band_width_um': BAND_WIDTH}
    if len(args.only) < 3:
        with np.load(OUT) as kept:
            tables = {k: kept[k] for k in kept.files if k.split('_')[0] not in args.only}
    for species in args.only:
        tables |= {'liquid': liquid_tables, 'rain': rain_tables, 'ice': lambda: ice_tables(args.ice_dir)}[species]()
    np.savez_compressed(OUT, **tables)
    print(OUT, OUT.stat().st_size, 'bytes')


def liquid_tables():
    # Finest where the forward peak is: a table is read as linear in the
    # cosine between its angles.
    angles = np.round(np.concatenate((np.arange(0, 5, 0.02), np.arange(5, 15, 0.05),
                                      np.arange(15, 180.05, 0.1))), 2)
    p, albedo = liquid(angles)
    print('liquid: one minus albedo', 1 - np.array(albedo))
    return {'liquid_angle_deg': angles, 'liquid_P': np.array(p, np.float32).T,
            'liquid_coalbedo': 1 - np.array(albedo), 'liquid_effective_radius_um': R_EFF}


def rain_tables():
    # The half of the light that a drop bends round itself is within a
    # twentieth of a degree of forward.
    angles = np.concatenate(([0.0], np.geomspace(1e-4, 1, 160), np.arange(1.05, 10, 0.05),
                             np.arange(100, 1801) / 10))
    p, albedo = rain(angles)
    print('rain: one minus albedo', 1 - np.array(albedo))
    return {'rain_angle_deg': angles, 'rain_P': np.array(p, np.float32).T,
            'rain_coalbedo': 1 - np.array(albedo), 'rain_effective_radius_um': RAIN_R_EFF}


def ice_tables(ice_dir):
    tables = {'ice_effective_diameter_um': D_EFF,
              'ice_habits': np.array(HABITS), 'ice_roughness': np.array([float(s) for s in ROUGH])}
    ice_p = ice_co = None
    means = np.zeros((len(HABITS), len(ROUGH)))
    for i, habit in enumerate(HABITS):
        for j, folder in enumerate(ROUGH.values()):
            th, p, co, means[i, j] = ice(habit, folder, ice_dir)
            if ice_p is None:
                tables['ice_angle_deg'] = th
                ice_p = np.zeros((len(HABITS), len(ROUGH), th.size, 3), np.float32)
                ice_co = np.zeros((len(HABITS), len(ROUGH), 3))
            assert np.allclose(tables['ice_angle_deg'], th, atol=1e-6)
            ice_p[i, j], ice_co[i, j] = np.array(p).T, co
        print(f'{habit:14s} mean maximum dimension {means[i, 0]:.0f} um, one minus albedo {ice_co[i, 0]}')
    return tables | {'ice_P': ice_p, 'ice_coalbedo': ice_co, 'ice_mean_dimension_um': means}


if __name__ == '__main__':
    main()
