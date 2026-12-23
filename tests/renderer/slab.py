"""Light from a uniform, horizontally endless slab of cloud, solved without
random numbers, for the path tracer to be held to.

radiance() gives the sunlight a slab sends straight up and straight down.
Seen along the vertical, light carries no memory of the sun's azimuth, so the
azimuthal mean of the equation of transfer is the whole problem, and adding
and doubling solves it (van de Hulst 1963; Hansen and Travis 1974, sec. 3.2):
the exact reflection and transmission of a layer so thin that light scatters
in it once at most, doubled until it is as thick as the slab. What is left to
choose is numerical, the number of angles (STREAMS) and the first layer's
thickness, and neither moves the answer in the digits used here
(test_slab.py).
"""

from functools import lru_cache

import numpy as np

STREAMS = 256               # Gauss angles in each hemisphere
THINNEST = 1e-7             # the most optical depth the first layer may have


def legendre(degree, mu):
    """P_0 .. P_degree at mu: (degree + 1, len(mu))."""
    mu = np.asarray(mu, float)
    p = np.ones((degree + 1, mu.size))
    if degree:
        p[1] = mu
    for n in range(1, degree):
        p[n + 1] = ((2 * n + 1) * mu * p[n] - n * p[n - 1]) / (n + 1)
    return p


def moments(one_minus_mu, values, degree):
    """The phase function's mean of each P_l(mu), the function linear in mu
    between its nodes."""
    x, w = np.polynomial.legendre.leggauss(6)
    # Nodes close enough together for the fastest polynomial.
    fine = 2 * np.sin(np.linspace(0, np.pi / 2, 2 * degree + 2)) ** 2
    nodes = np.union1d(one_minus_mu, fine[1:-1])
    values = np.interp(nodes, one_minus_mu, values)
    one_minus_mu = nodes
    a, b = one_minus_mu[:-1, None], one_minus_mu[1:, None]
    f = 0.5 * (x + 1)
    at = (a + (b - a) * f).ravel()
    weight = (0.5 * (b - a) * w).ravel()
    v = (values[:-1, None] * (1 - f) + values[1:, None] * f).ravel()
    return 2 * np.pi * legendre(degree, 1 - at) @ (weight * v)


def radiance(one_minus_mu, values, albedo, tau, mu_sun, streams=STREAMS,
             thinnest=THINNEST):
    """(up, down): the radiance leaving the top straight up and the bottom
    straight down, the unscattered beam not in it, for a sun of irradiance 1
    on a surface facing it at the angle from the vertical whose cosine is
    mu_sun. Nothing lies below the slab.
    """
    x, w = np.polynomial.legendre.leggauss(streams)
    # The sun's angle and the vertical are nodes without weight.
    mu = np.concatenate((0.5 * (x + 1), [mu_sun, 1.0]))
    weight = np.concatenate((0.5 * w, [0.0, 0.0]))
    degree = 2 * streams - 1
    chi = moments(np.asarray(one_minus_mu, float), np.asarray(values, float),
                  degree) * (2 * np.arange(degree + 1) + 1)
    p = legendre(degree, mu)
    sign = (-1.0) ** np.arange(degree + 1)
    forward = (p.T * chi) @ p
    backward = (p.T * (chi * sign)) @ p

    doublings = max(0, int(np.ceil(np.log2(tau / thinnest))))
    d = tau / 2 ** doublings
    i, o = mu[None, :], mu[:, None]         # in, out
    r = albedo * backward / (4 * (o + i)) * -np.expm1(-d * (1 / o + 1 / i))
    # (exp(-d/o) - exp(-d/i)) / (o - i), whole where o = i.
    k = d * (1 / i - 1 / o)
    t = albedo * forward / 4 * np.exp(-d / i) * d / (o * i) * np.where(
        np.abs(k) < 1e-12, 1.0, np.expm1(k) / np.where(k == 0, 1.0, k))
    m = 2 * weight * mu
    one = np.eye(mu.size)
    for _ in range(doublings):
        through = np.exp(-d / mu)
        q = (r * m) @ r
        s = np.linalg.solve(one - q * m, q)
        down = t + (s * m) @ t + s * through
        up = (r * m) @ down + r * through
        r, t = (r + through[:, None] * up + (t * m) @ up,
                through[:, None] * down + t * through + (t * m) @ down)
        d *= 2
    return mu_sun / np.pi * r[-1, -2], mu_sun / np.pi * t[-1, -2]


def radiance_of(p, channel, tau, mu_sun, straight_on=0.0, streams=STREAMS):
    """radiance() of a slab of `p` (a scattering.PhaseFunction) in one channel, for
    a function with a forward peak or features too narrow for the series.

    `straight_on` is the share of each scattering that is the forward peak
    (PhaseFunction.without_peak) and counts as not scattered: right as far as the
    peak is narrow against everything the light meets. Of the rest, light scattered
    once is taken in closed form from the function itself, and only what is
    scattered more often from the series (Nakajima and Tanaka 1988)."""
    albedo = 1.0 - p.coalbedo[channel]
    if straight_on:
        p = p.without_peak(straight_on)
    kept = 1.0 - albedo * straight_on
    albedo, tau = albedo * (1.0 - straight_on) / kept, kept * tau
    x, values = p.one_minus_mu, p.values[:, channel]
    light = np.array(radiance(x, values, albedo, tau, mu_sun, streams))
    # Looking down, the light has turned back; looking up, gone on.
    turn = np.array([1.0 + mu_sun, 1.0 - mu_sun])
    degree = 2 * streams - 1
    series = (moments(np.asarray(x, float), np.asarray(values, float), degree)
              * (2 * np.arange(degree + 1) + 1)) @ legendre(degree, 1.0 - turn)
    once = albedo * mu_sun * np.array([
        -np.expm1(-tau * (1.0 + 1.0 / mu_sun)) / (1.0 + mu_sun),
        (np.exp(-tau) - np.exp(-tau / mu_sun)) / (1.0 - mu_sun)])
    return light + once * (np.interp(turn, x, values) - series / (4.0 * np.pi))


@lru_cache(maxsize=None)
def h_function(albedo, mu, points=200):
    """Chandrasekhar's H function for isotropic scattering, at mu."""
    x, w = np.polynomial.legendre.leggauss(points)
    x, w = 0.5 * (x + 1), 0.5 * w
    root = np.sqrt(1 - albedo)
    h = np.ones(points)
    for _ in range(2000):
        new = 1 / (root + 0.5 * albedo * ((x * h * w) / (x[:, None] + x)).sum(1))
        if np.abs(new - h).max() < 1e-14:
            break
        h = new
    return float(1 / (root + 0.5 * albedo * ((x * h * w) / (mu + x)).sum()))
