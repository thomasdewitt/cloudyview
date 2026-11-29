#!/usr/bin/env python
"""The three tiers of approximate illumination: fit and write for the shader.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/tiers_fit.py \\
        --fluence DIR --demos congestus,dycoms [--out cases/fit]

THE A/B BRANCH (ab-fitted-lighting). The illumination of a cell (the sun's
scalar flux without its direct beam, and the sky's as a share of the open
sky's) is fitted, tier by tier, as a small network of the optical depths
along a few rays from the cell to the edge of the box:

    1  one ray: toward the sun;
    2  three: toward the sun, away from it, straight up;
    3  ten: those three, straight down, three at 60 degrees from the sun's
       direction and three at 120, spaced evenly about it.

The truth is tools/behold_fluence.py's forward Monte Carlo tally of each
demo field (branch behold-majorants), on cells of 4 voxels. The rays are
marched by the path tracer's guide pass from each cell's centre. A cell
counts by its extinction; clear cells beside cloud count a little, since
the march reads between cells at a cloud's edge.

Writes cloudyview/soar/shader/fit_tiers.json, which says how the shader
and its hosts lay the rays and the weights out, and prints, for each tier
and demo, the share of the variance of each of the two fluxes over cloudy
cells that the tier accounts for.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
import levers                                                     # noqa: E402
from cloudyview import phase                                      # noqa: E402
from cloudyview.soar.pathtracer import PathTracer                 # noqa: E402

RAY_SLOTS = 12
HIDDEN = 16
# A ray is (frame, a, b, c): frame 1, the direction a s + b e1 + c e2 in the
# sun's frame (s toward the sun, e1 level and at right angles to it, e2 =
# s x e1, which leans up); frame 2, the world direction (a, b, c).
SIN60, COS60 = float(np.sin(np.pi / 3)), 0.5


def ring(cos_polar, azimuths_deg):
    return [[1, cos_polar, SIN60 * float(np.cos(np.radians(a))),
             SIN60 * float(np.sin(np.radians(a)))] for a in azimuths_deg]


SUN, ANTI, UP, DOWN = [1, 1, 0, 0], [1, -1, 0, 0], [2, 0, 0, 1], [2, 0, 0, -1]
TIERS = {
    1: [SUN],
    2: [SUN, ANTI, UP],
    3: [SUN, ANTI, UP, DOWN] + ring(COS60, (90, 210, 330))
       + ring(-COS60, (270, 30, 150)),
}


def sun_frame(sun):
    """(s, e1, e2) for the unit vector toward the sun: the shader's
    fit_ray_direction builds the same."""
    s = np.asarray(sun, np.float64)
    level = np.cross([0.0, 0.0, 1.0], s)
    e1 = (level / np.linalg.norm(level) if np.linalg.norm(level) > 1e-4
          else np.array([1.0, 0.0, 0.0]))
    return s, e1, np.cross(s, e1)


def direction(ray, frame):
    kind, a, b, c = ray
    if kind == 2:
        return np.array([a, b, c], np.float64)
    s, e1, e2 = frame
    d = a * s + b * e1 + c * e2
    return d / np.linalg.norm(d)


def counted_cells(cloudy):
    """The cells a fit counts: the cloudy ones and the clear ones within a
    cell of cloud."""
    near = cloudy.copy()
    for axis in range(3):
        for shift in (1, -1):
            near |= np.roll(cloudy, shift, axis=axis)
    return near


def scene_samples(demo, fluence, cache):
    """Every counted cell of a demo: the ten rays' optical depths, the two
    targets, the weight, and whether the cell is cloudy."""
    path = cache / f"tiers_{demo}.npz"
    if path.exists():
        return dict(np.load(path))
    sigma, ice, state, _view, sun = levers.load_still(demo, None, 64)
    az, el = np.radians(sun["sun_azimuth"]), np.radians(sun["sun_elevation"])
    frame = sun_frame([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az),
                       np.sin(el)])
    pt = PathTracer()
    pt.upload_volume(sigma, brick=4)
    taus = np.stack([pt.ray_tau(state, direction(r, frame))
                     for r in TIERS[3]], axis=-1)             # (z, y, x, 10)
    total = np.load(fluence / f"{demo}_flux_bands.npy").sum(
        axis=0, dtype=np.float64)
    beam = np.load(fluence / f"{demo}_band0_beam.npy").astype(np.float64)
    sky = np.load(fluence / f"{demo}_sky_flux.npy").astype(np.float64)
    sig = np.load(fluence / f"{demo}_sigma.npy").astype(np.float64)
    if taus.shape[:3] != total.shape:
        raise SystemExit(f"{demo}: the tally's cells {total.shape} are not "
                         f"the field's bricks {taus.shape[:3]}")
    cloudy = sig > 0
    near = counted_cells(cloudy)
    # The open sky's flux: the level in clear air at the top of the box.
    open_sky = float(np.median(sky[-1][~cloudy[-1]]))
    weight = np.where(cloudy, sig, 0.1 * np.median(sig[cloudy]))[near]
    out = {
        "tau": taus[near].astype(np.float32),
        "target": np.stack([np.maximum(total - beam, 0.0)[near],
                            (sky / open_sky)[near]], axis=-1
                           ).astype(np.float32),
        "weight": (weight / weight.mean()).astype(np.float32),
        "cloudy": cloudy[near],
        "open_sky": np.float32(open_sky),
    }
    np.savez(path, **out)
    return out


def features(tau, rays):
    """The network's inputs for a tier: log(1 + tau) / 4 of its rays, in
    the tier's order, the other slots zero."""
    index = [TIERS[3].index(r) for r in rays]
    x = np.zeros((tau.shape[0], RAY_SLOTS), np.float32)
    x[:, :len(index)] = np.log1p(tau[:, index]) / 4.0
    return x


def softplus(z):
    return np.logaddexp(0.0, z)


def forward(net, x):
    h1 = np.tanh(x @ net["w1"].T + net["b1"])
    h2 = np.tanh(h1 @ net["w2"].T + net["b2"])
    return softplus(h2 @ net["w3"].T + net["b3"]), (h1, h2)


def train(x, y, w, *, seed, epochs=30, batch=16384, rate=3e-3):
    """Adam on the weighted squared error, the sky's counted four times
    (its numbers are a quarter the sun's)."""
    rng = np.random.default_rng(seed)
    n_in = x.shape[1]
    net = {"w1": rng.normal(0, 1 / np.sqrt(n_in), (HIDDEN, n_in)),
           "b1": np.zeros(HIDDEN),
           "w2": rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, HIDDEN)),
           "b2": np.zeros(HIDDEN),
           "w3": rng.normal(0, 1 / np.sqrt(HIDDEN), (2, HIDDEN)),
           "b3": np.zeros(2)}
    m = {k: np.zeros_like(v) for k, v in net.items()}
    v = {k: np.zeros_like(v) for k, v in net.items()}
    scale = np.array([1.0, 4.0])
    step = 0
    steps = epochs * (len(x) // batch)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x) - batch + 1, batch):
            pick = order[i:i + batch]
            xb, yb, wb = x[pick], y[pick], w[pick]
            out, (h1, h2) = forward(net, xb)
            # d loss / d out, then back through softplus and the layers.
            g = (2.0 * wb[:, None] * scale * (out - yb) / batch
                 * (1.0 - np.exp(-out)))
            grads = {"w3": g.T @ h2, "b3": g.sum(axis=0)}
            g2 = (g @ net["w3"]) * (1.0 - h2 ** 2)
            grads["w2"], grads["b2"] = g2.T @ h1, g2.sum(axis=0)
            g1 = (g2 @ net["w2"]) * (1.0 - h1 ** 2)
            grads["w1"], grads["b1"] = g1.T @ xb, g1.sum(axis=0)
            step += 1
            lr = rate * 0.5 * (1.0 + np.cos(np.pi * step / steps))
            for k in net:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                net[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return net


def packed(net):
    """The weights as the shader's rows of four (uniforms.wgsl, fit.net)."""
    w1 = np.zeros((HIDDEN, RAY_SLOTS))
    w1[:, :net["w1"].shape[1]] = net["w1"]
    rows = []
    for k in range(4):                      # W1: hidden block k, input block c
        for c in range(3):
            for j in range(4):
                rows.append(w1[4 * k:4 * k + 4, 4 * c + j])
    rows += [net["b1"][4 * k:4 * k + 4] for k in range(4)]
    for k in range(4):
        for c in range(4):
            for j in range(4):
                rows.append(net["w2"][4 * k:4 * k + 4, 4 * c + j])
    rows += [net["b2"][4 * k:4 * k + 4] for k in range(4)]
    for k in range(4):
        for o in range(2):
            rows.append(net["w3"][o, 4 * k:4 * k + 4])
    rows.append(np.array([net["b3"][0], net["b3"][1], 0.0, 0.0]))
    return np.concatenate(rows)


def explained(y, fit, w):
    mean = np.average(y, weights=w)
    return 1.0 - np.sum(w * (y - fit) ** 2) / np.sum(w * (y - mean) ** 2)


def scored(y, fit, w):
    """The share of the variance accounted for; the fit's mean over the
    truth's; and their correlation. All weighted."""
    my, mf = np.average(y, weights=w), np.average(fit, weights=w)
    cov = np.average((y - my) * (fit - mf), weights=w)
    corr = cov / np.sqrt(np.average((y - my) ** 2, weights=w)
                         * np.average((fit - mf) ** 2, weights=w))
    return f"{explained(y, fit, w):6.3f} (mean x{mf / my:.2f}, r {corr:.2f})"


def sun_height(demo):
    """The sine of the demo's sun elevation."""
    import prebake_demos as pb
    spec = next(s for s in pb.DEMOS if s["id"] == demo)
    return float(np.sin(np.radians(spec["sun"]["elevation"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fluence", type=Path, required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--cache", type=Path, default=HERE / "cases" / "fit")
    ap.add_argument("--per-demo", type=int, default=1_500_000,
                    help="cells taken from each demo")
    ap.add_argument("--by-sun-height", action="store_true",
                    help="fit the sun's flux divided by the sine of the "
                         "sun's elevation: the light a level area takes in")
    ap.add_argument("--holdout", default=None,
                    help="a demo to leave out of the fit and score it on; "
                         "nothing is written")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    demos = args.demos.split(",")
    rng = np.random.default_rng(0)
    scenes = {}
    for demo in demos:
        s = scene_samples(demo, args.fluence, args.cache)
        take = rng.permutation(len(s["tau"]))[:args.per_demo]
        scenes[demo] = {k: (v[take] if getattr(v, "ndim", 0) else v)
                        for k, v in s.items()}
        # What the sun's target is divided by for the fit.
        scenes[demo]["unit"] = (sun_height(demo) if args.by_sun_height
                                else 1.0)
        scenes[demo]["target"] = scenes[demo]["target"] / np.array(
            [scenes[demo]["unit"], 1.0], np.float32)
        print(f"{demo}: {len(s['tau'])} cells counted, "
              f"{int(s['cloudy'].sum())} cloudy; open sky's flux "
              f"{float(s['open_sky']):.3f}", flush=True)
    fitted = [d for d in demos if d != args.holdout]
    tau = np.concatenate([scenes[d]["tau"] for d in fitted])
    y = np.concatenate([scenes[d]["target"] for d in fitted]).astype(float)
    w = np.concatenate([scenes[d]["weight"] for d in fitted]).astype(float)
    if args.holdout:
        print(f"fitted on {', '.join(fitted)}; {args.holdout} left out")

    out = {"ray_slots": RAY_SLOTS, "hidden": HIDDEN, "demos": demos,
           "view_scale": 1.0 - 0.9999 * phase.asymmetry(*phase.liquid_phase()),
           "open_sky": float(np.mean([float(s["open_sky"])
                                      for s in scenes.values()])),
           "by_sun_height": bool(args.by_sun_height),
           "tiers": {}}
    for tier, rays in TIERS.items():
        net = train(features(tau, rays), y, w, seed=tier)
        slots = rays + [[0, 0, 0, 0]] * (RAY_SLOTS - len(rays))
        out["tiers"][str(tier)] = {
            "rays": slots,
            "net": [round(float(v), 6) for v in packed(net)]}
        for demo, s in scenes.items():
            c = s["cloudy"]
            fit, _ = forward(net, features(s["tau"][c], rays))
            yc, wc = s["target"][c].astype(float), s["weight"][c].astype(float)
            # Scored in the flux's own units, whatever the fit's were.
            print(f"tier {tier} ({len(rays):2d} rays) on {demo}: sun "
                  f"{scored(yc[:, 0] * s['unit'], fit[:, 0] * s['unit'], wc)}"
                  f", sky {scored(yc[:, 1], fit[:, 1], wc)}", flush=True)
    if args.holdout:
        return 0
    path = REPO / "cloudyview/soar/shader/fit_tiers.json"
    path.write_text(json.dumps(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
