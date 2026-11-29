#!/usr/bin/env python
"""A much larger network, told where along each ray the cloud is.

    uv run --extra dev python benchmarking/2026-11-28-full-monte-carlo/ceiling_fit.py \\
        --fluence DIR --demos congestus,dycoms,twpice \\
        [--hidden 128,128,128] [--epochs 20]

THE A/B BRANCH (ab-fitted-lighting). The tiers' networks are two layers of
sixteen fed one optical depth a ray, so that a bake can afford them. This
one is a ceiling for the idea: tier 3's ten rays and targets
(tiers_fit.py), about sixty times the weights, and for each ray three
optical depths in place of one: over the first 200 m, from 200 m to 1 km,
and beyond 1 km (REACHES_M). So it can tell cloud beside a cell from cloud
far off along the same ray.

Reads the cells tiers_fit.py cached (cases/fit/tiers_<demo>.npz), marches
the nearer reaches for them (cached as ceiling_<demo>.npz), and writes
cases/fit/ceiling_net.npz, which compare_views.py lights a picture with.
Prints the same scores as tiers_fit.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import levers                                                     # noqa: E402
import tiers_fit                                                  # noqa: E402
from cloudyview.soar.pathtracer import PathTracer                 # noqa: E402

# Where a ray's optical depth is split (m).
REACHES_M = (200.0, 1000.0)


def ray_segments(pt, state, sun):
    """For every brick's centre and each of tier 3's rays, the optical
    depth over the first reach, between the two, and beyond: (bricks, 10,
    3), the bricks in (z, y, x) order. `sun` is the scene's
    {"sun_azimuth", "sun_elevation"}."""
    az, el = np.radians(sun["sun_azimuth"]), np.radians(sun["sun_elevation"])
    frame = tiers_fit.sun_frame([np.cos(el) * np.sin(az),
                                 np.cos(el) * np.cos(az), np.sin(el)])
    out = []
    for ray in tiers_fit.TIERS[3]:
        d = tiers_fit.direction(ray, frame)
        upto = [pt.ray_tau(state, d, reach).reshape(-1) for reach in REACHES_M]
        whole = pt.ray_tau(state, d).reshape(-1)
        out.append(np.stack([upto[0], np.maximum(upto[1] - upto[0], 0.0),
                             np.maximum(whole - upto[1], 0.0)], axis=-1))
    return np.stack(out, axis=1)


def inputs(segments):
    """The network's inputs: log(1 + tau) / 4 of every ray's three
    stretches, (cells, 30)."""
    return (np.log1p(segments) / 4.0).reshape(len(segments), -1).astype(
        np.float32)


def scene_segments(demo, fluence, cache):
    """ray_segments for the cells tiers_fit.py counted in a demo."""
    path = cache / f"ceiling_{demo}.npz"
    if path.exists():
        return np.load(path)["segments"]
    sigma, _ice, state, _view, sun = levers.load_still(demo, None, 64)
    pt = PathTracer()
    pt.upload_volume(sigma, brick=4)
    near = tiers_fit.counted_cells(
        np.load(fluence / f"{demo}_sigma.npy") > 0).reshape(-1)
    segments = ray_segments(pt, state, sun)[near].astype(np.float32)
    np.savez(path, segments=segments)
    return segments


def forward(net, x):
    """The outputs, and each layer's activations for the way back."""
    acts = [x]
    for w, b in net[:-1]:
        acts.append(np.tanh(acts[-1] @ w.T + b))
    w, b = net[-1]
    return np.logaddexp(0.0, acts[-1] @ w.T + b), acts


def train(x, y, w, hidden, *, seed, epochs, batch=8192, rate=1e-3):
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1]] + list(hidden) + [2]
    net = [[rng.normal(0, 1 / np.sqrt(a), (b, a)).astype(np.float32),
            np.zeros(b, np.float32)] for a, b in zip(sizes[:-1], sizes[1:])]
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    scale = np.array([1.0, 4.0], np.float32)
    step, steps = 0, epochs * (len(x) // batch)
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x) - batch + 1, batch):
            pick = order[i:i + batch]
            out, acts = forward(net, x[pick])
            g = (2.0 * w[pick, None] * scale * (out - y[pick]) / batch
                 * (1.0 - np.exp(-out)))
            grads = []
            for k in range(len(net) - 1, -1, -1):
                grads.append((g.T @ acts[k], g.sum(axis=0)))
                if k:
                    g = (g @ net[k][0]) * (1.0 - acts[k] ** 2)
            grads.reverse()
            step += 1
            lr = rate * 0.5 * (1.0 + np.cos(np.pi * step / steps))
            for k, layer in enumerate(net):
                for j in range(2):
                    m[k][j] = 0.9 * m[k][j] + 0.1 * grads[k][j]
                    v[k][j] = 0.999 * v[k][j] + 0.001 * grads[k][j] ** 2
                    layer[j] -= (lr * (m[k][j] / (1 - 0.9 ** step))
                                 / (np.sqrt(v[k][j] / (1 - 0.999 ** step))
                                    + 1e-8)).astype(np.float32)
        print(f"  epoch {epoch + 1} of {epochs}", flush=True)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fluence", type=Path, required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--hidden", default="128,128,128")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--per-demo", type=int, default=1_500_000)
    ap.add_argument("--cache", type=Path, default=HERE / "cases" / "fit")
    args = ap.parse_args()
    hidden = [int(v) for v in args.hidden.split(",")]
    rng = np.random.default_rng(0)
    scenes = {}
    for demo in args.demos.split(","):
        s = dict(np.load(args.cache / f"tiers_{demo}.npz"))
        s["segments"] = scene_segments(demo, args.fluence, args.cache)
        if len(s["segments"]) != len(s["tau"]):
            raise SystemExit(f"{demo}: {len(s['segments'])} cells marched, "
                             f"{len(s['tau'])} cached by tiers_fit.py")
        take = rng.permutation(len(s["tau"]))[:args.per_demo]
        scenes[demo] = {k: (val[take] if getattr(val, "ndim", 0) else val)
                        for k, val in s.items()}
    x = np.concatenate([inputs(s["segments"]) for s in scenes.values()])
    y = np.concatenate([s["target"] for s in scenes.values()])
    w = np.concatenate([s["weight"] for s in scenes.values()])
    print(f"{len(x)} cells, {x.shape[1]} inputs, hidden layers {hidden}",
          flush=True)
    net = train(x, y, w, hidden, seed=4, epochs=args.epochs)
    for demo, s in scenes.items():
        c = s["cloudy"]
        fit, _ = forward(net, inputs(s["segments"][c]))
        yc, wc = s["target"][c].astype(float), s["weight"][c].astype(float)
        print(f"large network on {demo}: sun "
              f"{tiers_fit.scored(yc[:, 0], fit[:, 0].astype(float), wc)}, "
              f"sky {tiers_fit.scored(yc[:, 1], fit[:, 1].astype(float), wc)}",
              flush=True)
    np.savez(args.cache / "ceiling_net.npz", layers=len(net),
             reaches_m=np.array(REACHES_M),
             open_sky=np.mean([float(s["open_sky"]) for s in scenes.values()]),
             **{f"w{k}": layer[0] for k, layer in enumerate(net)},
             **{f"b{k}": layer[1] for k, layer in enumerate(net)})
    print(f"wrote {args.cache / 'ceiling_net.npz'}")


if __name__ == "__main__":
    sys.exit(main())
