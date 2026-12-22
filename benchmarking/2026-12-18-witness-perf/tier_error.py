"""What a setting of witness's march, or a change to its shader, does to the
picture: at each tier's own render size, against the tier's own sampling
grain.

    tier_error.py --demos DIR --demo dycoms --lights SCRATCH \\
        --tiers minimal,low --arm tier --arm fine:step=0.5,on=0.5 \\
        --arm wide:step=4,on=16 --ref fine [--save OUT] [--png OUT]
    tier_error.py ... --arm tier --against BEFORE:tier

The demo, its views, its lighting and the adapter are tier_profile.py's
(its head says how the integrated card is chosen). Nothing is timed here.

An arm is a tier's own march (web/soar/constants.js QUALITY_PRESETS[tier]
.witness) with some settings replaced: `step` and `on` (the camera ray's
step and the ray on from the sea's, voxels), `divisor` (the grid of the
depth toward the sun), `rays` (a pixel's side), and any other keyword of
LightMarcher.render, a number. `tier` alone is the tier as it flies. Every
arm of a tier renders at the tier's render size (--scale: another), so arms
are compared pixel for pixel.

Each arm renders --seeds frames of one ray a pixel (twice the tier's
parkedFrames where that is more), the same seeds for every arm. Reported
for each (tier, view, arm), in 8-bit display levels (the mean radiance tone
mapped as the app's frame is, at the exposure the automatic exposure takes
for the reference's mean):

  rms, p99.9, max   the arm's mean picture against the reference's (--ref,
                    an arm of this run; or --against DIR:ARM, an arm
                    another run saved, which is how two versions of the
                    shader are compared), over pixels and channels;
  floor             what that rms would be for two arms that differ only in
                    their seeds: the reference's first half of the seeds
                    against its second, over the root of 2;
  bias              the part of rms that more frames would not take away:
                    the root of the mean, over pixels and channels, of the
                    difference in the first half of the seeds times the
                    difference in the second (the halves' noise is
                    independent, so only what they share is left; 0 where
                    that mean is negative);
  grain             the arm's own sampling grain where it is held: the mean
                    of the tier's parkedFrames frames against the mean of as
                    many others (the app's parked view);
  frame             the same for one frame against one other.

And by class of pixel, as benchmarking/2026-12-16-witness/step_tiers.py
(cloud: optical depth along the camera's leg over 1; thin: 0.05 to 1; edge:
over 0.05 beside a pixel of 0.05 or less; all), the luminance of the arm's
mean against the reference's: the share off by more than 2 and 5 %, the
99th percentile of the difference, the ratio of the sums; and beside it the
same between the reference's two halves. And where the cloud is: `cover`,
the share of the picture where the mean optical depth along the camera's leg
is over 0.05, the arm's and the reference's; `moved`, the share of pixels
on one side of 0.05 in the arm and on the other in the reference; and
`depth_sum`, the arm's optical depth over the reference's, each pixel's
capped at 1; `depth_thin`, the same sum with no cap over the pixels where
the reference's depth is at most 0.5 (`thin_share` of the picture): a cap on
a mean of noisy frames is under the mean's own, and where the reference is
thin no cap and no closed ray is in it; `opacity`, the picture's mean of one
less the share of a ray
that comes through the cloud on the camera's leg (the mean over the frames
of exp(-depth): a long step keeps the mean depth and lets more through a
cloud thinner than itself), the arm's and the reference's, `opacity_rms`
their difference over the pixels, and `opacity_off` the shares of pixels
where the arm's is under and over the reference's by more than 0.02.

--save DIR keeps every arm's means (npz); --png DIR writes, for each arm,
reference | arm | their difference times DIFF_GAIN.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tier_profile as tp                                      # noqa: E402

THIN = 0.05
DIFF_GAIN = 8.0
LUM = np.array([0.2126, 0.7152, 0.0722])


def parse_arm(text):
    """'name' or 'name:key=value,key=value'."""
    name, _, rest = text.partition(":")
    settings = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        settings[key] = float(value)
    return name, settings


def classes(depth):
    """step_tiers.py's classes of pixel, by the cloud's optical depth along
    the camera's leg."""
    seen = depth > THIN
    clear = np.pad(~seen, 1, constant_values=False)
    near_clear = np.zeros_like(seen)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_clear |= clear[1 + dy:1 + dy + seen.shape[0],
                                1 + dx:1 + dx + seen.shape[1]]
    return {"cloud": depth > 1.0, "thin": seen & (depth <= 1.0),
            "edge": seen & near_clear, "all": np.ones(depth.shape, bool)}


def by_class(a, b, masks):
    """a's luminance against b's (the reference), by class."""
    out = {}
    for kind, mask in masks.items():
        if not mask.any():
            continue
        rel = np.abs(a[mask] / np.maximum(b[mask], 1e-30) - 1)
        out[kind] = {"over_2pc": float(np.mean(rel > 0.02)),
                     "over_5pc": float(np.mean(rel > 0.05)),
                     "p99": float(np.quantile(rel, 0.99)),
                     "sum": float(a[mask].sum() / b[mask].sum()),
                     "pixels": int(mask.sum())}
    return out


def exposure_for(relative):
    """image.auto_exposure, of relative radiance."""
    from cloudyview import image
    y = np.sort((relative @ LUM).ravel())
    highlight = float(y[int(image.AUTO_HIGHLIGHT_RANK * y.size):].mean())
    lo, hi = image.AUTO_LIMITS
    full = image.AUTO_HIGHLIGHT_FRACTION * image.DEFAULT_WHITE_POINT / highlight
    if full >= hi:
        return hi
    return max(lo, hi * (full / hi) ** image.AUTO_RESPONSE)


def levels(radiance, sun, exposure):
    """Linear radiance as the app shows it, in 8-bit levels (not rounded)."""
    from cloudyview import image
    return 255.0 * image.tone_map(radiance * (np.pi / sun), exposure)


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def where_cloud_is(a, b, through_a, through_b):
    """The arm's mean optical depth `a` against the reference's `b`, and the
    share of a ray that comes through the cloud on the camera's leg, the
    arm's and the reference's (each the mean over the frames of exp(-depth),
    which is what a frame shows of what lies behind)."""
    seen_a, seen_b = a > THIN, b > THIN
    off = (1.0 - through_a) - (1.0 - through_b)
    thin = b <= 0.5
    return {"cover": [float(seen_a.mean()), float(seen_b.mean())],
            "moved": float(np.mean(seen_a != seen_b)),
            "depth_sum": float(np.minimum(a, 1.0).sum()
                               / max(np.minimum(b, 1.0).sum(), 1e-30)),
            "depth_thin": float(a[thin].sum() / max(b[thin].sum(), 1e-30)),
            "thin_share": float(thin.mean()),
            "opacity": [float(1.0 - through_a.mean()),
                        float(1.0 - through_b.mean())],
            "opacity_rms": float(np.sqrt(np.mean(off ** 2))),
            "opacity_off": [float(np.mean(off < -0.02)),
                            float(np.mean(off > 0.02))]}


def render_arm(m, view, kw, seeds, held):
    """The arm's frames' means: all the seeds, the two halves, two sets of
    `held` frames, and two single frames; the mean depth; and the mean of
    exp(-depth), the share that comes through the cloud."""
    acc = {k: 0.0 for k in ("all", "half_a", "half_b", "held_a", "held_b")}
    depth = 0.0
    through = 0.0
    one = []
    for s in range(seeds):
        r = m.render(view, seed=s, **kw)
        x = r.radiance.astype(np.float64)
        acc["all"] = acc["all"] + x / seeds
        half = "half_a" if s < seeds // 2 else "half_b"
        acc[half] = acc[half] + x / (seeds // 2)
        if s < held:
            acc["held_a"] = acc["held_a"] + x / held
        elif s < 2 * held:
            acc["held_b"] = acc["held_b"] + x / held
        if s < 2:
            one.append(x)
        depth = depth + r.depth.astype(np.float64) / seeds
        through = through + np.exp(-r.depth.astype(np.float64)) / seeds
    acc["one_a"], acc["one_b"] = one
    acc["depth"] = depth
    acc["through"] = through
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demos", type=Path, required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--lights", type=Path, required=True)
    ap.add_argument("--photons", type=int, default=10_000_000)
    ap.add_argument("--lanes", type=int, default=None,
                    help="the bake's lanes, where a lighting is made here")
    ap.add_argument("--tiers", default="minimal,low")
    ap.add_argument("--views", default="opening,under,down30")
    ap.add_argument("--view", action="append", default=[],
                    help="one more view, NAME:x,y,z,azimuth,elevation "
                         "(metres and degrees); name it in --views")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--scale", type=float, default=None,
                    help="every tier at this render scale, not its own")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--ref", default=None, help="the reference: an arm's name")
    ap.add_argument("--against", default=None,
                    help="the reference: DIR:ARM, an arm --save kept")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--variant", default="",
                    help="tier_profile.py's VARIANTS, for every arm")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--shader-dir", type=Path, default=None,
                    help="tier_profile.py's: another commit's shaders")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--png", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if (args.ref is None) == (args.against is None):
        raise SystemExit("give --ref or --against, one of them")
    args.tiers = sorted(args.tiers.split(","), key=tp.TIER_ORDER.index)
    args.views = args.views.split(",")
    args.size = tuple(int(v) for v in args.size.lower().split("x"))
    args.variant = [v for v in args.variant.split(",") if v]
    arms = [parse_arm(a) for a in args.arm]
    if args.ref is not None and args.ref not in dict(arms):
        raise SystemExit(f"--ref {args.ref} is not an arm")
    tp.ADAPTER.update(tp.adapter_info())
    if args.adapter and args.adapter.lower() not in tp.ADAPTER["device"].lower():
        raise SystemExit(f"the adapter is {tp.ADAPTER['device']}, not "
                         f"{args.adapter}")
    print(f"# adapter: {tp.ADAPTER}", flush=True)
    tp.shaders_from(args.shader_dir)
    import soar_bench
    from cloudyview import scene
    from cloudyview.soar.lightmarch import LightMarcher
    from cloudyview.soar.uniforms import ViewState
    presets = soar_bench.flight_presets()
    spec = tp.views_of(args)
    if args.variant:
        tp.patch_shader(args.variant)
    field, baker, light, liquid, ice, voxels, _ = tp.witness_setup(args, spec)
    sun_e = np.asarray(light.sun_irradiance, np.float64)
    sun = spec["sun"]
    W, H = args.size
    marcher = {}

    def marcher_at(divisor):
        if divisor not in marcher:
            marcher.clear()                 # one grid on the card at a time
            marcher[divisor] = LightMarcher(baker, light, liquid=liquid,
                                            ice=ice, tau_divisor=divisor)
        return marcher[divisor]

    for tier in args.tiers:
        w = presets[tier]["witness"]
        held = int(presets[tier]["parkedFrames"])
        seeds = max(args.seeds, 2 * held)
        seeds += seeds % 2
        scale = w["renderScale"] if args.scale is None else args.scale
        size = (max(1, round(W * scale)), max(1, round(H * scale)))
        plans = []
        for name, settings in arms:
            s = dict(settings)
            step = s.pop("step", w["stepVoxels"])
            on = s.pop("on", step * w["onStepVoxels"] / w["stepVoxels"]
                       if "step" in settings else w["onStepVoxels"])
            divisor = int(s.pop("divisor", tp.grid_divisor(w["grid"], voxels)))
            rays = int(s.pop("rays", 1))
            kw = dict(sub=rays, step_voxels=step, on_step_voxels=on,
                      near_voxels=w["nearVoxels"],
                      wind_speed=scene.DEFAULT_WIND_SPEED,
                      **{"lod_degrees": w["lodDegrees"],
                         "close_at": w["closeAt"], "air_dtau": w["airDtau"],
                         "air_dz": w["airDz"], **s})
            plans.append((name, divisor, kw))
        # Arms on the same grid together, so each grid is filled once.
        plans.sort(key=lambda p: p[1])
        for vname in args.views:
            v = spec["views"][vname]
            view = ViewState(camera_position=v["position"],
                             azimuth=v["azimuth"], elevation=v["elevation"],
                             fov=args.fov, output_size=size, render_size=size,
                             sun_azimuth=sun["azimuth"],
                             sun_elevation=sun["elevation"])
            got = {}
            for name, divisor, kw in plans:
                got[name] = render_arm(marcher_at(divisor), view, kw, seeds,
                                       held)
                if args.save is not None:
                    args.save.mkdir(parents=True, exist_ok=True)
                    np.savez(args.save / f"{args.demo}_{tier}_{vname}_{name}.npz",
                             **{k: np.asarray(x, np.float32)
                                for k, x in got[name].items()})
            if args.against is not None:
                where, _, ref_name = args.against.partition(":")
                with np.load(Path(where) /
                             f"{args.demo}_{tier}_{vname}_{ref_name}.npz") as z:
                    ref = {k: z[k].astype(np.float64) for k in z.files}
                if ref["all"].shape != got[plans[0][0]]["all"].shape:
                    raise SystemExit(f"{args.against} is another size")
            else:
                ref, ref_name = got[args.ref], args.ref
            exposure = exposure_for(ref["all"] * (np.pi / sun_e))

            def shown(x):
                return levels(x, sun_e, exposure)

            masks = classes(ref["depth"])
            ref_lum = ref["all"] @ LUM
            floor = rms(shown(ref["half_a"]), shown(ref["half_b"])) / np.sqrt(2)
            ref_noise = by_class(ref["half_a"] @ LUM, ref["half_b"] @ LUM, masks)
            for name, divisor, kw in plans:
                a = got[name]
                diff = np.abs(shown(a["all"]) - shown(ref["all"]))
                shared = np.mean(
                    (shown(a["half_a"]) - shown(ref["half_a"]))
                    * (shown(a["half_b"]) - shown(ref["half_b"])))
                row = dict(
                    demo=args.demo, tier=tier, view=vname, arm=name,
                    ref=ref_name if args.against is None else args.against,
                    size=list(size), seeds=seeds, held=held, divisor=divisor,
                    settings={k: x for k, x in kw.items()
                              if k not in ("wind_speed",)},
                    variant=args.variant, exposure=exposure,
                    rms=float(np.sqrt(np.mean(diff ** 2))),
                    p999=float(np.quantile(diff, 0.999)),
                    max=float(diff.max()), floor=float(floor),
                    bias=float(np.sqrt(max(shared, 0.0))),
                    where=where_cloud_is(a["depth"], ref["depth"],
                                         a["through"], ref["through"]),
                    grain=rms(shown(a["held_a"]), shown(a["held_b"])),
                    frame=rms(shown(a["one_a"]), shown(a["one_b"])),
                    classes=by_class(a["all"] @ LUM, ref_lum, masks),
                    ref_noise=ref_noise,
                    adapter=tp.ADAPTER["device"])
                print(json.dumps(row), flush=True)
                if args.out is not None:
                    with open(args.out, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
                if args.png is not None and (args.against is not None
                                             or name != args.ref):
                    from PIL import Image
                    args.png.mkdir(parents=True, exist_ok=True)
                    panels = [shown(ref["all"]), shown(a["all"]),
                              np.minimum(DIFF_GAIN * diff, 255.0)]
                    Image.fromarray(np.rint(np.concatenate(panels, axis=1))
                                    .astype(np.uint8)).save(
                        args.png / f"{args.demo}_{tier}_{vname}_{name}.png")


if __name__ == "__main__":
    main()
