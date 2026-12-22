"""No shader function samples the grid of the depth toward the sun
(light_tau) at a place worked out from the size it asks of the same texture.

On 2026-12-22 that hung an RTX 5080 (driver 620.73.04; Xid 109 and 31): a
compute pass that read `textureDimensions(light_tau)` and then sampled
light_tau with it stopped the card after about a second of being repeated, 4
times of 4. The size without the sample held, and so did the sample without
the size. Why is not known; the trials are in
benchmarking/2026-12-21-overnight/quick-light.md. A normalised coordinate
needs no size, and where a size is needed the host knows it and hands it over
in the pass's parameters.

Other textures are asked for their size and sampled in one function too (the
field, the ice share, the sky's tables). They have drawn for hours and are not
held to this.

Needs no GPU: it reads the source.
"""

import re

from tests.conftest import REPO

SHADER = REPO / "cloudyview" / "soar" / "shader"
SIZE = re.compile(r"\btextureDimensions\(\s*light_tau\b")
SAMPLE = re.compile(r"\btextureSample\w*\(\s*light_tau\b")
FN = re.compile(r"\bfn\s+(\w+)\s*\(")

# The old march's shadow on the sea, which needs the height of a texel. It
# has drawn since 2026-08 without a fault and was not tried in a loop.
KNOWN = {"ocean_sun_tau_cached"}


def functions(source):
    """{name: body} of every function, comments taken out."""
    src = re.sub(r"//[^\n]*", "", source)
    found = {}
    for m in FN.finditer(src):
        start = src.index("{", m.end())
        i, depth = start + 1, 1
        while depth:
            depth += {"{": 1, "}": -1}.get(src[i], 0)
            i += 1
        found[m.group(1)] = src[start:i]
    return found


def size_then_sample(fns):
    """The functions that ask light_tau for its size and sample it, by
    themselves or through a function they call."""
    calls = {name: {c for c in re.findall(r"\b(\w+)\s*\(", body) if c in fns}
             for name, body in fns.items()}
    samples = {name for name, body in fns.items() if SAMPLE.search(body)}
    while True:
        more = {n for n, called in calls.items() if called & samples} - samples
        if not more:
            break
        samples |= more
    return {n for n in samples if SIZE.search(fns[n])}


def test_the_grids_size_comes_from_the_host():
    fns = {}
    for path in sorted(SHADER.rglob("*.wgsl")):
        fns.update(functions(path.read_text()))
    assert any(SAMPLE.search(body) for body in fns.values())
    assert size_then_sample(fns) == KNOWN


def test_the_shape_is_found():
    bad = """
    fn read(p: vec3<f32>) -> f32 {   // textureDimensions(light_tau)
        return textureSampleLevel(light_tau, s, p, 0.0).r;
    }
    fn direct(p: vec3<f32>) -> f32 {
        let n = vec3<f32>(textureDimensions(light_tau, 0));
        return textureSampleLevel(light_tau, s, p / n, 0.0).r;
    }
    fn by_a_call(p: vec3<f32>) -> f32 {
        return read(p / f32(textureDimensions(light_tau, 0).x));
    }
    fn loads() -> f32 {
        let n = vec3<i32>(textureDimensions(light_tau, 0));
        return textureLoad(light_tau, n - 1, 0).r;
    }
    """
    assert size_then_sample(functions(bad)) == {"direct", "by_a_call"}
