"""More app trees for trials.sh, beside those of 2026-12-22-lighter-flight/arms.py
(run that first, both at 6893097, whose text they replace): cheaper forms of Glimpse, each a text change to the shaders.

knobs   the app as it is, able to be given distance steps and air cells that it has
        no recorded saving for (the figures put in are for trials only)
noair   no air at all: what any stand-in for the haze can save at most
reads4  knobs, with a long step reading the cloud at up to 4 points, not 2
reads8  the same at up to 8
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = REPO / "temp/lighter-flight/arms"
RAY = "shader/lightmarch/ray.wgsl"
PARAMS = "shader/lightmarch/params.wgsl"
READS = "const LM_LONG_READS: f32 = %d.0;"


def once(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


def tree(name, subs):
    out = ARMS / name
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ARMS / "base", out, symlinks=True)
    c = out / "soar/constants.js"
    c.unlink()
    text = (REPO / "web/soar/constants.js").read_text()
    text = once(text, "1.2: 6.8, 1.8: 8.1 }", "1.2: 6.8, 1.8: 8.1, 2.4: 9, 4: 11 }")
    c.write_text(once(text, "0.2: 1.4, 0.5: 1.5 }", "0.2: 1.4, 0.5: 1.5, 1: 1.6 }"))
    for f, old, new in subs:
        p = out / "soar" / f
        p.write_text(once(p.read_text(), old, new))


TREES = {
    "knobs": [],
    "noair": [(RAY, "let air = lm.air_on != 0u;", "let air = false;")],
    "reads4": [(PARAMS, READS % 2, READS % 4)],
    "reads8": [(PARAMS, READS % 2, READS % 8)],
}
if __name__ == "__main__":
    for name, subs in TREES.items():
        tree(name, subs)
    print(*TREES)
