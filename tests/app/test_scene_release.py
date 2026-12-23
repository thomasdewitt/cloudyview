"""When a scene's textures go (web/soar/scene.js Scene.release), under node.

Light is made, and the grids behind it filled, while frames are drawn. A field
opened over another used to free the first one's textures under a job that was
about to be sent, which stopped the page. So whatever reads a scene is said to
(readBy), and the textures go when the last of it has ended.
"""

import shutil

import pytest

from tests.app.test_witness_js import WEB, run_node

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

SCENE = f'''
const {{ Scene }} = await import("{(WEB / "scene.js").as_uri()}");
const log = [];
const gone = (name) => ({{ destroy() {{ log.push(name); }} }});
const scene = new Scene(null, {{ store: gone("cloud"), sharesTexture: gone("ice"),
                                 nest: {{ texture: gone("nest") }} }});
const turn = () => new Promise((go) => setTimeout(go, 0));
const work = () => {{ let end; const p = new Promise((yes, no) => {{ end = {{ yes, no }}; }});
                      return Object.assign(p, end); }};
'''


def test_nothing_goes_while_it_is_read():
    """Not even for work begun while the first was waited for, or that fails."""
    got = run_node(SCENE + '''
        const first = work(), second = work();
        const same = scene.readBy(first) === first;
        const released = scene.release().then(() => log.push("released"));
        await turn();
        scene.readBy(second);
        log.push("one ends"); first.yes(); await turn();
        log.push("the other fails"); second.no(new Error("stopped")); await turn();
        await released;
        console.log(JSON.stringify({ log, same }));
        ''', None)
    assert got["same"]
    assert got["log"] == ["one ends", "the other fails", "cloud", "ice", "nest", "released"]


def test_with_nothing_reading_it_goes_at_once():
    got = run_node(SCENE + '''
        const ended = work();
        scene.readBy(ended); ended.yes(); await turn();
        scene.release();
        console.log(JSON.stringify(log));
        ''', None)
    assert got == ["cloud", "ice", "nest"]
