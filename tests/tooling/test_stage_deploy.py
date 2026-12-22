"""tools/stage_deploy.py stages the app as it stands: it reads and rewrites
every module, so a source it cannot follow stops a deploy, and nothing else
in the suite would say so. The demos are left out (an empty set here)."""

import json
import shutil
import sys

import pytest

from tests.conftest import REPO

sys.path.insert(0, str(REPO / "tools"))
import stage_deploy  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="needs node")


def test_the_app_stages(tmp_path, monkeypatch):
    src = tmp_path / "soar"
    shutil.copytree(REPO / "web" / "soar", src, symlinks=False,
                    ignore=shutil.ignore_patterns("demos"))
    (src / "demos").mkdir()
    (src / "demos" / "index.json").write_text("[]")
    monkeypatch.setattr(stage_deploy, "SOAR_SRC", src)
    staged = stage_deploy.stage(tmp_path / "dist", clean=False)["app_out"]
    manifest = json.loads((staged / "shader" / "manifest.json").read_text())
    root = staged / "shader" / manifest["root"]
    for files in manifest["programs"].values():
        for name in files:
            assert (root / name).is_file(), name
