"""No bind group layout sets a buffer's offset as a pass is run.

Glimpse's quick light did, and in Chrome a job of it now and then never came
back from an RTX 5080: 6 of 6 runs hung within a few lights, and with a bind
group a pass at a fixed offset none of 162 lights did
(benchmarking/2026-12-21-overnight/quick-light.md). Why is not known.
"""

import re

from tests.conftest import REPO

ASKED = re.compile(r"hasDynamicOffset\s*:|has_dynamic_offset[\"']?\s*[:=]")


def test_no_bind_group_layout_has_a_dynamic_offset():
    sources = [*(REPO / "web" / "soar").rglob("*.js"),
               *(REPO / "cloudyview").rglob("*.py")]
    assert len(sources) > 50
    asking = [str(p.relative_to(REPO)) for p in sources
              if ASKED.search(p.read_text())]
    assert asking == []
