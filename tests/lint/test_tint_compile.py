"""Every shader soar ships must compile in a browser, not only under wgpu.

naga (wgpu's compiler, which every other test here goes through) accepts
some WGSL the spec does not: `a ^ b * c` once shipped that way, and no
browser could build the shader while the suite stayed green. This drives
tools/tint_check.mjs, which compiles every module with Chrome's own compiler
(Tint) through the DevTools protocol.

It needs a Chrome with --remote-debugging-port (CLOUDYVIEW_CDP_PORT, default
9333) and a hardware WebGPU adapter; tools/tint_check.mjs gives the command.
Without one it does not run, and the run says so (tests/chrome.py).
"""

from tests import chrome


def test_every_specialization_compiles_under_tint():
    """The tool serves this checkout's web/ itself, on a fresh port."""
    chrome.needed()
    proc = chrome.run_tool("tint_check.mjs", timeout=600)
    assert " 0 failed" in proc.stdout
