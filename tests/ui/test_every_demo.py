"""Every demo of the set opens in both modes, flies, has its menu and shows its
ice where it has any, and the page throws and logs nothing on the way."""

import pytest

from tests.ui.conftest import ice_is_read
from tests.ui.soar import ROWS, WORK_S


@pytest.mark.parametrize("mode", ["basic", "research"])
def test_it_opens_and_flies(tab, demos, each_demo, mode):
    tab.fly(each_demo, mode)
    frame, start = tab.js("soar.frameIndex"), tab.at
    tab.hold("w", 0.5)
    tab.until(f"soar.frameIndex > {frame}", "another frame")
    assert tab.at != start

    meta = demos.meta[each_demo]
    assert tab.menu().rows() == ROWS[mode]
    assert "This panel failed to build" not in tab.words()
    if mode == "research":
        assert tab.row("ice").is_enabled() == ice_is_read(meta)
        assert "Current: Glimpse, " in tab.row("sun").inner_text()
        greyed = tab.lighting_screen().lighting_model("witness").is_disabled()
        assert greyed == bool(meta.get("ice") and not ice_is_read(meta))
        assert (tab.js("soar.beholdProblem()") is None) == (not greyed)
        tab.menu()
    if mode == "basic":
        # The page picks: witness where the case is lit and this machine holds
        # the rate with it, which it has then tried.
        tab.until("""soar.tierMeasured[soar.renderer.rendererKind]
                     && soar.renderer.rendererKind === soar.rendererPicked""",
                  "the page's choice to have settled", WORK_S)
        assert tab.drawn_by == ("witness" if meta.get("lights") and
                                tab.js("soar.witnessHoldsRate") else "glimpse")
        tab.resume()
    else:
        assert tab.resume().drawn_by == "glimpse"

    if mode == "research" and ice_is_read(meta):
        tab.ice_on()
        tab.settled()
        frame = tab.js("soar.frameIndex")
        tab.hold("w", 0.5)
        tab.until(f"soar.frameIndex > {frame}", "a frame of the ice")
        assert tab.js("soar.iceModeOn")
