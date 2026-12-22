"""What a file does not say of its grid is asked of whoever opened it: the units
of a coordinate that has none, and the spacing of one that only counts levels.
The files are made here, small and nothing like a model's."""

import numpy as np
import pytest
from netCDF4 import Dataset

from tests.ui.soar import LOAD_S

NX, NY, NZ = 24, 20, 16


def write(path, coords):
    """A blob of cloud on (z, y, x) with these coordinates: {name: (values,
    units or None)}. Liquid alone, by a name (qc) that says so."""
    with Dataset(path, "w") as ds:
        for name, n in (("z", NZ), ("y", NY), ("x", NX)):
            ds.createDimension(name, n)
        for name, (values, units) in coords.items():
            v = ds.createVariable(name, "f8", (name,))
            v[:] = values
            if units is not None:
                v.units = units
        qc = ds.createVariable("qc", "f4", ("z", "y", "x"))
        qc.units = "g/kg"
        z, y, x = np.ogrid[:NZ, :NY, :NX]
        r2 = ((z - 8) / 4) ** 2 + ((y - 10) / 5) ** 2 + ((x - 12) / 6) ** 2
        qc[:] = np.where(r2 < 1, 0.4, 0.0)
        # The whole column holds a little, so that no level is trimmed.
        qc[:, 10, 12] = 0.4
    return path


def asked(tab, panel):
    """The next question, or none where the flight began."""
    tab.until("window.soar?.ui?.panel || (window.soar?.scene && !window.soar.paused)",
              f"the {panel} question", LOAD_S)
    assert tab.panel == panel
    return tab


def opened(tab, path):
    tab.visit("research")
    tab.page.wait_for_selector("#capability.good, #capability.warn")
    tab.page.locator("#file-input").set_input_files(path)
    asked(tab, "variable").button("No ice").click()
    return tab


def command(tab):
    tab.open("capture", "capture").button("Render in terminal").click()
    tab.until("soar.ui.panel === 'terminal'", "the command", 60)
    return tab.words()


def test_units_are_asked_and_level_numbers_lead_to_the_spacing(tab, tmp_path):
    opened(tab, write(tmp_path / "bare.nc", {
        "x": (np.arange(NX) * 0.1, None), "y": (np.arange(NY) * 0.1, None),
        "z": (np.arange(1.0, NZ + 1), None)}))
    asked(tab, "coordUnits")
    words = tab.words()
    assert "No units on x: 24 values, 0 to 2.3." in words
    assert "No units on z: 16 values, 1 to 16." in words
    choice = tab.page.locator("#menu .segmented")
    choice.nth(0).get_by_text("km", exact=True).click()          # and so y
    tab.button("Load with these units").click()
    assert "Choose the units of z." in tab.words()
    choice.nth(2).get_by_text("These are level numbers").click()
    tab.button("Load with these units").click()

    asked(tab, "gridSpacing")
    assert "No z coordinates found. Assume constant dz?" in tab.words()
    tab.page.locator("#menu input[type=number]").fill("40")
    tab.button("Load with this spacing").click()
    assert "Choose which end the first level is." in tab.words()
    tab.pick("Bottom")
    tab.button("Load with this spacing").click()
    tab.loaded()
    lo, hi = tab.js("[[...soar.scene.bmin], [...soar.scene.bmax]]")
    assert np.allclose(lo, [-50, -50, 0]) and np.allclose(hi, [2350, 1950, 640])
    assert tab.js("soar.beholdProblem()") is None
    assert "--dz 40 --z-first bottom --coord-units x=km,y=km" in command(tab) \
        or "--coord-units x=km,y=km --dz 40 --z-first bottom" in command(tab)


def test_a_file_without_heights_asks_for_dz(tab, tmp_path):
    """Thomas's sentence, word for word."""
    opened(tab, write(tmp_path / "flat.nc", {
        "x": (np.arange(NX) * 100.0, "m"), "y": (np.arange(NY) * 100.0, "m")}))
    asked(tab, "gridSpacing")
    assert tab.page.locator("#menu .menu-title").inner_text() == (
        "No z coordinates found. Assume constant dz?")
    tab.button("Back").click()
    tab.until("document.getElementById('viewer').hidden", "the start page")


@pytest.mark.parametrize("units", ["m", "meters"])
def test_a_file_that_says_its_units_is_asked_nothing(tab, tmp_path, units):
    opened(tab, write(tmp_path / "said.nc", {
        "x": (np.arange(NX) * 100.0, units), "y": (np.arange(NY) * 100.0, units),
        "z": (np.arange(NZ) * 40.0 + 20.0, units)}))
    tab.loaded()
    assert tab.js("[...soar.scene.bmax]")[2] == 640
