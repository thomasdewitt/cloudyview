"""The phase package a page holds, made in Python: what web/soar/pathtracer.js
joinPhase makes of the droplets' tables, one kind of ice crystal's and the rain's
(tests/app/test_pathtracer_js.py holds the two to be the same), for the tests
that hand a page its package."""

import numpy as np

from cloudyview import scattering
from cloudyview.soar import pathtracer as pt


def phase_package(habit=scattering.DEFAULT_HABIT,
                  roughness=scattering.DEFAULT_ROUGHNESS) -> tuple:
    """(data, meta) of the droplets, the ice of `habit` and `roughness`, and the
    rain."""
    meta = {"peak_share": scattering.PEAK_SHARE,
            "sun_half_angle_deg": pt.SUN_HALF_ANGLE_DEG, "tables": [],
            "ice": {"habit": habit, "roughness": roughness}}
    parts, rows = [], 0
    for what, function in (("liquid", scattering.liquid()),
                           ("ice", scattering.ice(habit, roughness)),
                           ("rain", scattering.rain())):
        data, part = pt.phase_part(function, scattering.PEAK_SHARE)
        for table in part["tables"]:
            name = table["name"]
            meta["tables"].append({
                **table, "row": rows + table["row"],
                "name": what if name == "whole" else f"{what}_{name}"})
        meta[f"{what}_coalbedo"] = part["coalbedo"]
        meta[f"{what}_asymmetry"] = part["asymmetry"]
        parts.append(data)
        rows += part["rows"]
    return np.concatenate(parts), meta
