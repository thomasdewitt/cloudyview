"""What each soar quality tier sets, for a render made from Python.

The browser's table is QUALITY_PRESETS in web/soar/constants.js; tests pin
the two together.
"""

# The capture recipe of each tier: what `glimpse --quality` and a `soar` video
# render with, which is what the browser reaches when the camera is parked.
#   march         how the march draws the still (soar/lightmarch.py
#                 LightMarcher.render): rays, the rays a pixel
#                 is the mean of (a square number: the pixel is cut into as
#                 many cells); the step through cloud in voxels, and that of
#                 the ray on from the sea; how far toward the sun it marches
#                 before reading the grid of the depth toward it; the share
#                 of light under which a ray in cloud is closed; and that
#                 grid's rule (grid_divisor). All but the rays are the
#                 browser's `witness` block of the tier, whose distance step
#                 (lodDegrees) no still has
#   accumulate    over the night city, the pictures of one ray a pixel that
#                 the still is the mean of (the browser's parkedFrames), in
#                 place of march's rays
#   city_roof_density   the night city's roof clutter: a factor on the
#                 probability of each clutter slot on a roof (tanks,
#                 condensers, vents, pipe runs, packaged units; never the
#                 stair or the skylights). 1 is the density the roofs were
#                 tuned at; the higher tiers can afford more.
QUALITY_PRESETS = {
    "max":     {"accumulate": 32, "city_roof_density": 1.4,
                "march": {"rays": 36, "step_voxels": 0.5, "on_step_voxels": 0.5,
                          "near_voxels": 0.0, "close_at": 3e-3, "grid": "fit"}},
    "high":    {"accumulate": 32, "city_roof_density": 1.4,
                "march": {"rays": 16, "step_voxels": 1.0, "on_step_voxels": 4.0,
                          "near_voxels": 0.0, "close_at": 3e-3, "grid": "fit"}},
    "medium":  {"accumulate": 24, "city_roof_density": 1.2,
                "march": {"rays": 16, "step_voxels": 1.0, "on_step_voxels": 4.0,
                          "near_voxels": 0.0, "close_at": 3e-3, "grid": "half"}},
    "low":     {"accumulate": 16, "city_roof_density": 0.7,
                "march": {"rays": 9, "step_voxels": 1.0, "on_step_voxels": 4.0,
                          "near_voxels": 0.0, "close_at": 3e-3, "grid": "half"}},
    "minimal": {"accumulate": 8, "city_roof_density": 0.5,
                "march": {"rays": 4, "step_voxels": 1.0, "on_step_voxels": 4.0,
                          "near_voxels": 0.0, "close_at": 3e-3, "grid": "small"}},
}

# The grid of the optical depth toward the sun: the most it may take at full
# resolution (one half-precision number a voxel) under the rule "fit", and at
# half under "small" (web/soar/constants.js witnessGridDivisor).
FULL_GRID_MAX_BYTES = 2 ** 30
SMALL_GRID_MAX_BYTES = 2 ** 28


def grid_divisor(rule: str, voxels: int) -> int:
    """Voxels a side of that grid's texels, for a field of `voxels`."""
    full = 2 * int(voxels)
    if rule == "fit":
        return 1 if full <= FULL_GRID_MAX_BYTES else 2
    if rule not in ("half", "small"):
        raise ValueError(f"no such rule for the grid toward the sun: {rule!r}")
    if rule == "half" or full / 8 <= SMALL_GRID_MAX_BYTES:
        return 2
    return 4


# The densities the shader's far-field mean roof was measured over
# (cc_rooftopworks_mech_rho in shader/city/components/rooftopworks.wgsl).
# A density outside them would draw near roofs the far mean does not stand
# for, so pack_uniforms refuses it.
CITY_ROOF_DENSITY_RANGE = (0.5, 1.4)
