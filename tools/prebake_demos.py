"""Bake the shippable demo set: a GPU-ready volume and a still per demo.

Two products per demo, both written to web/soar/demos/<id>/:

  volume.bin.gz + map.bin + meta.json
      What the viewer uploads: the (nx, ny, nz) field with no border of
      any kind, one texel per cell, gzipped — the texture is r16float
      either way, so the bytes on the wire are exactly the bytes that reach
      the GPU, and deflate is HDF5/browser builtin territory rather than a
      bespoke codec.

  ice.bin.gz
      The ice-detection mode's per-voxel ice extinction fraction, quantized
      to uint8 and voxel-aligned with volume.bin.gz. Fetched only when
      somebody presses I, which is why it is a second file rather than a
      second channel. Absent for a demo whose source carries no ice.

  still.webp
      One converged ground-level frame for the landing page, rendered with
      glimpse — which is the same shader the browser runs, so the preview
      is the thing itself rather than an impression of it.

And one still that is not a demo's: cyberpunk mode's landing backdrop,
web/soar/demos/cyberpunk/still.webp, the view a cyberpunk flight opens on
(see CYBERPUNK below). It is rendered last, from a demo's bake, so a run
that re-bakes that demo pictures the new one.

    uv run python tools/prebake_demos.py            # everything
    uv run python tools/prebake_demos.py --only cyberpunk   # just the backdrop
    uv run python tools/prebake_demos.py --only rce --skip-volume
    uv run python tools/prebake_demos.py --ice-only     # just ice.bin.gz
    uv run python tools/prebake_demos.py --index-only   # regroup, no baking
"""

import argparse
import gzip
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cloudyview as cv
from cloudyview import ice_share, levels, optical_depth
from cloudyview.field import CloudField
from cloudyview.coarsen import (axis_mean, band_of_peaks, block_mean,
                                extinction_peaks, grow_band,
                                occupied_band)
from cloudyview.peek import peek
from cloudyview.soar.uniforms import (DEFAULT_CONTRAST, DEFAULT_EXPOSURE,
                                      DEFAULT_HAZE_HEIGHT_DEPENDENT,
                                      DEFAULT_LOD_STRENGTH,
                                      DEFAULT_TONE_MAP_GAMMA,
                                      DEFAULT_TONE_MAP_WHITE_POINT)
from cloudyview.soar import demovolume, fieldbricks
from cloudyview.soar.tiers import QUALITY_PRESETS
from cloudyview.soar.uniforms import camera_world_origin
from cloudyview.glimpse import NestedLevel, crop_empty_z, render_nested
from export_web_assets import _volume_aabb

# The tone map the app flies with, imported rather than restated: a still that
# is meant to be the frame you land on cannot hold a private copy of the look,
# or moving the app's default silently makes every preview a lie. A demo's
# `still` block therefore names ONLY what it wants to differ — in practice
# just exposure — and everything else follows the app.
#
# Haze is a function of the quality tier in the app, so the still takes the
# max tier's: a capture at a named tier is the pure preset and takes
# that tier's haze (web/soar/constants.js QUALITY_PRESETS; max's is a 70 km
# sea-level e-folding), and a flight at max or high opens at that same haze,
# so a still is rendered with max's little haze, not a hazier default.
# Restated because Python cannot import that ES module;
# tests/app/test_soar_meter_grid.py pins the two equal.
MAX_TIER_HAZE = -0.0380

LOOK_DEFAULTS = {
    "exposure": DEFAULT_EXPOSURE,
    "gamma": DEFAULT_TONE_MAP_GAMMA,
    "white_point": DEFAULT_TONE_MAP_WHITE_POINT,
    "contrast": DEFAULT_CONTRAST,
    "haze": MAX_TIER_HAZE,
    # Angular LOD, recorded like the rest: a still rendered at one strength
    # and a flight opened at another are the same camera marched two ways,
    # and the `look` block is the record of how the picture was made.
    "lod": DEFAULT_LOD_STRENGTH,
    # Same, for the haze profile. A demo whose framing was chosen under the
    # exponential atmosphere says so here rather than inheriting whatever the
    # app defaults to.
    "haze_height_dependent": DEFAULT_HAZE_HEIGHT_DEPENDENT,
}
_LOOK_ARG = {"exposure": "exposure", "gamma": "tone_map_gamma",
             "white_point": "tone_map_white_point", "contrast": "contrast",
             "haze": "haze", "lod": "lod",
             "haze_height_dependent": "haze_height_dependent"}

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "data" / "demos"
OUT = REPO / "web" / "soar" / "demos"

# The STEAM fields are read out of the repo that produces them rather than
# copied here: they are model output, turbulon-model owns them, and a copy
# under data/demos would be a second thing to keep in step with
# generate_demo_fields.py. A spec names its own source with `src`.
#
# Sibling layout, which is the convention on the machines this runs on
# (~/code-and-data/<repo>). If the path is wrong the netCDF open fails and
# says so — there is nothing here to fall back to.
STEAM_SRC = REPO.parent / "turbulon-model" / "demos" / "fields"

# The rail on the landing page is grouped, and the grouping lives here: each
# spec names a group, and every group is declared below whether or not it has
# anything in it yet. A group with no demos ships as "coming-soon", which the
# viewer renders as a placeholder rather than an empty row.
# Order here is the order on the page. STEAM leads: it is the model this work
# is for, and the LES cases are the comparison rather than the headline —
# which means the first thing on the landing page may be a "coming soon"
# strip, deliberately.
GROUPS = [
    # STEAM is the cascade/turbulon model. Its fields carry nested refinements
    # (r0/r1/r2 in one file), so a demo here will eventually need a per-level
    # payload — that hangs off the demo object as a `levels` list, alongside
    # `base`/`bytes`/`still`, and nothing in the index schema or in the
    # viewer's group rendering assumes a demo is a single volume.
    dict(id="steam", title="STEAM cascade simulations"),
    dict(id="hydrodynamics", title="Hydrodynamic large-eddy simulations"),
]

# Crops come from measuring where the cloud actually is. Levels are trimmed
# to the occupied range plus headroom; empty sky costs the same per voxel as
# a cumulus tower and renders to nothing.
#
# `still` is the framing AND the look of the preview, and it
# is also where the flight starts: the viewer reads the camera back out of
# meta.json and opens there, so clicking a case puts you exactly where the
# picture you clicked was taken from. Anything omitted falls back to the
# defaults in render_still.
#
# These blocks come from flying the app and copying the reproduction
# command out of the terminal-render panel, which is why the numbers have
# twelve decimal places — they are a camera someone stopped at, not a camera
# anybody typed. `sun` moved with them for the same reason: it is the light
# the view was chosen under, and the still and the flight have to agree about
# it or entering flight is a jump cut.
#
# The one sanctioned exception to that agreement is not here at all: the app
# raises a low sun before it opens flight, because a sun a few degrees above
# the horizon makes every ray march a long way through the haze and a sunset
# opens SLOW. That is
# one rule in constants.js rather than a key per demo — see
# MIN_START_SUN_ELEVATION — so a `sun` here is always simply the light the
# still was made under, and a future sunset case inherits the behaviour
# without anybody remembering to ask for it.
#
# Two optional keys, both prose, both shown only when the landing page's card
# is opened by a hover:
#
#   description   What this case IS, when the title and the regime line do not
#                 already say it. The LES cases have none: "the nocturnal
#                 stratocumulus deck off the California coast" tells a reader
#                 nothing that "SAM DYCOMS / Marine stratocumulus" and the
#                 still behind the page do not already. Write one when a case
#                 would otherwise be a mystery — a STEAM cascade with a
#                 particular set of parameters is the likely first customer.
#
#   warning       What will go wrong before it goes wrong. Reserved for a real
#                 cost to the person clicking; it is set in red on the card and
#                 spending that on "this one is quite pretty" would make the
#                 next one unreadable.
DEMOS = [
    # --- STEAM -------------------------------------------------------------
    # Read straight out of turbulon-model rather than copied into data/demos:
    # see STEAM_SRC. Both are periodic — they are cascade fields on their own
    # root domain, not crops out of a larger run, so the wrap is the field's
    # own and `periodic` stays at its default.
    #
    # z="auto" rather than a typed range: the browser and glimpse both trim
    # empty planes before rendering, so the domain box a camera is normalized
    # against IS the occupied band. See occupied_z_band.
    dict(
        # Named for the sky, not the ground: it stands on the sea.
        id="utah-convection",
        group="steam",
        title="STEAM high-based convection",
        field="Utah summer cumulus congestus",
        warning="Needs a highly capable GPU",
        # High-based summer convection, a desert sky, over the sea. The
        # source files keep their desert names.
        liquid=("demo_desert-convection.nc", "qc"),
        ice=("demo_desert-convection.nc", "qi"),
        src=STEAM_SRC,
        dims="xyz",
        crop=dict(y=(0, 2048), x=(0, 2048), z="auto"),
        scale=1e3,                       # kg/kg -> g/kg
        sun=dict(azimuth=65.0, elevation=45.5),
        still=dict(
            size=(1920, 963),
            position=(0.0776818342067, -0.27879259066, -0.998326359833),
            azimuth=44.28, elevation=25.76, fov=100.0,
            exposure="auto",
        ),
    ),
    # The same world as the case above — same seed, same outer scale, same
    # 51.2 km box — carried two cascade classes less far, so its cells are
    # 100 m rather than 25 m. That pairing is the point of shipping both:
    # it is one field at two resolutions rather than two fields.
    dict(
        id="utah-convection-coarse",
        group="steam",
        title="STEAM high-based convection (coarse)",
        field="Utah cumulus on a coarser grid",
        description="STEAM high-based convection (above) at coarser "
                    "resolution.",
        liquid=("demo_desert-convection-coarse.nc", "qc"),
        ice=("demo_desert-convection-coarse.nc", "qi"),
        src=STEAM_SRC,
        dims="xyz",
        crop=dict(y=(0, 512), x=(0, 512), z="auto"),
        scale=1e3,
        sun=dict(azimuth=0.0, elevation=45.5),
        # This one starts where the tutorial starts, and the still is that
        # view. It is the demo the landing page's "less
        # detailed" button loads and so the one a first flight lands in, and
        # the viewer's tutorialSpawn puts the camera on the water looking at
        # the horizon — the picture you clicked has to be the place you arrive,
        # tutorial or no tutorial, or entering flight is a jump cut.
        #
        # z is that spawn in this field's relative units: the spawn is 4 ×
        # OCEAN_FLOOR_MARGIN_M = 50 m of real altitude, and rel z is anchored
        # to the surface, so 2 × 50 / 14750 − 1 over this domain's 14750 m top.
        # Elevation 0 is the horizon, which is the other half of the spawn.
        still=dict(
            size=(1920, 963),
            position=(0.917919995217, -0.696861762887, -0.993220338983),
            azimuth=358.68, elevation=0.0, fov=100.0,
            exposure="auto",
        ),
    ),
    dict(
        id="congestus",
        group="steam",
        title="STEAM marine cumulus congestus",
        field="Maritime cumulus congestus",
        warning="Needs a highly capable GPU",
        liquid=("demo_marine-congestus.nc", "qc"),
        ice=("demo_marine-congestus.nc", "qi"),
        src=STEAM_SRC,
        dims="xyz",
        crop=dict(y=(0, 2048), x=(0, 2048), z="auto"),
        scale=1e3,
        sun=dict(azimuth=100.0, elevation=51.5),
        still=dict(
            size=(1920, 963),
            position=(0.516654156817, -0.285165086182, -0.993548387097),
            azimuth=249.48, elevation=45.92, fov=100.0,
            exposure="auto",
        ),
    ),
    # The marine case block-averaged 2x2x2, which is a DIFFERENT kind of pair
    # from utah-convection/-coarse: that one is two separate source files, two
    # cascades carried to different depths, so its coarse member has structure
    # of its own down to its own cell size. This one has no second source
    # file — turbulon-model wrote only the fine marine field — so the coarse
    # member is made here, by averaging the mixing ratios before any optics
    # happen (see `coarsen`). The two read the same on the landing page and
    # they are not the same experiment; that difference is worth knowing when
    # comparing them.
    dict(
        id="marine-congestus-coarse",
        group="steam",
        title="STEAM marine cumulus congestus (coarse)",
        field="Maritime congestus on a coarser grid",
        description="STEAM marine cumulus congestus (above) at coarser "
                    "resolution.",
        liquid=("demo_marine-congestus.nc", "qc"),
        ice=("demo_marine-congestus.nc", "qi"),
        src=STEAM_SRC,
        dims="xyz",
        crop=dict(y=(0, 2048), x=(0, 2048), z="auto"),
        # Mixing ratios are averaged over 2x2x2 source cells before the
        # extinction and the ice fraction are computed. Averaging the
        # CONDENSATE rather than the extinction is the physical order: sigma
        # is linear in each mixing ratio at fixed r_eff, so for the liquid and
        # ice parts separately the two agree — but the ice FRACTION is a ratio
        # of them and is not linear, and coarsening it after the divide would
        # give a mean of ratios where the field wants a ratio of means.
        coarsen=2,
        scale=1e3,
        # Framed apart from the fine case above, which keeps its midday
        # view: the two do not share a camera, so the comparison between
        # the resolutions lives in the description line rather than in the
        # pictures.
        #
        # This is a sunset: 4.5 degrees of sun elevation, against 51.5 above.
        sun=dict(azimuth=17.0, elevation=4.5),
        still=dict(
            # The flown window's aspect, reduced by the same factor on both axes
            # (2548x1464 = 4 x 637x366, this is 3 x 637x366) so the doubled
            # output lands at 3822x2196 rather than 5096x2928. Identical
            # framing — the projection reads the ratio — at the ~4K width the
            # rest of the set renders at.
            size=(1911, 1098),
            position=(0.143706839143, -0.506586793566, -0.993548387097),
            azimuth=344.40, elevation=22.64, fov=100.0,
            exposure="auto",
        ),
    ),
    dict(
        id="stratified",
        group="steam",
        title="STEAM stratified cirrus",
        field="Thin upper-atmosphere ice clouds",
        warning="Needs a highly capable GPU",
        liquid=("demo_stratified.nc", "qc"),
        ice=("demo_stratified.nc", "qi"),
        src=STEAM_SRC,
        dims="xyz",
        crop=dict(y=(0, 1024), x=(0, 1024), z="auto"),
        scale=1e3,
        sun=dict(azimuth=277.0, elevation=4.5),
        still=dict(
            size=(1920, 963),
            position=(-0.488904823109, 0.653836399367, -0.998325965182),
            azimuth=278.16, elevation=21.8, fov=100.0,
            exposure="auto",
        ),
    ),
    # --- hydrodynamic LES --------------------------------------------------
    dict(
        id="twpice",
        group="hydrodynamics",
        title="SAM TWP-ICE",
        field="Tropical deep convection",
        # No warning here despite being the largest of the LES set: it is
        # 432 MB of texture and flies fine in practice. The warning is on
        # the STEAM cases, which are the ones that actually hurt — 1.2 to
        # 4.2 GB.
        liquid=("TWPICE_LPT_3D_QC_0000003450.nc", "QC"),
        ice=("TWPICE_LPT_3D_QI_0000003450.nc", "QI"),
        dims="yxz",
        crop=dict(y=(0, 1024), x=(1024, 2048), z=(0, 206)),
        scale=1.0,                       # already g/kg
        sun=dict(azimuth=235.0, elevation=70.0),   # zenith ~20
        # The one case that does not tile. It is a 102 km crop out of a larger
        # run rather than a periodic box, and wrapping it repeats a squall
        # line that has no business repeating.
        periodic=False,
        still=dict(
            size=(1920, 963),
            position=(-0.169577212547, -0.394411429582, -0.875680961028),
            azimuth=50.16, elevation=23.0, fov=100.0,
            exposure="auto",
        ),
    ),
    dict(
        id="dycoms",
        group="hydrodynamics",
        title="SAM DYCOMS",
        field="Marine stratocumulus",
        liquid=("DYCOMS_RF01_640x640x640_dt0.25sec_320_0000043200_W_QN.nc", "QN"),
        ice=None,
        dims="zyx",
        crop=dict(y=(0, 640), x=(0, 640), z=(215, 355)),
        scale=1.0,                       # units attribute says g/kg
        sun=dict(azimuth=211.0, elevation=30.5),
        still=dict(
            size=(1920, 963),
            position=(0.0, 0.0, -0.971830985915),
            azimuth=231.84, elevation=11.84, fov=100.0,
            exposure="auto",
        ),
    ),
    # --- RCEMIP ------------------------------------------------------------
    # Three models on ONE protocol: the RCEMIP small-domain RCE case at
    # SST 300 K, run by CM1, SAM and DALES. They are named as a family and
    # sit together on the rail because that is what makes them worth
    # shipping — the same forcing, the same equilibrium, three codes'
    # answers to it, which is exactly the comparison the STEAM work is for.
    # The regime line repeats across the three deliberately; it is the same
    # regime, and saying so three times is the point rather than an
    # oversight.
    dict(
        id="rce",
        group="hydrodynamics",
        title="CM1 RCEMIP",
        field="Radiative–convective equilibrium",
        liquid=("CM1_RCE_small_les300_3D_allvars_hour1200.nc", "clw"),
        ice=("CM1_RCE_small_les300_3D_allvars_hour1200.nc", "cli"),
        dims="zyx",
        crop=dict(y=(0, 540), x=(0, 540), z=(0, 88)),
        scale=1e3,                       # g/g -> g/kg
        sun=dict(azimuth=249.0, elevation=34.5),
        still=dict(
            size=(1920, 963),
            position=(-0.00633639238438, 0.0177418162348, -0.947201859468),
            azimuth=256.08, elevation=18.8, fov=100.0,
            exposure="auto",
        ),
    ),
    # SAM writes QN — cloud water and cloud ice in one variable — and this run
    # wrote nothing else, so the two phases are recovered from TABS by SAM's
    # own ramp rather than named. See _split_phases for why that is reading
    # the model back rather than choosing a look.
    dict(
        id="rce-sam",
        group="hydrodynamics",
        title="SAM RCEMIP",
        field="Radiative–convective equilibrium",
        liquid=("RCEMIP_SST300_480x480x146-200m-2s_480_0002160000.nc", "QN"),
        ice=None,
        split=dict(var="TABS", t_ice=253.16, t_liquid=273.16),
        dims="zyx",
        crop=dict(y=(0, 480), x=(0, 480), z="auto"),
        scale=1.0,                       # QN units attribute says g/kg
        sun=dict(azimuth=20.0, elevation=55.0),
        # A flown framing; the exposure is metered here, as on every fresh
        # bake, rather than copied from the flight.
        still=dict(
            size=(1920, 961),
            position=(0.573153097861, -0.509558749967, -0.998447204969),
            azimuth=52.08, elevation=20.84, fov=100.0,
            exposure="auto",
        ),
    ),
    dict(
        id="rce-dales",
        group="hydrodynamics",
        title="DALES RCEMIP",
        field="Radiative–convective equilibrium",
        liquid=("DALES_RCE_small_les300_3D_clw_t30.nc", "clw"),
        ice=("DALES_RCE_small_les300_3D_cli_t30.nc", "cli"),
        dims="zyx",
        # DALES writes cell centres as xt/yt/zt rather than x/y/z.
        coords=("xt", "yt", "zt"),
        crop=dict(y=(0, 504), x=(0, 504), z="auto"),
        scale=1e3,                       # kg/kg -> g/kg
        sun=dict(azimuth=20.0, elevation=55.0),
        # A flown framing, and the exposure metered here
        # for the same reason it is on every fresh bake.
        still=dict(
            size=(1920, 961),
            position=(-0.251072780761, 0.238920408802, -0.998201438849),
            azimuth=306.72, elevation=20.84, fov=100.0,
            exposure="auto",
        ),
    ),
    # No FIF cascade: it is not a fluid-dynamics simulation, and the
    # synthetic slot on the rail belongs to STEAM. Its source field stays in
    # data/demos/, so adding it is a spec here plus a bake.
]

# Cyberpunk mode's landing backdrop (web/soar/main.js CYBERPUNK_BACKDROP).
# The mode has no reel: it has one picture of itself, the view a cyberpunk
# flight opens on. It is the MODE's, not a demo's, so it is not in the index
# and has no meta.json; it sits with the demo stills in a folder of its own
# because it is baked and shipped with them. The field over the city is a
# demo's all the same, the one the mode's "more detailed" button flies, and
# it is read from that demo's bake: the backdrop is then the volume the mode
# downloads, and a run that re-bakes that demo renders this after it.
#
# The rest is a max-tier capture parked at the start camera: the city's
# parked LOD, max's roofs and max's haze, the exposure metered by the app's
# rule. Each number is the app's, restated because Python cannot import an
# ES module; tests/city/test_cyberpunk_backdrop.py pins them to constants.js
# and main.js.
CYBERPUNK = dict(
    id="cyberpunk",
    title="Cyberpunk mode backdrop",
    field_demo="congestus",                     # main.js cyberpunk.more
    out=OUT / "cyberpunk" / "still.webp",
    surface="city",
    periodic=True,
    city_offset=(8100.0, -44190.0),             # CITY_TILE_OFFSET_M
    city_roof_density=QUALITY_PRESETS["max"]["city_roof_density"],
    sun=dict(azimuth=335.0, elevation=13.5),    # CITY_MOON
    # CITY_START_CAMERA: x and y in metres in the city tile, z world metres.
    camera_city_m=(24240.74, 68827.51, 26.88),
    # The scene clock the start camera's capture was taken at, which only the
    # city's steam reads. The flight opens at 0; the picture is the moment
    # that was chosen, so it keeps its own.
    scene_time=539.8195,
    still=dict(
        size=(1920, 1080),
        azimuth=315.60, elevation=-5.08, fov=100.0,
        exposure="auto",
        lod=0.01,                               # CITY_PARKED_LOD_STRENGTH
    ),
)

# --- loading ---------------------------------------------------------------

def source_dir(spec: dict) -> Path:
    return spec.get("src", SRC)


def _read(path: Path, var: str, dims: str, crop: dict) -> np.ndarray:
    """Read one variable, cropped, standardized to (x, y, z)."""
    ys, xs, zs = crop["y"], crop["x"], crop["z"]
    with Dataset(path) as ds:
        v = ds.variables[var]
        if dims == "yxz":
            a = v[0, ys[0]:ys[1], xs[0]:xs[1], zs[0]:zs[1]]
            a = np.moveaxis(np.asarray(a, np.float32), 0, 1)      # -> (x, y, z)
        elif dims == "zyx":
            a = v[0, zs[0]:zs[1], ys[0]:ys[1], xs[0]:xs[1]]
            a = np.moveaxis(np.asarray(a, np.float32), 0, 2)      # -> (y, x, z)
            a = np.moveaxis(a, 0, 1)                              # -> (x, y, z)
        elif dims == "xyz":
            a = np.asarray(v[xs[0]:xs[1], ys[0]:ys[1], zs[0]:zs[1]], np.float32)
        else:
            raise ValueError(f"unknown dim order {dims!r}")
    return np.ascontiguousarray(a)


def coarsen_factor(spec: dict) -> int:
    """How many source cells per shipped cell, per axis. 1 = ship as read."""
    return int(spec.get("coarsen", 1) or 1)


def has_ice(spec: dict) -> bool:
    """Whether this spec produces an ice phase at all.

    Not the same question as `spec["ice"]`, which is only the two-variable
    way of answering it: a `split` case has no ice VARIABLE and still has
    ice, and asking the narrow question is how a SAM demo ships with no
    ice.bin.gz beside it. One predicate, so the bake, the ice-only pass and
    the "this demo has none, remove the stale file" branch all agree.
    """
    return bool(spec["ice"]) or bool(spec.get("split"))


def coord_names(spec: dict) -> tuple:
    """The (x, y, z) coordinate variables this spec's grid is read from.

    The bare axis letters by default, which is what SAM and CM1 write. DALES
    writes cell centres as xt/yt/zt, so its spec says so. cloudyview.io infers
    this for a file a user hands the app; a demo spec is a place where the
    answer is already known, and naming it keeps the inference rules out of
    the bake.
    """
    return tuple(spec.get("coords", ("x", "y", "z")))


def _coords(path: Path, crop: dict, names=("x", "y", "z")):
    xn, yn, zn = names
    with Dataset(path) as ds:
        x = np.asarray(ds.variables[xn][crop["x"][0]:crop["x"][1]], np.float64)
        y = np.asarray(ds.variables[yn][crop["y"][0]:crop["y"][1]], np.float64)
        z = np.asarray(ds.variables[zn][crop["z"][0]:crop["z"][1]], np.float64)
    return x, y, z


def _extinction(lwc, z, iwc):
    """The one extinction the whole toolkit renders — re 10 um / 30 um ice."""
    return optical_depth.compute_extinction_field(lwc, z, re=10.0, iwc=iwc,
                                                  re_ice=30.0)


# The coefficients _extinction uses, at re = 10 um liquid and 30 um ice, for
# the ice's share per block (bake_ice): the sum of the ice's extinction over
# the sum of the whole, which the browser's ingest takes the same way
# (optical.js sigmaAt, iceshare.js), or a demo and an uploaded copy of the
# same field would paint different phases.
SIGMA_LIQUID_PREFACTOR = float(optical_depth.liquid_mass_extinction(10.0))
SIGMA_ICE_PREFACTOR = float(optical_depth.ice_mass_extinction(30.0))


def _split_phases(spec: dict, src: Path, qn: np.ndarray, dims: str,
                  crop: dict) -> tuple:
    """Take a combined-condensate variable apart into liquid and ice.

    SAM writes QN — cloud water and cloud ice added together — and nothing
    else, so a spec that names QN as its condensate has to say how the two
    phases are recovered or the bake has to guess. It does not guess: it
    reads back the partition the model itself used. SAM1MOM carries the
    liquid share as a linear ramp in temperature,

        omega = clip((T - t_ice) / (t_liquid - t_ice), 0, 1)

    all liquid at or above t_liquid, all ice at or below t_ice, mixed
    between, and QN is split by it. That is not a rendering convention
    invented here; it is what the run meant by QN.

    The alternative — naming QN as BOTH phases, which is what the app allows
    a curious user to do — adds the two extinctions of one condensate and
    tints every cloudy voxel with the same flat ice fraction. It renders,
    and it is wrong.
    """
    split = spec["split"]
    t = _read(src / split.get("file", spec["liquid"][0]), split["var"],
              dims, crop)
    lo, hi = float(split["t_ice"]), float(split["t_liquid"])
    omega = np.clip((t - lo) / (hi - lo), 0.0, 1.0, out=t)   # in place: t dies
    ice = qn * (1.0 - omega)
    liquid = qn * omega
    return liquid, ice


def read_condensate(spec: dict, crop: dict, src: Path = None,
                    post=None) -> tuple:
    """The (liquid, ice) mixing ratios this spec asks for, in g/kg.

    Two shapes of source. Most cases name a variable per phase — TWP-ICE
    reads QC and QI out of two files, DALES clw and cli out of two more. A
    run that wrote only a combined condensate names `split` instead, and the
    phases are recovered from temperature; see _split_phases. `ice` is None
    for a case that really is liquid only, and DYCOMS is one.

    Scaling to g/kg happens here so the two paths cannot disagree about it,
    and so the split's ramp sees a temperature in kelvin either way.

    `post` is applied to each phase the moment that phase is finished —
    which on the two-variable path means the second variable is not read
    until the first has been reduced. That ordering is the whole reason it
    is a callback and not something the caller does afterwards: the marine
    case is 6.5 GB per variable at source resolution and coarsening it a
    phase at a time is the difference between fitting and not.
    """
    src = src if src is not None else source_dir(spec)
    scale = np.float32(spec["scale"])
    post = post or (lambda a: a)

    def read(path: Path, var: str) -> np.ndarray:
        a = _read(path, var, spec["dims"], crop)
        if scale != 1.0:
            a *= scale
        return a

    if spec.get("split"):
        if spec["ice"]:
            raise ValueError(
                f"{spec['id']}: `split` recovers both phases from one "
                "condensate variable, so an `ice` variable as well is two "
                "answers to one question")
        lwc, iwc = _split_phases(spec, src, read(src / spec["liquid"][0],
                                                 spec["liquid"][1]),
                                 spec["dims"], crop)
        return post(lwc), post(iwc)
    lwc = post(read(src / spec["liquid"][0], spec["liquid"][1]))
    if not spec["ice"]:
        return lwc, None
    return lwc, post(read(src / spec["ice"][0], spec["ice"][1]))


def occupied_z_band(spec: dict, slab: int = 256) -> tuple:
    """The z planes that hold cloud, by the rule glimpse and the browser use.

    Why this is computed rather than typed. A camera position in soar is
    normalized to the domain box, and BOTH the browser's ingest and glimpse
    trim empty z planes before rendering — so the box a flight is placed in is
    the occupied band, not the file's z extent. A raw netCDF is flown, the
    reproduction command copied, and that camera means "relative to the
    band". If the bake then ships a volume cut anywhere else, the still and
    the flight are two different scenes and entering flight is a jump cut.

    The band is found from a per-plane maximum accumulated over x-slabs, so
    this costs one streamed pass and a few GB rather than a second copy of a
    field that can be tens of gigabytes. The measure and the decision are
    cloudyview.coarsen's (extinction_peaks, band_of_peaks), the ones
    `--coarsen` finds the same band with, so there is one definition of
    "occupied" and not a second one that agrees today.
    """
    src = source_dir(spec)
    path = src / spec["liquid"][0]
    with Dataset(path) as ds:
        z = np.asarray(ds.variables[coord_names(spec)[2]][:], np.float64)
    full_z = (0, int(z.size))
    xs = spec["crop"]["x"]
    peak = np.zeros(z.size, dtype=np.float64)
    for i0 in range(xs[0], xs[1], slab):
        window = dict(spec["crop"], x=(i0, min(i0 + slab, xs[1])), z=full_z)
        lwc, iwc = read_condensate(spec, window, src)
        peak = np.maximum(peak, extinction_peaks(lwc, z, iwc))
        print(f"    scanning for cloud: x {min(i0 + slab, xs[1])}/{xs[1]}",
              end="\r", flush=True)
    lo, hi = band_of_peaks(peak, z)
    print(f"    occupied z band {lo}:{hi} = {z[lo]:.0f}..{z[hi - 1]:.0f} m "
          f"({hi - lo} of {z.size} planes, "
          f"{100 * (1 - (hi - lo) / z.size):.0f}% vacuum dropped)")
    return lo, hi


def _write_gz(path: Path, raw: bytes) -> int:
    """Write gzip whose bytes depend only on the data. Returns the size.

    gzip.open embeds the wall-clock time AND the output filename in the
    header, so baking the same array twice gives two different files. That
    makes "did this re-bake change anything?" unanswerable by checksum, which
    is the only cheap way to ask it about a multi-gigabyte artifact that is
    not in the repo. mtime=0 and an empty filename remove both.

    (The volume.bin.gz files on disk predate this and carry a timestamp in
    their headers; their payloads are unaffected, and the first re-bake of
    each will change its header bytes once and then stay put.)
    """
    with gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0,
                       fileobj=open(path, "wb")) as fh:
        fh.write(raw)
    return path.stat().st_size


def _z_planes(spec: dict) -> int:
    """How many z planes the source file has, for aligning an auto band."""
    with Dataset(source_dir(spec) / spec["liquid"][0]) as ds:
        return int(ds.variables[coord_names(spec)[2]].size)


def resolved_crop(spec: dict) -> dict:
    """The spec's crop with an `auto` z resolved to the occupied band.

    A coarsened case needs every axis of that crop to be a whole number of
    blocks (see cloudyview.coarsen.block_mean). x and y are typed in the spec
    and are simply required to divide; z is FOUND, so it is grown here
    (cloudyview.coarsen.grow_band, the rule `--coarsen` remakes the grid
    with) — outward from the occupied band, never inward, because trimming
    to fit would drop planes that hold cloud.
    """
    crop = dict(spec["crop"])
    if crop.get("z") == "auto":
        crop["z"] = occupied_z_band(spec)
    f = coarsen_factor(spec)
    if f > 1:
        for axis in ("x", "y"):
            lo, hi = crop[axis]
            if (hi - lo) % f:
                raise ValueError(
                    f"{spec['id']}: the {axis} crop {lo}:{hi} is "
                    f"{hi - lo} cells, which {f} does not divide")
        try:
            lo, hi = grow_band(*crop["z"], _z_planes(spec), f)
        except ValueError as e:
            raise ValueError(f"{spec['id']}: {e}") from None
        if (lo, hi) != crop["z"]:
            print(f"    z band grown to {lo}:{hi} so {f} divides it "
                  "(coarsening blocks must be whole)")
        crop["z"] = (lo, hi)
    return crop


def load_demo(spec: dict) -> CloudField:
    src = source_dir(spec)
    crop = resolved_crop(spec)
    f = coarsen_factor(spec)

    # Coarsening the MIXING RATIO, ahead of any optics, is the physical
    # order: see the `coarsen` note on the spec that uses it. A `split` case
    # is partitioned before this for the same reason — the temperature ramp
    # belongs to the source cell, and averaging phases is not averaging a
    # ramp of an average temperature.
    #
    # Negative condensate is clamped to zero BEFORE the average, as
    # cloudyview's loader clamps it at load: `--coarsen` averages the loaded
    # field, and the two must make the same grid (cloudyview.coarsen).
    lwc, iwc = read_condensate(
        spec, crop, src,
        post=(lambda a: block_mean(np.maximum(a, 0.0, out=a), f)) if f > 1
        else None)
    x, y, z = (axis_mean(a, f)
               for a in _coords(src / spec["liquid"][0], crop,
                                coord_names(spec)))
    if f > 1:
        # The averaged grid's own band, as glimpse and behold cut it: an edge
        # plane averaged with an empty one the growth added can store as zero
        # (cloudyview.coarsen), and a shipped box that kept it would not be
        # the box `--coarsen` renders in.
        lo, hi = occupied_band(lwc, z, iwc)
        if (lo, hi) != (0, z.size):
            print(f"    coarse grid cut to its own band {lo}:{hi} of "
                  f"{z.size} planes (an averaged edge plane stores as zero)")
            lwc, z = lwc[:, :, lo:hi], z[lo:hi]
            iwc = None if iwc is None else iwc[:, :, lo:hi]
    return CloudField(lwc=lwc, iwc=iwc, x=x, y=y, z=z,
                      source=str(src / spec["liquid"][0]),
                      liquid_var=spec["liquid"][1],
                      # A split case has no ice VARIABLE — the ice is a share
                      # of the one condensate the file wrote — so the name
                      # recorded is the split it came out of rather than a
                      # variable a reader could go and look up.
                      ice_var=(f"{spec['liquid'][1]} split by "
                               f"{spec['split']['var']}" if spec.get("split")
                               else spec["ice"][1] if spec["ice"] else None))


# --- the shipped volume ----------------------------------------------------

def _say_stored(stored: dict, field_bytes: int) -> None:
    """One line on how demovolume.write stored a field of `field_bytes`."""
    if "bricks" not in stored:
        print(f"    volume.bin.gz {stored['bytes']/1e6:7.1f} MB (from "
              f"{field_bytes/1e6:.1f} MB, "
              f"{field_bytes/stored['bytes']:.1f}x)")
        return
    b = stored["bricks"]
    print(f"    bricks.bin.gz {b['bytes']/1e6:7.1f} MB: {b['count']} bricks, "
          f"{100*b['used']:.1f}% of them, {b['bytes_uncompressed']/1e6:.1f} "
          f"MB on the card where the whole field is {field_bytes/1e6:.1f}; "
          f"brick-index.bin.gz {b['index']['bytes']/1e3:.1f} kB")


def bake_volume(spec: dict, field: CloudField, out: Path) -> dict:
    sigma = np.ascontiguousarray(
        _extinction(field.lwc, field.z, field.iwc), dtype=np.float16)
    nx, ny, nz = sigma.shape

    # The bare field: no ghost border, and no faces.bin beside it. The
    # browser tapers and wraps in the shader, so toggling periodic still
    # needs no second download and a 2048-cell axis still fits.
    # Whole, or as its bricks that hold cloud: demovolume.write's rule.
    stored = demovolume.write(out, sigma, _write_gz)
    _say_stored(stored, sigma.nbytes)
    stale = out / "faces.bin"
    if stale.exists():
        stale.unlink()
        print("    removed faces.bin (the wrap is a sampler mode now)")

    albedo = np.ascontiguousarray(peek(field), dtype=np.float32)
    (out / "map.bin").write_bytes(albedo.tobytes())

    bmin, bmax = _volume_aabb(field)
    # Each level at its own height (cloudyview/levels.py): the browser reads
    # them from here, and a bake without them is drawn on even levels.
    z_levels = levels.check_box(field.z, bmin[2], bmax[2], nz)
    return {
        "schema": "cloudyview.web.demo.v5",
        "id": spec["id"],
        "title": spec["title"],
        "field": spec["field"],
        # Absent rather than empty when a case has nothing to add: the landing
        # page builds the expansion only for the keys that are here, and an
        # empty string would open a card onto a blank line.
        **{k: spec[k] for k in ("description", "warning") if spec.get(k)},
        "source": Path(spec["liquid"][0]).name,
        # Present only when this case was coarsened, and then it is the one
        # place on disk that says the shipped grid is not the source's. A
        # reader comparing this case against its fine partner needs to know
        # that, and the spec is not deployed beside the volume.
        **({"coarsen": coarsen_factor(spec)} if coarsen_factor(spec) > 1
           else {}),
        "periodic": bool(spec.get("periodic", True)),
        # What the case stands on (scene.js reads meta.surface; absent is the
        # ocean). The spec's call, like the sun.
        "surface": spec.get("surface", "ocean"),
        "volume": {
            "shape_xyz": [int(nx), int(ny), int(nz)],
            "format": "r16float",
            "compression": "gzip",
            **stored,
            "bmin": [float(v) for v in bmin],
            "bmax": [float(v) for v in bmax],
            "z_levels": [float(v) for v in z_levels],
        },
        "map": {"shape_yx": [int(albedo.shape[0]), int(albedo.shape[1])]},
        "sun": spec["sun"],
    }


# --- the shipped ice fraction ----------------------------------------------

# The ice's share of the extinction ships one value per 2 x 2 x 2 voxels of
# the extinction volume, in eight bits (cloudyview/ice_share.py says why and
# how; ingest/worker.js makes the same share for a dropped file, from the
# same sums). Each voxel's extinction and ice extinction are taken in float64
# with the air's density, as the worker takes them (optical.js sigmaAt), so a
# block whose two planes differ in density is weighed as the renderers weigh
# it.


def bake_ice(spec: dict, field: CloudField, meta: dict, out: Path) -> dict:
    """Write ice.bin.gz beside volume.bin.gz: the ice's share per block of
    the extinction's voxels, the blocks counted from its origin.

    Same array plumbing as bake_volume — the same CloudField, hence the same
    window, crop and flips — so the blocks are the extinction's voxels by
    construction. The alignment is checked against the volume block that is
    already in meta.json rather than assumed: an ice volume made from a
    different crop of the extinction it tints is a silent mis-registration,
    and z crops are recomputed from the source.
    """
    if field.iwc is None:
        raise ValueError(f"{spec['id']} has no ice phase; nothing to bake")
    shape = tuple(int(v) for v in meta["volume"]["shape_xyz"])
    if tuple(field.lwc.shape) != shape:
        raise ValueError(
            f"{spec['id']}: this load is {field.lwc.shape} but the baked "
            f"volume is {shape} — the crops disagree, so an ice volume from "
            "this run would be misregistered against the extinction on disk. "
            "Re-bake the volume too.")
    rho = optical_depth.air_density(field.z)
    if rho.shape != (shape[2],):
        raise ValueError(f"{spec['id']}: {rho.size} heights for {shape[2]} "
                         "levels")

    def read(i0, i1):
        # Slabbed over x by ice_share.block_sums, so the float64 field never
        # exists whole: utah-convection is 2048 x 2048 x 385.
        lwc = field.lwc[i0:i1].astype(np.float64)
        iwc = field.iwc[i0:i1].astype(np.float64)
        total = (SIGMA_LIQUID_PREFACTOR * lwc + SIGMA_ICE_PREFACTOR * iwc) * rho
        return total, (SIGMA_ICE_PREFACTOR * iwc) * rho

    total, ice = ice_share.block_sums(read, shape)
    share = ice_share.share_of_sums(total, ice)
    raw = np.ascontiguousarray(share).tobytes()
    gz_bytes = _write_gz(out / "ice.bin.gz", raw)
    icy = float((ice > 0).sum() / max(1, (total > 0).sum()))
    print(f"    ice.bin.gz    {gz_bytes/1e6:7.1f} MB "
          f"(from {len(raw)/1e6:.1f} MB, {len(raw)/gz_bytes:.1f}x), "
          f"{list(share.shape)} values, {100*icy:.2f}% of the cloudy blocks "
          "carry ice", flush=True)
    return {
        "format": "r8unorm",
        "compression": "gzip",
        "file": "ice.bin.gz",
        "bytes": int(gz_bytes),
        "bytes_uncompressed": int(len(raw)),
        # The quantity, named. The viewer divides by this to recover the
        # fraction, and a bake that ever changed the scale would say so here
        # rather than tinting every cloud wrong.
        "quantity": "ice_extinction_fraction",
        "scale": 1.0 / ice_share.QUANT,
        # What the file is: one value per voxels_per_value^3 voxels of the
        # volume, counted from its origin, the last of an odd axis partial
        # (cloudyview/ice_share.py). The viewer allocates from these, and
        # refuses an ice block that does not state them.
        "shape_xyz": [int(n) for n in share.shape],
        "voxels_per_value": ice_share.VOXELS_PER_VALUE,
        "source": Path(spec["ice"][0] if spec["ice"]
                       else spec["liquid"][0]).name,
        # Where the ice came from. On a `split` case that is not a variable
        # in the file but a partition of one, and saying so here is the only
        # record a reader of the deployed demo gets.
        **({"variable": spec["ice"][1]} if spec["ice"] else {
            "variable": spec["liquid"][1],
            "split": {"by": spec["split"]["var"],
                      "t_ice": spec["split"]["t_ice"],
                      "t_liquid": spec["split"]["t_liquid"]},
        }),
    }


# --- the levels' heights, for a demo baked without them -----------------------

def heights_in_box(z, n: int, bottom: float, top: float, factor: int = 1):
    """The heights of `n` levels out of a source's `z` whose box runs from
    `bottom` to `top` (levels.check_box), each the mean of `factor` levels
    of the source. Refused where no window has that box."""
    z = np.asarray(z, np.float64)
    for lo in range(z.size - n * factor + 1):
        window = z[lo:lo + n * factor].reshape(n, factor).mean(axis=1)
        try:
            return levels.check_box(window, bottom, top, n)
        except ValueError:
            continue
    raise ValueError(f"no {n} levels of the source have the box "
                     f"{bottom:g} to {top:g} m")


def write_levels_only(only) -> None:
    """Add volume.z_levels to the meta.json of demos baked before it was
    written, from their sources' own heights. Nothing else is touched: the
    volume is the same levels, and so a lighting made for it still fits
    (web/soar/lightfile.js requireDemo)."""
    for spec in DEMOS:
        if only and spec["id"] not in only:
            continue
        meta_path = OUT / spec["id"] / "meta.json"
        if not meta_path.exists():
            continue
        demovolume.refuse_links(meta_path.parent)
        if meta_path.is_symlink():
            raise ValueError(f"{meta_path} is a link; make it a file first")
        meta = json.loads(meta_path.read_text())
        volume = meta["volume"]
        if "z_levels" in volume:
            print(f"{spec['id']}: has its levels' heights already")
            continue
        with Dataset(source_dir(spec) / spec["liquid"][0]) as ds:
            source = np.asarray(ds.variables[coord_names(spec)[2]][:], np.float64)
        z = heights_in_box(source, volume["shape_xyz"][2], volume["bmin"][2],
                           volume["bmax"][2], coarsen_factor(spec))
        volume["z_levels"] = [float(v) for v in z]
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{spec['id']}: {z.size} levels, {z[0]:g} to {z[-1]:g} m, "
              f"{'uneven' if levels.uneven(z) else 'even'}")


# --- what a still is rendered FROM -------------------------------------------

def baked_level(spec: dict, out: Path) -> NestedLevel:
    """The demo's own volume.bin.gz, as something the marcher can render.

    A still does not actually need the source field. It needs the extinction,
    and the extinction is what the bake already wrote and what the browser
    already downloads — so a still can be re-rendered from the shipped bytes
    on any machine, with no netCDF, no coordinate variables and no memory
    headroom for two phases of a 2048-cell cascade.

    It is not a reconstruction. bmin/bmax are read out of meta.json rather
    than inferred, the fp16 quantization is the one the GPU receives either
    way, and glimpse.EXTINCTION_MULTIPLIER is 1.0 — so this and the
    source-field path are the same picture. If anything it is the truer one:
    it is the volume the demo serves, not a fresh float64 derivation that no
    viewer will ever see.

    What it CANNOT do is re-bake the volume or the ice, which are the two
    things sigma does not contain. --from-baked refuses those rather than
    quietly writing a wrong one.
    """
    meta_path = out / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} — {spec['id']} has no bake to render from")
    volume = json.loads(meta_path.read_text())["volume"]
    sigma = demovolume.read(out, volume)
    shape = sigma.shape
    print(f"    rendering from the baked volume: {shape}, "
          f"{sigma.nbytes/1e6:.0f} MB fp16")
    # A bake from before the levels' heights were written has none, and is
    # rendered on even levels as the browser draws it.
    z_levels = volume.get("z_levels")
    return NestedLevel(sigma=sigma.astype(np.float64),
                       bmin=np.asarray(volume["bmin"], np.float64),
                       bmax=np.asarray(volume["bmax"], np.float64),
                       name=spec["id"],
                       z=None if z_levels is None
                       else np.asarray(z_levels, np.float64))


def march(spec: dict, subject, *, position, azimuth, elevation, fov, size,
          accumulate: int, look: dict, return_linear: bool = False):
    """One frame of `subject`, which is a loaded field or a baked level.

    Two subjects, one signature, so render_still and the auto-exposure meter
    do not each have to know which one they were handed. A CloudField goes
    through glimpse, which turns condensate into extinction on the way; a
    NestedLevel already IS the extinction and goes straight to the marcher
    with the camera converted to absolute metres the way glimpse converts it.
    """
    kw = {_LOOK_ARG[k]: v for k, v in look.items()
          # With the tone map compiled out there is no exposure to apply, and
          # passing one would only suggest the meter's reading depended on it.
          if not (return_linear and k == "exposure")}
    common = dict(sun_azimuth=spec["sun"]["azimuth"],
                  sun_elevation=spec["sun"]["elevation"],
                  periodic=spec.get("periodic", True),
                  surface=spec.get("surface", "ocean"),
                  accumulate=accumulate, return_linear=return_linear)
    if common["surface"] == "city":
        # Only render_nested takes the roof density, and the one city still
        # (CYBERPUNK) renders from a bake, so a city spec handed a source
        # field is a spec this function was not written for.
        if not isinstance(subject, NestedLevel):
            raise TypeError(
                f"{spec['id']}: a city still renders from a baked level, "
                f"not a {type(subject).__name__}")
        common["city_offset"] = spec["city_offset"]
        common["city_roof_density"] = spec["city_roof_density"]
        common["scene_time"] = spec.get("scene_time", 0.0)
    if isinstance(subject, NestedLevel):
        return render_nested(
            [subject],
            camera_world_origin(position, subject.bmin, subject.bmax),
            azimuth=azimuth, elevation=elevation, fov_degrees=fov,
            image_size=tuple(size), verbose=False, **common, **kw)
    return cv.glimpse(
        subject,
        cv.Camera(position=position, azimuth=azimuth, elevation=elevation,
                  fov=fov),
        size=tuple(size), **common, **kw)


# --- auto exposure ----------------------------------------------------------

# soar's auto-exposure rule, restated from web/soar/constants.js and
# viewer/exposure.js::_aeTick. This is the second copy and it has to stay the first
# one's equal: a still baked at a hand-chosen exposure and a flight that
# opens on the same camera and immediately meters its way somewhere else is
# the jump cut the whole `still` block exists to prevent.
#
# The meter itself is the real march with the tone map compiled out (see
# glimpse's return_linear), reduced to the MEAN LUMINANCE ABOVE the 99th
# percentile — the mean and not the percentile, so a handful of specular
# glints cannot be outvoted by the sky behind them.
AE_PERCENTILE = 0.99
AE_HIGHLIGHT_FRACTION = 0.90
AE_RESPONSE = 0.5
AE_LIMITS = (1.0, 4.0)
# The meter's ray grid: the still's shape at about AE_METER_RAYS rays, the
# browser's rule (uniforms.js meterSize, AUTO_EXPOSURE_METER_RAYS; pinned by
# tests/app/test_soar_meter_grid.py). The grid takes the output's shape, because
# a fixed 64x36 only has square pixels at 16:9.
AE_METER_RAYS = 64 * 36


def meter_size(size) -> tuple[int, int]:
    """(w, h) of the meter's grid for an output of `size`; uniforms.js
    meterSize, rounded the same way (round half up)."""
    w, h = size
    scale = math.sqrt(AE_METER_RAYS / (w * h))
    return (max(1, math.floor(w * scale + 0.5)),
            max(1, math.floor(h * scale + 0.5)))


def auto_exposure(spec: dict, subject, view: dict,
                  white_point: float) -> float:
    """The exposure soar's auto-exposure would settle on for this view.

    Metered rather than tuned, for every demo. A number copied out of the
    app after AE had converged goes stale the moment the renderer under it
    changes, and the still then sits darker or brighter than the flight it
    opens onto. The same quantity arrived at by the same rule cannot drift
    that way — and it is the only honest answer for a freshly baked field,
    whose extinction no earlier hand-tuned number was chosen against.
    """
    w, h = meter_size(view["size"])
    hdr = march(spec, subject, position=view["position"],
                azimuth=view["azimuth"], elevation=view["elevation"],
                fov=view["fov"], size=(w, h), accumulate=1,
                look=view["look"], return_linear=True)
    lum = np.sort((np.asarray(hdr, np.float64)
                   * (0.2126, 0.7152, 0.0722)).sum(-1).ravel())
    rank = min(lum.size - 1, int(AE_PERCENTILE * lum.size))
    highlight = float(lum[rank:].mean())
    lo, hi = AE_LIMITS
    if not highlight > 0:
        raise ValueError(
            f"{spec['id']}: the auto-exposure meter saw no light at all from "
            "this camera, so there is no exposure to derive. Check the "
            "framing and the sun.")
    full = AE_HIGHLIGHT_FRACTION * white_point / highlight
    target = hi if full >= hi else hi * (full / hi) ** AE_RESPONSE
    exposure = min(hi, max(lo, target))
    print(f"    auto exposure: highlight {highlight:.3f} -> "
          f"exposure {exposure:.3f}"
          + (" (clamped)" if exposure != target else ""))
    return exposure


# --- the preview still ------------------------------------------------------

def render_still(spec: dict, subject, target: Path, size,
                 accumulate: int, quality: int) -> dict:
    """One converged frame, which is what a hover preview should be,
    written to `target` (a .webp).

    This was a video for a while. The arithmetic killed it: a 60 s 1440p60
    loop lands somewhere around 30-110 MB per demo, which for the FIF cascade
    is fifteen times the weight of the 1.9 MB field it is advertising. A 4K
    still is 60-210 kB — two to three orders of magnitude less — renders in
    seconds rather than hours, and cannot judder.

    Motion, where it is wanted, is a slow CSS scale on the image and costs
    nothing.
    """
    still = spec.get("still", {})
    # Default framing looks across the sun rather than into or away from it,
    # which is where cloud sides read best. Override per demo in DEMOS.
    position = tuple(still.get("position", (0.0, 0.0, -0.999)))
    azimuth = still.get("azimuth", (spec["sun"]["azimuth"] + 130.0) % 360.0)
    elevation = still.get("elevation", 20.0)
    fov = still.get("fov", 100.0)
    # A per-demo size wins over --size, and it is given as the size the
    # view was framed at, so the aspect is the framing's; the multiplier is
    # what makes it sharp on a 4K display. Framing is unchanged by the
    # multiplier because the aspect ratio is, which is the only thing the
    # projection cares about.
    if still.get("size"):
        size = (still["size"][0] * still.get("size_multiple", 2),
                still["size"][1] * still.get("size_multiple", 2))

    # The look, resolved: the app's defaults with the demo's overrides on top.
    # Resolved rather than sparse because these numbers are also the record of
    # how the picture was made — glimpse has to be able to reproduce it from
    # them alone, and "the rest were the defaults" is only a reproduction if
    # you also know which defaults were in force.
    look = {**LOOK_DEFAULTS, **{k: still[k] for k in LOOK_DEFAULTS if k in still}}
    # exposure="auto" hands the number to the same meter the app uses rather
    # than to a value somebody read off a slider. A case whose extinction was
    # never flown at all — a fresh bake, or one whose physics changed under
    # it — has no hand-tuned exposure that means anything, and this is what
    # it should say instead of a plausible-looking constant.
    if look["exposure"] == "auto":
        look["exposure"] = auto_exposure(
            spec, subject,
            dict(position=position, azimuth=azimuth, elevation=elevation,
                 fov=fov, size=size, look=look),
            look["white_point"])
    differs = {k: v for k, v in look.items() if v != LOOK_DEFAULTS[k]}

    print(f"    still: {size[0]}x{size[1]}, {accumulate} passes, "
          f"azimuth {azimuth:.2f}, elevation {elevation:.2f}, "
          + (f"{', '.join(f'{k}={v}' for k, v in differs.items())} "
             f"(rest at app defaults)" if differs else "look at app defaults"),
          flush=True)

    t0 = time.time()
    img = march(spec, subject, position=position, azimuth=azimuth,
                elevation=elevation, fov=fov, size=size,
                accumulate=accumulate, look=look)
    render_s = time.time() - t0

    tmp = Path(tempfile.mkdtemp(prefix=f"soar-{spec['id']}-"))
    try:
        master = tmp / "still.png"
        _write_png(master, np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))
        # WebP rather than AVIF: supported everywhere WebGPU is, and an AVIF
        # trial came out an order of magnitude worse than JPEG rather than
        # better, so it is not paying for its complexity here.
        # cwebp rather than ImageMagick: `magick -quality N -define
        # webp:method=6` was calling libwebp anyway, so this is the same
        # encoder with one less thing to have installed — and it is present
        # on the machines this runs on, which magick is not. cwebp writes no
        # metadata, so there is nothing left to -strip.
        subprocess.run(["cwebp", "-quiet", "-q", str(quality), "-m", "6",
                        str(master), "-o", str(target)],
                       check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    nbytes = target.stat().st_size
    print(f"    {target.name} {nbytes/1e3:.0f} kB (rendered in {render_s:.1f}s)")
    # The camera goes into meta.json because the app opens there: the viewer
    # reads `still.camera` and starts flight from it, so clicking a case puts
    # you where its picture was taken from. `look` rides along as the record
    # of how the picture was tone-mapped — glimpse reproduces it exactly from
    # these numbers, and the viewer can choose to adopt them.
    return {"file": target.name, "size": list(size), "bytes": int(nbytes),
            "camera": {"position": list(position), "azimuth": azimuth,
                       "elevation": elevation, "fov": fov},
            "look": look,
            # Kept flat as well: written before the camera block existed, and
            # something may still be reading them.
            "azimuth": azimuth, "elevation": elevation,
            "accumulate": accumulate}


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal PNG writer — avoids adding an image dependency for the bake."""
    import struct, zlib
    h, w, _ = rgb.shape
    rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows, 6))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


# --- the index the landing page reads ---------------------------------------

def _index_entry(spec: dict) -> dict:
    """One row of index.json, read back from what is actually on disk.

    Nothing here comes from the run that baked it: the row is rebuilt from
    the demo's meta.json and checked against the files beside it, so
    --index-only produces exactly what a full bake would and a truncated
    download or a half-finished bake is a hard error rather than a demo that
    404s in the browser.
    """
    out = OUT / spec["id"]
    meta_path = out / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} — {spec['id']} has not been baked")
    meta = json.loads(meta_path.read_text())

    volume = meta.get("volume") or {}
    if not volume:
        raise ValueError(f"{meta_path} records no volume")
    # The field's file, or its two when it is stored as bricks.
    held = demovolume.field_file(volume)
    for block in (held, *([held["index"]] if "index" in held else [])):
        vol = out / block["file"]
        if not vol.exists():
            raise FileNotFoundError(
                f"{vol} — meta.json names it but it is missing")
        if int(block["bytes"]) != vol.stat().st_size:
            raise ValueError(
                f"{vol} is {vol.stat().st_size} bytes, meta.json says "
                f"{block['bytes']} — re-bake {spec['id']}")

    still = meta.get("still") or {}
    if still:
        img = out / still["file"]
        if not img.exists():
            raise FileNotFoundError(f"{img} — meta.json names it but it is missing")
        if int(still["bytes"]) != img.stat().st_size:
            raise ValueError(f"{img} is {img.stat().st_size} bytes, meta.json says "
                             f"{still['bytes']} — re-render the still")

    return {k: meta[k] for k in ("id", "title", "field", "description", "warning")
            if k in meta} | {
        "base": spec["id"],
        "bytes": demovolume.download_bytes(volume),
        "still": still.get("file"),
    }


def write_index(strict: bool) -> None:
    """Rebuild web/soar/demos/index.json from the per-demo meta.json files.

    `strict` is off during a bake, where a demo declared in DEMOS but never
    baked is a normal intermediate state; it is on for --index-only, where a
    missing bake would quietly drop a demo off the page.
    """
    groups, total, count = [], 0, 0
    for g in GROUPS:
        rows = []
        for spec in (s for s in DEMOS if s["group"] == g["id"]):
            try:
                rows.append(_index_entry(spec))
            except FileNotFoundError as err:
                if strict:
                    raise
                print(f"    ! {spec['id']} left out of the index: {err}")
        entry = {"id": g["id"], "title": g["title"]}
        if not rows:
            entry["status"] = "coming-soon"
        entry["demos"] = rows
        groups.append(entry)
        total += sum(r["bytes"] for r in rows)
        count += len(rows)

    path = OUT / "index.json"
    path.write_text(json.dumps({"schema": "soar.demos.v2", "groups": groups},
                               indent=1))
    shape = ", ".join(f"{g['title']} {len(g['demos'])}" for g in groups)
    print(f"\n{path} — {count} demos ({shape}), {total/1e6:.0f} MB of volume")


def store_baked(only) -> None:
    """--bricks-only: put demos that are already baked into the form the
    rule gives them (demovolume.write), from their own files.

    The field is read from the files meta.json names, half floats, and
    written again whole or as bricks; meta.json's volume block is the only
    other thing that changes. The other form's file is left where it is,
    unnamed, for whoever publishes the set to remove. A lighting names its
    demo's field by file (cloudyview/soar/lightfile.py), so the lightings of
    a demo that changes form are refused from then on and are listed here.
    The index is not rewritten: --index-only does that, and the size it
    quotes for a demo that changed form is stale until then.
    """
    for spec in DEMOS:
        if only and spec["id"] not in only:
            continue
        out = OUT / spec["id"]
        demovolume.refuse_links(out)
        meta_path = out / "meta.json"
        print(f"\n=== {spec['id']}: {spec['title']} ===", flush=True)
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} — {spec['id']} has no bake")
        meta = json.loads(meta_path.read_text())
        volume = meta["volume"]
        sigma = demovolume.read(out, volume)
        share = float(fieldbricks.occupancy(sigma).mean())
        want = fieldbricks.store_as_bricks(share)
        print(f"    {100*share:.1f}% of its bricks hold cloud: stored "
              f"{'as bricks' if want else 'whole'}", flush=True)
        if want == ("bricks" in volume):
            print("    already so; nothing written")
            continue
        stored = demovolume.write(out, sigma, _write_gz, bricks=want)
        _say_stored(stored, sigma.nbytes)
        old = volume["bricks"]["file"] if "bricks" in volume else volume["file"]
        for key in ("file", "bytes", "bytes_uncompressed", "bricks"):
            volume.pop(key, None)
        volume.update(stored)
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"    {old} is no longer named and is left where it is")
        for light in meta.get("lights") or ():
            print(f"    {light['file']} names the old file and will be "
                  "refused: remake it (tools/demo_light.py)")


def bake_ice_only(only) -> None:
    """--ice-only: add ice.bin.gz to demos that are already baked.

    Deliberately additive. The extinction volume, the minimap and the still
    are not touched and meta.json gains exactly one key, so an existing
    deployment can be given the ice-detection mode without re-uploading (or
    re-rendering) anything it already ships. The index is not rewritten
    either: no row of it names the ice volume.

    A demo whose spec carries no ice variable is reported rather than
    skipped in silence — that is a fact about the case (DYCOMS is liquid
    only), and the reader of the log should see which cases got nothing.
    """
    for spec in DEMOS:
        if only and spec["id"] not in only:
            continue
        out = OUT / spec["id"]
        demovolume.refuse_links(out)
        meta_path = out / "meta.json"
        print(f"\n=== {spec['id']}: {spec['title']} ===", flush=True)
        if not has_ice(spec):
            print("    no ice phase in the spec — nothing to bake")
            continue
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} — {spec['id']} has no extinction bake for an "
                "ice volume to line up with; run a full bake first")
        meta = json.loads(meta_path.read_text())
        t0 = time.time()
        field = load_demo(spec)
        print(f"    loaded {field.lwc.shape} + ice in {time.time()-t0:.0f}s",
              flush=True)
        meta["ice"] = bake_ice(spec, field, meta, out)
        meta_path.write_text(json.dumps(meta, indent=1))
        del field


# --- cyberpunk's backdrop ----------------------------------------------------

def city_camera_world(city_m, offset) -> tuple[float, float, float]:
    """A camera in the city tile's frame, in world metres.

    scene.js cityStartCamera: world x/y are the tile offset plus the city
    metres, and z is world z already. Deliberately not folded into the cloud
    box: folding by the box moves the camera by a whole domain, a domain is
    not a whole number of tiles, and the camera would land in a different
    district. The volume is periodic, so outside the box there is still field.
    """
    return (offset[0] + city_m[0], offset[1] + city_m[1], city_m[2])


def world_to_relative(world, bmin, bmax) -> tuple[float, float, float]:
    """camera.js worldToRelative, the inverse of camera_world_origin."""
    return (2.0 * (world[0] - bmin[0]) / (bmax[0] - bmin[0]) - 1.0,
            2.0 * (world[1] - bmin[1]) / (bmax[1] - bmin[1]) - 1.0,
            2.0 * world[2] / bmax[2] - 1.0)


def render_backdrop(spec: dict, size, accumulate: int, quality: int) -> dict:
    """CYBERPUNK's picture, over its field demo's baked volume."""
    demo = next((s for s in DEMOS if s["id"] == spec["field_demo"]), None)
    if demo is None:
        raise KeyError(f"{spec['id']} stands on demo '{spec['field_demo']}', "
                       "which DEMOS does not declare")
    level = baked_level(demo, OUT / demo["id"])
    world = city_camera_world(spec["camera_city_m"], spec["city_offset"])
    rel = world_to_relative(world, level.bmin, level.bmax)
    print(f"    over {demo['id']}'s bake; city camera "
          f"{tuple(spec['camera_city_m'])} m is world "
          f"({world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}) m", flush=True)
    shot = {**spec, "still": {**spec["still"], "position": rel}}
    spec["out"].parent.mkdir(parents=True, exist_ok=True)
    return render_still(shot, level, spec["out"], size, accumulate, quality)


# --- driver ----------------------------------------------------------------

def main() -> None:
    global OUT, SRC
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*",
                    help="demo ids to build; 'cyberpunk' is the mode's "
                         "landing backdrop")
    ap.add_argument("--index-only", action="store_true",
                    help="rewrite web/soar/demos/index.json from the existing "
                         "per-demo meta.json files and bake nothing; the way "
                         "to reshuffle grouping without the sources or a GPU")
    ap.add_argument("--skip-still", action="store_true")
    ap.add_argument("--skip-volume", action="store_true")
    ap.add_argument("--skip-ice", action="store_true",
                    help="leave the ice-fraction volume alone")
    ap.add_argument("--ice-only", action="store_true",
                    help="bake ONLY the ice-fraction volume, adding its block "
                         "to the existing meta.json and touching nothing else "
                         "on disk; the way to give already-baked demos ice "
                         "without re-baking gigabytes of extinction")
    ap.add_argument("--bricks-only", action="store_true",
                    help="put already-baked demos into the form the brick "
                         "rule gives them (whole, or the bricks that hold "
                         "cloud), from their own files; meta.json's volume "
                         "block is the only other thing rewritten")
    ap.add_argument("--levels-only", action="store_true",
                    help="add the levels' heights to the meta.json of demos "
                         "baked without them, from their sources; nothing "
                         "else on disk is touched")
    ap.add_argument("--size", type=int, nargs=2, default=[3840, 2160],
                    help="still resolution (default 4K)")
    ap.add_argument("--accumulate", type=int, default=192,
                    help="accumulated passes; it is one frame (default 192)")
    ap.add_argument("--quality", type=int, default=82,
                    help="WebP quality (default 82)")
    ap.add_argument("--from-baked", action="store_true",
                    help="render the still from the demo's own "
                         "volume.bin.gz instead of from the source field. "
                         "The way to re-frame a case on a machine that does "
                         "not have the netCDF, or has not the memory to hold "
                         "it. Requires --skip-volume --skip-ice rather than "
                         "assuming them: sigma does not contain the two "
                         "mixing ratios, so neither can be re-derived.")
    ap.add_argument("--out", type=Path, default=OUT,
                    help=f"the demo set to write (default {OUT}, the "
                         "site's, through the symlink): a scratch set for a "
                         "trial. --ice-only reads the meta.json already there")
    ap.add_argument("--src", type=Path, default=SRC,
                    help=f"where the demos that are not STEAM's are read "
                         f"from (default {SRC})")
    args = ap.parse_args()
    OUT, SRC = args.out.resolve(), args.src.resolve()
    CYBERPUNK["out"] = OUT / "cyberpunk" / "still.webp"

    known = {s["id"] for s in DEMOS} | {CYBERPUNK["id"]}
    unknown = sorted(set(args.only or ()) - known)
    if unknown:
        ap.error(f"--only {' '.join(unknown)}: no such demo; have "
                 f"{' '.join(sorted(known))}")

    OUT.mkdir(parents=True, exist_ok=True)

    if args.index_only:
        if args.only:
            ap.error("--index-only rewrites the whole index; --only means nothing")
        write_index(strict=True)
        return

    if args.from_baked:
        if not (args.skip_volume and args.skip_ice):
            ap.error("--from-baked renders from the baked extinction, which "
                     "is not enough to re-bake the volume or the ice. Pass "
                     "--skip-volume --skip-ice, or run a full bake from the "
                     "source field.")
        if args.skip_still:
            ap.error("--from-baked --skip-still renders nothing")
        if args.ice_only:
            ap.error("--from-baked cannot bake ice; see --skip-ice above")

    if args.bricks_only:
        if args.ice_only or args.from_baked:
            ap.error("--bricks-only does one thing; run the other separately")
        store_baked(args.only)
        return

    if args.levels_only:
        if args.ice_only or args.from_baked:
            ap.error("--levels-only does one thing; run the other separately")
        write_levels_only(args.only)
        return

    if args.ice_only:
        if args.skip_ice:
            ap.error("--ice-only --skip-ice asks for nothing")
        bake_ice_only(args.only)
        return

    for spec in DEMOS:
        if args.only and spec["id"] not in args.only:
            continue
        out = OUT / spec["id"]
        # A demo's directory that is a link (a scratch set made of links
        # into another set) would take every file written below into the
        # set it points at.
        demovolume.refuse_links(out)
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {spec['id']}: {spec['title']} ===", flush=True)
        # Only when a product needs it. With both --skip-volume and
        # --skip-still this pass writes nothing but text, and reading a
        # gigabyte of netCDF to copy a sentence out of DEMOS would put the
        # source files — which are not in the repo — between anyone and a
        # one-word edit to a card.
        field = None
        wants_ice = has_ice(spec) and not args.skip_ice
        if args.from_baked:
            field = baked_level(spec, out)
        elif not (args.skip_volume and args.skip_still and not wants_ice):
            t0 = time.time()
            field = load_demo(spec)
            print(f"    loaded {field.lwc.shape}"
                  f"{' + ice' if field.iwc is not None else ''} "
                  f"in {time.time()-t0:.0f}s", flush=True)

        meta_path = out / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if not args.skip_volume:
            previous_still = meta.get("still")
            previous_ice = meta.get("ice")
            meta = bake_volume(spec, field, out)
            # bake_volume writes the meta from scratch, which drops the still
            # block. still.webp is on disk either way, and the landing page
            # opens flight on the camera that block names, so carry it over
            # rather than silently shipping a demo that starts nowhere.
            if args.skip_still and previous_still is not None:
                meta["still"] = previous_still
            # Same for the ice block, and with a sharper edge: a re-baked
            # extinction volume and a kept ice.bin.gz are only aligned if the
            # crop came out the same, so carrying it over is allowed ONLY
            # when the shape still matches what is on disk.
            if args.skip_ice and previous_ice is not None:
                wanted = list(ice_share.coarse_shape(
                    meta["volume"]["shape_xyz"]))
                if (previous_ice.get("shape_xyz") != wanted
                        or previous_ice.get("voxels_per_value")
                        != ice_share.VOXELS_PER_VALUE):
                    raise ValueError(
                        f"{spec['id']}: --skip-ice would keep an ice volume of "
                        f"{previous_ice.get('shape_xyz', 'unstated shape')} "
                        f"beside a freshly baked "
                        f"{meta['volume']['shape_xyz']} field, whose share is "
                        f"{wanted}. Re-bake the ice too.")
                meta["ice"] = previous_ice
        else:
            # --skip-volume keeps the baked arrays, but everything in the meta
            # that is simply a copy of the spec has to follow the spec anyway
            # — otherwise editing the sun or the description here changes the
            # picture and leaves the file still describing the old one, which
            # is a worse failure than a slow re-bake because nothing reports
            # it. Only volume/map are genuinely derived from the arrays. The id
            # too: a demo renamed in the spec (its directory moved with it)
            # must not keep naming itself by the old one.
            for key in ("id", "title", "field"):
                meta[key] = spec[key]
            # The optional prose has to be *removed* when the spec drops it,
            # not merely overwritten: deleting a description from DEMOS and
            # leaving the old sentence in meta.json is the same failure the
            # paragraph above is about, in its quietest form.
            for key in ("description", "warning"):
                if spec.get(key):
                    meta[key] = spec[key]
                else:
                    meta.pop(key, None)
            meta["sun"] = dict(spec["sun"])
            meta["periodic"] = bool(spec.get("periodic", True))
            meta["surface"] = spec.get("surface", "ocean")
        if wants_ice:
            meta["ice"] = bake_ice(spec, field, meta, out)
        elif not has_ice(spec):
            # A demo whose spec drops the ice variable must lose the block and
            # the file with it: leaving either behind offers the viewer a
            # fraction that no longer belongs to this field.
            meta.pop("ice", None)
            stale = out / "ice.bin.gz"
            if stale.exists():
                stale.unlink()
                print("    removed ice.bin.gz (this demo has no ice variable)")
        if not args.skip_still:
            meta["still"] = render_still(spec, field, out / "still.webp",
                                         tuple(args.size),
                                         args.accumulate, args.quality)
        meta_path.write_text(json.dumps(meta, indent=1))
        del field

    # Always from disk, never from this run: a partial bake and a full one
    # then write the same file, and there is no merge step to get wrong.
    write_index(strict=False)

    # Last, so it stands on this run's bake of its field demo if there was
    # one. It is a still and nothing else, so --skip-still skips it.
    if not args.skip_still and (not args.only or CYBERPUNK["id"] in args.only):
        print(f"\n=== {CYBERPUNK['id']}: {CYBERPUNK['title']} ===", flush=True)
        render_backdrop(CYBERPUNK, tuple(args.size), args.accumulate,
                        args.quality)


if __name__ == "__main__":
    main()
