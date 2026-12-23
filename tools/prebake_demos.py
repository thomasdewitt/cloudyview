"""Bake the shippable demo set: a GPU-ready volume and a still per demo.

Two products per demo, both written to web/soar/demos/<id>/:

  volume.bin.gz + map.bin + meta.json
      What the viewer uploads: the (nx, ny, nz) field with no border of
      any kind, one texel per cell, gzipped — the texture is r16float
      either way, so the bytes on the wire are exactly the bytes that reach
      the GPU, and deflate is HDF5/browser builtin territory rather than a
      bespoke codec.

  ice.bin.gz, rain.bin.gz
      The ice's and the rain's shares of the extinction, quantized to uint8,
      one value per 2 x 2 x 2 voxels of volume.bin.gz. Fetched only when
      something needs them, which is why they are files of their own. Absent
      for a demo whose source carries no ice, or no rain.

  still.webp
      One ground-level picture for the landing page, traced by behold from
      the files above: the volume the demo serves, not a fresh derivation of
      it that no viewer will ever see. So a still can be made again on any
      machine that has the demo (--skip-volume --skip-shares).

And one still that is not a demo's: cyberpunk mode's landing backdrop,
web/soar/demos/cyberpunk/still.webp, the view a cyberpunk flight opens on
(see CYBERPUNK below), drawn by glimpse, the one renderer of the night city.
It is made last, from a demo's bake, so a run that re-bakes that demo pictures
the new one.

    uv run python tools/prebake_demos.py            # everything
    uv run python tools/prebake_demos.py --only cyberpunk   # just the backdrop
    uv run python tools/prebake_demos.py --only rce --skip-volume --skip-shares
    uv run python tools/prebake_demos.py --shares-only  # just ice and rain
    uv run python tools/prebake_demos.py --index-only   # regroup, no baking
"""

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cloudyview as cv
from cloudyview import ice_share, image, levels, optical_depth, scene
from cloudyview.atmosphere import Air
from cloudyview.behold import trace_volume
from cloudyview.coarsen import (axis_mean, band_of_peaks, block_mean,
                                extinction_peaks, grow_band, occupied_band)
from cloudyview.field import CloudField
from cloudyview.glimpse import render_night
from cloudyview.held import Held
from cloudyview.peek import peek
from cloudyview.radiance import RadianceImage
from cloudyview.soar import demovolume
from cloudyview.soar.uniforms import ViewState
from demo_light import demo_field
from export_web_assets import _volume_aabb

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
        # Its precipitating ice (`pli`) is left out: nothing here draws snow or
        # graupel.
        rain=("CM1_RCE_small_les300_3D_allvars_hour1200.nc", "plw"),
        dims="zyx",
        crop=dict(y=(0, 540), x=(0, 540), z=(0, 88)),
        scale=1e3,                       # g/g -> g/kg
        sun=dict(azimuth=249.0, elevation=34.5),
        still=dict(
            size=(1920, 963),
            position=(-0.00633639238438, 0.0177418162348, -0.947201859468),
            azimuth=256.08, elevation=18.8, fov=100.0,
        ),
    ),
    # SAM writes QN — cloud water and cloud ice in one variable — and QP, all
    # that falls, so the phases are recovered from TABS by SAM's own ramps rather
    # than named. See _split_phases for why that is reading the model back rather
    # than choosing a look.
    dict(
        id="rce-sam",
        group="hydrodynamics",
        title="SAM RCEMIP",
        field="Radiative–convective equilibrium",
        liquid=("RCEMIP_SST300_480x480x146-200m-2s_480_0002160000.nc", "QN"),
        ice=None,
        rain=("RCEMIP_SST300_480x480x146-200m-2s_480_0002160000.nc", "QP"),
        split=dict(var="TABS", t_ice=253.16, t_liquid=273.16,
                   t_snow=268.16, t_rain=283.16),
        dims="zyx",
        crop=dict(y=(0, 480), x=(0, 480), z="auto"),
        scale=1.0,                       # QN units attribute says g/kg
        sun=dict(azimuth=20.0, elevation=55.0),
        # A flown framing.
        still=dict(
            size=(1920, 961),
            position=(0.573153097861, -0.509558749967, -0.998447204969),
            azimuth=52.08, elevation=20.84, fov=100.0,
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
        # A flown framing.
        still=dict(
            size=(1920, 961),
            position=(-0.251072780761, 0.238920408802, -0.998201438849),
            azimuth=306.72, elevation=20.84, fov=100.0,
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
# The rest is a High still at the start camera. Each number here is the app's,
# restated because Python cannot import an ES module;
# tests/city/test_cyberpunk_backdrop.py pins them to constants.js and main.js.
CYBERPUNK = dict(
    id="cyberpunk",
    title="Cyberpunk mode backdrop",
    field_demo="congestus",                     # main.js cyberpunk.more
    out=OUT / "cyberpunk" / "still.webp",
    city_offset=(8100.0, -44190.0),             # CITY_TILE_OFFSET_M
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
    ice.bin.gz beside it. One predicate, so the bake, the shares-only pass and
    the "this demo has none, remove the stale file" branch all agree.
    """
    return bool(spec["ice"]) or bool(spec.get("split"))


def share_parts(spec: dict) -> list:
    """What this spec's cloud is made of but droplets, whose shares ship as files
    of their own: of "ice" and "rain"."""
    return ["ice"] * has_ice(spec) + ["rain"] * bool(spec.get("rain"))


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


def _extinction(lwc, z, iwc, rwc=None):
    """The one extinction the whole toolkit renders — re 10 um / 30 um ice, and
    rain by its amount."""
    return optical_depth.compute_extinction_field(lwc, z, re=10.0, iwc=iwc,
                                                  re_ice=30.0, rwc=rwc)


# The coefficients _extinction uses, at re = 10 um liquid and 30 um ice, for
# the ice's share per block (bake_shares): the sum of the ice's extinction over
# the sum of the whole, which the browser's ingest takes the same way
# (optical.js sigmaAt, iceshare.js), or a demo and an uploaded copy of the
# same field would paint different phases.
SIGMA_LIQUID_PREFACTOR = float(optical_depth.liquid_mass_extinction(10.0))
SIGMA_ICE_PREFACTOR = float(optical_depth.ice_mass_extinction(30.0))


def _split_phases(spec: dict, src: Path, qn: np.ndarray, qp, dims: str,
                  crop: dict) -> tuple:
    """Take a combined-condensate variable apart into liquid and ice, and the
    rain out of all that falls (`qp`, or None): (liquid, ice, rain or None).

    SAM writes QN — cloud water and cloud ice added together — and nothing
    else, so a spec that names QN as its condensate has to say how the two
    phases are recovered or the bake has to guess. It does not guess: it
    reads back the partition the model itself used. SAM1MOM carries the
    liquid share as a linear ramp in temperature,

        omega = clip((T - t_ice) / (t_liquid - t_ice), 0, 1)

    all liquid at or above t_liquid, all ice at or below t_ice, mixed
    between, and QN is split by it. That is not a rendering convention
    invented here; it is what the run meant by QN. QP's rain is a ramp of the
    same form between t_snow and t_rain (MICRO_SAM1MOM/micro_params.f90: tbgmin
    and tbgmax, tprmin and tprmax); the rest of QP, snow and graupel, is left
    out.

    The alternative — naming QN as BOTH phases, which is what the app allows
    a curious user to do — adds the two extinctions of one condensate and
    tints every cloudy voxel with the same flat ice fraction. It renders,
    and it is wrong.
    """
    split = spec["split"]
    t = _read(src / split.get("file", spec["liquid"][0]), split["var"],
              dims, crop)

    def ramp(lo, hi):
        return np.clip((t - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)

    omega = ramp(split["t_ice"], split["t_liquid"])
    rain = None if qp is None else qp * ramp(split["t_snow"], split["t_rain"])
    return qn * omega, qn * (1.0 - omega), rain


def read_condensate(spec: dict, crop: dict, src: Path = None,
                    post=None) -> tuple:
    """The (liquid, ice, rain) mixing ratios this spec asks for, in g/kg.

    Two shapes of source. Most cases name a variable per phase — TWP-ICE
    reads QC and QI out of two files, DALES clw and cli out of two more. A
    run that wrote only a combined condensate names `split` instead, and the
    phases are recovered from temperature; see _split_phases. The ice is None
    for a case that really is liquid only, and DYCOMS is one; the rain for one
    whose source has none.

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

    def named(what):
        return read(src / spec[what][0], spec[what][1]) if spec.get(what) else None

    if spec.get("split"):
        if spec["ice"]:
            raise ValueError(
                f"{spec['id']}: `split` recovers both phases from one "
                "condensate variable, so an `ice` variable as well is two "
                "answers to one question")
        parts = _split_phases(spec, src, named("liquid"), named("rain"),
                              spec["dims"], crop)
    else:
        parts = (named(what) for what in ("liquid", "ice", "rain"))
    return tuple(a if a is None else post(a) for a in parts)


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
        lwc, iwc, rwc = read_condensate(spec, window, src)
        peak = np.maximum(peak, extinction_peaks(lwc, z, iwc, rwc))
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
    lwc, iwc, rwc = read_condensate(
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
        lo, hi = occupied_band(lwc, z, iwc, rwc)
        if (lo, hi) != (0, z.size):
            print(f"    coarse grid cut to its own band {lo}:{hi} of "
                  f"{z.size} planes (an averaged edge plane stores as zero)")
            lwc, z = lwc[:, :, lo:hi], z[lo:hi]
            iwc, rwc = (None if a is None else a[:, :, lo:hi]
                        for a in (iwc, rwc))
    return CloudField(lwc=lwc, iwc=iwc, rwc=rwc, x=x, y=y, z=z,
                      source=str(src / spec["liquid"][0]),
                      liquid_var=spec["liquid"][1],
                      # A split case has no ice VARIABLE — the ice is a share
                      # of the one condensate the file wrote — so the name
                      # recorded is the split it came out of rather than a
                      # variable a reader could go and look up.
                      ice_var=(f"{spec['liquid'][1]} split by "
                               f"{spec['split']['var']}" if spec.get("split")
                               else spec["ice"][1] if spec["ice"] else None),
                      rain_var=spec["rain"][1] if spec.get("rain") else None)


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
        _extinction(field.lwc, field.z, field.iwc, field.rwc),
        dtype=np.float16)
    nx, ny, nz = sigma.shape

    # The bare field, no border: the browser tapers and wraps in the shader.
    # Whole, or as its bricks that hold cloud: demovolume.write's rule.
    stored = demovolume.write(out, sigma, _write_gz)
    _say_stored(stored, sigma.nbytes)

    albedo = np.ascontiguousarray(peek(field), dtype=np.float32)
    (out / "map.bin").write_bytes(albedo.tobytes())

    bmin, bmax = _volume_aabb(field)
    # Each level at its own height (cloudyview/levels.py).
    z_levels = levels.check_box(field.z, bmin[2], bmax[2], nz)
    return {
        "schema": demovolume.SCHEMA,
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
        # What the case stands on (scene.js reads meta.surface). The spec's
        # call, like the sun.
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


# --- the shipped shares of ice and rain --------------------------------------

# The ice's share of the extinction, and the rain's, ship one value per 2 x 2 x 2
# voxels of the extinction volume, in eight bits (cloudyview/ice_share.py says why
# and how; ingest/worker.js makes the same shares for a dropped file, from the
# same sums). Each voxel's extinction and its parts are taken in float64
# with the air's density, as the worker takes them (optical.js sigmaAt), so a
# block whose two planes differ in density is weighed as the renderers weigh
# it.


def bake_shares(spec: dict, field: CloudField, meta: dict, out: Path) -> None:
    """Write ice.bin.gz and rain.bin.gz beside volume.bin.gz, those the spec has:
    each one's share per block of the extinction's voxels, the blocks counted from
    its origin. `meta` gains a block for each, and loses one, its file with it,
    that the spec no longer has: left behind, it would offer the viewer a share of
    another field.

    Same array plumbing as bake_volume — the same CloudField, hence the same
    window, crop and flips — so the blocks are the extinction's voxels by
    construction. The alignment is checked against the volume block that is
    already in meta.json rather than assumed: a share made from a
    different crop of the extinction it is of is a silent mis-registration,
    and z crops are recomputed from the source.
    """
    parts = share_parts(spec)
    for what in {"ice", "rain"} - set(parts):
        meta.pop(what, None)
        stale = out / f"{what}.bin.gz"
        if stale.exists():
            stale.unlink()
            print(f"    removed {stale.name} (this demo has no {what})")
    if not parts:
        return
    shape = tuple(int(v) for v in meta["volume"]["shape_xyz"])
    if tuple(field.lwc.shape) != shape:
        raise ValueError(
            f"{spec['id']}: this load is {field.lwc.shape} but the baked "
            f"volume is {shape} — the crops disagree, so shares from "
            "this run would be misregistered against the extinction on disk. "
            "Re-bake the volume too.")
    rho = optical_depth.air_density(field.z)
    if rho.shape != (shape[2],):
        raise ValueError(f"{spec['id']}: {rho.size} heights for {shape[2]} "
                         "levels")

    def read(i0, i1):
        # Slabbed over x by ice_share.block_sums, so the float64 field never
        # exists whole: utah-convection is 2048 x 2048 x 385.
        lwc, iwc, rwc = (
            0.0 if a is None else a[i0:i1].astype(np.float64)
            for a in (field.lwc, field.iwc, field.rwc))
        of = {"ice": (SIGMA_ICE_PREFACTOR * iwc) * rho,
              "rain": optical_depth.rain_extinction(rwc * rho)}
        total = ((SIGMA_LIQUID_PREFACTOR * lwc + SIGMA_ICE_PREFACTOR * iwc) * rho
                 + of["rain"])
        return (total, *(of[what] for what in parts))

    total, *sums = ice_share.block_sums(read, shape)
    for what, part in zip(parts, sums):
        meta[what] = _write_share(spec, what, total, part, out)


def _write_share(spec: dict, what: str, total, part, out: Path) -> dict:
    """One of bake_shares's files, from the blocks' sums, and its block of
    meta.json."""
    share = ice_share.share_of_sums(total, part)
    raw = np.ascontiguousarray(share).tobytes()
    name = f"{what}.bin.gz"
    gz_bytes = _write_gz(out / name, raw)
    with_it = float((part > 0).sum() / max(1, (total > 0).sum()))
    print(f"    {name:<13} {gz_bytes/1e6:7.1f} MB "
          f"(from {len(raw)/1e6:.1f} MB, {len(raw)/gz_bytes:.1f}x), "
          f"{list(share.shape)} values, {100*with_it:.2f}% of the cloudy blocks "
          f"carry {what}", flush=True)
    # Where a `split` case's ice came from: not a variable in the file but a
    # partition of one, by temperature. Saying so here is the only record a reader
    # of the deployed demo gets.
    split = spec.get("split")
    named = spec[what] or spec["liquid"]
    ramp = {"ice": ("t_ice", "t_liquid"), "rain": ("t_snow", "t_rain")}[what]
    return {
        "format": "r8unorm",
        "compression": "gzip",
        "file": name,
        "bytes": int(gz_bytes),
        "bytes_uncompressed": int(len(raw)),
        # The quantity, named. The viewer divides by this to recover the
        # fraction, and a bake that ever changed the scale would say so here
        # rather than tinting every cloud wrong.
        "quantity": f"{what}_extinction_fraction",
        "scale": 1.0 / ice_share.QUANT,
        # What the file is: one value per voxels_per_value^3 voxels of the
        # volume, counted from its origin, the last of an odd axis partial
        # (cloudyview/ice_share.py). The viewer allocates from these.
        "shape_xyz": [int(n) for n in share.shape],
        "voxels_per_value": ice_share.VOXELS_PER_VALUE,
        "source": Path(named[0]).name,
        "variable": named[1],
        **({"split": {"by": split["var"], **{t: split[t] for t in ramp}}}
           if split else {}),
    }


# --- the preview still ------------------------------------------------------
#
# This was a video for a while. The arithmetic killed it: a 60 s 1440p60 loop
# lands somewhere around 30-110 MB per demo, which for the FIF cascade is
# fifteen times the weight of the 1.9 MB field it is advertising. A 4K still is
# 60-370 kB and cannot judder. Motion, where it is wanted, is a slow CSS scale
# on the picture and costs nothing.

def still_size(still: dict, size) -> tuple:
    """A demo's own size wins over --size. It is given as the size the view
    was framed at, so the aspect is the framing's, and the multiplier is what
    makes it sharp on a 4K display."""
    if not still.get("size"):
        return tuple(size)
    return tuple(n * still.get("size_multiple", 2) for n in still["size"])


def write_webp(picture: np.ndarray, target: Path, quality: int) -> int:
    """`picture` ([0, 1]) as `target` (a .webp); its size in bytes.

    WebP rather than AVIF: supported everywhere WebGPU is, and an AVIF trial
    came out an order of magnitude worse than JPEG rather than better. cwebp
    writes no metadata, so there is nothing to strip."""
    with tempfile.TemporaryDirectory(prefix="soar-still-") as tmp:
        master = Path(tmp) / "still.png"
        cv.save_image(picture, str(master))
        subprocess.run(["cwebp", "-quiet", "-q", str(quality), "-m", "6",
                        str(master), "-o", str(target)], check=True)
    return target.stat().st_size


def render_still(spec: dict, out: Path, size, spp: int, quality: int) -> dict:
    """The demo in `out` as behold sees it, written there as still.webp; and
    what meta.json says of it."""
    still = spec.get("still", {})
    # Default framing looks across the sun rather than into or away from it,
    # which is where cloud sides read best. Override per demo in DEMOS.
    camera = cv.Camera(
        position=tuple(still.get("position", (0.0, 0.0, -0.999))),
        azimuth=still.get("azimuth", (spec["sun"]["azimuth"] + 130.0) % 360.0),
        elevation=still.get("elevation", 20.0), fov=still.get("fov", 100.0))
    size = still_size(still, size)
    field = demo_field(out)
    print(f"    still: {size[0]}x{size[1]}, {spp} samples a pixel, azimuth "
          f"{camera.azimuth:.2f}, elevation {camera.elevation:.2f}", flush=True)
    t0 = time.time()
    haze = scene.DEFAULT_HAZE
    result = trace_volume(
        field["volume"], camera, spp=spp, size=size,
        sun_azimuth=spec["sun"]["azimuth"],
        sun_elevation=spec["sun"]["elevation"],
        air=Air(haze_dry=haze,
                relative_humidity=scene.DEFAULT_RELATIVE_HUMIDITY),
        periodic=field["periodic"], progress=scene.progress_line())
    light = RadianceImage(result.mean, result.luminance_se, {})
    exposure = image.auto_exposure(light)
    target = out / "still.webp"
    nbytes = write_webp(image.to_image(light, exposure), target, quality)
    print(f"    {target.name} {nbytes/1e3:.0f} kB, exposure {exposure:.2f} "
          f"({time.time() - t0:.0f}s)")
    # The app opens flight at `camera`, so a click on a demo puts you where
    # its picture was taken from. The rest is how the picture was made.
    return {"file": target.name, "size": list(size), "bytes": int(nbytes),
            "camera": {"position": list(camera.position),
                       "azimuth": camera.azimuth,
                       "elevation": camera.elevation, "fov": camera.fov},
            "renderer": "behold", "spp": spp, "haze": haze,
            "exposure": exposure}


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
    meta = demovolume.read_meta(out)
    volume = meta["volume"]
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


def bake_shares_only(only) -> None:
    """--shares-only: add ice.bin.gz and rain.bin.gz to demos that are already
    baked, from an extinction that has them in it.

    The extinction volume, the minimap and the still are not touched. The index is
    not rewritten either: no row of it names these files.

    A demo whose spec carries neither is reported rather than skipped in silence —
    that is a fact about the case (DYCOMS is cloud water only), and the reader of
    the log should see which cases got nothing.
    """
    for spec in DEMOS:
        if only and spec["id"] not in only:
            continue
        out = OUT / spec["id"]
        demovolume.refuse_links(out)
        meta_path = out / "meta.json"
        print(f"\n=== {spec['id']}: {spec['title']} ===", flush=True)
        if not share_parts(spec):
            print("    no ice and no rain in the spec — nothing to bake")
            continue
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} — {spec['id']} has no extinction bake for the "
                "shares to line up with; run a full bake first")
        meta = demovolume.read_meta(out)
        t0 = time.time()
        field = load_demo(spec)
        print(f"    loaded {field.lwc.shape} in {time.time()-t0:.0f}s", flush=True)
        if "rain" in share_parts(spec) and "rain" not in meta:
            raise ValueError(
                f"{spec['id']}: the baked extinction was made without the rain; "
                "bake the volume again too")
        bake_shares(spec, field, meta, out)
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


def render_backdrop(spec: dict, size, quality: int) -> None:
    """CYBERPUNK's picture, over its field demo's baked volume."""
    demo = next((s for s in DEMOS if s["id"] == spec["field_demo"]), None)
    if demo is None:
        raise KeyError(f"{spec['id']} stands on demo '{spec['field_demo']}', "
                       "which DEMOS does not declare")
    field = demo_field(OUT / demo["id"])
    held = Held(None, True, False, volume=field["volume"])
    world = city_camera_world(spec["camera_city_m"], spec["city_offset"])
    print(f"    over {demo['id']}'s bake; city camera "
          f"{tuple(spec['camera_city_m'])} m is world "
          f"({world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}) m", flush=True)
    still = spec["still"]
    size = still_size(still, size)

    def view(size, exposure=1.0):
        return ViewState(
            camera_position=list(world), azimuth=still["azimuth"],
            elevation=still["elevation"], fov=still["fov"], output_size=size,
            render_size=size, sun_azimuth=spec["sun"]["azimuth"],
            sun_elevation=spec["sun"]["elevation"], exposure=exposure,
            scene_time=spec["scene_time"])
    offset = spec["city_offset"]
    t0 = time.time()
    exposure = image.metered(
        render_night(held, view((size[0] // 8, size[1] // 8)),
                     city_offset=offset, linear=True),
        image.DEFAULT_WHITE_POINT)
    spec["out"].parent.mkdir(parents=True, exist_ok=True)
    nbytes = write_webp(
        render_night(held, view(size, exposure), city_offset=offset),
        spec["out"], quality)
    print(f"    {spec['out'].name} {size[0]}x{size[1]}, {nbytes/1e3:.0f} kB, "
          f"exposure {exposure:.2f} ({time.time() - t0:.0f}s)")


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
    ap.add_argument("--skip-shares", action="store_true",
                    help="leave the shares of ice and rain alone")
    ap.add_argument("--shares-only", action="store_true",
                    help="bake ONLY the shares of ice and rain, writing their "
                         "blocks into the existing meta.json and touching "
                         "nothing else on disk")
    ap.add_argument("--size", type=int, nargs=2, default=[3840, 2160],
                    help="still resolution (default 4K)")
    ap.add_argument("--spp", type=int, default=512,
                    help="a still's samples a pixel (default 512)")
    ap.add_argument("--quality", type=int, default=82,
                    help="WebP quality (default 82)")
    ap.add_argument("--out", type=Path, default=OUT,
                    help=f"the demo set to write (default {OUT}, the "
                         "site's, through the symlink): a scratch set for a "
                         "trial. --shares-only reads the meta.json already there")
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

    if args.shares_only:
        if args.skip_shares:
            ap.error("--shares-only --skip-shares asks for nothing")
        bake_shares_only(args.only)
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
        # Only when a product needs it: the source files are not in the repo,
        # and neither a still nor a one-word edit to a card needs them.
        field = None
        wants_shares = bool(share_parts(spec)) and not args.skip_shares
        if wants_shares or not args.skip_volume:
            t0 = time.time()
            field = load_demo(spec)
            print(f"    loaded {field.lwc.shape}"
                  f"{''.join(f' + {what}' for what in share_parts(spec))} "
                  f"in {time.time()-t0:.0f}s", flush=True)

        meta_path = out / "meta.json"
        # What a full bake keeps of the demo already there; anything less needs
        # one of today's format to add to.
        meta = {}
        if meta_path.exists() and (args.skip_volume or args.skip_still
                                   or args.skip_shares):
            meta = demovolume.read_meta(out)
        if not args.skip_volume:
            previous_still = meta.get("still")
            previous = {what: meta.get(what) for what in share_parts(spec)}
            meta = bake_volume(spec, field, out)
            # bake_volume writes the meta from scratch, which drops the still
            # block. still.webp is on disk either way, and the landing page
            # opens flight on the camera that block names, so carry it over
            # rather than silently shipping a demo that starts nowhere.
            if args.skip_still and previous_still is not None:
                meta["still"] = previous_still
            # Same for the ice's and rain's blocks, and with a sharper edge: a
            # re-baked extinction volume and kept shares are only aligned if the
            # crop came out the same, so carrying them over is allowed ONLY
            # when the shape still matches what is on disk.
            for what, block in previous.items() if args.skip_shares else ():
                wanted = list(ice_share.coarse_shape(
                    meta["volume"]["shape_xyz"]))
                if block is None or block["shape_xyz"] != wanted:
                    raise ValueError(
                        f"{spec['id']}: --skip-shares would keep a share of {what} "
                        f"of {block and block['shape_xyz']} beside a freshly baked "
                        f"{meta['volume']['shape_xyz']} field, whose shares are "
                        f"{wanted}. Re-bake them too.")
                meta[what] = block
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
        if not args.skip_shares:
            bake_shares(spec, field, meta, out)
        del field
        meta_path.write_text(json.dumps(meta, indent=1))
        if not args.skip_still:
            # Of the files as they now are.
            meta["still"] = render_still(spec, out, args.size, args.spp,
                                         args.quality)
            meta_path.write_text(json.dumps(meta, indent=1))

    # Always from disk, never from this run: a partial bake and a full one
    # then write the same file, and there is no merge step to get wrong.
    write_index(strict=False)

    # Last, so it stands on this run's bake of its field demo if there was
    # one. It is a still and nothing else, so --skip-still skips it.
    if not args.skip_still and (not args.only or CYBERPUNK["id"] in args.only):
        print(f"\n=== {CYBERPUNK['id']}: {CYBERPUNK['title']} ===", flush=True)
        render_backdrop(CYBERPUNK, args.size, args.quality)


if __name__ == "__main__":
    main()
