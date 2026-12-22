"""What the upload path recognizes, and what it refuses to guess.

Two failures met in one morning are what this pins.

The first: a SAM file whose dimensions are `(zt, yt, xt)` — cell centres, the
spelling SAM has always used — died on "Could not tell which dimensions are x,
y and z … Recognized names are x, lon, …". The list had the bare letters and
nothing else. So the name table now carries the t/s/h/c-suffixed spellings and
WRF's west_east/south_north/bottom_top, and behind the names there is a second
rule that reads the coordinate variables' own `axis`, `standard_name` and
units attributes, and behind THAT a positional last resort.

The second is the reason the positional rule is not simply a fix: a field
loaded with x and z swapped renders a completely plausible cloud, and nothing
downstream notices. So position is allowed only when nothing else said
anything at all, and when it fires it must report itself — `assumptions` is
what the load toast states on screen. A silent positional guess would be worse
than the error it replaces.

The third thing here is the variable chooser, which was rebuilt on 2026-08-22
after a UCLA file made the old shape untenable. It used to encode judgements
about names — `QN` was flagged as SAM's total condensate and forced a
question, two plausible candidates forced a question — while a file whose
variables matched no list at all could not be opened to ask anything. That is
backwards: inference either succeeds or it does not, and the case that needs a
question is precisely the one it could not handle. So there are no special
cases now. A name in the list is taken silently, first hit wins, and a miss
raises a chooser offering EVERY three-dimensional variable in the group —
which is the only thing that helps when the water is called `clw` and the ice
is called `ice`.

The fourth is the timestep. A file of several was refused outright; it is a
question, and the answer has to reach the read, where index 0 was hardcoded.

Driven under node against stub handles shaped like h5wasm's, because
netcdf.js is deliberately pure — no DOM, no wasm, no WebGPU. Skips only
without node.
"""

import json
import os
import shutil
import subprocess
import textwrap

import pytest

from tests.conftest import REPO

NETCDF_JS = REPO / "web" / "soar" / "ingest" / "netcdf.js"
ZCROP_JS = REPO / "web" / "soar" / "zcrop.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not NETCDF_JS.exists(),
    reason="needs node and web/soar/ingest/netcdf.js")


_JS = textwrap.dedent("""
    import {
      resolveSpatialDims, describeGroup, listVariables,
      axisFromAttrs, assertSameGrid, assertAscendingCoordinate,
      fillMatcher, decoderFor, unitsMultiplier,
    } from "%s";
    import { occupiedBand } from "%s";

    // --- an h5wasm-shaped stand-in ----------------------------------------
    //
    // Only the surface netcdf.js actually touches: keys(), get(), shape,
    // attrs, and get_attached_scales(axis) for the dimension scales netCDF-4
    // writes. Values are never read here — nothing under test reads field
    // data, which is the point of keeping netcdf.js pure.
    const dataset = (shape, dims, attrs = {}) => ({
      shape, attrs,
      get_attached_scales: (axis) => (dims[axis] ? [dims[axis]] : []),
      metadata: { chunks: null }, filters: [], dtype: "<f4",
    });
    const coord = (n, attrs = {}) => ({
      shape: [n], attrs, value: Float64Array.from({ length: n }, (_, i) => i * 10),
      get_attached_scales: () => [],
    });
    const group = (entries) => ({
      keys: () => Object.keys(entries),
      get: (k) => entries[k],
      type: "Group",
    });

    const out = {};
    const attempt = (fn) => {
      try { return { ok: true, value: fn() }; }
      catch (err) {
        return { ok: false, message: String(err.message || err),
                 axisChoice: err.axisChoice ?? null };
      }
    };

    // 1. SAM cell centres: (zt, yt, xt). The exact failure from 2026-08-22.
    out.samCentres = attempt(() => {
      const r = resolveSpatialDims(["zt", "yt", "xt"], [96, 512, 512]);
      return {
        axes: { x: r.resolved.x.name, y: r.resolved.y.name,
                z: r.resolved.z.name },
        storage: { x: r.resolved.x.axis, y: r.resolved.y.axis,
                   z: r.resolved.z.axis },
        assumptions: r.assumptions,
      };
    });

    // 2. The other spellings, each with the sizes distinct so a wrong
    // assignment cannot hide behind a cubic grid.
    out.spellings = {};
    for (const [label, names] of Object.entries({
      edges: ["zs", "ys", "xs"],
      cm1: ["zh", "yh", "xh"],
      centred_c: ["zc", "yc", "xc"],
      wrf: ["bottom_top", "south_north", "west_east"],
      wrfStag: ["bottom_top_stag", "south_north_stag", "west_east_stag"],
      upper: ["ZT", "YT", "XT"],
      geographic: ["lev", "lat", "lon"],
    })) {
      out.spellings[label] = attempt(() => {
        const r = resolveSpatialDims(names, [96, 256, 512]);
        return { x: r.resolved.x.size, y: r.resolved.y.size,
                 z: r.resolved.z.size, assumptions: r.assumptions };
      });
    }

    // 3. Metadata, when the names say nothing. `axis` beats standard_name
    // beats units, and a units rule that would hand one axis to two
    // dimensions is declined rather than resolved by whoever came first.
    out.byAxisAttr = attempt(() => {
      const hints = {
        0: axisFromAttrs({ axis: "Z" }),
        1: axisFromAttrs({ standard_name: "latitude" }),
        2: axisFromAttrs({ units: "degrees_east" }),
      };
      const r = resolveSpatialDims(["dim_a", "dim_b", "dim_c"],
                                   [96, 256, 512], { hints });
      return { x: r.resolved.x.name, y: r.resolved.y.name,
               z: r.resolved.z.name, assumptions: r.assumptions };
    });
    // Three axes all in metres: the units rule matches all three for z, so
    // it declines outright rather than giving z to the first. Nothing is
    // left claimed, so this lands on the positional rule below — which is
    // the right answer (metres on all three says nothing about order) and
    // is stated.
    out.unitsAmbiguous = attempt(() => {
      const r = resolveSpatialDims(
        ["a", "b", "c"], [96, 256, 512],
        { hints: { 0: axisFromAttrs({ units: "m" }),
                   1: axisFromAttrs({ units: "m" }),
                   2: axisFromAttrs({ units: "m" }) } });
      return { x: r.resolved.x.size, y: r.resolved.y.size,
               z: r.resolved.z.size, assumptions: r.assumptions };
    });

    // 4. Positional last resort — allowed, and never silent.
    out.positional = attempt(() => {
      const r = resolveSpatialDims(["phony", "bogus", "nonsense"],
                                   [96, 256, 512]);
      return { x: r.resolved.x.size, y: r.resolved.y.size,
               z: r.resolved.z.size, assumptions: r.assumptions };
    });

    // 5. A partial match must NOT be finished off positionally: one named
    // axis plus two unknowns is a question, and the question carries the
    // dimensions the manual panel is built from.
    out.partial = attempt(() => resolveSpatialDims(
      ["zt", "bogus", "nonsense"], [96, 256, 512]));

    // 6. The manual assignment itself.
    out.override = attempt(() => {
      const r = resolveSpatialDims(["a", "b", "c"], [96, 256, 512],
                                   { override: { x: 0, y: 1, z: 2 } });
      return { x: r.resolved.x.size, y: r.resolved.y.size,
               z: r.resolved.z.size, assumptions: r.assumptions };
    });
    out.overrideReused = attempt(() => resolveSpatialDims(
      ["a", "b", "c"], [96, 256, 512], { override: { x: 0, y: 0, z: 2 } }));

    // --- the variable chooser ---------------------------------------------

    const dims = { 0: "zt", 1: "yt", 2: "xt" };
    const axesOf = (g) => ({ zt: coord(96), yt: coord(256), xt: coord(512),
                             ...g });

    // Inference succeeds on both roles: no question, whatever else the file
    // carries. The regression that matters most — an ordinary file must not
    // have acquired a panel between it and the sky.
    const plain = group(axesOf({
      qc: dataset([96, 256, 512], dims, { units: "g/kg" }),
      qi: dataset([96, 256, 512], dims, { units: "g/kg" }),
    }));
    out.plain = attempt(() => {
      const d = describeGroup(plain, "");
      return { liquidVar: d.liquidVar, iceVar: d.iceVar,
               needsLiquidChoice: d.needsLiquidChoice,
               needsIceChoice: d.needsIceChoice,
               needsTimestepChoice: d.needsTimestepChoice,
               shape: d.shape, assumptions: d.assumptions };
    });

    // QN is SAM's TOTAL condensate, water and ice together, so it is not in
    // the liquid list at all. A run whose only condensate is QN asks, and
    // offers QN among the answers.
    const qn = group(axesOf({
      QN: dataset([96, 256, 512], dims, { units: "g/kg" }),
    }));
    out.qnNotInferred = attempt(() => {
      const d = describeGroup(qn, "");
      return { liquidVar: d.liquidVar,
               needsLiquidChoice: d.needsLiquidChoice,
               variables: d.variables.map((v) => v.name) };
    });
    // And it can still be chosen, by someone who knows their own run.
    out.qnChosen = attempt(() => {
      const d = describeGroup(qn, "", { liquidVar: "QN", iceVar: null });
      return { liquidVar: d.liquidVar,
               needsLiquidChoice: d.needsLiquidChoice };
    });

    // First hit in list order wins when several names match. `qc` precedes
    // `ql`, and that is the whole rule — no question, no ranking.
    const several = group(axesOf({
      ql: dataset([96, 256, 512], dims, { units: "g/kg" }),
      qc: dataset([96, 256, 512], dims, { units: "g/kg" }),
    }));
    out.firstHitWins = attempt(() => {
      const d = describeGroup(several, "");
      return { liquidVar: d.liquidVar,
               needsLiquidChoice: d.needsLiquidChoice };
    });

    // Nothing recognizable at all: a file of temperature. The old code threw
    // here (and, for a netCDF-3 file, threw out of libhdf5 with "error -
    // name not defined!"). It is a question now, and the question offers
    // EVERY 3-D variable rather than only names the lists know.
    const unnamed = group(axesOf({
      ta: dataset([96, 256, 512], dims, { units: "K" }),
      hus: dataset([96, 256, 512], dims, { units: "kg/kg" }),
    }));
    out.nothingInferred = attempt(() => {
      const d = describeGroup(unnamed, "");
      return { liquidVar: d.liquidVar,
               needsLiquidChoice: d.needsLiquidChoice,
               variables: d.variables.map((v) => v.name) };
    });
    // Answered, and the answer is a name no condensate list contains.
    out.unnamedAnswered = attempt(() => {
      const d = describeGroup(unnamed, "", { liquidVar: "hus", iceVar: null });
      return { liquidVar: d.liquidVar, iceVar: d.iceVar,
               needsLiquidChoice: d.needsLiquidChoice,
               needsIceChoice: d.needsIceChoice, shape: d.shape };
    });

    // Liquid inferred, ice not: the ice question, on its own.
    const warm = group(axesOf({
      clw: dataset([96, 256, 512], dims, { units: "kg/kg" }),
    }));
    out.iceAsked = attempt(() => {
      const d = describeGroup(warm, "");
      return { liquidVar: d.liquidVar, iceVar: d.iceVar,
               needsIceChoice: d.needsIceChoice,
               variables: d.variables.map((v) => v.name) };
    });
    // "No ice" is a real answer, not an absent one, and stops the asking.
    out.iceAnswered = attempt(() => {
      const d = describeGroup(warm, "", { iceVar: null });
      return { iceVar: d.iceVar, needsIceChoice: d.needsIceChoice };
    });

    // Only volumes are on offer: a 1-D profile and a (time, y, x) slice are
    // not fields however they are named.
    out.listing = attempt(() => listVariables(group(axesOf({
      qc: dataset([96, 256, 512], dims, { units: "g/kg" }),
      slice: dataset([1, 256, 512], { 0: "time", 1: "yt", 2: "xt" }),
      profile: coord(96),
    }))).map((v) => v.name));

    // --- which variable the coordinates come from -------------------------

    // netCDF-4's placeholder for a dimension with no coordinate variable.
    const PHONY = {
      NAME: "This is a netCDF dimension but not a netCDF variable.      512",
    };
    // `dim` is the dimension the variable is attached to, as a dimension
    // scale — what the last-resort sweep now requires (a variable with none
    // recorded is not adopted for an axis it merely matches in length).
    const scaled = (n, factor, attrs = {}, dim = null) => ({
      shape: [n], attrs,
      value: Float64Array.from({ length: n }, (_, i) => i * factor),
      get_attached_scales: () => (dim ? [dim] : []),
    });

    // CM1: fields are dimensioned (nk, nj, ni) and every one of those has a
    // placeholder of the right length beside the real coordinate. Taking the
    // placeholder gave three all-zero axes and a zero-size domain.
    out.phonyScales = attempt(() => {
      const d = describeGroup(group({
        ni: coord(512, PHONY), nj: coord(256, PHONY), nk: coord(96, PHONY),
        x: scaled(512, 3000, { units: "m" }),
        y: scaled(256, 3000, { units: "m" }),
        z: scaled(96, 400, { units: "m" }),
        clw: dataset([96, 256, 512], { 0: "nk", 1: "nj", 2: "ni" },
                     { units: "g/g" }),
      }), "");
      return { coordNames: d.coordNames, xEnd: d.coords.x[511],
               assumptions: d.assumptions };
    });

    // UM: the dimension's own coordinate is dimensionless hybrid height, and
    // the metres are in a variable beside it.
    out.dimensionlessVertical = attempt(() => {
      const d = describeGroup(group({
        x: scaled(512, 3000, { units: "m" }),
        y: scaled(256, 3000, { units: "m" }),
        rholev_eta_rho: scaled(96, 0.01),
        rholev_zsea_rho: scaled(96, 400, { units: "m" }, "rholev_eta_rho"),
        clw: dataset([96, 256, 512],
                     { 0: "rholev_eta_rho", 1: "y", 2: "x" }, { units: "g/g" }),
      }), "");
      return { coordNames: d.coordNames, zEnd: d.coords.z[95],
               assumptions: d.assumptions };
    });

    // ICON RCEMIP: lon/lat in degrees on a reduced-radius planet, height a
    // bare level index. NOTHING is a length, and using the numbers anyway
    // built a "360 m" wide domain taller than it was deep — which reads on
    // screen as axes swapped (Thomas, 2026-08-31). A dead end, said out
    // loud, not a box with nonsense proportions.
    out.nothingIsALength = attempt(() => {
      const d = describeGroup(group({
        lon: scaled(512, 0.7, { units: "degrees_east" }),
        lat: scaled(256, 0.08, { units: "degrees_north" }),
        height: scaled(96, 1),
        clw: dataset([96, 256, 512], { 0: "height", 1: "lat", 2: "lon" },
                     { units: "kg/kg" }),
      }), "");
      return { coordNames: d.coordNames, coords: d.coords,
               needsGridSpacing: d.needsGridSpacing,
               gridSpacingNeeded: d.gridSpacingNeeded };
    });

    // A length is a length; the numbers just are not metres yet.
    out.kilometres = attempt(() => {
      const d = describeGroup(group({
        x: scaled(512, 3, { units: "km" }),
        y: scaled(256, 3, { units: "km" }),
        z: scaled(96, 0.4, { units: "km" }),
        qc: dataset([96, 256, 512], { 0: "z", 1: "y", 2: "x" },
                    { units: "g/kg" }),
      }), "");
      return { xEnd: d.coords.x[511], zEnd: d.coords.z[95],
               assumptions: d.assumptions };
    });

    // --- the timestep -----------------------------------------------------

    const tdims = { 0: "time", 1: "zt", 2: "yt", 3: "xt" };
    const stepped = group({
      time: coord(3), zt: coord(96), yt: coord(256), xt: coord(512),
      qc: dataset([3, 96, 256, 512], tdims, { units: "g/kg" }),
    });
    out.multiStep = attempt(() => {
      const d = describeGroup(stepped, "");
      return { needsTimestepChoice: d.needsTimestepChoice,
               timeDim: d.timeDim, timestep: d.timestep,
               timeSelect: d.timeSelect, shape: d.shape };
    });
    out.stepChosen = attempt(() => {
      const d = describeGroup(stepped, "", { timestep: 2 });
      return { needsTimestepChoice: d.needsTimestepChoice,
               timestep: d.timestep, timeSelect: d.timeSelect };
    });
    out.stepOutOfRange = attempt(() => describeGroup(stepped, "",
                                                    { timestep: 3 }));
    // One step is not a question.
    out.singleStep = attempt(() => {
      const d = describeGroup(group({
        time: coord(1), zt: coord(96), yt: coord(256), xt: coord(512),
        qc: dataset([1, 96, 256, 512], tdims, { units: "g/kg" }),
      }), "");
      return { needsTimestepChoice: d.needsTimestepChoice,
               timeSelect: d.timeSelect };
    });

    // --- the attached ice file's grid check -------------------------------

    const grid = {
      shape: [512, 256, 96], storageShape: [96, 256, 512],
      storageAxis: { x: 2, y: 1, z: 0 }, droppedAxes: [], timestep: 0,
      coords: { x: [0, 10, 20], y: [0, 10, 20], z: [0, 10, 20] },
    };
    out.stepMismatch = attempt(() => assertSameGrid(
      grid, { ...grid, timestep: 1 }, "ice.nc"));
    out.sameGrid = attempt(() => {
      assertSameGrid(grid, { ...grid }, "ice.nc"); return true;
    });
    out.shapeMismatch = attempt(() => assertSameGrid(
      grid, { ...grid, shape: [512, 256, 97] }, "ice.nc"));
    out.coordMismatch = attempt(() => assertSameGrid(
      grid, { ...grid, coords: { ...grid.coords, z: [0, 10, 21] } },
      "ice.nc"));

    // --- coordinate units nothing recognizes -------------------------------

    // "m AGL" is not in the length table and not a recognized non-length
    // either, and no units at all say nothing: both are a QUESTION, same
    // shape as the condensate one, answered axis by axis.
    const oddUnits = (attrs) => group({
      x: scaled(512, 3000, { units: "m" }),
      y: scaled(256, 3000, { units: "m" }),
      z: scaled(96, 400, attrs),
      qc: dataset([96, 256, 512], { 0: "z", 1: "y", 2: "x" },
                  { units: "g/kg" }),
    });
    out.coordUnitsAsked = attempt(() => {
      const d = describeGroup(oddUnits({ units: "m AGL" }), "");
      return { needsCoordUnitsChoice: d.needsCoordUnitsChoice,
               needed: d.coordUnitsNeeded };
    });
    for (const [name, attrs] of [["None", {}], ["Blank", { units: " " }]]) {
      out[`coordUnits${name}`] = attempt(() => {
        const d = describeGroup(oddUnits(attrs), "");
        return { needsCoordUnitsChoice: d.needsCoordUnitsChoice,
                 needed: d.coordUnitsNeeded, assumptions: d.assumptions };
      });
    }
    // Answered with "these are level numbers", which is no length: the
    // spacing is what is missing then, and it places the axis.
    out.coordUnitsLevels = attempt(() => {
      const d = describeGroup(oddUnits({}), "", { coordUnits: { z: "levels" } });
      return { needsCoordUnitsChoice: d.needsCoordUnitsChoice,
               needsGridSpacing: d.needsGridSpacing, needed: d.gridSpacingNeeded };
    });
    out.coordUnitsLevelsSpaced = attempt(() => {
      const d = describeGroup(oddUnits({}), "", {
        coordUnits: { z: "levels" }, gridSpacing: { z: 40 }, zFirst: "bottom" });
      return { z: d.coords.z.slice(0, 2), xEnd: d.coords.x[511],
               name: d.coordNames.z };
    });
    // A spacing answered for the water's file, met by an ice file whose z
    // says nothing of its units: it places both.
    out.coordUnitsNoneSpaced = attempt(() => describeGroup(oddUnits({}), "", {
      gridSpacing: { z: 40 }, zFirst: "bottom" }).coords.z[0]);
    out.coordUnitsAnswered = attempt(() => {
      const d = describeGroup(oddUnits({ units: "m AGL" }), "",
                              { coordUnits: { z: "km" } });
      return { needsCoordUnitsChoice: d.needsCoordUnitsChoice,
               zEnd: d.coords.z[95], xEnd: d.coords.x[511],
               assumptions: d.assumptions };
    });
    // A recognized NON-length still refuses hard — a level index answers
    // the question wrongly whichever of m and km is picked.
    out.coordUnitsLevelIndex = attempt(() =>
      describeGroup(oddUnits({ units: "level" }), ""));

    // --- the last-resort sweep needs the axis's own dimension --------------

    // Cubic grid, no variable named like z or zt: the sweep used to adopt
    // ANY 1-D variable of matching length in key order, so `stray` (attached
    // to xt) became the z coordinate with no note. It must take `zvals`
    // (attached to zt) and say so.
    out.sweepAssociation = attempt(() => {
      const d = describeGroup(group({
        stray: scaled(96, 5, { units: "m" }, "xt"),
        zvals: scaled(96, 400, { units: "m" }, "zt"),
        xt: scaled(96, 100, { units: "m" }),
        yt: scaled(96, 100, { units: "m" }),
        qc: dataset([96, 96, 96], { 0: "zt", 1: "yt", 2: "xt" },
                    { units: "g/kg" }),
      }), "");
      return { coordNames: d.coordNames, zEnd: d.coords.z[95],
               assumptions: d.assumptions };
    });
    // With no associated variable at all the axis is a refusal, not a grab
    // of whatever 1-D array is the right length.
    out.sweepNothingAssociated = attempt(() => describeGroup(group({
      stray: scaled(96, 5, { units: "m" }, "xt"),
      xt: scaled(96, 100, { units: "m" }),
      yt: scaled(96, 100, { units: "m" }),
      qc: dataset([96, 96, 96], { 0: "zt", 1: "yt", 2: "xt" },
                  { units: "g/kg" }),
    }), ""));

    // --- scale_factor/add_offset on coordinates ----------------------------

    out.packedCoords = attempt(() => {
      const d = describeGroup(group({
        x: scaled(512, 3000, { units: "m" }),
        y: scaled(256, 3000, { units: "m" }),
        z: scaled(96, 1, { units: "m", scale_factor: 400, add_offset: 50 }),
        qc: dataset([96, 256, 512], { 0: "z", 1: "y", 2: "x" },
                    { units: "g/kg" }),
      }), "");
      return { zFirst: d.coords.z[0], zEnd: d.coords.z[95] };
    });

    // --- CF dimensionless "1" is a question --------------------------------

    out.unitsOne = attempt(() => {
      const d = describeGroup(group(axesOf({
        qc: dataset([96, 256, 512], dims, { units: "1" }),
      })), "");
      return { unitsKnown: d.unitsKnown, units: d.units };
    });
    out.unitsOneMultiplier = attempt(() => ({
      bare: unitsMultiplier("1"), padded: unitsMultiplier(" 1 "),
      sam: unitsMultiplier(""),
    }));

    // --- monotonicity ------------------------------------------------------

    out.monotonic = {
      folded: attempt(() => assertAscendingCoordinate([0, 10, 5], "z", "zt")),
      repeated: attempt(() =>
        assertAscendingCoordinate([0, 10, 10], "y", "yt")),
      nonFinite: attempt(() =>
        assertAscendingCoordinate([0, NaN, 20], "x", "xt")),
      ascending: attempt(() => {
        assertAscendingCoordinate([0, 10, 20], "x", "xt"); return true;
      }),
    };

    // --- fill values -------------------------------------------------------

    out.fills = attempt(() => {
      const m = fillMatcher({ _FillValue: -9999 });
      const nanM = fillMatcher({ _FillValue: NaN });
      const dec = decoderFor({ scale_factor: 2, add_offset: 1,
                               _FillValue: -9999 });
      return {
        matchesFill: m(-9999), missesData: m(3),
        // The NaN-valued _FillValue attribute that `v === fill` never hit.
        nanMatches: nanM(NaN), nanMissesFinite: nanM(3),
        noneIsNull: fillMatcher({}) === null,
        decoded: dec(4),
        // Fills are the read's business, not the decoder's: the raw value
        // scales through so the read can zero it from the RAW match.
        fillDecodedFinite: Number.isFinite(dec(-9999)),
      };
    });

    // --- the z-crop's minimum band -----------------------------------------

    out.zcropTop = attempt(() => occupiedBand(Uint8Array.from([0, 0, 1])));
    out.zcropBottom = attempt(() => occupiedBand(Uint8Array.from([1, 0, 0])));
    out.zcropMiddle = attempt(() => occupiedBand(Uint8Array.from([0, 1, 0])));

    process.stdout.write(JSON.stringify(out));
""") % (NETCDF_JS.as_posix(), ZCROP_JS.as_posix())


@pytest.fixture(scope="module")
def result():
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _JS],
        capture_output=True, text=True, cwd=REPO, env={**os.environ})
    if proc.returncode != 0:
        pytest.fail(f"node failed:\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout)


# --- names ------------------------------------------------------------------

def test_sam_cell_centre_dimensions_resolve(result):
    """(zt, yt, xt) — the file that produced the error report."""
    got = result["samCentres"]
    assert got["ok"], got.get("message")
    assert got["value"]["axes"] == {"x": "xt", "y": "yt", "z": "zt"}
    # And onto the right storage axes: netCDF's slowest axis is z here.
    assert got["value"]["storage"] == {"x": 2, "y": 1, "z": 0}


def test_a_named_match_assumes_nothing(result):
    """Nothing to state on screen when the file named its own axes."""
    assert result["samCentres"]["value"]["assumptions"] == []


@pytest.mark.parametrize("label", ["edges", "cm1", "centred_c", "wrf",
                                   "wrfStag", "upper", "geographic"])
def test_the_other_spellings_resolve_by_name(result, label):
    got = result["spellings"][label]
    assert got["ok"], got.get("message")
    # Sizes, not names: a wrong assignment on a 96/256/512 grid shows up here
    # and could not on a cubic one.
    assert got["value"]["x"] == 512
    assert got["value"]["y"] == 256
    assert got["value"]["z"] == 96
    assert got["value"]["assumptions"] == []


# --- coordinate metadata ----------------------------------------------------

def test_metadata_resolves_axes_that_names_could_not(result):
    got = result["byAxisAttr"]
    assert got["ok"], got.get("message")
    assert got["value"]["z"] == "dim_a"      # axis = "Z"
    assert got["value"]["y"] == "dim_b"      # standard_name = latitude
    assert got["value"]["x"] == "dim_c"      # units = degrees_east
    # Stated, all three: a metadata match is still a rule the user did not
    # write down, and the toast says which rule fired.
    assert len(got["value"]["assumptions"]) == 3


def test_three_dimensions_all_in_metres_is_not_a_race(result):
    """The weak rule declines rather than handing z to whichever came first.

    Nothing is then claimed, so this reaches the positional rule — correctly:
    "all three are in metres" says nothing whatever about their order, and
    C order is the convention. What it must not do is silently call the first
    one z because it was first."""
    got = result["unitsAmbiguous"]
    assert got["ok"], got.get("message")
    assert got["value"]["z"] == 96 and got["value"]["x"] == 512
    assert len(got["value"]["assumptions"]) == 1
    assert "by position" in got["value"]["assumptions"][0]


# --- position ---------------------------------------------------------------

def test_position_is_the_last_resort_and_is_c_order(result):
    got = result["positional"]
    assert got["ok"], got.get("message")
    assert got["value"]["z"] == 96
    assert got["value"]["y"] == 256
    assert got["value"]["x"] == 512


def test_a_positional_guess_is_always_stated(result):
    """The whole licence for guessing. Silence here would be the bug."""
    said = result["positional"]["value"]["assumptions"]
    assert len(said) == 1
    assert "by position" in said[0]
    assert "phony, bogus, nonsense" in said[0]


def test_a_partly_named_file_asks_instead_of_filling_in_by_position(result):
    """C order is a claim about the whole tuple; applying it to leftovers is
    a coin toss wearing a convention's name."""
    got = result["partial"]
    assert got["ok"] is False
    assert got["axisChoice"] is not None
    assert "x, y" in got["message"]


def test_the_failure_carries_what_the_manual_panel_needs(result):
    dims = result["partial"]["axisChoice"]["dims"]
    assert [d["name"] for d in dims] == ["zt", "bogus", "nonsense"]
    assert [d["size"] for d in dims] == [96, 256, 512]
    assert [d["axis"] for d in dims] == [0, 1, 2]


# --- manual assignment ------------------------------------------------------

def test_a_manual_assignment_is_taken_exactly(result):
    got = result["override"]
    assert got["ok"], got.get("message")
    assert got["value"] == {"x": 96, "y": 256, "z": 512, "assumptions": []}


def test_one_dimension_cannot_be_two_axes(result):
    got = result["overrideReused"]
    assert got["ok"] is False
    assert "more than one" in got["message"]


# --- inference, and the question when it misses ------------------------------

def test_an_ordinary_file_asks_nothing(result):
    """The regression that matters most: a file whose names both infer must
    not have acquired a panel between it and the sky."""
    got = result["plain"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] == "qc"
    assert got["value"]["iceVar"] == "qi"
    assert got["value"]["needsLiquidChoice"] is False
    assert got["value"]["needsIceChoice"] is False
    assert got["value"]["needsTimestepChoice"] is False
    assert got["value"]["shape"] == [512, 256, 96]
    assert got["value"]["assumptions"] == []


def test_qn_is_not_a_liquid_name(result):
    """SAM's QN is water and ice together, so it is not the liquid variable.
    It was in the list with a special case bolted on to force a question;
    both are gone, which is the same intent said once."""
    got = result["qnNotInferred"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] is None
    assert got["value"]["needsLiquidChoice"] is True
    # Absent from the list is not absent from the offer.
    assert got["value"]["variables"] == ["QN"]


def test_qn_can_still_be_chosen(result):
    got = result["qnChosen"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] == "QN"
    assert got["value"]["needsLiquidChoice"] is False


def test_several_matching_names_take_the_first_in_list_order(result):
    """Two plausible readings used to be a question. Inference succeeding is
    not a failure, so it does not ask."""
    got = result["firstHitWins"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] == "qc"
    assert got["value"]["needsLiquidChoice"] is False


def test_nothing_recognizable_is_a_question_offering_every_volume(result):
    """The ta case. Not an error, and not limited to names the lists know."""
    got = result["nothingInferred"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] is None
    assert got["value"]["needsLiquidChoice"] is True
    assert got["value"]["variables"] == ["ta", "hus"]


def test_a_variable_no_list_contains_can_be_chosen(result):
    got = result["unnamedAnswered"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] == "hus"
    assert got["value"]["iceVar"] is None
    assert got["value"]["needsLiquidChoice"] is False
    assert got["value"]["needsIceChoice"] is False
    assert got["value"]["shape"] == [512, 256, 96]


def test_liquid_inferred_but_ice_not_asks_only_about_ice(result):
    """The example: 'Inferred liquid condensate as clw. Could not infer
    ice condensate variable. Which variable is ice?'"""
    got = result["iceAsked"]
    assert got["ok"], got.get("message")
    assert got["value"]["liquidVar"] == "clw"
    assert got["value"]["iceVar"] is None
    assert got["value"]["needsIceChoice"] is True
    assert got["value"]["variables"] == ["clw"]


def test_no_ice_is_an_answer_not_an_absence(result):
    got = result["iceAnswered"]
    assert got["ok"], got.get("message")
    assert got["value"]["iceVar"] is None
    assert got["value"]["needsIceChoice"] is False


def test_only_volumes_are_offered(result):
    """A 1-D profile and a (time, y, x) slice are not fields."""
    got = result["listing"]
    assert got["ok"], got.get("message")
    assert got["value"] == ["qc"]


# --- which variable the coordinates come from --------------------------------

def test_placeholder_dimension_scales_are_not_coordinates(result):
    """CM1: ni/nj/nk are netCDF-4 placeholders, all zeros, sitting beside the
    real x/y/z. Taking them gave a zero-size domain — an empty sky with no
    ocean in it."""
    got = result["phonyScales"]
    assert got["ok"], got.get("message")
    assert got["value"]["coordNames"] == {"x": "x", "y": "y", "z": "z"}
    assert got["value"]["xEnd"] == 511 * 3000
    # Nothing was overridden, only skipped: there is nothing to report.
    assert got["value"]["assumptions"] == []


def test_a_dimensionless_vertical_loses_to_one_in_metres(result):
    """UM: rholev_eta_rho runs 0 to 1, so the domain came out 0.99 m tall."""
    got = result["dimensionlessVertical"]
    assert got["ok"], got.get("message")
    assert got["value"]["coordNames"]["z"] == "rholev_zsea_rho"
    assert got["value"]["zEnd"] == 95 * 400
    assert "rholev_zsea_rho" in got["value"]["assumptions"][0]


def test_kilometres_are_converted_and_said_so(result):
    got = result["kilometres"]
    assert got["ok"], got.get("message")
    assert got["value"]["xEnd"] == 511 * 3 * 1000
    assert got["value"]["zEnd"] == 95 * 0.4 * 1000
    assert len(got["value"]["assumptions"]) == 3


def test_declared_non_length_coordinates_are_refused(result):
    """ICON's degrees and level indices: never a nonsense box. Since
    2026-09-23 the refusal is the grid-spacing question rather than an
    error — no coordinates, nothing placed, until a spacing is stated (see
    tests/library/test_load.py for the answer's side)."""
    got = result["nothingIsALength"]
    assert got["ok"], got.get("message")
    v = got["value"]
    assert v["needsGridSpacing"] is True and v["coords"] is None
    found = {a["axis"]: a["found"] for a in v["gridSpacingNeeded"]}
    assert "degrees_east" in found["x"] and "degrees_north" in found["y"]


# --- the timestep ------------------------------------------------------------

def test_several_timesteps_are_a_question_not_a_refusal(result):
    got = result["multiStep"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsTimestepChoice"] is True
    assert got["value"]["timeDim"]["size"] == 3
    assert got["value"]["timeDim"]["values"] == [0, 10, 20]
    # The spatial shape is unaffected by which step is picked.
    assert got["value"]["shape"] == [512, 256, 96]


def test_the_chosen_step_reaches_the_read(result):
    """timeSelect is what the read pins the dropped axis at; 0 was hardcoded
    there, so every multi-step file rendered its first step or nothing."""
    got = result["stepChosen"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsTimestepChoice"] is False
    assert got["value"]["timestep"] == 2
    assert got["value"]["timeSelect"] == {"0": 2}


def test_a_step_outside_the_file_is_refused(result):
    got = result["stepOutOfRange"]
    assert got["ok"] is False
    assert "out of range" in got["message"]


def test_one_timestep_asks_nothing(result):
    got = result["singleStep"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsTimestepChoice"] is False
    assert got["value"]["timeSelect"] == {"0": 0}


# --- the attached ice file --------------------------------------------------

def test_an_identical_grid_is_accepted(result):
    assert result["sameGrid"]["ok"], result["sameGrid"].get("message")


def test_a_different_shape_is_refused_with_both_numbers(result):
    got = result["shapeMismatch"]
    assert got["ok"] is False
    assert "97" in got["message"] and "96" in got["message"]
    # Stated as a refusal, not repaired: cropping or interpolating someone's
    # ice onto someone else's grid is a choice about their data.
    assert "regrid" in got["message"]


def test_a_different_timestep_is_refused(result):
    """The attached file is pinned at the field's step; if it somehow is not,
    the two are read with one set of indices out of different moments."""
    got = result["stepMismatch"]
    assert got["ok"] is False
    assert "timestep" in got["message"]


def test_coordinates_that_disagree_are_refused_too(result):
    """Same shape, different grid — the mismatch that a shape check misses
    and that would read ice from the wrong altitudes."""
    got = result["coordMismatch"]
    assert got["ok"] is False
    assert "z coordinate" in got["message"]


# --- coordinate units nothing recognizes -------------------------------------

def test_unrecognized_coordinate_units_are_a_question(result):
    """'m AGL' loaded fine before the length table existed; the table must
    not turn it into a refusal. Unrecognized is a question, not a verdict."""
    got = result["coordUnitsAsked"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsCoordUnitsChoice"] is True
    assert [(n["axis"], n["name"], n["units"]) for n in got["value"]["needed"]
            ] == [("z", "z", "m AGL")]


@pytest.mark.parametrize("case", ["coordUnitsNone", "coordUnitsBlank"])
def test_a_coordinate_without_units_is_a_question_too(result, case):
    """Meters were assumed and mentioned; a z that counts levels looks the
    same and was drawn 1 m apart. The numbers go with the question."""
    got = result[case]
    assert got["ok"], got.get("message")
    assert got["value"]["needsCoordUnitsChoice"] is True
    assert got["value"]["needed"] == [
        {"axis": "z", "name": "z", "units": None, "size": 96, "first": 0,
         "last": 95 * 400}]
    assert got["value"]["assumptions"] == []


def test_level_numbers_lead_to_the_spacing(result):
    got = result["coordUnitsLevels"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsCoordUnitsChoice"] is False
    assert got["value"]["needsGridSpacing"] is True
    [z] = got["value"]["needed"]
    assert z["axis"] == "z" and "level numbers in 'z'" == z["found"]
    placed = result["coordUnitsLevelsSpaced"]
    assert placed["ok"], placed.get("message")
    assert placed["value"] == {"z": [20, 60], "xEnd": 511 * 3000, "name": None}
    assert result["coordUnitsNoneSpaced"] == {"ok": True, "value": 20}


def test_the_coordinate_units_answer_is_applied_and_stated(result):
    got = result["coordUnitsAnswered"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsCoordUnitsChoice"] is False
    assert got["value"]["zEnd"] == 95 * 400 * 1000       # answered km
    assert got["value"]["xEnd"] == 511 * 3000            # 'm' untouched
    assert any("m AGL" in a for a in got["value"]["assumptions"])


def test_recognized_non_length_units_still_refuse(result):
    """A level index is KNOWN not to be a length; m-or-km cannot answer it."""
    got = result["coordUnitsLevelIndex"]
    assert got["ok"], got.get("message")
    assert got["value"]["needsCoordUnitsChoice"] is False
    assert got["value"]["needsGridSpacing"] is True
    assert got["value"]["coords"] is None


# --- the last-resort sweep needs the axis's own dimension ---------------------

def test_the_sweep_takes_only_variables_on_the_axis_dimension(result):
    """On a cubic grid a stray length-nz variable used to become z in key
    order, silently. Association is required, and the adoption is stated."""
    got = result["sweepAssociation"]
    assert got["ok"], got.get("message")
    assert got["value"]["coordNames"]["z"] == "zvals"
    assert got["value"]["zEnd"] == 95 * 400
    assert any("zvals" in a for a in got["value"]["assumptions"])


def test_no_associated_variable_is_a_refusal_not_a_grab(result):
    got = result["sweepNothingAssociated"]
    assert got["ok"], got.get("message")
    (need,) = got["value"]["gridSpacingNeeded"]
    assert need["axis"] == "z" and need["dim"] == "zt"
    assert need["found"] == "no coordinate variable"
    assert got["value"]["coords"] is None


# --- packed coordinates -------------------------------------------------------

def test_scale_factor_and_add_offset_apply_to_coordinates(result):
    """The decoder used to run on field data only; a packed coordinate
    placed the field at the stored integers."""
    got = result["packedCoords"]
    assert got["ok"], got.get("message")
    assert got["value"]["zFirst"] == 50
    assert got["value"]["zEnd"] == 95 * 400 + 50


# --- CF dimensionless "1" -----------------------------------------------------

def test_units_of_one_ask_the_condensate_question(result):
    """'1' says the quantity is a ratio, not which one; counting it as known
    skipped the panel and then threw with no way to answer."""
    got = result["unitsOne"]
    assert got["ok"], got.get("message")
    assert got["value"]["unitsKnown"] is False
    mult = result["unitsOneMultiplier"]
    assert mult["ok"], mult.get("message")
    assert mult["value"]["bare"] is None
    assert mult["value"]["padded"] is None
    assert mult["value"]["sam"] == 1.0        # SAM's empty string stays g/kg


# --- monotonicity -------------------------------------------------------------

@pytest.mark.parametrize("case,fragment", [
    ("folded", "not monotonic"),
    ("repeated", "not monotonic"),
    ("nonFinite", "non-finite"),
])
def test_scrambled_coordinates_are_refused_by_name(result, case, fragment):
    got = result["monotonic"][case]
    assert got["ok"] is False
    assert fragment in got["message"]


def test_an_ascending_coordinate_passes(result):
    assert result["monotonic"]["ascending"]["ok"]


# --- fill values --------------------------------------------------------------

def test_fill_matching_is_nan_aware(result):
    got = result["fills"]
    assert got["ok"], got.get("message")
    v = got["value"]
    assert v["matchesFill"] is True and v["missesData"] is False
    # The NaN-valued _FillValue attribute that `v === fill` never matched.
    assert v["nanMatches"] is True and v["nanMissesFinite"] is False
    assert v["noneIsNull"] is True
    assert v["decoded"] == 9                  # scale/offset still applied
    assert v["fillDecodedFinite"] is True     # fills are the read's business


# --- the z-crop's minimum band ------------------------------------------------

def test_a_single_occupied_top_plane_widens_downward(result):
    """lo = hi = n-1: widening upward was a no-op, the band came back one
    plane deep, and volumeAABB produced a NaN box."""
    got = result["zcropTop"]
    assert got["ok"], got.get("message")
    assert got["value"] == {"lo": 1, "hi": 2, "count": 2, "cropped": True}


def test_a_single_occupied_bottom_plane_widens_upward(result):
    got = result["zcropBottom"]
    assert got["ok"], got.get("message")
    assert got["value"] == {"lo": 0, "hi": 1, "count": 2, "cropped": True}


def test_a_single_occupied_middle_plane_widens_upward(result):
    got = result["zcropMiddle"]
    assert got["ok"], got.get("message")
    assert got["value"] == {"lo": 1, "hi": 2, "count": 2, "cropped": True}
