// Every string the file-loading path puts on screen.
//
// One table, so the wording is edited here rather than hunted through
// netcdf.js, worker.js, index.js, the panels and the viewer. Functions where a
// value is interpolated, plain strings otherwise.
//
// DRAFTS, to be rewritten. The structure (which strings exist, and what
// each one is handed) is the part that is load-bearing; the words are not.

"use strict";

/** "x", "x and y", "x, y and z". */
const allOf = (names) => (names.length < 2 ? names.join("")
  : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`);

export const T = {

  // --- failure screen -------------------------------------------------------
  // Shown as the body under "Could not open this field."

  /** The file is netCDF-3 classic. Sniffed from the magic before h5wasm. */
  notNetcdf4: (filename) => `${filename} is netCDF-3 (classic format).`,
  /** DRAFT. Neither netCDF nor HDF5, by its first bytes. */
  notNetcdf: (filename) => `${filename} is not a netCDF file.`,
  notNetcdf4Advice:
    "Soar only reads netCDF-4/HDF5.",

  /** Nothing in the file has three spatial dimensions. */
  noVariables: (filename) => `${filename} has no 3D variables.`,
  /** DRAFT. Says why the grid-spacing question cannot help. */
  noVariablesAdvice:
    "Soar renders fields on a regular 3D grid. Unstructured output, such " +
    "as ICON's native cells, needs regridding onto one first.",

  /** Every group had a 3D variable, but none could be described. */
  noGroupReadable: (filename) => `Nothing in ${filename} could be read.`,

  // --- which group ----------------------------------------------------------

  groupsTitle: "Which group?",
  /** Shown above the pair rows when two levels nest. */
  groupsNestable: "Nested subdomains:",
  groupsNestRow: (outer, inner) => `${outer} + ${inner}`,
  groupsNestNote: "Both, nested",
  groupsOrOne: "Just one",
  groupsRootLabel: "(root)",

  // --- which variable -------------------------------------------------------
  // The panel header is the question; the body is the status line, composed
  // from whichever of the three below apply.

  askLiquid: "Which variable is liquid condensate?",
  askIce: "Which variable is ice?",

  inferredLiquid: (name) => `Inferred liquid condensate as ${name}.`,
  inferredIce: (name) => `Inferred ice condensate as ${name}.`,
  noLiquid: "Could not infer liquid condensate variable.",
  noIce: "Could not infer ice condensate variable.",
  /** Neither role inferred — replaces the two lines above. */
  noneInferred: "Could not infer variables.",

  /** Sub-label under each variable row: shape, units, long_name. */
  variableNote: ({ shape, units, longName }) => [
    `[${shape.join(" x ")}]`,
    units ? `units ${units}` : null,
    longName || null,
  ].filter(Boolean).join(" · "),

  /** Ice question only. */
  iceNoneOption: "No ice",
  iceNoneNote: "Load the field without ice",
  /** "No ice" picked in the attached file, which leaves nothing to attach. */
  noIceInFile: (filename) => `No ice variable chosen from ${filename}.`,

  // --- which timestep -------------------------------------------------------

  askTimestep: "Which timestep?",
  timestepCount: (n) => `This file has ${n} timesteps.`,
  /** Row label. `value` is the time coordinate, null when there isn't one. */
  timestepRow: (index, value) =>
    value === null ? `${index}` : `${index} — ${value}`,

  // --- which units ----------------------------------------------------------

  askUnits: "Which units?",
  unitsMissing: (variables) => `No units on ${variables.join(", ")}.`,
  unitsGkg: "g/kg",
  unitsKgkg: "kg/kg",

  // --- which coordinate units ----------------------------------------------
  // A coordinate with no units, or with a string nothing recognized as a
  // length or as a known non-length. Same shape as the condensate question:
  // the file did not settle it, so the person is asked, never guessed for.

  askCoordUnits: "Which coordinate units?",
  /** One line per coordinate, with the numbers to tell its unit by. */
  coordUnitsMissing: ({ name, units, size, first, last }) =>
    `${units ? `Unrecognized units on ${name} (${units})` : `No units on ${name}`}: ` +
    `${size} values, ${Number(first.toPrecision(6))} to ${Number(last.toPrecision(6))}.`,
  coordUnitsM: "m",
  coordUnitsKm: "km",
  coordUnitsLevels: "These are level numbers",
  coordUnitsConfirm: "Load with these units",
  /** Shown under the choices while one is still open. */
  coordUnitsPick: (names) => `Choose the units of ${names.join(", ")}.`,

  // --- which grid spacing --------------------------------------------------
  // The question is Thomas's; the rest of the block are drafts. An axis with
  // no coordinate in a unit of length — none at all, or degrees, or a level
  // index. The only way past that refusal: the person states the spacing of
  // a REGULAR grid, and the vertical order goes with a vertical spacing,
  // because a level index does not say which end is the ground.

  /** `axes`: the names of those without. */
  askGridSpacing: (axes) =>
    `No ${allOf(axes)} coordinates found. ` +
    `Assume constant ${allOf(axes.map((a) => `d${a}`))}?`,
  /** One line per axis that needs it. `found` is what the file offered. */
  gridSpacingWhy: (axis, dim, found) =>
    `No ${axis} coordinate in meters for dimension '${dim}' ` +
    `(found ${found}).`,
  gridSpacingFoundNothing: "no coordinate variable",
  levelNumbersFound: (name) => `level numbers in '${name}'`,
  gridSpacingRegular:
    "For a regular grid only: the cells are placed evenly, this far apart.",
  /** Label of one input. */
  gridSpacingAxis: (axis, n) => `d${axis}, meters (${n} cells)`,
  gridSpacingZFirst: "The first vertical level is at the",
  gridSpacingBottom: "Bottom",
  gridSpacingTop: "Top",
  gridSpacingConfirm: "Load with this spacing",
  /** Shown under the inputs when an answer is not usable. */
  gridSpacingInvalid: (axis) =>
    `Enter a positive number of meters for ${axis}.`,
  gridSpacingPickZFirst: "Choose which end the first level is.",
  /** Two nested levels chosen, and an axis of theirs counts levels. */
  nestNeedsMeters:
    "A nest is placed by its coordinates in meters, and level numbers are " +
    "none. Open the outer field or the nest by itself.",
  /** The load refuses a spacing for an axis that has meters of its own. */
  gridSpacingHasMeters: (axis, name) =>
    `The ${axis} axis already has meters in '${name}'; a grid spacing is ` +
    "only for an axis without them.",

  // --- which dimension is which --------------------------------------------

  askAxes: "Which dimension is which?",
  askAxis: (axis) => `Which dimension is ${axis}?`,
  axisAssigned: (axis, name, size) => `${axis} = ${name} (${size})`,
  axisRow: (name, size, storageAxis) =>
    `${size} points, storage axis ${storageAxis}`,
  axesConfirm: "Load with these axes",
  axesRestart: "Start over",

  // --- ice in another file --------------------------------------------------
  // A row on the ice question rather than a panel of its own: "which variable
  // is the ice" and "the ice is in another file" answer the same question.

  iceFileChoose: "Choose an ice file…",
  iceFileChooseNote: "",

  // --- assumptions ----------------------------------------------------------
  // Guesses and substitutions the load made and stuck with. Shown on the
  // toast when the field appears — never only in the console, because each
  // one renders a perfectly plausible cloud in the wrong place or the wrong
  // shape, and being told is the only defence.

  /** An axis resolved from a coordinate variable's own metadata. */
  axisFromAttribute: (axis, name, rule) =>
    `Took '${name}' as ${axis} from its ${rule} attribute.`,
  /** Nothing in the file identified the axes, so C order was assumed. */
  axesByPosition: (names, order) =>
    `Assumed ${names.join(", ")} are ${order.join(", ")} by position ` +
    "(netCDF C order), because nothing in the file identifies them " +
    "individually. Check the field is not rendered with its axes swapped.",
  /** The manual assignment panel's answer. */
  axesByHand: (pairs) => `Axes assigned by hand: ${pairs.join(", ")}.`,
  /** A coordinate variable was preferred over the dimension's own. */
  coordChosen: (axis, name) => `Took '${name}' as the ${axis} coordinate.`,
  /** The loose last-resort sweep adopted a variable for an axis. */
  coordAdopted: (axis, name, dimName) =>
    `Took '${name}' as the ${axis} coordinate for dimension '${dimName}' — ` +
    "nothing better claimed it.",
  /** A coordinate was a length, but not in meters. */
  coordConverted: (axis) => `Converted the ${axis} coordinate to meters.`,
  /** The coordinate-units answer; `declared` is null where there was none. */
  coordUnitsApplied: (axis, name, declared, answer) =>
    `Read the ${axis} coordinate '${name}' ` +
    `(${declared === null ? "no units" : `units '${declared}'`}) as ${answer}.`,

  /** DRAFT. The grid-spacing answer, applied. */
  gridSpacingApplied: (axis, n, d, first) =>
    `No ${axis} coordinate in meters: placed the ${n} cells ${d} m apart` +
    (first ? `, first level at the ${first}` : "") + ", as entered. " +
    "The spacing is uniform; a stretched grid cannot be entered this way.",
  /** Fill-valued voxels read as cloud-free. */
  fillAsZero: (name, count) =>
    `${count} fill-valued voxels of '${name}' read as cloud-free (zero).`,
  /** Negative condensate clamped on the way in. */
  negativeClamped: (name, count) =>
    `${count} negative values of '${name}' clamped to zero.`,
  /** DRAFT. A rain variable that cannot be read beside the liquid one. */
  rainLeftOut: (name, why) =>
    `Left out the rain in '${name}': it is not stored as the cloud water is ` +
    `(${why}).`,
  /** An assumption made about the attached ice file rather than the field. */
  inFile: (filename, note) => `In ${filename}: ${note}`,

  // --- shared ---------------------------------------------------------------

  kicker: "Open file",
  back: "Back",
  backNote: "Choose a different file",
  /** Second line of every load panel: which file, and which group. */
  source: (filename, group) => group ? `${filename} — group ${group}` : filename,
};
