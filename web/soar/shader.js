// The shader's source: WGSL files under shader/, joined per program.
//
// shader/manifest.json lists the files every module shares (`core`) and, for
// each program (witness's march, the lights it reads, the path tracer, the
// night city), the files of its own that follow them. The Python host builds
// the same texts (cloudyview/soar/shader.py); a test pins the two.

"use strict";

/** The shared file the reprojection pass also includes (reproject.js): the
 *  stratified sequences, to know where each march sample's ray went. */
const MATH_FILE = "math.wgsl";
/** The one a negative is developed with (negative.js): the tone curve. */
const TONE_FILE = "tonemap.wgsl";
/** And the one the flyers' shaders include (flyer.js flyerShader): the read
 *  of a field stored as bricks. */
const FIELD_BRICKS_FILE = "fieldbricks.wgsl";
/** The programs whose passes the renderer draws itself: the night city's, its
 *  clouds', and the air the lens is in. */
const DRAWN = ["city", "citymarch", "lensair"];

/** The files of a program's module, in the order they are joined. */
export function programFiles(manifest, program) {
  const files = manifest.programs[program];
  if (!files) {
    throw new Error(`unknown program "${program}"; the shader has ` +
                    `${Object.keys(manifest.programs).join(", ")}.`);
  }
  return [...manifest.core, ...files];
}

function joined(texts, files) {
  return files.map((f) => {
    if (typeof texts[f] !== "string") {
      throw new Error(`shader file ${f} was not loaded.`);
    }
    return texts[f];
  }).join("\n");
}

/** A program's module, without the switch header, from `texts[file]`. */
export function assembleProgram(manifest, texts, program) {
  return joined(texts, programFiles(manifest, program));
}

/** The manifest under `baseUrl`, and a function that fetches the files of a
 *  list, each once: { manifest, fetchFiles(names) -> { name: text } }. */
async function openShaders(baseUrl) {
  const get = async (name, init) => {
    const response = await fetch(new URL(name, baseUrl), init);
    if (!response.ok) {
      throw new Error(`could not load shader/${name}: HTTP ${response.status}`);
    }
    return response.text();
  };
  const manifest = JSON.parse(await get("manifest.json", { cache: "no-cache" }));
  const root = manifest.root ?? "";
  return { manifest,
           fetchFiles: async (names) => {
             const once = [...new Set(names)];
             const texts = await Promise.all(once.map((n) => get(root + n)));
             return Object.fromEntries(once.map((n, i) => [n, texts[i]]));
           } };
}

/** The modules of `programs`, without the switch header, from the files under
 *  `baseUrl` (soar's shader/ folder, deployed or not): { program: text }. */
export async function loadPrograms(baseUrl, programs) {
  const { manifest, fetchFiles } = await openShaders(baseUrl);
  const texts = await fetchFiles(programs.flatMap((p) => programFiles(manifest, p)));
  return Object.fromEntries(
    programs.map((p) => [p, assembleProgram(manifest, texts, p)]));
}

/**
 * What the renderer draws with, from the manifest under `baseUrl`: the modules
 * of DRAWN, the passes that trace the city (passgraph.js), the module of the
 * water on the lens (renderer/lens.js), math.wgsl for the reprojection pass,
 * tonemap.wgsl for the pictures developed from a negative (negative.js) and
 * fieldbricks.wgsl for the flyers: `{ modules: { city: "...", citymarch:
 * "...", lensair: "..." }, graph: { targets, passes }, lens, tone, math,
 * fieldBricks }`.
 *
 * A deployed manifest carries a `root`: tools/stage_deploy.py stages the
 * files under a folder named by a hash of all of them. The manifest itself
 * is revalidated on every load and the files are fetched from under its
 * root, so a shader URL's content never changes and the files of two
 * deploys cannot be joined into one module.
 */
export async function loadShaders(baseUrl) {
  const { manifest, fetchFiles } = await openShaders(baseUrl);
  const names = [...DRAWN.flatMap((p) => programFiles(manifest, p)), ...manifest.lens];
  for (const file of [MATH_FILE, TONE_FILE, FIELD_BRICKS_FILE]) {
    if (!names.includes(file)) {
      throw new Error(`the shader manifest does not list ${file}.`);
    }
  }
  const texts = await fetchFiles(names);
  return {
    modules: Object.fromEntries(
      DRAWN.map((p) => [p, assembleProgram(manifest, texts, p)])),
    graph: manifest.city,
    lens: joined(texts, manifest.lens),
    tone: texts[TONE_FILE],
    math: texts[MATH_FILE],
    fieldBricks: texts[FIELD_BRICKS_FILE],
  };
}

/**
 * A compilable module: the compile-time switch header uniforms.wgsl
 * describes, then `source`.
 *
 * `fieldBricks` has no default: it says what binding 1 holds, so it comes
 * from the field's store (fieldstore.js FieldStore's `bricks`).
 */
export function specializeShader(source,
                                 { periodic, nested = false, city = false,
                                   toneMap = true, motionGuide = false,
                                   unevenLevels = false, fieldBricks,
                                   directTau = false }) {
  if (typeof fieldBricks !== "boolean") {
    throw new Error(
      "specializeShader needs how the field is stored: fieldBricks as a " +
      `boolean; got ${fieldBricks}.`);
  }
  const switches = {
    PERIODIC_DOMAIN: periodic, NESTED: nested, CITY: city, TONE_MAP: toneMap,
    MOTION_GUIDE: motionGuide, UNEVEN_LEVELS: unevenLevels,
    FIELD_BRICKS: fieldBricks, DIRECT_TAU: directTau,
  };
  const header = Object.entries(switches)
    .map(([name, on]) => `const ${name}: bool = ${on ? "true" : "false"};\n`)
    .join("");
  return header + source;
}

/** What of a program's switches its field decides, from the field's `form`
 *  (lightbake.js fieldForm). */
export const formSwitches = (form) => ({
  periodic: form.periodic, nested: form.nested, unevenLevels: form.uneven,
  fieldBricks: form.bricks });

/**
 * The one cache key for a compiled module of the renderer's: its program and
 * every switch, in a fixed order. Every module and pipeline cache keys on it
 * (plus the entry point and target format).
 */
export function shaderVariantKey(spec) {
  return [spec.program, spec.periodic, spec.nested, Boolean(spec.unevenLevels),
          spec.fieldBricks, spec.toneMap, Boolean(spec.motionGuide)].join("|");
}

const FIELD_FORM = ["periodic", "nested", "unevenLevels", "fieldBricks"];

/** The switches an entry point's code reads (specializeShader's), for the
 *  entries that read few of them; null where it may be any. Held to the shader
 *  by tests/lint/test_programs_own_source.py. */
export function switchesRead(entryPoint) {
  switch (entryPoint) {
    // The wet street sees the clouds; the rest of the city's passes see the
    // city alone.
    case "fs_city_mirror": return FIELD_FORM;
    case "fs_lens_air": return FIELD_FORM;
    case "fs_clouds": return [...FIELD_FORM, "motionGuide"];
    case "fs_steam_live": return [];
    case "fs_over_clouds": return ["periodic", "toneMap", "motionGuide"];
    default: return entryPoint.startsWith("fs_city_") ? [] : null;
  }
}

/** `spec` as far as `entryPoint` reads it, the rest as in `plain`: what its
 *  program is compiled for, and once for all that differ in the rest. */
export function specFor(entryPoint, spec, plain) {
  const read = switchesRead(entryPoint);
  if (!read) return spec;
  const own = { ...plain, program: spec.program };
  for (const name of read) own[name] = spec[name];
  return own;
}

/**
 * A module's source as its declarations, for `only` to pick from: in order,
 * each with its text (comments dropped), the name it declares (null for a
 * directive) and every name in it.
 */
export function declarationsOf(source) {
  const text = source.replace(/\/\/[^\n]*/g, "");
  const made = [];
  let start = 0;
  let depth = 0;
  // A declaration ends at its closing brace, or at a semicolon outside one.
  for (const { 0: mark, index } of text.matchAll(/[{};]/g)) {
    if (mark === "{") depth += 1;
    if (mark === "}") depth -= 1;
    if (depth > 0) continue;
    const one = text.slice(start, index + 1).trim();
    start = index + 1;
    if (one === ";") continue;           // after a struct
    const [, name = null] =
      /\b(?:fn|struct|alias|const|override|var(?:<[^>]*>)?)\s+(\w+)/.exec(one) ?? [];
    made.push({ name, text: one, names: new Set(one.match(/[A-Za-z_]\w*/g)) });
  }
  return made;
}

/**
 * The source of a module that holds `entryPoints` and what they reach, and
 * nothing else. The city's module is a megabyte, which a browser's compiler
 * goes through again for each of its thirty programs, however small.
 */
export function only(declarations, entryPoints) {
  const byName = new Map(declarations.map((d) => [d.name, d]));
  const reached = new Set();
  const next = [...entryPoints];
  for (const name of entryPoints) {
    if (!byName.has(name)) throw new Error(`the shader has no entry point ${name}.`);
  }
  while (next.length) {
    const d = byName.get(next.pop());
    if (!d || reached.has(d)) continue;
    reached.add(d);
    next.push(...d.names);
  }
  return declarations.filter((d) => d.name === null || reached.has(d))
    .map((d) => d.text).join("\n");
}
