// The soar shader's source: WGSL files under shader/, joined per surface.
//
// shader/manifest.json lists the files every module shares and, for each
// surface the world can stand on, the files that draw it and the `absent`
// stand-ins that take their place in a module compiled for another surface.
// A module therefore holds the code of exactly one surface. It lists too the
// files of each Monte Carlo program (the light bake, witness's march, the path
// tracer, the majorant grid), which follow the ocean's module. The Python host
// builds the same texts (cloudyview/soar/shader.py); a test pins the two.

"use strict";

/** The shared file the reprojection pass also includes (reproject.js): the
 *  stratified sequences, to know where each march sample's ray went. */
const MATH_FILE = "math.wgsl";
/** The one a negative is developed with (negative.js): the tone curve. */
const TONE_FILE = "tonemap.wgsl";
/** And the one the flyers' shaders include (flyer.js flyerShader): the read
 *  of a field stored as bricks. */
const FIELD_BRICKS_FILE = "fieldbricks.wgsl";

/** The files of Monte Carlo program `program` (the manifest's `programs`),
 *  in the order they are joined after the ocean's module. */
export function programFiles(manifest, program) {
  const files = manifest.programs[program];
  if (!files) {
    throw new Error(`unknown program "${program}"; the shader has ` +
                    `${Object.keys(manifest.programs).join(", ")}.`);
  }
  return files;
}

/** The files of `surface`'s module, in the order they are joined. */
export function shaderFiles(manifest, surface) {
  const entry = manifest.surfaces[surface];
  if (!entry) {
    throw new Error(
      `unknown surface "${surface}"; the shader has ` +
      `${Object.keys(manifest.surfaces).join(", ")}.`);
  }
  const files = [...manifest.core, ...entry.files];
  for (const [other, e] of Object.entries(manifest.surfaces)) {
    if (other !== surface) files.push(...e.absent);
  }
  return files;
}

function joined(texts, files) {
  return files.map((f) => {
    if (typeof texts[f] !== "string") {
      throw new Error(`shader file ${f} was not loaded.`);
    }
    return texts[f];
  }).join("\n");
}

/** `surface`'s module, without the switch header, from `texts[file]`. */
export function assembleShader(manifest, texts, surface) {
  return joined(texts, shaderFiles(manifest, surface));
}

/** A Monte Carlo program's module, without the switch header, from
 *  `texts[file]`: the ocean's module (whose uniform block, field reads and
 *  box test it uses), then the program's own files. */
export function assembleProgram(manifest, texts, program) {
  return joined(texts, [...shaderFiles(manifest, "ocean"),
                        ...programFiles(manifest, program)]);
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

/** The modules of Monte Carlo `programs`, without the switch header, from
 *  the files under `baseUrl` (soar's shader/ folder, deployed or not):
 *  { program: text }. */
export async function loadPrograms(baseUrl, programs) {
  const { manifest, fetchFiles } = await openShaders(baseUrl);
  const texts = await fetchFiles([
    ...shaderFiles(manifest, "ocean"),
    ...programs.flatMap((p) => programFiles(manifest, p))]);
  return Object.fromEntries(
    programs.map((p) => [p, assembleProgram(manifest, texts, p)]));
}

/**
 * Fetch the manifest under `baseUrl` and every file it names. Returns each
 * surface's module source, the lens-water source the present pass includes,
 * math.wgsl for the reprojection pass, tonemap.wgsl for the pictures developed
 * from a negative (negative.js) and fieldbricks.wgsl for the flyers:
 * `{ modules: { ocean: "...", city: "..." }, graphs: { city: { targets,
 * passes } }, lens: "...", math: "...", fieldBricks: "..." }`, the graphs
 * being the passes of a surface that is traced before the march
 * (passgraph.js).
 *
 * A deployed manifest carries a `root`: tools/stage_deploy.py stages the
 * files under a folder named by a hash of all of them. The manifest itself
 * is revalidated on every load and the files are fetched from under its
 * root, so a shader URL's content never changes and the files of two
 * deploys cannot be joined into one module.
 */
export async function loadShaders(baseUrl) {
  const { manifest, fetchFiles } = await openShaders(baseUrl);
  const surfaces = Object.keys(manifest.surfaces);
  const names = [...surfaces.flatMap((s) => shaderFiles(manifest, s)),
                 manifest.lens];
  for (const file of [MATH_FILE, TONE_FILE, FIELD_BRICKS_FILE]) {
    if (!names.includes(file)) {
      throw new Error(`the shader manifest does not list ${file}.`);
    }
  }
  const texts = await fetchFiles(names);
  return {
    modules: Object.fromEntries(
      surfaces.map((s) => [s, assembleShader(manifest, texts, s)])),
    graphs: Object.fromEntries(
      surfaces.filter((s) => manifest.surfaces[s].passes).map((s) => {
        const { targets, passes } = manifest.surfaces[s];
        return [s, { targets, passes }];
      })),
    lens: texts[manifest.lens],
    tone: texts[TONE_FILE],
    math: texts[MATH_FILE],
    fieldBricks: texts[FIELD_BRICKS_FILE],
  };
}

/**
 * A compilable module: the compile-time switch header uniforms.wgsl
 * describes, then `source`.
 *
 * The lighting method has no default on purpose: it is the same flag
 * packUniforms writes into the uniform block, and a caller that forgot to
 * say which method it compiled would render one method under the other's
 * scene key. Nor has `fieldBricks`: it says what binding 1 holds, so it
 * comes from the field's store (fieldstore.js FieldStore's `bricks`).
 */
export function specializeShader(source,
                                 { periodic, nested, toneMap = true,
                                   lightCache, motionGuide = false,
                                   aheadMarch = true, fineGradient = true,
                                   unevenLevels = false, fieldBricks,
                                   directTau = false }) {
  if (typeof lightCache !== "boolean") {
    throw new Error(
      "specializeShader needs the lighting method: lightCache as a boolean; " +
      `got ${lightCache}.`);
  }
  if (typeof fieldBricks !== "boolean") {
    throw new Error(
      "specializeShader needs how the field is stored: fieldBricks as a " +
      `boolean; got ${fieldBricks}.`);
  }
  const switches = {
    PERIODIC_DOMAIN: periodic, NESTED: nested, TONE_MAP: toneMap,
    LIGHT_CACHE: lightCache, MOTION_GUIDE: motionGuide,
    AHEAD_MARCH: aheadMarch, FINE_GRADIENT: fineGradient,
    UNEVEN_LEVELS: unevenLevels, FIELD_BRICKS: fieldBricks,
    DIRECT_TAU: directTau,
  };
  const header = Object.entries(switches)
    .map(([name, on]) => `const ${name}: bool = ${on ? "true" : "false"};\n`)
    .join("");
  return header + source;
}

/**
 * The one cache key for a compiled module: its surface and every switch, in
 * a fixed order. Every module and pipeline cache keys on it (plus the entry
 * point and target format).
 */
export function shaderVariantKey(spec) {
  return [spec.periodic, spec.nested, spec.toneMap, spec.surface,
          spec.lightCache, Boolean(spec.motionGuide),
          spec.aheadMarch !== false, spec.fineGradient !== false,
          Boolean(spec.unevenLevels), spec.fieldBricks].join("|");
}

const FIELD_FORM = ["periodic", "nested", "unevenLevels", "fieldBricks"];

/** The switches an entry point's code reads (specializeShader's), for the
 *  entries that read few of them; null where it may be any. Held to the shader
 *  by tests/lint/test_switches_read.py. */
export function switchesRead(entryPoint) {
  switch (entryPoint) {
    // The wet street sees the clouds; the rest of the city's passes see the
    // city alone.
    case "fs_city_mirror": return FIELD_FORM;
    case "fs_lens_state": return FIELD_FORM;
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
  const own = { ...plain, surface: spec.surface };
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
