// The soar shader's source: WGSL files under shader/, joined per surface.
//
// shader/manifest.json lists the files every module shares and, for each
// surface the world can stand on, the files that draw it and the `absent`
// stand-ins that take their place in a module compiled for another surface.
// A module therefore holds the code of exactly one surface. The Python host
// builds the same text (cloudyview/soar/shader.py); a test pins the two.

"use strict";

/** The shared file the reprojection pass also includes (reproject.js): the
 *  stratified sequences, to know where each march sample's ray went. */
const MATH_FILE = "math.wgsl";
/** And the one the flyers' shaders include (flyer.js flyerShader): the read
 *  of a field stored as bricks. */
const FIELD_BRICKS_FILE = "fieldbricks.wgsl";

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

/** `surface`'s module, without the switch header, from `texts[file]`. */
export function assembleShader(manifest, texts, surface) {
  return shaderFiles(manifest, surface).map((f) => {
    if (typeof texts[f] !== "string") {
      throw new Error(`shader file ${f} was not loaded.`);
    }
    return texts[f];
  }).join("\n");
}

/**
 * Fetch the manifest under `baseUrl` and every file it names. Returns each
 * surface's module source, the lens-water source the present pass includes,
 * math.wgsl for the reprojection pass and fieldbricks.wgsl for the flyers:
 * `{ modules: { ocean: "...", city: "..." }, lens: "...", math: "...",
 * fieldBricks: "..." }`.
 *
 * A deployed manifest carries a `root`: tools/stage_deploy.py stages the
 * files under a folder named by a hash of all of them. The manifest itself
 * is revalidated on every load and the files are fetched from under its
 * root, so a shader URL's content never changes and the files of two
 * deploys cannot be joined into one module.
 */
export async function loadShaders(baseUrl) {
  const get = async (name, init) => {
    const response = await fetch(new URL(name, baseUrl), init);
    if (!response.ok) {
      throw new Error(`could not load shader/${name}: HTTP ${response.status}`);
    }
    return response.text();
  };
  const manifest = JSON.parse(await get("manifest.json", { cache: "no-cache" }));
  const root = manifest.root ?? "";
  const surfaces = Object.keys(manifest.surfaces);
  const names = [...new Set(surfaces.flatMap((s) => shaderFiles(manifest, s))),
                 manifest.lens];
  for (const file of [MATH_FILE, FIELD_BRICKS_FILE]) {
    if (!names.includes(file)) {
      throw new Error(`the shader manifest does not list ${file}.`);
    }
  }
  const bodies = await Promise.all(names.map((n) => get(root + n)));
  const texts = Object.fromEntries(names.map((n, i) => [n, bodies[i]]));
  return {
    modules: Object.fromEntries(
      surfaces.map((s) => [s, assembleShader(manifest, texts, s)])),
    lens: texts[manifest.lens],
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
                                   unevenLevels = false, fieldBricks }) {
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
