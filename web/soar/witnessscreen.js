// witness on screen: the sample of renderer.js's frame made by witness's
// march (lightmarch/screen.wgsl lm_screen) from a lighting, in place of glimpse's
// march. It writes what glimpse's march writes, the tone-mapped sample and
// the motion guide, so the accumulation, the reprojected history, auto
// exposure and everything drawn over the frame go on as they do for glimpse.
//
// (glimpse by day is drawn by the same march, from a light made in a moment
// without photons: quickscreen.js.)
//
// One per scene and lighting. Building it computes the grid of the optical
// depth toward the sun and the even term's flux (LightMarcher.create), which
// are not shipped in the lighting's file.
//
// A lighting is a demo's ready-made one (lightfile.js), or one computed here
// for a sun the viewer chose (computeLighting, from lightingRecipe): the
// photon density of the same walk as lightbake.py's, in the page.
//
// The floor is the sea, the path tracer's, in a wind of behold's default
// speed; or black, for tests (WITNESS_FLOORS). A lighting is drawn only over
// the floor it was made over, since the sea's light is in its cloud and its
// air: one made over a black floor is refused where the sea is drawn, and
// the sun screen computes over the floor drawn. There is no land: under the
// night city the clouds are glimpse's alone (quickscreen.js), and so is a
// field with a nest.

"use strict";

import * as K from "./constants.js";
import { DEFAULT_ROUNDS, FieldOnDevice, LEVELS, LEVEL_DZ,
         LightBaker, loadWitnessSources, requireFloor, sameAir,
         witnessAir } from "./lightbake.js";
import { CAPPED, GRID_FILL_SLAB_S, LightMarcher, MARCH_SETTINGS, encodeScreen,
         floorWind, marchLightOf } from "./lightmarch.js";
import { SEA_MODES, SEA_SKY, SEA_SKY_FIRST } from "./seasky.js";
import { SUN_IRRADIANCE, loadPhasePackage } from "./pathtracer.js";
import { DEFAULT_RELATIVE_HUMIDITY, DEFAULT_WIND_SPEED } from "./behold.js";
import { crystalsOf } from "./crystals.js";
import { retireAfterSubmittedWork } from "./gpu.js";

/** In flight, the loops that reached their caps are read every this many
 *  frames (and on every still). */
export const CAPPED_CHECK_FRAMES = 120;

/** What witness's march draws below the field: the sea, or black. */
export const WITNESS_FLOORS = ["sea", "black"];

/** The wind of the floor witness draws (WITNESS_FLOORS): the sea's at
 *  behold's default speed (m/s), or null for black. */
export function witnessWind(floor) {
  if (!WITNESS_FLOORS.includes(floor)) {
    throw new Error(`witness's floor is one of ${WITNESS_FLOORS.join(", ")}; ` +
                    `got ${floor}`);
  }
  return floor === "sea" ? DEFAULT_WIND_SPEED : null;
}

/** Why witness cannot draw `scene`, or null when it can. */
export function witnessProblem(scene) {
  if (scene.city) {
    return "Witness has no land surface: the night city is drawn by Glimpse.";
  }
  if (scene.nested) {
    return "Witness draws one field, and this scene has a nest.";
  }
  return null;
}

const SHADERS = new URL("./shader/", import.meta.url);
const PHASE = new URL("./phase/phase.json", import.meta.url).href;

const loaded = new Map();

/** `load`'s promise, kept under `key`: read once, but that a read that failed
 *  is tried again. */
function keep(key, load) {
  if (!loaded.has(key)) {
    loaded.set(key, load().catch((err) => { loaded.delete(key); throw err; }));
  }
  return loaded.get(key);
}

/** The shaders' sources every screen is made with. */
export const loadMarchShaders = () => keep("shaders", () => loadWitnessSources(SHADERS));

/** The phase package of the droplets and `crystals` (crystals.js; null for a
 *  field with no ice), which behold's tracer reads too. */
export const loadPhase = (crystals) =>
  keep(crystals ? `${crystals.habit}|${crystals.roughness}` : "no ice",
       () => loadPhasePackage(PHASE, crystals));

// The photons the sun screen offers a lighting, the reader's choice: a
// million for a slow machine, a hundred million for a fast one. The demos'
// ready-made lightings are made at the top one (tools/demo_light.py), and
// the choice starts at lightbake.js's DEFAULT_PHOTONS, the middle.
export const PHOTON_CHOICES = Object.freeze([1_000_000, 10_000_000, 100_000_000]);

/**
 * The relative humidity witness's next lighting is made at: that of `like`,
 * the lighting held (the march's light), else behold's. One number for the
 * whole air, which the sun screen does not change.
 */
export function lightingHumidity(like = null) {
  return like ? like.air.relative_humidity : DEFAULT_RELATIVE_HUMIDITY;
}

/**
 * What witness's lighting of a case for the sun `sun` ({ azimuth, elevation },
 * degrees) is made with: LightBaker.bake's options but the progress, and
 * `crystals` (crystals.js; null with no ice) for its phase package. `photons` is the reader's (PHOTON_CHOICES), and so is the dry
 * haze at the ground, `hazeDry` (m^-1, from the sun screen's slider), at the
 * humidity of lightingHumidity. Where the case has a lighting already,
 * `like` (the march's light: a ready-made one, or one computed here), its
 * levels, rounds, seed and the sun's irradiance, so that only the sun, the
 * haze and the photons change; else lightbake.js's defaults. The clear air
 * about an untiled field (`periodic` false, the box's top `bmax[2]`)
 * follows the sun, as cloudyview.witness's bake_volume sets it: as far as
 * the box's top casts its shadow. The floor is the one witness draws,
 * `windSpeed` (witnessWind's: null black, else the sea's wind).
 */
export function lightingRecipe({ sun, periodic, bmax, windSpeed, photons, hazeDry,
                                 crystals, like = null }) {
  if (windSpeed === undefined) {
    throw new Error("a lighting is made over the floor witness draws: give windSpeed");
  }
  if (crystals === undefined) {
    throw new Error("a lighting is made with one kind of ice crystal: give crystals, " +
                    "null for a field with no ice");
  }
  const rounds = like ? like.rounds : DEFAULT_ROUNDS;
  if (!(Number.isInteger(photons) && photons >= rounds && photons % rounds === 0)) {
    throw new Error(`a lighting's photons are a whole number of its ${rounds} ` +
                    `rounds; got ${photons}`);
  }
  if (!(Number.isFinite(sun.azimuth) && sun.elevation > 0 && sun.elevation <= 90)) {
    throw new Error("Witness's photon density needs the sun above the horizon; " +
                    `got elevation ${sun.elevation} deg`);
  }
  if (like) {
    // The held lighting's air made again from its two numbers, so that the
    // air this page makes is held to the air that lighting was made in.
    const made = witnessAir({ hazeDry: like.air.haze_dry,
                              relativeHumidity: like.air.relative_humidity });
    if (!sameAir(made, like.air)) {
      throw new Error("the air of this case's lighting is not the air this page " +
                      `makes of it: ${JSON.stringify(like.air)}`);
    }
  }
  const air = witnessAir({ hazeDry, relativeHumidity: lightingHumidity(like) });
  return {
    sunAzimuth: sun.azimuth, sunElevation: sun.elevation, air,
    margin: periodic ? 0.0 : bmax[2] / Math.tan(sun.elevation * Math.PI / 180),
    levelDz: like ? like.levelDz : LEVEL_DZ,
    levels: like ? like.levels : LEVELS,
    photons,
    rounds,
    seed: like ? like.seed : 0,
    sunIrradiance: like ? [...like.sunIrradiance] : [...SUN_IRRADIANCE],
    windSpeed, crystals,
  };
}

/**
 * How long a lighting of `photons` takes on this machine, from `runs`, the
 * case's computations here ({ photons, seconds, walkSeconds }: Compute to
 * witness drawing, and the walk's part of it): { seconds, kind }, kind
 * "about" or "at most", or null with no run to go by.
 *
 * A count computed before: the mean of its times. Otherwise the time is
 * taken to grow with the photons, ever more slowly toward a + b photons:
 * the walk's time per photon falls as more of them fill the card (on
 * congestus, 2.2 s for a million and 39 s for a hundred million;
 * benchmarking/2026-12-17-browser-lighting/results.md). So beyond the
 * counts computed, the line through the two nearest, which can only
 * promise more than it delivers: "about", and never under the time
 * outside the walk. Below the only count computed, its time; above it,
 * its time outside the walk held and its walk scaled with the photons;
 * between two counts, the lesser of those two: each "at most", as a line
 * between two counts would promise less than it delivers. Where the two
 * nearest took no longer for more photons (a page's first computation also
 * waits for the shaders), as with one count.
 */
export function lightingWait(runs, photons) {
  if (!(Number.isInteger(photons) && photons > 0)) {
    throw new Error(`lightingWait: photons are a positive whole number; got ${photons}`);
  }
  for (const r of runs) {
    if (!(r.photons > 0 && r.seconds > 0 && r.walkSeconds >= 0 &&
          r.walkSeconds <= r.seconds)) {
      throw new Error(`lightingWait: not a computation's times: ${JSON.stringify(r)}`);
    }
  }
  if (!runs.length) return null;
  const byCount = new Map();
  for (const r of runs) byCount.set(r.photons, [...(byCount.get(r.photons) ?? []), r]);
  const mean = (n, f) => byCount.get(n).reduce((t, r) => t + f(r), 0) / byCount.get(n).length;
  const time = (n) => mean(n, (r) => r.seconds);
  const outside = (n) => mean(n, (r) => r.seconds - r.walkSeconds);
  const scaledFrom = (n) => outside(n) + mean(n, (r) => r.walkSeconds) * photons / n;
  if (byCount.has(photons)) return { seconds: time(photons), kind: "about" };
  const counts = [...byCount.keys()].sort((a, b) => a - b);
  const below = counts.filter((n) => n < photons);
  const above = counts.filter((n) => n > photons);
  if (below.length && above.length) {
    return { seconds: Math.min(time(above[0]), scaledFrom(below.at(-1))), kind: "at most" };
  }
  const byNearest = { seconds: above.length ? time(above[0]) : scaledFrom(below.at(-1)),
                      kind: "at most" };
  if (counts.length === 1) return byNearest;
  const [n1, n2] = above.length ? above.slice(0, 2) : below.slice(-2);
  const b = (time(n2) - time(n1)) / (n2 - n1);
  if (!(b > 0)) return byNearest;
  return { seconds: Math.max(time(n1) + b * (photons - n1), outside(counts[0])),
           kind: "about" };
}

/**
 * A turn of the browser's own: a frame, so that a line set just before is
 * drawn and a Cancel is heard, before more work on the main thread; or 50
 * ms, for a tab that is hidden and draws no frames.
 */
export function browserTurn() {
  return new Promise((resolve) => {
    setTimeout(resolve, 50);
    requestAnimationFrame(() => setTimeout(resolve, 0));
  });
}

/**
 * witness's lighting of `scene`, tiled as `periodic`, computed in the page
 * from `recipe` (lightingRecipe's): { light, seconds, stats }, the march's
 * light (checked against a field as a file's is), the walk's time and its
 * statistics. The ice fraction must be on the scene already where the case
 * has one. onProgress(share) after every batch; `signal` stops the walk
 * after the batch in flight, and the call then throws its reason.
 */
export async function computeLighting(device, scene, recipe,
                                      { periodic, signal = null, onProgress = null }) {
  const problem = witnessProblem(scene);
  if (problem) throw new Error(problem);
  const hasIce = scene.hasIce;
  if (hasIce && !scene.iceTexture) {
    throw new Error("this case has an ice fraction, and it has not been read");
  }
  if (recipe.windSpeed !== null && !scene.oceanView) {
    throw new Error("the lighting is made over the sea, and the scene holds no " +
                    "wave tile");
  }
  const field = new FieldOnDevice(device, {
    store: scene.store, bmin: scene.bmin, bmax: scene.bmax, periodic,
    zLevels: scene.zLevels, iceView: hasIce ? scene.iceView : null });
  if (recipe.windSpeed !== null) field.setSurface(scene.oceanView);
  let baker = null;
  try {
    const { crystals, ...how } = recipe;
    const [sources, phase] = await Promise.all([loadMarchShaders(), loadPhase(crystals)]);
    baker = await LightBaker.create(field, sources);
    const t0 = performance.now();
    const baked = await baker.bake({
      ...how, phase, signal,
      onProgress: ({ photons, total }) => onProgress?.(photons / total) });
    const seconds = (performance.now() - t0) / 1000;
    if (baked.stats.violations) {
      throw new Error(`${baked.stats.violations} reads of the cloud were above ` +
                      "the bound they are sampled against, so the photon " +
                      "density would be wrong there");
    }
    // The bake's last steps and marchLightOf each hold the page for a few
    // tenths of a second: the browser draws between them, and a Cancel
    // stops here.
    await browserTurn();
    signal?.throwIfAborted();
    // The field it was computed on is let go here: the march holds its own,
    // and checks this light against it by shape, box, tiling, levels and
    // ice, as it does a file's.
    const light = { ...marchLightOf(baked), field: null };
    return { light, seconds, stats: baked.stats };
  } finally {
    baker?.destroy();
    field.destroy();
  }
}

// What a fill or the making of a light is ended with where it is no longer
// wanted: another is, or the screen or its field is gone.
export const NOT_WANTED = new Error("no longer wanted");

export class WitnessScreen {
  /**
   * witness on `scene` (a Scene) lit by `light` (lightfile.js parseLight's,
   * or lightmarch.js marchLightOf's), tiled as `periodic`, over `floor`
   * (WITNESS_FLOORS), its grid of the depth toward the sun made as `grid`
   * (K.WITNESS_GRID_RULES: the tier's) asks of this field. The ice fraction
   * must be on the scene already where the light has ice. onProgress(share)
   * as that grid is filled; what it throws ends the making.
   */
  static async create(device, scene, light,
                      { periodic, floor = "sea", grid, onProgress = null }) {
    const problem = witnessProblem(scene);
    if (problem) throw new Error(problem);
    // Before anything is built: a lighting made over another floor.
    requireFloor(floorWind(light.floor), witnessWind(floor));
    const w = new WitnessScreen();
    w._stand(device, scene, { periodic, floor, hasIce: light.hasIce });
    w.light = light;
    const tauDivisor = K.witnessGridDivisor(grid, w.voxels);
    try {
      const [sources, phase] = await Promise.all([
        loadMarchShaders(), loadPhase(crystalsOf(light))]);
      w.marcher = await LightMarcher.create(w.field, light, sources, phase,
                                            { tauDivisor, onProgress });
      await w._firstSea(w.marcher, () => onProgress?.(1));
    } catch (err) {
      w.field.destroy();
      throw err;
    }
    w._open();
    return w;
  }

  /** The field this screen draws, on the graphics card: `scene`'s, tiled as
   *  `periodic`, over `floor`, or over the city where that is what the scene
   *  stands on, with its ice where `hasIce`. */
  _stand(device, scene, { periodic, floor, hasIce }) {
    const w = this;
    if (scene.city) floor = "city";
    const windSpeed = scene.city ? null : witnessWind(floor);
    if (floor !== "black" && !scene.oceanView) {
      throw new Error(`the floor is the ${floor}, and the scene holds no tile of it`);
    }
    if (hasIce && !scene.iceTexture) {
      throw new Error("this lighting has ice, and the scene's ice fraction " +
                      "has not been read");
    }
    w.device = device;
    w.scene = scene;
    w.voxels = scene.shape.reduce((a, n) => a * n, 1);
    w.field = new FieldOnDevice(device, {
      store: scene.store, bmin: scene.bmin, bmax: scene.bmax, periodic,
      zLevels: scene.zLevels, iceView: hasIce ? scene.iceView : null,
      nest: scene.nest });
    w.floor = floor;
    w.windSpeed = windSpeed;
    if (floor === "sea") w.field.setSurface(scene.oceanView);
    if (floor === "city") w.field.setSurface(scene.oceanView, scene.surfaceState());
  }

  /** What the sea reflects under `marcher`'s light, small: the full table
   *  comes behind the first frames (_fillSea). */
  async _firstSea(marcher, onSlab) {
    if (this.windSpeed !== null) await marcher.fillSeaSky(SEA_SKY_FIRST, { onSlab });
  }

  /** The rest of the making, once the marcher stands: the blocks the frames
   *  are drawn from, and the full table of what the sea reflects begun. */
  _open() {
    const w = this;
    const { device } = w;
    const { tauDivisor } = w.marcher;
    const uniform = (label) => device.createBuffer({
      label, size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // The frame's uniform block and the exposure meter's: the meter packs
    // its own view between frames.
    w.frameUniformBuf = uniform("witness-frame-uniforms");
    w.meterUniformBuf = uniform("witness-meter-uniforms");
    // The frame's parameters and the meter's: the sea's pixel angle is the
    // picture's, and the meter's picture is smaller.
    const params = (label) => device.createBuffer({
      label, size: w.marcher.paramsBuf.size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    w.paramsBuf = params("witness-screen-params");
    w.meterParamsBuf = params("witness-meter-params");
    w._bindGrid();
    w.settings = null;
    w.frames = 0;
    w._gridWanted = tauDivisor;
    w._gridRun = null;
    w._gridFailed = null;
    w._destroyed = false;
    w.seaRevision = 0;
    w._seaRun = null;
    w._fillSea();
  }

  /** The groups over the grid of the depth toward the sun and the even
   *  term, made again whenever the grid is (_wantGrid); the parameters,
   *  which carry the grid's divisor, are written again before the next
   *  encode. */
  _bindGrid() {
    const tau = this.marcher.tauTex.createView();
    const on = { surface: this.floor !== "black" };
    this.frameScene = this.field.sceneGroup(tau, this.frameUniformBuf, on);
    this.meterScene = this.field.sceneGroup(tau, this.meterUniformBuf, on);
    const sea = this.floor !== "city";
    this.group = this.marcher.screenGroup(this.paramsBuf, { sea });
    this.meterGroup = this.marcher.screenGroup(this.meterParamsBuf, { sea });
    this._written = { frame: null, meter: null };
  }

  /** Voxels a texel side of the grid of the depth toward the sun drawn
   *  with now: 1, 2 or 4. */
  get tauDivisor() { return this.marcher.tauDivisor; }

  /** The divisor the grid is being filled at, null when it is not. */
  get gridWanted() {
    return this._gridRun && this._gridWanted !== this.tauDivisor ? this._gridWanted : null;
  }

  /** Fill the full table of what the sea reflects in the background; the
   *  frames read the small one until it is in its place, and go on with
   *  that where the fill fails, which the console is told. In small jobs
   *  however long it takes, and to no plan as the grid's fill is: a card that
   *  cannot keep one gets jobs of a quarter second, and each is a freeze. */
  _fillSea() {
    if (this.windSpeed === null) return;
    const { marcher } = this;
    const run = marcher.fillSeaSky(SEA_SKY, {
      slabS: GRID_FILL_SLAB_S,
      onSlab: () => {
        if (this._destroyed || this.marcher !== marcher) throw NOT_WANTED;
      } }).then(() => {
      if (this._destroyed || this.marcher !== marcher) return;
      this.seaRevision += 1;
      this._bindGrid();
    }).catch((err) => {
      if (err === NOT_WANTED || this._destroyed) return;
      console.error("soar: filling the table of what the sea reflects: " +
                    `${err?.message || err}`);
    }).finally(() => { if (this._seaRun === run) this._seaRun = null; });
    this._seaRun = this.scene.readBy(run);
  }

  /** Settled when the full table of what the sea reflects is drawn with, or
   *  could not be filled. */
  get seaReady() { return this._seaRun ?? Promise.resolve(); }
  /** Whether that table is being filled: a frame drawn meanwhile shares the
   *  card with it. */
  get seaFilling() { return this._seaRun !== null; }

  /** Settled when the grid is the one the settings ask for (at once where
   *  it is); rejects where filling it failed. */
  get gridReady() { return this._gridRun ?? Promise.resolve(); }
  /** Whether the grid is being filled: a frame drawn meanwhile shares the
   *  card with the fill. */
  get gridFilling() { return this._gridRun !== null; }

  /** Whether cloud far off is read from coarse copies of the field: only
   *  glimpse's screen ever holds any (quickscreen.js holdFarCopy). */
  get farRead() { return this.field.far !== null && this.settings.farDegrees > 0; }

  /**
   * Fill the grid at `divisor` where it is not, in the background:
   * the frames go on with the grid they have until the new one is in its
   * place (LightMarcher.setTauDivisor). Returns the fill's promise, or
   * null when there is nothing to do. A fill under way at another divisor
   * is left at its next slab, its grid given back unread; asked for again
   * before then, it goes on. A divisor whose fill failed is not tried again
   * on this screen: it keeps the grid it has (which the menu shows), rather
   * than failing again at every rung of a hold.
   */
  _wantGrid(divisor) {
    this._gridWanted = divisor;
    if (this._gridRun) return this._gridRun;
    if (this.marcher.tauDivisor === divisor || divisor === this._gridFailed) return null;
    const run = (async () => {
      try {
        while (!this._destroyed && this.marcher.tauDivisor !== this._gridWanted
               && this._gridWanted !== this._gridFailed) {
          const divisor = this._gridWanted;
          try {
            await this.marcher.setTauDivisor(divisor, { onProgress: () => {
              if (this._destroyed || this._gridWanted !== divisor) throw NOT_WANTED;
            } });
          } catch (err) {
            // A screen let go takes its buffers from under the fill.
            if (err === NOT_WANTED || this._destroyed) continue;
            this._gridFailed = divisor;
            throw err;
          }
          if (!this._destroyed) this._bindGrid();
        }
      } finally {
        this._gridRun = null;
      }
    })();
    this._gridRun = this.scene.readBy(run);
    return run;
  }

  get sunAzimuth() { return this.light.sunAzimuth; }
  get sunElevation() { return this.light.sunElevation; }
  get periodic() { return this.field.periodic; }

  /** The uniform block's scene: the field, the floor at z = 0, and over the
   *  city what the city's passes read (the march's sea is its own, LmParams
   *  sea_on). */
  sceneState() { return this.field.sceneState(); }

  /**
   * The march's settings, a tier's QUALITY_PRESETS[tier].witness or a
   * still's: the march's own (lightmarch.js MARCH_SETTINGS: stepVoxels,
   * nearVoxels, onStepVoxels the ray on from the sea's step, lodDegrees the
   * angle a far step is as long as, closeAt the share of its leg's light
   * under which a ray in cloud is closed, airDtau and airDz the air's
   * longest cells, sea how the reflection is found) and `grid`, the grid's
   * rule
   * (K.WITNESS_GRID_RULES). Where the rule asks this field for another
   * grid, it is filled in the background (gridReady), and drawn with from
   * the frame after; with `fillGrid` false the frames go on with the grid in
   * hand until settings are given again with fillGrid. Returns whether the
   * march's settings changed, which is a change of the picture (so is the
   * grid's, the renderer's to see).
   */
  setSettings(settings, { fillGrid = true } = {}) {
    for (const k of MARCH_SETTINGS) {
      if (!(k === "sea" ? SEA_MODES.includes(settings[k]) : settings[k] >= 0)) {
        throw new Error(`witness's settings need ${k}; got ${JSON.stringify(settings)}`);
      }
    }
    const divisor = K.witnessGridDivisor(settings.grid, this.voxels);
    if (fillGrid) this._wantGrid(divisor);
    const key = MARCH_SETTINGS.map((k) => settings[k]).join("|");
    this.settings = { ...settings };
    if (this.settingsKey === key) return false;
    this.settingsKey = key;
    this._written = { frame: null, meter: null };
    return true;
  }

  /** Write the march's parameters for `view` (packUniforms' view: its
   *  camera's fov and its renderSize), the frame's or the meter's, where
   *  they are not written already. Before each encode. The meter marches as the
   *  lightest tier does whatever the frame does: a view then reads the same
   *  held or in flight, and in a still. */
  prepare(view, { meter = false } = {}) {
    if (!this.settings) throw new Error("witness has no settings yet: setSettings first");
    const width = view.renderSize[0];
    const fov = view.camera.fov;
    const which = meter ? "meter" : "frame";
    const settings = meter ? K.QUALITY_PRESETS.minimal.witness : this.settings;
    const key = `${meter ? "" : this.settingsKey}|${width}|${fov}`;
    if (this._written[which] === key) return;
    const sea = this.windSpeed !== null;
    this.device.queue.writeBuffer(
      meter ? this.meterParamsBuf : this.paramsBuf, 0,
      this.marcher.screenParams(width, {
        ...Object.fromEntries(MARCH_SETTINGS.map((k) => [k, settings[k]])),
        windSpeed: this.windSpeed, fov: sea ? fov : null,
        // The city's sky has the moon in it (city/nightsky.wgsl).
        sunDisc: this.floor !== "city" }));
    this._written[which] = key;
  }

  /** `view` as this screen draws it, and whether its light is the view's
   *  own: a lighting is drawn in views of its own sun and no other, so
   *  both hold or throw. (QuickScreen's light follows the view instead.) Its
   *  haze is the light's: the uniform block's is the night's. */
  under(view) {
    this.requireSun(view);
    return { ...view, haze: 0.0 };
  }
  litFor(view) {
    this.requireSun(view);
    return true;
  }

  /** Settled once the light drawn with is the view's own, all of it. */
  async lightFor(view) {
    this.requireSun(view);
    await this.seaReady;
  }

  /** Raise unless `view`'s sun is the lighting's: the sun is changed by
   *  choosing another lighting, never under one. */
  requireSun(view) {
    if (Math.abs(view.sunAzimuth - this.sunAzimuth) > 1e-6 ||
        Math.abs(view.sunElevation - this.sunElevation) > 1e-6) {
      throw new Error(`witness is lit by the sun at azimuth ${this.sunAzimuth} ` +
                      `deg, elevation ${this.sunElevation} deg; the view's is ` +
                      `${view.sunAzimuth}, ${view.sunElevation}`);
    }
  }

  /** The pipeline for the frame's sample (`guide`: with the motion guide)
   *  or the meter's linear radiance; see LightMarcher.screenPipeline. */
  pipeline({ toneMap, guide, formats }) {
    return this.marcher.screenPipeline({ toneMap, guide, formats });
  }

  /** Draw the sample into `colorAttachments` with `pipeline`, reading the
   *  frame's uniform block, or the meter's when `meter`. `band`, { width,
   *  runs }, draws those rows of a picture `width` wide and no others
   *  (lightmarch.js encodeScreen): the caller clears the attachments with
   *  the first band and loads them with the rest. `reads` is group 1, which
   *  the night city's clouds have (renderer/nightcity.js). */
  encode(encoder, colorAttachments, pipeline,
         { meter = false, band = null, reads = this.field.layouts.emptyGroup } = {}) {
    if (!this._written[meter ? "meter" : "frame"]) {
      throw new Error("witness's parameters are not written: prepare first");
    }
    encodeScreen(encoder, colorAttachments, pipeline,
                 [meter ? this.meterScene : this.frameScene, reads,
                  meter ? this.meterGroup : this.group], band);
  }

  /**
   * The loops that reached their caps since the last check, by name: {}
   * when none did. Called on every still and every CAPPED_CHECK_FRAMES
   * frames in flight. The counts are never cleared under the frames, so
   * none is lost between a read and a clear.
   */
  async takeCapped() {
    const counts = await this.marcher.cappedCounts();
    const seen = this._seenCapped ?? new Uint32Array(counts.length);
    this._seenCapped = counts;
    return Object.fromEntries(CAPPED.map((name, k) => [name, counts[k] - seen[k]])
      .filter(([, n]) => n > 0));
  }

  /** Let go of the screen, after the slab in flight where a grid or the
   *  sea's table is being filled: its passes read the marcher's buffers. */
  destroy() {
    this._destroyed = true;
    const go = () => {
      this.marcher.destroy();
      this.field.destroy();
      retireAfterSubmittedWork(this.device, this.frameUniformBuf, this.meterUniformBuf,
                               this.paramsBuf, this.meterParamsBuf);
    };
    Promise.allSettled([this._gridRun, this._seaRun]).then(go);
  }
}
