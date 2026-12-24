// Viewer methods (beholding). A still path traced by behold in the browser:
// the capture panel's second renderer. Where soar marches the light, behold
// follows it (pathtracer.js, the shader cloudyview.behold runs), so its
// picture is the physics without tuning, and it takes minutes, not a frame.
//
// One run at a time, held in `this.beholdRun`: what it traces (fixed when it
// starts, so a stopped run resumes the same picture whatever the camera has
// done since), how far it has got, and its mean radiance so far, kept from
// the end of each round. A stop keeps the last round's end, and Resume
// carries on from there.
//
// The picture is made from that radiance at the camera's settings on the panel
// (developing.js). Its automatic exposure is image.py's, for the radiance so
// far, metered again at each round's end.

"use strict";

import * as K from "../constants.js";
import {
  PathTracer, loadTracerSources, resolveFilm,
  PIXEL_WORDS, SUN_IRRADIANCE, WIND_RANGE_M_S,
} from "../pathtracer.js";
import { airNumbers } from "../behold.js";
import { autoExposure } from "../autoexposure.js";
import { kindOf } from "../crystals.js";
import { hazeDryOfKm } from "../hazescale.js";
import { fieldForm } from "../lightbake.js";
import { loadPhase } from "../witnessscreen.js";

// The picture refines, and a stop keeps work, at each round's end: about every
// ROUND_S seconds, or less often where that end (the whole film read back and
// its picture made) would be more than ROUND_END_SHARE of the time.
const ROUND_S = 1.0;
const ROUND_END_SHARE = 0.1;
// pathtracer.js's radiance scale with no light from beyond the scene: the
// brightest channel of the sun (pathParams), which a checkpoint's film is
// summed in.
const FILM_SCALE = Math.max(...SUN_IRRADIANCE);

export const beholding = {
  /** The air behold traces in: the view's, at the haze chosen by hand where
   *  one was. { hazeDry, relativeHumidity } */
  get beholdAir() {
    const air = this.flownAir;
    return this.beholdHazeKm === null ? air
      : { ...air, hazeDry: hazeDryOfKm(this.beholdHazeKm, air.relativeHumidity) };
  },

  /**
   * Why behold cannot trace this scene at this size, or null when it can.
   * Facts about the scene, said as such; there is no fallback.
   */
  beholdProblem(size = this.captureDimensions()) {
    const s = this.scene;
    if (!s) return "Nothing is loaded yet.";
    if (s.city) {
      return "Behold does not render the night city.";
    }
    const filmBytes = size[0] * size[1] * PIXEL_WORDS * 4;
    const most = this.device.limits.maxStorageBufferBindingSize;
    if (filmBytes > most) {
      return `At ${size[0]}x${size[1]} the picture needs ` +
        `${(filmBytes / 2 ** 20).toFixed(0)} MB of film, more than this GPU ` +
        `lets one buffer hold (${(most / 2 ** 20).toFixed(0)} MB). Pick a ` +
        "smaller size.";
    }
    return null;
  },

  /** The run of the field being flown, or null. */
  get beholdShown() {
    const run = this.beholdRun;
    return run && !run.gone && run.scene === this.scene ? run : null;
  },

  /**
   * Whether leaving the page would lose a picture: a run is going, or its
   * picture is not the one last saved (its samples or its camera have
   * moved since). A finished picture is not downloaded by itself, so the
   * page asks before it goes (viewer/input.js, beforeunload).
   */
  get beholdUnsaved() {
    const run = this.beholdRun;
    if (!run || run.gone) return false;
    if (run.status === "starting" || run.status === "running") return true;
    return Boolean(run.picture) && !this.imageSaved(run);
  },

  /** behold's tracer for this scene, built once per scene. */
  async _beholdTracer() {
    const scene = this.scene;
    const periodic = this.renderer.periodic;
    const { nested, uneven: unevenLevels, bricks } = fieldForm(scene, periodic);
    const held = this._beholdTracerFor;
    if (held && held.scene === scene && held.periodic === periodic) {
      return held.tracer;
    }
    held?.tracer.destroy();
    this._beholdTracerFor = null;
    const base = new URL("../shader/", import.meta.url);
    this._beholdSources ??= await loadTracerSources(base);
    const tracer = await PathTracer.create(
      this.device, this._beholdSources,
      { periodic, unevenLevels, nested, fieldBricks: bricks });
    tracer.setField({
      store: scene.store, zLevels: scene.zLevels, iceView: scene.iceView,
      nest: scene.nest, box: { bmin: scene.bmin, bmax: scene.bmax },
    });
    tracer.setOcean(scene.oceanView);
    this._beholdTracerFor = { scene, periodic, tracer };
    return tracer;
  },

  /** Give back the tracer once no run uses it: the field it holds has changed
   *  (load.js removeNest). A picture made with it stays. */
  async _dropBeholdTracer() {
    const run = this.beholdRun;
    run?.controller?.abort();
    await run?.promise;
    this._beholdTracerFor?.tracer.destroy();
    this._beholdTracerFor = null;
  },

  /** Start a run with the panel's settings, from where the camera is. */
  async startBehold() {
    if (this.beholdRun?.gone) await this.dropBehold();
    if (this._capturing) return;
    const size = this.captureDimensions();
    const problem = this.beholdProblem(size);
    if (problem) {
      this.ui.say(problem, 8);
      return;
    }
    const [lo, hi] = WIND_RANGE_M_S;       // the panel's slider keeps to it
    if (!(this.beholdWind >= lo && this.beholdWind <= hi)) {
      throw new Error(`the wind over the sea is from ${lo.toFixed(2)} to ` +
                      `${hi} m/s; got ${this.beholdWind}`);
    }
    // The sea at its static offset, as behold.py lays it, so the
    // reproduction command makes this picture and not one whose waves are
    // shifted (soar moves the sea's frame with the camera's crossings).
    const cam = this.camera;
    const camera = {
      position: [...cam.position], azimuth: cam.azimuth,
      elevation: cam.elevation, fov: cam.fov, surfacePosition: null,
    };
    this._dropImage(this.beholdRun);
    this.beholdRun = {
      kind: "behold", ...this._imageStart("behold"), metered: null, over: null,
      negative: null, picture: null, camera: null, saved: null,
      scene: this.scene, nest: this.scene.nest, status: "starting", size,
      spp: this.beholdSpp,
      haze: this.beholdAir.hazeDry, humidity: this.beholdAir.relativeHumidity,
      crystals: this.stillCrystals, wind: this.beholdWind, seed: 0,
      relative: this.camera.relativePosition(),
      sun: [this.sunAzimuth, this.sunElevation],
      state: { bmin: this.scene.bmin, bmax: this.scene.bmax,
               periodic: this.renderer.periodic, fieldShape: this.scene.store.shape,
               nested: this.scene.nested, nestBmin: this.scene.nest?.bmin,
               nestBmax: this.scene.nest?.bmax,
               oceanZ: 0, oceanReflectance: K.DEFAULT_OCEAN_REFLECTANCE,
               ...this.scene.surfaceState() },
      view: {
        camera, outputSize: size, renderSize: size,
        sunAzimuth: this.sunAzimuth, sunElevation: this.sunElevation,
        frameIndex: 0,
      },
      done: 0, seconds: 0, checkpoint: null, error: null,
    };
    await this._traceBehold();
  },

  /** Carry a stopped run on to its samples. */
  async resumeBehold() {
    const run = this.beholdShown;
    if (this._capturing || run?.status !== "stopped") return;
    if (run.nest !== this.scene.nest) {
      this.ui.say("This picture is of the field with its nest, which has been " +
                  "removed, so it cannot be carried on. Render it again.", 8);
      return;
    }
    await this._traceBehold();
  },

  /** Stop the run after the batch in flight; it keeps its last round. */
  stopBehold() {
    this.beholdRun?.controller?.abort();
  },

  /** Let go of the run and its picture: gone at once from the panel, and
   *  from the card when the batch in flight has ended. */
  async dropBehold() {
    const run = this.beholdRun;
    if (!run) return;
    run.gone = true;
    run.controller?.abort();
    await run.promise;
    this._dropImage(run);
    if (this.beholdRun === run) this.beholdRun = null;
  },

  /**
   * Stop any run, wait for it, and give back the tracer: before the field
   * it traces is released (load.js), so nothing is dispatched against a
   * destroyed volume.
   */
  async releaseBehold() {
    await this.dropBehold();
    this._beholdTracerFor?.tracer.destroy();
    this._beholdTracerFor = null;
    this.ui.refreshImage();
  },

  _traceBehold() {
    const run = this.beholdRun;
    run.promise = this._traceBeholdRun(run);
    return run.promise;
  },

  async _traceBeholdRun(run) {
    this._capturing = true;
    this._wake("behold");
    run.status = "running";
    run.error = null;
    const controller = new AbortController();
    run.controller = controller;
    const resume = run.checkpoint;
    const t0 = performance.now();
    // The rate is measured from the first batch on: before it are the
    // tracer's compile and the sun's guide, which no later sample pays.
    let first = null;
    const say = (text, fraction) => {
      run.progress = text;
      run.fraction = fraction;
      this.ui.refreshImage();
    };
    say("Behold: getting ready…", 0);
    try {
      if (this.scene.hasIce && !this.scene.iceTexture) {
        say("Behold: reading the ice fraction…", 0);
        await this.readIceFraction(this.scene, () => {});
      }
      const tracer = await this._beholdTracer();
      const phase = await loadPhase(run.crystals);
      run.peakShare = phase.meta.peak_share;
      tracer.setPhase(phase, { peakShare: run.peakShare });
      const pixels = run.size[0] * run.size[1];
      run.negative ??= await this._newNegative(run.size, { linear: true });
      const result = await tracer.trace(run.spp, {
        state: run.state, view: run.view,
        air: airNumbers({ hazeDry: run.haze, relativeHumidity: run.humidity }),
        windSpeed: run.wind, seed: run.seed, roundSpp: roundLengths(),
        signal: controller.signal, resume,
        onProgress: ({ samples, total }) => {
          const now = performance.now();
          const perPixel = samples / pixels;
          first ??= { now, perPixel };
          const rate = (perPixel - first.perPixel) /
                       ((now - first.now) / 1000);
          const eta = rate > 0 ? (run.spp - perPixel) / rate : null;
          const fraction = samples / total;
          run.seconds = (now - t0) / 1000;
          say(`Behold: ${Math.floor(perPixel)} of ${run.spp} ` +
              `samples per pixel${eta === null ? "" : ` · ${timeLeft(eta)} left`}` +
              " · keep this tab open", fraction);
        },
        onCheckpoint: async (cp) => {
          run.checkpoint = cp;
          await this._beholdDevelop(
            run, resolveFilm(cp.film, pixels, FILM_SCALE).mean, cp.base);
        },
      });
      if (result.violations) {
        // Wrong where the bound was broken, so neither kept nor resumed.
        run.checkpoint = null;
        run.picture = null;
        throw new Error(`${result.violations} reads of the cloud were above ` +
                        "the bound they are sampled against, so the picture " +
                        "would be wrong there");
      }
      if (result.film) await this._beholdDevelop(run, result.mean, result.spp);
      if (result.complete) {
        run.status = "done";
        run.checkpoint = null;
      } else {
        run.status = "stopped";
        run.checkpoint = result.checkpoint;
        // The panel's status line says so where it is showing; a toast
        // there would cover it.
        if (!run.gone && !this.ui.beholdOnPanel) {
          this.ui.say(result.checkpoint
            ? `Stopped at ${result.spp} samples per pixel; Resume carries on.`
            : "Stopped before the first round ended; nothing was kept.", 5);
        }
      }
    } catch (err) {
      run.status = run.checkpoint ? "stopped" : "failed";
      run.error = err.message;
      if (!run.gone && !this.ui.beholdOnPanel) {
        this.ui.say(`Behold could not render: ${err.message}`, 8);
      }
    } finally {
      run.controller = null;
      this._capturing = false;
      this._wake("behold finished");
      this._lastTime = performance.now();
      this.ui.refreshImage();
    }
  },

  /** Keep the run's mean radiance after `spp` samples a pixel, and make its
   *  picture. */
  async _beholdDevelop(run, mean, spp) {
    const scale = SUN_IRRADIANCE.map((s) => Math.PI / s);
    run.negative.put(mean, scale);
    run.metered = autoExposure(mean, { size: run.size, scale });
    run.done = spp;
    await this._develop(run);
  },

  /** What made a behold picture, so it can be made again. */
  beholdMetadata(run) {
    return {
      schema: "cloudyview.render.v1",
      source: this._sourceBlock(),
      camera: {
        position: run.relative, azimuth: run.view.camera.azimuth,
        elevation: run.view.camera.elevation, fov: run.view.camera.fov,
      },
      sun: { azimuth: run.sun[0], elevation: run.sun[1] },
      render: {
        renderer: "behold-web",
        size: run.size,
        spp: run.done,
        spp_asked: run.spp,
        complete: run.status === "done",
        seed: run.seed,
        haze: run.haze,
        relative_humidity: run.humidity,
        ice: kindOf(run.crystals),
        wind_speed: run.wind,
        peak_share: run.peakShare,
        periodic: run.state.periodic,
        nest: run.nest?.name ?? null,
        exposure: run.camera.exposure,
        tone_map_gamma: run.camera.gamma,
        tone_map_white_point: run.camera.whitePoint,
        contrast: run.camera.contrast,
      },
      timestamp: new Date().toISOString(),
      reproduction_command: this.beholdCommand({
        nest: run.nest?.name ?? null, relative: run.relative,
        camera: run.view.camera, sun: run.sun, size: run.size, spp: run.spp,
        haze: run.haze, humidity: run.humidity, crystals: run.crystals,
        wind: run.wind, seed: run.seed,
        periodic: run.state.periodic, look: run.camera,
      }),
    };
  },
};

/**
 * The samples of each round of a run in turn, for PathTracer.trace: one, then
 * as many as the last round says take ROUND_S, at most four times as many as
 * it. A round's end is what passes between its last sample and the next's.
 */
function roundLengths() {
  let spp = 0, asked = 0;
  return ({ traced }) => {
    const now = performance.now() / 1000;
    if (spp === 0) {
      spp = 1;
    } else {
      const want = Math.max(ROUND_S, (now - traced) / ROUND_END_SHARE);
      const rate = spp / Math.max(traced - asked, 1e-3);
      spp = Math.max(1, Math.min(4 * spp, Math.round(want * rate)));
    }
    asked = now;
    return spp;
  };
}

/** A duration that reads at its own size. */
export function timeLeft(seconds) {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}
