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
// The picture is made from that radiance at an exposure, and remade at once
// when the exposure moves, during the render or after it: one radiance
// image, many exposures. The exposure starts where image.py's automatic
// exposure puts it for the radiance so far, metered again at each round's
// end until the visitor moves the slider.

"use strict";

import * as K from "../constants.js";
import {
  PathTracer, loadTracerSources, loadPhasePackage, resolveFilm,
  PIXEL_WORDS, SUN_IRRADIANCE, WIND_RANGE_M_S,
} from "../pathtracer.js";
import { airNumbers, beholdPicture, beholdExposure } from "../behold.js";
import { imageDataToPng, download, timestampedName } from "../capture.js";
import { uneven } from "../levels.js";

// Rounds a run is cut into, at most: the picture refines and a stop keeps
// work at each round's end, and each end reads the whole film back.
const BEHOLD_ROUNDS = 12;
// pathtracer.js's radiance scale with no light from beyond the scene: the
// brightest channel of the sun (pathParams), which a checkpoint's film is
// summed in.
const FILM_SCALE = Math.max(...SUN_IRRADIANCE);

export const beholding = {
  /**
   * Why behold cannot trace this scene at this size, or null when it can.
   * Facts about the scene, said as such; there is no fallback.
   */
  beholdProblem(size = this.captureDimensions()) {
    const s = this.scene;
    if (!s) return "Nothing is loaded yet.";
    if (s.city) {
      return "behold traces clouds over the sea or over nothing; it has no " +
        "night city to trace. Switch the surface back to the sea to render " +
        "this field with behold.";
    }
    // A demo baked before tools/prebake_demos.py wrote the levels' heights
    // into its meta. A file always has them (the ingest reads its z).
    if (!s.zLevels) {
      return "behold cannot trace this demo yet: the copy of it here was " +
        "made without the heights of the model's levels, and without them " +
        "the cloud would be traced at the wrong heights. A field you open " +
        "yourself (Open a NetCDF file…) has them, and behold traces it.";
    }
    if (s.iceFileOutdated) {
      return "behold needs this demo's ice file, which is in an older " +
        "format. behold is unavailable here until it is updated.";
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
    return run && run.scene === this.scene ? run : null;
  },

  /**
   * Whether leaving the page would lose a picture: a run is going, or its
   * picture is not the one last saved (its samples or its exposure have
   * moved since). A finished picture is not downloaded by itself, so the
   * page asks before it goes (viewer/input.js, beforeunload).
   */
  get beholdUnsaved() {
    const run = this.beholdRun;
    if (!run) return false;
    if (run.status === "starting" || run.status === "running") return true;
    if (!run.picture) return false;
    const saved = run.saved;
    return !(saved && saved.done === run.done &&
             saved.exposure === run.look.exposure);
  },

  /** A note on what behold leaves out of this scene, or null. */
  get beholdNote() {
    return this.scene?.nested
      ? "This scene has a nest: behold traces the outer field alone."
      : null;
  },

  /** behold's tracer for this scene, built once per scene. */
  async _beholdTracer() {
    const scene = this.scene;
    const periodic = this.renderer.periodic;
    const unevenLevels = uneven(scene.zLevels);
    const held = this._beholdTracerFor;
    if (held && held.scene === scene && held.periodic === periodic) {
      return held.tracer;
    }
    held?.tracer.destroy();
    this._beholdTracerFor = null;
    const base = new URL("../shader/", import.meta.url);
    this._beholdSources ??= await loadTracerSources(base);
    this._beholdPhase ??= await loadPhasePackage(
      new URL("../phase/default.json", import.meta.url).href);
    const tracer = await PathTracer.create(
      this.device, this._beholdSources,
      { periodic, unevenLevels, fieldBricks: scene.store.bricks });
    tracer.setField({
      store: scene.store, zLevels: scene.zLevels, iceView: scene.iceView,
    });
    tracer.setOcean(scene.oceanView);
    tracer.setPhase(this._beholdPhase,
                    { peakShare: this._beholdPhase.meta.peak_share });
    this._beholdTracerFor = { scene, periodic, tracer };
    return tracer;
  },

  /** Start a run with the panel's settings, from where the camera is. */
  async startBehold() {
    if (this._capturing) return;
    const size = this.captureDimensions();
    const problem = this.beholdProblem(size);
    if (problem) {
      this.ui.say(problem, 8);
      return;
    }
    const [lo, hi] = WIND_RANGE_M_S;
    if (!(this.beholdWind >= lo && this.beholdWind <= hi)) {
      this.ui.say(`The wind is from ${lo.toFixed(2)} to ${hi} m/s over the ` +
                  "sea.", 6);
      return;
    }
    // The sea at its static offset, as behold.py lays it, so the
    // reproduction command makes this picture and not one whose waves are
    // shifted (soar moves the sea's frame with the camera's crossings).
    const cam = this.camera;
    const camera = {
      position: [...cam.position], azimuth: cam.azimuth,
      elevation: cam.elevation, fov: cam.fov, surfacePosition: null,
    };
    // The picture's tone curve and contrast are the app's. Its exposure is
    // metered on its own radiance at the first round's end (_beholdDevelop).
    const look = {
      exposure: null, gamma: this.toneMapGamma,
      whitePoint: this.toneMapWhitePoint, contrast: this.contrast,
    };
    this.beholdRun = {
      scene: this.scene, status: "starting", size, spp: this.beholdSpp,
      haze: this.beholdHaze, humidity: this.beholdHumidity,
      wind: this.beholdWind, seed: 0, look,
      relative: this.camera.relativePosition(),
      sun: [this.sunAzimuth, this.sunElevation],
      state: { ...this.renderer._sceneState(), nested: false,
               periodic: this.renderer.periodic },
      view: {
        camera, outputSize: size, renderSize: size, jitter: false,
        sunAzimuth: this.sunAzimuth, sunElevation: this.sunElevation,
        frameIndex: 0,
      },
      done: 0, seconds: 0, checkpoint: null, error: null,
      mean: null, exposureByHand: false, picture: null, saved: null,
    };
    await this._traceBehold();
  },

  /** Carry a stopped run on to its samples. */
  async resumeBehold() {
    const run = this.beholdShown;
    if (this._capturing || run?.status !== "stopped") return;
    await this._traceBehold();
  },

  /** Stop the run after the batch in flight; it keeps its last round. */
  stopBehold() {
    this.beholdRun?.controller?.abort();
  },

  /** Forget the run and its picture. */
  discardBehold() {
    if (this.beholdRun?.status === "running") return;
    this.beholdRun = null;
    this.ui.refreshBehold();
  },

  /**
   * Stop any run, wait for it, and give back the tracer: before the field
   * it traces is released (load.js), so nothing is dispatched against a
   * destroyed volume.
   */
  async releaseBehold() {
    const run = this.beholdRun;
    run?.controller?.abort();
    await run?.promise;
    this.beholdRun = null;
    this._beholdTracerFor?.tracer.destroy();
    this._beholdTracerFor = null;
    this.ui.refreshBehold();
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
      this.ui.refreshBehold();
    };
    say("behold: getting ready…", 0);
    try {
      if (this.scene.hasIce && !this.scene.iceTexture) {
        say("behold: reading the ice fraction…", 0);
        await this.readIceFraction(this.scene, () => {});
      }
      const tracer = await this._beholdTracer();
      const pixels = run.size[0] * run.size[1];
      const roundSpp = Math.max(1, Math.ceil(run.spp / BEHOLD_ROUNDS));
      const result = await tracer.trace(run.spp, {
        state: run.state, view: run.view,
        air: airNumbers({ hazeDry: run.haze, relativeHumidity: run.humidity }),
        windSpeed: run.wind, seed: run.seed, roundSpp,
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
          say(`behold: ${Math.floor(perPixel)} of ${run.spp} ` +
              `samples a pixel${eta === null ? "" : ` · ${timeLeft(eta)} left`}` +
              " · keep this tab open", fraction);
        },
        onCheckpoint: (cp) => {
          run.checkpoint = cp;
          run.done = cp.base;
          this._beholdDevelop(
            run, resolveFilm(cp.film, pixels, FILM_SCALE).mean);
          this.ui.refreshBehold();
        },
      });
      if (result.violations) {
        // Wrong where the bound was broken, so neither kept nor resumed.
        run.checkpoint = null;
        run.mean = null;
        run.picture = null;
        throw new Error(`${result.violations} reads of the cloud were above ` +
                        "the bound they are sampled against, so the picture " +
                        "would be wrong there");
      }
      if (result.film) this._beholdDevelop(run, result.mean);
      run.done = result.spp;
      if (result.complete) {
        run.status = "done";
        run.checkpoint = null;
      } else {
        run.status = "stopped";
        run.checkpoint = result.checkpoint;
        // The panel's status line says so where it is showing; a toast
        // there would cover it.
        if (!this.ui.beholdOnPanel) {
          this.ui.say(result.checkpoint
            ? `Stopped at ${result.spp} samples a pixel; Resume carries on.`
            : "Stopped before the first round ended; nothing was kept.", 5);
        }
      }
    } catch (err) {
      run.status = run.checkpoint ? "stopped" : "failed";
      run.error = err.message;
      if (!this.ui.beholdOnPanel) {
        this.ui.say(`behold could not render: ${err.message}`, 8);
      }
    } finally {
      run.controller = null;
      this._capturing = false;
      this._wake("behold finished");
      this._lastTime = performance.now();
      this.ui.refreshBehold();
    }
  },

  /**
   * Keep `mean`, the run's mean radiance so far, and make its picture: at
   * the exposure image.py's automatic exposure picks for it, unless the
   * visitor has set one. Kept in float32, as behold's RadianceImage keeps
   * it, so the CLI meters the same numbers.
   */
  _beholdDevelop(run, mean) {
    run.mean = Float32Array.from(mean);
    this._beholdMeter(run);
    this._beholdRedraw(run);
  },

  /** Meter the run's exposure on its radiance, unless the hand set it. */
  _beholdMeter(run) {
    if (run.exposureByHand) return;
    // A picture with no light at all is black at any exposure, so there is
    // nothing to meter, and the number stays as it was: the app's default
    // until there is light.
    run.look.exposure = beholdExposure(run.mean, run.look.whitePoint) ??
      run.look.exposure ?? K.DEFAULT_EXPOSURE;
  },

  /** Remake the run's picture from its radiance at its exposure. */
  _beholdRedraw(run) {
    const [w, h] = run.size;
    run.picture = new ImageData(
      beholdPicture(run.mean, w, h, run.look), w, h);
  },

  /**
   * The exposure slider: the picture is remade from the radiance at once,
   * at most once a frame, and no round's metering moves it again.
   */
  setBeholdExposure(exposure) {
    const run = this.beholdShown;
    if (!run?.mean) return;
    run.look.exposure = exposure;
    run.exposureByHand = true;
    this._beholdRedrawSoon(run);
  },

  /** Back to the metered exposure, metered now and at each round's end. */
  setBeholdAutoExposure() {
    const run = this.beholdShown;
    if (!run?.mean) return;
    run.exposureByHand = false;
    this._beholdMeter(run);
    this._beholdRedraw(run);
    this.ui.refreshBehold();
  },

  _beholdRedrawSoon(run) {
    if (this._beholdRedrawFrame) return;
    this._beholdRedrawFrame = requestAnimationFrame(() => {
      this._beholdRedrawFrame = 0;
      if (!run.mean || run !== this.beholdShown) return;
      this._beholdRedraw(run);
      this.ui.refreshBehold();
    });
  },

  /** Download the run's picture, at its exposure now, as a PNG with what
   *  made it. */
  async saveBehold() {
    const run = this.beholdShown;
    if (!run?.picture) return;
    // At the slider's value even where its redraw waits for a frame.
    this._beholdRedraw(run);
    // What the file holds: the slider or a round can move on as it encodes.
    const saving = { done: run.done, exposure: run.look.exposure };
    try {
      const blob = await imageDataToPng(run.picture, this.beholdMetadata(run));
      download(blob, timestampedName("cloudyview_behold", ".png"));
      run.saved = saving;
    } catch (err) {
      this.ui.say(`The picture could not be saved: ${err.message}`, 8);
      return;
    }
    this.ui.say(`Saved a ${run.size[0]}x${run.size[1]} behold picture, ` +
                `${run.done} samples a pixel.`, 4);
  },

  /** What made a behold picture, so it can be made again. */
  beholdMetadata(run) {
    const n = (v) => Number(v).toPrecision(12).replace(/\.?0+$/, "");
    const q = (v) => (/\s/.test(String(v)) ? JSON.stringify(String(v))
                                            : String(v));
    const source = this.scene.sourceName ?? "<your-file.nc>";
    const group = this.scene.groupPath ?? null;
    return {
      schema: "cloudyview.render.v1",
      source: {
        path: this.scene.sourceName ?? null,
        liquid_var: this.scene.liquidVar ?? null,
        ice_var: this.scene.iceVar ?? null,
        ...(this.scene.coarsen ? { coarsen: this.scene.coarsen } : {}),
      },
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
        wind_speed: run.wind,
        peak_share: this._beholdPhase?.meta.peak_share ?? null,
        periodic: run.state.periodic,
        exposure: run.look.exposure,
        tone_map_gamma: run.look.gamma,
        tone_map_white_point: run.look.whitePoint,
        contrast: run.look.contrast,
      },
      timestamp: new Date().toISOString(),
      reproduction_command: [
        "behold", q(source), "--spp", String(run.spp),
        "--size", String(run.size[0]), String(run.size[1]),
        ...(group ? ["--group", q(group)] : []),
        ...this._selectionFlags(q),
        "--camera-position", ...run.relative.map(n),
        "--camera-azimuth", n(run.view.camera.azimuth),
        "--camera-elevation", n(run.view.camera.elevation),
        "--fov", n(run.view.camera.fov),
        "--sun-azimuth", n(run.sun[0]), "--sun-elevation", n(run.sun[1]),
        "--haze", n(run.haze), "--relative-humidity", n(run.humidity),
        "--wind-speed", n(run.wind), "--seed", String(run.seed),
        ...(run.state.periodic ? ["--periodic"] : []),
        "--exposure", n(run.look.exposure), "--gamma", n(run.look.gamma),
        "--white-point", n(run.look.whitePoint),
        "--contrast", n(run.look.contrast),
      ].join(" "),
    };
  },
};

/** A duration that reads at its own size. */
export function timeLeft(seconds) {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}
