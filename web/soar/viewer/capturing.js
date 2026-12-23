// Viewer methods (capturing). Stills, track recording and track video: what a
// capture marches, and the three captures themselves.

"use strict";

import * as K from "../constants.js";
import { cameraWorldOrigin, worldToRelative } from "../camera.js";
import {
  trackPayload, resampleTrack, resampledFrameCount, knocksDue,
  MAX_TRACK_SECONDS,
} from "../track.js";
import {
  renderStill, imageDataToPng, download, timestampedName, createOfflineTarget,
  renderAccumulated, captureFrames, Readback, STILL_MARCH_SHARE,
} from "../capture.js";
import { autoExposureTarget } from "./exposure.js";
import { timeLeft } from "./beholding.js";
import { mod360 } from "../spectral.js";

// How long a still has to have been drawn before its time left is said (s):
// the first samples' times are too rough to count on, and a still done by
// then needs none.
const TIME_LEFT_AFTER_S = 3;

// What a capture's signal is aborted with: it was cancelled, not stopped by
// a fault.
const CANCELLED = new Error("cancelled");

/** Why witness has no still for a view no lighting is for: Thomas's words,
 *  the second sentence where the menu has that panel. */
const NOT_COMPUTED = "Photon density field not yet computed for Witness.";
const WHERE_COMPUTED = "Compute it in the Lighting model panel.";

export const capturing = {
  /**
   * A still or a video takes the renderer, until _endCapture: the live loop
   * waits, and the work's progress is shown with a Cancel: on the render panel
   * for its `still` (renderImage), else on a panel of its own, the menu shut.
   * Gives the signal its work is to heed at every wait. Cancelled, nothing
   * of it is shown or saved.
   */
  _beginCapture(stage, still = null) {
    const abort = new AbortController();
    const capture = { abort, still };
    capture.ended = new Promise((resolve) => { capture.end = resolve; });
    this._capture = capture;
    this._capturing = true;
    this._wake("capture");
    if (still) this._syncChrome();
    else this.ui.close();
    this._captureProgress(stage, 0);
    return abort.signal;
  },

  /** How far the still or video is, under what is being done. */
  _captureProgress(stage, fraction) {
    const { abort, still } = this._capture;
    if (abort.signal.aborted) return;                 // it says "Cancelling…"
    if (still) {
      Object.assign(still, { stage, fraction });
      this.ui.refreshStill();
      return;
    }
    this.ui.showProgress(stage, fraction, () => this.cancelCapture());
  },

  /** Stop the still or video being made: Esc, its Cancel, and the viewer
   *  ending. It stops at the next band or sample, and says so once it has. */
  cancelCapture() {
    if (!this._capture || this._capture.abort.signal.aborted) return;
    this._capture.abort.abort(CANCELLED);
    const { still } = this._capture;
    if (still) {
      still.status = "stopping";
      this.ui.refreshStill();
    } else {
      this.ui.progressStopping();
    }
  },

  /** Give the renderer back to the live loop. */
  _endCapture() {
    const { end } = this._capture;
    this._capture = null;
    this._capturing = false;
    this.ui.hideProgress();
    this._syncChrome();
    // The capture owned the renderer's quality state and its accumulation;
    // whatever the live view was converging towards is gone, and the loop
    // may have been asleep when the capture began.
    this._wake("capture finished");
    this._lastTime = performance.now();
    end();
  },

  /**
   * `work(signal)` as a capture, with glimpse or witness (`kind`) drawing,
   * whichever is flown: its light made ready
   * first, and the flight's renderer put back after, however it ends.
   */
  async _captureWith(kind, stage, work, still = null) {
    const flown = this.renderer.rendererKind;
    const signal = this._beginCapture(stage, still);
    try {
      if (kind === "glimpse") await this._prepareGlimpse();
      else await this._holdForStill(signal);
      signal.throwIfAborted();
      if (kind !== flown) this.renderer.setRendererKind(kind);
      return await work(signal);
    } finally {
      try {
        if (this.renderer.rendererKind !== flown) {
          this.renderer.setRendererKind(flown);
        }
        // glimpse drawn from witness made its light again, finished or not:
        // witness lets it go.
        if (flown === "witness") this.renderer.releaseGlimpse();
      } finally {
        this._endCapture();
      }
    }
  },

  /** The renderer an image from the render panel is made with: the one
   *  chosen there, else the one flown, "glimpse" or "witness" ("behold"
   *  has its own run, viewer/beholding.js). */
  get captureKind() {
    return this.captureRenderer ?? this.renderer.rendererKind;
  },

  /** Whether witness can draw this view with the lighting held: made for the
   *  field as it tiles and for the sun the view is under, as a lighting is
   *  never drawn under another. */
  get _heldLightFits() {
    const w = this.renderer.witness;
    return Boolean(w) && w.periodic === this.renderer.periodic
      && this.sunAzimuth === mod360(w.sunAzimuth) && this.sunElevation === w.sunElevation;
  },

  /**
   * The case's ready-made lighting that a witness still of this view loads
   * first, by its place in sceneLightings; null where none is for this sun
   * and tiling. Nor where one computed here is held: it took its visitor a
   * wait that a still does not throw away.
   */
  get stillLighting() {
    const w = this.renderer.witness;
    if (!this.readyMadeFitsTiling || (w && w.lightingIndex == null)) return null;
    const index = this.sceneLightings.findIndex(({ sun }) =>
      mod360(sun.azimuth) === this.sunAzimuth && sun.elevation === this.sunElevation);
    return index < 0 ? null : index;
  },

  /** Why witness cannot make a still of this view, or null when it can,
   *  from the lighting held or a ready-made one loaded first. */
  witnessStillWhyNot() {
    const why = this.witnessUnavailable;
    if (why) return why;
    if (this._heldLightFits || this.stillLighting !== null) return null;
    return this.ui.allows("lightingModel") ? `${NOT_COMPUTED} ${WHERE_COMPUTED}`
                                           : NOT_COMPUTED;
  },

  /** Hold the lighting a witness still of this view is drawn from
   *  (stillLighting), where the one held is not it; a cancel ends it. */
  async _holdForStill(signal) {
    if (this._heldLightFits) return;
    const { scene } = this;
    const screen = await this._readyMadeScreen(
      scene, this.stillLighting,
      (message, share) => {
        signal.throwIfAborted();
        this._captureProgress(message, share ?? 0);
      });
    if (this.scene !== scene) {
      screen.destroy();
      throw new Error("another field was opened");
    }
    await this._holdScreen(screen);
    if (!this._heldLightFits) {
      throw new Error("the lighting loaded is not for this sun and tiling");
    }
  },

  /** A witness still's march (K.WITNESS_STILL), with the march
   *  toward the sun before the grid chosen in the render panel. */
  witnessStillSettings() {
    if (!K.WITNESS_STILL_NEAR.includes(this.witnessStillNear)) {
      throw new Error(`a witness still marches ${K.WITNESS_STILL_NEAR.join(", ")} ` +
                      `voxels toward the sun first; got ${this.witnessStillNear}`);
    }
    return { ...K.WITNESS_STILL, nearVoxels: this.witnessStillNear };
  },

  /** A witness still's look: High's parked look, metered (witness reads
   *  its exposure; the haze and LOD are glimpse's and ride along unread),
   *  marched with witnessStillSettings at `rays` per pixel. */
  _witnessStillLook(rays) {
    if (!K.WITNESS_STILL_RAYS.includes(rays)) {
      throw new Error(`a witness still takes ${K.WITNESS_STILL_RAYS.join(", ")} ` +
                      `rays per pixel; got ${rays}`);
    }
    return { ...this._captureLook("high"), tier: "witness", rays, meter: true };
  },
  /**
   * Whether any of the three look settings a capture tier owns is hand-set.
   * When it is, the capture panels select "Custom" by default: the session's
   * values verbatim, because a named tier is the PURE preset and would
   * silently discard exactly what the user just set.
   */
  get _lookIsCustom() {
    return this._byHand.has("haze") || this._byHand.has("lod")
      || this._byHand.has("autoExposure");
  },

  /** The still panel's tier. Stored null = not explicitly picked. */
  get captureStillTier() {
    return this._captureStillTier ?? (this._lookIsCustom ? "custom" : "high");
  },

  set captureStillTier(tier) { this._captureStillTier = tier; },

  /** The video's, drawn by the renderer flown. */
  get captureVideoTier() {
    return this._captureVideoTier ?? (this._lookIsCustom ? "custom" : "high");
  },

  set captureVideoTier(tier) { this._captureVideoTier = tier; },

  /**
   * The QUALITY_PRESETS tier a capture at `tier` renders with. "Custom" is
   * the session's look on the LIVE tier's lighting method and parked spp —
   * there is no custom row in the preset table, deliberately.
   */
  capturePresetTier(tier) {
    if (tier === "custom") return this.qualityTier ?? K.DEFAULT_QUALITY_TIER;
    if (!(tier in K.QUALITY_PRESETS)) {
      throw new Error(`unknown capture tier '${tier}'.`);
    }
    return tier;
  },

  /**
   * Everything a capture at `tier` marches that is not the camera: the tier
   * name it will be recorded under, the preset that supplies lighting method
   * and spp, and the look — haze, LOD, exposure.
   *
   * A NAMED tier is the pure parked preset, full stop:
   * the tier's haze default and its parked LOD — the tier table over clouds,
   * CITY_PARKED_LOD_STRENGTH over the city — with the session's hand-set
   * values deliberately NOT mixed in. A hand-set look selects the Custom
   * tier instead, which carries it verbatim, and a named tier means the
   * same picture on every machine and every session.
   *
   * `meter` says the exposure is still to be measured: the tier's AE default
   * is on, so _meterCaptureExposure replaces `exposure` with the converged
   * target before the march. Custom never meters — the session's exposure is
   * already where the live loop (or the hand) put it. hazeHeightDependent is
   * not tier-varying, so the session value rides through either way.
   */
  _captureLook(tier) {
    if (tier === "custom") {
      return {
        tier: "custom", preset: this.capturePresetTier(tier),
        haze: this.haze, hazeHeightDependent: this.hazeHeightDependent,
        lodStrength: this.lodStrength,
        exposure: this.exposure, meter: false,
      };
    }
    this.capturePresetTier(tier);   // validates the name
    return {
      tier, preset: tier,
      haze: this.tierHaze(tier),
      hazeHeightDependent: this.hazeHeightDependent,
      lodStrength: this.scene?.city
        ? K.CITY_PARKED_LOD_STRENGTH : K.QUALITY_PRESETS[tier].lodStrength,
      exposure: K.DEFAULT_EXPOSURE,
      meter: Boolean(K.QUALITY_PRESETS[tier].autoExposure),
    };
  },

  /** The per-frame view kwargs a capture at `look` marches. */
  _captureViewKwargs(look) {
    return {
      ...this._viewKwargs({ lodStrength: look.lodStrength,
                            tier: look.preset }),
      haze: look.haze,
      hazeHeightDependent: look.hazeHeightDependent,
      exposure: look.exposure,
    };
  },

  /**
   * The exposure a capture applies, decided ONCE at capture start — no
   * glide, no deadband: nobody watches a capture converge, and for a video a
   * per-frame meter would flicker, so one metered still exposure holds for
   * the whole file. Metered with the CAPTURE's view kwargs (its haze and
   * LOD change the luminance), against the live renderer state. A live
   * meter's readback may still be in
   * flight (one is ever allowed; that is the only null); it always resolves,
   * so wait it out rather than skipping the metering. A meter that fails
   * throws, and fails the capture with it. A meter that saw no light keeps
   * DEFAULT_EXPOSURE, the live loop's own ignore rule.
   */
  async _meterCaptureExposure(look, size, overrides = {}) {
    if (!look.meter) return look.exposure;
    // The light first, all of it, of the capture's own sun and haze: the
    // exposure must not depend on how far the making of it had got.
    const view = { ...this._captureViewKwargs(look), ...overrides };
    await this.renderer.lightReady(view);
    for (;;) {
      const highlight = await this.renderer.meterLuminance(size, view);
      if (highlight !== null) {
        return highlight > 0
          ? autoExposureTarget(highlight, this.toneMapWhitePoint)
          : K.DEFAULT_EXPOSURE;
      }
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
  },

  /**
   * R: start or stop recording the flight path.
   *
   * What is recorded is the track, not the pixels — where the camera was and
   * when, once per rendered frame. The video is made afterwards by flying
   * that path again at an exact frame rate with the accumulation converged,
   * which is a picture the live view never shows you and a screen recording
   * cannot produce.
   */
  toggleTrackRecording() {
    if (this.recorder.recording) { this._finishTrackRecording(); return; }
    // A still or a video has the renderer, and the flight waits for it.
    if (this._capturing) return;
    // After a still the flight stands paused with no panel up, and a paused
    // flight has nothing to record: R flies on, and records that.
    if (this.paused) this.resume();
    this.recorder.start();
    this.flownTrack = null;
    // The track's lens: the switch as it stands now, recorded in the header
    // and flown by the video; and a dry start, as every replay starts dry.
    this._trackLensWater = this.lensWater;
    this._trackPausedS = 0.0;
    this.renderer.resetLens();
    // A recording holds the loop awake outright — a track's samples are its
    // timeline, and a sleeping loop would record a pause as nothing at all.
    this._wake("track recording");
    this.ui.say(
      "Recording the flight path. Press R to stop. It stops by itself after " +
      `${Math.round(MAX_TRACK_SECONDS / 60)} minutes.`, 4, "recording");
  },

  /** Stop recording and offer what was caught. */
  _finishTrackRecording(reachedLimit = false) {
    const samples = this.recorder.stop();
    this.ui.unsay("recording");
    if (samples.length < 2) {
      this.ui.say("Too short to be a track, so nothing was recorded.", 3);
      return;
    }
    this.pause();
    if (reachedLimit) {
      this.ui.say(
        `Recording stopped at ${Math.round(MAX_TRACK_SECONDS / 60)} minutes, ` +
        "the longest a track can be.", 6);
    }
    this.flownTrack = { samples, knocks: this.recorder.knocks };
    this.ui.open("track");
  },

  /** How many video frames a track becomes at the chosen rate. */
  trackFrameCount(samples) {
    return resampledFrameCount(samples, this.videoFps);
  },

  /**
   * Fly a recorded track again, offline, and encode it.
   *
   * Every output frame is rendered with the accumulation converged — the
   * picture the live view only reaches when you stop moving — and stamped
   * with the timestamp the track says it has, not the one the clock says.
   * That is the whole argument for WebCodecs over screen capture: a frame
   * may take six seconds to converge and the video is still 30 seconds long.
   */
  async renderTrackVideo(samples, knocks = []) {
    if (this._capturing) return;
    const { VideoWriter, evenSize } = await import("../video.js");

    // Even before the offscreen texture is made, not after: H.264 refuses odd
    // dimensions, and every frame has to be the size the encoder was told.
    const size = evenSize(this.captureDimensions());
    // Over the city the positions go straight between samples: those are
    // the moves the collider cleared (track.js linear()).
    const frames = resampleTrack(samples, this.videoFps,
                                 { periodic: this.renderer.periodic,
                                   linearPosition: Boolean(this.scene.city) });

    let writer = null, target = null, readback = null, offline = false;
    const signal = this._beginCapture("Choosing a codec…");
    try {
      // The replay flies the flyer from the track's first pose, not from
      // wherever the live flight left it.
      this.flyer?.calm();
      writer = new VideoWriter({
        width: size[0], height: size[1], fps: this.videoFps,
      });
      const chosen = await writer.init();
      for (const warning of writer.warnings ?? []) console.warn(warning);

      // The capture's look, decided once for the whole video — including
      // the exposure, metered on the first frame and then HELD
      // (_trackLook).
      const look = await this._trackLook(size, frames[0]);

      target = createOfflineTarget(this.device, size, "soar-video");
      // One staging buffer for the whole video, like the target: made per
      // frame, their freed memory outran the driver's reclaiming on long
      // videos (capture.js Readback).
      readback = new Readback(this.device, size);
      await this.renderer.beginOffline(look.preset, { signal });
      offline = true;
      const framesPerVideoFrame = captureFrames(look.preset);
      // A video's lens starts dry and steps by the resampled track's own
      // frame interval — what `soar TRACK.json` steps it by — never by how
      // long a frame took to render; on or off as the track was flown (the
      // header says the same).
      this.renderer.resetLens();
      const lensWater = this._trackLensWater ?? this.lensWater;

      const t0 = performance.now();
      for (let i = 0; i < frames.length; i++) {
        signal.throwIfAborted();
        const pose = this._trackPose(frames[i]);
        const overlays = this.captureOverlays
          ? this._offlineOverlays(pose, size, 1.0 / this.videoFps, look,
                                  knocksDue(knocks,
                                            i > 0 ? frames[i - 1].t : -Infinity,
                                            frames[i].t))
          : [];
        await renderAccumulated(
          this.renderer, target.view, size,
          // The frame's own scene clock: the city's steam moves as it
          // moved in flight, one video frame at a time, however many passes
          // each frame accumulates.
          { ...this._captureViewKwargs(look),
            camera: pose, frameIndex: i * 1024,
            sceneTime: frames[i].sceneTime },
          framesPerVideoFrame, {
            overlays, signal,
            lens: lensWater
              ? { dt: i > 0 ? frames[i].t - frames[i - 1].t : 0.0 } : null,
          });
        await writer.addFrame(await readback.read(target.texture), i);

        const done = (i + 1) / frames.length;
        const rate = (i + 1) / ((performance.now() - t0) / 1000);
        const eta = (frames.length - i - 1) / Math.max(rate, 1e-6);
        this._captureProgress(
          `Frame ${i + 1} of ${frames.length} · ${chosen.label} · ` +
          `${timeLeft(eta)} left`, done);
      }

      this._captureProgress("Finishing the file…", 1);
      const blob = await writer.finish();
      signal.throwIfAborted();
      download(blob, timestampedName("cloudyview_soar", writer.fileExtension));
      this.ui.say(
        `Saved ${frames.length} frames as ${writer.fileExtension} ` +
        `(${(blob.size / 1e6).toFixed(1)} MB, ${chosen.label}).`, 6);
    } catch (err) {
      await writer?.abort();
      this.ui.say(err === signal.reason
        ? "Video cancelled; nothing was saved."
        : `Could not make the video: ${err.message}`, 6);
    } finally {
      try {
        target?.texture.destroy();
        readback?.destroy();
        if (offline) this.renderer.endOffline();
        // The video stepped the lens along the track; the live flight
        // resumes with a dry one rather than the replay's last drops.
        this.renderer.resetLens();
        // And back to the live flight, which the replay's last pose is not.
        this.flyer?.calm();
      } finally {
        this._endCapture();
      }
    }
  },

  /**
   * The camera pose a resampled track frame renders from. The frame's
   * surface offset rides on the pose the same way the camera origin does —
   * packUniforms derives u.surface_offset from a pose that carries a surfacePosition
   * (world metres, like the live camera's).
   */
  _trackPose(frame) {
    return {
      position: cameraWorldOrigin(
        frame.position, this.scene.bmin, this.scene.bmax),
      azimuth: frame.azimuth,
      elevation: frame.elevation,
      fov: frame.fov,
      surfacePosition: frame.surfacePosition.map(
        (share) => share * this.scene.surfacePeriod),
    };
  },

  /** The overlays an offline frame draws, laid out for that frame's size.
   *  `look` is the CAPTURE's, so the flyer is exposed like the picture it
   *  flies in and the minimap carries that picture's haze, not the session's
   *  it was launched from. */
  _offlineOverlays(pose, size, dt, look, knocks = []) {
    const haze = look.haze;
    const overlays = [];
    if (this.flyer && this.flyerEnabled) {
      this.flyer.update(dt, pose);
      // A crash in the recorded flight: the pose already carries the
      // bounce, fall and shake; the tumble is the flyer's, handed over here
      // at the age it has on this frame.
      for (const knock of knocks) this.flyer.knock(knock);
      this.flyer.writeUniforms(pose, size, {
        sunAzimuth: this.sunAzimuth, sunElevation: this.sunElevation,
        exposure: look.exposure,
        toneMapGamma: this.toneMapGamma,
        toneMapWhitePoint: this.toneMapWhitePoint,
        contrast: this.contrast,
      });
      overlays.push((enc, view, format) =>
        this.flyer.encodePass(enc, view, format, size));
    }
    if (this.minimap && this.minimapMode !== "off") {
      this.minimap.update({
        ...pose,
        relativePosition: () => worldToRelative(
          pose.position, this.scene.bmin, this.scene.bmax),
      }, this.scene, size, false, haze);
      overlays.push((enc, view, format) =>
        this.minimap.encodePass(enc, view, format));
    }
    return overlays;
  },

  /**
   * A track video's look, decided once for the whole file: the video tier's
   * look, with the exposure metered at frame 0's own pose and clock — not
   * the live camera, which sits wherever the flight ended — and then HELD:
   * a per-frame meter would flicker, and a video wants a still exposure the
   * way a camera on a tripod does. The browser's video and the header of
   * the saved track (which `soar TRACK.json` renders from) both come from
   * here, so the two videos of one flight share an exposure.
   */
  async _trackLook(size, frame0) {
    const look = this._captureLook(this.captureVideoTier);
    look.exposure = await this._meterCaptureExposure(
      look, size, { camera: this._trackPose(frame0),
                    sceneTime: frame0.sceneTime });
    return look;
  },

  /** The track as a file, which `soar TRACK.json` renders to video.
   *  Its header describes the video — the video tier's look, metered as
   *  renderTrackVideo meters it — rather than a still of the live view. */
  async downloadTrack(samples, knocks = []) {
    const { evenSize } = await import("../video.js");
    const size = evenSize(this.captureDimensions());
    const [frame0] = resampleTrack(
      samples, this.videoFps, { periodic: this.renderer.periodic,
                                linearPosition: Boolean(this.scene.city) });
    const look = await this._trackLook(size, frame0);
    const payload = trackPayload(
      this.renderMetadata(size, look,
                          { lensWater: this._trackLensWater ?? this.lensWater }),
      samples, knocks, this.scene.surfacePeriod);
    download(new Blob([JSON.stringify(payload)], { type: "application/json" }),
             timestampedName("cloudyview_track", ".json"));
    this.ui.say(`Track saved (${samples.length} samples).`, 3);
  },

  /** The capture resolution: an explicit choice, or whatever the window is. */
  captureDimensions() {
    return this.captureSize ?? [this.canvas.width, this.canvas.height];
  },

  /** Whether a still is being made. */
  get stillRendering() { return Boolean(this._capture?.still); },

  /** Render in browser: a still by glimpse or witness, held in `this.still`
   *  and shown on the render panel, for downloadStill to save. */
  async renderImage() {
    const overlays = this.captureOverlays;
    if (this._capturing) return;
    const kind = this.captureKind;
    if (!K.RENDERERS.includes(kind)) {
      throw new Error(`renderImage: a still is glimpse's or witness's; got ${kind}`);
    }
    if (kind === "witness") {
      const why = this.witnessStillWhyNot();
      if (why) {
        this.ui.say(`Could not render a Witness still: ${why}`, 6);
        return;
      }
    }
    const size = this.captureDimensions();
    const before = this.still;
    const still = { kind, size, status: "rendering", stage: "", fraction: 0,
                    picture: null, file: null, saved: false, error: null };
    this.still = still;
    // A still is rendered at the capture size, not the window's, so the
    // overlays are re-laid-out for it. The bird holds the pose it had when
    // the button was pressed rather than flying on through the accumulation.
    const stillOverlays = [];
    const flyerDrawn = overlays && this.flyer && this.flyerEnabled;
    if (flyerDrawn) {
      stillOverlays.push((enc, view, format) =>
        this.flyer.encodePass(enc, view, format, size));
    }
    // The capture's look, not the session's: a named tier is the pure parked
    // preset (Custom carries the session's values); witness's is its own.
    // Built before the minimap below so the overlay draws the haze the
    // picture actually has.
    const look = kind === "witness" ? this._witnessStillLook(this.witnessStillRays)
                                    : this._captureLook(this.captureStillTier);
    if (overlays && this.minimap && this.minimapMode !== "off") {
      this.minimap.update(this.camera, this.scene, size, false, look.haze);
      stillOverlays.push((enc, view, format) =>
        this.minimap.encodePass(enc, view, format));
    }
    const stage = `Rendering a ${size[0]}x${size[1]} still…`;
    const render = async (signal) => {
      look.exposure = await this._meterCaptureExposure(look, size);
      signal.throwIfAborted();
      if (flyerDrawn) {
        // After the metering, so the flyer is exposed like the picture.
        this.flyer.writeUniforms(this.camera, size, {
          sunAzimuth: this.sunAzimuth, sunElevation: this.sunElevation,
          exposure: look.exposure,
          toneMapGamma: this.toneMapGamma,
          toneMapWhitePoint: this.toneMapWhitePoint,
          contrast: this.contrast,
        });
      }
      // The time left is counted from the first report on: before it are
      // the pipelines and the stored light, which no later sample pays.
      let first = null;
      const image = await renderStill(
        this.device, this.renderer,
        this._captureViewKwargs(look), size,
        look.preset, stillOverlays,
        (fraction) => {
          const now = performance.now() / 1000;
          first ??= { now, fraction };
          const took = now - first.now;
          const eta = took * (STILL_MARCH_SHARE - fraction) /
                      (fraction - first.fraction);
          this._captureProgress(
            took > TIME_LEFT_AFTER_S ? `${stage} ${timeLeft(eta)} left` : stage,
            fraction);
        },
        { signal,
          ...(kind === "witness"
            ? { frames: look.rays, witness: this.witnessStillSettings() } : {}) });
      this._captureProgress("Encoding…", 0.95);
      const blob = await imageDataToPng(image, this.renderMetadata(size, look));
      signal.throwIfAborted();
      Object.assign(still, { picture: image,
                             file: { blob, name: timestampedName("cloudyview_soar", ".png") } });
    };
    try {
      await this._captureWith(kind, stage, render, still);
      still.status = "done";
    } catch (err) {
      if (err === CANCELLED) {
        this.still = before;
        this.ui.say("Render cancelled.", 5);
      } else {
        console.error(err);
        Object.assign(still, { status: "failed", error: err.message });
      }
    }
    this.ui.refreshStill();
  },

  /** Save the still made last as a PNG. */
  downloadStill() {
    const { still } = this;
    if (still?.status !== "done") return;
    download(still.file.blob, still.file.name);
    still.saved = true;
    this.ui.say(`Saved a ${still.size.join("x")} ${K.RENDERER_NAMES[still.kind]} still.`, 3);
  },

  /**
   * Render in terminal: the command that makes, with the glimpse or the
   * behold command, the picture Render in browser would make from the render
   * panel as it is set, kept in terminalCommand, and its panel opened.
   * glimpse's carries the exposure the still would be metered at.
   */
  async openTerminal() {
    if (this._capturing) return;
    const kind = this.captureKind;
    if (kind === "witness") throw new Error("no command draws this view as witness does");
    if (kind === "behold") {
      this.terminalCommand = this.beholdCommand();
      this.ui.open("terminal");
      return;
    }
    const size = this.captureDimensions();
    const look = this._captureLook(this.captureStillTier);
    try {
      if (look.meter) {
        await this._captureWith("glimpse", "Reading the exposure…", async () => {
          look.exposure = await this._meterCaptureExposure(look, size);
        });
      }
      this.terminalCommand = this._stillCommand(size, look);
      this.ui.open("terminal");
    } catch (err) {
      this.ui.open("capture");
      if (err === CANCELLED) return;
      console.error(err);
      this.ui.say(`Could not write the command: ${err.message}`, 8);
    }
  },
};
