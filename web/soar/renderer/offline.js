// Renderer methods (offline). Stills and videos: the live state put aside and
// brought back, and the bound on what waits for the card.

"use strict";

import * as K from "../constants.js";

/** What `promise` gives, or `signal`'s reason thrown as soon as it is
 *  aborted: what is being waited for is then left to end by itself. */
function unlessAborted(promise, signal) {
  if (!signal) return promise;
  return new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason);
    if (signal.aborted) return stop();
    signal.addEventListener("abort", stop, { once: true });
    promise.then(resolve, reject).finally(
      () => signal.removeEventListener("abort", stop));
  });
}

export const offline = {
  /**
   * Submit one march — and, for an offline render, never let more than two
   * sit in the GPU's queue.
   *
   * The compositor shares the GPU, and it is not patient. Chrome on Linux
   * with Vulkan compositing gives vkAcquireNextImageKHR two seconds
   * (ui/ozone/platform/x11/vulkan_surface_x11.cc, a workaround for an X
   * server vblank bug); a present that sits behind more than that much
   * queued work times out, Chrome calls the swapchain hung, and it
   * restarts the GPU process — which loses every WebGPU device with "A
   * valid external Instance reference no longer exists". A video loop that
   * queues a whole video frame's marches before the read-back syncs puts
   * 32 of them in the queue at Max, 1.5–2.5 s at 1080p on a 5080, so a
   * heavier frame crosses the line and the render dies minutes in.
   * Metal's command-buffer watchdog is the same shape of limit.
   *
   * Two in flight rather than one: the GPU always has the next march ready
   * when the current one ends, so this costs no bubble — the CPU just
   * waits for the march before last instead of racing ahead. The queue is
   * then at most two marches deep, and a single march is the unit nothing
   * here can split; one longer than a second would need tiling, which
   * this does not do. onSubmittedWorkDone promises resolve in submission
   * order, so the oldest fence is always the one to wait on.
   *
   * Offline only. The live loop draws into a swapchain texture that is
   * valid until the end of its animation-frame callback, and an await in
   * the middle of that frame is exactly the crash drawFrame's doc
   * describes; the live loop bounds its depth by drawing once per frame.
   */
  async _submit(commandBuffer) {
    if (!this.boundedQueue) {
      this.device.queue.submit([commandBuffer]);
      return;
    }
    while (this._queueFences.length >= 2) await this._queueFences.shift();
    this.device.queue.submit([commandBuffer]);
    this._queueFences.push(this.device.queue.onSubmittedWorkDone());
  },

  /**
   * Configure the renderer for an offline render (a still, a video) at
   * `tier`; endOffline puts the live state back. A capture at tier T marches
   * what a PARKED T view converges to: T's lighting
   * method and parked spp, but the hold ladder's TOP-rung sampling — High's
   * step factors for every tier — never the flight stepping. The offline
   * paths drive drawFrame directly and never climb the ladder, so without
   * the explicit override here a minimal capture would march at minimal's
   * flight step (4.0/12.0) while a parked minimal view marches at High's
   * 2.0/2.0.
   * Pure preset, no session overrides — which is also what keeps a capture
   * reproducible from the CLI: glimpse --quality applies the same recipe
   * with nothing invisible mixed in.
   *
   * The one deviation from "parked, full stop": render scale is 1.0 at the
   * capture's explicit pixel size, not the tier's hold-scale cap
   * (the tier's holdRenderScale). Those caps are interactivity
   * concessions — a frame someone is waiting to fly out of — and a capture
   * has no frame to protect.
   *
   * `signal` aborted throws its reason with the live state back: at once
   * while witness's grid is being filled for the capture, which then ends at
   * its next slab unless the live tier asks for the same (WitnessScreen
   * _wantGrid).
   */
  async beginOffline(tier = "high", { witness = null, signal = null } = {}) {
    if (this._offline) {
      throw new Error("beginOffline: an offline render is already running.");
    }
    if (witness && !this.witnessActive) {
      throw new Error("beginOffline: witness's settings are given and witness " +
                      "is not drawing");
    }
    this._offline = { scale: this.flightRenderScale,
                      tier: this.qualityTier,
                      lightCacheMode: this.lightCacheMode,
                      parkedSppOverride: this.parkedSppOverride };
    this.setQualityTier(tier);
    this.lightCacheMode = "auto";
    this.parkedSppOverride = null;
    this.setRenderScale(1.0);
    // Parked sampling, applied after setRenderScale (whose rung rebuild resets
    // the step factors to the tier's flight numbers). endOffline's
    // setQualityTier rebuilds the rungs again, which is what restores these.
    const parked = K.QUALITY_PRESETS.high;
    this.stepFactor = parked.stepFactor;
    this.lightStepFactor = parked.lightStepFactor;
    // witness's march for the capture (a still's K.WITNESS_STILL) in place
    // of the tier's; endOffline's setQualityTier puts the tier's back.
    // With none given (a video), the tier's without its distance step
    // (lodDegrees) and with real facets on the sea: those two are for a flight
    // to hold its rate, and a saved picture is marched at the same step at
    // every distance.
    if (witness) {
      this.witness.setSettings(witness);
      this._watchWitnessGrid();
    } else if (this.witnessActive) {
      this.witness.setSettings({ ...K.QUALITY_PRESETS[tier].witness, lodDegrees: 0,
                                 sea: K.WITNESS_HELD.sea });
    }
    // Most tiers read the sun-tau cache, and a capture must not race a
    // half-done bake: the frames before completion would light differently
    // from the frames after. Finish it here — the capture owns the GPU. The
    // bake's pipeline may still be compiling (a periodicity toggle, say, moves
    // its specialization), and a compile can only finish if this yields to
    // the event loop, so it is awaited rather than spun on; a failed compile
    // throws, and the session is put back the way it was before rethrowing.
    try {
      if (this.witnessActive) {
        await unlessAborted(this.witness.gridReady, signal);
        await unlessAborted(this.witness.seaReady, signal);
        // A capture is drawn on the grid its march's rule asks of the field,
        // from its first frame, or not at all: a still's metadata says
        // which, and a video's would change under it.
        const { grid } = witness ?? K.QUALITY_PRESETS[tier].witness;
        const want = K.witnessGridDivisor(grid, this.witness.voxels);
        if (this.witness.tauDivisor !== want) {
          throw new Error(`witness's grid of the depth toward the sun could not be ` +
                          `filled at ${K.witnessGridName(want)} for this`);
        }
      }
      await this.finishLightBake();
      signal?.throwIfAborted();
    } catch (err) {
      this.endOffline();
      throw err;
    }
    this.resetAccumulation();
    // Never more than two marches queued: the compositor shares the GPU and
    // Chrome gives its swapchain acquire two seconds (_submit).
    this.boundedQueue = true;
  },

  /** Back to the live quality state beginOffline put aside. */
  endOffline() {
    const saved = this._offline;
    if (!saved) throw new Error("endOffline: no offline render is running.");
    this._offline = null;
    this.boundedQueue = false;
    this._queueFences = [];
    this.setQualityTier(saved.tier);
    this.setRenderScale(saved.scale);
    this.lightCacheMode = saved.lightCacheMode;
    this.parkedSppOverride = saved.parkedSppOverride;
    this.resetAccumulation();
    // Every still is checked for witness's capped loops.
    if (this.witnessActive) this._checkWitnessCapped(this.witness);
  },
};
