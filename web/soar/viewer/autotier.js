// Viewer methods (autotier). Choosing the quality tier by measurement: the
// startup probe and its two clocks, then the in-flight governor.

"use strict";

import * as K from "../constants.js";
import { escalateQualityTier } from "../uniforms.js";
import { wantedRenderer } from "./witnessing.js";

export const autotier = {
  /**
   * The tier the first frame of a newly loaded field is drawn at.
   *
   * When the probe is going to run this is the FLOOR, and that is a safety
   * property rather than a preference. The deployed demo field is
   * 1024x1024x206; a high-tier frame of it at Retina resolution is most of a
   * second of fragment work that nothing can preempt, which on a Mac freezes
   * the whole machine (the compositor shares the GPU) and can lose the device
   * to Metal's command-buffer watchdog. The old default of "high, and never
   * adapt" is exactly that frame, submitted before anything has been
   * measured. So: start at the floor, and never render a tier that a
   * completed measurement below it has not shown to be affordable.
   */
  _startingQualityTier() {
    if (!this._autoTier) return this.qualityTier ?? K.DEFAULT_QUALITY_TIER;
    return K.QUALITY_TIERS_CHEAPEST_FIRST[0];
  },

  /**
   * Arm the probe for a freshly loaded field or a renderer just chosen,
   * unless the user opted out. The walk starts from the floor, so the
   * renderer is put there first: the probe's samples are of the tier it
   * names. witness is probed as glimpse is, by its own tiers' costs
   * (_costRatios).
   */
  _beginAutoTier() {
    clearTimeout(this._confirmTimer);
    this._confirmTimer = null;
    this._confirmed = false;
    this._governor = null;
    if (!this._autoTier) { this._probe = null; return; }
    const floor = K.QUALITY_TIERS_CHEAPEST_FIRST[0];
    if (this.renderer.qualityTier !== floor) {
      this.renderer.setQualityTier(floor, null, { holdGrid: true, trying: true });
    }
    this._armProbe(floor);
  },

  /** What a tier costs over the one below it as it is flown here: over the
   *  night city, by glimpse with its coarse copies of the field, or as witness
   *  marches (constants.js). */
  _costRatios() {
    if (this.scene.city) return K.CITY_COST_RATIO_TO_NEXT;
    return this.renderer.farCopied ? K.FAR_COPIED_COST_RATIO_TO_NEXT
                                   : K.WITNESS_COST_RATIO_TO_NEXT;
  },

  /**
   * Whether a frame of `next` may be drawn at all, after one of `tier` took
   * `measuredMs`: where the most it can cost is under WITNESS_TRY_MAX_MS.
   * Asked of every climb the app makes by itself; what is worth flying is
   * another question (escalateQualityTier, the beat).
   */
  _mayTry(next, tier, measuredMs) {
    const most = this.scene.city ? this._costRatios()[tier]
                                 : K.witnessTierCostAtMost(tier, next, this.renderer.farCopied);
    return measuredMs * most <= K.WITNESS_TRY_MAX_MS;
  },

  /**
   * Whether the governor may take a card that holds the rate at `tier` on to
   * `next`. The beat says only that `tier` holds, whether its frame fills the
   * beat or a tenth of it, and a trial that fails is seconds of slow flight
   * and two lines on the screen. Every frame of witness is timed on the card,
   * for its bands (renderer.witnessFrameMs), so the climb is made where that
   * time and the tier's ratio put the next one inside the rate. Where the
   * queue is no clock (_chooseProbeClock), or the renderer times nothing, as
   * over the night city, the beat is all there is, and the trial decides.
   */
  _worthATrial(tier) {
    if (this._probeClockVerdict?.clock !== "queue") return true;
    const ms = this.renderer.witnessFrameMs();
    return ms === null || ms * this._costRatios()[tier] <= K.AUTO_TIER_TARGET_MS;
  },

  _armProbe(tier) {
    this._probe = {
      tier, frame: 0, samples: [],
      // Which stopwatch to believe — decided by _chooseProbeClock at the
      // first probe frame, by measuring the stopwatch itself. "queue" is the
      // drain-submit-drain GPU clock; "cadence" is rAF wall time.
      clock: null,
      overheadMs: 0,
      // The tier climbed FROM into the current one, so the probe can step
      // back a rung when the tier it climbed to misses the rate.
      climbedFrom: null,
      // Median measured at each tier that finished sampling, so settling on
      // a stepped-back tier reports that tier's own number.
      medians: {},
    };
  },

  /**
   * Decide which clock the probe may believe, by timing the clock itself.
   *
   * See the AUTO_TIER_CLOCK_* block in constants.js for the whole argument.
   * The short of it: onSubmittedWorkDone is only a GPU fence on some
   * browsers. On Firefox it resolves on an internal poll cadence — ~100 ms
   * on a machine whose actual frame is one or two — and a probe that
   * believed it concluded a 5080 could not afford Minimal (then "potato"). So the round-trip
   * is measured here on an EMPTY queue: anything it costs is the clock's
   * own overhead. The minimum of a few rounds, because the first may still
   * be draining real work from the load.
   *
   * `?probeclock=queue|cadence` in the URL forces the choice, for testing
   * either path on a browser whose calibration would pick the other.
   */
  async _chooseProbeClock() {
    const probe = this._probe;
    const forced = new URLSearchParams(location.search).get("probeclock");
    if (forced === "queue" || forced === "cadence") {
      probe.clock = forced;
      console.info(`soar: probe clock forced to '${forced}' by ?probeclock=`);
      return;
    }
    // One calibration per session. The verdict is a property of the browser
    // and device, not of the field, so a hot-swapped file reuses it — which
    // also keeps queue waits (a crash lottery on Firefox, see bug 14) off
    // the reload path.
    if (this._probeClockVerdict) {
      probe.clock = this._probeClockVerdict.clock;
      probe.overheadMs = this._probeClockVerdict.overheadMs;
      return;
    }
    const remember = () => {
      this._probeClockVerdict = {
        clock: probe.clock, overheadMs: probe.overheadMs,
      };
    };
    const rounds = [];
    try {
      for (let i = 0; i < K.AUTO_TIER_CLOCK_CALIBRATION_ROUNDS; i++) {
        const t0 = performance.now();
        await this.device.queue.onSubmittedWorkDone();
        rounds.push(performance.now() - t0);
      }
    } catch (err) {
      // The queue clock does not even run here (headless Chrome rejects it
      // outright for swapchain frames). The cadence clock owes it nothing.
      probe.clock = "cadence";
      remember();
      console.info(
        `soar: onSubmittedWorkDone rejects on this browser ` +
        `(${err?.message || err}); probing by frame cadence.`);
      return;
    }
    const overhead = Math.min(...rounds);
    if (overhead <= K.AUTO_TIER_CLOCK_OVERHEAD_MAX_MS) {
      probe.clock = "queue";
      probe.overheadMs = overhead;
      remember();
    } else {
      probe.clock = "cadence";
      remember();
      console.info(
        `soar: waiting on an EMPTY queue costs ${overhead.toFixed(1)} ms ` +
        `here, so onSubmittedWorkDone is a poll cadence, not a fence — ` +
        `probing by frame cadence instead.`);
    }
  },

  /**
   * Account for one probe frame. `ms` is wall time across a frame that was
   * followed by device.queue.onSubmittedWorkDone(), so it is that frame's GPU
   * time — rAF deltas cannot be used here, because they saturate at the
   * vsync interval and are pipelined besides.
   *
   * Strictly one rung at a time: the escalation below happens only after a
   * full measurement has come back, and the next frame is the first one drawn
   * at the new tier. No frame is ever in flight at a tier whose affordability
   * is still being established.
   */
  _probeFrame(ms) {
    const probe = this._probe;
    if (!probe) return;
    probe.frame += 1;
    const warmup = probe.clock !== "cadence" ? K.AUTO_TIER_WARMUP_FRAMES
      : K.AUTO_TIER_WARMUP_FRAMES_CADENCE;
    if (probe.frame <= warmup) return;
    probe.samples.push(ms);
    if (probe.samples.length < K.AUTO_TIER_SAMPLE_FRAMES) return;

    // The median, not the mean and not the minimum. A mean is dragged by any
    // one stall — a GC pause, the compositor taking the GPU — and every such
    // contamination is upward, so the mean of three is biased high. The
    // minimum over-corrects the other way: on a machine whose frame times are
    // genuinely spread, the best of three is a frame time it will rarely hit
    // again, and escalating on it is exactly the wrong call on exactly the
    // hardware this protects. The middle sample is neither.
    const measured = [...probe.samples].sort((a, b) => a - b)[
      Math.floor(probe.samples.length / 2)];
    probe.medians[probe.tier] = measured;

    const climb = (next) => {
      probe.climbedFrom = probe.tier;
      probe.tier = next;
      probe.frame = 0;
      probe.samples = [];
      this.renderer.setQualityTier(next, null, { holdGrid: true, trying: true });
    };

    // The queue clock predicts the next tier. The cadence clock cannot (it
    // saturates at the vsync interval), only falsify the current one: frames
    // arriving on the beat mean this tier is affordable, frames off it mean
    // it is not, so there the probe climbs while the beat holds. See
    // AUTO_TIER_CADENCE_HOLD_MS.
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const holds = measured <= K.AUTO_TIER_CADENCE_HOLD_MS;
    const next = probe.clock !== "cadence"
      ? escalateQualityTier(probe.tier, measured, this._costRatios())
      : holds ? order[order.indexOf(probe.tier) + 1] ?? null : null;
    if (next && this._mayTry(next, probe.tier, measured)) {
      climb(next);
      return;
    }
    // On either clock a tier climbed TO that misses the rate is left for the
    // one below, which held it. A prediction can be that wrong: its ratios
    // are of the machines and fields that were measured. And nothing later
    // would put it right: the governor only steps back from its own climbs.
    let tier = probe.tier;
    if (!holds && probe.climbedFrom) {
      tier = probe.climbedFrom;
      this.renderer.setQualityTier(tier, null, { holdGrid: true, trying: true });
    }
    this._probe = null;
    this._settleAutoTier(tier, probe.medians[tier], probe.clock);
  },

  /**
   * Wait for the GPU queue to go idle, for timing. True if it did.
   *
   * This is the probe's clock and it is allowed to fail. `onSubmittedWorkDone`
   * is core WebGPU, but it is not universally honoured: headless Chrome
   * rejects it with "A valid external Instance reference no longer exists"
   * for every frame that touched the canvas swapchain — reproducible in
   * twenty lines with no soar involved — and a driver that behaves like that
   * in the field is entirely possible.
   *
   * What must NOT happen is what happened before this existed: the rejection
   * reaching the frame's own catch, which treats a throw as a lost device and
   * stops rendering for good. A stopwatch that breaks is not a renderer that
   * broke. So the failure is caught here and ends the probe instead — and
   * ending the probe means staying at the tier last PROVEN affordable, which
   * is the floor unless a completed measurement already justified more. No
   * measurement, no escalation: that is the same invariant the whole probe
   * runs on, arriving at the same answer from the other direction.
   */
  async _awaitQueueIdle() {
    try {
      await this.device.queue.onSubmittedWorkDone();
      return true;
    } catch (err) {
      // The queue clock died mid-probe. That is a broken stopwatch, not a
      // broken renderer — and the probe still has its other clock. Demote to
      // cadence, restart the current tier's samples (they were taken with a
      // clock that just proved untrustworthy), and carry on climbing.
      const probe = this._probe;
      if (probe) {
        probe.clock = "cadence";
        probe.frame = 0;
        probe.samples = [];
        console.warn(
          `soar: the queue clock failed mid-probe ` +
          `(${err?.message || err}); continuing by frame cadence.`);
      }
      return false;
    }
  },

  /** Record the probe's verdict and say it out loud. */
  _settleAutoTier(tier, measuredMs, clock) {
    this.qualityTier = tier;
    // At Low and Minimal glimpse's coarse copies of the field are made now, so
    // a machine that flies above them never makes any. The tier was judged
    // without them, up to twice as dear as it is flown: the second opinion
    // below is taken once they are there (_cardShared), and climbs from that.
    this.renderer.keepTier();
    // A low verdict gets one silent second opinion before it is announced.
    // Probe noise is one-sided: load turbulence — the volume upload's tail,
    // shader warmup, GC, the compositor — can only make a machine look
    // SLOWER than it is, never faster. So a verdict at or above
    // AUTO_TIER_CONFIRM_FROM proves itself, while a 5080 that measured as
    // Minimal (seen ~10% of loads) deserves re-measuring once the
    // turbulence has passed. The retry walks upward from the tier already
    // proven — same rung-at-a-time invariant, so it can only raise the
    // answer, and it never runs when the user has picked a tier by hand.
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    if (order.indexOf(tier) < order.indexOf(K.AUTO_TIER_CONFIRM_FROM)
        && !this._confirmed) {
      this._confirmed = true;
      console.info(
        `soar: auto quality ${tier} measured ${measuredMs.toFixed(2)} ms ` +
        `(${clock} clock) — low verdict, re-confirming in ` +
        `${K.AUTO_TIER_CONFIRM_DELAY_MS} ms`);
      this._confirmTimer = setTimeout(() => {
        this._confirmTimer = null;
        if (!this._autoTier || this._probe || this._disposed) return;
        this._armProbe(this.qualityTier);
        this._wake("auto-tier confirm");
      }, K.AUTO_TIER_CONFIRM_DELAY_MS);
      return;
    }
    // The verdict is final now, so the tier's own haze, smoothing and LOD
    // come with it — not during the probe's walk, which passes through tiers
    // it has no intention of settling on.
    this._applyTierDefaults(tier);
    this.tierMeasured[this.renderer.rendererKind] = {
      tier, ms: measuredMs, clock, farCopied: Boolean(this.renderer.farCopied) };
    console.info(
      `soar: auto quality ${tier} — ${measuredMs.toFixed(2)} ms/frame probed ` +
      `at ${this.canvas.width}x${this.canvas.height} (${clock} clock)`);
    // The verdict, said out loud — once, here, whatever the mode.
    //
    // The probe's answer is provisional and the governor announces the
    // settled one, but the governor only ever speaks when it MOVES, and
    // QUALITY_TIERS_CHEAPEST_FIRST tops out at High: a machine that probes
    // straight to High has no rung left to climb, so it never moves and
    // would say nothing at all — no message about quality on the whole
    // flight, on exactly the hardware most likely to be flying. Announcing
    // the verdict costs one toast and restores the invariant that the tier is never
    // changed silently, which the governor's own two toasts assume.
    //
    // The floor's old "expect a slideshow" stays retired: that was a
    // judgement about the machine, and the fps readout is the honest form of
    // it.
    this._announceAutoTier(this._settledOn(tier));
    this._armGovernor();
    // Where the page picks the renderer, it can now say whether this machine
    // holds the rate. Another one picked is probed in its turn. What the
    // address asks for does not hang on that, and was tried at the load.
    if (wantedRenderer() === null) this.flyRendererPicked();
  },

  //
  // The probe's cadence rule transplanted to steady state — see the
  // GOVERNOR_* block in constants.js. Fed one rAF delta per marched,
  // camera-moving frame by _frame; anything else resets the window, so a
  // verdict only ever comes from a consecutive stretch of real flight.

  _armGovernor() {
    if (!this._autoTier) { this._governor = null; return; }
    this._governor = {
      frame: 0, samples: [], startedAt: 0,
      // Frames in a row, up to now, that missed the rate badly.
      badFrames: 0,
      // The rung climbed FROM into the current one. Non-null means the
      // current tier is on trial: breaking the beat steps back there.
      trialFrom: null,
      // tier -> performance.now() before which a rung that failed its trial
      // is not climbed onto again, and tier -> how many trials it has failed.
      // Two strikes refuses the rung for the rest of this field: a rung that
      // failed twice, a minute apart, is not going to be saved by a third
      // look, and re-trying it forever means a sluggish stretch every
      // cooldown for as long as the flight lasts. Under witness that is for a
      // rung that has never held here (`held`, _governorWait).
      refusedUntil: {},
      refusals: {},
      // tier -> performance.now() of the last climb onto it.
      climbedAt: {},
      // tier -> true where it has held the rate for a window here, under
      // witness: such a tier is not refused for the field (_governorWait).
      held: {},
      // Flight that missed the rate by too much under witness, ms, since the
      // last window that did not (_witnessMisses).
      missedMs: 0,
    };
  },

  _governorReset() {
    const g = this._governor;
    if (!g) return;
    g.frame = 0;
    g.samples = [];
    g.badFrames = 0;
  },

  _governorFrame(ms) {
    const g = this._governor;
    if (!g || this._probe || !this._autoTier) return;
    // A hand-set render scale — or any Advanced override — would be stomped
    // by a tier change (a preset click resets everything, and that is the
    // rule), so the governor stands down rather than undoing the user's
    // hand.
    if (this.renderer.qualityIsCustom || this.qualityCustom) {
      this._governorReset();
      return;
    }
    g.frame += 1;
    // The rAF delta describes the PREVIOUS frame, and the first frames after
    // a reset may describe a hold rung or a render-target reallocation —
    // the same lag the cadence probe warms up over.
    if (g.frame <= K.GOVERNOR_WARMUP_FRAMES) return;
    if (g.samples.length === 0) g.startedAt = performance.now();
    g.samples.push(ms);
    g.badFrames = ms > K.GOVERNOR_BAD_MISS * K.AUTO_TIER_CADENCE_HOLD_MS
      ? g.badFrames + 1 : 0;
    const full = g.samples.length >= K.GOVERNOR_MIN_FRAMES
      && performance.now() - g.startedAt >= K.GOVERNOR_MIN_SECONDS * 1000;
    // A trial that misses badly ends at once, judged by the frames that say so.
    const failed = g.trialFrom !== null && g.badFrames >= K.GOVERNOR_BAD_MISS_FRAMES;
    if (failed) g.samples = g.samples.slice(-g.badFrames);
    const median = [...g.samples].sort((a, b) => a - b)[
      Math.floor(g.samples.length / 2)];
    if (g.trialFrom === null && this._witnessMisses(median, full)) return;
    if (!failed && !full) return;
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const at = order.indexOf(this.qualityTier);
    const holds = median <= K.AUTO_TIER_CADENCE_HOLD_MS;
    if (!holds && g.trialFrom) {
      // The climbed-to tier failed its trial: back to the rung that held,
      // and this one is not retried for a while, or at all (_governorWait).
      const refused = this.qualityTier;
      g.refusals[refused] = (g.refusals[refused] ?? 0) + 1;
      g.refusedUntil[refused] = performance.now() + this._governorWait(refused);
      this._governorSetTier(g.trialFrom, refused, median, "stepped back",
                            this._settledOn(g.trialFrom));
      g.trialFrom = null;
    } else if (holds) {
      const wasTrial = g.trialFrom !== null;
      g.trialFrom = null;   // this tier is proven now, trial or not
      g.held[this.qualityTier] = true;
      const next = at >= 0 && at < order.length - 1 ? order[at + 1] : null;
      if (next && (g.refusedUntil[next] ?? 0) <= performance.now()
          && this._mayTry(next, this.qualityTier, median)
          && this._worthATrial(this.qualityTier)) {
        const from = this.qualityTier;
        this._governorSetTier(next, from, median, "raised",
          `testing ${this._tierLabel(next)}`);
        g.trialFrom = from;
        g.climbedAt[next] = performance.now();
      } else if (wasTrial) {
        // A trial that held and has nowhere further to climb right now:
        // the testing toast gets its answer.
        console.info(
          `soar: auto quality settled at ${this.qualityTier} — measured ` +
          `${median.toFixed(2)} ms/frame in flight`);
        this._announceAutoTier(this._settledOn(this.qualityTier));
      }
    }
    this._governorReset();
  },

  /**
   * How long a tier that has just failed a trial is left alone, ms, by the
   * trials it has failed (g.refusals): the cooldown, and after the second
   * for the rest of the field. A tier that has held the rate here is left
   * for longer each time instead, and never for good: a heavy view refutes
   * it there, and it is wanted back where the view is light.
   * The wait doubles, to WITNESS_RETRY_MAX_MS, because each trial is slow
   * flight and two lines on the screen; a climb that lasts starts it over
   * (_witnessMisses).
   */
  _governorWait(tier) {
    const g = this._governor;
    const failed = g.refusals[tier];
    if (g.held[tier]) {
      return Math.min(K.GOVERNOR_RETRY_COOLDOWN_MS * 2 ** Math.max(0, failed - 1),
                      K.WITNESS_RETRY_MAX_MS);
    }
    return failed >= 2 ? Infinity : K.GOVERNOR_RETRY_COOLDOWN_MS;
  },

  /**
   * Leave a tier that has missed the rate for WITNESS_MISSES_RATE_SECONDS
   * of flight: for the tier below, the one left not tried again before the
   * cooldown has passed; and at the cheapest tier under witness, where the
   * other renderer is the one way down, by refusing witness on this field
   * (refuseWitness). Above the cheapest a miss is WITNESS_STEP_DOWN_MISS
   * times the limit a trial must hold. True where the
   * tier was left.
   *
   * A step down is a strike, as a failed trial is, where the climb onto the
   * tier did not last (WITNESS_CLIMB_LASTS_MS): one that sits on the limit
   * holds its trial and misses after it, over and over. Where it lasted, or
   * the probe began there, the strikes are put back to none: a tier that
   * holds most of a flight does not wait longer for each dip.
   *
   * Asked at each frame of a window, with the window's median so far and
   * whether the window is full. A frame counts for what it took and at most
   * the median, so one slow frame, a sleep or a tab coming back adds no more
   * than any other; and it is only what the governor hears, so neither does a held view, a
   * pause or a capture. A stop is no flight that held the rate, and what was
   * counted before it stays.
   */
  _witnessMisses(median, full) {
    const g = this._governor;
    const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
    const tier = this.qualityTier;
    const at = order.indexOf(tier);
    const limit = at === 0 ? K.WITNESS_HOLDS_RATE_MS
                           : K.WITNESS_STEP_DOWN_MISS * K.AUTO_TIER_CADENCE_HOLD_MS;
    const missed = median > limit
      ? g.samples.reduce((sum, ms) => sum + Math.min(ms, median), g.missedMs) : 0;
    if (full) g.missedMs = missed;
    if (missed < K.WITNESS_MISSES_RATE_SECONDS * 1000
        || g.samples.length < K.GOVERNOR_BAD_MISS_FRAMES) return false;
    if (at > 0) {
      const climbed = performance.now() - (g.climbedAt[tier] ?? -Infinity);
      g.refusals[tier] = climbed > K.WITNESS_CLIMB_LASTS_MS ? 0 : (g.refusals[tier] ?? 0) + 1;
      g.refusedUntil[tier] = performance.now() + this._governorWait(tier);
      this._governorSetTier(order[at - 1], tier, median, "stepped down",
                            this._settledOn(order[at - 1]));
    } else if (this.renderer.witnessActive && !this.tierMeasured.witnessRefused) {
      this.refuseWitness(
        `${median.toFixed(0)} ms a frame in flight at the cheapest tier`);
    } else {
      return false;
    }
    g.missedMs = 0;
    this._governorReset();
    return true;
  },

  _tierLabel(tier) {
    return K.QUALITY_PRESETS[tier].label.split(" —")[0];
  },

  /** What is said of a tier settled on: that the menu changes it too, in a
   *  mode whose menu has the row. */
  _settledOn(tier) {
    return `set to ${this._tierLabel(tier)}` +
           (this.ui.allows("quality") ? " — change any time in the menu" : "");
  },

  /** One governor tier move: renderer, defaults, and a quiet announcement. */
  _governorSetTier(tier, from, medianMs, verb, toast) {
    this.qualityTier = tier;
    this.renderer.setQualityTier(tier, null, { holdGrid: true });
    this._applyTierDefaults(tier);
    console.info(
      `soar: auto quality ${verb} to ${tier} — ${from} measured ` +
      `${medianMs.toFixed(2)} ms/frame in flight`);
    this._announceAutoTier(toast);
  },

  /**
   * Every auto-quality toast, in one place: a notice, which waits for the
   * line that is up. The load's own notes — assumed units, a skipped group,
   * flying without the minimap — land a second or two before the probe's
   * verdict does, and have to be read.
   */
  _announceAutoTier(line) {
    this.ui.notice("quality", `Auto quality: ${line}.`, 4);
  },
};
