// Renderer methods (lightcache). Glimpse's stored sun shadows: the optical
// depth toward the sun and of the cloud overhead, baked slice by slice.

"use strict";

import * as K from "../constants.js";
import { packUniforms, SLOT } from "../uniforms.js";
import { retireAfterSubmittedWork } from "../gpu.js";
import { GRID_FILL_SLAB_S, tauSlabPlanes } from "../lightmarch.js";
import { LIGHT_CACHE_FORMAT } from "./formats.js";
import { isPending } from "./pipelines.js";

/** The lighting method the bake is compiled with; see _bakePipeline. */
const BAKE_LIGHTING = Object.freeze({ lightCache: false });

export const lightcache = {
  //
  // A 3D texture over the outer box, baked one field-x plane per draw
  // (fs_bake_light, shader/passes.wgsl). Red is the optical depth to the sun,
  // which the cloud march reads instead of marching to the sun at each sample
  // while lighting.lightCache; green is the optical depth of the cloud
  // overhead, which every march reads for the sky visibility. The bake
  // spreads across frames (the viewer calls stepLightBake with a slice
  // budget), and the packed light-cache flag stays off until the last slice
  // lands, so a sun channel half baked for a new sun is never read. A sun
  // change invalidates, and the viewer starts a fresh bake.
  get lightBakePending() { return this._lightBake !== null; },

  get lightCacheReady() { return this._lightCacheReady; },

  /** Whether the cache's texture is held (allocateLightCache), baked or not. */
  get lightCacheHeld() { return this._lightTauTex !== null; },

  /**
   * The lighting method a march from this renderer runs now: the flag
   * packUniforms writes into the block AND the switch the march module is
   * compiled with (LIGHT_CACHE), from this one getter so the two can never
   * disagree.
   *
   * What this frame actually does: hand override, else the SELECTED tier's
   * preset, never the hold ladder's sampling tier. Parking sharpens the
   * sampling toward High's step factors, but it must not switch the
   * lighting method underneath: Max's parked march stays live. A wanted
   * cache is read only once its bake has finished.
   */
  get lighting() {
    return this._lightingFor(this.qualityTier, this._lightCacheReady);
  },

  /** The method `tier` runs with the cache ready or not — see `lighting`. */
  _lightingFor(tier, cacheReady) {
    const preset = K.QUALITY_PRESETS[tier];
    const wanted = this.lightCacheMode === "auto"
      ? preset.lightCache
      : this.lightCacheMode === "on";
    return { lightCache: Boolean(wanted && cacheReady),
             aheadMarch: preset.aheadMarch,
             fineGradient: preset.fineGradient };
  },

  invalidateLightCache() {
    // The abandoned bake's slice texture, not just the reference to it: a
    // sun drag invalidates once per event, and each orphaned slice would hold
    // its cz*cy texels until the tab closed. Fenced — the bake's last copy
    // into the cache may still be in flight.
    if (this._lightBake) {
      retireAfterSubmittedWork(this.device, this._lightBake.sliceTex);
    }
    this._lightBake = null;
    this._lightCacheReady = false;
  },

  /** The sun has moved, the field tiles another way or its nest is gone: the
   *  stored sun shadows are baked again for `view`, where they are held. (By
   *  day glimpse's quick light follows the view unasked: quickscreen.js.) */
  rebakeLightCache(view) {
    this.invalidateLightCache();
    if (this._lightTauTex) this.startLightBake(view);
  },

  /** Let go of what glimpse draws with, while witness does: the grids of its
   *  quick light, or its stored sun shadows. setRendererKind refuses glimpse
   *  until they are made again. */
  releaseGlimpse() {
    if (this.quick) this.setQuick(null);
    this.releaseLightCache();
  },

  /**
   * Let the cache go: witness's march draws without it (that and the passes
   * drawn with it read none of glimpse's group 0 but the lens's density),
   * and on Utah's field it is 992 MiB. The march's group goes back on the
   * 1x1x1 stand-in; glimpse's own march cannot draw again until the cache is
   * allocated and baked anew.
   */
  releaseLightCache() {
    this.invalidateLightCache();
    if (!this._lightTauTex) return;
    retireAfterSubmittedWork(this.device, this._lightTauTex);
    this._lightTauTex = null;
    this._lightCacheDims = null;
    this.refreshBindGroup();
  },

  /**
   * Allocate the cache texture, with the allocation itself as the memory
   * probe: WebGPU exposes no free-VRAM query, so the only honest test for
   * "does the cache fit next to this volume" is to ask for it and listen on
   * an out-of-memory error scope. Throws a plain-language error when it
   * does not fit — the loader treats that like any other GPU-OOM and
   * rejects the field, rather than silently degrading.
   * Same-size reallocation is skipped, so sun re-bakes never re-probe.
   */
  async allocateLightCache(divisor = K.LIGHT_CACHE_DIVISOR) {
    const shape = this.scene.shape;          // [nx, ny, nz], field axes
    if (!shape) {
      throw new Error("the scene carries no shape; cannot size the cache.");
    }
    const [nx, ny, nz] = shape;
    const cx = Math.max(1, Math.ceil(nx / divisor));
    const cy = Math.max(1, Math.ceil(ny / divisor));
    const cz = Math.max(1, Math.ceil(nz / divisor));
    const d = this._lightCacheDims;
    if (this._lightTauTex && d && d.cx === cx && d.cy === cy && d.cz === cz) {
      return;
    }
    this.device.pushErrorScope("out-of-memory");
    const tex = this.device.createTexture({
      label: "soar-light-tau", size: [cz, cy, cx], dimension: "3d",
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const oom = await this.device.popErrorScope();
    if (oom) {
      tex.destroy();
      const mb = (cx * cy * cz * 4 / 2 ** 20).toFixed(0);
      const err = new Error(
        `This GPU cannot hold the sun-shadow cache (${mb} MB at 1/` +
        `${divisor} resolution) alongside the volume.`);
      err.advice = "Try a field with a smaller grid size, or close other " +
        "GPU-heavy tabs and applications.";
      throw err;
    }
    this._lightCacheReady = false;
    // The outgoing cache may still be read by frames already submitted.
    retireAfterSubmittedWork(this.device, this._lightTauTex);
    this._lightTauTex = tex;
    this._lightCacheDims = { cx, cy, cz };
    this.refreshBindGroup();
  },

  startLightBake(view) {
    if (!this._lightTauTex || !this._lightCacheDims) {
      throw new Error("allocateLightCache() must succeed before the sun's " +
                      "shadows are stored.");
    }
    const { cx, cy, cz } = this._lightCacheDims;
    this._lightCacheReady = false;
    this._bakeUniformBuf ??= this.device.createBuffer({
      label: "soar-bake-uniforms", size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const sliceTex = this.device.createTexture({
      label: "soar-light-tau-slice", size: [cz, cy],
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const u = packUniforms(this._sceneState(), {
      ...view, outputSize: [cz, cy], renderSize: [cz, cy],
      subpixel: false, jitterScale: 1.0,
    });
    // Bake at High's light step whatever tier is flying (u.dt_light is the
    // step the bake's marches take). The bake is paid once, so it takes the
    // finest quadrature any tier would use — which also makes the cache
    // tier-independent: governor climbs, hold-ladder rungs and tier clicks
    // never stale it. Only the sun does.
    // The bake steps at High's light step in both levels, whatever tier is
    // flying, so the cache does not depend on when it was baked.
    const lightStep = K.QUALITY_PRESETS.high.lightStepFactor;
    u[SLOT.DT_LIGHT] = this.scene.minVoxelM * lightStep;
    if (this.scene.nested) {
      u[SLOT.NEST_DT_LIGHT] = this.scene.minVoxelNestM * lightStep;
    }
    this._lightBake = {
      next: 0, cx, cy, cz, sliceTex, u,
      bindGroup: this._rayGroup("soar-light-bake", this._bakeUniformBuf),
    };
  },

  /**
   * The bake pipeline's compile while it is still in flight, else null — for
   * a caller that must finish a bake synchronously-in-spirit (a capture) and
   * so has to yield until the pipeline exists. Throws a failed compile.
   */
  bakePipelinePending() {
    const pipeline = this._bakePipeline();
    return isPending(pipeline) ? pipeline : null;
  },

  /**
   * Finish a bake that is in flight, now. A capture, and the metering of
   * its exposure, must not read a cache that is half baked.
   */
  async finishLightBake() {
    while (this.lightBakePending) {
      const compiling = this.bakePipelinePending();
      if (compiling) {
        await compiling;
        continue;
      }
      this.stepLightBake(64);
    }
  },

  /**
   * Finish a bake that is in flight while the frames go on: some planes at a
   * time, each lot waited for and sized by the one before to take the card
   * LIGHT_CACHE_SHARE times as long as the frames queued ahead of it did, and
   * GRID_FILL_SLAB_S at the least (tauSlabPlanes). On an integrated Radeon
   * the work is 15 s of Utah's, too long to hold the picture still for.
   * onProgress(share) after each lot; what it throws ends the fill, the bake
   * still pending.
   */
  async shareLightBake({ onProgress = null } = {}) {
    const done = () => this.device.queue.onSubmittedWorkDone()
      .then(() => performance.now());
    let planes = 1;
    let from = performance.now();
    while (this.lightBakePending) {
      const compiling = this.bakePipelinePending();
      if (compiling) {
        await compiling;
        continue;
      }
      const ahead = done();
      this.stepLightBake(planes);
      const [began, ended] = await Promise.all([ahead, done()]);
      const waitS = (began - from) / 1000;
      planes = tauSlabPlanes({ n: planes, ownS: (ended - began) / 1000, waitS, rest: 0,
                               elapsedS: 0,
                               slabS: Math.max(GRID_FILL_SLAB_S, K.LIGHT_CACHE_SHARE * waitS) });
      from = ended;
      onProgress?.(this._lightBake ? this._lightBake.next / this._lightBake.cx : 1);
    }
  },

  /** Bake up to `slices` planes; true when the cache became complete. */
  stepLightBake(slices = K.LIGHT_CACHE_BAKE_SLICES_PER_FRAME) {
    const b = this._lightBake;
    if (!b) return false;
    // Still compiling: no slices this frame. The frames keep marching live
    // (the cache is not ready) and the bake resumes when the pipeline is.
    const pipeline = this._bakePipeline();
    if (isPending(pipeline)) {
      pipeline.catch(() => {});    // recorded; thrown when next requested
      return false;
    }
    const sliceView = b.sliceTex.createView();
    const end = Math.min(b.next + Math.max(1, slices), b.cx);
    for (let ix = b.next; ix < end; ix++) {
      b.u[SLOT.BAKE_SLICE] = ix;
      this.device.queue.writeBuffer(this._bakeUniformBuf, 0, b.u);
      const encoder = this.device.createCommandEncoder();
      const p = encoder.beginRenderPass({
        colorAttachments: [{
          view: sliceView, loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      p.setPipeline(pipeline);
      p.setBindGroup(0, b.bindGroup);
      p.setBindGroup(1, this.surfaceDummyGroup);
      p.draw(3);
      p.end();
      encoder.copyTextureToTexture(
        { texture: b.sliceTex, origin: [0, 0, 0] },
        { texture: this._lightTauTex, origin: [0, 0, ix] },
        [b.cz, b.cy, 1]);
      this.device.queue.submit([encoder.finish()]);
    }
    b.next = end;
    if (b.next >= b.cx) {
      // Fenced, not destroyed outright: the copy of the last slice into the
      // cache was submitted a moment ago and may still reference it.
      retireAfterSubmittedWork(this.device, b.sliceTex);
      this._lightBake = null;
      this._lightCacheReady = true;
      // Frames averaged while the cache was filling read a sky visibility
      // that was not all there yet (and, after a nest was removed or the
      // domain's wrap changed, one baked for the field as it was). A tier
      // that reads the sun from the cache restarts its average anyway when
      // the method changes; Max never changes method, so restart here.
      this._resetAccumulation();
      return true;
    }
    return false;
  },

  /**
   * The light cache's bake pipeline, through the same async cache as the
   * march. fs_bake_light does not read the lighting switch, so it is built
   * on one fixed method rather than on flight's: keyed on flight's, a tier
   * change mid-bake would compile a second bake pipeline identical to the
   * first.
   */
  _bakePipeline() {
    return this._pipeline("fs_bake_light", LIGHT_CACHE_FORMAT,
                          this._shaderSpec({ lighting: BAKE_LIGHTING }));
  },
};
