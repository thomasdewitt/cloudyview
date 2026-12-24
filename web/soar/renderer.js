// The render loop's GPU half: a frame's march, what it is averaged into, and
// the picture put on screen (drawFrame), with what the class is built with
// and gives back. Its other methods are a file a concern under renderer/.
//
// The averaging is the part worth reading twice (renderer/accumulation.js for
// a held view, renderer/history.js for a moving one): it is what makes a
// parked camera converge to a clean still while a moving one stays smooth
// instead of boiling.

"use strict";

import * as K from "./constants.js";
import { packUniforms, renderTargetSize, SLOT } from "./uniforms.js";
import { BlockTable } from "./blocktable.js";
import { HISTORY_AUX_FORMAT, RESOLVE_UNIFORM_FLOATS, resolveShader,
         defaultReprojection } from "./reproject.js";
import { CAPPED_CHECK_FRAMES } from "./witnessscreen.js";
import { ACCUM_FORMAT, SURFACE_FORMAT } from "./renderer/formats.js";
import { FRAME_VARIANT, isPending } from "./renderer/pipelines.js";
import { programsOf, shaderErrors } from "./renderer/programs.js";
import { ACCUM_SHADER } from "./renderer/accumulation.js";
import { presentShader, encodeOverlays } from "./renderer/present.js";
import { quality } from "./renderer/quality.js";
import { holding } from "./renderer/holding.js";
import { quick } from "./renderer/quick.js";
import { witness } from "./renderer/witness.js";
import { witnessbands } from "./renderer/witnessbands.js";
import { pipelines } from "./renderer/pipelines.js";
import { targets } from "./renderer/targets.js";
import { nightcity } from "./renderer/nightcity.js";
import { accumulation } from "./renderer/accumulation.js";
import { history } from "./renderer/history.js";
import { offline } from "./renderer/offline.js";
import { lens } from "./renderer/lens.js";
import { steam } from "./renderer/steam.js";
import { present } from "./renderer/present.js";
import { meter } from "./renderer/meter.js";

export class Renderer {
  /**
   * `shaders` is what loadShaders (shader.js) gives, and `scene` (scene.js)
   * the field and what it stands on.
   */
  constructor(device, shaders, scene, { canvasFormat }) {
    // Reprojected history (reproject.js): the settings, and the history
    // itself once a moving frame has needed it (_historyFor).
    this.reproject = defaultReprojection();
    this.historyScaleOverride = null;
    this._history = null;
    this.device = device;
    this.scene = scene;
    // The light the frame's sample is drawn in (renderer/quick.js `screen`):
    // glimpse's quick light, which follows the view (quickscreen.js, held by
    // setQuick), or witness's lighting (witnessscreen.js) once one is held
    // and chosen (setWitness, setRendererKind). Set before the tier, whose
    // rungs carry the march's settings.
    this.witness = null;
    this.quick = null;
    this._rendererKind = "glimpse";
    this._destroyed = false;
    this._refitting = null;
    // Whether ice is drawn in false colour, where the scene's has been read.
    this.iceMode = false;
    // Told when glimpse's light has followed the view to another sun, haze,
    // ice, tiling or nest: (null), or (error) where it could not.
    this.onGlimpseLight = null;
    // Told what the checks of witness's capped loops find: (message).
    this.onWitnessProblem = null;
    // Told of witness's grid of the depth toward the sun being filled again
    // for a tier (_watchWitnessGrid): { state: "slow" | "done" | "failed",
    // divisor, error }.
    this.onWitnessGrid = null;
    // Whether witness's grid stays as it is for the tier the app last picked
    // itself (setQualityTier's holdGrid) until the viewer lets it be filled
    // (releaseWitnessGrid).
    this._witnessGridHeld = false;
    // Whether the tier is one the app is only trying (setQualityTier's
    // `trying`), and whether the flight's scale was set apart from it.
    this._tryingTier = false;
    this._flightScaleByHand = false;
    this.canvasFormat = canvasFormat;
    this.periodic = true;
    this.qualityTier = K.DEFAULT_QUALITY_TIER;
    this._flightRenderScale = this._tierFlightScale(this.qualityTier);
    this._holdRenderScale = this._tierHoldScale(this.qualityTier);
    this._cameraMoving = false;
    this._holdLadder = null;
    this._holdRung = 0;
    this._holdCapped = false;
    this._holdMode = K.DEFAULT_HOLD_MODE;
    this.renderScale = null;
    this._resetAccumulation();          // _applyRung resets it again; be defined first
    this._applyEffectiveQuality();

    this.motionBlendAlpha = K.DEFAULT_MOTION_BLEND_ALPHA;
    this.motionResetTranslationM = K.DEFAULT_MOTION_RESET_TRANSLATION_FRACTION *
      Math.min(scene.bmax[0] - scene.bmin[0], scene.bmax[1] - scene.bmin[1]);

    this._programs = programsOf(device, shaders);
    this._programs.tryAgain();
    this._targets = null;
    // Scratch for the per-frame accumulation weights; see drawFrame.
    this._accumWeights = new Float32Array(4);
    this._resetAccumulation();
    // Offline renders cap the GPU queue at two marches; see _submit.
    this.boundedQueue = false;
    this._queueFences = [];
    // The live quality state an offline render put aside, or null when not
    // rendering offline; see beginOffline.
    this._offline = null;

    this.accumUniformBuf = device.createBuffer({
      label: "soar-accum-uniforms",
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.surfaceLayout = this._programs.surfaceLayout;
    // A surface that is traced before the march (the city): the table its
    // passes read, and the passes. Null over the sea.
    this.blockTable = null;
    this.surfaceGraph = null;
    if (scene.city) {
      const { tableLayout, graph } = this._programs.city;
      this.blockTable = new BlockTable(device, scene.cityCells.n, tableLayout);
      this.surfaceGraph = graph;
    }
    // Advanced-panel override for the parked sample count; null follows
    // the tier's parkedFrames.
    this.parkedSppOverride = null;

    // One layout for both present entry points: a single unfilterable-float
    // texture and no sampler. `unfilterable-float` is the weaker requirement,
    // so it accepts the rgba16float sample target as well as the rgba32float
    // accumulator, and neither entry point filters any more.
    this.blitLayout = device.createBindGroupLayout({
      label: "present",
      entries: [{
        binding: 0, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      }, {
        // Lens water's state texel (lenswater.wgsl fs_lens_state).
        binding: 1, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      }],
    });
    // Lens water's state: two 1x1 texels ping-ponged by the state pass, and a
    // dry one (all zeros) that every capture and the toggle-off present.
    const lensTex = (usage) => device.createTexture({
      size: [1, 1, 1], format: SURFACE_FORMAT, usage,
    });
    const stateUsage = GPUTextureUsage.RENDER_ATTACHMENT
      | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      | GPUTextureUsage.COPY_SRC;                // the wetness read-back
    this._lensState = [lensTex(stateUsage), lensTex(stateUsage)];
    this._lensDry = lensTex(GPUTextureUsage.TEXTURE_BINDING);   // zeros
    this._lensIndex = 0;
    this._lensGroups = null;
    this._lastLensTex = this._lensDry;
    // The wetness, read back to the CPU a frame or so late (never waited
    // on): all the viewer needs to know is whether the lens is still
    // changing, so the loop stays awake while it wets or dries and may sleep
    // once it has settled. `lensSettled` starts true (dry).
    this._lensReadBuf = device.createBuffer({
      size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this._lensReadQueued = false;
    this._lensReadBusy = false;
    this._lensReadW = 0.0;
    this.lensSettled = true;
    this.blitPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.blitLayout],
    });
    // The bridge present (fs_bridge): the two above, the picture carried
    // over from, and the average's share.
    const presentTexture = (binding) => ({
      binding, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
    });
    this.bridgeLayout = device.createBindGroupLayout({
      label: "present-bridge",
      entries: [presentTexture(0), presentTexture(1), presentTexture(2),
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: {} }],
    });
    this.bridgeUniformBuf = device.createBuffer({
      label: "soar-bridge-uniforms", size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._bridgePipelines = new Map();

    // Explicit, not `layout: "auto"`: auto would infer a filterable-float
    // entry for prev_tex, and the rgba32float accumulator cannot satisfy it.
    // WebGPU reports that asynchronously, so the symptom would be a black
    // canvas and one console line.
    this.accumLayout = device.createBindGroupLayout({
      label: "accumulate",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
      ],
    });

    // The reprojection pass (reproject.js): this frame's samples and guide,
    // and the previous history's two attachments.
    this.resolveUniformBuf = device.createBuffer({
      label: "soar-resolve-uniforms",
      size: RESOLVE_UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._resolveUniforms = new Float32Array(RESOLVE_UNIFORM_FLOATS);
    const unfilterable = (binding) => ({
      binding, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
    });
    this.resolveLayout = device.createBindGroupLayout({
      label: "resolve",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
        unfilterable(1), unfilterable(2), unfilterable(3), unfilterable(4),
      ],
    });
    const resolveModule = device.createShaderModule({
      label: "resolve", code: resolveShader(shaders.math),
    });
    this.resolvePipeline = device.createRenderPipeline({
      label: "resolve",
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.resolveLayout],
      }),
      vertex: { module: resolveModule, entryPoint: "vs_main" },
      fragment: { module: resolveModule, entryPoint: "fs_main",
                  targets: [{ format: ACCUM_FORMAT },
                            { format: HISTORY_AUX_FORMAT }] },
      primitive: { topology: "triangle-list" },
    });

    const accumModule = device.createShaderModule({ code: ACCUM_SHADER });
    const presentModule = device.createShaderModule({
      code: presentShader(shaders.lens),
    });
    this.presentModule = presentModule;
    this._shaderModules = [accumModule, presentModule, resolveModule];
    this.accumPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.accumLayout],
      }),
      vertex: { module: accumModule, entryPoint: "vs_main" },
      fragment: { module: accumModule, entryPoint: "fs_main",
                  targets: [{ format: ACCUM_FORMAT }] },
      primitive: { topology: "triangle-list" },
    });
    this._blitPipelines = new Map();
  }

  /**
   * Compile and validate before the first frame.
   *
   * WebGPU hands back a shader module and a pipeline whether or not they are
   * valid, and reports the failure asynchronously — so the default symptom of
   * a broken shader or a mismatched layout is a black canvas and a line in
   * the console. This asks the questions up front and throws with the WGSL
   * error text (Programs.pipeline has its own), which the failure panel then
   * shows.
   */
  async init() {
    // All that the first picture takes is asked for at once, and only then
    // waited for: a program compiles beside the others. (Witness's march is
    // compiled with its light: lightGlimpse.)
    const first = [this._lensPipeline()];
    if (this.scene.city) {
      first.push(...this._programs.cityPipelines(this._form(), FRAME_VARIANT(this.reproject.on)),
                 this._programs.steamPipeline(),
                 this.blockTable.fill(this._programs.table(),
                                      this.scene.oceanView, this.scene.oceanFifDx));
    }
    const made = Promise.all(first);
    made.catch(() => {});               // said below, after the shader's own errors

    const problems = (await Promise.all(this._shaderModules.map(shaderErrors))).flat();
    if (problems.length) {
      throw new Error(`The shader did not compile.\n${problems.join("\n")}`);
    }

    // Awaited, so a pipeline that fails to build rejects here with its own
    // message: lens water's state step, which runs every live frame while the
    // switch is on (the default), and all that draws the night city.
    await made;
    this.device.pushErrorScope("validation");
    this._blitPipeline(this.canvasFormat, true);
    this._blitPipeline(this.canvasFormat, false);
    const error = await this.device.popErrorScope();
    if (error) {
      throw new Error(`Setting up the render pipelines failed: ${error.message}`);
    }
  }

  setPeriodic(periodic) {
    periodic = Boolean(periodic);
    if (periodic === this.periodic) return;
    if (this.witnessActive) {
      throw new Error("witness's lighting is for this case " +
                      `${this.witness.periodic ? "tiled" : "untiled"}; ` +
                      "switch to glimpse to change the tiling");
    }
    this.periodic = periodic;
    // Nothing to re-upload: the wrap is a sampler and a shader branch, not
    // texels. But glimpse's light is for the field as it tiled, so another is
    // made, and the frames are tiled from then on.
    this.refit();
  }

  // --- the frame ----------------------------------------------------------

  /**
   * March, accumulate, present. `view` is everything packUniforms takes bar
   * the sampling flags, which this method owns.
   *
   * `target` may be a texture view or a function returning one, and for the
   * canvas it MUST be the function. A swapchain texture is only valid until
   * the end of the animation-frame callback that asked for it, and this
   * method awaits the render targets first — an await that goes to the GPU
   * and back whenever the canvas has just been resized. Taking the view
   * before that await meant drawing into a texture the compositor had
   * already reclaimed, which is not an exception, it is a crashed browser.
   *
   * `view` may be a function too, and for a live view it must be: what it
   * says is read after that same await, with the renderer it is drawn by. A
   * sun taken before it can be another renderer's: witness is given back in
   * one step, with its sun, and refuses any other (requireSun).
   *
   * Resolves true when it marched. With `waitForPipeline: false` (the live
   * loop) it resolves false instead of waiting when the shader variant this
   * frame needs is still compiling, or when what witness's march costs is
   * still being found (_probeWitnessCost) — nothing marched, nothing
   * presented, no state touched.
   */
  async drawFrame(target, targetFormat, outputSize, view,
                  { deltaSeconds = null,
                    overlays = null, waitForPipeline = true,
                    lens = null, liveSteam = false,
                    onBand = null, signal = null } = {}) {
    // `onBand` and `signal`, an offline render's: onBand({ done, total })
    // says how many rows of the sample being drawn are submitted, after
    // each of witness's bands (_marchWitnessWaited) and, for either
    // renderer, when the sample is whole; `signal` aborted rejects with its
    // reason before the next sample or band, nothing more drawn or shown.
    if ((onBand || signal) && !this.boundedQueue) {
      throw new Error("drawFrame: onBand and signal are an offline render's " +
                      "(beginOffline)");
    }

    // `lens`: null draws a dry lens (captures, stills, the switch off);
    // { dt } steps lens water's state by dt seconds before the present draws
    // it — the live view's wall-clock frame time, a video's resampled frame
    // interval (see lenswater.wgsl).
    if (lens !== null && !(Number.isFinite(lens.dt) && lens.dt >= 0)) {
      throw new Error(`drawFrame: lens.dt must be a finite dt >= 0; got ${lens.dt}.`);
    }
    // `liveSteam` (the live loop's): the city's steam is drawn after the
    // accumulation at the view's clock (passes.wgsl fs_steam_live), and
    // the clock leaves the scene key, so it runs over a parked picture that
    // goes on converging. Only the live loop asks for it; every other
    // caller marches the steam, exact.
    const steamLive = liveSteam && this.liveSteamActive;
    const [outputW, outputH] = outputSize;
    this._outputW = outputW;
    this._outputH = outputH;
    // The pipelines and the render targets for the state as it stands after
    // the LAST await: from the end of this loop to the first submit nothing
    // awaits, so the light, the specialization, the targets and the uniforms
    // below all describe one moment. A variant still compiling is waited out
    // only when the caller asks (offline renders, which own the renderer); the
    // live loop gets `false` back, marches nothing, keeps its last picture and
    // asks again next frame, so no frame of it is ever suspended on a compile
    // while the field or a capture changes under it. Fetching the targets can
    // itself await (a resize drains the pool; the city's targets are made on
    // first need), so the loop only exits once the light, the stride and the
    // render size it chose are still the renderer's after those awaits.
    const { city } = this.scene;
    let screen;
    let pipelines;            // the sample's: _samplePipelines
    let lensPipeline;
    let steamPipeline;
    let renderSize;
    let targets;
    for (;;) {
      ({ screen } = this);
      if (!screen) throw new Error("drawFrame: there is no light to draw in yet");
      const { cloudStride } = this;
      pipelines = this._samplePipelines(screen);
      lensPipeline = lens ? this._lensPipeline() : null;
      steamPipeline = steamLive ? this._programs.steamPipeline() : null;
      const pending = [...pipelines, lensPipeline, steamPipeline].filter(isPending);
      if (pending.length > 0) {
        if (!waitForPipeline) {
          // Recorded; thrown when next requested.
          for (const q of pending) q.catch(() => {});
          return false;
        }
        await Promise.all(pending);
        continue;
      }
      renderSize = renderTargetSize(outputSize, this.renderScale);
      targets = await this._targetsFor(renderSize[0], renderSize[1]);
      await this._ensureCityTargets(targets, cloudStride);
      if (steamLive) await this._ensureLiveTarget(targets);
      const sizeNow = renderTargetSize(outputSize, this.renderScale);
      if (this.screen !== screen || this.cloudStride !== cloudStride
          || sizeNow[0] !== renderSize[0] || sizeNow[1] !== renderSize[1]) continue;
      const seen = () => (typeof view === "function" ? view() : view);
      // glimpse's light follows the view: the live loop draws with the one
      // in hand meanwhile, and whoever waits, waits for the view's own.
      if (waitForPipeline && !screen.litFor(seen())) {
        await screen.lightFor(seen());
        continue;
      }
      if (city) break;
      // By day the march is cut into bands by what it costs (bands.js), and
      // where that is not measured it is found first, off the frame: like a
      // pipeline still compiling, waited out only when the caller asks, and
      // the state looked at again after.
      if (this._witnessProbeError) {
        const err = this._witnessProbeError;
        this._witnessProbeError = null;
        throw err;
      }
      if (this._witnessPixelCost(screen) !== null) break;
      const probe = this._probeWitnessCost(targets, screen, pipelines[0], seen(), outputSize);
      if (!waitForPipeline) return false;
      await probe;
    }
    const targetView = typeof target === "function" ? target() : target;
    if (typeof view === "function") view = view();

    // Pack ONCE, learn the scene key from it, then write the sampling flags
    // the plan chose straight into their two slots. Those slots are
    // excluded from the key precisely so this is safe — the flags are outputs
    // of the decision that produced them and cannot change it. Nothing else
    // in the block depends on subpixel or jitterScale, so the block is not
    // packed a second time.
    // The live view keeps a reprojected history, where that is on. A moving
    // frame is shown from it. A held view is averaged in place, exactly as a
    // capture is, and the history is only what the picture is carried over
    // from while that average builds (see the present below).
    const historyOn = this.reproject.on && !this._offline;
    // While moving, the surfaces filter over the history's pixel, not the
    // march's. A held view's average is on the march's own grid.
    const filterFootprint = historyOn && this._cameraMoving
      ? renderSize[0] / this.historySize(outputSize, renderSize)[0] : 1.0;
    view = screen.under(view);
    screen.prepare({ ...view, renderSize });
    const u = packUniforms(screen.sceneState(), {
      ...view, outputSize, renderSize, filterFootprint,
      cloudStride: this.cloudStride, liveSteam: steamLive,
      iceMode: this.iceMode && screen.field.iceView !== null });
    // The march at another sampling or on another grid (a hold rung, a grid
    // filled) under a parked camera restarts the average instead of blending
    // into it. Any scene-key change with a still camera takes the one-frame
    // motion blend (_accumulationPlan), which suits a value that glides —
    // exposure, haze — but this is a step. In flight the key changes every
    // frame anyway, and the motion blend is the point, so a moving camera is
    // left to it.
    const methodKey = `${this.rendererKind}|${this._witnessMarchKey(screen)}|`
      + `${screen.seaRevision}`;
    if (this._accumMethod !== undefined && methodKey !== this._accumMethod
        && !this._cameraMoving) {
      // It draws the same picture, so the history is kept for the average to
      // be carried over from. Let go, the first sample after it would be on
      // screen alone.
      this._resetAccumulation({ keepHistory: true });
    }
    this._accumMethod = methodKey;
    // Under another sun, haze or ice crystal (quickscreen.js) the picture is
    // another one: what the history holds of the last would show through it as
    // outlines. It begins again from this frame, and a held view is carried
    // over from that. In flight too, which the tier probe's frames count as.
    const lightKey = screen.lightKey ?? null;
    if (lightKey !== null && this._accumLight != null
        && lightKey !== this._accumLight) {
      this._resetAccumulation();
    }
    this._accumLight = lightKey;
    // The live steam's clock is kept out of the key, as the sampling flags
    // are: written back once the plan is made (the march does not read it;
    // fs_steam_live does).
    const steamClock = u[SLOT.SCENE_CLOCK];
    if (steamLive) u[SLOT.SCENE_CLOCK] = 0.0;
    const plan = this._accumulationPlan(u, deltaSeconds);
    let history = null;
    if (historyOn) {
      // With a history to average over, a moving frame takes the whole
      // jitter (the in-place blend holds it back; see _accumulationPlan).
      if (!plan.still) {
        plan.subpixel = true;
        plan.jitterScale = this.reproject.jitterScale;
      }
      history = this._reprojectionPlan(u, deltaSeconds, outputSize,
                                       renderSize, plan);
    } else if (this._history) {
      this._history.valid = false;
    }
    if (this.reproject.on) this._ensureGuideTarget(targets);
    u[SLOT.SCENE_CLOCK] = steamClock;
    u[SLOT.SUBPIXEL_JITTER] = plan.subpixel ? 1.0 : 0.0;
    u[SLOT.JITTER_SCALE] = plan.jitterScale;
    // u.lens_dt: lens water's dt for the state pass, which reads nothing
    // else of this frame but the camera. Written after the plan, like the
    // sampling flags, so it is never part of the scene key.
    u[SLOT.LENS_DT] = lens ? lens.dt : 0.0;
    this.device.queue.writeBuffer(screen.frameUniformBuf, 0, u);

    const encoder = this.device.createCommandEncoder();

    // One scratch array for the blend weights, refilled rather than rebuilt.
    // writeBuffer copies out of it synchronously, so reusing it is safe.
    this._accumWeights[0] = plan.prevWeight;
    this._accumWeights[1] = plan.sampleWeight;
    this.device.queue.writeBuffer(this.accumUniformBuf, 0, this._accumWeights);

    const pass = (viewRef) => encoder.beginRenderPass({
      colorAttachments: [{
        view: viewRef, loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });

    signal?.throwIfAborted();
    let marchTimed = null;
    if (city) {
      this._encodeCity(encoder, targets, screen, pipelines, this._sampleAttachments(targets));
    } else {
      marchTimed = this._timeWitnessMarch(targets, screen);
      if (this.boundedQueue) {
        await this._marchWitnessWaited(encoder, targets, screen, pipelines[0],
                                       { onBand, signal });
      } else {
        this._marchWitnessNow(encoder, targets, screen, pipelines[0]);
      }
    }

    // The in-place average, wherever it is what the picture is or is
    // becoming: without a history, and for a held view.
    const inPlace = !historyOn || plan.still;
    let accTex = null;
    if (inPlace) {
      // The accumulator ping-pongs between two textures, so there are
      // exactly two bind groups for the whole life of a target set. They
      // are built when the render target is allocated, not every frame.
      accTex = this._accumIndex === 0 ? targets.accumB : targets.accumA;
      const p = pass(accTex.createView());
      p.setPipeline(this.accumPipeline);
      p.setBindGroup(0, targets.accumBindGroups[this._accumIndex]);
      p.draw(3);
      p.end();
    }
    // The history takes every live frame, held ones too: it is what a
    // held view is carried over from, and what the next moving frame
    // continues.
    const histTex = historyOn
      ? this._encodeResolve(encoder, targets, history) : null;
    let outTex = accTex ?? histTex;

    // The live steam goes over whichever image is shown: the in-place
    // average, on the march's grid, or the history, on its own.
    const overAccum = () => (steamLive
      ? this._encodeSteam(encoder, targets, accTex, steamPipeline) : accTex);
    const overHistory = () => (steamLive
      ? this._encodeSteamOnHistory(encoder, targets, history, u, steamPipeline)
      : histTex);
    const lensTex = this._encodeLensState(encoder, lens, lensPipeline);
    // How much of a held view's picture is its own average yet (1: all
    // of it), the rest being the history it is carried over from.
    const own = !historyOn ? 1.0
      : !inPlace ? 0.0
      : this._bridgeWeight(plan.nextCount);
    const exact = (tex) => tex.width === outputW && tex.height === outputH;
    if (own >= 1.0) {
      outTex = accTex;
      const shown = overAccum();
      this._encodeBlit(encoder, shown, targetView, targetFormat, exact(shown),
                       lensTex);
    } else if (own <= 0.0) {
      outTex = histTex;
      const shown = overHistory();
      this._encodeBlit(encoder, shown, targetView, targetFormat, exact(shown),
                       lensTex);
    } else {
      outTex = accTex;
      this._encodeBridge(encoder, overHistory(), overAccum(), own, targetView,
                         targetFormat, lensTex);
    }
    this._lastSteamOnHistory = steamLive && outTex === histTex;
    encodeOverlays(overlays, encoder, targetView, targetFormat);
    await this._submit(encoder.finish());
    marchTimed?.();
    onBand?.({ done: targets.h, total: targets.h });
    this._startLensRead();

    this._accumIndex = 1 - this._accumIndex;
    this._accumCount = plan.nextCount;
    if (++screen.frames % CAPPED_CHECK_FRAMES === 0) this._checkWitnessCapped(screen);
    this._lastPresented = outTex;
    this._lastScreen = screen;
    this._lastSteamLive = steamLive;
    return true;
  }

  /** Release the render targets. Pipelines and modules go with the object. */
  destroy() {
    for (const tex of [...(this._lensState ?? []), this._lensDry]) {
      tex?.destroy();
    }
    this._lensReadBuf?.destroy();
    this._releaseMeterTargets();
    this._releaseTargetPool();
    this._targets = null;
    this._lastPresented = null;
    this.accumUniformBuf?.destroy();
    this._steamUniformBuf?.destroy();
    this.blockTable?.destroy();
    this._destroyed = true;
    this.witness?.destroy();
    this.witness = null;
    this.quick?.destroy();
    this.quick = null;
    this._rendererKind = "glimpse";
  }
}

// They are methods of the one class: what they keep is the constructor's.
for (const methods of [
  quality, holding, quick, witness, witnessbands, nightcity, pipelines, targets,
  accumulation, history, offline, lens, steam, present, meter,
]) {
  Object.defineProperties(Renderer.prototype,
                          Object.getOwnPropertyDescriptors(methods));
}
