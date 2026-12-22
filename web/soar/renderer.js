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
import { retireAfterSubmittedWork } from "./gpu.js";
import { shaderVariantKey } from "./shader.js";
import { BlockTable } from "./blocktable.js";
import { PassGraph } from "./passgraph.js";
import { HISTORY_AUX_FORMAT, RESOLVE_UNIFORM_FLOATS, resolveShader,
         defaultReprojection } from "./reproject.js";
import { CAPPED_CHECK_FRAMES } from "./witnessscreen.js";
import { SAMPLE_FORMAT, ACCUM_FORMAT, SURFACE_FORMAT, VEIL_FORMAT,
         LIGHT_CACHE_FORMAT } from "./renderer/formats.js";
import { isPending } from "./renderer/pipelines.js";
import { ACCUM_SHADER } from "./renderer/accumulation.js";
import { presentShader, encodeOverlays } from "./renderer/present.js";
import { quality } from "./renderer/quality.js";
import { holding } from "./renderer/holding.js";
import { quick } from "./renderer/quick.js";
import { witness } from "./renderer/witness.js";
import { witnessbands } from "./renderer/witnessbands.js";
import { pipelines } from "./renderer/pipelines.js";
import { targets } from "./renderer/targets.js";
import { accumulation } from "./renderer/accumulation.js";
import { history } from "./renderer/history.js";
import { offline } from "./renderer/offline.js";
import { lens } from "./renderer/lens.js";
import { steam } from "./renderer/steam.js";
import { present } from "./renderer/present.js";
import { lightcache } from "./renderer/lightcache.js";
import { meter } from "./renderer/meter.js";

// Frame-index spacing between the samples of one frame. The index seeds the
// jitter and the dither, and the viewer's own index steps by 1 per frame, so
// a stride of 1 here would make sample s of this frame the twin of sample 0
// of the frame s later — correlated noise that averages to a pattern.
const SPP_FRAME_INDEX_STRIDE = 4096;

export class Renderer {
  /**
   * `scene` supplies the resident GPU resources and the field geometry:
   * {store, nestView, oceanView, bmin, bmax, minVoxelM,
   *  minVoxelNestM, nested, nestBmin, nestBmax, oceanFifDx, oceanTileExtent,
   *  surfacePeriod, clockPeriod, oceanMaxLod}. `store` is the cloud field
   *  as it is stored (fieldbricks.js FieldStore). oceanView is binding 3,
   *  the surface's tile (the ocean's normals, the city's density).
   */
  constructor(device, shaders, scene,
              { canvasFormat, lensSource, mathSource, surfaceGraphs }) {
    if (typeof lensSource !== "string") {
      throw new Error("Renderer needs lensSource, lens.wgsl's text.");
    }
    if (typeof mathSource !== "string") {
      throw new Error("Renderer needs mathSource, math.wgsl's text.");
    }
    // Reprojected history (reproject.js): the settings, and the history
    // itself once a moving frame has needed it (_historyFor).
    this.reproject = defaultReprojection();
    this.historyScaleOverride = null;
    this._history = null;
    this.device = device;
    // Each surface's module source (shader.js loadShaders).
    this.shaders = shaders;
    this.scene = scene;
    // Which march makes the frame's sample (renderer/quick.js `screen`):
    // glimpse's own, or witness's, lit by glimpse's quick light of the day
    // (quickscreen.js, held by setQuick) or by witness's lighting
    // (witnessscreen.js) once one is held and chosen (setWitness,
    // setRendererKind). Set before the tier, whose rungs carry the march's
    // settings.
    this.witness = null;
    this.quick = null;
    this._iceMode = false;
    this._rendererKind = "glimpse";
    this._destroyed = false;
    this._retiling = null;
    // Told when glimpse's light has followed the view to another sun, haze or
    // tiling: (null), or (error) where it could not.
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
    this.stepFactor = null;
    this.lightStepFactor = null;
    this._resetAccumulation();          // _applyRung resets it again; be defined first
    this._applyEffectiveQuality();

    this.motionBlendAlpha = K.DEFAULT_MOTION_BLEND_ALPHA;
    this.motionResetTranslationM = K.DEFAULT_MOTION_RESET_TRANSLATION_FRACTION *
      Math.min(scene.bmax[0] - scene.bmin[0], scene.bmax[1] - scene.bmin[1]);

    this._modules = new Map();
    this._pipelines = new Map();
    this._pendingPipelines = new Map();
    this._failedPipelines = new Map();
    this._prefetchArmed = false;          // see prefetchPipelines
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

    this.uniformBuf = device.createBuffer({
      label: "soar-uniforms",
      size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.accumUniformBuf = device.createBuffer({
      label: "soar-accum-uniforms",
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.volSampler = device.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge", magFilter: "linear", minFilter: "linear",
    });
    // The periodic read of the same volume. Texture axes: u indexes field z
    // (never periodic), v field y, w field x. Repeat on the two lateral axes
    // is what makes filtering exact across the wrap seam with no ghost
    // ring uploaded — see volume.wgsl sample_level.
    this.volWrapSampler = device.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "repeat",
      addressModeW: "repeat", magFilter: "linear", minFilter: "linear",
    });
    this.oceanSampler = device.createSampler({
      addressModeU: "repeat", addressModeV: "repeat",
      magFilter: "linear", minFilter: "linear", mipmapFilter: "linear",
    });
    const rayVis = GPUShaderStage.FRAGMENT;
    this.rayLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: rayVis, buffer: {} },
        { binding: 1, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 2, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 3, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 4, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 5, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 6, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 7, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 8, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        // The levels' height tables (uniforms.wgsl), read with textureLoad.
        { binding: 9, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 10, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // Where the field's bricks are, when it is stored as bricks.
        { binding: 11, visibility: rayVis,
          texture: { sampleType: "uint", viewDimension: "3d" } },
      ],
    });
    // Group 1 of the march and of the passes that continue a picture: the
    // traced surface and the veil, which the march reads, and between them
    // the previous state of a pass that has one (lens water, live steam).
    // They share this one layout, so every one sets group 1: stand-ins
    // where it reads nothing.
    this.surfaceLayout = device.createBindGroupLayout({
      label: "soar-surface-layout",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // The veil (uniforms.wgsl veil_buf), read by the march.
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "uint", viewDimension: "2d" } },
      ],
    });
    this.rayPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.rayLayout, this.surfaceLayout],
    });
    this._surfaceDummy = device.createTexture({
      label: "soar-surface-dummy", size: [1, 1], format: SURFACE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this._veilDummy = device.createTexture({
      label: "soar-veil-dummy", size: [1, 1], format: VEIL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.surfaceDummyGroup = device.createBindGroup({
      label: "soar-surface-dummy",
      layout: this.surfaceLayout,
      entries: [
        { binding: 0, resource: this._surfaceDummy.createView() },
        { binding: 1, resource: this._surfaceDummy.createView() },
        { binding: 2, resource: this._veilDummy.createView() },
      ],
    });
    // A surface that is traced before the march (the city): the table its
    // passes read, and the passes, from the shader's manifest (shader.js
    // loadShaders). Null over the sea.
    this.blockTable = null;
    this.surfaceGraph = null;
    if (scene.city) {
      this.blockTable = new BlockTable(device, scene.cityCells.n);
      this.surfaceGraph = new PassGraph(
        device, "city", surfaceGraphs.city, this.rayLayout,
        this.blockTable.layout);
      // The picture over a layer of clouds marched for some of its pixels
      // (city/cloudlayer.wgsl) reads the surface, the veil and the layer.
      const texture = (binding, sampleType) => ({
        binding, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType, viewDimension: "2d" } });
      this.overCloudsLayout = device.createBindGroupLayout({
        label: "soar-over-clouds",
        entries: [texture(0, "unfilterable-float"), texture(2, "uint"),
                  texture(7, "uint")] });
      this.overCloudsPipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [this.rayLayout, this.overCloudsLayout] });
      // The live steam reads the picture so far and the table.
      this.steamPipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [this.rayLayout, this.surfaceLayout,
                           this.blockTable.layout] });
    }
    // The light cache (binding 7) starts as a 1x1x1 zero stand-in, like the
    // nest's. Every march reads its green channel, the cloud overhead, for
    // the sky visibility. Whether the sun's optical depth is read from its
    // red channel is the tier's choice (QUALITY_PRESETS.lightCache), with
    // lightCacheMode as a whole-session override for A/B ("auto" follows
    // the tier; "on"/"off" force). The flag packed into the block is wanted
    // AND baked: while a bake for a new sun is unfinished the march goes to
    // the sun itself. The green channel does not depend on the sun, and a
    // re-bake rewrites the same texture, so it stays right through one.
    this._lightTauDummy = device.createTexture({
      label: "soar-light-tau-dummy", size: [1, 1, 1], dimension: "3d",
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this._lightTauDummy }, new Uint16Array([0, 0]),
      { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    // Binding 8 (ice-detection mode): the scene's ice-fraction
    // volume when it has one, this zero stand-in otherwise. The mode flag is
    // packed into u.ice_mode only when a real texture is bound.
    // r8unorm, the one format the ice fraction is stored in anywhere — the
    // demo bake writes it (tools/prebake_demos.py), the NetCDF ingest
    // quantizes to it (ingest/worker.js), and the real texture is created as
    // it. The binding takes either, since the layout only asks for a float
    // sample type; matching it anyway is so that "what format is the ice
    // fraction" has one answer rather than one answer and an exception.
    this._iceDummy = device.createTexture({
      label: "soar-ice-frac-dummy", size: [1, 1, 1], dimension: "3d",
      format: "r8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this._iceDummy }, new Uint8Array([0]),
      { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);
    this._lightTauTex = null;
    this._lightBake = null;           // in-flight bake state, or null
    this.lightCacheMode = "auto";
    // Advanced-panel override for the parked sample count; null follows
    // the tier's parkedFrames.
    this.parkedSppOverride = null;
    this._lightCacheReady = false;
    this.refreshBindGroup();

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
        // Lens water's state texel (passes.wgsl fs_lens_state).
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
      label: "resolve", code: resolveShader(mathSource),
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
      code: presentShader(lensSource),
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
   * error text, which the failure panel then shows.
   */
  async init() {
    this._shaderModules.push(this._module(this._shaderSpec()));

    const problems = [];
    for (const module of this._shaderModules) {
      const info = await module.getCompilationInfo?.();
      for (const message of info?.messages ?? []) {
        if (message.type !== "error") continue;
        problems.push(
          `line ${message.lineNum}:${message.linePos} — ${message.message}`);
      }
    }
    if (problems.length) {
      throw new Error(`The shader did not compile.\n${problems.join("\n")}`);
    }

    // The march only ever targets the float intermediate now; everything
    // reaches the canvas through the (dithering) present pass. Awaited, so a
    // pipeline that fails to build rejects here with its own message — and
    // with it the scene's surface passes, which every march needs. (By day
    // the march is witness's, compiled with its light: lightGlimpse.)
    if (!this.glimpseIsQuick) await this._rayPipeline(SAMPLE_FORMAT, this.lighting);
    for (const sp of this._surfacePipelines()) await sp;
    await this.blockTable?.fill(this._module(this._surfaceSpec()),
                                this.scene.oceanView, this.scene.oceanFifDx);
    // Lens water's state step runs every live frame while the switch is on
    // (the default): built here, not on the first frame that needs it.
    await this._lensPipeline(this.lighting);
    // Likewise the city's live steam, drawn on every live city frame.
    if (this.scene.city) await this._steamPipeline(this.lighting);
    this.device.pushErrorScope("validation");
    this._blitPipeline(this.canvasFormat, true);
    this._blitPipeline(this.canvasFormat, false);
    const error = await this.device.popErrorScope();
    if (error) {
      throw new Error(`Setting up the render pipelines failed: ${error.message}`);
    }
    this._prefetchArmed = true;
    this.prefetchPipelines();
  }

  /**
   * Rebuild the bind group against the scene's current textures. Must be
   * called whenever a nest is attached or removed — binding 5 otherwise still
   * points at the 1x1x1 stand-in and the nest renders as nothing at all.
   */
  refreshBindGroup() {
    // A nest attached or removed moves the NESTED specialization.
    this.prefetchPipelines();
    this.rayBindGroup = this._rayGroup("soar-raymarch", this.uniformBuf);
    // The live steam's own group over the same textures, rebuilt on need.
    this._steamRayGroup = null;
  }

  /**
   * Group 0 of a march, reading `uniformBuf`: the uniform block, the volume,
   * the surface tile, the nest, the sun-tau cache and the ice fraction. The
   * frame, the light bake and the exposure meter each bind one, with a
   * uniform buffer of their own.
   */
  _rayGroup(label, uniformBuf) {
    const scene = this.scene;
    const [levelZ, nestLevelZ] = scene.levelTableViews();
    return this.device.createBindGroup({
      label,
      layout: this.rayLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: scene.store.view },
        { binding: 2, resource: this.volSampler },
        { binding: 3, resource: scene.oceanView },
        { binding: 4, resource: this.oceanSampler },
        { binding: 5, resource: scene.nestView },
        { binding: 6, resource: this.volWrapSampler },
        { binding: 7, resource:
            (this._lightTauTex ?? this._lightTauDummy).createView() },
        { binding: 8, resource:
            scene.iceView ?? this._iceDummy.createView() },
        { binding: 9, resource: levelZ },
        { binding: 10, resource: nestLevelZ },
        { binding: 11, resource: scene.store.indexView },
      ],
    });
  }

  /** Ice detection's false colour, drawn by glimpse's own march. */
  get iceMode() { return this._iceMode; }

  set iceMode(on) {
    if (Boolean(on) === this._iceMode) return;
    this._changeMarch(() => { this._iceMode = Boolean(on); });
    this.prefetchPipelines();
  }

  /** Ice mode actually reaches the shader only with a real ice texture. */
  get iceModeActive() {
    return Boolean(this.iceMode && this.scene.iceView);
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
    // glimpse's quick light is for the field as it tiled: another is made.
    this._retile();
    // Nothing to re-upload: the wrap is a sampler and a shader branch, not
    // texels. Accumulation resets by itself — u.periodic_flag is in the
    // scene-identity key — and the specialized module is picked per frame.
    this.prefetchPipelines();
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
    // interval (see passes.wgsl fs_lens_state).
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
    // The march pipeline, the surface's pipelines and the render targets for
    // the state as it stands after the LAST await:
    // from the end of this loop to the first submit nothing awaits, so the
    // specialization, the lighting method, the targets and the uniforms
    // below all describe one moment. The method is read once — it picks the
    // pipelines and it is what the block packs — or a bake finishing between
    // two reads would march one method under the other's scene key. The
    // pair resolves together, so a frame never encodes one without the
    // other. A variant still compiling is waited out only when the caller
    // asks (offline renders, which own the renderer); the live loop gets
    // `false` back, marches nothing, keeps its last picture and asks again
    // next frame, so no frame of it is ever suspended on a compile while the
    // field or a capture changes under it. Fetching the targets can itself
    // await (a resize drains the pool; the surface target is made on first
    // need), so the loop only exits once the variant, the method and the
    // render size it chose are still the renderer's after those awaits.
    let lighting;
    let rayPipeline;
    // Over the night city at the tiers that march a ray for some pixels
    // only: the clouds' pipeline, and rayPipeline then draws the picture
    // from what it leaves (cloudStride).
    let cloudPipeline = null;
    let cloudStride;
    let surfacePipelines;
    let lensPipeline = null;
    let steamPipeline = null;
    let renderSize;
    let targets;
    // witness's march, where it makes the sample (`screen`): no surface
    // passes (it has no land), and its own pipeline.
    let witness;
    for (;;) {
      lighting = this.lighting;
      witness = this.screen;
      cloudStride = witness ? 0 : this.cloudStride;
      const [cp, p] = cloudStride > 0
        ? this._cloudLayerPipelines(SAMPLE_FORMAT, lighting)
        : [null, witness ? this._witnessPipeline(witness)
          : this._rayPipeline(SAMPLE_FORMAT, lighting)];
      const sps = witness ? [] : this._surfacePipelines();
      const lp = lens ? this._lensPipeline(lighting) : null;
      const stp = steamLive ? this._steamPipeline(lighting) : null;
      const pending = [cp, p, ...sps, lp, stp].filter((q) => q && isPending(q));
      if (pending.length > 0) {
        if (!waitForPipeline) {
          // Recorded; thrown when next requested.
          for (const q of pending) q.catch(() => {});
          return false;
        }
        await Promise.all(pending);
        continue;
      }
      const variant = shaderVariantKey(this._shaderSpec({ lighting }));
      renderSize = renderTargetSize(outputSize, this.renderScale);
      targets = await this._targetsFor(renderSize[0], renderSize[1]);
      // A scene with a traced surface needs the set's surface target(s),
      // made on first need.
      await this._ensureSurfaceTarget(targets);
      if (cloudStride > 0) this._ensureCloudLayer(targets, cloudStride);
      if (steamLive) await this._ensureLiveTarget(targets);
      const lightingNow = this.lighting;
      const sizeNow = renderTargetSize(outputSize, this.renderScale);
      const witnessNow = this.screen;
      if (lightingNow.lightCache === lighting.lightCache
          && witnessNow === witness
          && (witness ? 0 : this.cloudStride) === cloudStride
          && shaderVariantKey(this._shaderSpec({ lighting })) === variant
          && sizeNow[0] === renderSize[0] && sizeNow[1] === renderSize[1]) {
        // witness's march is cut into bands by what it costs (bands.js),
        // and where that is not measured it is found first, off the frame:
        // like a pipeline still compiling, waited out only when the caller
        // asks, and the state looked at again after.
        if (witness && this._witnessProbeError) {
          const err = this._witnessProbeError;
          this._witnessProbeError = null;
          throw err;
        }
        const seen = () => (typeof view === "function" ? view() : view);
        // glimpse's light follows the view: the live loop draws with the one
        // in hand meanwhile, and whoever waits, waits for the view's own.
        if (witness && waitForPipeline && !witness.litFor(seen())) {
          await witness.lightFor(seen());
          continue;
        }
        if (witness && this._witnessPixelCost(witness) === null) {
          const probe = this._probeWitnessCost(targets, witness, p, seen(), outputSize);
          if (!waitForPipeline) return false;
          await probe;
          continue;
        }
        rayPipeline = p;
        cloudPipeline = cp;
        surfacePipelines = sps;
        lensPipeline = lp;
        steamPipeline = stp;
        break;
      }
    }
    const targetView = typeof target === "function" ? target() : target;
    if (typeof view === "function") view = view();

    // Pack ONCE, learn the scene key from it, then write the sampling flags
    // the plan chose straight into their two slots. Those slots are
    // excluded from the key precisely so this is safe — the flags are outputs
    // of the decision that produced them and cannot change it. Nothing else
    // in the block depends on subpixel or jitterScale, so the block is not
    // packed a second time.
    const state = this._sceneState();
    // The effective flags, not the wishes: a wanted-but-unbaked cache reads
    // the live march. The method is in the scene key, so a bake completing, a
    // rung switching methods or an override is a scene change: never
    // averaged with the old method, and with a parked camera a clean
    // restart (see methodKey below).
    // The live view keeps a reprojected history, where that is on. A moving
    // frame is shown from it. A held view is averaged in place, exactly as a
    // capture is, and the history is only what the picture is carried over
    // from while that average builds (see the present below).
    // A tier that takes several samples a frame (Max, as shipped) has no
    // use for it: eight fresh samples blended in place are closer to the
    // converged picture in flight than one history is (measured, congestus
    // cruise: 1.9 against 2.6 of 255 RMS), because the history's own error
    // is then larger than the noise it removes.
    const samples = Math.max(1, this.sppPerFrame);
    const historyOn = this.reproject.on && !this._offline && samples === 1;
    // While moving, the surfaces filter over the history's pixel, not the
    // march's. A held view's average is on the march's own grid.
    const filterFootprint = historyOn && this._cameraMoving
      ? renderSize[0] / this.historySize(outputSize, renderSize)[0] : 1.0;
    // witness's block is its field's (the floor at z = 0, nothing of
    // glimpse's surfaces), under the same view and the sun of its light.
    if (witness) {
      view = witness.under(view);
      witness.prepare({ ...view, renderSize });
    }
    const u = witness
      ? packUniforms(witness.sceneState(), {
        ...view, outputSize, renderSize, filterFootprint })
      : packUniforms(state, {
        ...view, outputSize, renderSize,
        ...lighting,
        iceMode: this.iceModeActive,
        liveSteam: steamLive,
        filterFootprint,
        cloudStride,
      });
    // A change of lighting method under a parked camera restarts the
    // average instead of blending into it. Any scene-key change with a
    // still camera takes the one-frame motion blend (_accumulationPlan),
    // which suits a value that glides — exposure, haze — but a method switch
    // is a step: a bake finishing, a tier changing methods or a K toggle
    // replaces one lighting model with another, and the blend would hold a
    // ~42% ghost of the old one for a frame before the average restarted.
    // In flight the key changes every frame anyway, and the motion blend is
    // the point, so a moving camera is left to it.
    const methodKey = witness
      ? `witness|${this._witnessMarchKey(witness)}|${witness.seaRevision}`
      : `${lighting.lightCache}|${lighting.aheadMarch}|${lighting.fineGradient}`;
    if (this._accumMethod !== undefined && methodKey !== this._accumMethod
        && !this._cameraMoving) {
      // witness's march at another sampling or on another grid (a hold rung,
      // a grid filled) draws the same picture: the average starts again, and
      // the history is kept for it to be carried over from. Let go, the
      // first sample after it would be on screen alone.
      this._resetAccumulation({ keepHistory: Boolean(witness) });
    }
    this._accumMethod = methodKey;
    // The live steam's clock is kept out of the key, as the sampling flags
    // are: written back once the plan is made (the march does not read it;
    // fs_steam_live does).
    const steamClock = u[SLOT.SCENE_CLOCK];
    if (steamLive) u[SLOT.SCENE_CLOCK] = 0.0;
    const plan = this._accumulationPlan(u, deltaSeconds);
    let history = null;
    // Whether the history held a picture before this frame: what a held
    // view can be carried over from.
    let hadHistory = false;
    if (historyOn) {
      // With a history to average over, a moving frame takes the whole
      // jitter (the in-place blend holds it back; see _accumulationPlan).
      if (!plan.still) {
        plan.subpixel = true;
        plan.jitterScale = this.reproject.jitterScale;
      }
      hadHistory = Boolean(this._history?.valid);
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
    // witness's march reads its own copy of the block; the passes after it
    // (the lens's state) read the renderer's.
    const writeU = () => {
      this.device.queue.writeBuffer(this.uniformBuf, 0, u);
      if (witness) this.device.queue.writeBuffer(witness.frameUniformBuf, 0, u);
    };
    writeU();

    const encoder = this.device.createCommandEncoder();

    // How many jittered marches go into this one presented frame. Every tier
    // but Max takes a single one; see QUALITY_PRESETS.
    //
    // They are separate submissions rather than one long pass, and that is the
    // safety property, not an implementation detail: each command buffer is
    // exactly one ordinary frame's worth of work, so eight samples cost eight
    // frames of GPU time and never one pass eight times longer. Metal's
    // watchdog kills a pass by duration, so the loop is what lets a tier this
    // dear exist at all without risking the device. (It also means the
    // uniform buffer can be rewritten between samples, which is what
    // decorrelates their jitter.)
    let outTex = null;
    for (let s = 0; s < samples; s++) {
      const sampleIndex = (view.frameIndex ?? 0) + s * SPP_FRAME_INDEX_STRIDE;
      const step = s === 0 ? plan : this._extraSamplePlan(plan.jitterScale);
      if (s > 0) {
        // Only the three components that differ between samples of one view,
        // for the reason the full repack is avoided above. None of them is in
        // the scene key, so the key computed once still describes all of them.
        u[SLOT.FRAME_INDEX] = sampleIndex;
        u[SLOT.SUBPIXEL_JITTER] = step.subpixel ? 1.0 : 0.0;
        u[SLOT.JITTER_SCALE] = step.jitterScale;
        writeU();
      }
      // One scratch array for the blend weights, refilled rather than rebuilt.
      // writeBuffer copies out of it synchronously, so reusing it is safe.
      this._accumWeights[0] = step.prevWeight;
      this._accumWeights[1] = step.sampleWeight;
      this.device.queue.writeBuffer(this.accumUniformBuf, 0, this._accumWeights);

      const enc = s === 0 ? encoder : this.device.createCommandEncoder();
      const sPass = (viewRef) => enc.beginRenderPass({
        colorAttachments: [{
          view: viewRef, loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });

      // The surface pass runs per SAMPLE, after this sample's uniform
      // rewrite: its ray is this sample's ray.
      signal?.throwIfAborted();
      let marchTimed = null;
      if (witness) {
        marchTimed = this._timeWitnessMarch(targets, witness);
        if (this.boundedQueue) {
          await this._marchWitnessWaited(
            enc, targets, witness, rayPipeline, this.reproject.on,
            { onBand, signal });
        } else {
          this._marchWitnessNow(enc, targets, witness, rayPipeline,
                                this.reproject.on);
        }
      } else {
        this._encodeMarch(enc, targets, this.rayBindGroup, rayPipeline,
                          surfacePipelines, this.reproject.on, cloudPipeline);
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
        const p = sPass(accTex.createView());
        p.setPipeline(this.accumPipeline);
        p.setBindGroup(0, targets.accumBindGroups[this._accumIndex]);
        p.draw(3);
        p.end();
      }
      // The history takes every live frame, held ones too: it is what a
      // held view is carried over from, and what the next moving frame
      // continues.
      const histTex = historyOn
        ? this._encodeResolve(enc, targets, history) : null;
      outTex = accTex ?? histTex;

      // Only the last sample reaches the screen: the ones before it are the
      // picture being built, and presenting each would be a strobe.
      if (s === samples - 1) {
        // The live steam goes over whichever image is shown: the in-place
        // average, on the march's grid, or the history, on its own.
        const overAccum = () => (steamLive
          ? this._encodeSteam(enc, targets, accTex, steamPipeline) : accTex);
        const overHistory = () => (steamLive
          ? this._encodeSteamOnHistory(enc, targets, history, u, steamPipeline)
          : histTex);
        const lensTex = this._encodeLensState(enc, lens, lensPipeline);
        // How much of a held view's picture is its own average yet (1: all
        // of it), the rest being the history it is carried over from.
        const own = !historyOn ? 1.0
          : !inPlace ? 0.0
          : this._bridgeWeight(step.nextCount, hadHistory);
        const exact = (tex) => tex.width === outputW && tex.height === outputH;
        if (own >= 1.0) {
          outTex = accTex;
          const shown = overAccum();
          this._encodeBlit(enc, shown, targetView, targetFormat, exact(shown),
                           lensTex);
        } else if (own <= 0.0) {
          outTex = histTex;
          const shown = overHistory();
          this._encodeBlit(enc, shown, targetView, targetFormat, exact(shown),
                           lensTex);
        } else {
          outTex = accTex;
          this._encodeBridge(enc, overHistory(), overAccum(), own, targetView,
                             targetFormat, lensTex);
        }
        this._lastSteamOnHistory = steamLive && outTex === histTex;
        encodeOverlays(overlays, enc, targetView, targetFormat);
      }
      await this._submit(enc.finish());
      marchTimed?.();
      onBand?.({ done: targets.h, total: targets.h });
      if (s === samples - 1) this._startLensRead();   // the one with the copy

      this._accumIndex = 1 - this._accumIndex;
      this._accumCount = step.nextCount;
      if (witness && ++witness.frames % CAPPED_CHECK_FRAMES === 0) {
        this._checkWitnessCapped(witness);
      }
    }
    this._lastPresented = outTex;
    this._lastSteamLive = steamLive;
    return true;
  }

  /**
   * One march into `targets.sample`, preceded — in a scene with a traced
   * surface — by that surface's passes (passgraph.js) into
   * `targets.surface`, which the march then reads at group 1. `surfaces` is
   * their pipelines (_surfacePipelines), none over the sea. They use the
   * same uniforms, so they trace exactly the rays the march composites.
   * With `cloudPipeline` the clouds are marched into `targets.clouds` first,
   * and `rayPipeline` draws the picture from them (_cloudLayerPipelines).
   * Every march in the renderer goes through here or through the meter,
   * which mirrors it on its own targets.
   */
  _encodeMarch(encoder, targets, rayBindGroup, rayPipeline, surfaces,
               guide = false, cloudPipeline = null) {
    let marchGroup = this.surfaceDummyGroup;
    if (surfaces.length > 0) {
      this.surfaceGraph.encode(encoder, rayBindGroup, this.blockTable.group,
                               surfaces, targets.surface);
      marchGroup = targets.surface.group;
    }
    if (cloudPipeline) {
      const c = encoder.beginRenderPass({ colorAttachments: [{
        view: targets.clouds.view, loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
      c.setPipeline(cloudPipeline);
      c.setBindGroup(0, rayBindGroup);
      c.setBindGroup(1, marchGroup);
      c.draw(3);
      c.end();
      marchGroup = targets.clouds.group;
    }
    const colorAttachments = [{
      view: targets.sample.createView(), loadOp: "clear", storeOp: "store",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }];
    // The motion guide beside the sample, for a march compiled to write it
    // (MOTION_GUIDE).
    if (guide) {
      colorAttachments.push({
        view: targets.guide.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      });
    }
    const p = encoder.beginRenderPass({ colorAttachments });
    p.setPipeline(rayPipeline);
    p.setBindGroup(0, rayBindGroup);
    p.setBindGroup(1, marchGroup);
    p.draw(3);
    p.end();
  }

  /** Release the render targets. Pipelines and modules go with the object. */
  destroy() {
    for (const tex of [...(this._lensState ?? []), this._lensDry]) {
      tex?.destroy();
    }
    this._lensReadBuf?.destroy();
    this._releaseMeterTargets();
    this._meterUniformBuf?.destroy();
    this._meterUniformBuf = null;
    this._surfaceDummy?.destroy();
    for (const targets of this._targetPool?.values() ?? []) {
      targets.sample.destroy();
      targets.accumA.destroy();
      targets.accumB.destroy();
      targets.live?.destroy();
      for (const tex of targets.surface?.textures ?? []) tex.destroy();
    }
    this._targetPool?.clear();
    this._targets = null;
    this._lastPresented = null;
    this.uniformBuf?.destroy();
    this.accumUniformBuf?.destroy();
    this._iceDummy?.destroy();
    this._veilDummy?.destroy();
    this.blockTable?.destroy();
    // The sun-tau cache is volume/8 bytes — hundreds of MB on a large field
    // — and none of these were released here before: every change of field
    // leaked the lot. Fenced, because a frame or a bake submitted just
    // before teardown may still reference them.
    retireAfterSubmittedWork(
      this.device, this._lightTauTex, this._lightTauDummy,
      this._bakeUniformBuf, this._lightBake?.sliceTex);
    this._lightTauTex = this._lightTauDummy = this._bakeUniformBuf = null;
    this._lightBake = null;
    this._lightCacheReady = false;
    this._destroyed = true;
    this.witness?.destroy();
    this.witness = null;
    this.quick?.destroy();
    this.quick = null;
    this._rendererKind = "glimpse";
  }

  _sceneState() {
    const s = this.scene;
    return {
      bmin: s.bmin, bmax: s.bmax,
      dtView: this.dtView, dtLight: this.dtLight,
      periodic: this.periodic,
      oceanZ: 0.0,
      oceanReflectance: K.DEFAULT_OCEAN_REFLECTANCE,
      oceanFifDx: s.oceanFifDx,
      oceanTileExtent: s.oceanTileExtent,
      surfacePeriodM: s.surfacePeriod,
      clockPeriodS: s.clockPeriod,
      oceanEnabled: true,
      oceanMaxLod: s.oceanMaxLod,
      nested: s.nested,
      nestBmin: s.nestBmin,
      nestBmax: s.nestBmax,
      dtViewNest: this.dtViewNest,
      dtLightNest: this.dtLightNest,
      city: Boolean(s.city),
      cityOffsetM: s.cityOffsetM ?? [0.0, 0.0],
      fieldShape: s.store.shape,
    };
  }
}

// They are methods of the one class: what they keep is the constructor's.
for (const methods of [
  quality, holding, quick, witness, witnessbands, pipelines, targets, accumulation,
  history, offline, lens, steam, present, lightcache, meter,
]) {
  Object.defineProperties(Renderer.prototype,
                          Object.getOwnPropertyDescriptors(methods));
}
