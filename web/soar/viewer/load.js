// Viewer methods (load). Loading a field and letting it go: the surface
// tiles, the scene, the renderer and the overlays built for it, the loader's
// questions, the file picker, and dispose.

"use strict";

import * as K from "../constants.js";
import { Renderer } from "../renderer.js";
import { FlightCamera } from "../camera.js";
import { loadDemoScene, loadOceanTile } from "../scene.js";
import { NO_LIGHTING, lightingsOf, wantedRenderer } from "./witnessing.js";
import { Minimap } from "../minimap.js";
import { CityTile, CityLots } from "../citylots.js";
import { CityProps } from "../cityprops.js";
import { CityCollider } from "../collide.js";
import { FLYERS, destroyFlyers } from "./overlays.js";
import { unsetCamera } from "./developing.js";
import { fieldForm } from "../lightbake.js";
import { retireAfterSubmittedWork } from "../gpu.js";
import { warmMarch } from "../marchwarm.js";
import { witnessProblem } from "../witnessscreen.js";
import { FRAME_VARIANT, METER_VARIANT } from "../renderer/pipelines.js";
import { programsOf } from "../renderer/programs.js";
import { assertHdf5 } from "../ingest/signature.js";

const OCEAN_URL = "ocean";
const CITY_URL = "city";
/** How long (ms) going back to the start page waits for the card. */
const LEAVE_WAIT_MS = 3000;

/** Whether a moving picture is built from the ones before it: ?reproject=0|1
 *  overrides REPROJECT_DEFAULT, for comparing the two ways. */
function reprojects() {
  const asked = new URLSearchParams(location.search).get("reproject");
  return asked === null ? K.REPROJECT_DEFAULT : asked !== "0";
}

export const load = {
  /**
   * Begin to compile what draws `field`, of which only the form need be known
   * (a Scene, or what loadDemoScene's onField is told). What fails here is
   * asked for again, and says so, when the first picture needs it.
   */
  _warmFor(field, periodic) {
    const form = fieldForm(field, periodic);
    const frame = FRAME_VARIANT(reprojects());
    warmMarch(this.device, form, field.city ? [] : [frame, METER_VARIANT],
              { night: Boolean(field.city) }).catch(() => {});
    if (field.city) programsOf(this.device, this.shaders).warmCity(form, frame);
  },

  /**
   * Release everything the current field owns, once the frame in hand has
   * ended and the GPU has finished with it. Destroying a texture that submitted commands still reference is legal
   * by the letter of the spec and segfaults browsers in practice, so the
   * barrier is not optional.
   */
  async _releaseField() {
    await this.releaseBehold();
    this.dropStill();
    this.imageCamera = unsetCamera();
    this._stopLoop();
    // Zen's flight was laid over this field's bounds or this city, and a
    // track is a flight through this field.
    this.endZen();
    if (this.recorder.recording) this.recorder.stop();
    this.ui?.unsay("recording");
    this.flownTrack = null;
    if (!this.scene) return;
    await this._framing;
    try {
      await this.device.queue.onSubmittedWorkDone();
    } catch {
      // Same shape as dispose(): a device already lost has no queue to
      // drain, and that is precisely the case where the destroys below
      // matter least and must not throw.
    }
    const { scene } = this;
    this.renderer?.destroy();
    this.minimap?.destroy();
    destroyFlyers(this.flyers);
    this.scene = null;
    this.renderer = null;
    this.minimap = null;
    this.flyers = null;
    this.collider = null;
    this.frameIndex = 0;
    this._lastSignature = null;
    this.sunAzimuth = K.DEFAULT_SUN_AZIMUTH;
    this.sunElevation = K.DEFAULT_SUN_ELEVATION;
    await scene.release();
  },

  /**
   * The surface tiles are not anything about the data — the ocean is a
   * patch of sea surface, the city a patch of city — so they survive a
   * change of field and belong to the viewer, which is what disposes of
   * them. Each is loaded on first use and cached for the session.
   */
  async _surfaceTile(kind) {
    if (kind === "city") {
      // keepCells: the minimap draws the city out of the tile's own mip
      // 0, the flight collider builds its buildings from it too, and the
      // tile is the only place those bytes ever arrive. Held
      // for the session with the tile itself (8 MB beside a multi-GB
      // volume) rather than re-downloaded per field.
      return (this._cityTile ??=
        await loadOceanTile(this.device, CITY_URL, undefined,
                            { keepCells: true,
                              schema: K.SURFACE_TILE_SCHEMAS.city }));
    }
    return (this._ocean ??=
      await loadOceanTile(this.device, OCEAN_URL, undefined,
                          { schema: K.SURFACE_TILE_SCHEMAS.ocean }));
  },

  /**
   * Load (or replace) the field. Everything resident on the GPU for the old
   * one is released first — a second field would otherwise sit alongside the
   * first, and these are gigabytes.
   *
   * The new field is built into locals and only committed once all of it
   * exists. A shader that fails to compile half-way through would otherwise
   * leave a volume texture with no owner and no reference: gigabytes that
   * only a garbage collector knows about, released whenever it feels like it.
   */
  async loadField(source, progress) {
    await this._releaseField();

    let scene = null, renderer = null, minimap = null, flyers = null;
    let sun = null, minimapProblem = null, flyerProblem = null;
    let lit = null;
    try {
      const surface = (kind) => this._surfaceTile(kind);
      if (source.surfaceKind === "city") programsOf(this.device, this.shaders).warmCity();

      if (source.kind === "demo") {
        scene = await loadDemoScene(
          this.device, source.base, surface,
          (stage, fraction) => progress(stage, fraction),
          // Cyberpunk mode flies the same demos every other mode does and
          // stands them on the city; the landing page is what decides that,
          // so it arrives with the source rather than being read here.
          { surfaceKind: source.surfaceKind ?? null,
            onField: (field) => this._warmFor(field, field.periodic) });
        sun = scene.sun ?? null;
      } else {
        const { loadFileScene } = await import("../ingest/index.js");
        scene = await loadFileScene(
          this.device, source.file, {
            ocean: () => surface("ocean"),
            progress,
            ask: (question) => this._ask(question),
          });
      }

      this._warmFor(scene, scene.periodicDefault ?? true);
      renderer = new Renderer(this.device, this.shaders, scene,
                              { canvasFormat: this.canvasFormat });
      this._listenTo(renderer);
      // Before init(), which compiles the march the answer selects.
      renderer.reproject.on = reprojects();
      if (scene.periodicDefault === false) renderer.setPeriodic(false);
      renderer.setQualityTier(this._startingQualityTier(), null, { trying: this._autoTier });
      // Its light is made while the rest of this is: awaited below.
      if (!this._opensWithWitness(scene)) {
        lit = this._makeGlimpseLight(progress, {
          scene, renderer, wanted: () => true,
          view: { sunAzimuth: sun?.azimuth ?? this.sunAzimuth,
                  sunElevation: sun?.elevation ?? this.sunElevation, haze: this.haze,
                  crystals: scene.hasIce ? this.crystals : null } });
        lit.catch(() => {});
      }
      progress("Compiling the shader…", 0.97);
      // The city's are some thirty programs, and a graphics driver that has
      // not met them takes seconds: counted off while it lasts.
      const count = setInterval(() => {
        const [done, all] = renderer.programs;
        if (all > 1) progress(`Compiling the shaders… (${done} of ${all})`, 0.97);
      }, 250);
      try {
        await renderer.init();
      } finally {
        clearInterval(count);
      }

      // The map and the bird are overlays, not the picture. A GPU that cannot
      // hold one (or a field too wide for a 2D texture) is a reason to fly
      // without it and say so, not a reason to fail the load. Said now rather
      // than only when the menu is next opened.
      // Over a city the map IS the city: same image the shader builds from,
      // in the tile's frame, replacing the cloud map outright. See Minimap.
      const map = new Minimap(this.device, {
        albedo: scene.albedo, shape: scene.albedoShape,
        cityCells: scene.cityCells ?? null,
      });
      try {
        minimap = await map.init(this.canvasFormat, this.hudSource);
      } catch (err) {
        map.destroy();
        minimap = null;
        minimapProblem = String(err?.message || err);
      }
      // Both flyers are built up front rather than on demand. Each is a few
      // thousand triangles and one small pipeline, and building them together
      // means switching between them is instant and — more to the point —
      // that a GPU which cannot hold one says so now, at load, rather than
      // the first time someone presses B.
      const resources = { store: scene.store, bmin: scene.bmin, bmax: scene.bmax };
      const built = {};
      for (const { kind, Species, source } of FLYERS) {
        const flyer = new Species(this.device, resources);
        try {
          await flyer.init(this.canvasFormat, this[source]);
          built[kind] = flyer;
        } catch (err) {
          flyer.destroy();
          built[kind] = null;
          // One message covers both: they share a pass, so whatever stops one
          // stops the other, and two identical notes help nobody.
          flyerProblem ??= String(err?.message || err);
        }
      }
      flyers = built;
    } catch (err) {
      destroyFlyers(flyers);
      minimap?.destroy();
      renderer?.destroy();
      await scene?.release();
      throw err;
    }

    this.scene = scene;
    this.renderer = renderer;
    // Ice-detection mode does not carry across a change of field. The new
    // field's fraction has not been read — that is the point of reading it on
    // demand — so the mode starts off and the next I pays for it.
    this.iceModeOn = false;
    // Any read still in flight is for the scene it names, not for this one,
    // and toggleIceMode's guard compares against the scene rather than being
    // cleared here.
    renderer.iceMode = false;
    this._syncIceReadout();
    // A renderer is born in DEFAULT_HOLD_MODE; if the UI asked for another
    // one while there was no renderer to ask, it gets it now.
    renderer.setHoldMode(this.holdMode);
    this.minimap = minimap;
    this.flyers = flyers;
    // If the one that was up last time did not build for this field, start on
    // one that did rather than on a null nothing draws and nobody mentions.
    if (!this.flyer) this.flyerKind = this.availableFlyers[0] ?? this.flyerKind;
    this._minimapProblem = minimapProblem;
    this._flyerProblem = flyerProblem;
    if (sun) {
      this.sunAzimuth = sun.azimuth;
      this.sunElevation = sun.elevation;
    }
    this.camera = new FlightCamera(scene.bmin, scene.bmax,
                                   { periodic: renderer.periodic,
                                     start: scene.startCamera,
                                     // EVERY scene has a second periodic
                                     // frame — the surface tile: the city's
                                     // block grid, or the day ocean's wave
                                     // patch. The camera tracks its position
                                     // in it alongside the cloud one (see
                                     // FlightCamera's surfacePosition), so
                                     // neither the city nor the water jumps
                                     // when the cloud frame folds.
                                     // Folded at the surface's own period:
                                     // the tile for the city, 16 tiles
                                     // for the sea (constants.js
                                     // SURFACE_FRAME_TILES).
                                     surfaceTileExtent: scene.surfacePeriod,
                                     surfaceOffsetM:
                                       scene.city ? scene.cityOffsetM
                                                  : [0.0, 0.0],
                                     // Streets, not a cloud field: the city
                                     // is the only scene with anything
                                     // within 20 m of the camera, so it
                                     // flies slower too.
                                     // And the street is solid ground
                                     // the collider owns, not a floor.
                                     ...(scene.city
                                       ? { speed: K.CITY_DEFAULT_SPEED,
                                           floorZ: null }
                                       : {}) });
    // Over the night city the buildings are solid (collide.js), and so is
    // what stands among them — freeways, lamps, parked cars, skybridges,
    // roof ridges (cityprops.js): the same things the shader raises, stood
    // up on the CPU from the same tile. The day scenes have nothing to fly
    // into and get no collider at all.
    const cityTile = scene.city ? new CityTile(scene.cityCells) : null;
    this.collider = scene.city
      ? new CityCollider(new CityLots(cityTile, new CityProps(cityTile)),
                         scene.oceanTileExtent)
      : null;

    this.ui.setSubtitle(this.sourceLabel);

    // Everything the load has to admit to, in ONE toast. say() replaces
    // whatever is on screen rather than queueing, so four calls in a row
    // would show the fourth and quietly lose the other three — which is the
    // same silence these messages exist to break.
    const notes = [];
    // First, because it is the one that changes what you are looking at
    // rather than what is missing from it. A field whose axes were taken by
    // position renders a completely plausible cloud with x and z swapped;
    // the only defence against that is saying so. Never suppressed.
    if (scene.assumptions?.length) notes.push(scene.assumptions.join("\n"));
    if (scene.nestNote) notes.push(scene.nestNote);
    if (minimapProblem) notes.push(`Flying without the minimap: ${minimapProblem}`);
    if (flyerProblem) notes.push(`Flying without a flyer: ${flyerProblem}`);
    if (scene.skipped?.length) {
      notes.push(
        `${scene.skipped.length} group(s) in this file could not be read ` +
        `and were skipped: ${scene.skipped.join("; ")}`);
    }
    if (notes.length) this.ui.say(notes.join("\n\n"), 6 + 3 * notes.length);

    // glimpse's light is a standing resource. It is made HERE, where failing
    // is still a clean load rejection: the allocation is the memory probe
    // (WebGPU has no free-VRAM query), and a field whose light does not fit
    // fails like any other GPU-OOM instead of degrading silently.
    // Where witness opens the field, glimpse has none until it is flown.
    const witnessOpens = this._opensWithWitness(scene);
    if (!witnessOpens) await lit;

    this.tierMeasured = {};
    this._beginAutoTier();

    // witness where the mode picks it, or the page asks for it (?renderer,
    // DEFAULT_RENDERER) and the case has a lighting for it. Where it cannot,
    // glimpse flies and the reason is said, in a mode that has the choice;
    // nothing of witness is loaded unasked.
    const asked = this._asksForWitness;
    const refused = (message) => {
      console.info(`soar: ${message}`);
      if (this.ui.allows("lightingModel")) this.ui.say(message, 10);
    };
    if (asked && this.witnessUnavailable) {
      refused(`Lighting model set to Glimpse. ${this.witnessUnavailable}`);
    } else if (asked && !this.sceneLightings.length) {
      // Nothing is computed unasked.
      refused(`Lighting model set to Glimpse (${NO_LIGHTING}).`);
    }
    if (witnessOpens) {
      try {
        await this.setRenderer("witness", progress);
      } catch (err) {
        console.error(err);
        this.ui.say(`Lighting model set to Glimpse. ${err.message}`, 10);
        await this._makeGlimpseLight(progress);
      }
    }
    // The first picture is exposed as the view asks, not brought there on
    // screen. (In the light there is: the better one is made behind it.)
    if (this.autoExposure) {
      this.exposure = await this._meterNow(this.captureDimensions(), this._viewKwargs());
    }
  },

  /** Whether a field is to open with witness: the page's word (?renderer), the
   *  mode's, or the default. */
  get _asksForWitness() {
    return (wantedRenderer() ?? this.rendererPicked ?? K.DEFAULT_RENDERER) === "witness";
  },

  /** Whether `scene` does: where witness can draw it, in a lighting it has. */
  _opensWithWitness(scene) {
    return this._asksForWitness && witnessProblem(scene) === null
      && lightingsOf(scene).length > 0;
  },

  /**
   * Put a question from the loader on screen and wait for the answer.
   *
   * Nothing here is guessed. Which group holds the field, which two nest, and
   * what the condensate units are when the file does not say — a wrong guess
   * on the last one is off by a factor of a thousand and still looks like a
   * cloud.
   */
  _ask(question) {
    return new Promise((resolve, reject) => {
      this.setLoadingVisible?.(false);
      const done = (value) => {
        this.ui.close();
        this.setLoadingVisible?.(true);
        resolve(value);
      };
      const cancel = () => {
        this.ui.close();
        // `cancelled` is what the catch sites test for — a deliberate Back
        // is not a load failure and must not be reported as one (bug 11).
        // A marker property, not a message string: wording changes.
        const err = new Error("Cancelled before the field was loaded.");
        err.cancelled = true;
        reject(err);
      };
      if (question.panel === "groups") {
        this.ui.open("groups", {
          groups: question.groups, pairs: question.pairs,
          filename: question.filename,
          onPick: (group) => done({ group }),
          onPickPair: (pair) => done({ pair }),
          onCancel: cancel,
        });
      } else if (question.panel === "units") {
        this.ui.open("units", {
          variables: question.variables, filename: question.filename,
          onPick: (units) => done({ units }),
          onCancel: cancel,
        });
      } else if (question.panel === "coordUnits") {
        this.ui.open("coordUnits", {
          coords: question.coords, filename: question.filename,
          onPick: (coordUnits) => done({ coordUnits }),
          onCancel: cancel,
        });
      } else if (question.panel === "gridSpacing") {
        this.ui.open("gridSpacing", {
          axes: question.axes, filename: question.filename,
          group: question.group,
          onPick: (gridSpacing, zFirst) => done({ gridSpacing, zFirst }),
          onCancel: cancel,
        });
      } else if (question.panel === "axes") {
        // Detection could not tell the dimensions apart. The panel is
        // offered INSTEAD of the error, not after it, so a failed detection
        // is not a dead end.
        this.ui.open("axes", {
          dims: question.dims, filename: question.filename,
          reason: question.reason,
          onPick: (axes) => done({ axes }),
          onCancel: cancel,
        });
      } else if (question.panel === "variable") {
        this.ui.open("variable", {
          role: question.role, title: question.title,
          status: question.status, variables: question.variables,
          filename: question.filename, group: question.group,
          offerFile: question.offerFile,
          // null is a real answer for the ice role — "No ice" — and has to
          // reach the loader as null rather than as a cancellation.
          onPick: (variable) => done({ variable }),
          // The other first-class ice answer: it is in a second file.
          onPickFile: (chosen) => done({ file: chosen }),
          onCancel: cancel,
        });
      } else if (question.panel === "timestep") {
        this.ui.open("timestep", {
          timeDim: question.timeDim, filename: question.filename,
          group: question.group,
          onPick: (timestep) => done({ timestep }),
          onCancel: cancel,
        });
      } else {
        reject(new Error(`unknown question '${question.panel}'`));
      }
    });
  },

  /** Open a netCDF file and fly it, releasing the current one. */
  async pickFile() {
    if (!this._mayDropPicture("Open another field without it?")) return;
    this.ui.close();
    let file = null;
    try {
      if (window.showOpenFilePicker) {
        const [handle] = await window.showOpenFilePicker({
          types: [{ description: "netCDF cloud field",
                    accept: { "application/x-netcdf": [".nc", ".nc4", ".cdf"],
                              "application/x-hdf5": [".h5", ".hdf5"] } }],
        });
        file = await handle.getFile();
      } else {
        file = await new Promise((resolve) => {
          const input = document.createElement("input");
          input.type = "file";
          input.accept = ".nc,.nc4,.cdf,.h5,.hdf5";
          input.addEventListener("change",
            () => resolve(input.files?.[0] ?? null), { once: true });
          input.addEventListener("cancel", () => resolve(null), { once: true });
          input.click();
        });
      }
    } catch {
      file = null;   // the picker was dismissed
    }
    if (!file) {
      // Dismissing the picker with no field loaded happens one way: a Back
      // from the group/units question already released the field, and then
      // the re-offered picker was dismissed too. There is nothing to resume
      // into, so this is a full exit to the start page.
      if (!this.scene) { this.leave(); return; }
      this.paused ? this.ui.open("main") : this.resume();
      return;
    }

    return this.openFile(file);
  },

  /** A file dropped on the flight: opened where the menu would open one. */
  dropFile(file) {
    const free = this.scene && !this._capture && !this.tutorial?.active
      && (this.ui.panel === null || this.ui.panel === "main");
    if (!free) return;
    if (!this.ui.allows("open")) {
      this.ui.say("Research mode opens files.", 4);
      return;
    }
    if (!this._mayDropPicture("Open another field without it?")) return;
    this.endZen();
    if (this.captured) document.exitPointerLock();
    this.ui.close();
    this.openFile(file);
  },

  /** Asked before what would take a picture of minutes that is not saved. */
  _mayDropPicture(question) {
    return !this.beholdUnsaved || window.confirm(
      `The Behold picture has not been saved. ${question}`);
  },

  /** Fly `file`, releasing the current field: not for a file that is none. */
  async openFile(file) {
    if (this.scene) {
      try {
        await assertHdf5(file);
      } catch (err) {
        this.ui.say([err.message, err.advice].filter(Boolean).join(" "), 6);
        if (this.paused) this.ui.open("main");
        return;
      }
    }
    this.paused = true;
    this.setLoadingVisible?.(true);
    try {
      await this.loadField({ kind: "file", file }, this.progress);
      this.setLoadingVisible?.(false);
      this.paused = false;
      this._startLoop();
    } catch (err) {
      // Back from the group/units question returns to choosing a file — the
      // usual reason is the wrong file, and the picker is where that gets
      // fixed (bug 11). The field is already released by then, so the
      // no-file branch above handles a second dismissal.
      if (err?.cancelled) { this.setLoadingVisible?.(false); return this.pickFile(); }
      this.onFailure?.("Could not open this field.",
                       String(err?.message || err), err?.advice || "");
    }
  },

  /** Take the nest away. The light in hand is of the field with it, and draws
   *  until glimpse's of the field without is made, which draws from then on:
   *  witness's lightings, and behold's tracer, are of the field with the nest
   *  and go with it, and then its texture. Where that light cannot be made the
   *  nest stays, and why is said (_glimpseLightEvent). */
  async removeNest() {
    const { scene, renderer } = this;
    const nest = scene.detachNest();
    this.ui.open("main");                       // without its row
    if (!nest) return;
    if (renderer.witnessActive) {
      try {
        await this._showGlimpse();
      } catch (err) {
        if (this.scene === scene) this._glimpseLightEvent(err);
      }
    } else {
      await renderer.refit();
    }
    await scene.readersDone();
    if (this.scene === scene && (renderer.witnessActive || !renderer.quickFits)) {
      scene.nest = nest;
    } else {
      if (this.scene === scene) {
        renderer.setWitness(null);
        scene.computedLights = [];
        await this._dropBeholdTracer();
      }
      retireAfterSubmittedWork(this.device, nest.texture);
      if (this.scene !== scene) return;
      this.ui.say("Nested field removed.");
    }
    if (this.ui.panel === "main") this.ui.open("main");
  },

  /**
   * Give everything back: the frame loop, the listeners, the GPU.
   *
   * Idempotent and safe to call from any state, because every path out of the
   * viewer ends here — leaving by the menu, backing out of a failure, and a
   * boot that threw half-built. Ordered deliberately: the loop stops before
   * anything is destroyed, and the queue is drained before any texture is,
   * because a frame submitted a millisecond ago may still be reading the
   * volume this is about to free.
   */
  async dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this.stop = true;
    this._stopLoop();
    clearTimeout(this._confirmTimer);
    this._confirmTimer = null;
    this.cancelCapture();
    await this._capture?.ended;
    await this.releaseBehold();
    this.tutorial?.destroy();
    this.tutorial = null;
    this._listeners.abort();
    // Not covered by the abort signal: ResizeObserver has no signal option,
    // and it holds the canvas, which holds this viewer.
    this._resizeObserver?.disconnect();
    this._resizeObserver = null;
    if (this.captured) document.exitPointerLock();
    // Escape was held for this viewer's menu (input.js
    // _holdEscapeInFullscreen); give the key back to the browser.
    navigator.keyboard?.unlock?.();
    await this._framing;

    try {
      await this.device.queue.onSubmittedWorkDone();
    } catch {
      // A device already lost has no queue to drain, and that is precisely
      // the case where the destroys below matter least and must not throw.
    }
    this.renderer?.destroy();
    this.minimap?.destroy();
    destroyFlyers(this.flyers);
    this._iceProbeBuf?.destroy();
    this._iceProbeBuf = null;
    const { scene } = this;
    this.renderer = null;
    this.minimap = null;
    this.flyers = null;
    this.scene = null;
    await scene?.release();
    this._ocean?.texture?.destroy();
    this._cityTile?.texture?.destroy();
    this._ocean = null;
    this._cityTile = null;

    // Unconfigure before destroy: the swapchain holds textures on this device,
    // and leaving it configured against a destroyed device is the state
    // Firefox's own error message calls "Queue[Id] does not exist".
    this.context?.unconfigure();
    this.device.destroy();
  },

  /** To the start page. Without its query: ?demo would start the flight again. */
  async leave() {
    // Where a picture would be lost the browser asks (viewer/input.js,
    // beforeunload), and staying has to find it still there.
    // And the page goes in any case: disposing waits for the card, and one
    // that hangs would keep the visitor here.
    if (!this.beholdUnsaved) {
      await Promise.race([this.dispose(), new Promise((go) => setTimeout(go, LEAVE_WAIT_MS))]);
    }
    location.replace(location.pathname);
  },
};
