// Viewer methods (commands). What made this picture: the render metadata and
// the glimpse and behold commands that reproduce it.

"use strict";

import * as K from "../constants.js";
import { worldToRelative } from "../camera.js";
import { kindOf } from "../crystals.js";
import { dryOfHaze } from "../hazescale.js";
import { LEVEL_NUMBERS } from "../levels.js";

/** A number as a command takes it. */
const n = (v) => Number(v).toPrecision(12).replace(/\.?0+$/, "");

/** A picture's curve as both commands' flags; no exposure is theirs to meter. */
const curveFlags = ({ exposure, gamma, whitePoint, contrast }) => [
  ...(exposure === null ? [] : ["--exposure", n(exposure)]),
  "--gamma", n(gamma), "--white-point", n(whitePoint), "--contrast", n(contrast)];

/** The ice crystals as every command takes them; none for a field with none. */
const iceFlags = (crystals) => (crystals
  ? ["--ice-habit", JSON.stringify(crystals.habit), "--ice-roughness", crystals.roughness]
  : []);

export const commands = {
  /**
   * What made this picture, so the picture can be made again.
   *
   * `look` is what the capture actually marched (_captureLook, with the
   * metered exposure filled in) — the honesty trail: a named-tier capture no
   * longer marches the session's haze, LOD or exposure, so recording the live
   * values would misreport every one of them. A saved track's header is a
   * capture too: the video's look, metered at its first frame (_trackLook).
   */
  renderMetadata(size, look, { lensWater = false } = {}) {
    const preset = K.QUALITY_PRESETS[look.preset];
    const parked = K.QUALITY_PRESETS.high;   // the top hold rung's sampling
    // The cloud-folded relative position, as ever — with the city block
    // below carrying the district, the cloud frame is unambiguous on its own.
    const rel = this.camera.relativePosition();
    // The camera's OWN surface frame, not a recompute from the world
    // position: with two independently-folded frames the recompute is the
    // thing that can drift from what was rendered. Gated on the scene, not
    // on the frame — every camera carries a surface frame now (the day
    // ocean's included), and the city block only means something over a
    // city.
    const cityPos = this.scene.city && this.camera.surfacePosition
      ? [...this.camera.surfacePosition, this.camera.position[2]]
      : null;
    return {
      schema: "cloudyview.render.v1",
      source: this._sourceBlock(),
      camera: {
        position: rel,
        azimuth: this.camera.azimuth,
        elevation: this.camera.elevation,
        fov: this.camera.fov,
      },
      sun: { azimuth: this.sunAzimuth, elevation: this.sunElevation },
      // Where in the CITY this still was taken, present only over a city.
      // The camera block above is relative to the cloud box, so on its own it
      // does not pin a place: stand a different-sized field over the same
      // tile and the same relative triple is a different district. The tile
      // frame is fixed world metres, so these three numbers do pin one —
      // hand them to night_city_harness.py --city-camera.
      //
      // Additive, and the schema string stays v1: every reader keys on the
      // presence of a block, and cloudyview/track.py's HEADER_SCHEMA is
      // the only other copy of that string. Do not bump one without the
      // other.
      ...(cityPos ? {
        city: {
          position_m: cityPos,
          tile_offset_m: [...this.scene.cityOffsetM],
          tile_extent_m: this.scene.oceanTileExtent,
          // The surface offset this render carried (u.surface_offset; the
          // static offset mod the tile until a period crossing moves it).
          // With the folded camera position above, this — not
          // tile_offset_m — is what reproduces the district and the water
          // phase: hand it to --surface-origin.
          surface_offset_m: this._surfaceOffsetM(),
        },
      } : {}),
      render: {
        renderer: "soar-web",
        // The march that made the picture: "glimpse", or "witness", whose
        // lighting and settings the witness block below gives.
        march: look.tier === "witness" ? "witness" : "glimpse",
        size,
        // "custom" when the capture carried the session's hand-set look;
        // `quality` is then the preset that supplied lighting method and spp
        // (the live tier), which is also what --quality below names.
        tier: look.tier,
        quality: look.preset,
        render_scale: 1.0,
        // Parked sampling — High's, for every tier (the top hold rung's
        // rule): what the capture actually marched, not the preset's flight
        // stepping.
        step_factor: parked.stepFactor,
        light_step_factor: parked.lightStepFactor,
        light_cache: true,
        periodic: this.renderer.periodic,
        // Lens water (lens.wgsl): on for a track flown with the switch on,
        // false for a still, which is always dry.
        lens_water: Boolean(lensWater),
        accumulate_frames: K.QUALITY_PRESETS[look.preset].parkedFrames,
        tone_map_gamma: look.gamma,
        tone_map_white_point: look.whitePoint,
        contrast: look.contrast,
        // The look the CAPTURE marched, not the session's: a
        // named tier is the pure parked preset — its haze default, its
        // parked LOD, a once-metered exposure — and Custom is the session's
        // values, so `look` is right in both cases where the live fields
        // are right in neither. Everything here comes from `look`.
        haze: look.haze,
        // That haze in the unit every renderer takes: the extinction of dry
        // haze at the ground (m^-1).
        haze_dry: dryOfHaze(look.haze),
        haze_height_dependent: look.hazeHeightDependent,
        // The ice crystals, [habit, roughness]; null with no ice, and over the
        // night city and a nest, whose march knows none.
        ice: this.renderer.glimpseIsQuick ? kindOf(look.crystals) : null,
        // The scene clock the still was taken at (glimpse --time): for a
        // surface with a clock (the city's steam), and 0 over one without
        // (the sea), as u.scene_clock is.
        scene_time: this.scene.clockPeriod === null ? 0 : this.sceneTime,
        exposure: look.exposure,
        lod_strength: look.lodStrength,
        light_march_lod_degrees:
          K.APP_LIGHT_MARCH_LOD_DEGREES * look.lodStrength,
        view_step_lod_degrees:
          K.APP_VIEW_STEP_LOD_DEGREES * look.lodStrength,
      },
      ...(look.tier === "witness" ? { witness: this._witnessStillMeta(look) } : {}),
      timestamp: new Date().toISOString(),
      // glimpse, not behold: the still was rendered by the glimpse/soar
      // renderer, so this is the command that reproduces THIS image —
      // nests, wrap and image controls included. At the capture's look
      // rather than the live view's, for the same reason as the render
      // block above. A witness still has none: the witness command marches
      // at its own settings and from the source file, not the field drawn
      // here, so the witness block says what this one was made with.
      reproduction_command: look.tier === "witness" ? null
                                                    : this._stillCommand(size, look),
    };
  },

  /** The glimpse command for a still of `size` marched at `look`
   *  (_captureLook, its exposure metered). */
  _stillCommand(size, look) {
    return this.glimpseCommand({
      size,
      lodStrength: look.lodStrength,
      haze: look.haze,
      hazeHeightDependent: look.hazeHeightDependent,
      crystals: look.crystals,
      look,
      quality: look.preset,
    });
  },

  /** What made a still (renderMetadata), its picture made at `camera` since. */
  developedMetadata(meta, camera) {
    const { exposure, tone_map_gamma: gamma, tone_map_white_point: whitePoint,
            contrast } = meta.render;
    const was = curveFlags({ exposure, gamma, whitePoint, contrast }).join(" ");
    return {
      ...meta,
      render: { ...meta.render, exposure: camera.exposure, tone_map_gamma: camera.gamma,
                tone_map_white_point: camera.whitePoint, contrast: camera.contrast },
      reproduction_command: meta.reproduction_command &&
        meta.reproduction_command.replace(was, curveFlags(camera).join(" ")),
    };
  },

  /** What a witness still was made with (renderMetadata): its lighting,
   *  the floor it was made over and drawn over, and the march's settings. */
  _witnessStillMeta(look) {
    const w = this.renderer.witness;
    const light = w.light;
    return {
      rays_per_pixel: look.rays,
      step_voxels: K.WITNESS_STILL.stepVoxels,
      near_voxels: this.witnessStillSettings().nearVoxels,
      on_step_voxels: K.WITNESS_STILL.onStepVoxels,
      lod_degrees: K.WITNESS_STILL.lodDegrees,
      close_at: K.WITNESS_STILL.closeAt,
      // Voxels a texel side of the grid of the depth toward the sun, as
      // the still's rule gives this field.
      tau_divisor: K.witnessGridDivisor(K.WITNESS_STILL.grid, w.voxels),
      floor: light.floor,
      lighting: {
        sun: { azimuth: light.sunAzimuth, elevation: light.sunElevation },
        periodic: light.periodic, photons: light.photons, rounds: light.rounds,
        seed: light.seed, air: light.air, margin: light.margin,
        level_dz: light.levelDz, levels: light.levels,
        // A ready-made lighting's place in the demo's list, or null for one
        // computed in the page.
        demo_lighting: w.lightingIndex ?? null,
      },
    };
  },

  /** Group name of the nested level, for the menu and the behold command. */
  get nestName() {
    return this.scene?.nestGroup ?? null;
  },

  /**
   * Which of the loaded fields the behold command names, and the box its
   * coordinates are measured in.
   *
   * behold renders one field from one group, so a nested scene has to be
   * asked about; the outer field is the answer until it is. The box travels
   * with the group because the relative position means "this far across THIS
   * field" — quoting the outer domain's fraction at a nest a fortieth of its
   * width puts the camera kilometres from where it was framed.
   */
  beholdTarget() {
    if (this.scene?.nested && this.beholdField === "nest") {
      return {
        group: this.scene.nestGroup,
        bmin: this.scene.nestBmin,
        bmax: this.scene.nestBmax,
      };
    }
    return {
      group: this.scene?.groupPath ?? null,
      bmin: this.scene?.bmin,
      bmax: this.scene?.bmax,
    };
  },

  /** A render header's account of the field: the files and variables it was
   *  read from, an attached ice file's included, and a coarsened demo's block
   *  average, so that a render from them is over the grid that was seen. */
  _sourceBlock() {
    const s = this.scene;
    return {
      path: s.sourceName ?? null,
      ice_path: s.iceFrom?.filename ?? null,
      liquid_var: s.liquidVar ?? null,
      ice_var: s.iceFrom?.iceVar ?? s.iceVar ?? null,
      ...(s.coarsen ? { coarsen: s.coarsen } : {}),
    };
  },

  /**
   * The loader's resolved selection, as the CLI flags that reproduce it.
   *
   * Everything the loader inferred or asked — variables, axis assignment,
   * coordinate names, units, timestep, an attached ice file — written out
   * unconditionally, on the same argument as the image controls: what a
   * terminal render needs to place the field where this one did must not
   * depend on the CLI's own inference happening to agree. `--group` is NOT
   * here: behold renders the nest group when there is one, so each command
   * names its own.
   *
   * A demo scene carries none of these fields, which is right — its command
   * already names a file the browser never had — except the ice's own file
   * where the source keeps it apart, and a coarsened bake's `--coarsen`: that
   * command names the FINE source file, and the flag is how the CLI makes the
   * grid the demo shipped from it.
   */
  _selectionFlags(quote) {
    const s = this.scene;
    const flags = [];
    if (s?.coarsen) flags.push("--coarsen", String(s.coarsen));
    if (s?.liquidVar) flags.push("--liquid-water-var", quote(s.liquidVar));
    if (s?.iceFrom) {
      flags.push("--ice-file", quote(s.iceFrom.filename));
      if (s.iceFrom.iceVar) {
        flags.push("--ice-water-var", quote(s.iceFrom.iceVar));
      }
      if (s.iceFrom.group) {
        flags.push("--ice-water-group", quote(s.iceFrom.group));
      }
      if (s.iceFrom.units) {
        // The ice units the browser ASKED for, when the attached file's
        // variable declared none. --units covers only the main file's
        // variables, so without this the answer was dropped and the CLI
        // render of a split-file load failed or guessed where the browser
        // had asked.
        flags.push("--ice-units", quote(s.iceFrom.units));
      }
    } else if (s?.iceVar) {
      flags.push("--ice-water-var", quote(s.iceVar));
    } else if (s?.liquidVar) {
      // A fact, not a default: this view has no ice in it, and the flag
      // keeps it that way even for a file the CLI could infer ice from.
      flags.push("--no-ice");
    }
    // Emitted only when the file has several steps — exactly when the CLI
    // demands the flag and the loader asked the question.
    if (s?.timeDim) flags.push("--timestep", String(s.timestep ?? 0));
    if (s?.unitsAssumed) flags.push("--units", quote(s.unitsAssumed));
    // The coordinate-units answers: which length a coordinate without units
    // the loader knows is in. Same argument as --units — the CLI's own
    // reading must not be trusted to reach the same answer. Level numbers are
    // no length: their axis has a spacing below.
    const lengths = Object.entries(s?.coordUnitsAssumed ?? {})
      .filter(([, unit]) => unit !== LEVEL_NUMBERS);
    if (lengths.length) {
      flags.push("--coord-units", lengths.map(([axis, unit]) => `${axis}=${unit}`).join(","));
    }
    // The grid-spacing answer, for the axes it placed and only those: the
    // CLI refuses a spacing on an axis with meters of its own, the same rule
    // that made the browser ask for exactly these.
    const gs = s?.gridSpacingAssumed;
    if (gs) {
      for (const axis of ["x", "y", "z"]) {
        if (gs.spacing[axis] !== undefined) {
          flags.push(`--d${axis}`, String(gs.spacing[axis]));
        }
      }
      if (gs.zFirst) flags.push("--z-first", gs.zFirst);
    }
    for (const axis of ["x", "y", "z"]) {
      if (s?.dimNames?.[axis]) {
        flags.push(`--${axis}-dim`, quote(s.dimNames[axis]));
      }
      if (s?.coordNames?.[axis]) {
        flags.push(`--${axis}-coord`, quote(s.coordNames[axis]));
      }
    }
    return flags;
  },

  /**
   * The behold command for the render panel as it is set, or for a run made
   * (viewer/beholding.js), whose exposure is known: without one the command
   * meters its own, as the panel's render does.
   */
  beholdCommand({ target = this.beholdTarget(),
                  relative = worldToRelative(this.camera.position,
                                             target.bmin, target.bmax),
                  camera = this.camera,
                  sun = [this.sunAzimuth, this.sunElevation],
                  size = this.captureDimensions(), spp = this.beholdSpp,
                  haze = this.beholdAir.hazeDry,
                  humidity = this.beholdAir.relativeHumidity,
                  crystals = this.stillCrystals,
                  wind = this.beholdWind, seed = 0,
                  periodic = this.renderer.periodic,
                  look = this.panelCamera.auto
                    ? { ...this.panelCamera, exposure: null }
                    : this.panelCamera } = {}) {
    const q = (v) => (/\s/.test(String(v))
      ? JSON.stringify(String(v)) : String(v));
    // A browser never learns where the file it was handed lives, so the
    // path here is a name to be completed in the terminal, not a path.
    const source = this.scene.sourceName ?? "<your-file.nc>";
    return [
      "behold", q(source), "--spp", String(spp),
      "--size", String(size[0]), String(size[1]),
      ...(target.group ? ["--group", q(target.group)] : []),
      ...this._selectionFlags(q),
      "--camera-position", ...relative.map(n),
      "--camera-azimuth", n(camera.azimuth),
      "--camera-elevation", n(camera.elevation),
      "--fov", n(camera.fov),
      "--sun-azimuth", n(sun[0]), "--sun-elevation", n(sun[1]),
      "--haze", n(haze), "--relative-humidity", n(humidity),
      ...iceFlags(crystals),
      "--wind-speed", n(wind), "--seed", String(seed),
      ...(periodic ? ["--periodic"] : []),
      ...curveFlags(look),
    ].join(" ");
  },

  /**
   * The surface offset this view renders with (u.surface_offset, folded into
   * [0, tileExtent)): the same fold-first subtraction packUniforms makes,
   * or null when the camera has no surface frame.
   */
  _surfaceOffsetM() {
    const sp = this.camera.surfacePosition;
    if (!sp) return null;
    const t = this.camera.surfaceTileExtent;
    const fold = (v) => { const r = v % t; return r < 0 ? r + t : r; };
    return [fold(fold(this.camera.position[0]) - sp[0]),
            fold(fold(this.camera.position[1]) - sp[1])];
  },

  /**
   * `--surface-origin` for the reproduction command, or nothing: the
   * baseline is the scene's static offset folded — the value every fresh
   * CLI render uses — so the flag appears exactly when this flight's cloud
   * crossings have moved the surface frame off it.
   */
  _surfaceOriginFlags() {
    const off = this._surfaceOffsetM();
    if (!off) return [];
    const t = this.camera.surfaceTileExtent;
    const fold = (v) => { const r = v % t; return r < 0 ? r + t : r; };
    const stat = this.scene.city ? this.scene.cityOffsetM : [0.0, 0.0];
    if (off.every((v, i) => {
      const d = fold(v - fold(stat[i]));
      return Math.min(d, t - d) < 1e-6 * t;
    })) return [];
    return ["--surface-origin", n(off[0]), n(off[1])];
  },

  /**
   * Unlike behold, glimpse drives the exact WGSL this view was drawn with,
   * so its command reproduces the view completely: both nested levels, the
   * periodic wrap, and the image controls — which are display state a
   * default render would not carry. The image controls are always written
   * out rather than only when non-default, because "exactly this view" must
   * survive a change of defaults.
   *
   * The overrides are the capture's honesty trail: renderMetadata passes the
   * look the capture actually marched (a named tier's parked defaults, or
   * Custom's session values), so the command reproduces the CAPTURE — at
   * the capture's pixel size too, which is not the canvas's. With no
   * overrides the live values go out.
   */
  glimpseCommand({ size = [this.canvas.width, this.canvas.height],
                   lodStrength = this.lodStrength,
                   haze = this.haze,
                   hazeHeightDependent = this.hazeHeightDependent,
                   crystals = this.stillCrystals,
                   look = { exposure: this.exposure, gamma: this.toneMapGamma,
                            whitePoint: this.toneMapWhitePoint,
                            contrast: this.contrast },
                   quality = this.capturePresetTier(this.captureStillTier),
                 } = {}) {
    const q = (v) => (/\s/.test(String(v))
      ? JSON.stringify(String(v)) : String(v));
    const source = this.scene.sourceName ?? "<your-file.nc>";
    const rel = worldToRelative(
      this.camera.position, this.scene.bmin, this.scene.bmax);
    return [
      "glimpse", q(source),
      "--size", size[0], size[1],
      ...(this.scene.groupPath ? ["--group", q(this.scene.groupPath)] : []),
      ...(this.scene.nested && this.scene.nestGroup
          ? ["--nest-group", q(this.scene.nestGroup)] : []),
      ...this._selectionFlags(q),
      "--camera-position", n(rel[0]), n(rel[1]), n(rel[2]),
      "--camera-azimuth", n(this.camera.azimuth),
      "--camera-elevation", n(this.camera.elevation),
      "--fov", n(this.camera.fov),
      "--sun-azimuth", n(this.sunAzimuth),
      "--sun-elevation", n(this.sunElevation),
      // The scene clock the view was held at: the city's steam. A surface
      // with no clock (the sea) reads none — u.scene_clock is 0
      // there — so it writes none.
      ...(this.scene.clockPeriod === null ? [] : ["--time", n(this.sceneTime)]),
      // What the world stands on, always written: without it a cyberpunk
      // still's command rendered the day ocean. The city's tile offset picks
      // the district under the field, and the CLI has no default to agree
      // with (cyberpunk and the night-city harness park different ones), so
      // it travels with the surface.
      "--surface",
      this.scene.city ? "city" : "ocean",
      ...(this.scene.city
          ? ["--city-offset", n(this.scene.cityOffsetM[0]),
             n(this.scene.cityOffsetM[1])] : []),
      ...(this.renderer.periodic ? ["--periodic"] : []),
      // Only when period crossings moved this view off the scene's static
      // surface offset: the folded camera position above no longer says
      // which district is underneath, so the offset has to.
      ...this._surfaceOriginFlags(),
      ...curveFlags(look),
      "--haze", n(dryOfHaze(haze)),
      // Two settings of the march of the night city and of nested fields
      // (cloudyview/glimpse.py by_day), which by day glimpse refuses. Always
      // written there, like the image controls above: the quality tier moves
      // the LOD on its own, so a command without it reproduces the view only
      // by luck of which tier was in force.
      ...(this.scene.city || this.scene.nested
          ? [hazeHeightDependent
              ? "--haze-height-dependent" : "--no-haze-height-dependent",
             "--lod", n(lodStrength)]
          // And the ice crystals, which by day it draws and that march refuses.
          : iceFlags(crystals)),
      // A PRESET name, never "custom" — the CLI has no custom row; a Custom
      // capture reproduces as its preset tier with the look flags above
      // carrying the hand-set values. The preset supplies parked sampling,
      // the light cache and the parked sample count, the same recipe
      // the in-app capture marches.
      "--quality", quality,
    ].join(" ");
  },
};
