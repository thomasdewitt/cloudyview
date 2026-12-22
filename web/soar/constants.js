// Every number the look depends on, ported one-for-one from Python.
//
// Sources: cloudyview/soar/look.py (shared with glimpse),
// cloudyview/soar/uniforms.py, cloudyview/soar/surfaces.py and
// cloudyview/soar/tiers.py. A value that drifts from its Python twin silently
// changes the picture, so tests/app/test_uniform_parity.py runs this file under
// node and diffs the packed uniform block against pack_uniforms. Change one,
// change both.

"use strict";

// --- soar/look.py: the glimpse realism package --------------------------

export const SUN_COLOR = [20.2, 21.0, 22.4];
export const LEGACY_AMBIENT = [0.18, 0.225, 0.33];
export const LEGACY_HORIZON = [0.10, 0.18, 0.38];
export const LEGACY_BLOOM = [0.8, 0.6, 0.3];
export const LEGACY_DISC = [50.0, 45.0, 35.0];

export const SPECTRAL_LIGHTING_STRENGTH = 1.0;
export const ATMOSPHERE_REFERENCE_SUN_ELEVATION_DEG = 55.0;
export const ATMOSPHERE_MAX_AIRMASS = 20.0;
export const ATMOSPHERE_RAYLEIGH_OD_550 = 0.10;
export const ATMOSPHERE_AEROSOL_OD_550 = 0.12;
export const ATMOSPHERE_AEROSOL_ANGSTROM = 1.3;
export const ATMOSPHERE_RGB_WAVELENGTHS_NM = [680.0, 550.0, 460.0];
export const SUNSET_HORIZON_RADIANCE = [0.42, 0.20, 0.055];

export const LIGHT_TRANSFER_SPLIT_STRENGTH = 1.0;
export const LIGHT_TRANSFER_FULL_ELEVATION_DEG = 45.0;
export const LIGHT_TRANSFER_CUTOFF_ELEVATION_DEG = 55.0;

export const AERIAL_PERSPECTIVE_STRENGTH = 1.0;
export const AERIAL_BETA_PER_KM = 0.035;
export const AERIAL_SCALE_HEIGHT_M = 1500.0;
// Whether the aerial haze thins with height at all. Off by default: at a
// 1.5 km scale height an upward ray leaves the haze without ever reaching the
// cutoff optical depth, so nothing bounds its march but the range ceiling.
// Uniform haze is unphysical and caps every ray at one distance — the
// cheapest range lever there is. Mirrors soar/uniforms.py ViewState.
export const DEFAULT_HAZE_HEIGHT_DEPENDENT = false;

export const OCEAN_HAZE_EXTINCTION_PER_KM = 0.012;

// One knob for the whole aerosol story — aerial extinction, the horizon
// wedge, the circumsolar lobe, the haze over the sea. Separate sliders would
// let a viewer build a sky no photograph contains. Every haze-dependent term
// is anchored here: at 0.35 each returns its tuned constant exactly, so the
// default look is unchanged. See look.py for the physics of the ramp, and
// spectral.js for the two functions that consume these.
export const HAZE_ANCHOR = 0.35;
export const DEFAULT_HAZE = 1.0;
export const HAZE_MAX = 2.5;
export const AERIAL_BETA_FLOOR_PER_KM = 0.015;
// The clear end of the haze slider, in the distance a viewer reads rather
// than in the aerosol coordinate: 200 km of e-folding, which is past haze 0
// and so past a Rayleigh-limited sky. HAZE_MIN is derived from it in
// spectral.js. The curve is EXTENDED, not rescaled — see look.py.
export const HAZE_MAX_E_FOLDING_KM = 200.0;

// Haze is also the cheapest performance lever there is, which is why the
// lower tiers ask for more of it. In a periodic domain the view march ends
// where the clear-air transmittance runs out (periodic_march_cap in the
// shader), so thicker air is literally a shorter ray: at haze 1 the
// sea-level e-folding length is 9.0 km, at haze 2 it is 3.5 km, and the cap
// moves in proportion. A tier that cannot afford the distance buys the
// atmosphere that hides it.
//
// The cost of this: tiers do not converge to the same picture. Convergence
// across tiers is the Still mode's guarantee (see DEFAULT_HOLD_MODE) rather
// than the app's, and two machines that auto-pick different tiers will show
// different weather; that trade is deliberate. A hand-set haze is never
// overridden in FLIGHT — no tier change moves it. A capture at a named tier
// is the pure preset and takes this table's value regardless; a hand-set
// haze rides into a capture only through the capture panels' "Custom" tier.
// Values are the aerosol coordinate whose sea-level e-folding length is the
// named distance (hazeFromEFoldingKm in spectral.js — not imported here,
// that would be circular). The values were set by hand in the panel; max
// mirrors high because whatever else max buys, it must never be hazier.
// Per tier: QUALITY_PRESETS[tier].haze.

// --- scene defaults -----------------------------------------------------

export const DEFAULT_SUN_AZIMUTH = 20.0;
export const DEFAULT_SUN_ELEVATION = 55.0;

// The lowest sun flight will OPEN at, in degrees above the horizon -- a
// zenith of 60. It is a performance floor, not a look: a sun a few degrees
// up makes every ray march the long way through the haze, and a demo lit
// that way opens slow enough to feel broken on modest hardware.
//
// It clamps only the STARTING sun, and only upward. A demo's own `sun` is
// still the light its still was made under and still what the card shows;
// this raises the hour for the first frame, and the sun stays a control the
// flyer can drag straight back down. Azimuth is untouched -- elevation is
// the only thing that costs.
//
// It binds on the sunset demos (STEAM stratified cirrus and the coarse marine
// congestus are at 4.5 degrees); DYCOMS, at 30.5, is just clear of it.
export const MIN_START_SUN_ELEVATION = 30.0;
export const DEFAULT_EXPOSURE = 4.0;
export const DEFAULT_AMBIENT_STRENGTH = 0.15;
// Twin of soar/uniforms.py DEFAULT_OCEAN_REFLECTANCE; behold's sea uses the
// same values.
export const DEFAULT_OCEAN_REFLECTANCE = [0.0020, 0.0045, 0.0126];

// The night city's five spectral rows. Fixed values, not the daytime
// air-mass pipeline: the "sun" is a moon and the sky is dark — there is no
// elevation-dependent spectrum to compute. Twins of soar/uniforms.py's
// NIGHT_MOON_CLOUD_COLOR..NIGHT_MOON_DISC; the uniform parity test pins the
// two lists to each other.
export const NIGHT_MOON_CLOUD_COLOR = [0.34, 0.42, 0.60];
export const NIGHT_AMBIENT_TINT = [0.020, 0.026, 0.044];
export const NIGHT_SKY_HORIZON = [0.012, 0.014, 0.022];
export const NIGHT_MOON_BLOOM = [0.20, 0.22, 0.26];
export const NIGHT_MOON_DISC = [4.0, 4.2, 4.6];

// Where cyberpunk mode stands the city under the field it is flying, and the
// moon it flies under. Both are the mode's, not the demo's: the mode borrows
// two demos whose meta carries a DAYTIME sun chosen for a cloud field, and a
// scene whose light is a moon cannot inherit it.
//
// The offset lands the tile's megatower district — its wildest cascade
// excursion, and the part of the city worth arriving over — near the middle of
// the domain. Whole blocks (90 m), so the street grid meets
// the domain edge where a street would be anyway.
export const CITY_TILE_OFFSET_M = [8100.0, -44190.0];

// The meta.json schema each surface tile must carry — the byte layout the
// shader decodes it with. A tile of another schema is refused rather than
// read: the city's v1 tile has no lot and street words, and decoded as v2 it
// would raise a different, wrong city without a single error. The schema also
// versions the tile's bin URLs (scene.js loadOceanTile), so a bump reaches
// every visitor past any cache. Pinned against the tiles and against
// soar/surfaces.py SURFACE_TILE_SCHEMAS by tests/city/test_city_lots.py.
export const SURFACE_TILE_SCHEMAS = {
  ocean: "cloudyview.web.ocean.v2",
  city: "cloudyview.web.city.v2",
};
// How many tiles each surface's frame folds at (the tile's surfacePeriod).
// The city folds at its tile: its frame IS the district.
// The sea folds at 16 tiles (1638.4 m): its static tile repeats every
// 102.4 m, so the fold is invisible, and a long frame is what a recorded
// track can carry between two samples — the resamplers unwrap sx/sy at half
// the period, 819 m here rather than 51 m at one tile, where a flight at
// 1500 m/s recorded at 20 fps (75 m a sample) would slide the sea. It is
// also the period tracks recorded over a moving sea carry, so they replay as
// recorded. Pinned against soar/surfaces.py SURFACE_FRAME_TILES by
// tests/app/test_surface_tile_loader.py.
export const SURFACE_FRAME_TILES = { ocean: 16, city: 1 };
// From the same still the start camera and the landing backdrop come from:
// the moon the view was composed under is part of the view.
export const CITY_MOON = { azimuth: 335.0, elevation: 13.5 };

// Where a cyberpunk flight opens: at roof height over a low-rise block on a
// lit intersection, the downtown towers across the skyline behind it and the
// moon low among them. These six numbers are the metadata of a still captured
// there (max tier), and the landing page's cyberpunk backdrop is
// the same view rendered offline by tools/prebake_demos.py (CYBERPUNK).
// It is also where the first-flight tutorial puts a cyberpunk visitor
// (viewer.tutorialSpawn), which wants a LOW start so that turning the mouse
// swings the world past: 27 m, among the roofs, is that already.
//
// The mode's, not the demo's: a borrowed demo carries the camera ITS landing
// still was taken from, which is a daylight aerial over cloud tops, and
// arriving 4 km up in the dark is arriving nowhere. Pinned in the CITY frame
// (x/y metres in the tile, z world metres — the capture metadata's own city
// block), not in domain-relative coordinates: relative x/y measure across
// the CLOUD box, so the same triple lands in a different district under
// every differently-sized field — and worse, wrapping it into [-1, 1] moves
// the camera by a cloud period, which leaves the clouds identical and
// shifts the CITY by a fifth of a tile, a domain-width off the backdrop's
// street. scene.js converts this
// to the loaded field's relative frame at build time.
export const CITY_START_CAMERA = {
  positionCityM: [24240.74, 68827.51, 26.88],
  azimuth: 315.60,
  elevation: -5.08,
  fov: 100.0,
};

// Flight speed a cyberpunk session opens at, m/s. The
// day default is 1500 m/s, which is a speed for crossing a 50 km cloud field
// and is a blur between two buildings 20 m apart. The wheel still reaches
// anything SPEED_LIMITS allows; this is only where the session starts, and
// where R returns it to.
export const CITY_DEFAULT_SPEED = 20.0;

export const PERIODIC_AIR_TAU_CUTOFF = 3.912023005428146;  // -ln(0.02)
export const PERIODIC_MAX_RANGE_M = 4.0e5;
export const STEP_VOXEL_FACTOR = 2.0;

// The library defaults are 0.0 (exact legacy marching); the app opts in, and
// the browser ships the app's values. The coarser light march is most of what
// makes distance read as haze rather than as a hard dark wall.
export const APP_LIGHT_MARCH_LOD_DEGREES = 1.4;
export const APP_VIEW_STEP_LOD_DEGREES = 0.6;

// Tone-map gamma. 1.4 is glimpse's reference.
// The default is 1.66 — the gamma the look constants were tuned against a
// real photo at; the look and the encode are a matched pair.
export const TONE_MAP_GAMMA_WITNESS = 1.4;
export const DEFAULT_TONE_MAP_GAMMA = 1.66;
export const TONE_MAP_GAMMA_LIMITS = [1.0, 4.0];

// The extended-Reinhard white point: the exposed radiance that maps to 1.0,
// and so what decides whether a sunlit face is white or a bright grey it
// cannot escape: the second knob worth reaching for after gamma. Default
// 15.0 — the tuned value. Below 4 the picture clips; above 40 the shoulder
// is so close to linear that the slider stops doing anything.
export const DEFAULT_TONE_MAP_WHITE_POINT = 15.0;
export const TONE_MAP_WHITE_POINT_LIMITS = [4.0, 40.0];

// Display-space contrast about mid-grey, after the gamma encode. 1.0 is
// exactly the identity — see tonemap.wgsl's tone_map for why that is written
// as a multiply-add. Past 1.6 the sky posterizes and the shadows block up;
// below 0.5 the picture is fog.
export const DEFAULT_CONTRAST = 1.0;
export const CONTRAST_LIMITS = [0.5, 1.6];

// --- auto exposure --------------------------------------------------------
//
// The camera-side half of the forward-scattering lighting. The
// diffraction spike puts thin cloud near the sun orders of magnitude above a
// diffusely-lit base in linear radiance — which is physically right, and
// useless under a fixed exposure, because the tone map clamps the veils to
// white and shows the base at the same grey it always had. What a video
// camera does with that scene is stop down for the highlights, and THAT is
// what makes a toward-sun base read dark. So: meter the linear frame, place
// a high percentile of its luminance just under the tone map's white point,
// and glide the exposure there.
//
// This is HIGHLIGHT PROTECTION, not a full AE loop, and the difference was
// measured before it was chosen: a mid-tone meter (key / log-average) drives
// the dark-base views — the ones the transition retune just darkened on
// purpose — up 3-4x, because to an average meter an intentionally dark scene
// and an underexposure are the same thing. So the tuned DEFAULT_EXPOSURE is
// a CEILING the controller never exceeds; the meter can only stop DOWN from
// it, and only when the highlight statistic would clip. On the judge set
// that leaves every no-sun-in-frame view at exactly the shipped look and
// stops the toward-sun / low-sun frames to ~1, which is where the dark
// bottoms come from.
// Auto is a per-tier default: on everywhere the meter
// is affordable — which measurement says is everywhere but Minimal, where
// the frame budget is so tight that even the glide's accumulation restarts
// hurt. The meter itself is ~0.1-0.5% of a frame's rays. A hand-touched
// toggle survives tier changes, like haze.
// Per tier: QUALITY_PRESETS[tier].autoExposure.
// Metered on a tiny linear render (TONE_MAP compiled out) of the live view:
// about 2304 rays per meter (64x36 at 16:9), beneath measurement next to a
// frame's march. The grid takes the window's shape (uniforms.js meterSize):
// a fixed 64x36 would have square pixels only at 16:9, and in a portrait
// window each meter pixel would be ~3x taller than wide.
export const AUTO_EXPOSURE_METER_RAYS = 64 * 36;
// Every frame: a 200 ms interval steps visibly. The real
// cadence is set by the readback round-trip — one meter is in flight at a
// time — and the glide's time constant is computed from measured elapsed
// time, so the feel is frame-rate independent.
export const AUTO_EXPOSURE_INTERVAL_MS = 0;
// The highlight statistic: the MEAN of the pixels above this rank. The mean
// (not the percentile itself) is what keeps the sun's aureole and a bright
// veil from hiding inside the top bin — measured, p95 alone reads the
// toward-sun frame at 3.3 where its top-1% mean is 15.7.
export const AUTO_EXPOSURE_PERCENTILE = 0.99;
// Where the highlight statistic would be placed, as exposed radiance
// relative to the white point, at full response.
export const AUTO_EXPOSURE_HIGHLIGHT_FRACTION = 0.90;
// Response strength: the fraction of the log-distance below the ceiling the
// controller actually applies. Full protection (1.0) puts the toward-sun
// STEAM frame 8x down, which reads as too dark — a real
// camera lets the region around the sun clip rather than crush the scene.
// At 0.5 that frame stops ~3.5x down and a mild highlight barely moves.
export const AUTO_EXPOSURE_RESPONSE = 0.5;
// Floor and ceiling of the AUTO range. The ceiling is DEFAULT_EXPOSURE by
// design (see above). The manual slider spans EXPOSURE_LIMITS instead.
export const AUTO_EXPOSURE_LIMITS = [1.0, 4.0];
// The hand slider's range: wider than auto's, because manual means manual.
export const EXPOSURE_LIMITS = [0.5, 16.0];
// Glide, deadband, hysteresis: the loop adapts over ~half a second, stops
// once within the stop band so a parked view's accumulation can converge
// (every exposure step restarts it — exposure is in the scene key), and
// wakes again only past the start band.
export const AUTO_EXPOSURE_TIME_CONSTANT_S = 0.5;
export const AUTO_EXPOSURE_DEADBAND_STOP_LOG2 = 0.05;
export const AUTO_EXPOSURE_DEADBAND_START_LOG2 = 0.25;

export const DEFAULT_MOTION_BLEND_ALPHA = 0.58;
export const DEFAULT_MOTION_BLEND_REFERENCE_FPS = 60.0;

// --- motion smoothing, which the slider states the right way up -----------
//
// The accumulator blends each new march into the picture with weight alpha,
// so alpha is the INVERSE of smoothing: 0.9 keeps almost nothing of the last
// frame, 0.15 keeps most of it. The slider shows smoothing itself, on [0, 1],
// so that turning it up smooths more, and this is where the two meet.
//
// The floor is per tier because smoothing is worth more the slower the
// machine: it is the one setting that makes a low frame rate read as motion
// blur rather than as stutter, and it costs nothing at all. Minimal reaches
// twice the blend depth High can (alpha 0.15 against 0.30 — depth goes as
// 1/alpha, so ~6.7 frames against ~3.3).
export const MOTION_ALPHA_AT_ZERO_SMOOTHING = 0.90;
// The floor per tier: QUALITY_PRESETS[tier].motionAlphaFloor.
// Values set by hand in the panel. Medium smooths LESS
// than high on purpose: medium flies at a lower render scale, and smoothing
// stacked on upscale blur reads as smear.
// Max is the one tier that does not need smoothing to hide sampling noise:
// it has already paid for eight samples by the time the frame is shown.
// The default per tier: QUALITY_PRESETS[tier].motionSmoothing.

export function motionAlphaForSmoothing(smoothing, tier) {
  const floor = QUALITY_PRESETS[tier]?.motionAlphaFloor;
  if (floor === undefined) throw new Error(`unknown quality tier '${tier}'.`);
  const s = Math.max(0, Math.min(1, Number(smoothing)));
  return MOTION_ALPHA_AT_ZERO_SMOOTHING
    - s * (MOTION_ALPHA_AT_ZERO_SMOOTHING - floor);
}

/** The inverse, for a tier change that must not move the slider's meaning. */
export function motionSmoothingForAlpha(alpha, tier) {
  const floor = QUALITY_PRESETS[tier]?.motionAlphaFloor;
  if (floor === undefined) throw new Error(`unknown quality tier '${tier}'.`);
  const span = MOTION_ALPHA_AT_ZERO_SMOOTHING - floor;
  return Math.max(0, Math.min(
    1, (MOTION_ALPHA_AT_ZERO_SMOOTHING - Number(alpha)) / span));
}

// --- level of detail ------------------------------------------------------
//
// APP_LIGHT_MARCH_LOD_DEGREES and APP_VIEW_STEP_LOD_DEGREES are angular: a
// step is allowed to subtend this much of the view, so it grows with distance
// and the far field costs a fraction of the near one. This multiplies both,
// and it is the second-cheapest tier lever after haze — coarser far-field
// stepping is most of what makes distance read as haze rather than as a wall
// (the note above APP_LIGHT_MARCH_LOD_DEGREES), so it degrades along the
// grain of the look instead of against it. Past ~2.5 the far field starts to
// band on high-contrast tops, which is why the slider stops where it does.
// High and max fly at 0.5 — half the angular step, so the far field is
// marched twice as finely as the tuned constants alone would ask for.
// The two tiers are equal here on purpose: whatever
// else max buys, it must never march more coarsely than high.
// The lower tiers' values were set by hand in the panel. Minimal's
// default sits ON the slider ceiling: coarser is off the table there,
// finer is the only direction that changes anything.
// Per tier: QUALITY_PRESETS[tier].lodStrength.

// The night city's own tier defaults. A separate table rather than a shift of
// the one above, because the two scenes want different things from the same
// knob and the daytime numbers are tuned: over clouds this angle only sets
// the far-field march, and below ~0.5 there is nothing left for it to buy
// (the note above). Under CITY it also drives the window octave ladder — the
// slider dissolves windows into blocks by the same degrees-not-meters law —
// so the city keeps resolving detail far below where the cloud march stops
// (night-city e3a593b, "one LOD law for clouds and city").
//
// The whole table is the city's, day values included, because none of the day
// numbers survived contact with the scene: the tier that reads as "fine" over
// clouds reads as a smear of blocks in a street. Max and high are both 0.01 —
// the slider floor, which under the packer's quarter-pixel clamp MEANS "march
// at a quarter of the pixel angle" rather than any particular small number,
// so it is resolution-independent rather than an extreme constant (e99cf3e,
// 471b5bf). High joins max there because high is the
// tier the auto ladder actually settles on — QUALITY_TIERS_CHEAPEST_FIRST
// tops out at it — so a city that only looks right at max looks right for
// nobody. The rest step by a factor of ~3 down to minimal at 0.5, which is
// the DAY default: the city's coarsest is the cloud scene's normal.
//
// These are the FLIGHT numbers only. A parked city view and a city capture march at
// CITY_PARKED_LOD_STRENGTH below — nobody is holding a framerate there, and
// the whole point of parking in a street is that the windows resolve.
// Per tier: QUALITY_PRESETS[tier].cityLodStrength.

// What a PARKED or captured city view marches at, whatever tier flew it
// there: the table's high/max entry — the slider floor, which under the
// packer's quarter-pixel clamp means "march at a quarter of the pixel angle"
// rather than any particular small number, so it is resolution-independent.
// City only, and only when the LOD slider is not hand-set and the hold mode
// is not "live": over clouds the day tiers' own defaults already are the
// parked numbers, but the city's lower tiers trade windows for frame rate,
// and a parked view has no frame to protect. A hand-set slider is the
// user's, moving or parked.
export const CITY_PARKED_LOD_STRENGTH = 0.01;

// The night city's roof clutter by quality tier, more where the tier can
// afford it: a factor on rooftopworks' clutter families' slot
// probabilities (tanks, condensers, vents, pipe runs, packaged units; never
// the stair or the skylights), u.roof_density. 1 is the density the roofs were
// tuned at. Twin of cloudyview/soar/tiers.py's city_roof_density
// (tests/app/test_uniform_parity.py pins them).
// Per tier: QUALITY_PRESETS[tier].cityRoofDensity.
// The densities the shader's far mean is measured over
// (cc_rooftopworks_mech_rho's nodes): a density outside them would draw a
// near roof the far mean does not stand for, so the packers refuse it.
export const CITY_ROOF_DENSITY_RANGE = [0.5, 1.4];

/** The LOD strength `tier` flies this scene with. */
export function tierLodStrength(tier, city) {
  const preset = QUALITY_PRESETS[tier];
  return city ? preset.cityLodStrength : preset.lodStrength;
}

// The floor is below the default rather than equal to it: a slider whose
// default sits on its own end stop cannot be used to ask for anything finer,
// and finer is only ever slower — never wrong. The floor of 0.01 is for the
// night city: the bottom of the slider is the packer's quarter-pixel
// clamp at any fov and resolution, so it is a reachable "as fine as the
// image can show" rather than a number. The day tiers do not move onto it —
// only the city's max asks for it — but the slider is one control and a
// research pilot over clouds may still drag it down.
export const LOD_STRENGTH_LIMITS = [0.01, 3.0];

// glimpse's default and the uniform block's own default. Captures do not
// read it: a capture at tier T takes T's own parked look —
// T's lodStrength over clouds, CITY_PARKED_LOD_STRENGTH over
// the city — so what a still marches is what a parked T view marches.
//
// Mirrors soar/uniforms.py DEFAULT_LOD_STRENGTH, and
// tests/app/test_uniform_parity.py compares the two hosts' defaults directly,
// which is why this is one named constant rather than a 0.5 written into
// three call sites.
export const DEFAULT_LOD_STRENGTH = 0.5;
export const DEFAULT_MOTION_JITTER_SCALE = 0.65;
export const DEFAULT_MOTION_RESET_ANGLE_DEGREES = 8.0;
export const DEFAULT_MOTION_RESET_TRANSLATION_FRACTION = 0.05;

// --- reprojected history (reproject.js) ------------------------------------
//
// While the camera moves, the picture is a history image that follows the
// rays from frame to frame, in place of a blend at fixed screen positions.
// Per tier: QUALITY_PRESETS[tier].historyScale, the history's size as a
// fraction of the output's, and cityHistoryScale, the same over the night
// city. It is never below the march's own scale. The city's is the whole
// output at every tier but Minimal: its picture is fine, hard-edged and
// nearly still, which is what a history resolves best, and its frame costs
// so much more than the resolve pass that the pass's size is not what a tier
// saves on. Minimal's is half: there the pass is a visible share of a frame
// that has little to spare.
//
// Minimal's day history is three times its march, where Low's is twice. At
// twice (0.25) a moving view is softer than the view it settles into when
// the camera stops, which is averaged at a quarter scale; at three times
// the two are as sharp as each other, for a resolve pass that is 0.5 ms of
// a 10 ms frame on an M1 (thomas-context, cloudyview-perf-pass-2026-11-27).
export const REPROJECT_DEFAULT = true;
// The longest a history pixel is believed, in seconds, whatever is in it.
// Most pixels of a moving view are held to less by their own depth spread
// (REPROJECT_DRIFT_BUDGET_PX). The motion-smoothing slider sets it: its
// [0, 1] is [0, REPROJECT_LIFETIME_MAX_S] seconds, so a tier's default
// smoothing would also be its default lifetime, but the lifetime is not a
// thing a tier should set: it costs nothing, and what limits it is the
// geometry, not the machine. So every tier's default is REPROJECT_LIFETIME_S,
// and the slider moves it only once it is moved by hand.
export const REPROJECT_LIFETIME_S = 0.5;
export const REPROJECT_LIFETIME_MAX_S = 1.0;
// How far, in history pixels, one motion per pixel may misplace the
// contributions it does not fit before the history is let go. At 1 a frame in
// flight was further from the picture it stands for than at a quarter, at
// every tier, over cloud and over the sea: soft, and behind (what the sea
// shows changes with the angle it is seen at). High, rms in 8-bit levels at 1
// and at 0.25: congestus 2.95 and 1.70 over the sea, 1.05 and 0.73 ahead,
// DYCOMS 3.05 and 1.89, stratified 5.26 and 4.04
// (benchmarking/2026-12-21-overnight/sea-and-tiers.md).
export const REPROJECT_DRIFT_BUDGET_PX = 0.25;
// The width (history pixels, one sigma) of the kernel a march sample is
// spread over where its ray landed.
export const REPROJECT_SPLAT_SIGMA = 0.5;
// History is clamped to the mean of this frame's 3x3 march samples around
// the pixel, plus or minus this many of their standard deviations.
export const REPROJECT_CLAMP_GAMMA = 1.5;
// The least weight, in samples, of this frame's soft estimate of a pixel
// (the fill; reproject.js adds to it where the history is short-lived).
export const REPROJECT_FILL_WEIGHT = 0.02;
// Whether the history's colour is read through a Catmull-Rom kernel
// (sixteen texture loads a history pixel) or bilinearly (four, and softer).
export const REPROJECT_SHARP_HISTORY = true;
// A change of the scene under a still camera (the exposure gliding, a haze
// slider) keeps the history's place and not its content: the history then
// lives this many frames.
export const REPROJECT_GLIDE_FRAMES = 2.0;
// When a view parks, or its sampling changes rung, what the history already
// holds is carried in at no more than this many samples' weight: about what
// half a second of flight at 30 frames a second is worth, so a flight's
// picture counts for what it is and a long-held rung's does not outweigh the
// next one's. At 2 the first parked sample was a third of the picture, and
// the sea's grain came in with it the moment the camera stopped
// (benchmarking/2026-12-21-overnight/sea-and-tiers.md).
export const REPROJECT_PARK_CARRY = 16.0;
// A held view is the in-place average of its own samples, as a capture is.
// Its first samples are a noisy picture, so for this many of them the view
// is shown as a mix with the history it stopped on (or climbed a hold rung
// from), the average's share growing by one part in this many a sample. At 8
// the hand-over was done while the average was still the noisier of the two.
export const REPROJECT_BRIDGE_FRAMES = 16;
// With a history to average over, a moving frame takes the whole of the
// sub-pixel and march-phase jitter (DEFAULT_MOTION_JITTER_SCALE holds it
// back for the unreprojected blend, which shows each frame's noise).
export const REPROJECT_JITTER_SCALE = 1.0;

// Rows of four floats in the uniform block; shader/uniforms.wgsl declares
// what each holds.
export const UNIFORM_ROWS = 22;
// DERIVED, never written out: as two independent literals, a row added to
// one and not the other makes the packer and the buffer disagree, and every
// draw fails validation with a black screen.
export const UNIFORM_NBYTES = UNIFORM_ROWS * 16;

// --- the light cache --------------------------------------------------------
//
// Linear reduction of the cache grid against the volume grid. 2 costs an
// eighth of the texels (and an eighth of full-res bake time and memory) and
// is the resolution the A/B stills are judged at first; 1 is one texel per
// voxel and on a gigaLES field is ~0.5 GB of f16, which is why it is not
// the default.
export const LIGHT_CACHE_DIVISOR = 2;
// Field-x planes baked per frame while a bake is pending. Each plane is
// (nz/d x ny/d) full sun marches; at divisor 2 on a 1024^2 x 206 field a
// plane is ~26k marches, a few ms of GPU on weak hardware — so a bake rides
// along at a handful of ms a frame and a 512-plane cache lands in a couple
// of seconds without ever risking a watchdog-length pass.
export const LIGHT_CACHE_BAKE_SLICES_PER_FRAME = 8;
// The cache made again under witness, on the way back to glimpse, goes on
// between witness's frames (lightcache.js shareLightBake), for this many times
// as long as a frame takes. Measured at 1, 2 and 4 (2026-12-20,
// benchmarking/2026-12-17-browser-lighting) on Utah on an integrated Radeon
// 610M, witness at 50 ms a frame and the work itself 15 s: the change takes
// 35.5 s at 12 frames a second, 23.7 s at 7.7, and 19.3 s at 4.6. One flight
// each, in a headless page whose animation frames wait for the card, in a
// Chrome up for hours (Utah's times there depend on that: the record's "Which
// Chrome"); frames counted, pictures not looked at. 2 was picked from those,
// and is Thomas's to change.
export const LIGHT_CACHE_SHARE = 2;

// --- quality ------------------------------------------------------------

// A tier is four numbers, and only the first three vary.
//
// `renderScale` is the FLIGHT scale — what the march runs at while the camera
// is moving. What a held view converges to is the hold ladder below.
//
// `stepFactor` is the view march's step, in voxels. `lightStepFactor` is the
// light march's, and it is a separate axis because the two degrade very
// differently. Measured on a 5080 against the TWPICE view at 640x360, taking
// High as the reference picture:
//
//     light step 2x coarser   1.32x faster   RMSE 0.0011
//     light step 4x coarser   1.51x faster   RMSE 0.0018
//     light step 8x coarser   1.86x faster   RMSE 0.022
//
// The light march is about a third of the frame, and coarsening it costs
// almost nothing visually until 8x. Capping the light march's step count
// would buy a similar amount but TRUNCATES the integration rather than
// coarsening it, so at a low sun the ray runs out of steps before it leaves
// the cloud and the tier brightens in a way that depends on the viewing
// direction. A coarse step integrates the whole path; a low cap integrates
// part of it and stops. So the cap is a safety ceiling (the shader's
// MAX_LIGHT_STEPS) for every tier, and the light march is made cheap by its
// step instead.
//
// The step is a uniform, so it costs no compile. The shader is specialized
// on the lighting method alone (see specializeShader), and every tier but
// Max shares one module: switching among them — which the startup probe does
// several times in its first half second, and the quality panel does on a
// click — compiles nothing, so there is no stall to hide.
//
// The lower tiers therefore do not look like High, on purpose. They are
// allowed to: their job is to be much faster while the camera moves, and the
// hold ladder converges every tier to High's own sampling the moment you stop,
// so the picture you actually study is tier-independent.
// One record per tier: everything that differs between tiers is here, and
// each field is explained in the section of this file it belongs to.
//
//   flight           renderScale, stepFactor, lightStepFactor (above),
//                    sppPerFrame, lightCache (below)
//   held             holdRungs, holdRenderScale, parkedFrames (the hold
//                    ladder and the capture sections)
//   look defaults    haze, lodStrength, autoExposure, motionSmoothing,
//                    motionAlphaFloor (their own sections)
//   the night city   cityLodStrength, cityRoofDensity
//
// `sppPerFrame` is how many jittered marches go into ONE presented frame.
// Every tier but Max takes a single one and leans on accumulation across
// frames instead; Max pays for the noise up front so that a frame is clean
// while it is still moving. See drawFrame for why that is eight separate
// submissions rather than one eight-times-longer pass.
//
// `lightCache` is the tier's lighting method: every tier but Max reads the
// sun's optical depth from the baked light cache instead of marching to
// the sun at each sample. The selected tier governs it outright: the hold
// ladder sharpens a parked view's sampling toward High's step factors, but
// never switches the method, so Max's march stays live when parked. A
// capture at the tier chosen on its own panel marches what a parked view
// at that tier converges to: the tier's lighting method, sample count and
// look defaults, with the top hold rung's sampling (High's step factors),
// never the flight stepping below. See Renderer.beginOffline.
//
// `cityRenderScale` is the flight render scale over the night city, where
// the reprojected history is on (without it the city flies at renderScale).
// The city's frame is its three surface passes, whose cost goes with the
// pixels marched, and its history is the whole output at every tier, so it
// can march far fewer pixels than the day scene for the same picture.
// Measured (tools/flight_quality --demo cyberpunk, RMS error in flight
// against the converged picture, cruise / strafe / pan, and ms a frame on an
// RTX 5080 at 1920x1080):
//   High    as before (1.0, no history)  9.1 / 10.5 / 13.8   19.6 ms
//           0.7 with the history         8.8 /  8.1 /  7.4   11.5 ms
//   Medium  as before (0.7)             10.7 / 12.0 / 14.7   10.9 ms
//           0.5 with the history         9.8 /  9.2 /  8.4    6.6 ms
// and at 2560x1440:
//   Low     as before (0.3)             16.7 / 17.6 / 19.4    5.0 ms
//           0.2 with the history        15.1 / 14.8 / 13.0    3.4 ms
// A parked view still climbs to the tier's hold scale.
//
// `aheadMarch` is whether the tier runs the forward pre-march (the optical
// depth still ahead on each sightline; clouds.wgsl premarch_tau_ahead). It
// is part of the lighting method, so it holds parked and in captures too.
// Low and Minimal leave it out: measured (tools/soar_menu.py), it was 27-31%
// of their march-pass time and moved their converged picture by 0.15-0.26 of
// 255 RMS, under their own sampling grain.
//
// `fineGradient` is whether the shading normal blends in the one-voxel
// stencil (volume.wgsl sigma_gradient), also part of the lighting method.
// Minimal leaves it out: 15.7% of its march-pass time for a change of 0.54
// of 255 RMS, at its own sampling grain (0.63). At Low the same change is
// 1.8 times the grain in the median view, a call for the eye; from Medium up
// it shows.
//
// `haze` is the aerosol coordinate; the comment gives its sea-level
// e-folding length.
//
// `witness` is the tier under witness (witnessscreen.js). From one tier to
// the one below it the picture is marched at half the scale, a quarter of the
// rays, and a step far from the camera may be twice as long: evenly spaced in
// the march's work, about five times a tier, and most of it by the scale,
// which the history makes up for in flight. The step's length is all but
// invisible there and the scale is what shows, so the angles go as the size
// of a march's pixel, some two of them at every tier (2026-12-21,
// benchmarking/2026-12-21-overnight/sea-and-tiers.md, "The tiers").
//
//   renderScale    the march's scale in flight
//   rays           a pixel's marches in a frame, as sppPerFrame is glimpse's
//   stepVoxels     the step through cloud
//   onStepVoxels   the same for the ray on from a real facet of the sea, four
//                  times the step in flight and the step itself in a still
//   nearVoxels     the march toward the sun before the grid of the optical
//                  depth toward it. 0 in every tier: the full grid with none is
//                  nearer the march all the way than 16 voxels before the half
//                  grid, and cheaper (benchmarking/2026-12-16-witness/results.md)
//   lodDegrees     a step at distance t is no shorter than t times this
//                  angle's tangent. Such a step reads the cloud at two points
//                  (shader/lightmarch/ LM_LONG_READS), and where cloud is does
//                  not move with it, but far cloud is a little fainter in the
//                  mean and noisier: on congestus over five views the cover
//                  falls by at most 0.00014 of the picture at 0.3 degrees and
//                  0.0012 at 1.2, the mean opacity by 0.0009 and 0.009, and a
//                  far thin cloud's summed depth by 0.12 and 0.7 %
//                  (benchmarking/2026-12-18-witness-perf/results.md, "The tier
//                  block"). For flight alone: a still and a video are marched
//                  without it, and a held view drops it
//   closeAt        the share of its leg's light under which a ray in cloud is
//                  closed (lightmarch/ray.wgsl lm_ray): the rest of it is taken
//                  as going on through cloud like the point it stopped at, so
//                  a larger share is fewer steps and a coarser brightness deep
//                  in cloud, with the cloud where it was
//   airDtau, airDz the longest cells of the air, in optical depth and in metres
//                  of height (lightmarch/air.wgsl): its light is read once in
//                  each, and longer ones are noisier and the same in the mean
//                  (benchmarking/2026-12-21-overnight/march.md)
//   sea            how the sea's reflection is found (seasky.js SEA_MODES): in
//                  flight from the table of the light that comes down on the
//                  sea, with no ray of its own, and in a still, a video and a
//                  held view's last rung by a real facet's ray (WITNESS_HELD)
//   grid           what the tier asks of the grid of the optical depth toward
//                  the sun (WITNESS_GRID_RULES); the field's size decides
//                  (witnessGridDivisor)
// Haze, smoothing, the hold scale and the parked frames are glimpse's.
export const QUALITY_PRESETS = {
  max: {
    name: "max", label: "Max",
    renderScale: 1.0, cityRenderScale: 1.0, historyScale: 1.0, cityHistoryScale: 1.0, stepFactor: 2.0, lightStepFactor: 2.0,
    sppPerFrame: 8, lightCache: false, aheadMarch: true, fineGradient: true,
    holdRungs: [], holdRenderScale: 1.0, parkedFrames: 32,
    haze: -0.0380,       // 70 km
    lodStrength: 0.5, autoExposure: true,
    motionSmoothing: 0.30, motionAlphaFloor: 0.30,
    cityLodStrength: 0.01, cityRoofDensity: 1.4,
    witness: { renderScale: 1.0, rays: 4, stepVoxels: 0.5, onStepVoxels: 0.5, nearVoxels: 0, lodDegrees: 0, closeAt: 3e-3, airDtau: 0.05, airDz: 500, sea: "guided", grid: "fit" },
  },
  high: {
    name: "high", label: "High",
    renderScale: 1.0, cityRenderScale: 0.7, historyScale: 1.0, cityHistoryScale: 1.0, stepFactor: 2.0, lightStepFactor: 2.0,
    sppPerFrame: 1, lightCache: true, aheadMarch: true, fineGradient: true,
    holdRungs: [], holdRenderScale: 1.0, parkedFrames: 32,
    haze: -0.0380,       // 70 km
    lodStrength: 0.5, autoExposure: true,
    motionSmoothing: 0.55, motionAlphaFloor: 0.30,
    cityLodStrength: 0.01, cityRoofDensity: 1.4,
    witness: { renderScale: 1.0, rays: 1, stepVoxels: 1.0, onStepVoxels: 4.0, nearVoxels: 0, lodDegrees: 0.15, closeAt: 3e-3, airDtau: 0.05, airDz: 500, sea: "table", grid: "fit" },
  },
  medium: {
    name: "medium", label: "Medium",
    renderScale: 0.70, cityRenderScale: 0.5, historyScale: 1.0, cityHistoryScale: 1.0, stepFactor: 2.5, lightStepFactor: 4.0,
    sppPerFrame: 1, lightCache: true, aheadMarch: true, fineGradient: true,
    holdRungs: [], holdRenderScale: 1.0, parkedFrames: 24,
    haze: 0.4027,        // 25.2 km
    lodStrength: 1.05, autoExposure: true,
    motionSmoothing: 0.50, motionAlphaFloor: 0.24,
    cityLodStrength: 0.03, cityRoofDensity: 1.2,
    witness: { renderScale: 0.5, rays: 1, stepVoxels: 1.0, onStepVoxels: 4.0, nearVoxels: 0, lodDegrees: 0.3, closeAt: 3e-3, airDtau: 0.1, airDz: 500, sea: "table", grid: "fit" },
  },
  low: {
    name: "low", label: "Low",
    renderScale: 0.30, cityRenderScale: 0.2, historyScale: 0.6, cityHistoryScale: 1.0, stepFactor: 3.0, lightStepFactor: 8.0,
    sppPerFrame: 1, lightCache: true, aheadMarch: false, fineGradient: true,
    holdRungs: [{ scale: 0.50, sampling: "low" }],
    holdRenderScale: 0.5, parkedFrames: 16,
    haze: 0.6590,        // 15 km
    lodStrength: 2.0, autoExposure: true,
    motionSmoothing: 0.60, motionAlphaFloor: 0.20,
    cityLodStrength: 0.1, cityRoofDensity: 0.7,
    witness: { renderScale: 0.25, rays: 1, stepVoxels: 1.0, onStepVoxels: 4.0, nearVoxels: 0, lodDegrees: 0.6, closeAt: 3e-3, airDtau: 0.2, airDz: 500, sea: "table", grid: "half" },
  },
  // Minimal flies at an eighth, not a quarter. A quarter was chosen against a
  // 5080; a GPU sixty times slower renders minimal's own frame in ~30 ms, and
  // an eighth is four times fewer pixels than a quarter, which brings that
  // back inside a vsync. The name is plain "Minimal" because it is user-facing
  // in the startup toast, on exactly the machines a jokier name would insult.
  minimal: {
    name: "minimal", label: "Minimal",
    renderScale: 0.125, cityRenderScale: 0.125, historyScale: 0.375, cityHistoryScale: 0.5, stepFactor: 4.0, lightStepFactor: 12.0,
    sppPerFrame: 1, lightCache: true, aheadMarch: false, fineGradient: false,
    holdRungs: [{ scale: 0.25, sampling: "minimal" }],
    holdRenderScale: 0.25, parkedFrames: 8,
    haze: 1.0905,        // 8 km
    lodStrength: 3.0, autoExposure: false,
    motionSmoothing: 0.80, motionAlphaFloor: 0.15,
    cityLodStrength: 0.5, cityRoofDensity: 0.5,
    witness: { renderScale: 0.125, rays: 1, stepVoxels: 1.5, onStepVoxels: 6.0, nearVoxels: 0, lodDegrees: 1.2, closeAt: 3e-3, airDtau: 0.2, airDz: 1000, sea: "table", grid: "small" },
  },
};
export const QUALITY_TIER_NAMES = ["max", "high", "medium", "low", "minimal"];
// What a held view ends on, whatever tier flew there: High's march with the
// same step at every distance and real facets on the sea.
export const WITNESS_HELD = Object.freeze({ ...QUALITY_PRESETS.high.witness,
                                            lodDegrees: 0, sea: "guided" });

// Which renderer a scene opens with where it can: "glimpse", or "witness"
// where the scene has a lighting (meta.json's "lights") and no land.
// ?renderer=glimpse|witness overrides it. glimpse until witness flies well.
export const DEFAULT_RENDERER = "glimpse";
export const RENDERERS = ["glimpse", "witness"];
// What each is called on screen: the two lighting models of the flight, and
// the path tracer that renders one picture (behold.js).
export const RENDERER_NAMES = Object.freeze(
  { glimpse: "Glimpse", witness: "Witness", behold: "Behold" });
/** The tiers `kind` is flown and captured at, dearest first. Max is
 *  witness's alone: glimpse's gave nothing witness does not do better. */
export function tiersFor(kind) {
  if (!RENDERERS.includes(kind)) throw new Error(`no quality tiers for '${kind}'`);
  return kind === "witness" ? QUALITY_TIER_NAMES
                            : QUALITY_TIER_NAMES.filter((tier) => tier !== "max");
}

/** `tier` where `kind` has it, else the dearest one `kind` has. */
export function tierFor(kind, tier) {
  if (!QUALITY_TIER_NAMES.includes(tier)) throw new Error(`no quality tier '${tier}'`);
  const tiers = tiersFor(kind);
  return tiers.includes(tier) ? tier : tiers[0];
}

// --- the even ladder (?ladder=even): a candidate, not the default ----------
//
// The tiers above are unevenly spaced in cost: with the GPU full, High is
// about 2.9 times Medium, Medium 8.5 times Low and Low 7.7 times Minimal
// (benchmarking/2026-11-27-void-census/tier_cost.md), so a machine that just
// misses a tier falls a long way. With the reprojected history on, what a
// moving view looks like depends only weakly on its render scale, so the
// render scale can do the spacing. The even ladder keeps each tier's look
// (steps, level of detail, haze, lighting method) and sets its flight render
// scale so that each tier costs the same factor less than the one above:
//
//   - Max is the top: full scale, ONE sample a frame, the sun marched.
//   - Minimal is the bottom, at the render scale it has today.
//   - The factor between is then the fourth root of Max's cost over
//     Minimal's.
//
// TIER_LOOK_COST is what each tier's look costs per frame of pixels:
// march-pass GPU ms at 2560x1440 with the GPU full, on an RTX 5080, means
// over nine fields and ten views (tier_cost.md's throughput, divided by the
// tier's render scale squared). Max's is 3.0 times High's: one marched-sun
// sample a frame against High's cached one, the mean over the seven fields
// whose sun is above 30 degrees (results.md section 7). The marched sun
// costs as 1 / sin(elevation), and over the two fields with a 4.5 degree
// sun it is 21 and 42 times High, so at a low sun Max is not on this ladder
// at all; nothing here bounds that.
export const TIER_LOOK_COST = {
  max: 18.6, high: 6.205, medium: 4.50, low: 2.844, minimal: 2.176,
};

/** The even ladder: `{ ratio, scales: { tier: renderScale } }`. */
export function evenLadder() {
  const order = QUALITY_TIER_NAMES;                    // dearest first
  const top = TIER_LOOK_COST.max;
  const floorScale = QUALITY_PRESETS.minimal.renderScale;
  const floor = TIER_LOOK_COST.minimal * floorScale * floorScale;
  const ratio = Math.pow(top / floor, 1 / (order.length - 1));
  const scales = {};
  order.forEach((tier, n) => {
    const scale = Math.sqrt(top / Math.pow(ratio, n) / TIER_LOOK_COST[tier]);
    scales[tier] = Math.round(Math.min(1.0, scale) * 1000) / 1000;
  });
  scales.max = 1.0;
  scales.minimal = floorScale;
  return { ratio, scales };
}

let evenLadderApplied = false;
/**
 * Put the even ladder in force for this page: each tier's flight render
 * scale, a history of twice that (never more than the output; Minimal, whose
 * scale the ladder does not move, keeps its own), a hold scale
 * no lower than the flight scale, Max at one sample a frame, and the
 * auto-tier gate's ratio the ladder's own at every step. Once; before a
 * viewer is made. Returns the ladder.
 */
export function applyEvenLadder() {
  const ladder = evenLadder();
  if (evenLadderApplied) return ladder;
  evenLadderApplied = true;
  for (const [tier, scale] of Object.entries(ladder.scales)) {
    const preset = QUALITY_PRESETS[tier];
    preset.renderScale = scale;
    if (tier !== "minimal") {
      preset.historyScale = Math.min(1.0, Math.round(2000 * scale) / 1000);
    }
    preset.holdRenderScale = Math.max(preset.holdRenderScale, scale);
  }
  QUALITY_PRESETS.max.sppPerFrame = 1;
  for (const tier of Object.keys(AUTO_TIER_COST_RATIO_TO_NEXT)) {
    AUTO_TIER_COST_RATIO_TO_NEXT[tier] = ladder.ratio;
  }
  return ladder;
}
// Cheapest first. This is the order the startup probe walks, and the order
// matters for more than tidiness — see AUTO_TIER_COST_RATIO_TO_NEXT.
// Max is deliberately absent: the probe walks this list, so a tier that is
// not in it can only ever be reached by a click. Eight marches a frame is a
// choice a machine should never make on someone's behalf.
export const QUALITY_TIERS_CHEAPEST_FIRST = ["minimal", "low", "medium", "high"];
// The tier a Renderer is born with. In practice the startup probe replaces it
// before the first frame is presented (viewer.loadField sets the probe's
// starting tier before Renderer.init compiles anything); this is the answer
// when there is no measurement, which is what the offline capture paths want.
export const DEFAULT_QUALITY_TIER = "high";
// witness's grid of the optical depth toward the sun: what a tier asks of
// it (QUALITY_PRESETS[tier].witness.grid), which the field's size decides
// (witnessGridDivisor; tier_times.py grid_for). "fit": full resolution
// while the full grid is within WITNESS_FULL_GRID_MAX_BYTES, else half;
// "half"; "small": half while the half grid is within
// WITNESS_SMALL_GRID_MAX_BYTES, else a quarter. A browser cannot see the
// card's memory, so the budgets are fixed: DYCOMS, stratified and TWP-ICE
// take the full grid in the top three tiers, congestus and Utah the half,
// and Minimal a quarter on congestus and Utah only.
// A known limit: Chrome on Windows first fills the grid from one buffer of
// its size with the rows padded to 256 bytes, which Direct3D 12 caps at
// 2 GiB, and a full grid inside the first budget comes to as much as
// 1.98 GiB (a dropped field of about 2048 x 2032 x 129 voxels), so that
// budget cannot be raised without counting the padding (docs/deploy.md).
export const WITNESS_GRID_RULES = Object.freeze(["fit", "half", "small"]);
export const WITNESS_FULL_GRID_MAX_BYTES = 2 ** 30;
export const WITNESS_SMALL_GRID_MAX_BYTES = 2 ** 28;
// The grid's bytes at full resolution: a texel a voxel, in r16float.
export const WITNESS_GRID_TEXEL_BYTES = 2;

/** The grid's divisor (voxels a texel side: 1, 2 or 4) for a tier's
 *  `rule` over a field of `voxels` voxels. */
export function witnessGridDivisor(rule, voxels) {
  if (!WITNESS_GRID_RULES.includes(rule)) {
    throw new Error(`witness's grid rule is one of ${WITNESS_GRID_RULES.join(", ")}; got ${rule}`);
  }
  if (!(Number.isInteger(voxels) && voxels > 0)) {
    throw new Error(`witness's grid needs the field's voxel count; got ${voxels}`);
  }
  const full = WITNESS_GRID_TEXEL_BYTES * voxels;
  if (rule === "fit") return full <= WITNESS_FULL_GRID_MAX_BYTES ? 1 : 2;
  if (rule === "half" || full / 8 <= WITNESS_SMALL_GRID_MAX_BYTES) return 2;
  return 4;
}

/** A grid's resolution in words, for the menu and its notes. */
export function witnessGridName(divisor) {
  const names = { 1: "full resolution", 2: "half resolution", 4: "a quarter of full resolution" };
  if (!(divisor in names)) throw new Error(`witness's grid has no name for divisor ${divisor}`);
  return names[divisor];
}
// How long a fill of witness's grid for a tier may take before the viewer
// is told it is under way: a frame or two at 30 a second.
export const WITNESS_GRID_SLOW_MS = 60;

// witness's stills (the render panel): Max's march, with the rays per pixel
// chosen from WITNESS_STILL_RAYS (Thomas, 2026-12-20: "let's have options be
// 1 or 4", having seen no difference between 64 and 256), and the march toward the
// sun before the grid the still's to choose from WITNESS_STILL_NEAR (under
// Advanced; 0 by default, as Max: 16 voxels take minutes on the big fields,
// for a few percent of Utah's cloud pixels where the grid is at half).
export const WITNESS_STILL = Object.freeze({ ...QUALITY_PRESETS.max.witness });
export const WITNESS_STILL_RAYS = Object.freeze([1, 4]);
export const DEFAULT_WITNESS_STILL_RAYS = 4;
export const WITNESS_STILL_NEAR = Object.freeze([0, 4, 16]);
export const DEFAULT_WITNESS_STILL_NEAR = 0;
// The floor is minimal's flight scale. Only two
// things read it: renderTargetSize's validation, and the Quality panel's
// slider bounds (whose step is 0.025 so that both ends stay reachable). The
// capture paths never see it — they force 1.0.
export const MIN_RENDER_SCALE = 0.125;
export const MAX_RENDER_SCALE = 1.0;
export const RENDER_SCALE_SLIDER_STEP = 0.025;

// --- the progressive hold ladder -----------------------------------------
//
// Flying and holding still want opposite things. While the camera moves, the
// only thing that matters is that the next frame arrives soon, so the march
// runs at the tier's flight scale. The moment the view is held, latency stops
// mattering and the picture starts to: the renderer climbs this ladder toward
// full resolution, accumulating at each rung, so a held view converges to
// something far better than the tier flew at.
//
// Each rung is {scale, sampling}: the render scale to march at, and the tier
// whose step factors to sample with. A rung whose scale is not strictly above
// the previous rung's is dropped when the ladder is built, so a hand-set
// render scale (the Quality panel's slider) simply shortens the ladder instead
// of contradicting it. Rung 0 is always the flight configuration and is
// implicit — it is not listed here.
//
// The top rung SAMPLES like High for every tier without exception — the tier
// governs flight, and a parked picture is stepped and lit the same wherever
// you flew in from. Its SCALE is capped per tier (0.25 on Minimal, 0.5 on
// Low), so not every tier converges to the same still: those two settle to
// a picture that is upscaled, not native.
//
// The reason is the upscale itself. Minimal flying at 0.125 and holding at
// 1.0 is a 64x jump in pixels for one frame, and on the hardware that picks
// Minimal that frame is most of a second — which is what the view then has to
// be flown out of, and it reads as the whole app being slow. 0.5 is 16x,
// lands inside HOLD_MAX_FRAME_MS on that hardware instead of being capped by it, and is
// four times the detail it flew at. The difference between a 0.5 upscale and
// a native still is far smaller than the difference between a settled picture
// and one that never arrives.
//
// Under witness the stone at the hold scale itself is kept where it flies
// with a distance step (Minimal and Low), and the top rung then only drops
// that step: a card that cannot afford the top rung settles on the stone, so
// at Minimal and Low a held picture may keep the distance step.
//
// Intermediate rungs keep the flight tier's sampling because they are meant to
// be cheap stepping stones: their job is to put something settled on screen
// while the expensive rung is still being paid for, not to be the answer.
// The stepping stones only. The TOP rung is not listed here — it is the
// hold render scale below, sampled like High, which the Quality panel
// exposes as its own slider next to the flight one. Splitting the two is
// what lets "how sharp it gets when I stop" be a number the user sets rather
// than a table entry they cannot see.
// Per tier: QUALITY_PRESETS[tier].holdRungs.
// Where each tier converges when it is held: the top rung's scale, at High's
// sampling. Equal to the flight scale on High and Max, which is why their
// ladders collapse to one rung and a hold there merely accumulates.
// Per tier: QUALITY_PRESETS[tier].holdRenderScale.
// Accumulated frames to spend on a rung before climbing to the next. Small,
// because the point of the low rungs is to show *something* settled while the
// expensive one is still being paid for; the top rung is where convergence
// actually happens.
export const HOLD_RUNG_FRAMES = 4;

// Above this altitude no steam can be in view, so a parked city view may
// sleep again: the steam stands below cc_manholesteam_ZTOP (15 m) and is
// marched only to cc_manholesteam_RANGE (360 m) along the ray
// (city/components/manholesteam.wgsl; tests/city/test_live_steam.py pins
// the sum). Below it the live view's steam keeps the loop awake, parked or
// paused (Renderer.drawFrame's liveSteam).
export const LIVE_STEAM_CEILING_M = 375.0;

// The tiers that draw the city's steam live (Renderer.liveSteamActive):
// Medium and up. Low and Minimal march it into the picture as every still
// does, at a clock that stops while parked, so there the steam pauses with
// the flight and a parked view converges and sleeps: the live steam costs
// ~0.15 ms a frame, and the two tiers that cut the most to hold a frame rate
// keep the cheaper path.
export const LIVE_STEAM_TIERS = Object.freeze(["max", "high", "medium"]);

// The ceiling on a single held frame, and the reason the climb is gated by a
// measurement rather than run open-loop.
//
// Every rung doubles the linear scale, so it quadruples the pixels, and the
// top rung changes the sampling on top of that. A machine that settles on
// minimal because minimal flies at 10 ms would reach the top rung at something
// like 10 ms x 64 pixels — half a second in one fragment pass, and on Metal a
// long enough pass is not slow, it is a dead device. So the ladder predicts
// the next rung's cost from the rung it is standing on (see
// Renderer._buildHoldLadder) and refuses to climb past this. A capped ladder
// converges where it stands, which is the whole point: the view still
// settles, it just settles at half resolution on hardware that cannot afford
// full. 400 ms is comfortably inside any GPU watchdog and is a frame you only
// ever wait for while parked.
export const HOLD_MAX_FRAME_MS = 400.0;

// The sample count a held view settles at, the tier's parkedFrames, is
// defined under "capture" below, because a capture's count is the same table.

// --- the startup auto-tier probe -----------------------------------------
//
// What the probe is aiming at: 30 fps flight, which is flyable; a stricter
// target would pick a tier conservatively below the one a human finds
// flyable. AUTO_TIER_MARGIN below still applies on top,
// and the governor's hold threshold derives from this too.
export const AUTO_TIER_TARGET_MS = 1000.0 / 30.0;
// The escalation rule, and the safety property that hangs off it.
//
// The probe starts at the cheapest tier and escalates only when the tier it
// just MEASURED predicts that the next tier up will still clear the target
// with margin:
//
//     measured_ms * AUTO_TIER_COST_RATIO_TO_NEXT[tier]
//         < AUTO_TIER_TARGET_MS * AUTO_TIER_MARGIN
//
// so no tier is ever rendered without a measurement below it proving it has
// room. That is not merely tidy on Apple silicon: Metal's GPU watchdog kills
// a fragment pass that runs too long, and a killed pass is a lost device,
// which main.js (rightly) treats as fatal. There is no "try high first and
// back off" shortcut here and there must never be one — backing off would
// mean having already submitted the frame that killed the device.
//
// The ratios are measured, not guessed. RTX 5080, 2560x1440 output, TWPICE
// 256^3, two views (a thick one and an overview), at the tier configurations
// defined above (tools/soar_bench.py --output 2560x1440):
//
//     high     7.48 / 5.32 ms
//     medium   2.52 / 2.35     -> high:   2.98x / 2.27x
//     low      0.654 / 0.614   -> medium: 3.85x / 3.82x
//     minimal  0.332 / 0.403   -> low:    1.97x / 1.52x
//
// The constants below round those UP, which makes the gate harder to pass,
// not easier. Note how unequal the rungs are: a single flat threshold would
// be either too timid at the top or reckless at the bottom, which is why the
// gate is a per-tier ratio rather than one number.
//
// One honest caveat about minimal, and it is why its ratio is 4.0 and not the
// ~2 that was measured. At 320x180 the frame stops being about the march at
// all — command encoding, uniform upload and the blit dominate — so minimal
// measures as barely cheaper than low on this card. That floor is CPU- and
// driver-side, so it does NOT shrink on a slower GPU, where the true ratio is
// nearer the work ratio: 5.8x the pixels times a finer step, call it 7x.
// Taking the measured 2 at face value would let a weak machine escalate on
// the strength of a number that describes this one. 4.0 is chosen from the
// scales rather than from the measurement, deliberately.
//
// That weakness is bounded by the ordering rule rather than by these numbers:
// being one rung too optimistic costs a settle point that is sluggish, not a
// machine that freezes, because the tier above is still never rendered
// without its own completed measurement. The catastrophic case — submitting a
// High frame on an M1 having measured nothing — is prevented by the walk
// being strictly one rung at a time, not by the accuracy of these ratios.
//
// Remeasured 2026-11-27 (benchmarking/2026-11-27-void-census/tier_cost.md:
// nine fields, ten views each, every tier flown with its own haze and LOD,
// the march pass by GPU timestamps). As flown on the 5080, mean and worst
// field: minimal -> low 3.7 and 4.9, low -> medium 5.7 and 6.3, medium ->
// high 2.6 and 3.7. Two things in that:
//
//   - Low -> medium rose from 4.9 to 5.7 when Low and Minimal stopped
//     running the forward pre-march (aheadMarch), which made Low cheaper
//     and left Medium alone. `low` is raised by that factor, so the gate
//     decides as it did before.
//   - The ratios a slower GPU sees are larger than these constants, and
//     were before: with the GPU full, the same looks cost about 6 to 8
//     times from Minimal to Low and from Low to Medium (the 5080 does not
//     fill at their render sizes). The constants were never the true ratio
//     there; with the 0.75 margin they have been the working gate on the
//     machines it was tuned on, and what a machine measures also carries
//     fixed costs the ratio does not multiply. They are left as that, not
//     raised to the measured 6-8, which would hold machines a tier lower
//     than they fly today. What it means for the ordering rule above: a
//     climb can land on a tier up to about twice its predicted cost, which
//     the probe then steps back from where it misses the rate, and not a
//     frozen machine.
export const AUTO_TIER_COST_RATIO_TO_NEXT = {
  minimal: 4.0,
  low: 4.6,
  medium: 3.0,
};
// witness's, for the tiers as they are since 2026-12-20 (distance steps of
// 1.8, 1.2 and 0.3 degrees in Minimal, Low and Medium): the whole frame in
// Chrome at 1920 x 1080 and 100 degrees, the opening view of DYCOMS,
// stratified, congestus and Utah, each tier's frame over the one below it
// (benchmarking/2026-12-18-witness-perf/band_flight.mjs, the median of 3
// to 7 frames; results.md, "The cost table with the usage gone", timed
// again once the volume textures lost a usage that slowed every read):
//
//                        RTX 5080          Radeon 610M (integrated)
//     minimal -> low     1.0 to 1.9        5.5 to 6.9
//     low -> medium      2.9 to 4.5        3.5 to 7.1
//     medium -> high     2.6 to 6.8        2.8 to 9.6
//
// The spread within a card is the field's: a distance step saves about ten
// times on a flat layer seen to the horizon (DYCOMS) and about two on a
// tower (congestus), so the step up to a tier with a smaller angle costs
// that much more on the one than on the other, and no setting evens it.
// On the 5080 Minimal and Low are mostly what does not shrink with the
// march (2.2 to 4.5 ms whatever the field), so its first ratio says
// nothing of a card that has to decide there, and its second is as loose
// as that floor (DYCOMS: 4.0 in one sitting, 4.5 in the next, Low's frame
// 2.4 and 2.2 ms).
//
// The table: minimal -> low the Radeon's largest, since a card deciding at
// Minimal is a slow one; the other two the 5080's, the card whose frames
// at those tiers are near the target. A slower card on a flat layer can so
// land on a Medium 1.7 times dearer than predicted, or a High 1.4 times;
// the probe steps back from a tier it climbed to that misses.
export const WITNESS_COST_RATIO_TO_NEXT = {
  minimal: 7.0,
  low: 4.2,
  medium: 6.9,
};
// The longest witness frame the automatic tier may try. A driver resets the
// card under a job that has run for 2 s (amdgpu, measured; Windows's default
// is the same), and the page ends with it; a witness frame at Low is 1.3 to
// 1.55 s on an integrated Radeon 610M, where one at Minimal is 0.34
// (benchmarking/2026-12-18-witness-perf/results.md, "No job may run two
// seconds"). So a tier is drawn only if the one below it, as just
// measured, puts it under this at the most it can cost (witnessCostAtMost).
// The ratios above cannot say that: they are a fast card's, for what is
// worth flying, and the cadence clock and the governor climb without them.
// Half the 2 s is left for what that cannot see: the view flown into next may
// cost more than the one measured. The 2 s are each job's own run; another
// program's jobs only make it wait. A job cut off at the limit reads as one
// that finished: in Chrome on that Radeon onSubmittedWorkDone resolves at
// 2.06 s, and the device is usually lost at the next submit (the same
// record, "What a page is told when its job is ended"). So a time near
// 2000 ms is a failure and not a cost; every climb asks for far less (about
// 40 ms a frame in flight, HOLD_MAX_FRAME_MS for a held view's next one), so
// none is ever made on such a time.
export const WITNESS_TRY_MAX_MS = 1000.0;
// The most times shorter a distance step of so many degrees (lodDegrees) has
// been found to make a frame than none: that Radeon in Chrome, DYCOMS at Low,
// a long step reading the cloud at two points (the same record, "The tier
// block"; 0.3, 0.6 and 1.2 as timed again on 2026-12-20, "Medium takes a
// small distance step", the larger of the two sittings kept; a third
// sitting with the textures' usage gone gave 3.9, 6.5, 10.0 and 12.7). An angle a
// tier is to have needs its number here.
export const WITNESS_LOD_SAVES = { 0: 1.0, 0.15: 3.7, 0.3: 3.9, 0.6: 6.5, 1.2: 11.1, 1.8: 13.5 };
// The most times shorter the sea's table has been found to make a frame than
// a real facet's ray on from every pixel of the sea: DYCOMS at Medium looking
// 30 degrees down, on an RTX 5080 (10.1 and 1.0 ms); 9.0 at most on that
// Radeon (benchmarking/2026-12-21-overnight/sea-and-tiers.md).
export const WITNESS_SEA_SAVES = 10.0;

/**
 * The most a witness frame `above` can cost over one `below`, each
 * { scale, witness }: its render scale and its march's settings. By the work:
 * the pixels, the steps of whichever ray's shorten more, what `below`'s
 * distance step saves that `above`'s does not, and the ray on from the sea
 * where only `above` traces one. A longer distance step above
 * is not counted in its favour, since the saving is a most, not a least.
 * Rays are not counted: each is a submit of its own.
 */
export function witnessCostAtMost(below, above) {
  const saves = ({ witness: { lodDegrees } }) => {
    const s = WITNESS_LOD_SAVES[lodDegrees];
    if (!(s >= 1)) {
      throw new Error(`no saving recorded for a distance step of ${lodDegrees} ` +
                      "degrees: measure it and add it to WITNESS_LOD_SAVES");
    }
    return s;
  };
  const b = below.witness, a = above.witness;
  return (above.scale / below.scale) ** 2
    * Math.max(b.stepVoxels / a.stepVoxels, b.onStepVoxels / a.onStepVoxels)
    * Math.max(1.0, saves(below) / saves(above))
    * (b.sea === "table" && a.sea !== "table" ? WITNESS_SEA_SAVES : 1.0);
}

/** The same between two tiers as flown. */
export function witnessTierCostAtMost(from, to) {
  const flown = ({ witness }) => ({ scale: witness.renderScale, witness });
  return witnessCostAtMost(flown(QUALITY_PRESETS[from]), flown(QUALITY_PRESETS[to]));
}
// Whether a machine flies witness "fast enough" for a visitor who is not
// offered the choice (viewer/witnessing.js witnessHoldsRate; Thomas,
// 2026-12-18: "Basic mode gets witness if it is performant enough,
// otherwise glimpse"). He has given no number; these three are proposed
// (2026-12-20) and his to change.
//
// The verdict is witness's own: where the tier probe, run under witness,
// settled above the cheapest tier, or at it with a frame that has room under
// this, the rate the governor counts as held (AUTO_TIER_CADENCE_HOLD_MS, 24
// frames a second) and refuses witness for missing in flight
// (viewer/autotier.js _witnessMisses).
export const WITNESS_HOLDS_RATE_MS = AUTO_TIER_TARGET_MS * 1.25;
// The room: the share of WITNESS_HOLDS_RATE_MS that the probe's frame at the
// cheapest tier must be under, 35.4 ms. Given at the line it is refused at,
// witness came and went by the load: Utah on that Radeon in a fresh Chrome
// read 40.5, 40.6, 41.0 and 44.6 ms, so three loads of four flew witness, had
// it refused 8 s into flight from the opening view and took 23 s to change
// back, and the fourth stayed with glimpse. The other three demos there read
// 13.3, 23.7 and 20.5 (DYCOMS, stratified, congestus; benchmarking/
// 2026-12-18-witness-perf/results.md, "Why Utah on the Radeon moves"). The
// room has to cover the readings' spread over loads, 10 % there, and to let
// through the 33.3 ms that a screen's beat makes of 30 frames a second. It
// does not cover another view: two others of congestus there take 1.5 and
// 1.8 times the opening's frame, which is the governor's to see. Asked only
// at the cheapest tier: from one above there is a tier to step down to.
export const WITNESS_GIVEN_UNDER_SHARE = 0.85;
// Until witness has been flown there is only glimpse's frame to go by. So
// witness is tried, once a field, wherever glimpse settled above its
// cheapest tier or its start-up frame there holds the rate: no longer than
// the line witness itself must hold in flight. On an integrated Radeon
// 610M, each in a Chrome just started, witness's probe at Minimal over
// glimpse's was 0.86 / 0.88 / 1.03 / 0.81 on the four demos (13.1 over
// 15.2, 23.5 over 26.8, 21.5 over 20.9, 44.6 over 55.3 ms; 2026-12-20,
// benchmarking/2026-12-18-witness-perf/results.md, "Witness is tried where
// glimpse holds the rate"), and witness is kept only under
// WITNESS_GIVEN_UNDER_SHARE of that line. At twice the target, where this
// stood, a glimpse of 42 to 67 ms was tried and then all but surely not
// kept: on the largest demo 40 s of the card making the lighting ready
// for 25 s of witness, 23 of them the slow change back.
// What it gives up: by those ratios witness is kept up to a glimpse
// reading of 41.2 / 40.2 / 34.4 / 43.7 ms, so only on a field like the
// last, and only between 41.7 and 43.7, is a card not tried that would
// have kept witness. That is arithmetic from one card's ratios; no other
// card was measured. That largest demo reads 55.3 to 56.2 on that Radeon,
// so any line under 55 would spare it; this one was taken as a relation
// and not as a number fitted between.
// And a reading right at the line is tried on one load and not on the
// next, where witness might have been kept: a Chrome's first loads spread
// by 1 to 2 % and a later load in the same Chrome moved one reading by 10
// %. No margin is taken for it. Proposed (2026-12-20), from one card.
//
// The reading it is compared with is the start-up probe's, and at load
// that is of glimpse marching its shadows live: the sun cache's bake is
// held off while the probe runs (viewer/loop.js), and every frame after
// the bake reads the cache. The live march is up to 3.5 times the cached
// frame (Utah on that Radeon: 50 ms read, 14 with the cache; stratified 28
// and 8; congestus 32 and 17; DYCOMS 15 and 15), so the line is in those
// units and not in the frames a visitor then flies. Having the probe wait
// for the bake was written and measured on 2026-12-20 and held back
// (branch mc-probe-cached; the same record, "The probe and the sun
// cache"): it moved no tier on that card and made both verdicts later.
export const WITNESS_TRIED_UNDER_GLIMPSE_MS = WITNESS_HOLDS_RATE_MS;
export const AUTO_TIER_MARGIN = 0.75;
// A first verdict BELOW this tier is re-measured once, this long after it
// settled, before being announced — walking upward from the tier already
// proven. Probe noise is one-sided (startup contention only ever inflates a
// measurement), so a high verdict is self-proving and a low one is the case
// worth a second look; the retry can only raise the answer, and the
// no-frame-at-an-unproven-tier invariant holds throughout.
export const AUTO_TIER_CONFIRM_FROM = "medium";
export const AUTO_TIER_CONFIRM_DELAY_MS = 1000.0;
// Frames per tier: the first is thrown away and the rest are measured. The
// throwaway is not politeness, it is the only way the number means anything —
// the first frame at a tier pays for the pipeline creation (which on Metal
// happens at first use, inside the frame) and the render-target allocation at
// that tier's scale. Measuring it would measure the driver.
export const AUTO_TIER_WARMUP_FRAMES = 1;
// Timed frames per tier, and why it is odd: the estimate is their MEDIAN. A
// mean is dragged by any one stall, and a minimum is optimistic on a machine
// whose frame times are genuinely spread — which is exactly the machine this
// is protecting. Three is the smallest count for which a median means
// anything, and the probe is paid for in real frames the user is watching, so
// it is also as many as is polite. Total cost: 4 frames x 4 tiers, worst case.
export const AUTO_TIER_SAMPLE_FRAMES = 3;

// --- the probe's clock, calibrated before it is believed ------------------
//
// The probe's preferred clock is queue-idle round-trips: drain, submit the
// frame, drain again, and the wall time between the drains is the frame's
// GPU work. That is only true when waiting on the queue costs nothing —
// and on Firefox it does not: its WebGPU resolves onSubmittedWorkDone on an
// internal poll cadence rather than on a fence, so the wait reports ~100 ms
// on an RTX 5080 whose actual frame is one or two — which read as "this GPU
// renders 100 ms a frame even at Minimal" while High flies at vsync.
// A clock cannot be trusted on
// reputation; it has to be measured. Before the first probe frame, the
// round-trip is timed on an EMPTY queue: whatever it costs there is the
// clock's own overhead, not the GPU's work. The minimum of a few rounds is
// used because the first may still drain real leftover work — the cleanest
// round is the honest floor.
export const AUTO_TIER_CLOCK_CALIBRATION_ROUNDS = 3;
// An empty-queue round-trip above this means the clock cannot resolve a
// frame budget and the probe switches to its cadence clock (below). Chrome
// measures well under 1 ms here; Firefox 3 to 4, with its card asked every
// 4 ms (gpu.js hearAtOnce), which is a quarter of a frame.
export const AUTO_TIER_CLOCK_OVERHEAD_MAX_MS = 2.0;
// The cadence clock: no queue waits at all — just the rAF-to-rAF wall time
// of marched frames. It saturates at the vsync interval, so it cannot see
// headroom below one vsync and cannot PREDICT the next tier the way the
// queue clock's ratios do. What it can do is falsify: a tier whose frames
// arrive on the vsync beat is affordable, one whose frames do not is not.
// So in cadence mode the probe climbs while the current tier holds the
// beat, and steps BACK one rung when it breaks. The one over-step is
// bounded by the adjacent-tier cost ratios (2-4.5x of a vsync-priced
// frame, tens of milliseconds) — brief, and nowhere near watchdog
// territory, which keeps the never-render-the-catastrophic-frame property
// even though this clock cannot predict.
//
// The threshold carries slack over one 60 Hz vsync for compositor jitter.
// On a faster display frames arrive under budget and simply pass sooner.
export const AUTO_TIER_CADENCE_HOLD_MS = AUTO_TIER_TARGET_MS * 1.25;
// The cadence clock reads each frame's time one frame LATE (this frame's
// rAF delta describes the previous frame), so a tier switch needs two
// frames of warm-up before a sample describes the new tier in steady state:
// one for the switch frame itself, one for the first new-tier frame and its
// render-target reallocation.
export const AUTO_TIER_WARMUP_FRAMES_CADENCE = 2;
// The same under witness, where a slow card taken for a fast one can lose
// the page (WITNESS_TRY_MAX_MS). A browser starts frames on the beat until as
// many wait for the card as it allows, and up to then this clock reads the
// beat whatever the card does. With w frames of warm-up and the median of
// three, the reading is the card's where no more than w + 1 may wait: 2 to 3
// did in a real window of a Chromium (2026-12-17). Firefox, whose clock this
// mostly is, has not been measured. Nothing here helps where any number may
// wait, as in a headless Chrome.
export const WITNESS_WARMUP_FRAMES_CADENCE = 6;
// --- the in-flight tier governor ------------------------------------------
//
// The startup probe has two blind spots it cannot measure its way out of.
// It runs in the first half-second after load, inside the window where the
// machine is still paying for the load itself — and on an M1 that
// window is seconds to tens of seconds, so a steady-state Minimal of
// 1.5-4.2 ms (TWPICE at 1440p) that clears the
// escalation gate with only ~11% headroom on its worst view reliably fails
// it under startup contention, and the verdict sticks at Minimal on a
// machine that flies Low at 2x margin. And the right tier is not even a
// per-field constant: DYCOMS's thick backlit view costs 18x its overview
// (405 vs 22 ms at Low, on the same M1), so no one-shot verdict from
// one camera can be right everywhere.
//
// So the probe's verdict is a floor, not a sentence. While the camera is
// actually flying, the governor watches the rAF deltas of marched frames —
// the cadence clock, with the cadence clock's semantics: it saturates at
// vsync, so it cannot predict the tier above, only falsify the tier it is
// on. The rule is the probe's cadence rule transplanted to steady state:
// when the current tier has held the beat for a full window, climb one
// rung; the climbed-to tier is then on trial, and breaking the beat in its
// first window steps back to the rung that held and puts the refused rung
// on a cooldown. The one over-step is bounded by adjacent-tier cost ratios,
// exactly the bound the cadence probe already accepts — so the
// never-render-the-catastrophic-frame property survives: the governor only
// ever steps to a tier adjacent to one that just measured affordable, and
// Max is unreachable (it is not in QUALITY_TIERS_CHEAPEST_FIRST).
//
// Under glimpse climb-only, apart from the trial step-back, as decided on
// 2026-08-19: a tier that held its trial and later hits a heavy region is
// left alone, since automatic downshift invites tier-bouncing at regime
// boundaries, and an over-tiered stretch is sluggish, not broken.
//
// Under witness, from 2026-12-20, the governor steps down too: from a tier
// flown at over the limit for WITNESS_MISSES_RATE_SECONDS. There the second
// half of that reason fails. High on an RTX 5080 at 1920 x 1080 is 15 ms at
// congestus's opening view and 61 under its cloud, where Medium is 18; and
// Low on a Radeon 610M, 107 ms at that opening, is 276 to 311 in other
// views. And the cooldown answers the first half: the tier left is not tried
// again for GOVERNOR_RETRY_COOLDOWN_MS, so a tier is come back to and left at
// most once a minute, each dip costing about 6 s of slow flight.
//
// The limit is the one a trial must hold (WITNESS_STEP_DOWN_MISS is 1), so a
// tier stays by what it was let in by. Replayed on timed frames of congestus
// (benchmarking/2026-12-17-browser-lighting, governor_flights.mjs), without
// the step down and with it, from High on an RTX 5080 and from Medium on a
// card three times slower. The flights: the opening view, under the cloud,
// the opening and looking down, 30 s each; the same with 60 s in the heavy
// two, 4 min; and over the water, the opening and through the cloud layer in
// turn, 2.5 min.
//
//                              moves     under 24 frames a second
//     5080, 1560 x 888   1    0 -> 3         50 % -> 6 %
//                        2    0 -> 4         50 % -> 5 %
//                        3    0 -> 5         39 % -> 6 %
//     5080, 1920 x 1080  1    0 -> 3         50 % -> 7 %
//                        2    0 -> 4         50 % -> 6 %
//                        3    0 -> 5         58 % -> 7 %
//     3 times slower     1    4 -> 5         53 % -> 9 %
//                        2    4 -> 8         52 % -> 7 %
//                        3    4 -> 5         61 % -> 7 %
//
// At 1.25 times the limit nothing changes at 1560 x 888, where the heavy
// views are 46 to 48 ms, and at 2 times nothing does on that card at all.
//
// A step down does not refuse a tier for good, and under witness neither do
// failed trials where it has held the rate here before: in a heavy view that
// lasts it waits longer after each (viewer/autotier.js _governorWait), and so
// does a tier that holds its trial and no longer (WITNESS_CLIMB_LASTS_MS).
//
// The user's hand always wins — a tier picked in the
// Quality panel disables auto-tiering entirely (setQualityTier), and a
// hand-set render scale pauses the governor rather than being stomped by a
// climb.
//
// A window is both a frame count and a wall-time floor: enough frames for
// a median to mean something, enough seconds that one easy glide past a
// gap does not climb onto a tier the next cumulus refutes. The window is
// CONSECUTIVE marched, camera-moving frames — a hold, a park, or a pause
// resets it, because the hold ladder's frames measure the wrong
// configuration (and its top rung can cost 400 ms, which is not evidence
// about flight).
//
// Which of the two is waited for depends on the frame rate. Above 20 fps
// the seconds are, so a tier that holds the beat is tested for 1.5 s. Below
// it the frame count is, so a tier failing its trial at 80 ms a frame is
// flown for 2.4 s before the step back.
export const GOVERNOR_MIN_FRAMES = 30;
export const GOVERNOR_MIN_SECONDS = 1.5;
// A trial that misses badly is ended sooner, at so many frames in a row each
// over so many times the rate's limit (AUTO_TIER_CADENCE_HOLD_MS): 30 of them
// prove no more than 8 and cost the visitor seconds. witness at Low on an
// integrated Radeon 610M is 124 to 183 ms where it is tried, which was 4 to
// 6 s a trial and is 1.2 to 1.8. Both numbers proposed (2026-12-20), not
// measured.
export const GOVERNOR_BAD_MISS = 2.0;
export const GOVERNOR_BAD_MISS_FRAMES = 8;
// How many times that limit a frame of witness must be for the tier it is
// drawn at, above the cheapest, to be left in flight (the block above).
export const WITNESS_STEP_DOWN_MISS = 1.0;
// A rung that failed its trial is not retried before this. Long enough to
// outlive the regime that refused it (a thick view flown through), short
// enough that a machine that was merely still warming up gets another look.
export const GOVERNOR_RETRY_COOLDOWN_MS = 60000.0;
// The longest wait for a tier of witness's that has held the rate on this
// field, which each trial it fails doubles from the cooldown and a climb that
// lasts puts back (WITNESS_CLIMB_LASTS_MS; viewer/autotier.js _governorWait):
// 1, 2, 4, 8 minutes.
// Every trial is about 2 s of slow flight and two lines on the screen. Over
// 15 min under congestus's cloud that is 4 of them where a minute each time
// is 14; back at the opening view after 5 min of it, High is flown again
// within 4 min, where two failed trials used to refuse it for the field.
export const WITNESS_RETRY_MAX_MS = 8 * GOVERNOR_RETRY_COOLDOWN_MS;
// How long after the climb onto it a tier of witness's must still be flown for
// the climb to count as one that held. Stepped down from sooner, it has failed
// a trial: a tier with its median on the limit holds the 1.5 s of its trial,
// misses within seconds, and came back every minute for as long as the flight
// went on. Replayed (benchmarking/2026-12-17-browser-lighting,
// governor_flights.mjs) on the cruise through congestus, 30 min from Medium,
// the frames scaled so that High's median is as given; moves of the tier:
//
//     High's median, ms     39    40    41    42    43    45
//     without               1     36    40    52    52    52
//     20 s                  1     36    40    12    12    12
//     60 s                  1     30    12    12    12    12
//
// 20 s lies between the two kinds of stay there. From 42 ms High is up for 2
// to 16 s at a time. At 40 and 41 it is up for 29 s or more, which the rule
// leaves as it was. Longer is dearer than it looks, because the cooldown takes
// most of a minute of every light stretch: over 48 rhythms of a light and a
// heavy view in turn High was flown 32 % of the time without the rule, 31 at
// 20 s, 24 at 45 and 20 at 60. A tier up for less than this after a minute's
// wait is flown less than a quarter of the time, which is what is lost where
// the rule is wrong. Proposed (2026-12-20).
export const WITNESS_CLIMB_LASTS_MS = 20000.0;
// How long witness may miss the rate in flight before its tier is left
// (viewer/autotier.js _witnessMisses). The probe judged it at the opening view
// only, and another view of the same field can cost several times that one.
// Above the cheapest tier the tier below is flown then
// (WITNESS_STEP_DOWN_MISS). At the cheapest (WITNESS_HOLDS_RATE_MS) there is
// none, and the governor says so (viewer/witnessing.js
// refuseWitness): in a mode that picks the renderer the rest of the field is
// then glimpse's. In seconds of flight, with no window between that was
// good enough. Longer than the one window a tier is judged by on trial,
// because it changes a picture that was settled. Chosen, not measured.
export const WITNESS_MISSES_RATE_SECONDS = 6.0;

// Ceiling on the timestep the camera, bird and recorder integrate over, so a
// stall (a tab in the background, a shader compile) does not fling the camera
// across the domain. It is NOT the clock the FPS readout uses.
export const MAX_SIM_TIMESTEP = 0.1;

// --- camera and flight ---------------------------------------------------

export const DEFAULT_CAMERA = {
  position: [0.0, 0.0, -0.999],   // relative coords; see cameraWorldOrigin
  azimuth: 0.0,
  elevation: 35.0,
  fov: 100.0,
};
export const FOV_LIMITS = [30.0, 110.0];
export const MOUSE_SENS = 0.12;             // degrees per pixel
export const DEFAULT_SPEED = 1500.0;        // m/s
export const SPEED_LIMITS = [0.5, 5000.0];
export const SPEED_WHEEL_FACTOR = 1.25;     // per notch
// Flight is anisotropic: Space and Shift climb at half the ground speed.
// Once W stopped carrying the view's vertical component, altitude became a
// control of its own, and the domain is far wider than it is tall — a speed
// that crosses it laterally in a reasonable time overshoots vertically.
export const VERTICAL_SPEED_FRACTION = 0.5;
export const ELEVATION_LIMITS = [-89.0, 89.0];
// How close to the sea the camera — and so the bird, which flies off it and
// has no floor of its own — may get. It is
// 1.25 ocean FIF outer scales and better than ten times the surface's
// own peak-to-trough, so nothing here is about clipping through a wave: it is
// how low you are allowed to fly, and lower is better flying.
export const OCEAN_FLOOR_MARGIN_M = 12.5;

// --- sun ------------------------------------------------------------------

export const SUN_PRESETS = [
  { name: "midday", azimuth: 180.0, elevation: 75.0 },
  { name: "golden hour", azimuth: 255.0, elevation: 12.0 },
  { name: "sunset", azimuth: 270.0, elevation: 0.5 },
];
// A periodic light march exits only through the domain top, so a sun at or
// below the horizon has nowhere to go — the packers raise rather than
// render something wrong. The slider stops here instead.
export const MIN_SUN_ELEVATION_DEG = 0.5;

export const COMPASS_EDGES = [
  [22.5, "N"], [67.5, "NE"], [112.5, "E"], [157.5, "SE"],
  [202.5, "S"], [247.5, "SW"], [292.5, "W"], [337.5, "NW"],
];

// --- capture --------------------------------------------------------------

// A capture's spp is not its own constant or slider: it is the chosen
// tier's parkedFrames, exactly what
// a parked view at that tier settles at. The Advanced
// panel's override slider runs over this range.
export const PARKED_SPP_LIMITS = [4, 64];
// Accumulated frames at the top of the ladder, with the scene unchanged,
// after which the live loop stops marching.
//
// A held view and a still are the same picture, but they do not cost the
// same. A capture is a thing you asked for and wait on; a held
// view is what happens every time you stop for a moment, and on a slow machine
// 64 marches at the top rung is several seconds of saturated GPU that you then
// have to fly out of — every one of those frames is already submitted when you
// touch a key, and the tail of one is the lag (see docs/soar-bugs.md and the
// note in Renderer.holdTick). The returns are also long gone by then: the
// noise a march removes falls as 1/sqrt(n), so 8 -> 32 halves it and 32 -> 64
// takes another 30%, on top of a picture that is already jitter-averaged.
//
// So parking stops where the returns stop, sooner on the tiers that can
// least afford not to.
// Per tier: QUALITY_PRESETS[tier].parkedFrames.

// Which picture a held view settles to.
//
//   "live"  — the ladder never climbs: what you see when you stop is what you
//             saw while moving, just cleaner (it still accumulates to the cap
//             above, and still parks and sleeps once it gets there).
//   "still" — the hold ladder, climbing toward High sampling whatever tier
//             flew you here. What flying does, and the default.
//
// Live exists because of what the Quality panel is FOR. Every control in it
// changes how the view is drawn while you move, and under "still" every one
// of them would be invisible there: the panel is open, the camera is not
// moving, so the ladder has already converged the view to High's sampling
// and the tier buttons do nothing you can see. Live holds the flight picture
// still so the controls have something to act on, and it lasts exactly as
// long as the panel is open — close it and stills come back.
export const HOLD_MODES = ["live", "still"];
export const DEFAULT_HOLD_MODE = "still";
// What the Quality panel opens showing, remembered for the session.
export const DEFAULT_QUALITY_PREVIEW = "live";
export const CAPTURE_SIZE_PRESETS = [
  ["1280 x 720", [1280, 720]],
  ["2K", [1920, 1080]],
  ["4K", [3840, 2160]],
];
export const DEFAULT_VIDEO_FPS = 60.0;
export const VIDEO_FPS_LIMITS = [12.0, 120.0];

// Samples per pixel the behold command asks for. Noise falls as one over the
// square root: each of these is half as noisy as the one before.
export const BEHOLD_SPP_CHOICES = [64, 256, 1024, 4096];
export const DEFAULT_BEHOLD_SPP = 1024;

// --- extinction (optical_depth.py) ---------------------------------------
//
// sigma = k * q * rho_air(z), with q in g/kg, k the species' mass extinction
// coefficient in m^2/g (below) and the result in m^-1. The atmosphere is a
// fixed isothermal profile, not the field's own.

export const AIR_R = 287.05;             // J/kg/K
export const AIR_T = 280.0;              // K
export const AIR_SCALE_HEIGHT_M = 7000.0;
export const AIR_P0 = 101300.0;          // Pa
export const RE_LIQUID_UM = 10.0;
export const RE_ICE_UM = 30.0;
// An ice field whose global maximum is below this is treated as no ice at all.
export const ICE_NEGLIGIBLE_G_KG = 1e-6;

// --- mass extinction --------------------------------------------------------
//
// One pair of coefficients for the whole toolkit, the same as
// cloudyview/optical_depth.py: the extinction the march reads, the ice
// fraction, and the column optical depth of the minimap all use them, so a
// field loaded here is the field glimpse renders.

// Liquid, tau = 1.5 * LWP / r_e_um: geometric optics, Q_ext = 2 exactly.
// Petty (2006), "A First Course in Atmospheric Radiation", 2nd ed., Eq. 7.86.
export const TAU_PER_LWP_UM = 1.5;       // m^2 um / g

// Ice, tau = IWP * (a + b / r_e_um): Ebert & Curry (1992), JGR 97(D4),
// 3831-3836, doi:10.1029/91JD02472, Table 2 band 1 (0.25-0.7 um), used
// exactly. It is fitted to real, nonspherical ice cloud, whose area per unit
// mass exceeds a sphere's: the geometric-optics sphere at bulk ice density
// gives 0.0545 m^2/g at 30 um, 1.55 times less.
export const EC92_BAND1_A = 3.448e-3;    // m^2 / g
export const EC92_BAND1_B = 2.431;       // m^2 um / g

export const SIGMA_LIQUID_PREFACTOR = TAU_PER_LWP_UM / RE_LIQUID_UM;  // 0.15 m^2/g
export const SIGMA_ICE_PREFACTOR =
  EC92_BAND1_A + EC92_BAND1_B / RE_ICE_UM;                   // 0.0845 m^2/g

// Conservative-scattering two-stream reflectance, A = tau / (tau + 2/(1-g)).
// Exactly Eq. 5.51 of Bohren & Clothiaux (2006), "Fundamentals of
// Atmospheric Radiation".
// Unlike beam opacity it keeps contrast from cirrus (tau ~ 1) all the way to
// deep cores (tau ~ 100), which is the whole point of the map.
export const TWO_STREAM_G = 0.85;
export const TWO_STREAM_DENOM = 2.0 / (1.0 - TWO_STREAM_G);   // 13.33...

// --- minimap layout ---------------------------------------------------------

export const MAP_HEIGHT_FRAC = 0.22;
export const MAP_MAX_WIDTH_FRAC = 0.34;
export const MAP_MARGIN_FRAC = 0.025;
export const MAP_OPACITY = 0.74;
// The same ramp peek uses, so a peek PNG and the corner of the
// flight view read as the same picture — and the same one turbulon-analysis
// plots albedo fields with, so a paper figure does too. Deep ocean blue at
// clear sky through to white at albedo 1, monotone in lightness: the stops
// are what make it read as cloud over water instead of as a two-colour map,
// which is why this is a ramp and not a single blue lerped to white.
//
// Kept byte-for-byte with cloudyview/image.py's `cloud_colors` by
// tests/app/test_map_ramp_parity.py, because a comment saying "the same ramp" is
// exactly what stops being true.
export const MAP_CLOUD_RAMP = [
  [0.00, [0x06 / 255, 0x1a / 255, 0x3c / 255]],
  [0.18, [0x12 / 255, 0x3f / 255, 0x74 / 255]],
  [0.38, [0x2f / 255, 0x74 / 255, 0xac / 255]],
  [0.60, [0x79 / 255, 0xb0 / 255, 0xd6 / 255]],
  [0.80, [0xc6 / 255, 0xdd / 255, 0xee / 255]],
  [1.00, [1.0, 1.0, 1.0]],
];
// Clear sky, i.e. the bottom of that ramp. The HUD draws its halos and rims
// against it.
export const MAP_SKY_BLUE = MAP_CLOUD_RAMP[0][1];

// The night city's map, which is a different picture of a different thing:
// mean building height per block, over the city tile rather than the cloud
// field. Two stops, not a ramp — an unbuilt block and a megatower roof —
// because what the map has to carry is where the towers are, and a six-stop
// ramp on a fractal height field reads as noise. Dark ink to sodium: the
// colours the scene itself is lit in, so the map looks like the view out of
// the window, and the MAP_ACCENT marker sits on top of both.
export const MAP_CITY_GROUND = [0x0a / 255, 0x0c / 255, 0x14 / 255];
export const MAP_CITY_ROOF = [0xf2 / 255, 0xcf / 255, 0x9a / 255];

// The overlay drawn ON the map — camera dot, field-of-view rays, nest
// footprint. One warm colour against a blue-to-white field, and the same
// value as the chrome's --hot and the landing page's --amber, so the marker
// belongs to the app rather than to the picture. Not red, which reads as an
// error state and clashes with the cloud ramp at both ends.
export const MAP_ACCENT = [0xe8 / 255, 0x83 / 255, 0x4a / 255];
