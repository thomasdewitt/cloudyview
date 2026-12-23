// What every module of the renderers shares: the scene as the host hands it over.
//
// A module a host compiles is one of manifest.json's programs: the shared files
// (its `core`, this one first), then the program's own, behind a header of
// compile-time switches the host writes:
//
//     const PERIODIC_DOMAIN: bool   the field tiles in x and y
//     const NESTED: bool            a second, finer field sits inside the first
//     const CITY: bool              it is night, and the city stands under the
//                                   clouds, not the sea
//     const TONE_MAP: bool          false returns linear radiance, not an image
//     const MOTION_GUIDE: bool      the march also returns where along the ray
//                                   its picture came from (guide.wgsl), for a
//                                   host that reprojects its history
//     const UNEVEN_LEVELS: bool     a level's heights are uneven: heights
//                                   become data coordinates through its
//                                   height table (bindings 9 and 10;
//                                   volume.wgsl level_coord_z), not along
//                                   a straight line through the box
//     const FIELD_BRICKS: bool      the outer field is stored as its bricks
//                                   that hold cloud: binding 1 is their
//                                   atlas and binding 11 says where each is
//                                   (fieldbricks.wgsl). Without it binding 1
//                                   holds every voxel
//     const DIRECT_TAU: bool        the march marches to the sun from
//                                   every point, for a picture to hold the
//                                   grid of that depth to
//                                   (lightmarch/sun.wgsl lm_tau_sun)
//
// They are constants rather than uniforms so that the branch not taken costs
// nothing: every `if` on one folds away when the module is compiled.
//
// Conventions:
// - World space is absolute metres, +x east, +y north, +z up.
// - The volume's box is cell-edge aligned (half a cell beyond the outermost
//   cell centres). Along z a cell is a level's layer, half-way to its
//   neighbours, and the levels may be unevenly spaced (UNEVEN_LEVELS).
// - The field is extinction sigma (m^-1); tau is optical depth; radiance is
//   linear RGB until tone_map.
// - The field of view is horizontal; pixel row 0 is the top of the image.
// - The density texture is uploaded with width = nz, height = ny, depth = nx,
//   so an (nx, ny, nz) C-order array uploads as it lies in memory. Normalized
//   sample coordinates are therefore (z, y, x); see sample_level.
//
// This file: one uniform block and the textures of group 0, shared by every
// pass; group 1 holds the per-frame targets of the city's passes, which are
// sized to the frame.
//
// The hosts fill the block as rows of four floats, numbered from 0, and the
// JavaScript and Python hosts must fill it identically. The whole block is also
// the browser's scene key: a change in any row restarts the accumulation, except
// the sampling state (frame_index, subpixel_jitter, jitter_scale). That is why
// a slot the shader never reads is packed.

struct Uniforms {
    // Row 0. The camera's position (m) and tan(horizontal field of view / 2).
    cam_origin: vec3<f32>,
    tan_half_fov: f32,
    // Row 1. Unit forward, and the image's aspect (width / height).
    cam_forward: vec3<f32>,
    aspect: f32,
    // Row 2. Unit right, and the exposure: the factor on radiance ahead of
    // the tone curve.
    cam_right: vec3<f32>,
    exposure: f32,
    // Row 3. Unit up, and the extinction (m^-1) of the night's air, the same
    // at every height (city/nightsky.wgsl). Zero by day, whose air is the
    // light's own (lightmarch/params.wgsl).
    cam_up: vec3<f32>,
    haze: f32,
    // Row 4. Unit direction toward the sun (the moon under CITY), and this
    // frame's index in the accumulation, which every stratified stream is
    // indexed by (math.wgsl).
    sun_dir: vec3<f32>,
    frame_index: f32,
    // Rows 5-6. The volume's box (m). Then the slot the shader does not read:
    // 1.0 when the domain is periodic, the host's copy of the PERIODIC_DOMAIN
    // switch, so that changing one changes the scene key. And 1.0 when the
    // picture this draw goes into is tone mapped, 0.0 when it is linear
    // radiance: the host's copy of the TONE_MAP switch, for the passes
    // compiled once for both (the city's surfaces; city_picture_shown).
    bmin: vec3<f32>,
    periodic_flag: f32,
    bmax: vec3<f32>,
    tone_mapped: f32,
    // Rows 7-8. The nest's box (m; NESTED), and two slots left over.
    nest_bmin: vec3<f32>,
    nest_bmax: vec3<f32>,
    // Row 9. The RGB reflectance of the water body (zero under CITY), and
    // the surface's z (m): sea level, or the city's ground.
    water_reflectance: vec3<f32>,
    surface_z: f32,
    // Row 10. The surface tile (the sea's wave normals, or the city's tile):
    // its cell size (m), its extent (m), whether the surface is drawn (0.0
    // or 1.0), and its highest mip level.
    tile_cell: f32,
    tile_extent: f32,
    surface_enabled: f32,
    tile_max_lod: f32,
    // Row 11. surface_offset (m) is where the surface tile's origin sits in
    // the world in this frame, folded into [0, tile extent). The
    // water-normal lookups read the tile at (world - offset), and the city
    // builds its whole frame from it (city_camera_origin). The hosts write
    // the camera's own phase within the tile, cam.xy - surface position, so
    // that folding the camera back by a cloud period moves the offset with
    // it and the surface does not jump. Only the offset modulo the tile can
    // matter, because everything drawn on the surface is periodic in the
    // tile. A scene whose surface is fixed in the world writes its static
    // offset, which for the sea is exactly 0.0. scene_clock is the scene's
    // time (s; scene_time). lens_dt is the time step of the lens-water
    // state (s), read by fs_lens_state only and 0 in every other pass.
    surface_offset: vec2<f32>,
    scene_clock: f32,
    lens_dt: f32,
    // Row 12. The image size (px); the sub-pixel camera-ray jitter enable
    // (0.0 or 1.0); and the jitter amplitude in [0, 1], a scale on it.
    image_width: f32,
    image_height: f32,
    subpixel_jitter: f32,
    jitter_scale: f32,
    // Row 13. The tone map: the white point (the exposed radiance that
    // displays as 1.0), the gamma (the display value is the tone curve
    // raised to 1 / gamma), and the contrast about mid-grey (1.0 =
    // identity). Then ice_mode (0.0 or 1.0), the ice-detection view
    // (ice.wgsl).
    white_point: f32,
    gamma: f32,
    contrast: f32,
    ice_mode: f32,
    // Row 14. filter_footprint, the width of the footprint a surface
    // filters its texture over, in march pixels (filter_pixel_angle): 1.0,
    // or the size of a history pixel in march pixels where a host
    // reconstructs the picture on a finer grid than it marches. Then the
    // city's three, zero by day: city_lod_tan, the tangent of the angle its
    // detail is resolved at where a pixel's is less (lod_pixel_angle);
    // roof_density, a factor on the rooftop clutter probabilities (1 = as
    // tuned); and steam_live, 1.0 when the steam is drawn after the
    // accumulation rather than into it (city_steam_live).
    filter_footprint: f32,
    city_lod_tan: f32,
    roof_density: f32,
    steam_live: f32,
    // Row 15. The outer field's size in voxels, (nx, ny, nz), as floats,
    // from the host that holds the field's textures. The shader reads the
    // field's size here and never from binding 1, whose size under
    // FIELD_BRICKS is the atlas's. Then how many pixels apart, each way, the
    // rays of the city's cloud layer are (city/cloudlayer.wgsl); 0 by day.
    field_dims: vec3<f32>,
    cloud_stride: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// The outer level's extinction field (m^-1). r32float or filterable r16float;
// either reads as texture_3d<f32>, and both levels share one format. Under
// FIELD_BRICKS it is the atlas of the field's bricks (fieldbricks.wgsl
// says how they lie in it), and its size is the atlas's: the field's is
// u.field_dims.
@group(0) @binding(1) var vol: texture_3d<f32>;
// Trilinear, clamp-to-edge on all three axes.
@group(0) @binding(2) var vol_samp: sampler;
// The surface tile: the sea's wave normals under the ocean, the city's tile
// under CITY.
@group(0) @binding(3) var ocean_normals: texture_2d<f32>;
// Repeat-wrapping trilinear sampler for binding 3.
@group(0) @binding(4) var ocean_samp: sampler;
// The finer nested level. Always bound (a 1x1x1 zero texture when there is
// no nest) so one bind-group layout serves both cases.
@group(0) @binding(5) var nest_vol: texture_3d<f32>;
// The periodic way to read a volume texture: repeat on the two lateral
// texture axes (depth indexes field x, height indexes field y), clamp on the
// vertical (width). See sample_level.
@group(0) @binding(6) var vol_wrap_samp: sampler;
// The grid of the optical depth toward the sun over the outer box
// (sample_sun_grid). Always bound: a 1x1x1 zero texture while it is being
// filled.
@group(0) @binding(7) var light_tau: texture_3d<f32>;
// The ice fraction of extinction, sigma_ice / (sigma_liq + sigma_ice), one
// value per block of the outer level's voxels, laid out as a field is (z
// fastest); ice.wgsl ice_fraction_at reads it. Always bound: a 1x1x1 zero
// texture when the field has no ice variable.
@group(0) @binding(8) var ice_frac: texture_3d<f32>;
// The heights of the levels, where they are uneven: the outer level's
// height table and the nest's (cloudyview/levels.py height_table says what
// they hold; volume.wgsl level_coord_z reads them). rgba32float, read with
// textureLoad. Always bound: 1x1 stand-ins, never read, without
// UNEVEN_LEVELS.
@group(0) @binding(9) var level_z: texture_2d<f32>;
@group(0) @binding(10) var nest_level_z: texture_2d<f32>;
// Under FIELD_BRICKS, where each brick of the outer field is in the atlas
// (binding 1), as fieldbricks.wgsl reads it. Always bound: a 1x1x1 texture,
// never read, without FIELD_BRICKS.
@group(0) @binding(11) var field_brick_index: texture_3d<u32>;

// Group 1 holds what is sized to the frame, apart from the scene resources
// of group 0. These three are the city's picture's, each pass being given a 1x1
// stand-in for one it does not use; its own passes read each other's targets at
// the bindings from 3 on (city/hits.wgsl).
//
// Binding 0: the opaque surface under the clouds as the surface passes left it
// for this frame, (radiance, t) per render pixel, with t = 1e30 on a miss.
@group(1) @binding(0) var surface_buf: texture_2d<f32>;
// Binding 1: what a pass continues: the previous lens state (fs_lens_state),
// the accumulated image (fs_steam_live).
@group(1) @binding(1) var surface_plain: texture_2d<f32>;
// Binding 2, the veil: one semi-transparent layer per pixel in front of the
// surface (the steam), as its own pass left it: premultiplied in-scattered
// radiance, opacity, and the depth it is composited at (city/veil.wgsl).
@group(1) @binding(2) var veil_buf: texture_2d<u32>;

// The scene clock (s, u.scene_clock). Anything in the scene that moves reads the
// time here (the city's steam). The hosts pack 0 for a surface where nothing
// moves (the sea).
fn scene_time() -> f32 {
    return u.scene_clock;
}
