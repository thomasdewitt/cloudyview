// A field stored as its bricks that hold cloud: one read of it.
//
// The field is cut into bricks of FIELD_BRICK_VOXELS voxels a side, counted
// from voxel 0. A stored brick holds its own voxels and the next voxel
// beyond its high face on each axis, FIELD_BRICK_VOXELS + 1 a side, so both
// corners of every trilinear read whose lower corner is in the brick lie
// inside it and the card's own filtering does the read. Beyond the field's
// last voxel that next voxel is voxel 0 again along x and y and the last
// level again along z. A brick in which every stored voxel is zero is not
// stored, and reads as zero.
//
// Here alone, and not in volume.wgsl, because the flyers' shaders
// (web/soar/bird.wgsl, dart.wgsl) are modules of their own that include this
// file too. It reads three names its module must bind: `vol` the atlas,
// `vol_samp` a trilinear clamp-to-edge sampler, and `field_brick_index` the
// r32uint index, one texel a brick, both textures in the field's
// transposition (width along z, height y, depth x).

// Voxels along a brick's side.
const FIELD_BRICK_VOXELS: i32 = 16;
// The index's entry for a brick that is not stored. Any other entry is the
// brick's place in the atlas counted in bricks, x | y << 10 | z << 20.
const FIELD_BRICK_EMPTY: u32 = 0xFFFFFFFFu;

// The trilinear value at data coordinate `g` (x, y, z), voxel i's centre at
// i: in [0, n) along an axis that tiles, in [0, n - 1] along one that does
// not.
fn field_bricks_at(g: vec3<f32>) -> f32 {
    let side = f32(FIELD_BRICK_VOXELS);
    let b = floor(g / side);
    let e = textureLoad(field_brick_index,
                        vec3<i32>(i32(b.z), i32(b.y), i32(b.x)), 0).r;
    if (e == FIELD_BRICK_EMPTY) {
        return 0.0;
    }
    let slot = vec3<f32>(f32(e & 1023u), f32((e >> 10u) & 1023u),
                         f32((e >> 20u) & 1023u));
    let a = slot * (side + 1.0) + (g - b * side) + 0.5;
    let atlas = vec3<f32>(textureDimensions(vol, 0));
    return textureSampleLevel(vol, vol_samp,
                              vec3<f32>(a.z, a.y, a.x) / atlas, 0.0).r;
}
