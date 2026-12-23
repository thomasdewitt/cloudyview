// What the cloud is made of, droplets, ice and rain, by their shares of the
// extinction; and the false-colour view of the ice's share (u.ice_mode), in which
// cloud keeps its brightness and takes its hue from it, over a green sky and sea.
// Cloud mirrored in the sea is green with it: the table of what the sea mirrors
// (lightmarch/seasky.wgsl) is made once, whether or not the view is on.

// The three kinds, in the order of their phase tables, and of the columns of the
// matrices that hold a value of each: times the shares, such a matrix is the
// value of the mixture.
const KIND_DROPLETS: u32 = 0u;
const KIND_ICE: u32 = 1u;
const KIND_RAIN: u32 = 2u;
const ALL_DROPLETS: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);

// The kinds' shares of the extinction at a world point, which sum to 1, from
// the outer level's grid: the texture has the ice's and the rain's.
// The outer box covers any nest, so one texture serves both levels.
// Coordinates as in sample_sun_places: lateral wrap in a periodic domain,
// clamp on the vertical, and no edge taper (a share is not extinction,
// and ramping it to zero at the boundary would colour the domain's edge as
// liquid).
//
// One value covers `per` of the field's voxels along each axis, counted from
// the field's origin (cloudyview/ice_share.py: 2, the last block of an odd
// axis partial; 1 for a share at the field's own resolution). `per` is
// ceil(voxels / values), which is that whole number for both and for the
// 1-texel stand-in, so the position is measured on the FIELD's grid
// (u.field_dims, and on uneven levels its levels) and divided by it, never
// on the shares' own dims: 495 levels are 248 values, and 495 / 248 is
// not 2.
fn kinds_at(p: vec3<f32>) -> vec3<f32> {
    let q = wrap_to_domain(p);
    let tex_dims = vec3<f32>(textureDimensions(kind_shares, 0));
    let field = u.field_dims;
    let per = ceil(field / vec3<f32>(tex_dims.z, tex_dims.y, tex_dims.x));
    var data_g = (((q - u.bmin) / (u.bmax - u.bmin)) * field) / per - 0.5;
    if (UNEVEN_LEVELS) {
        data_g.z = (level_frac_z(q.z) * field.z) / per.z - 0.5;
    }
    let tex_coord = vec3<f32>(
        data_g.z + 0.5,
        data_g.y + 0.5,
        data_g.x + 0.5
    ) / tex_dims;
    var shares: vec2<f32>;
    if (PERIODIC_DOMAIN) {
        shares = textureSampleLevel(kind_shares, vol_wrap_samp, tex_coord, 0.0).rg;
    } else {
        shares = textureSampleLevel(kind_shares, vol_samp, tex_coord, 0.0).rg;
    }
    shares = clamp(shares, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec3<f32>(max(1.0 - shares.x - shares.y, 0.0), shares);
}

// One kind drawn by the shares, by a uniform draw in [0, 1).
fn kind_drawn(shares: vec3<f32>, draw: f32) -> u32 {
    if (draw < shares.y) {
        return KIND_ICE;
    }
    return select(KIND_DROPLETS, KIND_RAIN, draw < shares.y + shares.z);
}

// The shares where all is of one kind.
fn kind_alone(kind: u32) -> vec3<f32> {
    return vec3<f32>(vec3<u32>(kind) == vec3<u32>(KIND_DROPLETS, KIND_ICE, KIND_RAIN));
}

// The false-colour ramp: liquid crimson, ice cyan, mixed phase through
// violet. It is normalized to a maximum component of ~1 and not to unit
// luminance: dividing by a deep red's luminance drives the red channel far
// past the tone curve's shoulder, and it displays as pink. Red therefore
// reads darker than cyan.
fn ice_tint(f_in: f32) -> vec3<f32> {
    let f = clamp(f_in, 0.0, 1.0);
    // Chosen for the displayed colour: the tone map's gamma lifts weak
    // channels, so the linear palette is deeper than the hue it lands on.
    let c_liquid = vec3<f32>(1.00, 0.010, 0.030);
    let c_mixed  = vec3<f32>(0.60, 0.015, 1.00);
    let c_ice    = vec3<f32>(0.010, 0.85, 1.00);
    return mix(mix(c_liquid, c_mixed, smoothstep(0.0, 0.5, f)),
               c_ice, smoothstep(0.5, 1.0, f));
}

const ICE_LUM: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722); // Rec. 709

// The view's green: what the whole picture is tinted with, the clouds' own hue
// being given over it (ice_hue), so that sky, sea and air come out green.
const ICE_GREEN: vec3<f32> = vec3<f32>(0.20, 0.65, 0.18);

// The light x of a bit of cloud whose ice share is `ice`, in the view: its
// luminance on the share's hue, before the green.
fn ice_hue(x: vec3<f32>, ice: f32) -> vec3<f32> {
    return dot(x, ICE_LUM) * ice_tint(ice) / ICE_GREEN;
}

// The view's picture: the green on what the march gathered.
fn ice_picture(radiance: vec3<f32>) -> vec3<f32> {
    return radiance * ICE_GREEN;
}
