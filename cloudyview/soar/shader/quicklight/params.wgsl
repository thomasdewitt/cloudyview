// The quick light: the light witness's march reads (lightmarch/params.wgsl),
// made without photons, for glimpse. It stands where lightbake.wgsl's does
// and is the same quantities: the scattered flux in each cell of the field,
// the clear air's light by height and direction, the air's coarse grid. The
// optical depth toward the sun is the march's own grid (lm_tau), made first.
//
// Three steps, a file each:
//
//   column.wgsl    The sky without the cloud: the air (molecules and haze)
//                  over the sea is the same in every column, so its light is
//                  a function of height and direction alone, and is solved
//                  there by iteration over the orders of scattering.
//   diffusion.wgsl The light inside the cloud. Thick cloud scatters light so
//                  often that its flux obeys a diffusion equation, which is
//                  solved on a coarse grid of the whole box (the "volume")
//                  by multigrid.
//   gather.wgsl    The light at each cell: from the cell, look out along
//                  a few dozen directions through the volume, adding what the
//                  cloud on the way gives off by the diffusion's answer, and
//                  behind it the sky, the sea or the ground of column.wgsl.
//                  So cloud edges, thin cloud and the gaps between clouds,
//                  where diffusion fails, get their light from what they see.
//
// Similarity. Light scattered by a droplet goes on mostly forward (g = 0.86).
// Scattering with extinction sigma and asymmetry g spreads light as isotropic
// scattering does with sigma' = sigma (1 - omega g), so everything here uses
// sigma', and the light counted as still in the sun's beam is
//     D* = E exp(-tau'), tau' the depth toward the sun in sigma'.
// phi* is the flux that has scattered out of that beam. A light holds all that
// has scattered, so its flux is phi* + D* - D with D = E exp(-tau) the beam
// itself, and lm_even makes the march's even term of it as of a bake's.
//
// By night (CITY) three lights fall on the cloud, each white, of unit strength
// and in a colour channel of its own, and the march gives them their colours
// (city/nightsky.wgsl): in red the moon, the sun here; in green a sky as bright
// in every direction; in blue a floor glowing evenly. There is no air to speak
// of, so the sky and the floor are all that column.wgsl has.
//
// Group 0 is uniforms.wgsl's (the field, the ice, and lm_tau's grid at
// light_tau); group 2 is this program's. Fluxes are in units of ql.flux_scale.

struct QlParams {
    // The volume: the box in even cells, dims.x and dims.y divisible by 2 at
    // every coarser level (ql_levels) but the last. The points averaged per
    // axis in filling a cell.
    dims: vec3<u32>,
    taps: u32,
    // A cell's size (m).
    cell: vec3<f32>,
    first: u32,
    // The extinction (m^-1) diffusion is given in clear air, along x, y, z.
    clear_sigma: vec3<f32>,
    level: u32,
    // The sun above the air, and the fluxes' unit.
    sun_irradiance: vec3<f32>,
    flux_scale: f32,
    // The air, as LmParams has it.
    rayleigh: vec3<f32>,
    rayleigh_height: f32,
    haze_albedo: vec3<f32>,
    haze: f32,
    haze_height: f32,
    haze_g: f32,
    level_dz: f32,
    levels: u32,
    // The cloud: 1 - omega g of each kind (ice.wgsl), the mean over channels.
    liquid_scaled: f32,
    ice_scaled: f32,
    rain_scaled: f32,
    // The march's cells (LmParams): how many, and their side in voxels.
    cell_dims: vec3<u32>,
    cell_voxels: u32,
    // Whether the field has ice or rain; the sea's slopes' mean square (0: a black
    // floor); the first of a slab of field-x planes; the level of the
    // volume a multigrid pass works on.
    mixed: u32,
    sea_alpha2: f32,
    // The air's grid (LmParams): low corner, columns' size, dims, points
    // averaged per level in its profile.
    grid_lo: vec2<f32>,
    grid_cell: vec2<f32>,
    grid_dims: vec3<u32>,
    profile_points: u32,
    // The gather's directions: bands of the vertical cosine times azimuths.
    bands: u32,
    azimuths: u32,
    // Which of the two colours of columns a relaxation sweeps.
    colour: u32,
    // Steps of the gather: a step is this many times its distance.
    reach: f32,
    // How the grid of the optical depth toward the sun lies (LmParams).
    tau_shear: vec2<f32>,
    tau_ring: vec2<f32>,
    tau_past: f32,
    tau_levels: f32,
};

@group(2) @binding(0) var<uniform> ql: QlParams;
// transport.wgsl's phase tables, which nothing here reads.
@group(2) @binding(15) var<storage, read> mc_phase: array<vec4<f32>>;

const QL_MU: u32 = 24u;       // lightbake.wgsl's LB_MU_BINS and LB_PHI_BINS
const QL_PHI: u32 = 16u;
const QL_BINS: u32 = 384u;
const QL_FOUR_PI: f32 = 12.566370614359172;

// The grid of the optical depth toward the sun at p.
fn ql_tau_grid(p: vec3<f32>) -> f32 {
    return sample_sun_grid(p, SunLines(ql.tau_shear, ql.tau_ring, ql.tau_past,
                                       ql.tau_levels));
}

// The air's extinction at height z: the molecules' per channel, the haze's.
fn ql_molecules(z: f32) -> vec3<f32> {
    return ql.rayleigh * exp(-z / ql.rayleigh_height);
}

fn ql_haze(z: f32) -> f32 {
    return ql.haze * exp(-z / ql.haze_height);
}

fn ql_air_tau(z0: f32, mu: f32, s: f32) -> vec3<f32> {
    return ql.rayleigh * mc_air_mass(z0, mu, ql.rayleigh_height, s)
         + vec3<f32>(ql.haze * mc_air_mass(z0, mu, ql.haze_height, s));
}

// The sun's beam at height z over ql.flux_scale, through the air alone.
fn ql_beam(z: f32) -> vec3<f32> {
    return ql.sun_irradiance / ql.flux_scale
         * exp(-ql_air_tau(max(z, 0.0), u.sun_dir.z, MC_FAR));
}

// The sun's azimuth as a horizontal unit vector (x with the sun overhead).
fn ql_sun_azimuth() -> vec2<f32> {
    let s = u.sun_dir.xy;
    if (dot(s, s) < 1e-12) {
        return vec2<f32>(1.0, 0.0);
    }
    // @domain: s is longer than 1e-6, checked above
    return normalize(s);
}

// The unit vector of vertical cosine mu and azimuth a from the sun's.
fn ql_direction(mu: f32, a: f32) -> vec3<f32> {
    let s = ql_sun_azimuth();
    let side = sqrt(max(1.0 - mu * mu, 0.0));
    return vec3<f32>(side * (cos(a) * s + sin(a) * vec2<f32>(-s.y, s.x)), mu);
}
