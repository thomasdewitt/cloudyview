// What the march of the picture returns: the sample, and the motion guide.

// `color` is the sample of the image. `guide` says
// where along the ray that sample came from, for a host that carries its
// picture from one camera to the next (MOTION_GUIDE; all zero without it).
//
// A pixel of a cloud has no one depth: its light comes from every step that
// added to it. What a change of camera position does to the pixel is, to
// first order in the displacement, each contribution moving across the
// screen in proportion to its inverse distance. So the guide holds the first
// two moments of inverse distance over the contributions, each weighted by
// the opacity it added, w = transmittance before it * (1 - its attenuation):
//
//   guide.x   sum of w / t          t in units of GUIDE_UNIT_M
//   guide.y   sum of w / t^2
//   guide.z   sum of w              the opacity of everything but the sky
//
// The cloud steps, the water and the city are contributions; the sky is at
// infinity and adds nothing. x / z is then the mean inverse distance of what
// the pixel shows, which moves its history, and y / z - (x / z)^2 its
// variance: how far one motion is from fitting all of it, which says how
// long that history can be kept.
struct MarchOut {
    @location(0) color: vec4<f32>,
    @location(1) guide: vec4<f32>,
}
// The guide's unit of distance (m), and the distance below which a
// contribution counts as being at it (m). They are chosen for the half
// floats the guide is stored in: from a wall 2 m away to a cloud 100 km
// away the inverse distance runs from 50 to 0.001 and its square from 2500
// to 1e-6, all of which a half float holds. The host's resolve pass uses
// the same unit (reproject.js GUIDE_UNIT_M).
const GUIDE_UNIT_M: f32 = 100.0;
const GUIDE_MIN_T: f32 = 2.0;

// One contribution's inverse distance, in 1 / GUIDE_UNIT_M.
fn guide_rho(t: f32) -> f32 {
    return GUIDE_UNIT_M / max(t, GUIDE_MIN_T);
}
