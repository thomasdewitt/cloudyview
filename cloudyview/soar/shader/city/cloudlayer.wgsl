// The clouds over the night city, marched for some of the pixels.
//
// A city is all edges and lights, and looks its resolution; a cloud is
// smooth over a few pixels, and a ray through one costs many times what the
// city under it does. So a tier that cannot march a ray for every pixel
// traces the city for all of them, marches the cloud for one pixel of every
// u.cloud_stride squared (fs_clouds), and draws the picture from the two
// (fs_over_clouds).
//
// A marched pixel's cloud is exactly what fs_main would have composited
// there. Which pixel of its square is marched changes from frame to frame, so
// over a few frames every pixel has had its own ray. In between, a pixel
// takes the cloud of the four marched ones about it, and of those the ones
// whose cloud ends where its own does: on a tower that stands into the cloud
// it must not take the cloud of the sky beside it, and the other way round.

// The layer, one texel a marched pixel: the cloud's light and opacity as four
// half floats, the guide's moments (march.wgsl MarchOut) as two, and where
// the ray's stretch of cloud ends (m).
@group(1) @binding(7) var cloud_layer: texture_2d<u32>;

// The pixel that texel q of the layer is marched for.
fn cloud_layer_pixel(q: vec2<i32>, stride: i32) -> vec2<i32> {
    // The place in the square, by the frame: the R2 sequence, which in any
    // few frames in a row covers it about evenly.
    let at = fract(vec2<f32>(0.5) + u.frame_index
                   * vec2<f32>(0.7548776662466927, 0.5698402909980532));
    let last = vec2<i32>(textureDimensions(surface_buf, 0)) - vec2<i32>(1);
    return min(q * stride + vec2<i32>(at * f32(stride)), last);
}

// Where the cloud on a ray begins and ends: its stretch of the volume, as far
// as the city. Empty (x >= y) where the city is nearer than any cloud.
fn cloud_stretch(dir: vec3<f32>, t_city: f32) -> vec2<f32> {
    let span = march_span(dir);
    return vec2<f32>(span.x, min(span.y, t_city));
}

@fragment
fn fs_clouds(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<u32> {
    let px = cloud_layer_pixel(vec2<i32>(frag_pos.xy), i32(u.cloud_stride));
    let at = vec4<f32>(vec2<f32>(px) + vec2<f32>(0.5), frag_pos.zw);
    let end = cloud_stretch(camera_ray(at).dir,
                            textureLoad(surface_buf, px, 0).w).y;
    let m = march(at, true);
    return vec4<u32>(pack2x16float(m.color.rg), pack2x16float(m.color.ba),
                     pack2x16float(m.guide.xy), bitcast<u32>(end));
}

struct CloudLayer {
    rgb: vec3<f32>,
    opacity: f32,
    moments: vec2<f32>,
}

// How unlike two ends of a stretch of cloud are taken to be: a ratio of
// 1 + CLOUD_END_LIKE counts half.
const CLOUD_END_LIKE: f32 = 0.05;

// The layer at pixel px, whose own stretch of cloud ends at `end`.
fn cloud_layer_at(px: vec2<i32>, end: f32) -> CloudLayer {
    let stride = i32(u.cloud_stride);
    let last = vec2<i32>(textureDimensions(cloud_layer, 0)) - vec2<i32>(1);
    let first = cloud_layer_pixel(vec2<i32>(0), stride);
    let f = vec2<f32>(px - first) / f32(stride);
    let q0 = vec2<i32>(floor(f));
    let w1 = f - vec2<f32>(q0);
    var out = CloudLayer(vec3<f32>(0.0), 0.0, vec2<f32>(0.0));
    var total = 0.0;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let b = mix(vec2<f32>(1.0) - w1, w1, vec2<f32>(o));
        let s = textureLoad(cloud_layer,
                            clamp(q0 + o, vec2<i32>(0), last), 0);
        // @domain: a ratio of two distances, each at least a metre
        let apart = log(max(bitcast<f32>(s.w), 1.0) / max(end, 1.0))
                    / CLOUD_END_LIKE;
        // Never quite zero: a pixel none of the four is like takes the
        // likest.
        let w = (b.x * b.y + 1e-5) / (1.0 + apart * apart * apart * apart);
        let ba = unpack2x16float(s.y);
        out.rgb = out.rgb + w * vec3<f32>(unpack2x16float(s.x), ba.x);
        out.opacity = out.opacity + w * ba.y;
        out.moments = out.moments + w * unpack2x16float(s.z);
        total = total + w;
    }
    out.rgb = out.rgb / total;
    out.opacity = out.opacity / total;
    out.moments = out.moments / total;
    return out;
}

// The picture: what fs_main writes, with the cloud from the layer.
@fragment
fn fs_over_clouds(@builtin(position) frag_pos: vec4<f32>) -> MarchOut {
    let px = vec2<i32>(frag_pos.xy);
    let dir = camera_ray(frag_pos).dir;
    let city = textureLoad(surface_buf, px, 0);
    let veil = veil_unpack(textureLoad(veil_buf, px, 0));
    let stretch = cloud_stretch(dir, city.w);
    var cloud = CloudLayer(vec3<f32>(0.0), 0.0, vec2<f32>(0.0));
    if (stretch.x < stretch.y) {
        cloud = cloud_layer_at(px, stretch.y);
    }
    let trans = clamp(1.0 - cloud.opacity, 0.0, 1.0);
    let hit = city.w < 1e29;

    // The steam stands somewhere along the cloud. In front of it is the
    // share of the cloud's optical depth that its place in the stretch is of
    // the stretch: nearly always none of it, the steam being at the camera's
    // feet and the cloud over the roofs.
    var t_front = trans;
    var front = cloud.rgb;
    if (veil.t < stretch.y) {
        // @domain: trans is clamped to [0, 1], the power likewise
        t_front = pow(trans, clamp((veil.t - stretch.x)
                                   / max(stretch.y - stretch.x, 1e-3),
                                   0.0, 1.0));
        front = cloud.rgb * ((1.0 - t_front) / max(cloud.opacity, 1e-6));
    }
    let behind = select(night_sky_radiance(dir, u.sun_dir), city.rgb, hit);
    var veil_trans = 1.0;
    var veil_rgb = vec3<f32>(0.0);
    if (veil.t < city.w) {
        veil_trans = veil.trans;
        veil_rgb = veil.rgb;
    }
    let col = front + t_front * veil_rgb
              + veil_trans * (cloud.rgb - front + trans * behind);

    var out: MarchOut;
    out.guide = vec4<f32>(0.0);
    if (MOTION_GUIDE) {
        let rho = guide_rho(city.w);
        let w = select(0.0, trans, hit);
        out.guide = vec4<f32>(cloud.moments + w * vec2<f32>(rho, rho * rho),
                              cloud.opacity + w, 0.0);
    }
    if (!TONE_MAP) {
        out.color = vec4<f32>(col, 1.0);
        return out;
    }
    out.color = vec4<f32>(tone_map(col, u.exposure, u.gamma),
                          select(1.0, t_front, city_steam_live()));
    return out;
}
