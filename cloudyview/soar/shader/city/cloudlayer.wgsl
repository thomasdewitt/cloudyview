// The clouds over the night city, and the picture of the two.
//
// A city is all edges and lights, and looks its resolution; a cloud is
// smooth over a few pixels, and a ray through one costs many times what the
// city under it does. So the city is traced for every pixel, the cloud is
// marched (fs_clouds) for one pixel of every u.cloud_stride squared, which is
// every pixel at the highest tier and in a still, and the picture is drawn from
// the two (fs_over_clouds).
//
// Which pixel of its square is marched changes from frame to frame, so
// over a few frames every pixel has had its own ray. In between, a pixel
// takes the cloud of the four marched ones about it, and of those the ones
// whose cloud ends where its own does: on a tower that stands into the cloud
// it must not take the cloud of the sky beside it, and the other way round.
//
// The march is witness's and glimpse's own (lightmarch/ray.wgsl), through the
// light of nightsky.wgsl.

// The layer, one texel a marched pixel, eight half floats: the cloud's light;
// its opacity to light that may be scattered a little on the way (the march's
// similarity-scaled cloud), and to light that may not; where the ray's stretch
// of cloud ends (GUIDE_UNIT_M); and the guide's two moments (guide.wgsl).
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
// as the city and as the night's air lets it be seen. Empty (x >= y) where the
// city is nearer than any cloud.
fn cloud_stretch(dir: vec3<f32>, t_city: f32) -> vec2<f32> {
    let span = lm_span(u.cam_origin, dir);
    return vec2<f32>(max(span.x, 0.0),
                     min(span.y, min(t_city, night_air_reach())));
}

@fragment
fn fs_clouds(@builtin(position) frag_pos: vec4<f32>)
        -> @location(0) vec4<u32> {
    let px = cloud_layer_pixel(vec2<i32>(frag_pos.xy), i32(u.cloud_stride));
    let cr = camera_ray(vec4<f32>(vec2<f32>(px) + vec2<f32>(0.5), frag_pos.zw));
    let stretch = cloud_stretch(cr.dir, textureLoad(surface_buf, px, 0).w);
    var carry = LmCarry(vec3<f32>(0.0), vec3<f32>(1.0), vec2<f32>(0.0),
                        vec3<f32>(0.0), 1.0);
    if (stretch.x < stretch.y) {
        let pixel = u32(px.y) * u32(u.image_width) + u32(px.x);
        let draws = LmDraws(pixel, cr.frame_index, cr.frame_index);
        let jitter = lm_lattice(lm_draws_place(draws).x, draws.index,
                                LM_LATTICE_1);
        lm_ray(u.cam_origin, cr.dir, stretch.y, jitter, true, 0.0, &carry);
    }
    let soft = 1.0 - dot(carry.scaled, vec3<f32>(1.0 / 3.0));
    let sharp = 1.0 - exp(-(carry.cloud.x + carry.cloud.y));
    let end = clamp(stretch.y / GUIDE_UNIT_M, 0.0, 6e4);
    return vec4<u32>(pack2x16float(carry.radiance.rg),
                     pack2x16float(vec2<f32>(carry.radiance.b, soft)),
                     pack2x16float(vec2<f32>(sharp, end)),
                     pack2x16float(carry.guide.xy));
}

struct CloudLayer {
    rgb: vec3<f32>,
    soft: f32,
    sharp: f32,
    moments: vec2<f32>,
}

// How unlike two ends of a stretch of cloud are taken to be: a ratio of
// 1 + CLOUD_END_LIKE counts half.
const CLOUD_END_LIKE: f32 = 0.05;

// The layer at pixel px, whose own stretch of cloud ends at `end` (m).
fn cloud_layer_at(px: vec2<i32>, end: f32) -> CloudLayer {
    let stride = i32(u.cloud_stride);
    let last = vec2<i32>(textureDimensions(cloud_layer, 0)) - vec2<i32>(1);
    let first = cloud_layer_pixel(vec2<i32>(0), stride);
    let f = vec2<f32>(px - first) / f32(stride);
    let q0 = vec2<i32>(floor(f));
    let w1 = f - vec2<f32>(q0);
    var out = CloudLayer(vec3<f32>(0.0), 0.0, 0.0, vec2<f32>(0.0));
    var total = 0.0;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let b = mix(vec2<f32>(1.0) - w1, w1, vec2<f32>(o));
        let s = textureLoad(cloud_layer,
                            clamp(q0 + o, vec2<i32>(0), last), 0);
        let sharp_end = unpack2x16float(s.z);
        // @domain: a ratio of two distances, each held to at least a metre
        let apart = log(max(sharp_end.y * GUIDE_UNIT_M, 1.0) / max(end, 1.0))
                    / CLOUD_END_LIKE;
        // Never quite zero: a pixel none of the four is like takes the
        // likest.
        let w = (b.x * b.y + 1e-5) / (1.0 + apart * apart * apart * apart);
        let b_soft = unpack2x16float(s.y);
        out.rgb = out.rgb + w * vec3<f32>(unpack2x16float(s.x), b_soft.x);
        out.soft = out.soft + w * b_soft.y;
        out.sharp = out.sharp + w * sharp_end.x;
        out.moments = out.moments + w * unpack2x16float(s.w);
        total = total + w;
    }
    out.rgb = out.rgb / total;
    out.soft = clamp(out.soft / total, 0.0, 1.0);
    out.sharp = clamp(out.sharp / total, 0.0, 1.0);
    out.moments = out.moments / total;
    return out;
}

// The picture of the night: the city or the sky, seen through the cloud and the
// steam.
//
// Most of what a droplet scatters goes on nearly the way it came, so of a
// light behind thin cloud more arrives than has not been scattered at all, but
// spread about the light. So what is behind is seen in two parts: itself
// through the exact transmittance, and for the rest up to the march's soft one
// the light of its surroundings: the smooth sky, or the city's glow.
@fragment
fn fs_over_clouds(@builtin(position) frag_pos: vec4<f32>) -> MarchOut {
    let px = vec2<i32>(frag_pos.xy);
    let dir = camera_ray(frag_pos).dir;
    let city = textureLoad(surface_buf, px, 0);
    let veil = veil_unpack(textureLoad(veil_buf, px, 0));
    let stretch = cloud_stretch(dir, city.w);
    var cloud = CloudLayer(vec3<f32>(0.0), 0.0, 0.0, vec2<f32>(0.0));
    if (stretch.x < stretch.y) {
        cloud = cloud_layer_at(px, stretch.y);
    }
    let hit = city.w < 1e29;
    let soft = 1.0 - cloud.soft;
    let sharp = min(1.0 - cloud.sharp, soft);

    var behind = vec3<f32>(0.0);
    if (hit) {
        behind = sharp * city.rgb;
        if (soft > sharp) {
            let place = u.cam_origin.xy + city.w * dir.xy;
            let floor_glow = NIGHT_FLOOR
                * city_glow_share(place, 0.3 * (city.w - stretch.x));
            // About a thing seen level are sky and city; about one far below,
            // the city alone.
            behind = behind + (soft - sharp)
                * mix(night_sky_smooth(dir, u.sun_dir), floor_glow,
                      clamp(0.25 - 2.0 * dir.z, 0.0, 1.0));
        }
    } else {
        behind = soft * night_sky_smooth(dir, u.sun_dir)
               + sharp * night_sky_points(dir, u.sun_dir);
    }

    // The steam stands somewhere along the cloud. In front of it is the
    // share of the cloud's optical depth that its place in the stretch is of
    // the stretch: nearly always none of it, the steam being at the camera's
    // feet and the cloud over the roofs.
    var t_front = soft;
    var front = cloud.rgb;
    if (veil.t < stretch.y) {
        let share = clamp((veil.t - stretch.x)
                          / max(stretch.y - stretch.x, 1e-3), 0.0, 1.0);
        // None of it, no light lost: not left to pow, whose 0 to the 0,
        // behind opaque cloud, is not a number on Metal.
        t_front = 1.0;
        if (share > 0.0) {
            // @domain: soft is in [0, 1], the power in (0, 1]
            t_front = pow(soft, share);
        }
        front = cloud.rgb * ((1.0 - t_front) / max(cloud.soft, 1e-6));
    }
    var veil_trans = 1.0;
    var veil_rgb = vec3<f32>(0.0);
    if (veil.t < city.w) {
        veil_trans = veil.trans;
        veil_rgb = veil.rgb;
    }
    var col = front + t_front * veil_rgb
              + veil_trans * (cloud.rgb - front + behind);
    if (u.ice_mode > 0.5) {
        col = ice_picture(col);
    }

    var out: MarchOut;
    out.guide = vec4<f32>(0.0);
    if (MOTION_GUIDE) {
        let rho = guide_rho(city.w);
        let w = select(0.0, sharp, hit);
        out.guide = vec4<f32>(cloud.moments + w * vec2<f32>(rho, rho * rho),
                              cloud.sharp + w, 0.0);
    }
    if (!TONE_MAP) {
        out.color = vec4<f32>(col, 1.0);
        return out;
    }
    out.color = vec4<f32>(tone_map(col, u.exposure, u.gamma),
                          select(1.0, t_front, city_steam_live()));
    return out;
}
