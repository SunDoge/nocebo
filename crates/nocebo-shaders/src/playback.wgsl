// The cached texture contains premultiplied linear light, in nits.
// One fragment pass maps it to the screen and composites a screen-space OSD.
struct Screen {
    origin: vec2i,
    attachment_srgb: u32,
    flags: u32,
    // Rows of the linear sRGB -> target primaries matrix, scaled by OSD white.
    osd: array<vec4f, 3>,
}
@group(0) @binding(2) var<uniform> screen: Screen;

@vertex
fn vertex(@builtin(vertex_index) index:u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32(index & 1u), f32(index >> 1u));
    return vec4f(4.0 * corner - 1.0, 0.0, 1.0);
}

fn srgb_to_linear(v:vec3f) -> vec3f {
    return select(v / 12.92, pow((v + 0.055) / 1.055, vec3f(2.4)), v > vec3f(0.04045));
}

@fragment
fn fragment(@builtin(position) position:vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    let q = vec2i(pixel) - screen.origin;
    var rgb = vec3f(0.0);
    if all(q >= vec2i(0)) && all(q < vec2i(textureDimensions(frame))) {
        let v = textureLoad(frame, q, 0);
        let white = select(cfg.levels.x, measured, measured > 0.0);
        if v.a > 0.0 {
            rgb = display_rgb(v.rgb / v.a, white) * saturate(v.a);
        }
    }
    // Overlay coordinates include the bars, even when the video is cropped.
    if (screen.flags & 1u) != 0u {
        let local = pixel - vec2u(subtitle[0], subtitle[1]);
        if all(local < vec2u(subtitle[2], subtitle[3])) {
            let s = unpack4x8unorm(subtitle[4u + local.y * subtitle[2] + local.x]);
            let map = mat3x3f(screen.osd[0].xyz, screen.osd[1].xyz, screen.osd[2].xyz);
            rgb = mix(rgb, saturate(srgb_to_linear(s.rgb) * map), s.a);
        }
    }
    var encoded = calibrate(signal(rgb));
    if (screen.flags & 2u) != 0u {
        let steps = cfg.levels.w;
        encoded = floor(saturate(encoded) * steps + threshold(pixel)) / steps;
    }
    // sRGB render attachments apply the forward curve after the shader.
    if screen.attachment_srgb != 0u { encoded = srgb_to_linear(saturate(encoded)); }
    return vec4f(encoded, 1.0);
}
