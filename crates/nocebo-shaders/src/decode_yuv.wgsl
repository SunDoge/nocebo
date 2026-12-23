@group(0) @binding(1) var plane_y: texture_2d<SCALAR>;
@group(0) @binding(2) var plane_u: texture_2d<SCALAR>;
@group(0) @binding(3) var plane_v: texture_2d<SCALAR>;
@group(0) @binding(4) var linear_image: texture_storage_2d<rgba16float,write>;

fn has_mapping() -> bool { return false; }
fn code(v: SCALAR) -> f32 { return UNPACK_CODE; }

fn chroma_at(pos:vec2u,wh:vec2u,csize:vec2u)->vec2f {
    let uv = textureLoad(plane_u,pos,0);
    if cfg.tags.x == 2u || cfg.tags.x == 3u {
        return vec2f(code(uv.r), code(uv.g));
    }
    return vec2f(code(uv.r),code(textureLoad(plane_v,pos,0).r));
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    let wh = textureDimensions(linear_image);
    if any(id.xy >= wh) {return;}
    let y = code(textureLoad(plane_y,id.xy,0).r);
    let rgb = reconstruct(id.xy, wh, y).rgb;
    textureStore(linear_image,id.xy,vec4f(light(rgb),1.0));
}
