// Same-size conversion without intermediate storage or half-float rounding.
@group(0) @binding(2) var linear_image:texture_storage_2d<rgba8unorm,write>;
fn has_mapping()->bool{return false;}
fn sample_at(n:u32,y_count:u32,c_count:u32)->f32{return read_plane(n,y_count,c_count);}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) invocation:vec3u){
    let p=invocation.xy;
    if any(p>=textureDimensions(linear_image)){return;}
    let src=unpack_pixel(p);
    let rgb=signal(display_rgb(light(src.xyz),cfg.levels.x));
    textureStore(linear_image,p,select(vec4f(0),vec4f(rgb,src.a),src.a>0.0));
}
