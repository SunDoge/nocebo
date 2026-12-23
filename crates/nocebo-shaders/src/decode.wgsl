@group(0) @binding(2) var linear_image:texture_storage_2d<rgba16float,write>;
@group(0) @binding(5) var<storage,read> processed:array<f32>;

fn sample_at(n:u32,y_count:u32,c_count:u32)->f32{
    if arrayLength(&processed)==1u{return read_plane(n,y_count,c_count);}
    return processed[n];
}
fn jitter(point:vec2f)->f32{
    return fract(52.982*fract(dot(point,vec2f(0.06711056,0.00583715))));
}
// Opposing samples follow a spiral. Decreasing bilateral weights retain edges.
fn smooth_pixel(q:vec2u,pixel:vec4f)->vec4f{
    let h=cfg.smoothing;
    let edge=vec2i(textureDimensions(linear_image))-1;
    let phase=jitter(vec2f(q)+0.5);
    var total=pixel.rgb;
    var denominator=1.0;
    for(var j=0u;j<u32(h.x)*4u;j++){
        let theta=6.2831853*phase+f32(j)*2.3999632;
        let radius=h.z*sqrt((0.5+f32(j))*0.25);
        let distance=vec2i(round(radius*vec2f(cos(theta),sin(theta))));
        let neighbor=unpack_pixel(vec2u(clamp(vec2i(q)+distance,vec2i(0),edge)));
        let difference=neighbor.rgb-pixel.rgb;
        let influence=neighbor.a*exp(-dot(difference,difference)/max(1e-12,2.0*h.y*h.y));
        total+=neighbor.rgb*influence;
        denominator+=influence;
    }
    let base=total/denominator;
    let noise=jitter(vec2f(q)+17.0)-0.5;
    return vec4f(saturate(base+noise*min(vec3f(h.w),base)),pixel.a);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) thread:vec3u){
    let wh=textureDimensions(linear_image);
    let pos=thread.xy;
    if all(pos<wh){
        var encoded=unpack_pixel(pos);
        if cfg.smoothing.x>0.0 || cfg.smoothing.w>0.0 {encoded=smooth_pixel(pos,encoded);}
        var result:vec3f;
        if has_mapping(){result=reshape_light(encoded.xyz,pos.x+wh.x*pos.y);}
        else{result=light(encoded.xyz);}
        textureStore(linear_image,pos,vec4f(result*encoded.w,encoded.w));
    }
}
