@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var dst:texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=textureDimensions(dst)){return;}
    var sum=vec4f(0.0);
    for(var i=0u;i<4u;i++){
        let xy=min(2u*id.xy+vec2u(i%2u,i/2u),textureDimensions(src)-1u);
        sum+=textureLoad(src,xy,0);
    }
    textureStore(dst,id.xy,0.25*sum);
}
