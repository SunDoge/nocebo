// Coarse-to-fine 8x8 block matching. Store both directions in pixel units.
@group(0) @binding(0) var a:texture_2d<f32>;
@group(0) @binding(1) var b:texture_2d<f32>;
@group(0) @binding(2) var coarse:texture_2d<f32>;
@group(0) @binding(3) var dst:texture_storage_2d<rgba16float,write>;
@group(0) @binding(4) var<uniform> radius:i32;
fn match_block(src:texture_2d<f32>,ref_tex:texture_2d<f32>,start:vec2i,guess:vec2i)->vec2f{
    let size=vec2i(textureDimensions(src));
    var best=1e30;
    var motion=vec2i(0);
    for(var y= -radius;y<=radius;y++){
        for(var x= -radius;x<=radius;x++){
            let delta=guess+vec2i(x,y);
            var cost=0.0001*length(vec2f(delta));
            for(var i=0;i<64;i++){
                let p=start+vec2i(i%8,i/8);
                if any(p>=size){continue;}
                let q=clamp(p+delta,vec2i(0),size-1);
                let diff=abs(textureLoad(src,p,0).rgb-textureLoad(ref_tex,q,0).rgb);
                cost+=dot(diff,vec3f(0.25,0.5,0.25));
            }
            if cost<best {best=cost;motion=delta;}
        }
    }
    return vec2f(motion);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=textureDimensions(dst)){return;}
    let guess=vec4i(2.0*textureLoad(coarse,id.xy/2u,0));
    let start=vec2i(id.xy)*8;
    textureStore(dst,id.xy,vec4f(match_block(a,b,start,guess.xy),match_block(b,a,start,guess.zw)));
}
