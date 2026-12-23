// Edge-directed interpolation with local temporal confidence.
// Input frames contain premultiplied linear light.
@group(0) @binding(0) var<uniform> fields:vec4u;
@group(0) @binding(1) var earlier:texture_2d<f32>;
@group(0) @binding(2) var picture:texture_2d<f32>;
@group(0) @binding(3) var later:texture_2d<f32>;
@group(0) @binding(4) var progressive:texture_storage_2d<rgba16float,write>;

fn at(pos:vec2i)->vec4f{
    let edge=vec2i(textureDimensions(picture))-1;
    let y=abs(pos.y)%(edge.y*2);
    return textureLoad(picture,vec2i(clamp(pos.x,0,edge.x),min(y,edge.y*2-y)),0);
}
fn error(a:vec4f,b:vec4f)->f32{
    return dot(abs(a-b),vec4f(0.25,0.5,0.25,1));
}
fn reconstruct(pos:vec2i)->vec4f{
    let vertical=vec2i(0,1);
    let upper=at(pos-vertical);
    let lower=at(pos+vertical);
    var spatial=mix(upper,lower,0.5);
    var best=error(upper,lower);
    for(var dx = -3;dx<=3;dx++){
        let step=vec2i(dx,1);
        let a=at(pos-step);
        let b=at(pos+step);
        let cost=error(a,b)*(1.0+0.1*abs(f32(dx)));
        if cost<best {best=cost;spatial=mix(a,b,0.5);}
    }
    let before=textureLoad(earlier,pos,0);
    let after=textureLoad(later,pos,0);
    let now=at(pos);
    let nearest=select(after,before,fields.y==fields.z);
    let temporal=mix(nearest,now,0.5);
    let activity=error(before,now)+error(now,after);
    if fields.x==1u {
        let limit=0.25*activity+0.5*best;
        return clamp(temporal,spatial-vec4f(limit),spatial+vec4f(limit));
    }
    let cubic=(9.0*(upper+lower)-at(pos-3*vertical)-at(pos+3*vertical))/16.0;
    let estimate=clamp(cubic,min(upper,lower),max(upper,lower));
    return mix(temporal,estimate,activity/(activity+best+1e-5));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) t:vec3u){
    let size=textureDimensions(progressive);
    if all(t.xy<size){
        var value=textureLoad(picture,t.xy,0);
        if size.y>1u && (1u+(t.y&1u))!=fields.y {value=reconstruct(vec2i(t.xy));}
        textureStore(progressive,t.xy,value);
    }
}
