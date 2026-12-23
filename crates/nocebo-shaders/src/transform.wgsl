struct Transform {
    crop: vec4f,
    // clockwise quarter turns, XY flip mask, field (0=both, 1=even, 2=odd), blend
    options: vec4f,
}
@group(0) @binding(0) var<uniform> t:Transform;
@group(0) @binding(1) var src:texture_2d<f32>;
@group(0) @binding(2) var second:texture_2d<f32>;
@group(0) @binding(3) var dst:texture_storage_2d<rgba16float,write>;
@group(0) @binding(4) var flow:texture_2d<f32>;
fn warp(tex:texture_2d<f32>,pos:vec2f)->vec4f{
    let hi=vec2i(textureDimensions(tex))-1;
    let lo=vec2i(0);
    let xy=vec2i(floor(pos));
    let f=fract(pos);
    return mix(mix(textureLoad(tex,clamp(xy,lo,hi),0),textureLoad(tex,clamp(xy+vec2i(1,0),lo,hi),0),f.x),
        mix(textureLoad(tex,clamp(xy+vec2i(0,1),lo,hi),0),textureLoad(tex,clamp(xy+1,lo,hi),0),f.x),f.y);
}
fn load(pos:vec2u)->vec4f {
    let a=textureLoad(src,pos,0);
    if t.options.w==0.0 {return a;}
    if any(textureDimensions(flow)!=textureDimensions(src)){
        let motion=textureLoad(flow,pos/8u,0);
        let weight=t.options.w;
        return mix(warp(src,vec2f(pos)-motion.xy*weight),warp(second,vec2f(pos)-motion.zw*(1.0-weight)),weight);
    }
    return mix(a,textureLoad(second,pos,0),t.options.w);
}
fn field_load(pos:vec2u)->vec4f {
    let field=u32(t.options.z);
    let h=textureDimensions(src).y;
    var color=load(pos);
    if h>1u && field!=0u && pos.y%2u!=field-1u {
        let a=select(pos.y-1u,pos.y+1u,pos.y==0u);
        let b=select(pos.y+1u,a,pos.y+1u==h);
        color=0.5*(load(vec2u(pos.x,a))+load(vec2u(pos.x,b)));
    }
    return color;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    let size=textureDimensions(dst);
    if any(id.xy>=size){return;}
    let x=select(id.x,size.x-1u-id.x,(u32(t.options.y)&1u)!=0u);
    let y=select(id.y,size.y-1u-id.y,(u32(t.options.y)&2u)!=0u);
    var pos=vec2u(x,y);
    switch u32(t.options.x){
        case 1u:{pos=vec2u(y,size.x-1u-x);}
        case 2u:{pos=size-1u-pos;}
        case 3u:{pos=vec2u(size.y-1u-y,x);}
        default:{}
    }
    let dims=select(size,size.yx,(u32(t.options.x)&1u)!=0u);
    let p=t.crop.xy+(vec2f(pos)+0.5)*(t.crop.zw/vec2f(dims))-0.5;
    let base=vec2i(floor(p));
    let edge=vec2i(textureDimensions(src))-1;
    let lo=vec2u(clamp(base,vec2i(0),edge));
    let hi=vec2u(clamp(base+1,vec2i(0),edge));
    let f=fract(p);
    var color=field_load(lo);
    if any(f!=vec2f(0)){
        color=mix(mix(color,field_load(vec2u(hi.x,lo.y)),f.x),
            mix(field_load(vec2u(lo.x,hi.y)),field_load(hi),f.x),f.y);
    }
    textureStore(dst,id.xy,color);
}
