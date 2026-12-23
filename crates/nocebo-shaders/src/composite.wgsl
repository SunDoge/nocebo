struct Layer { rect:vec4f, options:vec4f }
@group(0) @binding(0) var<uniform> layer:Layer;
@group(0) @binding(1) var base:texture_2d<f32>;
@group(0) @binding(2) var top:texture_2d<f32>;
@group(0) @binding(3) var dst:texture_storage_2d<rgba16float,write>;
fn premul(xy:vec2i)->vec4f{
    let pixel=textureLoad(top,clamp(xy,vec2i(0),vec2i(textureDimensions(top))-1),0);
    return vec4f(pixel.rgb*pixel.a,pixel.a);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=textureDimensions(dst)){return;}
    let point=vec2f(id.xy)+0.5-layer.rect.xy;
    let size=vec2f(textureDimensions(top));
    let scale=layer.rect.zw/size;
    var ratio=scale;
    let fit=u32(layer.options.x);
    switch fit{
        case 1u:{ratio=vec2f(min(scale.x,scale.y));}
        case 2u:{ratio=vec2f(max(scale.x,scale.y));}
        case 3u:{ratio=vec2f(min(1.0,min(scale.x,scale.y)));}
        case 4u:{ratio=vec2f(1.0);}
        default:{}
    }
    let xy=(point-layer.rect.zw*0.5)/ratio+size*0.5;
    let bg=textureLoad(base,id.xy,0);
    if any(point<vec2f(0)) || any(point>=layer.rect.zw) || any(xy<vec2f(0)) || any(xy>=size){
        textureStore(dst,id.xy,bg);return;
    }
    let a=vec2i(floor(xy-0.5));
    let f=fract(xy-0.5);
    let fg=layer.options.y*mix(mix(premul(a),premul(a+vec2i(1,0)),f.x),
        mix(premul(a+vec2i(0,1)),premul(a+vec2i(1,1)),f.x),f.y);
    let weight=bg.a*(1.0-fg.a);
    let alpha=fg.a+weight;
    textureStore(dst,id.xy,vec4f((fg.rgb+bg.rgb*weight)/max(1e-8,alpha),alpha));
}
