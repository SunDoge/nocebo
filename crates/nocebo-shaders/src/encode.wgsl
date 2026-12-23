@group(0) @binding(2) var image_out:texture_storage_2d<rgba8unorm,write>;
fn hook(rgb:vec3f,pos:vec2u)->vec3f {return rgb;}

fn compose(xy:vec2u,background:vec4f)->vec4f{
    let corner=vec2u(subtitle[0],subtitle[1]);
    let local=xy-corner;
    let shape=vec2u(subtitle[2],subtitle[3]);
    if any(xy<corner) || any(local>=shape){return background;}
    let front=unpack4x8unorm(subtitle[4u+dot(local,vec2u(1,shape.x))]);
    let coverage=mix(background.w,1.0,front.w);
    let rgb=mix(background.xyz,front.xyz,front.w/max(coverage,1e-9));
    return vec4f(rgb,coverage);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) t:vec3u){
    let pos=t.xy;
    if all(pos<textureDimensions(image_out)){
        let sample=textureLoad(frame,pos,0);
        let alpha=saturate(sample.w);
        let radiance=sample.xyz/max(sample.w,1e-8);
        let white=select(cfg.levels.x,measured,measured>0.0);
        let corrected=calibrate(signal(display_rgb(radiance,white)));
        let visible=select(vec3f(0),hook(corrected,pos),alpha>0.0);
        let result=compose(pos,vec4f(visible,alpha));
        var rgb=result.rgb;
        let steps=cfg.levels.w;
        if steps!=0.0 {rgb=floor(saturate(rgb)*steps+threshold(pos))/steps;}
        textureStore(image_out,pos,vec4f(rgb,result.w));
    }
}
