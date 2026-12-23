fn light(rgb:vec3f)->vec3f{
    let tag=cfg.tags.z;
    let peak=cfg.levels.x;
    if tag==0u{return rgb*peak;}
    if tag==3u{return from_pq(rgb);}
    let v=max(rgb,vec3f(0));
    if tag==1u{
        let curved=pow((v+0.055)*(1.0/1.055),vec3f(2.4));
        return peak*select(v*(1.0/12.92),curved,v>vec3f(0.04045));
    }
    if tag==5u{
        let radiance=select(v*v/3.0,(HLG_B+exp((v-HLG_C)/HLG_A))/12.0,v>vec3f(0.5));
        let y=max(dot(cfg.input_weights.xyz,radiance),1e-9);
        return radiance*(peak*pow(y,cfg.input_weights.w-1.0));
    }
    return pow(v,vec3f(gamma_for(tag)))*peak;
}
fn reconstruct(q:vec2u,wh:vec2u,luma:f32)->vec4f{
    let step=reduction();
    let csize=(wh-1u)/step+1u;
    let grid=(vec2f(q)-vec2f(step-1u)*cfg.chroma.zw)/vec2f(step);
    let fraction=fract(grid);
    var uv=vec2f(0);
    for(var corner=0u;corner<4u;corner++){
        let d=vec2i(i32(corner&1u),i32(corner>>1u));
        let sample_pos=clamp(vec2i(floor(grid))+d,vec2i(0),vec2i(csize)-1);
        let weight=1.0-abs(fraction-vec2f(d));
        uv+=weight.x*weight.y*chroma_at(vec2u(sample_pos),wh,csize);
    }
    let unit=depth_scale();
    let top=256.0*unit-1.0;
    if has_mapping(){return vec4f(vec3f(luma,uv)/top,1);}
    let limited=cfg.tags.y!=0u;
    let y=(luma-select(0.0,16.0*unit,limited))/select(top,219.0*unit,limited);
    let delta=(uv.yx-128.0*unit)*(2.0-2.0*cfg.chroma.xy)/select(top,224.0*unit,limited);
    let green= -dot(cfg.chroma.xy,delta)/(1.0-cfg.chroma.x-cfg.chroma.y);
    return vec4f(saturate(y+vec3f(delta.x,green,delta.y)),1);
}
