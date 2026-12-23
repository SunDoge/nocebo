fn signal(v:vec3f)->vec3f{
    let tag=cfg.tags.w;
    if tag==0u{return v;}
    if tag==3u{return to_pq(v*cfg.levels.y);}
    if tag==1u{
        let high=fma(pow(v,vec3f(1.0/2.4)),vec3f(1.055),vec3f(-0.055));
        return select(v*12.92,high,v>vec3f(0.0031308));
    }
    if tag==5u{
        let w=cfg.output_weights;
        let factor=pow(max(1e-9,dot(v,w.xyz)),1.0/w.w-1.0);
        let l=v*factor*12.0;
        let nonlinear=HLG_C+HLG_A*log(max(l-HLG_B,vec3f(1e-9)));
        return select(0.5*sqrt(l),nonlinear,l>vec3f(1));
    }
    return pow(v,vec3f(1.0/gamma_for(tag)));
}
