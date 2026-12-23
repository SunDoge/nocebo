// Brightness curves operate on scalar light. A value of 1.0 is display white.
fn filmic_response(v:f32)->f32{
    return v*(42.0*v+5.0)/(45.0*v*v+150.0*v+18.0);
}
fn metadata_curve(x:f32,ratio:f32)->f32{
    let degree=u32(cfg.mastering.w);
    if degree==0u {
        // A smooth shoulder when no authored anchors are available.
        return 1.0-pow(1.0-x,pow(ratio,0.85));
    }
    let cut=cfg.mastering.y;
    let join=cfg.mastering.z;
    var y=0.0;
    if cut>0.0 && x<=cut{
        y=join*x/cut;
    }else{
        // Bernstein basis by recurrence, with explicit endpoints.
        let u=saturate((x-cut)/max(1e-7,1.0-cut));
        var poly=1.0;
        if u<1.0{
            var basis=pow(1.0-u,f32(degree));
            poly=0.0;
            for(var j=0u;j<degree;j++){
                basis*=f32(degree-j)*u/(f32(j+1u)*(1.0-u));
                let v=select(cfg.controls[j/4u][j%4u],1.0,j+1u==degree);
                poly+=v*basis;
            }
        }
        y=mix(join,1.0,poly);
    }
    let relative=cfg.mastering.x/cfg.levels.y;
    return y*relative/(1.0+(relative-1.0)*y);
}
fn compress(v:f32,ratio:f32)->f32{
    let normalized=v/ratio;
    let white=cfg.levels.y;
    let knee=0.30;
    switch u32(cfg.levels.z){
        case 1u:{return (normalized+v)/(1.0+v);}
        case 2u:{return filmic_response(v)/filmic_response(ratio);}
        case 3u:{
            let excess=max(0.0,v-knee);
            let curvature=(ratio-1.0)/((1.0-knee)*(ratio-knee));
            return min(v,knee)+excess/(1.0+curvature*excess);
        }
        case 4u:{
            let exponent=log2(knee)/log2(knee/ratio);
            return select(v,pow(normalized,exponent),v>knee);
        }
        case 5u,7u:{
            let code=to_pq(white*vec3f(v,ratio,1.0));
            var y=code.x*code.z/code.y;
            if cfg.levels.z==7.0 {
                // BT.2390 with zero display black and knee offset 1.
                // The end tangent is zero, reducing the Hermite arc to a parabola.
                let span=code.y-code.z;
                let above=max(0.0,code.x-code.z+span);
                y=code.x-above*above/max(4.0*span,1e-8);
            }
            return from_pq(vec3f(y)).x/white;
        }
        case 6u:{return normalized;}
        case 8u:{
            // ITU-R BT.2446-1 method A.
            let rho=32.0*pow(vec3f(v,ratio,1.0)*(white/1e4),vec3f(1.0/2.4));
            let l=log2(1.0+rho.x)/log2(1.0+rho.y);
            let middle=fma(l,fma(-1.151,l,2.7811),-0.6302);
            let gain=select(select(middle,0.5*(l+1.0),l>=0.9909),1.077*l,l<=0.7399);
            return pow((exp2(log2(1.0+rho.z)*gain)-1.0)/rho.z,2.4);
        }
        case 9u:{
            // Monotone Hermite shoulder with continuous slope at the knee.
            let anchor=0.18;
            if v<=anchor{return v;}
            let t=(v-anchor)/(ratio-anchor);
            let tangent=min(3.0,(ratio-anchor)/(1.0-anchor));
            return mix(anchor,1.0,t*(t*(3.0-2.0*t)+tangent*(1.0-t)*(1.0-t)));
        }
        case 10u:{
            let slope=pow(ratio,0.85);
            return slope*normalized/mix(1.0,slope,normalized);
        }
        case 11u:{return metadata_curve(normalized,ratio);}
        default:{return v;}
    }
}
fn mapped_rgb(input:vec3f,maximum:f32)->vec3f{
    let basis=mat3x3f(cfg.rows[0].xyz,cfg.rows[1].xyz,cfg.rows[2].xyz);
    let device=(input*basis)/cfg.levels.y;
    var result=device;
    let max_component=max(device.x,max(device.y,device.z));
    let ratio=maximum/cfg.levels.y;
    if ratio>1.0 && max_component>0.0 && cfg.levels.z!=0.0{
        result*=compress(min(max_component,ratio),ratio)/max_component;
    }
    let bounded=saturate(result);
    if cfg.rows[0].w==0.0 || all(result==bounded){return bounded;}
    if cfg.rows[0].w==2.0 {return vec3f(1,0,1);}
    let gray=saturate(dot(result,cfg.output_weights.xyz));
    let direction=result-gray;
    let spans=select(vec3f(gray),vec3f(1.0-gray),direction>vec3f(0));
    let reach=spans/max(abs(direction),vec3f(1e-8));
    return saturate(vec3f(gray)+min(reach.x,min(reach.y,reach.z))*direction);
}

// Adjust display-linear RGB before compositing the overlay. Rotate the
// blue and red differences about luma and reconstruct green to retain luma.
fn display_rgb(input:vec3f,maximum:f32)->vec3f {
    let rgb=mapped_rgb(input,maximum);
    let h=cfg.hue_warmth;
    if h.w==0.0 {return rgb;}
    let a=cfg.adjustments;
    let weights=cfg.output_weights.xyz;
    let y=dot(rgb,weights);
    let cb=(rgb.b-y)/(1.0-weights.b);
    let cr=(rgb.r-y)/(1.0-weights.r);
    let b=(cb*h.x-cr*h.y)*(1.0-weights.b);
    let r=(cr*h.x+cb*h.y)*(1.0-weights.r);
    let chroma=vec3f(r,-(r*weights.r+b*weights.b)/weights.g,b);
    let adjusted=(y+a.z*chroma-0.5)*a.y+0.5+a.x;
    let gains=vec3f(1.0+0.25*h.z,1.0,1.0-0.25*h.z);
    return pow(saturate(adjusted*gains),vec3f(a.w));
}
