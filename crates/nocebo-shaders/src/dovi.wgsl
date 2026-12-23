@group(0) @binding(3) var<storage,read> mapping:array<f32>;
@group(0) @binding(4) var<storage,read> residual:array<f32>;
fn has_mapping()->bool{return arrayLength(&mapping)>1u;}
fn coefficients(n:u32)->vec3f{
    return vec3f(mapping[n],mapping[n+1u],mapping[n+2u]);
}
fn evaluate(rgb:vec3f,k:u32)->f32{
    let channel=33u+185u*k;
    var address=channel+1u;
    let count=u32(mapping[channel]);
    if count==0u{return rgb[k];}
    for(var j=1u;j<count;j++){
        if mapping[address+23u]>rgb[k]{break;}
        address+=23u;
    }
    var polynomial=mapping[address+1u];
    let terms=array<f32,7>(rgb.x,rgb.y,rgb.z,rgb.x*rgb.y,rgb.x*rgb.z,rgb.y*rgb.z,rgb.x*rgb.y*rgb.z);
    for(var j=0u;j<7u;j++){
        let c=coefficients(address+2u+j*3u);
        let x=terms[j];
        polynomial+=x*fma(x,fma(c.z,x,c.y),c.x);
    }
    return saturate(polynomial);
}
fn reshape_light(raw:vec3f,index:u32)->vec3f{
    var values=vec3f(0);
    for(var channel=0u;channel<3u;channel++){
        let k=21u+channel*4u;
        var v=evaluate(raw,channel);
        if mapping[k+1u]>0.0{
            let d=round(residual[index*3u+channel]-mapping[k]);
            let magnitude=min(mapping[k+1u],fma(mapping[k+2u],abs(d)-0.5,mapping[k+3u]));
            v+=sign(d)*magnitude;
        }
        values[channel]=saturate(v);
    }
    let cone=from_pq(values*mat3x3f(coefficients(0u),coefficients(4u),coefficients(8u))
        +vec3f(mapping[3],mapping[7],mapping[11]));
    return cone*mat3x3f(coefficients(12u),coefficients(15u),coefficients(18u));
}
