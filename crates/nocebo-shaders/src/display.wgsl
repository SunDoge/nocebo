@group(0) @binding(1) var frame:texture_2d<f32>;
@group(0) @binding(3) var<storage,read> profile:array<f32>;
@group(0) @binding(4) var<storage,read> measured:f32;
@group(0) @binding(5) var<storage,read> subtitle:array<u32>;
@group(0) @binding(6) var<storage,read> thresholds:array<f32>;

fn triple(i:u32)->vec3f{return vec3f(profile[i],profile[i+1u],profile[i+2u]);}
fn calibrate(rgb:vec3f)->vec3f{
    let side=u32(profile[3]);
    if side<2u{return rgb;}
    let p=saturate((rgb-triple(0u))*triple(4u))*f32(side-1u);
    let lower=min(vec3u(p),vec3u(side-2u));
    let stride=vec3u(3u,side*3u,side*side*3u);
    // Tetrahedral interpolation visits four nodes along the sorted axes.
    var order=array<u32,3>(0u,1u,2u);
    let f=p-vec3f(lower);
    for(var j=0u;j<2u;j++){
        for(var k=j+1u;k<3u;k++){
            if f[order[j]]<f[order[k]]{
                let a=order[j];order[j]=order[k];order[k]=a;
            }
        }
    }
    var cursor=8u+dot(lower,stride);
    var prev=triple(cursor);
    var out=prev;
    for(var j=0u;j<3u;j++){
        let axis=order[j];
        cursor+=stride[axis];
        let next_value=triple(cursor);
        out+=f[axis]*(next_value-prev);
        prev=next_value;
    }
    return out;
}
fn threshold(xy:vec2u)->f32{
    let count=arrayLength(&thresholds);
    if count==1u {
        let key=dot(vec2f(xy)+0.5,vec2f(12.9898,78.233));
        return fract(sin(key)*43758.5453);
    }
    let side=u32(sqrt(f32(count)));
    return thresholds[(xy.x%side)+(xy.y%side)*side]+0.5/f32(count);
}
