@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> peak:atomic<u32>;
var<workgroup> local_peak:atomic<u32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) idx:u32){
    if all(id.xy<textureDimensions(src)){
        let c=textureLoad(src,id.xy,0);
        let v=max(0.0,max(max(c.r,c.g),c.b)/max(0.00001,c.a));
        if c.a>0.0 {atomicMax(&local_peak,bitcast<u32>(v));}
    }
    workgroupBarrier();
    if idx==0u {atomicMax(&peak,atomicLoad(&local_peak));}
}
