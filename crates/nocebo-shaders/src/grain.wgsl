@group(0) @binding(2) var<storage,read> model:array<f32>;
@group(0) @binding(3) var<storage,read_write> planes:array<f32>;
var<workgroup> sums:array<atomic<u32>,3>;

fn tile(origin:u32,block:vec2u,q:vec2u)->f32{
    let bias=block*vec2u(13,19)+block.yx*vec2u(29,7);
    let pos=(q+bias)&vec2u(63);
    return model[origin+dot(pos,vec2u(1,64))];
}
fn perturb(channel:u32,q:vec2u,y:f32,code:f32,inc:f32)->f32{
    let j=4u+3u*channel;
    var level=dot(vec2f(y,code),vec2f(model[j],model[j+1u]))/(64.0*inc)+model[j+2u];
    if model[3]==2.0{level=f32(atomicLoad(&sums[channel]))/(64.0*inc);}
    let table=16u+512u*channel+2u*u32(clamp(round(level),0.0,255.0));
    let gain=model[table+1u];
    if gain==0.0{return code;}
    let base=u32(model[table]);
    let grid=vec2f(q)/32.0;
    let b=vec2u(grid);
    var sample=tile(base,b,q);
    if model[3]==1.0{
        let k=smoothstep(vec2f(0.875),vec2f(1),fract(grid));
        let b1=b+vec2u(1,0);
        let b2=b+vec2u(0,1);
        sample=mix(mix(sample,tile(base,b1,q),k.x),mix(tile(base,b2,q),tile(base,b+1u,q),k.x),k.y);
    }
    let delta=sample*gain*inc;
    if cfg.tags.y!=0u{return clamp(code+delta,16.0*inc,select(240.0,235.0,channel==0u)*inc);}
    return clamp(code+delta,0.0,256.0*inc-1.0);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) thread:vec3u){
    let wh=vec2u(vec2f(model[0],model[1]));
    let div=reduction();
    let uv=(wh-1u)/div+1u;
    let n=wh.x*wh.y;
    let m=uv.x*uv.y;
    let pos=thread.xy;
    let y_id=dot(min(pos,wh-1u),vec2u(1,wh.x));
    let c_id=dot(min(pos,uv-1u),vec2u(1,uv.x));
    let offsets=vec3u(y_id,n+c_id,n+m+c_id);
    var codes=vec3f(0);
    for(var i=0u;i<3u;i++){
        codes[i]=read_plane(offsets[i],n,m);
        atomicAdd(&sums[i],u32(codes[i]));
    }
    workgroupBarrier();
    if all(pos<wh){planes[y_id]=perturb(0u,pos,codes.x,codes.x,model[2]);}
    if all(pos<uv){
        let ref_y=code_at(dot(pos*div,vec2u(1,wh.x)));
        planes[n+c_id]=perturb(1u,pos,ref_y,codes.y,model[2]);
        planes[n+m+c_id]=perturb(2u,pos,ref_y,codes.z,model[2]);
    }
}
