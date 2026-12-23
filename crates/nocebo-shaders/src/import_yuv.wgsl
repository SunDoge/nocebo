// Pack one complete u32 per invocation so unaligned plane boundaries never race.
@group(0) @binding(0) var y_tex:texture_2d<SCALAR>;
@group(0) @binding(1) var u_tex:texture_2d<SCALAR>;
@group(0) @binding(2) var v_tex:texture_2d<SCALAR>;
@group(0) @binding(3) var<storage,read_write> words:array<u32>;
@group(0) @binding(4) var<uniform> layout_info:vec4u;
const bits=BITS;
fn code(v:SCALAR)->u32{return CONVERT;}
fn coord(i:u32,w:u32)->vec2u{return vec2u(i%w,i/w);}
fn sample_plane(i:u32)->u32{
    let size=layout_info.xy;
    let cs=vec2u(layout_info.z,layout_info.w & 0x7fffffffu);
    let n=size.x*size.y;
    let c=cs.x*cs.y;
    if i<n {return code(textureLoad(y_tex,coord(i,size.x),0).x);}
    let j=i-n;
    if j>=2u*c{return 0u;}
    if layout_info.w>=0x80000000u{return code(textureLoad(u_tex,coord(j/2u,cs.x),0)[j%2u]);}
    if j<c{return code(textureLoad(u_tex,coord(j,cs.x),0).x);}
    return code(textureLoad(v_tex,coord(j-c,cs.x),0).x);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    let size=layout_info.xy;
    if any(id.xy>=size){return;}
    let count=32u/bits;
    for(var i=id.y*size.x+id.x;i<arrayLength(&words);i+=size.x*size.y){
        var word=0u;
        for(var j=0u;j<count;j++){word|=sample_plane(i*count+j)<<(bits*j);}
        words[i]=word;
    }
}
