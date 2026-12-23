@group(0) @binding(1) var<storage,read> packed:array<u32>;

fn code_at(n:u32)->f32{
    if depth_scale()==1.0 {
        return f32(extractBits(packed[n>>2u],(n&3u)*8u,8u));
    }
    let offset=select(0u,6u,cfg.tags.x==3u);
    return f32(extractBits(packed[n>>1u],(n&1u)*16u+offset,10u));
}
// Logical addressing is planar even for interleaved inputs.
fn read_plane(n:u32,area:u32,small_area:u32)->f32{
    let tag=cfg.tags.x;
    if n<area || (tag!=2u && tag!=3u){return code_at(n);}
    let j=n-area;
    return code_at(area+2u*(j%small_area)+j/small_area);
}
