@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> data:array<u32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    let size=textureDimensions(src);
    if any(id.xy>=size){return;}
    let i=id.y*size.x+id.x;
    let pixel=textureLoad(src,id.xy,0);
    if arrayLength(&data)==size.x*size.y{
        data[i]=pack4x8unorm(pixel);
    }else{
        data[2u*i]=pack2x16float(pixel.rg);
        data[2u*i+1u]=pack2x16float(pixel.ba);
    }
}
