fn chroma_at(pos:vec2u,wh:vec2u,csize:vec2u)->vec2f{
    let yt=wh.x*wh.y;
    let ct=csize.x*csize.y;
    let k=yt+dot(pos,vec2u(1,csize.x));
    return vec2f(sample_at(k,yt,ct),sample_at(k+ct,yt,ct));
}
fn unpack_pixel(q:vec2u)->vec4f{
    let wh=textureDimensions(linear_image);
    let i=dot(q,vec2u(1,wh.x));
    let pixel_format=cfg.tags.x;
    switch pixel_format {
        case 0u,10u:{
            let rgba=unpack4x8unorm(packed[i]);
            return select(rgba,rgba.bgra,pixel_format==10u);
        }
        case 9u:{return vec4f(unpack2x16float(packed[i*2u]),unpack2x16float(packed[i*2u+1u]));}
        default:{}
    }
    let csize=(wh-1u)/reduction()+1u;
    return reconstruct(q,wh,sample_at(i,wh.x*wh.y,csize.x*csize.y));
}
