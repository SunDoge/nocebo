@group(0) @binding(0) var<storage,read> radial:array<f32>;
@group(0) @binding(1) var image:texture_2d<f32>;
@group(0) @binding(2) var resized:texture_storage_2d<rgba16float,write>;
fn mirror(p:vec2i,wh:vec2i)->vec2i{
    let t=(abs(2*p+1)/2)%(2*wh);
    return min(t,2*wh-1-t);
}
// Intersect the ellipse with each scanline, iterating only covered samples.
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) thread:vec3u){
    let grid=textureDimensions(resized);
    if any(thread.xy>=grid){return;}
    let wh=vec2i(textureDimensions(image));
    let ratio=vec2f(wh)/vec2f(grid);
    let origin=ratio*(0.5+vec2f(thread.xy))-0.5;
    let axes=max(ratio,vec2f(1))*3.23831548;
    var energy=0.0;
    var weighted=vec4f(0);
    var row=i32(ceil(origin.y-axes.y));
    while f32(row)<=origin.y+axes.y{
        let y=(f32(row)-origin.y)/axes.y;
        let chord=axes.x*sqrt(max(0.0,1.0-y*y));
        for(var col=i32(ceil(origin.x-chord));f32(col)<=origin.x+chord;col++){
            let x=(f32(col)-origin.x)/axes.x;
            let bin=min(1.0,length(vec2f(x,y)))*2048.0;
            let weight=mix(radial[u32(bin)],radial[u32(bin)+1u],fract(bin));
            let point=mirror(vec2i(col,row),wh);
            weighted+=weight*textureLoad(image,point,0);
            energy+=weight;
        }
        row++;
    }
    textureStore(resized,thread.xy,weighted/energy);
}
