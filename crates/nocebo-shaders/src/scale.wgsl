@group(0) @binding(0) var<storage,read> coefficients:array<u32>;
@group(0) @binding(1) var image:texture_2d<f32>;
@group(0) @binding(2) var resized:texture_storage_2d<rgba16float,write>;

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) thread:vec3u){
    if all(thread.xy<textureDimensions(resized)){
        var at=thread.xy;
        let axis=1u-coefficients[0];
        let index=at[axis]*3u;
        let begin=coefficients[index+3u];
        let end=begin+coefficients[index+2u];
        at[axis]=coefficients[index+1u];
        var color=vec4f(0);
        for(var k=begin;k<end;k++){
            color=fma(textureLoad(image,at,0),vec4f(bitcast<f32>(coefficients[k])),color);
            at[axis]+=1u;
        }
        textureStore(resized,thread.xy,color);
    }
}
