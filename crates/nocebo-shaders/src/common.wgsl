// The Rust interface supplies four 32-bit words per slot.
struct FrameConfig {
    tags:vec4u,
    chroma:vec4f,
    levels:vec4f,
    rows:array<vec4f,3>,
    input_weights:vec4f,
    output_weights:vec4f,
    smoothing:vec4f,
    mastering:vec4f,
    controls:array<vec4f,4>,
    adjustments:vec4f,
    hue_warmth:vec4f,
}
@group(0) @binding(0) var<uniform> cfg: FrameConfig;

// ITU-R BT.2100. The arguments and result for absolute light are cd/m².
fn from_pq(encoded: vec3f) -> vec3f {
    let u = pow(saturate(encoded), vec3f(32.0/2523.0));
    let f = max(vec3f(0), u * 4096.0 - 3424.0) / (77216.0 - u * 76544.0);
    return pow(f,vec3f(16384.0/2610.0)) * 1e4;
}
fn to_pq(light: vec3f) -> vec3f {
    let u=pow(max(light * 0.0001,vec3f(0)),vec3f(2610.0/16384.0));
    return pow((3424.0+77216.0*u)/(4096.0+76544.0*u),vec3f(2523.0/32.0));
}
const HLG_A=0.17883277;
const HLG_B=1.0-4.0*HLG_A;
const HLG_C=0.55991073;
fn gamma_for(tag:u32)->f32 {
    return select(2.2,2.4,tag==2u);
}
