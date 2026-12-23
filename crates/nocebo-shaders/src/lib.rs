//! WGSL compute passes. Shared definitions are prepended at compile time.
pub const DECODE: &str = concat!(
    include_str!("common.wgsl"),
    include_str!("subsampling.wgsl"),
    include_str!("planes.wgsl"),
    include_str!("dovi.wgsl"),
    include_str!("reconstruct.wgsl"),
    include_str!("unpack.wgsl"),
    include_str!("decode.wgsl")
);
pub const DIRECT: &str = concat!(
    include_str!("common.wgsl"),
    include_str!("subsampling.wgsl"),
    include_str!("planes.wgsl"),
    include_str!("reconstruct.wgsl"),
    include_str!("unpack.wgsl"),
    include_str!("tone.wgsl"),
    include_str!("signal.wgsl"),
    include_str!("direct.wgsl")
);
pub const SCALE: &str = include_str!("scale.wgsl");
pub const ENCODE: &str = concat!(
    include_str!("common.wgsl"),
    include_str!("tone.wgsl"),
    include_str!("signal.wgsl"),
    include_str!("display.wgsl"),
    include_str!("encode.wgsl")
);
pub const PLAYBACK: &str = concat!(
    include_str!("common.wgsl"),
    include_str!("tone.wgsl"),
    include_str!("signal.wgsl"),
    include_str!("display.wgsl"),
    include_str!("playback.wgsl")
);
pub const EWA: &str = include_str!("ewa.wgsl");
pub const PEAK: &str = include_str!("peak.wgsl");
pub const TRANSFORM: &str = include_str!("transform.wgsl");
pub const IMPORT: &str = include_str!("import.wgsl");
pub const GRAIN: &str = concat!(
    include_str!("common.wgsl"),
    include_str!("subsampling.wgsl"),
    include_str!("planes.wgsl"),
    include_str!("grain.wgsl")
);
pub const DEINTERLACE: &str = include_str!("deinterlace.wgsl");
/// Sample decoder planes without first repacking the frame in a storage buffer.
pub fn decode_yuv(ten_bit: bool) -> String {
    let (scalar, code) = if ten_bit {
        ("u32", "f32((v >> select(0u,6u,cfg.tags.x==3u)) & 1023u)")
    } else {
        // P010 views expose a normalized 16-bit word with six low padding bits.
        ("f32", "round(v*select(255.0,65535.0/64.0,cfg.tags.x==3u))")
    };
    concat!(
        include_str!("common.wgsl"),
        include_str!("subsampling.wgsl"),
        include_str!("reconstruct.wgsl"),
        include_str!("decode_yuv.wgsl")
    )
    .replace("SCALAR", scalar)
    .replace("UNPACK_CODE", code)
}
pub fn import_yuv(ten_bit: bool) -> String {
    let (scalar, bits, convert) = if ten_bit {
        ("u32", "16u", "v")
    } else {
        ("f32", "8u", "u32(round(v*255.0))")
    };
    include_str!("import_yuv.wgsl")
        .replace("SCALAR", scalar)
        .replace("BITS", bits)
        .replace("CONVERT", convert)
}
pub fn import_p010() -> String {
    include_str!("import_yuv.wgsl")
        .replace("SCALAR", "f32")
        .replace("BITS", "16u")
        .replace("CONVERT", "u32(round(v*65535.0))")
}
pub const COMPOSITE: &str = include_str!("composite.wgsl");
pub const PYRAMID: &str = include_str!("pyramid.wgsl");
pub const MOTION: &str = include_str!("motion.wgsl");

#[test]
fn validate_modules() {
    for shader in [
        PLAYBACK,
        DIRECT,
        GRAIN,
        DECODE,
        ENCODE,
        SCALE,
        EWA,
        DEINTERLACE,
        PEAK,
        TRANSFORM,
        IMPORT,
        COMPOSITE,
        PYRAMID,
        MOTION,
        &decode_yuv(true),
        &decode_yuv(false),
        &import_yuv(true),
        &import_yuv(false),
        &import_p010(),
    ] {
        let module = naga::front::wgsl::parse_str(shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(shader)));
    }
}
