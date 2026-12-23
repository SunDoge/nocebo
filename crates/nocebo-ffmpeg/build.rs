fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let av = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("libavutil")
        .unwrap();
    println!("cargo:rustc-check-cfg=cfg(fixed_queues)");
    if av.version.starts_with("59.") {
        println!("cargo:rustc-cfg=fixed_queues");
    }
    let mut meta = bindgen::Builder::default()
        .header_contents(
            "metadata.h",
            "#include <libavutil/dovi_meta.h>\n#include <libavutil/mastering_display_metadata.h>",
        )
        .allowlist_type("AV(DOVI.*|MasteringDisplayMetadata|ContentLightMetadata)")
        .allowlist_function("av_dovi_metadata_alloc")
        .derive_default(true)
        .generate_comments(false)
        .layout_tests(false);
    for path in &av.include_paths {
        meta = meta.clang_arg(format!("-I{}", path.display()));
    }
    meta.generate()
        .unwrap()
        .write_to_file(
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("metadata.rs"),
        )
        .unwrap();
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let mut b = bindgen::Builder::default()
        .header_contents(
            "interop.h",
            "#include <libavutil/hwcontext.h>\n#include <libavutil/hwcontext_vulkan.h>",
        )
        .allowlist_type("AV(Vulkan.*|VkFrame)")
        .blocklist_type("AVHW(Device|Frames)Context")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate_comments(false)
        .layout_tests(false);
    for path in av.include_paths {
        b = b.clang_arg(format!("-I{}", path.display()));
    }
    b.generate()
        .unwrap()
        .write_to_file(
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("interop.rs"),
        )
        .unwrap();
}
