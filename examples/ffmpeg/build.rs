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
