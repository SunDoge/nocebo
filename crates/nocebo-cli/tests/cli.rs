use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn nv12_stream() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_nocebo-cli"))
        .args(["raw", "nv12", "1x1", "2x1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&[16, 128, 128, 235, 128, 128])
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        out.stdout,
        [
            0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255
        ]
    );
}

#[test]
fn png_resize() {
    let dir = std::env::temp_dir().join(format!("nocebo-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let src = dir.join("src.png");
    let dst = dir.join("dst.png");
    image::save_buffer(
        &src,
        &[255, 0, 0, 255, 0, 255, 0, 255],
        2,
        1,
        image::ColorType::Rgba8,
    )
    .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_nocebo-cli"))
        .arg("image")
        .arg(&src)
        .arg(&dst)
        .args(["4x1", "nearest"])
        .status()
        .unwrap();
    assert!(status.success());
    let out = image::open(&dst).unwrap().into_rgba8();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(out.dimensions(), (4, 1));
    assert_eq!(
        out.into_raw(),
        [
            255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255
        ]
    );
}

#[test]
fn usage_and_errors() {
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_nocebo-cli"))
            .args(args)
            .output()
            .unwrap()
    };
    let help = run(&["raw", "--help"]);
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    assert!(text.contains("ewa-lanczos") && text.contains("--float-output"));
    for args in [
        &["raw", "nv12", "1x1", "1x1", "bad-filter"][..],
        &["raw", "nv12", "1x1", "2x"],
        &["raw", "nv12", "1x1", "2x2", "--rotate", "45"],
    ] {
        let out = run(args);
        assert!(!out.status.success() && !out.stderr.is_empty());
        assert!(out.stdout.is_empty());
    }
}
