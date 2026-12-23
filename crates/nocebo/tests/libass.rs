//! Optional player-side interoperability check. No libass symbols are linked.
#![cfg(target_os = "linux")]

use libloading::Library;
use nocebo::{Effects, Renderer, Settings};
use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};

type Handle = *mut c_void;

#[repr(C)]
struct Image {
    width: i32,
    height: i32,
    stride: i32,
    bitmap: *const u8,
    color: u32,
    x: i32,
    y: i32,
    next: *const Image,
}

const SIZE: [u32; 2] = [320, 180];
const SCRIPT: &str = r#"[Script Info]
ScriptType: v4.00+
PlayResX: 320
PlayResY: 180
YCbCr Matrix: None

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,sans-serif,40,&H400000FF,&H0,&H0,&H0,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Rust
"#;

struct Resource(Handle, unsafe extern "C" fn(Handle));
impl Drop for Resource {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { (self.1)(self.0) }
        }
    }
}

fn subtitle() -> Vec<u8> {
    // ABI of libass.so.9. Keep the module alive until all three handles are
    // released. Only borrow image data before the next render call.
    unsafe {
        let module = Library::new("libass.so.9").expect("install the libass.so.9 runtime");
        macro_rules! load {
            ($name:ident, $ty:ty) => {
                *module.get::<$ty>(stringify!($name).as_bytes()).unwrap()
            };
        }
        let init = load!(ass_library_init, unsafe extern "C" fn() -> Handle);
        let renderer_init = load!(ass_renderer_init, unsafe extern "C" fn(Handle) -> Handle);
        let size = load!(ass_set_frame_size, unsafe extern "C" fn(Handle, i32, i32));
        let fonts = load!(
            ass_set_fonts,
            unsafe extern "C" fn(Handle, *const c_char, *const c_char, i32, *const c_char, i32)
        );
        let read = load!(
            ass_read_memory,
            unsafe extern "C" fn(Handle, *mut c_char, usize, *const c_char) -> Handle
        );
        let render = load!(
            ass_render_frame,
            unsafe extern "C" fn(Handle, Handle, i64, *mut i32) -> *const Image
        );
        type Free = unsafe extern "C" fn(Handle);
        let lib = Resource(init(), load!(ass_library_done, Free));
        assert!(!lib.0.is_null());
        let renderer = Resource(renderer_init(lib.0), load!(ass_renderer_done, Free));
        assert!(!renderer.0.is_null());
        size(renderer.0, SIZE[0] as i32, SIZE[1] as i32);
        fonts(renderer.0, null(), c"sans-serif".as_ptr(), 1, null(), 1);
        let mut buf = SCRIPT.as_bytes().to_vec();
        buf.push(0);
        let track = Resource(
            read(lib.0, buf.as_mut_ptr().cast(), SCRIPT.len(), null()),
            load!(ass_free_track, Free),
        );
        assert!(!track.0.is_null());
        let at = |ms| render(renderer.0, track.0, ms, null_mut());
        assert!(at(500).is_null());
        let mut image = at(1500);
        let mut rgba = vec![0; (SIZE[0] * SIZE[1] * 4) as usize];
        while let Some(img) = image.as_ref() {
            image = img.next;
            if img.width <= 0 || img.height <= 0 {
                continue;
            }
            assert!(img.stride >= img.width && !img.bitmap.is_null());
            let [r, g, b, transparency] = img.color.to_be_bytes();
            // This fixture has a single red foreground, no outline or shadow.
            assert_eq!([r, g, b, transparency], [255, 0, 0, 64]);
            for y in 0..img.height {
                let row = img.bitmap.add((y * img.stride) as usize);
                for x in 0..img.width {
                    let (u, v) = ((x + img.x) as u32, (y + img.y) as u32);
                    assert!(u < SIZE[0] && v < SIZE[1]);
                    let i = ((v * SIZE[0] + u) * 4) as usize;
                    let coverage = u32::from(*row.add(x as usize));
                    let alpha = (coverage * u32::from(255 - transparency) + 127) / 255;
                    let a = alpha + ((255 - alpha) * u32::from(rgba[i + 3]) + 127) / 255;
                    rgba[i..i + 4].copy_from_slice(&[r, g, b, a as u8]);
                }
            }
        }
        assert!(at(2000).is_null());
        rgba
    }
}

#[test]
#[ignore = "requires libass.so.9, a system font and a wgpu adapter"]
fn timed_subtitle_overlay() {
    let rgba = subtitle();
    assert!(rgba.iter().skip(3).step_by(4).any(|&a| a > 0 && a < 255));
    let gpu = pollster::block_on(Renderer::new()).unwrap();
    let mut plan = gpu
        .plan_with(
            SIZE,
            SIZE,
            Settings::default(),
            Effects {
                overlay_size: Some(SIZE),
                ..Default::default()
            },
        )
        .unwrap();
    let blue = [0, 0, 255, 255].repeat(rgba.len() / 4);
    assert_eq!(plan.render(&blue).unwrap(), blue);
    plan.set_overlay([0, 0], SIZE, &rgba).unwrap();
    plan.resubmit().unwrap();
    let result = plan.download().unwrap();
    for (pixel, overlay) in result
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0)
    {
        let a = overlay[3];
        assert_eq!(*pixel, [a, 0, 255 - a, 255]);
    }
    plan.set_overlay([0, 0], [0, 0], &[]).unwrap();
    plan.resubmit().unwrap();
    assert_eq!(plan.download().unwrap(), blue);
}
