//! Native steady-state wall time, including submission and synchronization.
use nocebo::{Effects, Format, Renderer, Settings, color::Transfer, wgpu};
use std::time::Instant;

fn median(mut operation: impl FnMut()) -> f64 {
    let mut ms = [0.; 21];
    for slot in &mut ms {
        let start = Instant::now();
        operation();
        *slot = start.elapsed().as_secs_f64() * 1000.;
    }
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}
fn main() {
    let start = Instant::now();
    let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))
    .unwrap();
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let gpu = Renderer::from_device(device, queue);
    let wait = || {
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    };
    wait();
    println!(
        "{} {:?}, init {:.2} ms",
        info.name,
        info.backend,
        start.elapsed().as_secs_f64() * 1000.
    );
    let src = [1920, 1080];
    let mut settings = Settings {
        format: Format::Nv12,
        ..Default::default()
    };
    settings.source.transfer = Transfer::Bt1886;
    let frame: Vec<_> = (0..settings.format.byte_len(src).unwrap())
        .map(|i| (i * 71 + i / 131) as u8)
        .collect();
    println!("NV12 BT.1886 -> sRGB RGBA8, ms/frame, median of 21");
    for (name, dst, baseline) in [
        ("two-pass", src, true),
        ("direct", src, false),
        ("Lanczos3", [1280, 720], false),
    ] {
        let start = Instant::now();
        let mut plan = if baseline {
            pollster::block_on(gpu.plan_with_hook(
                src,
                dst,
                settings,
                Effects::default(),
                "fn hook(rgb:vec3f,pos:vec2u)->vec3f {return rgb;}",
            ))
        } else {
            gpu.plan(src, dst, settings)
        }
        .unwrap();
        wait();
        let setup = start.elapsed().as_secs_f64() * 1000.;
        for _ in 0..5 {
            plan.render(&frame).unwrap();
        }
        let resident = median(|| {
            for _ in 0..16 {
                plan.resubmit().unwrap();
            }
            wait();
        }) / 16.;
        let upload_render = median(|| {
            plan.submit(&frame).unwrap();
            wait();
        });
        let read = median(|| {
            std::hint::black_box(plan.download().unwrap());
        });
        let full = median(|| {
            std::hint::black_box(plan.render(&frame).unwrap());
        });
        let mapped = median(|| {
            plan.render_mapped(&frame, |data, _, _| {
                std::hint::black_box(data);
            })
            .unwrap();
        });
        println!(
            "{name:10} {dst:?} plan {setup:.3} resident-batched {resident:.3} upload+render {upload_render:.3} download {read:.3} end-to-end {full:.3} mapped-without-copy {mapped:.3}"
        );
    }
}
