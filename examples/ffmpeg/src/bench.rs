//! Offscreen end-to-end measurement, including demux, decode and GPU completion.
use super::*;
use wgpu::{TextureFormat as T, TextureUsages as U};
type Input = ff::format::context::Input;
const SIZE: [u32; 2] = [960, 540];
const OUTPUT: T = T::Bgra8UnormSrgb;

fn renderer(hw: Option<Hardware>) -> Result<Renderer> {
    let instance = wgpu::Instance::default();
    let (adapter, d, q) = request(&instance, None, hw)?;
    eprintln!("GPU {}", adapter.get_info().name);
    Ok(Renderer::from_device(d, q))
}
fn target(gpu: &Renderer, size: [u32; 2]) -> wgpu::Texture {
    gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OUTPUT,
        usage: U::RENDER_ATTACHMENT | U::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    })
}
#[cfg(test)]
fn play(gpu: &Renderer, desc: Description) -> Result<Playback> {
    let mut t = PlaybackTarget::new(SIZE, OUTPUT);
    t.pixel_aspect = desc.aspect;
    Ok(gpu.playback(desc.size, t, desc.settings(), Effects::default())?)
}
fn drain(gpu: &Renderer) -> Result<()> {
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| Error::Interop {
            reason: e.to_string(),
        })?;
    Ok(())
}

fn frames(
    gpu: &Renderer,
    file: Input,
    hw: Option<Hardware>,
    mut consume: impl FnMut(Picture) -> Result<bool>,
) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel(6);
    std::thread::scope(|scope| {
        let thread = scope.spawn(move || decode::run(file, None, hw, Some(gpu.device()), &tx));
        let result: Result<bool> = (move || {
            for item in rx {
                if let Media::Picture(p) = item?
                    && !consume(p)?
                {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        let decoded = thread.join().map_err(|_| Error::Closed)?;
        if result? {
            decoded?;
        }
        Ok(())
    })
}
pub fn run(
    file: Input,
    hw: Option<Hardware>,
    model: Option<&anime::Model>,
    double: bool,
    limit: Option<usize>,
) -> Result<()> {
    let gpu = renderer(hw)?;
    let mut plan: Option<(Description, anime::Video, wgpu::Texture)> = None;
    let mut count = 0usize;
    let mut size = SIZE;
    let start = Instant::now();
    let mut warm = None;
    frames(&gpu, file, hw, |p| {
        if plan.as_ref().is_none_or(|(desc, _, _)| *desc != p.desc) {
            eprintln!(
                "{}x{} {:?} {:?}",
                p.desc.size[0],
                p.desc.size[1],
                p.desc.format,
                p.desc.settings().source.transfer
            );
            if double {
                size = p.desc.size.map(|v| v.saturating_mul(2));
            }
            if size
                .iter()
                .any(|&v| v > gpu.device().limits().max_texture_dimension_2d)
            {
                return Err(nocebo::Error::Size.into());
            }
            let screen = PlaybackTarget::new(size, OUTPUT);
            plan = Some((
                p.desc,
                anime::Video::new(&gpu, p.desc, screen, model, p.dovi.as_deref())?,
                target(&gpu, size),
            ));
        }
        let (_, player, dst) = plan.as_mut().unwrap();
        player.submit(&gpu, &p)?;
        player.draw(&gpu, dst)?;
        count += 1;
        if count.is_multiple_of(8) {
            drain(&gpu)?;
        }
        if count == 8 {
            warm = Some(Instant::now());
        }
        Ok(limit.is_none_or(|n| count < n))
    })?;
    if count == 0 {
        return Err(Error::Empty);
    }
    drain(&gpu)?;
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{} frames, {:.3} s, {:.2} fps ({}x{} offscreen)",
        count,
        elapsed,
        count as f64 / elapsed,
        size[0],
        size[1]
    );
    if let Some(t) = warm
        && count > 8
    {
        println!(
            "After 8 warm-up frames: {:.2} fps",
            (count - 8) as f64 / t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(gpu: &Renderer, tex: &wgpu::Texture) -> Vec<u8> {
        let pitch = (4 * tex.width()).next_multiple_of(256);
        let device = gpu.device();
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(pitch * tex.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            tex.size(),
        );
        gpu.queue().submit([encoder.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        buf.slice(..)
            .get_mapped_range()
            .unwrap()
            .chunks_exact(pitch as usize)
            .flat_map(|line| line[..4 * tex.width() as usize].iter().copied())
            .collect()
    }
    #[test]
    #[ignore = "requires NOCEBO_ANIME4K pointing to a trusted generated manifest"]
    fn cnn_display_matches_model_output() {
        let gpu = renderer(None).unwrap();
        let source = ff::frame::Video::new(ff::format::Pixel::RGBA, 127, 73);
        let desc = Description::new(&source, nocebo::Format::Rgba8);
        let dst = target(&gpu, [254, 146]);
        let mut outputs = Vec::new();
        for name in ["s", "m", "l"] {
            let model = anime::Model::load(name, None).unwrap();
            let mut video = anime::Video::new(
                &gpu,
                desc,
                PlaybackTarget::new([254, 146], OUTPUT),
                Some(&model),
                None,
            )
            .unwrap();
            let mut previous = None;
            for shift in [0, 5] {
                let pattern = (0..127 * 73)
                    .flat_map(|i| {
                        if (i % 127 + 2 * (i / 127) + shift) % 19 < 4 {
                            [16, 32, 128, 255]
                        } else {
                            [252, 216, 128, 255]
                        }
                    })
                    .collect();
                let picture = Picture {
                    dovi: None,
                    desc,
                    pixels: decode::Pixels::Host(pattern),
                    pts: 0.,
                    duration: 1.,
                };
                video.submit(&gpu, &picture).unwrap();
                video.draw(&gpu, &dst).unwrap();
                let raw = read(&gpu, video.result());
                let screen = read(&gpu, &dst);
                assert_eq!(raw.len(), 254 * 146 * 4);
                for (rgba, bgra) in raw.as_chunks::<4>().0.iter().zip(screen.as_chunks::<4>().0) {
                    assert_eq!(rgba[3], 255);
                    for (i, j) in [(0, 2), (1, 1), (2, 0)] {
                        assert!(rgba[i].abs_diff(bgra[j]) <= 1);
                    }
                }
                assert_eq!(video.toggle_comparison(), Some(true));
                video.draw(&gpu, &dst).unwrap();
                assert_ne!(screen, read(&gpu, &dst));
                assert_eq!(video.toggle_comparison(), Some(false));
                video.draw(&gpu, &dst).unwrap();
                assert_eq!(screen, read(&gpu, &dst));
                if let Some(first) = previous {
                    assert_ne!(first, raw);
                }
                previous = Some(raw);
            }
            let output = previous.unwrap();
            assert!(!outputs.contains(&output));
            outputs.push(output);
        }
    }
    #[test]
    #[ignore = "set NOCEBO_TEST_FILE and NOCEBO_TEST_DIRECT=vulkan or dmabuf"]
    fn compare_decoder_surfaces() {
        let path = std::env::var("NOCEBO_TEST_FILE").expect("provide a local video");
        let hw = match std::env::var("NOCEBO_TEST_DIRECT").unwrap().as_str() {
            "vulkan" => Hardware::Vulkan,
            "dmabuf" => Hardware::DmaBuf,
            _ => panic!("select a direct backend"),
        };
        ff::init().unwrap();
        let gpu = renderer(Some(hw)).unwrap();
        let dst = target(&gpu, SIZE);
        let render = |mode| {
            let mut player = None;
            let mut images = Vec::new();
            frames(&gpu, ff::format::input(&path).unwrap(), mode, |p| {
                let playback = player.get_or_insert_with(|| play(&gpu, p.desc).unwrap());
                submit(&gpu, playback, &p)?;
                playback.draw(&dst)?;
                images.push((p.pts, read(&gpu, &dst)));
                Ok(images.len() < 6)
            })
            .unwrap();
            images
        };
        let cpu = render(None);
        let direct = render(Some(hw));
        assert!(!cpu.is_empty());
        assert_eq!(cpu.len(), direct.len());
        for ((pts, a), (other, b)) in cpu.iter().zip(&direct) {
            assert_eq!(pts, other);
            let delta: Vec<_> = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).collect();
            let max = delta.iter().max().unwrap();
            let mean = delta.iter().map(|v| f64::from(*v)).sum::<f64>() / delta.len() as f64;
            eprintln!("pts={pts:.3} max={max} mean={mean:.5}");
            assert!(*max <= 2 && mean < 0.1);
        }
    }
    #[test]
    #[ignore = "requires NOCEBO_ANIME4K, NOCEBO_TEST_FILE and NOCEBO_TEST_DIRECT"]
    fn streaming_matches_offline_and_keeps_current_frame() {
        let path = std::env::var("NOCEBO_TEST_FILE").unwrap();
        let hw = match std::env::var("NOCEBO_TEST_DIRECT").unwrap().as_str() {
            "vulkan" => Hardware::Vulkan,
            "dmabuf" => Hardware::DmaBuf,
            _ => panic!("select a direct backend"),
        };
        ff::init().unwrap();
        let gpu = renderer(Some(hw)).unwrap();
        let dst = target(&gpu, SIZE);
        let model = anime::Model::load("s", None).unwrap();
        let render = |streaming: bool| {
            let mut player = None;
            let mut images = Vec::new();
            frames(&gpu, ff::format::input(&path).unwrap(), Some(hw), |p| {
                let id = images.len() as u64 + 1;
                let video = player.get_or_insert_with(|| {
                    let new = if streaming {
                        anime::Video::streaming
                    } else {
                        anime::Video::new
                    };
                    new(
                        &gpu,
                        p.desc,
                        PlaybackTarget::new(SIZE, OUTPUT),
                        Some(&model),
                        p.dovi.as_deref(),
                    )
                    .unwrap()
                });
                let bypass = id == 1 || id == 4;
                if streaming {
                    if id > 1 {
                        let budget = if bypass || id == 6 {
                            Duration::ZERO
                        } else {
                            Duration::from_secs(10)
                        };
                        video.prefetch(&gpu, id, &p, budget)?;
                        // A redraw before switching slots must still show the
                        // previous PTS, even after the new inference finishes.
                        video.draw(&gpu, &dst)?;
                        assert!(
                            &read(&gpu, &dst) == images.last().unwrap(),
                            "redraw changed the current frame"
                        );
                    }
                    video.display(&gpu, id, &p)?;
                    video.display(&gpu, id, &p)?;
                    let stats = video.stats().unwrap();
                    assert_eq!(stats.enhanced + stats.bypassed, id);
                    assert_eq!(stats.bypassed, 1 + u64::from(id >= 4) + u64::from(id == 6));
                    if id == 6 {
                        video.freeze(&gpu);
                    }
                } else {
                    video.submit(&gpu, &p)?;
                    if bypass {
                        video.toggle_comparison();
                    }
                }
                video.draw(&gpu, &dst)?;
                images.push(read(&gpu, &dst));
                if !streaming && bypass {
                    video.toggle_comparison();
                }
                Ok(id < 6)
            })
            .unwrap();
            images
        };
        let offline = render(false);
        let stream = render(true);
        assert_eq!(offline.len(), 6);
        assert_eq!(offline.len(), stream.len());
        for (i, (a, b)) in offline.iter().zip(stream).enumerate() {
            assert!(a == &b, "frame {i} differs");
        }
    }
    #[test]
    #[ignore = "set NOCEBO_TEST_FILE and NOCEBO_TEST_DIRECT=vulkan or dmabuf"]
    fn compare_decoder_fields() {
        use decode::Pixels;
        use nocebo::{Deinterlace, Field, Geometry, Neighbor};
        let path = std::env::var("NOCEBO_TEST_FILE").unwrap();
        let hw = match std::env::var("NOCEBO_TEST_DIRECT").unwrap().as_str() {
            "vulkan" => Hardware::Vulkan,
            "dmabuf" => Hardware::DmaBuf,
            _ => panic!("select a direct backend"),
        };
        ff::init().unwrap();
        let gpu = renderer(Some(hw)).unwrap();
        let render = |mode| {
            let mut pictures = Vec::new();
            frames(&gpu, ff::format::input(&path).unwrap(), mode, |p| {
                pictures.push(p);
                Ok(pictures.len() < 3)
            })
            .unwrap();
            let desc = pictures[1].desc;
            [Field::Top, Field::Bottom].map(|field| {
                let mut playback = gpu
                    .playback(
                        desc.size,
                        PlaybackTarget::new(SIZE, OUTPUT),
                        desc.settings(),
                        Effects {
                            geometry: Geometry {
                                field,
                                deinterlace: Deinterlace::Bwdif,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let plan = playback.video();
                match (&pictures[0].pixels, &pictures[2].pixels) {
                    (Pixels::Host(a), Pixels::Host(b)) => plan.set_neighbors(a, b).unwrap(),
                    // SAFETY: the frames come from the matching decoder device.
                    // Only the test thread submits work to this renderer.
                    (Pixels::Gpu(a), Pixels::Gpu(b)) => unsafe {
                        interop::set_neighbor(&gpu, plan, Neighbor::Previous, a).unwrap();
                        interop::set_neighbor(&gpu, plan, Neighbor::Next, b).unwrap();
                    },
                    _ => unreachable!(),
                }
                submit(&gpu, &mut playback, &pictures[1]).unwrap();
                playback.snapshot_rgba8().unwrap()
            })
        };
        let reference = render(None);
        let direct = render(Some(hw));
        for (i, (a, b)) in reference.iter().zip(&direct).enumerate() {
            let max = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            eprintln!("field={i} max={max}");
            assert!(max <= 2);
        }
    }

    #[test]
    fn preview_uses_display_controls() {
        let gpu = renderer(None).unwrap();
        let mut v = ff::frame::Video::new(ff::format::Pixel::RGBA, 2, 1);
        v.data_mut(0)[..8].copy_from_slice(&[255, 0, 0, 255, 0, 0, 255, 255]);
        let mut converter = nocebo_ffmpeg::Converter::default();
        assert_eq!(
            converter
                .preview_rgba8(&gpu, &v, [2, 1], Default::default())
                .unwrap(),
            v.data(0)[..8]
        );
        let gray = converter
            .preview_rgba8(
                &gpu,
                &v,
                [2, 1],
                nocebo::ColorControls {
                    saturation: -100,
                    ..Default::default()
                },
            )
            .unwrap();
        for [r, g, b, a] in gray.as_chunks::<4>().0 {
            assert_eq!(r, g);
            assert_eq!(g, b);
            assert_eq!(*a, 255);
        }
    }
}
