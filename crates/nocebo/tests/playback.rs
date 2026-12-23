use nocebo::{
    color::*,
    scene::Fit,
    wgpu::{TextureFormat as T, TextureUsages as U},
    *,
};
use std::sync::OnceLock;

fn gpu() -> &'static Renderer {
    static GPU: OnceLock<Renderer> = OnceLock::new();
    GPU.get_or_init(|| pollster::block_on(Renderer::new()).unwrap())
}
fn target([width, height]: [u32; 2], format: T) -> wgpu::Texture {
    gpu().device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: U::RENDER_ATTACHMENT | U::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    })
}
// Raw byte readback so sRGB texture sampling cannot hide double encoding.
fn read(tex: &wgpu::Texture) -> Vec<u8> {
    let pitch = (4 * tex.width()).next_multiple_of(256);
    let device = gpu().device();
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
    gpu().queue().submit([encoder.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    buf.slice(..)
        .get_mapped_range()
        .unwrap()
        .chunks_exact(pitch as usize)
        .flat_map(|line| line[..4 * tex.width() as usize].iter().copied())
        .collect()
}
fn near(a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len());
    let max = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    assert!(max <= 1, "channel error {max}");
}
#[test]
fn paused_osd_and_letterbox() {
    for format in [T::Rgba8Unorm, T::Rgba8UnormSrgb] {
        let size = [4, 4];
        let mut player = gpu()
            .playback(
                [4, 2],
                PlaybackTarget::new(size, format),
                Settings::default(),
                Effects {
                    overlay_size: Some([2, 2]),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(player.video_rect(), ([0, 1], [4, 2]));
        let tex = target(size, format);
        let blue = [0, 0, 255, 255];
        let black = [0, 0, 0, 255];
        let mut expected = black.repeat(16);
        expected[16..48].copy_from_slice(&blue.repeat(8));
        player.submit_to(&blue.repeat(8), &tex).unwrap();
        near(&read(&tex), &expected);
        player
            .set_overlay([0, 0], [1, 2], &[255, 0, 0, 128].repeat(2))
            .unwrap();
        player.draw(&tex).unwrap();
        let shown = read(&tex);
        near(&shown[..4], &[188, 0, 0, 255]);
        near(&shown[16..20], &[188, 0, 187, 255]);
        player.set_overlay([0, 0], [0, 0], &[]).unwrap();
        player.draw(&tex).unwrap();
        near(&read(&tex), &expected);
        let next = [43, 117, 203, 255].repeat(8);
        player.submit_to(&next, &tex).unwrap();
        near(&read(&tex)[16..48], &next);
    }
}

#[test]
fn cover_crops_and_validates_target() {
    let mut screen = PlaybackTarget::new([2, 2], T::Bgra8Unorm);
    screen.fit = Fit::Cover;
    let mut player = gpu()
        .playback([4, 2], screen, Settings::default(), Effects::default())
        .unwrap();
    assert_eq!(player.video_rect(), ([-1, 0], [4, 2]));
    let tex = target(screen.size, screen.format);
    let row = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 255];
    player.submit_to(&row.repeat(2), &tex).unwrap();
    near(&read(&tex), &[0, 0, 255, 255, 0, 255, 0, 255].repeat(2));
    assert!(matches!(
        player.draw(&target([3, 2], screen.format)),
        Err(Error::Layout)
    ));
    assert!(matches!(
        player.draw(&target([2, 2], T::Rgba8Unorm)),
        Err(Error::Layout)
    ));
}
#[test]
fn hdr_playback_matches_offscreen() {
    let src = [17, 9];
    let mut screen = PlaybackTarget::new([11, 7], T::Rgba8Unorm);
    screen.fit = Fit::Fill;
    let settings = Settings {
        format: Format::P010,
        source: ColorSpace {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            peak: 1000.,
        },
        tone_map: ToneMap::Reinhard,
        yuv: Yuv {
            matrix: Matrix::Bt2020,
            ..Default::default()
        },
        dither: Some(8),
        ..Default::default()
    };
    let effects = Effects {
        detect_peak: true,
        ..Default::default()
    };
    let mut player = gpu().playback(src, screen, settings, effects).unwrap();
    let tex = target(screen.size, screen.format);
    let mut reference = gpu()
        .plan_with(src, screen.size, settings, effects)
        .unwrap();
    for seed in [0, 37, 99] {
        let frame: Vec<_> = (0..Format::P010.byte_len(src).unwrap() / 2)
            .flat_map(|n| ((((n * 17 + seed) % 877 + 64) as u16) << 6).to_le_bytes())
            .collect();
        player.submit_to(&frame, &tex).unwrap();
        near(&read(&tex), &reference.render(&frame).unwrap());
    }
}

#[test]
fn decoder_planes_rebind_and_host_fallback() {
    use wgpu::util::{DeviceExt, TextureDataOrder};
    let src = [7, 5];
    let mut screen = PlaybackTarget::new([9, 7], T::Rgba8Unorm);
    screen.fit = Fit::Fill;
    let tex = target(screen.size, screen.format);
    for format in [
        Format::Nv12,
        Format::P010,
        Format::I420,
        Format::I422,
        Format::I444,
        Format::I010,
        Format::I210,
        Format::I410,
    ] {
        let ten = matches!(
            format,
            Format::P010 | Format::I010 | Format::I210 | Format::I410
        );
        let settings = Settings {
            format,
            ..Default::default()
        };
        let mut playback = gpu()
            .playback(src, screen, settings, Effects::default())
            .unwrap();
        let layout = format.layout(src).unwrap();
        for seed in [11, 47] {
            let mut packed = Vec::new();
            let mut planes = Vec::new();
            for (idx, &(row, rows)) in layout.iter().enumerate() {
                let paired = idx == 1 && layout.len() == 2;
                let (t, stride) = match (ten, paired) {
                    (false, false) => (T::R8Unorm, 1),
                    (false, true) => (T::Rg8Unorm, 2),
                    (true, false) => (T::R16Uint, 2),
                    (true, true) => (T::Rg16Uint, 4),
                };
                let start = packed.len();
                for i in 0..row * rows / (1 + usize::from(ten)) {
                    let value = (i * 71 + idx * 37 + seed) % 205 + 20;
                    if ten {
                        let code = (value * 4 + i % 4) as u16;
                        let word = if format == Format::P010 {
                            code << 6
                        } else {
                            code
                        };
                        packed.extend(word.to_le_bytes());
                    } else {
                        packed.push(value as u8);
                    }
                }
                planes.push(gpu().device().create_texture_with_data(
                    gpu().queue(),
                    &wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d {
                            width: (row / stride) as u32,
                            height: rows as u32,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: t,
                        usage: U::TEXTURE_BINDING,
                        texture_binding_view_dimension: None,
                        view_formats: &[],
                    },
                    TextureDataOrder::LayerMajor,
                    &packed[start..],
                ));
            }
            playback.submit_to(&packed, &tex).unwrap();
            let expected = read(&tex);
            playback.submit_to(&vec![0; packed.len()], &tex).unwrap();
            let refs: Vec<_> = planes.iter().collect();
            for _ in 0..2 {
                playback.submit_yuv_to(&refs, &tex).unwrap();
                near(&read(&tex), &expected);
            }
            playback.video().resubmit().unwrap();
            playback.draw(&tex).unwrap();
            near(&read(&tex), &expected);
            playback.submit_to(&vec![0; packed.len()], &tex).unwrap();
            assert_ne!(read(&tex), expected);
        }
    }
}

#[test]
fn pq_subtitle_white_is_absolute() {
    let mut screen = PlaybackTarget::new([1, 1], T::Rgb10a2Unorm);
    screen.subtitle_nits = 100.;
    let settings = Settings {
        target: ColorSpace {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            peak: 1000.,
        },
        ..Default::default()
    };
    let mut playback = gpu()
        .playback(
            [1, 1],
            screen,
            settings,
            Effects {
                overlay_size: Some([1, 1]),
                ..Default::default()
            },
        )
        .unwrap();
    playback.set_overlay([0, 0], [1, 1], &[255; 4]).unwrap();
    let tex = target(screen.size, screen.format);
    playback.submit_to(&[0, 0, 0, 255], &tex).unwrap();
    let word = u32::from_le_bytes(read(&tex).try_into().unwrap());
    let expected = (HdrScale::Nits.convert(HdrScale::Pq, 100.) * 1023.).round() as u32;
    for shift in [0, 10, 20] {
        let value = (word >> shift) & 1023;
        assert!(value.abs_diff(expected) <= 1, "{value} vs {expected}");
    }
    assert_eq!(word >> 30, 3);
    screen.format = T::Bgra8UnormSrgb;
    assert!(
        gpu()
            .playback([1, 1], screen, settings, Effects::default())
            .is_err()
    );
}

#[test]
fn rotation_swaps_pixel_aspect() {
    let mut screen = PlaybackTarget::new([12, 12], T::Rgba8Unorm);
    screen.pixel_aspect = [2, 1];
    let video = gpu()
        .playback(
            [3, 2],
            screen,
            Settings::default(),
            Effects {
                geometry: Geometry {
                    rotation: Rotation::Cw90,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(video.video_rect(), ([4, 0], [4, 12]));
}

#[test]
fn cnn_reuses_feature_maps_and_shuffles_odd_sizes() {
    use cnn::{Layer, Upscaler};
    use wgpu::util::{DeviceExt, TextureDataOrder};
    let input = gpu().device().create_texture_with_data(
        gpu().queue(),
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 9,
                height: 5,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: T::Rgba8Unorm,
            usage: U::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        },
        TextureDataOrder::LayerMajor,
        &[0, 64, 128, 255].repeat(45),
    );
    let feature = r#"
        @group(0) @binding(0) var src:texture_2d<f32>;
        @group(0) @binding(1) var dst:texture_storage_2d<rgba16float,write>;
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
            if all(id.xy<textureDimensions(dst)) {
                textureStore(dst,id.xy,textureLoad(src,id.xy,0).yzwx);
            }
        }"#
    .to_owned();
    let shuffle = r#"
        @group(0) @binding(0) var src:texture_2d<f32>;
        @group(0) @binding(1) var detail:texture_2d<f32>;
        @group(0) @binding(2) var dst:texture_storage_2d<rgba8unorm,write>;
        @group(0) @binding(3) var linear:sampler;
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
            if all(id.xy<textureDimensions(dst)) {
                let c=textureLoad(detail,id.xy/2u,0)[id.x%2u+2u*(id.y%2u)];
                let g=textureSampleLevel(src,linear,vec2f(0.5),0.0).g;
                textureStore(dst,id.xy,vec4f(c,g,0.0,1.0));
            }
        }"#
    .to_owned();
    let layers = [
        Layer {
            inputs: vec![0],
            output: 1,
        },
        Layer {
            inputs: vec![1],
            output: 2,
        },
        Layer {
            inputs: vec![2],
            output: 3,
        },
        Layer {
            inputs: vec![0, 3],
            output: 0,
        },
    ];
    let model = pollster::block_on(Upscaler::new(
        gpu().device(),
        &input,
        &layers,
        &[feature.clone(), feature.clone(), feature, shuffle],
    ))
    .unwrap();
    assert_eq!(model.feature_maps(), 2);
    let mut commands = gpu().device().create_command_encoder(&Default::default());
    model.record(&mut commands);
    gpu().queue().submit([commands.finish()]);
    let result = read(model.output());
    assert_eq!(result.len(), 18 * 10 * 4);
    for (i, pixel) in result.as_chunks::<4>().0.iter().enumerate() {
        let channel = [255, 0, 64, 128][i % 2 + 2 * ((i / 18) % 2)];
        assert_eq!(*pixel, [channel, 64, 0, 255]);
    }
}

#[test]
fn tensor_storage_retains_external_owner_until_gpu_completion() {
    use std::sync::Arc;
    use tensor::{DType, Layout, Storage, Tensor, TensorType};
    let owner = Arc::new(());
    let weak = Arc::downgrade(&owner);
    let storage = Storage::external_texture(target([8, 4], T::Rgba8Unorm), Box::new(owner));
    let wrong = TensorType::new(&[1, 8, 4, 4], DType::U8, Layout::Nhwc).unwrap();
    assert!(Tensor::new(wrong, storage.clone()).is_err());
    let ty = TensorType::new(&[1, 4, 8, 4], DType::U8, Layout::Nhwc).unwrap();
    let t = Tensor::new(ty.clone(), storage).unwrap();
    assert_eq!(t.byte_strides(), None);
    assert!(t.reshape(&[128]).is_err());
    gpu().queue().submit([]);
    t.storage().retain_until_done(gpu().queue());
    drop(t);
    gpu()
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert!(weak.upgrade().is_none());
    let buffer = gpu().device().create_buffer(&wgpu::BufferDescriptor {
        size: 128,
        usage: wgpu::BufferUsages::STORAGE,
        label: None,
        mapped_at_creation: false,
    });
    let b = Tensor::new(ty, Storage::from_buffer(buffer)).unwrap();
    assert_eq!(b.slice(1, 1..4).unwrap().byte_offset(), 32);
    assert!(b.bytes().is_none());
}

#[test]
fn tensor_buffer_compute() {
    use tensor::{DType, Error, Layout, Storage, Tensor, TensorType};
    use wgpu::BufferUsages as B;
    let device = gpu().device();
    let limits = device.limits();
    let stride = limits.min_storage_buffer_offset_alignment.max(16);
    let row = u64::from(stride);
    let alloc = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * row,
            usage,
            mapped_at_creation: false,
        })
    };
    let data = alloc(B::STORAGE | B::COPY_SRC);
    let ty = TensorType::new(&[2, stride / 4], DType::I32, Layout::LINEAR).unwrap();
    assert!(matches!(
        Tensor::from_buffer_slice(ty.clone(), data.slice(row..2 * row)),
        Err(Error::Bounds)
    ));
    let t = Tensor::from_buffer_slice(ty.clone(), data.slice(row..3 * row)).unwrap();
    let view = t.slice(0, 1..2).unwrap();
    assert_eq!(view.buffer_slice().unwrap().offset(), 2 * row);
    assert!(matches!(
        t.transpose(0, 1).unwrap().buffer_slice(),
        Err(Error::Layout)
    ));
    let readback = alloc(B::COPY_DST | B::MAP_READ);
    let wrong = Tensor::new(ty, Storage::from_buffer(readback.clone())).unwrap();
    assert!(matches!(
        wrong.storage_binding(&limits),
        Err(Error::BufferUsage)
    ));
    let bytes = Tensor::new(
        TensorType::new(&[8], DType::U8, Layout::LINEAR).unwrap(),
        Storage::from_buffer(data.clone()),
    )
    .unwrap();
    assert!(matches!(
        bytes.slice(0, 0..3).unwrap().storage_binding(&limits),
        Err(Error::BindingAlignment { .. })
    ));
    if limits.min_storage_buffer_offset_alignment > 1 {
        assert!(matches!(
            bytes.slice(0, 1..5).unwrap().storage_binding(&limits),
            Err(Error::BindingAlignment { .. })
        ));
    }
    let mut small = limits.clone();
    small.max_storage_buffer_binding_size = row - 1;
    assert!(matches!(
        view.storage_binding(&small),
        Err(Error::BindingSize { .. })
    ));

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
        @group(0) @binding(0) var<storage, read_write> values: array<i32>;
        @compute @workgroup_size(1) fn main() {
            values[0] = 17;
            values[arrayLength(&values) - 1u] = 42;
        }"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &shader,
        layout: None,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(view.storage_binding(&limits).unwrap()),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, 4 * row);
    gpu().queue().submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mut expected = vec![0i32; stride as usize];
    expected[stride as usize / 2] = 17;
    expected[stride as usize * 3 / 4 - 1] = 42;
    assert_eq!(
        &*readback.slice(..).get_mapped_range().unwrap(),
        bytemuck::cast_slice::<_, u8>(&expected)
    );
}
