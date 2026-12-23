use nocebo::{
    color::{lut::Lut, *},
    *,
};
use std::sync::OnceLock;
fn gpu() -> &'static Renderer {
    static GPU: OnceLock<Renderer> = OnceLock::new();
    GPU.get_or_init(|| pollster::block_on(Renderer::new()).unwrap())
}
const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];
#[test]
fn inputs() {
    let plane = Plane {
        bytes: &[255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 255],
        stride: 8,
        bottom_up: true,
    };
    let mut p = gpu().plan([1, 2], [1, 2], Settings::default()).unwrap();
    assert_eq!(p.render_planes(&[plane]).unwrap(), [BLUE, RED].concat());
    assert!(
        p.submit_planes(&[Plane {
            stride: usize::MAX,
            ..plane
        }])
        .is_err()
    );
    for format in [
        Format::I422,
        Format::I444,
        Format::I010,
        Format::I210,
        Format::I410,
    ] {
        let mut frame = vec![];
        for (n, (row, h)) in format.layout([3, 3]).unwrap().into_iter().enumerate() {
            let code = if n == 0 { 16u16 } else { 128 };
            if matches!(format, Format::I422 | Format::I444) {
                frame.extend(vec![code as u8; row * h]);
            } else {
                frame.extend((code << 2).to_le_bytes().repeat(row * h / 2));
            }
        }
        let mut p = gpu()
            .plan(
                [3, 3],
                [3, 3],
                Settings {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(p.render(&frame).unwrap(), BLACK.repeat(9));
    }
}
#[test]
fn geometry_mix_overlay() {
    let mut p = gpu()
        .plan_with(
            [2, 2],
            [2, 1],
            Settings::default(),
            Effects {
                geometry: Geometry {
                    crop: Some([1, 0, 1, 2]),
                    rotation: Rotation::Cw90,
                    ..Default::default()
                },
                mix_frames: true,
                overlay_size: Some([1, 1]),
                ..Default::default()
            },
        )
        .unwrap();
    let frame = [BLACK, RED, BLACK, BLUE].concat();
    assert_eq!(p.render(&frame).unwrap(), [BLUE, RED].concat());
    p.set_mix(&BLACK.repeat(4), 0.5).unwrap();
    p.set_overlay([1, 0], [1, 1], &BLUE).unwrap();
    let mixed = p.render(&frame).unwrap();
    assert_eq!(&mixed[4..], &BLUE);
    assert!(mixed[2].abs_diff(188) <= 1);
    let mut p = gpu()
        .plan_with(
            [1, 3],
            [1, 3],
            Settings::default(),
            Effects {
                geometry: Geometry {
                    field: Field::Top,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(p.render(&[RED, BLUE, RED].concat()).unwrap(), RED.repeat(3));
}
#[test]
fn lut_and_ewa() {
    assert!(Lut::parse_cube("LUT_3D_SIZE 2\n1 1 1").is_err());
    let lut = Lut::parse_cube(
        "TITLE \"invert\"\nLUT_3D_SIZE 2\n1 1 1\n0 1 1\n1 0 1\n0 0 1\n1 1 0\n0 1 0\n1 0 0\n0 0 0",
    )
    .unwrap();
    let mut plan = gpu()
        .plan_with(
            [3, 3],
            [5, 7],
            Settings {
                filter: Filter::EwaLanczos,
                ..Default::default()
            },
            Effects {
                lut: Some(&lut),
                ..Default::default()
            },
        )
        .unwrap();
    let out = plan.render(&[32, 128, 192, 255].repeat(9)).unwrap();
    assert!(
        out.iter()
            .zip([223, 127, 63, 255].repeat(35))
            .all(|(&a, b)| a.abs_diff(b) <= 1)
    );
    let lut = Lut::icc(None, None, 9).unwrap();
    assert_eq!(lut.values().len(), 729);
    assert!(lut.values()[364].iter().all(|&x| (x - 0.5).abs() < 0.01));
}
#[test]
fn peak_resets() {
    let mut p = gpu()
        .plan_with(
            [1, 1],
            [1, 1],
            Settings {
                source: ColorSpace {
                    peak: 1020.,
                    transfer: Transfer::Linear,
                    ..Default::default()
                },
                target: ColorSpace {
                    peak: 200.,
                    transfer: Transfer::Linear,
                    ..Default::default()
                },
                tone_map: ToneMap::Reinhard,
                ..Default::default()
            },
            Effects {
                detect_peak: true,
                ..Default::default()
            },
        )
        .unwrap();
    for x in [255, 100, 10] {
        let v = p.render(&[x, x, x, 255]).unwrap()[0];
        assert!(v.abs_diff(if x == 10 { 51 } else { 255 }) <= 1);
    }
}
#[test]
fn texture_and_hook() {
    let mut f = gpu()
        .plan_with(
            [1, 1],
            [1, 1],
            Settings::default(),
            Effects {
                float_output: true,
                ..Default::default()
            },
        )
        .unwrap();
    let bytes = f.render(&RED).unwrap();
    assert!(u16::from_le_bytes([bytes[0], bytes[1]]).abs_diff(0x3c00) <= 1);
    assert_eq!(&bytes[2..], &[0, 0, 0, 0, 0, 60]);
    let mut p = pollster::block_on(gpu().plan_with_hook(
        [1, 1],
        [1, 1],
        Settings {
            format: Format::Rgba16Float,
            ..Default::default()
        },
        Effects::default(),
        "fn hook(rgb:vec3f,pos:vec2u)->vec3f {return rgb.bgr;}",
    ))
    .unwrap();
    p.submit_texture(f.output()).unwrap();
    assert_eq!(p.download().unwrap(), BLUE);
    assert!(
        pollster::block_on(gpu().plan_with_hook(
            [1, 1],
            [1, 1],
            Settings::default(),
            Effects::default(),
            "invalid"
        ))
        .is_err()
    );
}

#[test]
fn codec_grain() {
    use grain::{Av1, Grain, H274, Interval};
    let mut av = Av1 {
        seed: 16,
        overlap: true,
        chroma_from_luma: true,
        ar_lag: 3,
        ..Default::default()
    };
    av.points[0] = vec![[0, 24], [128, 90], [255, 24]];
    let h = H274 {
        seed: 8,
        log2_scale: 3,
        intervals: [
            vec![Interval {
                range: [0, 255],
                scale: 160,
                cutoff: [8, 8],
            }],
            vec![],
            vec![],
        ],
    };
    let src = [65, 35];
    for format in [Format::Nv12, Format::I410, Format::I422] {
        let n = format.byte_len(src).unwrap();
        let input = if format == Format::I410 {
            [0u8, 2].repeat(n / 2)
        } else {
            vec![128; n]
        };
        for metadata in [Grain::Av1(&av), Grain::H274(&h)] {
            let mut plan = gpu()
                .plan_with(
                    src,
                    src,
                    Settings {
                        format,
                        ..Default::default()
                    },
                    Effects {
                        grain: Some(metadata),
                        ..Default::default()
                    },
                )
                .unwrap();
            let a = plan.render(&input).unwrap();
            assert!(a.iter().step_by(4).any(|&v| v != a[0]));
            assert_eq!(plan.render(&input).unwrap(), a);
            if matches!(metadata, Grain::Av1(_)) {
                let b = Av1 {
                    seed: 255,
                    ..av.clone()
                };
                plan.set_grain(Grain::Av1(&b)).unwrap();
                assert_ne!(plan.render(&input).unwrap(), a);
            }
        }
    }
}
#[test]
fn dolby_vision() {
    use dovi::*;
    let eye = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let mut metadata = Metadata {
        offset: [0.; 3],
        nonlinear: eye,
        linear: eye,
        channels: Default::default(),
        nlq: None,
    };
    let space = ColorSpace {
        peak: 10000.,
        transfer: Transfer::Pq,
        primaries: Primaries::Bt2020,
    };
    let settings = Settings {
        format: Format::I410,
        source: space,
        target: space,
        ..Default::default()
    };
    let mut plan = gpu()
        .plan_with(
            [1, 1],
            [1, 1],
            settings,
            Effects {
                dovi: Some(&metadata),
                ..Default::default()
            },
        )
        .unwrap();
    let input = [0, 2, 0, 2, 0, 2];
    let gray = plan.render(&input).unwrap();
    assert!(gray[..3].iter().all(|v| v.abs_diff(128) <= 1));
    metadata.channels[0] = vec![Segment {
        start: 0.,
        curve: Curve::Polynomial([0., 1., 0.]),
    }];
    metadata.channels[1] = vec![Segment {
        start: 0.,
        curve: Curve::Mmr {
            constant: 0.,
            orders: vec![[0., 1., 0., 0., 0., 0., 0.]],
        },
    }];
    plan.set_dovi(&metadata, None).unwrap();
    assert_eq!(plan.render(&input).unwrap(), gray);
    metadata.nlq = Some(
        [Nlq {
            offset: 512.,
            slope: 0.25,
            threshold: 0.,
            maximum: 0.25,
        }; 3],
    );
    let mut plan = gpu()
        .plan_with(
            [1, 1],
            [1, 1],
            settings,
            Effects {
                dovi: Some(&metadata),
                ..Default::default()
            },
        )
        .unwrap();
    plan.set_dovi(&metadata, Some(&[[514.; 3]])).unwrap();
    let brighter = plan.render(&input).unwrap();
    assert!(brighter[..3].iter().all(|v| v.abs_diff(191) <= 1));
}
#[test]
fn presenter() {
    let renderer = gpu();
    let mut plan = renderer.plan([1, 1], [1, 1], Settings::default()).unwrap();
    let texture = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let presenter = Presenter::new(renderer, texture.format()).unwrap();
    presenter
        .blit(plan.submit(&RED).unwrap(), &texture)
        .unwrap();
    plan.submit_texture(&texture).unwrap();
    assert_eq!(plan.download().unwrap(), RED);
}

#[test]
fn tone_map_gray_ramp() {
    use ToneMap::*;
    let samples: Vec<_> = (0..=255u8).flat_map(|v| [v, v, v, 255]).collect();
    for tone_map in [
        Clip,
        Reinhard,
        Hable,
        Mobius,
        Gamma,
        Linear,
        LinearLight,
        Bt2390,
        Bt2446a,
        Spline,
        St2094_10,
        St2094_40,
    ] {
        let target = ColorSpace {
            transfer: Transfer::Linear,
            peak: 200.,
            ..Default::default()
        };
        for ratio in [2u16, 5, 10] {
            let source = ColorSpace {
                peak: target.peak * f32::from(ratio),
                ..target
            };
            let mut plan = gpu()
                .plan(
                    [256, 1],
                    [256, 1],
                    Settings {
                        source,
                        target,
                        tone_map,
                        ..Default::default()
                    },
                )
                .unwrap();
            let out = plan.render(&samples).unwrap();
            let pixels = out.as_chunks::<4>().0;
            assert_eq!(pixels[0], BLACK);
            assert_eq!(pixels[255], [255; 4], "{tone_map:?} at {ratio}x");
            let mut prev = 0;
            for (x, &[r, g, b, a]) in (0..=255u16).zip(pixels) {
                assert_eq!([g, b, a], [r, r, 255], "{tone_map:?} at {x}");
                assert!(
                    r >= prev,
                    "{tone_map:?} at {ratio}x, step {x}: {prev} -> {r}"
                );
                prev = r;
                // Analytic checks in linear light, expressed in 8-bit code values.
                let expected = match tone_map {
                    Clip => (x * ratio).min(255) as u8,
                    LinearLight => x as u8,
                    Reinhard => (255. * f64::from(x * (ratio + 1)) / f64::from(255 + x * ratio))
                        .round() as u8,
                    _ => continue,
                };
                assert!(
                    r.abs_diff(expected) <= 1,
                    "{tone_map:?} at {x}: {r} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn dynamic_hdr10() {
    let space = ColorSpace {
        transfer: Transfer::Linear,
        peak: 1020.,
        ..Default::default()
    };
    let mut p = gpu()
        .plan(
            [1, 1],
            [1, 1],
            Settings {
                source: space,
                target: ColorSpace {
                    peak: 204.,
                    ..space
                },
                tone_map: ToneMap::St2094_40,
                ..Default::default()
            },
        )
        .unwrap();
    let pixel = [128, 128, 128, 255];
    let original = p.render(&pixel).unwrap();
    p.set_hdr10_plus(Some(Hdr10Plus {
        target_nits: 204.,
        knee: [0.2, 0.2],
        anchors: &[0.5],
    }))
    .unwrap();
    assert_eq!(p.render(&pixel).unwrap(), pixel);
    p.set_hdr10_plus(None).unwrap();
    assert_eq!(p.render(&pixel).unwrap(), original);
}

#[test]
fn motion_adaptive_fields() {
    let frame = [RED, BLUE, RED, BLUE].concat();
    for deinterlace in [Deinterlace::Yadif, Deinterlace::Bwdif] {
        let mut plan = gpu()
            .plan_with(
                [1, 4],
                [1, 4],
                Settings::default(),
                Effects {
                    geometry: Geometry {
                        field: Field::Top,
                        deinterlace,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(plan.submit(&frame).is_err());
        plan.set_neighbors(&frame, &frame).unwrap();
        // On alternating single-line stripes YADIF selects the spatial predictor,
        // while BWDIF keeps the temporal sample when motion is exactly zero.
        let expected = if deinterlace == Deinterlace::Yadif {
            RED.repeat(4)
        } else {
            frame.clone()
        };
        assert_eq!(plan.render(&frame).unwrap(), expected);
        plan.set_neighbors(&RED.repeat(4), &RED.repeat(4)).unwrap();
        assert_eq!(plan.render(&RED.repeat(4)).unwrap(), RED.repeat(4));
    }
}
#[test]
fn gpu_yuv() {
    use wgpu::{TextureFormat as T, util::DeviceExt};
    let device = gpu().device();
    let plane = |w, h, format, bytes: &[u8]| {
        device.create_texture_with_data(
            gpu().queue(),
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                texture_binding_view_dimension: None,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytes,
        )
    };
    for format in [Format::Nv12, Format::P010, Format::I420, Format::I410] {
        let ten = matches!(format, Format::I410 | Format::P010);
        let (cw, ch) = if format == Format::I410 {
            (3, 3)
        } else {
            (2, 2)
        };
        let pack = |src: Vec<u8>| match format {
            Format::P010 => src.into_iter().flat_map(|v| [0, v]).collect(),
            Format::I410 => src
                .into_iter()
                .flat_map(|v| (u16::from(v) * 4).to_le_bytes())
                .collect(),
            _ => src,
        };
        let y = pack(vec![63, 16, 235, 140, 51, 78, 92, 64, 33]);
        let c = cw * ch;
        let scalar = if ten { T::R16Uint } else { T::R8Unorm };
        let mut planes = vec![plane(3, 3, scalar, &y)];
        let mut input = y;
        if matches!(format, Format::Nv12 | Format::P010) {
            let uv = pack([102, 240].repeat(c as usize));
            planes.push(plane(
                cw,
                ch,
                if ten { T::Rg16Uint } else { T::Rg8Unorm },
                &uv,
            ));
            input.extend(uv);
        } else {
            for v in [102, 240] {
                let bytes = pack(vec![v; c as usize]);
                planes.push(plane(cw, ch, scalar, &bytes));
                input.extend(bytes);
            }
        }
        let mut p = gpu()
            .plan(
                [3, 3],
                [3, 3],
                Settings {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();
        let host = p.render(&input).unwrap();
        p.render(&vec![0; input.len()]).unwrap();
        p.submit_yuv_textures(&planes.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(p.download().unwrap(), host);
    }
}
#[test]
fn queue_and_motion() {
    use timeline::*;
    let mut queue = FrameQueue::default();
    let stripe = |col| {
        (0..64)
            .flat_map(|_| (0..64).flat_map(|x| if x == col { RED } else { BLACK }))
            .collect::<Vec<_>>()
    };
    queue.push(0., stripe(2)).unwrap();
    assert!(matches!(queue.sample(0.5, 1.).unwrap(), Sample::Pending));
    queue.push(1., stripe(4)).unwrap();
    let mut plan = gpu()
        .plan_with(
            [64, 64],
            [64, 64],
            Settings::default(),
            Effects {
                motion_compensation: true,
                ..Default::default()
            },
        )
        .unwrap();
    plan.submit_sample(queue.sample(0.5, 1.).unwrap()).unwrap();
    let out = plan.download().unwrap();
    assert_eq!(&out[12..16], &RED);
    assert_eq!(&out[8..12], &BLACK);
    assert_eq!(plan.flow().unwrap().width(), 8);
    queue.finish();
    assert!(matches!(queue.sample(2., 1.).unwrap(), Sample::End));
    assert!(queue.sample(0., 1.).is_err());
    queue.reset();
    queue.push(0., stripe(2)).unwrap();
}
#[test]
fn scene_layers() {
    use scene::*;
    let mut red = gpu().plan([1, 1], [1, 1], Settings::default()).unwrap();
    let mut blue = gpu().plan([1, 1], [1, 1], Settings::default()).unwrap();
    let layers = [
        Layer {
            z: 1,
            end: 1.,
            rect: Some([1., 0., 1., 1.]),
            ..Layer::new(blue.submit(&BLUE).unwrap())
        },
        Layer {
            fit: Fit::Fill,
            ..Layer::new(red.submit(&RED).unwrap())
        },
    ];
    let mut scene = gpu().compositor([2, 1]).unwrap();
    let mut output = gpu().plan([2, 1], [2, 1], Settings::default()).unwrap();
    output
        .submit_texture(scene.render(0., &layers).unwrap())
        .unwrap();
    assert_eq!(output.download().unwrap(), [RED, BLUE].concat());
    output
        .submit_texture(scene.render(1., &layers).unwrap())
        .unwrap();
    assert_eq!(output.download().unwrap(), RED.repeat(2));
}

#[test]
fn controls_update_cached_picture_and_snapshot_without_affecting_subtitles() {
    let mut player = gpu()
        .playback(
            [2, 1],
            PlaybackTarget::new([2, 1], wgpu::TextureFormat::Bgra8UnormSrgb),
            Settings::default(),
            Effects {
                overlay_size: Some([1, 1]),
                ..Default::default()
            },
        )
        .unwrap();
    player.video().submit(&RED.repeat(2)).unwrap();
    player.video().set_overlay([1, 0], [1, 1], &BLUE).unwrap();
    assert_eq!(player.snapshot_rgba8().unwrap(), [RED, BLUE].concat());
    player
        .video()
        .set_color_controls(ColorControls {
            saturation: -100,
            ..Default::default()
        })
        .unwrap();
    let adjusted = player.snapshot_rgba8().unwrap();
    assert_eq!(adjusted[0], adjusted[1]);
    assert_eq!(adjusted[1], adjusted[2]);
    assert_eq!(&adjusted[4..], &BLUE);
    assert!(
        player
            .video()
            .set_color_controls(ColorControls {
                hue: 181,
                ..Default::default()
            })
            .is_err()
    );
    player
        .video()
        .set_color_controls(ColorControls::default())
        .unwrap();
    assert_eq!(player.snapshot_rgba8().unwrap(), [RED, BLUE].concat());
}

#[test]
fn color_controls_direct_and_staged_match() {
    let mut direct = gpu().plan([1, 1], [1, 1], Settings::default()).unwrap();
    let sample = [130, 85, 190, 255];
    let neutral = direct.render(&sample).unwrap();
    for controls in [
        ColorControls {
            brightness: 10,
            ..Default::default()
        },
        ColorControls {
            contrast: 40,
            ..Default::default()
        },
        ColorControls {
            hue: -90,
            ..Default::default()
        },
        ColorControls {
            temperature: 60,
            ..Default::default()
        },
        ColorControls {
            gamma: 50,
            ..Default::default()
        },
        ColorControls {
            saturation: -100,
            ..Default::default()
        },
    ] {
        direct.set_color_controls(controls).unwrap();
        direct.resubmit().unwrap();
        let changed = direct.download().unwrap();
        assert_ne!(changed, neutral);
        let mut staged = gpu()
            .plan_with(
                [1, 1],
                [1, 1],
                Settings::default(),
                Effects {
                    controls,
                    overlay_size: Some([1, 1]),
                    ..Default::default()
                },
            )
            .unwrap();
        let compare = staged.render(&sample).unwrap();
        assert!(changed.iter().zip(compare).all(|(a, b)| a.abs_diff(b) <= 1));
    }
}

#[test]
fn fractional_crop_and_vertical_flip() {
    let make = |rect| {
        gpu().plan_with(
            [2, 2],
            [1, 2],
            Settings::default(),
            Effects {
                geometry: Geometry {
                    crop_f32: Some(rect),
                    flip_y: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    };
    let out = make([0.5, 0., 1., 2.])
        .unwrap()
        .render(&[RED, BLUE, BLACK, BLACK].concat())
        .unwrap();
    assert_eq!(&out[..4], &BLACK);
    assert!(out[4].abs_diff(188) <= 1 && out[6].abs_diff(188) <= 1);
    assert!(make([0., 0., f32::NAN, 1.]).is_err());
    assert!(make([1.25, 0., 1., 1.]).is_err());
}

#[test]
fn rgba_temporal_references_stay_on_gpu() {
    let pixels = [RED, BLUE, RED, BLUE].concat();
    let mut src = gpu().plan([1, 4], [1, 4], Settings::default()).unwrap();
    let reference = src.submit(&pixels).unwrap();
    let mut plan = gpu()
        .plan_with(
            [1, 4],
            [1, 4],
            Settings::default(),
            Effects {
                geometry: Geometry {
                    field: Field::Top,
                    deinterlace: Deinterlace::Bwdif,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
    plan.set_texture_neighbor(Neighbor::Previous, reference)
        .unwrap();
    assert!(plan.submit_texture(reference).is_err());
    plan.set_texture_neighbor(Neighbor::Next, reference)
        .unwrap();
    plan.submit_texture(reference).unwrap();
    assert_eq!(plan.download().unwrap(), pixels);
}

#[test]
fn shared_pipeline_cache() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    if !adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return;
    }
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PIPELINE_CACHE,
        ..Default::default()
    }))
    .unwrap();
    let renderer = Renderer::from_device(d.clone(), q.clone());
    let cache = renderer.pipeline_cache().unwrap();
    let bytes = cache.get_data().unwrap();
    assert!(!bytes.is_empty());
    // SAFETY: bytes were obtained from the same live device above.
    let restored = unsafe {
        d.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: None,
            data: Some(&bytes),
            fallback: false,
        })
    };
    let warm = Renderer::with_pipeline_cache(d, q, Some(restored));
    assert_eq!(
        warm.plan([1, 1], [1, 1], Settings::default())
            .unwrap()
            .render(&RED)
            .unwrap(),
        RED
    );
}

#[test]
fn zoom_pan_composes_with_active_area() {
    let original = Geometry {
        crop: Some([1, 2, 7, 5]),
        ..Default::default()
    };
    let zoom = original.zoom_pan([9, 9], 2., [1., -1.]).unwrap();
    assert_eq!(zoom.crop, None);
    assert_eq!(zoom.crop_f32, Some([4.5, 2., 3.5, 2.5]));
    assert!(original.zoom_pan([9, 9], 0., [0., 0.]).is_err());
}
