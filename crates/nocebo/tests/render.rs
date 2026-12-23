use nocebo::{color::*, *};

fn near(actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.abs_diff(*b) <= 1),
        "{actual:?} vs {expected:?}"
    );
}

#[test]
fn render_frames() {
    let gpu = pollster::block_on(Renderer::new()).unwrap();
    let defaults = Settings::default();
    assert!(matches!(
        gpu.plan([0, 1], [2, 2], defaults),
        Err(Error::Size)
    ));
    let mut identity = gpu.plan([3, 5], [3, 5], defaults).unwrap();
    assert!(matches!(identity.submit(&[0]), Err(Error::Length { .. })));
    for pixel in [[3, 17, 195, 255], [255, 64, 1, 17]] {
        let input = pixel.repeat(15);
        near(&identity.render(&input).unwrap(), &input);
    }
    for format in [Format::Nv12, Format::I420, Format::P010] {
        let mut frame = vec![16, 235, 16, 235, 16, 235, 16, 235, 16];
        frame.extend([128; 8]);
        if matches!(format, Format::P010) {
            frame = frame.into_iter().flat_map(|v| [0, v]).collect();
        }
        let mut plan = gpu
            .plan([3, 3], [3, 3], Settings { format, ..defaults })
            .unwrap();
        let out = plan.render(&frame).unwrap();
        for (i, pixel) in out.as_chunks::<4>().0.iter().enumerate() {
            let v = if i % 2 == 0 { 0 } else { 255 };
            near(pixel, &[v, v, v, 255]);
        }
    }
    let mut red = gpu
        .plan(
            [1, 1],
            [1, 1],
            Settings {
                format: Format::Nv12,
                ..defaults
            },
        )
        .unwrap();
    near(&red.render(&[63, 102, 240]).unwrap(), &[255, 1, 0, 255]);
    let mut bilinear = gpu
        .plan(
            [2, 1],
            [1, 1],
            Settings {
                filter: Filter::Bilinear,
                ..defaults
            },
        )
        .unwrap();
    near(
        &bilinear
            .render(&[0, 0, 0, 255, 255, 255, 255, 255])
            .unwrap(),
        &[188, 188, 188, 255],
    );
    near(
        &bilinear.render(&[255, 0, 0, 0, 0, 0, 255, 255]).unwrap(),
        &[0, 0, 255, 128],
    );
    for filter in [
        Filter::Nearest,
        Filter::Bilinear,
        Filter::Lanczos3,
        Filter::Mitchell,
        Filter::Spline36,
        Filter::CatmullRom,
    ] {
        for dst in [[13, 2], [2, 13]] {
            let mut plan = gpu
                .plan([5, 7], dst, Settings { filter, ..defaults })
                .unwrap();
            let color = [67, 132, 240, 222];
            near(&plan.render(&color.repeat(35)).unwrap(), &color.repeat(26));
        }
    }
    let mut pq = gpu
        .plan(
            [1, 1],
            [1, 1],
            Settings {
                source: ColorSpace {
                    transfer: Transfer::Pq,
                    peak: 1000.,
                    primaries: Primaries::Bt2020,
                },
                target: ColorSpace {
                    transfer: Transfer::Linear,
                    peak: 200.,
                    ..Default::default()
                },
                ..defaults
            },
        )
        .unwrap();
    // PQ code 130 corresponds to about 101.7 nits.
    near(
        &pq.render(&[130, 130, 130, 255]).unwrap(),
        &[130, 130, 130, 255],
    );
    for transfer in [
        Transfer::Hlg,
        Transfer::Pq,
        Transfer::Gamma22,
        Transfer::Bt1886,
    ] {
        let space = ColorSpace {
            transfer,
            peak: if transfer == Transfer::Pq {
                10000.
            } else {
                1000.
            },
            primaries: Primaries::Bt2020,
        };
        let mut plan = gpu
            .plan(
                [3, 1],
                [3, 1],
                Settings {
                    source: space,
                    target: space,
                    ..defaults
                },
            )
            .unwrap();
        let pixels = [0, 0, 0, 255, 64, 127, 192, 255, 255, 255, 255, 255];
        near(&plan.render(&pixels).unwrap(), &pixels);
    }
    for tone_map in [ToneMap::Hable, ToneMap::Reinhard] {
        let mut plan = gpu
            .plan(
                [3, 1],
                [3, 1],
                Settings {
                    source: ColorSpace {
                        peak: 1000.,
                        transfer: Transfer::Linear,
                        ..Default::default()
                    },
                    target: ColorSpace {
                        peak: 200.,
                        transfer: Transfer::Linear,
                        ..Default::default()
                    },
                    tone_map,
                    ..defaults
                },
            )
            .unwrap();
        let out = plan
            .render(&[0, 0, 0, 255, 51, 51, 51, 255, 255, 255, 255, 255])
            .unwrap();
        near(&out[..4], &[0, 0, 0, 255]);
        near(&out[8..], &[255; 4]);
        assert!((1..255).contains(&out[4]));
        if tone_map == ToneMap::Reinhard {
            near(&out[4..8], &[153, 153, 153, 255]);
        }
    }
    let mut plan = gpu
        .plan(
            [1, 1],
            [8, 8],
            Settings {
                dither: Some(1),
                ..defaults
            },
        )
        .unwrap();
    let out = plan.render(&[128, 128, 128, 255]).unwrap();
    assert_eq!(out.iter().step_by(4).filter(|&&v| v == 255).count(), 32);
    let mut plan = gpu
        .plan(
            [8, 8],
            [8, 8],
            Settings {
                deband: Some(Deband {
                    grain: 50.,
                    ..Default::default()
                }),
                ..defaults
            },
        )
        .unwrap();
    let gray = [128, 128, 128, 170].repeat(64);
    let noisy = plan.render(&gray).unwrap();
    assert_ne!(gray, noisy);
    assert_eq!(noisy, plan.render(&gray).unwrap());
    assert!(noisy.as_chunks::<4>().0.iter().all(|p| p[3] == 170));
    let black = [0, 0, 0, 255].repeat(64);
    near(&plan.render(&black).unwrap(), &black);
}

#[test]
fn direct_matches_multistage() {
    let gpu = pollster::block_on(Renderer::new()).unwrap();
    let size = [33, 17];
    for format in [
        Format::Rgba8,
        Format::Bgra8,
        Format::Nv12,
        Format::P010,
        Format::I444,
    ] {
        let mut settings = Settings {
            format,
            ..Default::default()
        };
        if format == Format::Nv12 {
            settings.source.transfer = Transfer::Bt1886;
        }
        if format == Format::P010 {
            settings.source.transfer = Transfer::Pq;
            settings.source.peak = 1000.;
            settings.tone_map = ToneMap::Reinhard;
        }
        let data: Vec<_> = (0..format.byte_len(size).unwrap())
            .map(|i| (i * 173 + i / 7) as u8)
            .collect();
        let mut direct = gpu.plan(size, size, settings).unwrap();
        let mut generic = pollster::block_on(gpu.plan_with_hook(
            size,
            size,
            settings,
            Effects::default(),
            "fn hook(rgb:vec3f,pos:vec2u)->vec3f {return rgb;}",
        ))
        .unwrap();
        let a = direct.render(&data).unwrap();
        let b = generic.render(&data).unwrap();
        let error = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(error <= 1, "{format:?}: max channel difference {error}");
    }
}
#[test]
fn linear_light_checkerboard() {
    let gpu = pollster::block_on(Renderer::new()).unwrap();
    let pixels: Vec<u8> = (0..4096)
        .flat_map(|i| {
            let v = if (i + i / 64) % 2 == 0 { 255 } else { 0 };
            [v, v, v, 255]
        })
        .collect();
    let mut plan = gpu
        .plan(
            [64, 64],
            [4, 4],
            Settings {
                filter: Filter::Bilinear,
                ..Default::default()
            },
        )
        .unwrap();
    near(
        &plan.render(&pixels).unwrap(),
        &[188, 188, 188, 255].repeat(16),
    );
}

#[test]
fn mapped_rows_and_repeat() {
    let gpu = pollster::block_on(Renderer::new()).unwrap();
    for w in [3, 64] {
        let mut plan = gpu.plan([w, 2], [w, 2], Settings::default()).unwrap();
        let mut pixels = [2, 17, 31, 255].repeat(w as usize);
        pixels.extend([97, 98, 99, 255].repeat(w as usize));
        plan.render_mapped(&pixels, |data, stride, row| {
            assert_eq!(row, 4 * w as usize);
            assert_eq!(stride, 256);
            near(&data[..row], &pixels[..row]);
            near(&data[stride..stride + row], &pixels[row..]);
        })
        .unwrap();
        plan.resubmit().unwrap();
        near(&plan.download().unwrap(), &pixels);
    }
}
