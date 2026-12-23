use nocebo_ir::{Error, Program, Schedule, Stage::*};
#[test]
fn identity_and_fusion() {
    for ewa in [false, true] {
        let mut p = Program::new([16, 17], [16, 17]);
        p.ewa = ewa;
        let (schedule, before, after) = p.inspect().unwrap();
        assert_eq!(schedule, Schedule::Direct);
        assert!(before.contains(if ewa { "video.ewa" } else { "video.resize" }));
        assert!(after.contains("video.direct"));
        assert!(!after.contains("video.ewa") && !after.contains("video.resize"));
    }
}
#[test]
fn effects_block_direct() {
    let p = Program::new([32, 32], [32, 32]);
    for (extended_decode, extended_encode) in [(true, false), (false, true), (true, true)] {
        assert_eq!(
            Program {
                extended_decode,
                extended_encode,
                ..p
            }
            .compile()
            .unwrap(),
            Schedule::Staged(vec![])
        );
    }
    for (transform, detect_peak, stages) in [
        (Some(p.source), false, vec![Transform(p.source)]),
        (None, true, vec![MeasurePeak(p.source)]),
        (
            Some(p.source),
            true,
            vec![Transform(p.source), MeasurePeak(p.source)],
        ),
    ] {
        assert_eq!(
            Program {
                transform,
                detect_peak,
                ..p
            }
            .compile()
            .unwrap(),
            Schedule::Staged(stages)
        );
    }
}
#[test]
fn resize_orders() {
    let s = [32, 16];
    for (dst, steps) in [
        ([16, 16], vec![Horizontal([16, 16])]),
        ([32, 8], vec![Vertical([32, 8])]),
        ([64, 8], vec![Vertical([32, 8]), Horizontal([64, 8])]),
        ([16, 8], vec![Horizontal([16, 16]), Vertical([16, 8])]),
    ] {
        let mut p = Program::new(s, dst);
        assert_eq!(p.compile().unwrap(), Schedule::Staged(steps));
        p.ewa = true;
        assert_eq!(p.compile().unwrap(), Schedule::Staged(vec![Ewa(dst)]));
    }
}
#[test]
fn transformed_dimensions_drive_scaling() {
    let mut p = Program::new([32, 16], [16, 32]);
    p.transform = Some([16, 32]);
    p.detect_peak = true;
    let (schedule, _, after) = p.inspect().unwrap();
    assert_eq!(
        schedule,
        Schedule::Staged(vec![Transform(p.target), MeasurePeak(p.target)])
    );
    assert!(after.find("video.transform").unwrap() < after.find("video.measure_peak").unwrap());
    assert!(after.contains("video.display_encode"));
    p.transform = Some([0, 32]);
    assert!(matches!(p.compile(), Err(Error::Image)));
}

#[test]
fn playback_tail_and_pixel_aspect() {
    use nocebo_ir::{Fit, Viewport};
    let mut p = Program::new([720, 576], [1920, 1080]);
    let mut viewport = Viewport {
        size: p.target,
        fit: Fit::Contain,
        pixel_aspect: [16, 15],
        overlay: true,
        dither: true,
    };
    let (schedule, dumps) = p.inspect_playback(viewport).unwrap();
    assert_eq!(schedule.video_size, [1440, 1080]);
    assert_eq!(schedule.offset, [240, 0]);
    assert!(schedule.sample_planes && schedule.overlay && schedule.dither);
    for dump in dumps {
        let mut text = dump.as_str();
        for name in [
            "video.display ",
            "video.place ",
            "video.overlay_linear ",
            "video.encode ",
            "video.dither ",
            "video.present ",
        ] {
            text = text.split_once(name).unwrap().1;
        }
    }
    p.extended_decode = true;
    viewport.fit = Fit::Cover;
    let cover = p.playback(viewport).unwrap();
    assert!(!cover.sample_planes);
    assert_eq!(cover.video_size, [1920, 1440]);
    assert_eq!(cover.offset, [0, -180]);
    viewport.pixel_aspect = [0, 1];
    assert!(p.playback(viewport).is_err());
}
