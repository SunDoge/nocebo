use nocebo_ir::{Layer, Network};
fn layer(inputs: &[usize], output: usize) -> Layer {
    Layer {
        inputs: inputs.to_vec(),
        output,
    }
}
#[test]
fn redefinitions_use_distinct_images_until_last_read() {
    let mut ir = String::new();
    let plan = Network::inspect(
        [9, 7],
        &[
            layer(&[0], 5),
            layer(&[5], 5),
            layer(&[5], 9),
            layer(&[0, 9], 0),
        ],
        |s| ir = s.to_string(),
    )
    .unwrap();
    assert!(ir.contains("tensor.pixel_shuffle"));
    assert!(ir.contains("video.to_tensor") && ir.contains("video.from_tensor"));
    assert!(ir.contains("tensor.ranked") && ir.contains("nhwc") && ir.contains("f16"));
    assert_eq!(plan.input.shape(), [1, 7, 9, 4]);
    assert_eq!(plan.output.shape(), [1, 14, 18, 4]);
    assert_eq!(plan.features.len(), plan.temporaries);
    assert_eq!(plan.features[0].byte_len(), 7 * 9 * 4 * 2);
    assert_eq!(plan.doubled, [18, 14]);
    assert_eq!(plan.temporaries, 2);
    assert_eq!(plan.layers[2], layer(&[2], 1));
}
#[test]
fn branch_stays_live_until_merge() {
    let layers = [
        layer(&[0], 1),
        layer(&[1], 2),
        layer(&[1, 2], 3),
        layer(&[0, 3], 0),
    ];
    assert_eq!(Network::compile([4, 4], &layers).unwrap().temporaries, 3);
    assert!(Network::compile([4, 4], &layers[1..]).is_err());
    assert!(Network::compile([4, 4], &layers[..3]).is_err());
    assert!(Network::compile([u32::MAX, 2], &layers).is_err());
}

#[test]
fn streaming_retains_boundaries_and_reuses_scratch() {
    let layers = [layer(&[0], 1), layer(&[0, 1], 0)];
    let normal = Network::compile([32, 16], &layers).unwrap();
    let mut dump = String::new();
    let stream = Network::streaming([32, 16], &layers, |ir| dump = ir.to_string()).unwrap();
    for op in [
        "temporal.next",
        "video.linear_sample",
        "temporal.on_deadline",
    ] {
        assert!(dump.contains(op));
    }
    assert!(normal.temporal.is_none());
    let plan = stream.temporal.unwrap();
    assert_eq!(plan.lookahead(), 1);
    assert_eq!(plan.slots(), 2);
    assert_eq!(normal.features, stream.features);
    assert_eq!(normal.layers, stream.layers);
}

#[test]
fn buffered_depth_is_bounded_and_lowered_from_frame_offsets() {
    let layers = [layer(&[0], 1), layer(&[0, 1], 0)];
    for depth in [1, 3, 7] {
        let mut ir = String::new();
        let net =
            Network::buffered([32, 16], &layers, depth, |module| ir = module.to_string()).unwrap();
        assert_eq!(ir.matches("temporal.next").count(), depth);
        assert_eq!(net.temporal.unwrap().slots(), depth + 1);
        assert_eq!(net.temporaries, 1);
    }
    for invalid in [0, 8, usize::MAX] {
        assert!(Network::buffered([32, 16], &layers, invalid, |_| {}).is_err());
    }
}
