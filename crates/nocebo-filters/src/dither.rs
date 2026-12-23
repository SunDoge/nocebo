//! Threshold screens. The noise screen ranks the high-frequency component
//! of a reproducible random field on a torus.
#[derive(Clone, Copy, Debug, Default)]
pub enum Dither {
    #[default]
    Bayer,
    WhiteNoise,
    BlueNoise,
}

pub fn bayer(size: usize) -> Option<Vec<f32>> {
    if size > 4096 || !size.is_power_of_two() {
        return None;
    }
    let levels = size.ilog2();
    Some(
        (0..size * size)
            .map(|i| {
                let x = i % size;
                let y = i / size;
                let n = (0..levels).fold(0, |v, k| {
                    4 * v + [0, 2, 3, 1][((x >> k) & 1) + 2 * ((y >> k) & 1)]
                });
                n as f32 / (size * size) as f32
            })
            .collect(),
    )
}

pub fn blue_noise(size: usize) -> Option<Vec<f32>> {
    if size > 256 || !size.is_power_of_two() {
        return None;
    }
    let count = size * size;
    let mut state = 0x7fd324b1u64;
    let mut samples: Vec<f64> = (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as f64 / 4294967296.
        })
        .collect();
    let mut order: Vec<_> = (0..count).collect();
    let mut high = vec![0.; count];
    for _ in 0..6 {
        for (i, v) in high.iter_mut().enumerate() {
            let (x, y) = (i % size, i / size);
            let mut sum = 0.;
            for (j, w) in [1., 2., 1.].into_iter().enumerate() {
                let row = (y + size + j - 1) % size * size;
                sum += w
                    * (samples[row + (x + size - 1) % size]
                        + 2. * samples[row + x]
                        + samples[row + (x + 1) % size]);
            }
            *v = samples[i] - sum / 16.;
        }
        order.sort_unstable_by(|&i, &j| high[i].total_cmp(&high[j]));
        for (rank, &i) in order.iter().enumerate() {
            samples[i] = rank as f64 / count as f64;
        }
    }
    Some(samples.into_iter().map(|v| v as f32).collect())
}
#[test]
fn ranked() {
    for mut tile in [blue_noise(32).unwrap(), bayer(32).unwrap()] {
        tile.sort_by(f32::total_cmp);
        assert!(tile.iter().enumerate().all(|(i, &v)| v * 1024. == i as f32));
    }
}
