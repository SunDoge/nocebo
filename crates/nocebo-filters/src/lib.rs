//! Sample-center resampling, with mirrored support outside the visible image.
use std::{f64::consts::PI, num::NonZeroU16};
pub mod dither;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Bilinear,
    CatmullRom,
    Mitchell,
    Spline36,
    #[default]
    Lanczos3,
    EwaLanczos,
}
#[derive(Clone, Debug)]
pub struct Taps {
    pub first: u32,
    pub weights: Vec<f32>,
}
pub const EWA_RADIUS: f64 = 3.238315484166236;

fn cardinal(t: f64) -> f64 {
    if t.abs() < 1e-12 { 1. } else { t.sin() / t }
}
fn disk(t: f64) -> f64 {
    if t.abs() < 1e-12 {
        1.
    } else {
        libm::j1(t) / (0.5 * t)
    }
}

// Mitchell-Netravali family, evaluated in a power basis.
fn cubic(x: f64, b: f64, c: f64) -> f64 {
    let coefficients = if x < 1. {
        [
            6. - 2. * b,
            0.,
            -18. + 12. * b + 6. * c,
            12. - 9. * b - 6. * c,
        ]
    } else {
        [
            4. * b + 24. * c,
            -12. * b - 48. * c,
            6. * b + 30. * c,
            -b - 6. * c,
        ]
    };
    coefficients
        .into_iter()
        .rev()
        .fold(0., |acc, k| acc * x + k)
        / 6.
}
// Interpolate a unit impulse on a six-point stencil. The interior second
// derivatives solve the natural spline tridiagonal system with diagonal 4.
fn spline(x: f64) -> f64 {
    let i = x.floor() as usize;
    let t = x.fract();
    let mut main = [4.; 4];
    let mut rhs = [0.; 4];
    let delta = |k: usize| if k + i == 2 { 1. } else { 0. };
    for j in 0..4 {
        rhs[j] = delta(j) + delta(j + 2) - 2. * delta(j + 1);
        if j > 0 {
            main[j] -= 1. / main[j - 1];
            rhs[j] -= rhs[j - 1] / main[j - 1];
        }
    }
    let mut right = 0.;
    for j in (2..4).rev() {
        right = (rhs[j] - right) / main[j];
    }
    let left = (rhs[1] - right) / main[1];
    let u = 1. - t;
    delta(2) * u + delta(3) * t + left * (u * u * u - u) + right * (t * t * t - t)
}
impl Filter {
    fn support(self) -> f64 {
        match self {
            Self::Nearest => 0.5,
            Self::Bilinear => 1.,
            Self::CatmullRom | Self::Mitchell => 2.,
            Self::EwaLanczos => EWA_RADIUS,
            _ => 3.,
        }
    }
    pub fn weight(self, distance: f64) -> f64 {
        let t = distance.abs();
        if t >= self.support() {
            return 0.;
        }
        match self {
            Self::Nearest => 1.,
            Self::Bilinear => 1. - t,
            Self::CatmullRom => cubic(t, 0., 0.5),
            Self::Mitchell => cubic(t, 1. / 3., 1. / 3.) / cubic(0., 1. / 3., 1. / 3.),
            Self::Spline36 => spline(t),
            Self::Lanczos3 => cardinal(t * PI) * cardinal(t * PI / 3.),
            Self::EwaLanczos => disk(t * PI) * disk(t * 3.8317059702075125 / EWA_RADIUS),
        }
    }
    pub fn axis(self, src: NonZeroU16, dst: NonZeroU16) -> Vec<Taps> {
        let input = i32::from(src.get());
        let ratio = f64::from(src.get()) / f64::from(dst.get());
        let spacing = ratio.max(1.);
        let extent = self.support() * spacing;
        let reflect = |j: i32| {
            let v = j.rem_euclid(2 * input);
            v.min(2 * input - 1 - v)
        };
        (0..dst.get())
            .map(|index| {
                let midpoint = (0.5 + f64::from(index)) * ratio;
                if self == Self::Nearest || src == dst {
                    return Taps {
                        first: midpoint as u32,
                        weights: vec![1.],
                    };
                }
                let center = midpoint - 0.5;
                let range = (center - extent).ceil() as i32..=(center + extent).floor() as i32;
                let (a, b) = range
                    .clone()
                    .map(reflect)
                    .fold((input, 0), |(a, b), j| (a.min(j), b.max(j)));
                let mut weights = vec![0.; (b - a + 1) as usize];
                for j in range {
                    weights[(reflect(j) - a) as usize] +=
                        self.weight((center - f64::from(j)) / spacing);
                }
                let norm = weights.iter().sum::<f64>().recip();
                Taps {
                    first: a as u32,
                    weights: weights.into_iter().map(|x| (x * norm) as f32).collect(),
                }
            })
            .collect()
    }
}
pub fn ewa_table() -> Vec<f32> {
    // Uniform radial samples plus a zero sentinel.
    (0..=2048)
        .map(|i| Filter::EwaLanczos.weight(EWA_RADIUS * f64::from(i) / 2048.) as f32)
        .chain([0.])
        .collect()
}
#[test]
fn test_resampling() {
    use Filter::*;
    for f in [
        CatmullRom, Nearest, Mitchell, Bilinear, Lanczos3, Spline36, EwaLanczos,
    ] {
        assert!((f.weight(0.) - 1.).abs() < 1e-8);
        for (src, dst) in [(2, 17), (16, 11), (45, 1), (7, 7), (1, 3)] {
            for row in f.axis(NonZeroU16::new(src).unwrap(), NonZeroU16::new(dst).unwrap()) {
                assert!(row.first as usize + row.weights.len() <= usize::from(src));
                assert!((row.weights.iter().sum::<f32>() - 1.).abs() < 1e-5);
            }
        }
    }
}
