//! D65 RGB spaces and scene/display units. See W3C CSS Color 4 and ITU-R BT.2100.
use glam::{DMat3, DVec3};
pub mod lut;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Primaries {
    #[default]
    Bt709,
    DisplayP3,
    Bt2020,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    #[default]
    Bt709,
    Bt601,
    Bt2020,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    #[default]
    Limited,
    Full,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ChromaLocation {
    Left,
    TopLeft,
    #[default]
    Center,
}
#[derive(Debug, Default, Clone, Copy)]
pub struct Yuv {
    pub range: Range,
    pub location: ChromaLocation,
    pub matrix: Matrix,
}

// These IDs are shared with the GPU.
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    #[default]
    Srgb = 1,
    Linear = 0,
    Gamma22 = 4,
    Bt1886 = 2,
    Hlg = 5,
    Pq = 3,
}
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ToneMap {
    #[default]
    Clip = 0,
    LinearLight = 6,
    Linear = 5,
    Reinhard = 1,
    Hable = 2,
    Mobius = 3,
    Gamma = 4,
    Bt2390 = 7,
    Bt2446a = 8,
    Spline = 9,
    St2094_10 = 10,
    St2094_40 = 11,
}
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GamutMap {
    #[default]
    Clip = 0,
    Highlight = 2,
    Desaturate = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct ColorSpace {
    pub transfer: Transfer,
    pub primaries: Primaries,
    pub peak: f32,
}
pub const REFERENCE_WHITE: f32 = 203.;
impl Default for ColorSpace {
    fn default() -> Self {
        Self {
            peak: REFERENCE_WHITE,
            transfer: Transfer::Srgb,
            primaries: Primaries::Bt709,
        }
    }
}
impl Matrix {
    pub fn luma(self) -> [f32; 2] {
        let (r, b) = match self {
            Self::Bt601 => (2990, 1140),
            Self::Bt709 => (2126, 722),
            Self::Bt2020 => (2627, 593),
        };
        [r, b].map(|n| n as f32 * 0.0001)
    }
}
impl Primaries {
    // Solve for the three primary intensities giving the D65 white point.
    fn basis(self) -> DMat3 {
        let coordinates = match self {
            Self::DisplayP3 => [[680, 320], [265, 690], [150, 60]],
            Self::Bt2020 => [[708, 292], [170, 797], [131, 46]],
            Self::Bt709 => [[640, 330], [300, 600], [150, 60]],
        };
        let [r, g, b] =
            coordinates.map(|[x, y]| DVec3::new(x as f64, y as f64, (1000 - x - y) as f64));
        let rays = DMat3::from_cols(r, g, b);
        let white = DVec3::new(3127., 3290., 3583.) / 3290.;
        rays * DMat3::from_diagonal(rays.inverse() * white)
    }
    pub fn luma(self) -> [f32; 3] {
        self.basis().row(1).as_vec3().to_array()
    }
    pub fn conversion_to(self, destination: Self) -> [[f32; 3]; 3] {
        let map = if self == destination {
            DMat3::IDENTITY
        } else {
            destination.basis().inverse() * self.basis()
        };
        std::array::from_fn(|row| map.row(row).as_vec3().to_array())
    }
}
impl ColorSpace {
    pub fn hlg_params(self) -> [f32; 4] {
        let system_gamma = 1.2 + 0.42 * (self.peak / 1000.).log10();
        let [r, g, b] = self.primaries.luma();
        [r, g, b, system_gamma.max(0.1)]
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrScale {
    Pq,
    Nits,
    Normalized,
    Sqrt,
}

// ST 2084 with integer ratios to avoid rounding coefficients.
fn pq_light(code: f64) -> f64 {
    let u = code.min(1.).powf(32. / 2523.);
    let v = (4096. * u - 3424.).max(0.) / (77216. - 76544. * u);
    10000. * v.powf(16384. / 2610.)
}
fn pq_signal(light: f64) -> f64 {
    let p = (light * 0.0001).powf(2610. / 16384.);
    ((3424. + 77216. * p) / (4096. + 76544. * p)).powf(2523. / 32.)
}
impl HdrScale {
    pub fn convert(self, dst: Self, value: f32) -> f32 {
        if self == dst || value == 0.0 {
            return value;
        }
        let white = f64::from(REFERENCE_WHITE);
        let n = f64::from(value.max(0.));
        let light = match self {
            Self::Nits => n,
            Self::Pq => pq_light(n),
            Self::Normalized => white * n,
            Self::Sqrt => white * n * n,
        };
        (match dst {
            Self::Nits => light,
            Self::Normalized => light / white,
            Self::Sqrt => (light / white).sqrt(),
            Self::Pq => pq_signal(light),
        }) as f32
    }
}
#[test]
fn color_invariants() {
    use Primaries::*;
    for p in [Bt709, DisplayP3, Bt2020] {
        for q in [Bt709, DisplayP3, Bt2020] {
            for row in p.conversion_to(q) {
                assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-6);
            }
        }
    }
    assert!((Bt709.luma()[0] - 0.21264).abs() < 0.00001);
    assert!((HdrScale::Nits.convert(HdrScale::Pq, 100.) - 0.5080784).abs() < 1e-6);
    assert!((HdrScale::Pq.convert(HdrScale::Nits, 1.) - 10000.).abs() < 0.01);
}

impl Primaries {
    /// Inverse cone response, using the Hunt–Pointer–Estevez XYZ basis
    /// normalized so that equal LMS coordinates map to neutral D65.
    pub fn lms_to_rgb(self) -> [[f32; 3]; 3] {
        let xyz_to_cone = DMat3::from_cols_array_2d(&[
            [0.38971, 0.68898, -0.07868],
            [-0.22981, 1.18340, 0.04641],
            [0., 0., 1.],
        ])
        .transpose();
        let response = xyz_to_cone * self.basis();
        let inv = response.inverse() * DMat3::from_diagonal(response * DVec3::ONE);
        inv.transpose().as_mat3().to_cols_array_2d()
    }
}
