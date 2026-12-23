//! Statistical film grain. Uses generated random fields, not a reference
//! codec's normative sequence. Tile values are in eight-bit code units.
#[derive(Debug, snafu::Snafu)]
#[snafu(display("grain settings outside the supported range"))]
pub struct Error;

#[derive(Debug, Clone, Copy)]
pub enum Grain<'a> {
    Av1(&'a Av1),
    H274(&'a H274),
}
#[derive(Clone, Debug)]
pub struct Av1 {
    pub points: [Vec<[u8; 2]>; 3],
    pub chroma_from_luma: bool,
    pub uv: [[i16; 3]; 2],
    pub seed: u16,
    pub overlap: bool,
    pub ar_lag: u8,
    pub ar_coeffs: [[i8; 25]; 3],
    pub ar_shift: u8,
    pub grain_scale_shift: u8,
    pub scaling_shift: u8,
}
impl Default for Av1 {
    fn default() -> Self {
        Self {
            points: Default::default(),
            chroma_from_luma: false,
            uv: [[0, 64, 0]; 2],
            seed: 1,
            overlap: false,
            ar_lag: 0,
            ar_coeffs: [[0; 25]; 3],
            ar_shift: 6,
            grain_scale_shift: 0,
            scaling_shift: 8,
        }
    }
}
#[derive(Debug, Clone)]
pub struct H274 {
    pub intervals: [Vec<Interval>; 3],
    pub log2_scale: u8,
    pub seed: u32,
}
#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub cutoff: [u8; 2],
    pub scale: u8,
    pub range: [u8; 2],
}

const SIDE: usize = 64;
const AREA: usize = SIDE * SIDE;
struct Noise(u64);
impl Noise {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 + 0.5) / 16777216.
    }
    fn normal(&mut self) -> f32 {
        (-2. * self.unit().ln()).sqrt() * (std::f32::consts::TAU * self.unit()).cos()
    }
}

// Build an autoregressive field with a warm-up margin discarded on all sides.
fn autoregressive(model: &Av1, channel: usize, noise: &mut Noise, luma: &[f32]) -> Vec<f32> {
    let lag = model.ar_lag as isize;
    let history: Vec<_> = (-lag..=0)
        .flat_map(|row| (-lag..=lag).map(move |col| row * 80 + col))
        .take_while(|&k| k < 0)
        .collect();
    let alpha = &model.ar_coeffs[channel];
    let sigma = 32.0 / (1u32 << model.grain_scale_shift) as f32;
    let mut field = vec![0f32; 80 * 80];
    let mut result = Vec::with_capacity(AREA);
    for y in 4usize..72 {
        for x in 4..72 {
            let i = y * 80 + x;
            let mut pred = history
                .iter()
                .zip(alpha)
                .map(|(&k, &a)| field[i.wrapping_add_signed(k)] * f32::from(a))
                .sum::<f32>();
            if x >= 8 && y >= 8 && !luma.is_empty() && !model.points[0].is_empty() {
                pred += luma[result.len()] * f32::from(alpha[history.len()]);
            }
            field[i] = (sigma * noise.normal() + pred / (1u32 << model.ar_shift) as f32)
                .clamp(-128., 127.);
            if x >= 8 && y >= 8 {
                result.push(field[i]);
            }
        }
    }
    result
}
// Random Fourier synthesis on a periodic lattice, with a rectangular passband.
fn bandlimited(cutoff: [u8; 2], noise: &mut Noise) -> Vec<f32> {
    let mut tile = vec![0.; AREA];
    let [fx, fy] = cutoff.map(|v| 2 * (i32::from(v) + 1));
    for _ in 0..96 {
        let draw = |f: i32, u: f32| (u * (2 * f + 1) as f32) as i32 - f;
        let dx = draw(fx, noise.unit());
        let dy = draw(fy, noise.unit());
        if dx == 0 && dy == 0 {
            continue;
        }
        let phase = noise.unit();
        let sine: [f32; SIDE] =
            std::array::from_fn(|n| ((n as f32 / 64. + phase) * std::f32::consts::TAU).sin());
        for (i, v) in tile.iter_mut().enumerate() {
            let k = dx * (i % SIDE) as i32 + dy * (i / SIDE) as i32;
            *v += sine[(k & 63) as usize];
        }
    }
    let norm = 32. * (AREA as f32 / tile.iter().map(|x| x * x).sum::<f32>().max(1.)).sqrt();
    for v in &mut tile {
        *v *= norm;
    }
    tile
}
fn strength(points: &[[u8; 2]], x: u8) -> f32 {
    let i = points.partition_point(|p| p[0] < x);
    match (points.get(i.wrapping_sub(1)), points.get(i)) {
        (Some(&[a, b]), Some(&[c, d])) => {
            b as f32 + (d as f32 - b as f32) * f32::from(x - a) / f32::from(c - a)
        }
        (Some(p), _) | (_, Some(p)) => f32::from(p[1]),
        _ => 0.,
    }
}
impl Grain<'_> {
    /// Header, 3×256 pairs of tile offset and gain, then periodic fields.
    pub fn prepare(self, size: [u32; 2], sub: [usize; 2], bits: u8) -> Result<Vec<f32>, Error> {
        if size.contains(&0)
            || !matches!(bits, 8 | 10 | 12)
            || !matches!(sub, [1, 1] | [2, 1] | [2, 2])
        {
            return Err(Error);
        }
        let mut output = vec![0.; 16 + 3 * 512];
        output[0] = size[0] as f32;
        output[1] = size[1] as f32;
        output[2] = (1u32 << (bits - 8)) as f32;
        match self {
            Self::Av1(a) => {
                if a.ar_lag > 3
                    || a.grain_scale_shift > 3
                    || !(6..=9).contains(&a.ar_shift)
                    || !(8..=11).contains(&a.scaling_shift)
                {
                    return Err(Error);
                }
                output[3] = if a.overlap { 1. } else { 0. };
                let mut rng = Noise(u64::from(a.seed));
                let mut y = Vec::new();
                for c in 0..3 {
                    let from_y = c == 0 || a.chroma_from_luma;
                    let curve = &a.points[if from_y { 0 } else { c }];
                    if curve.windows(2).any(|p| p[0][0] >= p[1][0]) || curve.len() > 14 {
                        return Err(Error);
                    }
                    let mix = if from_y { [64, 0, 0] } else { a.uv[c - 1] };
                    output[4 + 3 * c..7 + 3 * c].copy_from_slice(&mix.map(f32::from));
                    let base = output.len() as f32;
                    let tile = autoregressive(a, c, &mut rng, &y);
                    output.extend_from_slice(&tile);
                    if c == 0 {
                        y = tile;
                    }
                    for x in 0..=255u8 {
                        let pos = 16 + c * 512 + 2 * x as usize;
                        output[pos] = base;
                        output[pos + 1] = strength(curve, x) / (1u32 << a.scaling_shift) as f32;
                    }
                }
            }
            Self::H274(h) => {
                if h.log2_scale > 15 {
                    return Err(Error);
                }
                let mut rng = Noise(h.seed as u64);
                let mut cache = std::collections::BTreeMap::new();
                output[3] = 2.;
                for (c, items) in h.intervals.iter().enumerate() {
                    let mut minimum = 0usize;
                    for item in items {
                        let [lo, hi] = item.range.map(usize::from);
                        if lo < minimum
                            || hi < lo
                            || !item.cutoff.iter().all(|x| (2..=14).contains(x))
                        {
                            return Err(Error);
                        }
                        minimum = hi + 1;
                        let address = *cache.entry((c, item.cutoff)).or_insert_with(|| {
                            let offset = output.len();
                            output.extend(bandlimited(item.cutoff, &mut rng));
                            offset
                        });
                        let gain = item.scale as f32
                            / 2f32.powi(6 + i32::from(h.log2_scale) + i32::from(c > 0));
                        for cell in output[16 + c * 512 + 2 * lo..18 + c * 512 + 2 * hi]
                            .as_chunks_mut::<2>()
                            .0
                        {
                            cell.copy_from_slice(&[address as f32, gain]);
                        }
                    }
                }
            }
        }
        Ok(output)
    }
}
