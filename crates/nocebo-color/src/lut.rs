//! Encoded RGB LUTs in .cube order (red varies fastest).
use moxcms::{ColorProfile, Layout};

#[derive(Debug, snafu::Snafu)]
pub enum Error {
    #[snafu(display("invalid LUT size, domain or sample data"))]
    Invalid,
    #[snafu(display("invalid .cube record at line {line}"))]
    Line { line: usize },
    #[snafu(context(false), display("ICC conversion failed: {source}"))]
    Icc { source: moxcms::CmsError },
}

#[derive(Clone, Debug)]
pub struct Lut {
    size: usize,
    domain: [[f32; 3]; 2],
    values: Vec<[f32; 3]>,
}
impl Lut {
    pub fn new(size: usize, domain: [[f32; 3]; 2], values: Vec<[f32; 3]>) -> Result<Self, Error> {
        if !(2..=129).contains(&size)
            || values.len() != size.pow(3)
            || !domain
                .iter()
                .chain(&values)
                .flatten()
                .all(|x| x.is_finite())
            || (0..3).any(|i| domain[0][i] >= domain[1][i])
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            size,
            domain,
            values,
        })
    }
    pub fn parse_cube(text: &str) -> Result<Self, Error> {
        let mut domain = [[0.; 3], [1.; 3]];
        let mut size = None;
        let mut values = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let mut fields = line.split('#').next().unwrap().split_whitespace();
            let Some(first) = fields.next() else { continue };
            let err = || Error::Line { line: i + 1 };
            let mut next = || {
                fields
                    .next()
                    .ok_or_else(err)?
                    .parse::<f32>()
                    .map_err(|_| err())
            };
            match first {
                "TITLE" => continue,
                "LUT_3D_SIZE" if size.is_none() => {
                    let n = fields
                        .next()
                        .ok_or_else(err)?
                        .parse::<usize>()
                        .map_err(|_| err())?;
                    if !(2..=129).contains(&n) {
                        return Err(err());
                    }
                    size = Some(n);
                }
                "DOMAIN_MIN" => domain[0] = [next()?, next()?, next()?],
                "DOMAIN_MAX" => domain[1] = [next()?, next()?, next()?],
                _ => {
                    if values.len() >= size.ok_or_else(err)?.pow(3) {
                        return Err(err());
                    }
                    values.push([first.parse().map_err(|_| err())?, next()?, next()?]);
                }
            }
            if fields.next().is_some() {
                return Err(err());
            }
        }
        Self::new(size.ok_or(Error::Invalid)?, domain, values)
    }
    /// Sample an RGB to RGB ICC transform. An omitted profile denotes sRGB.
    pub fn icc(src: Option<&[u8]>, dst: Option<&[u8]>, size: usize) -> Result<Self, Error> {
        if !(2..=129).contains(&size) {
            return Err(Error::Invalid);
        }
        let profile = |bytes: Option<&[u8]>| {
            bytes.map_or_else(
                || Ok(ColorProfile::new_srgb()),
                ColorProfile::new_from_slice,
            )
        };
        let transform = profile(src)?.create_transform_f32(
            Layout::Rgb,
            &profile(dst)?,
            Layout::Rgb,
            Default::default(),
        )?;
        let mut row = vec![[0.; 3]; size];
        let mut values = vec![[0.; 3]; size.pow(3)];
        for (i, out) in values.chunks_mut(size).enumerate() {
            for (r, v) in row.iter_mut().enumerate() {
                *v = [r, i % size, i / size].map(|n| n as f32 / (size - 1) as f32);
            }
            transform.transform(row.as_flattened(), out.as_flattened_mut())?;
        }
        Self::new(size, [[0.; 3], [1.; 3]], values)
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn domain(&self) -> [[f32; 3]; 2] {
        self.domain
    }
    pub fn values(&self) -> &[[f32; 3]] {
        &self.values
    }
}
