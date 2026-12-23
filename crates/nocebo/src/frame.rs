use crate::{Error, Plan};
/// Host layout. Planar formats use Y,U,V order. All words are little endian.
/// P010 is MSB-aligned, I010/I210/I410 are LSB-aligned.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    #[default]
    Rgba8,
    I420,
    Nv12,
    P010,
    I422,
    I444,
    I010,
    I210,
    I410,
    Rgba16Float,
    Bgra8,
}
#[derive(Debug, Clone, Copy)]
pub struct Plane<'a> {
    pub bytes: &'a [u8],
    pub stride: usize,
    pub bottom_up: bool,
}
impl Format {
    /// (active bytes per row, rows) per plane.
    pub fn layout(self, [w, h]: [u32; 2]) -> Option<Vec<(usize, usize)>> {
        if w == 0 || h == 0 {
            return None;
        }
        let (w, h) = (w as usize, h as usize);
        use Format::*;
        let bytes = match self {
            Rgba8 | Bgra8 => 4,
            Rgba16Float => 8,
            P010 | I010 | I210 | I410 => 2,
            _ => 1,
        };
        let mut planes = vec![(w.checked_mul(bytes)?, h)];
        match self {
            Rgba8 | Bgra8 | Rgba16Float => {}
            P010 | Nv12 => planes.push((w.div_ceil(2).checked_mul(2 * bytes)?, h.div_ceil(2))),
            _ => {
                let cw = if matches!(self, I444 | I410) {
                    w
                } else {
                    w.div_ceil(2)
                };
                let ch = if matches!(self, I420 | I010) {
                    h.div_ceil(2)
                } else {
                    h
                };
                planes.extend([(cw * bytes, ch); 2]);
            }
        }
        Some(planes)
    }
    pub fn byte_len(self, size: [u32; 2]) -> Option<usize> {
        self.layout(size)?
            .into_iter()
            .try_fold(0usize, |sum, (w, h)| sum.checked_add(w.checked_mul(h)?))
    }
    pub fn pack(self, size: [u32; 2], planes: &[Plane]) -> Result<Vec<u8>, Error> {
        let layout = self.layout(size).ok_or(Error::Size)?;
        if layout.len() != planes.len() {
            return Err(Error::Layout);
        }
        let mut output = Vec::new();
        for (&(row, h), p) in layout.iter().zip(planes) {
            let need = p
                .stride
                .checked_mul(h - 1)
                .and_then(|v| v.checked_add(row))
                .ok_or(Error::Layout)?;
            if row > p.stride || need > p.bytes.len() {
                return Err(Error::Layout);
            }
            for i in 0..h {
                let start = if p.bottom_up { h - 1 - i } else { i } * p.stride;
                output.extend_from_slice(&p.bytes[start..start + row]);
            }
        }
        Ok(output)
    }
}
impl Plan {
    pub fn submit_planes(&mut self, planes: &[Plane]) -> Result<&wgpu::Texture, Error> {
        self.submit(&self.format.pack(self.src, planes)?)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_planes(&mut self, planes: &[Plane]) -> Result<Vec<u8>, Error> {
        self.render(&self.format.pack(self.src, planes)?)
    }
}
impl Format {
    pub(crate) fn ten_bit(self) -> bool {
        matches!(self, Self::I010 | Self::I210 | Self::I410 | Self::P010)
    }
    pub(crate) fn grain_table(
        self,
        src: [u32; 2],
        grain: crate::grain::Grain,
    ) -> Result<Vec<f32>, Error> {
        let sub = match self {
            Self::I420 | Self::I010 | Self::Nv12 | Self::P010 => [2, 2],
            Self::I422 | Self::I210 => [2, 1],
            Self::I444 | Self::I410 => [1, 1],
            _ => return Err(Error::Layout),
        };
        Ok(grain.prepare(src, sub, if self.ten_bit() { 10 } else { 8 })?)
    }
}
impl Plan {
    /// Change the grain seed or coefficients within the original table capacity.
    pub fn set_grain(&mut self, grain: crate::grain::Grain) -> Result<(), Error> {
        let table = self.grain.as_ref().ok_or(Error::Layout)?;
        let data = self.format.grain_table(self.src, grain)?;
        if data.len() as u64 * 4 > table.size() {
            return Err(Error::Size);
        }
        self.queue
            .write_buffer(table, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
}
