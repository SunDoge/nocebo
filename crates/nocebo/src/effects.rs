use crate::{Error, Plan};
use nocebo_color::lut::Lut;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Field {
    #[default]
    Both,
    Top,
    Bottom,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Deinterlace {
    #[default]
    Bob,
    Yadif,
    Bwdif,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Rotation {
    #[default]
    None,
    Cw90,
    Cw180,
    Cw270,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// x, y, width, height before rotation.
    pub crop: Option<[u32; 4]>,
    pub rotation: Rotation,
    pub flip_x: bool,
    /// Both passes fields through (weave). Otherwise retain the selected field.
    pub field: Field,
    pub deinterlace: Deinterlace,
    pub bottom_first: bool,
}
impl Geometry {
    pub(crate) fn params(self, src: [u32; 2]) -> Result<([u32; 2], [u8; 32]), Error> {
        let [x, y, w, h] = self.crop.unwrap_or([0, 0, src[0], src[1]]);
        if w == 0 || h == 0 || w > src[0] || h > src[1] || x > src[0] - w || y > src[1] - h {
            return Err(Error::Layout);
        }
        let dims = if matches!(self.rotation, Rotation::Cw90 | Rotation::Cw270) {
            [h, w]
        } else {
            [w, h]
        };
        let opts = [
            self.rotation as u32 as f32,
            u32::from(self.flip_x) as f32,
            if self.deinterlace == Deinterlace::Bob {
                self.field as u32 as f32
            } else {
                0.
            },
            0.,
        ];
        Ok((dims, bytemuck::cast([[x, y, w, h], opts.map(f32::to_bits)])))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Effects<'a> {
    pub geometry: Geometry,
    pub grain: Option<crate::grain::Grain<'a>>,
    pub dovi: Option<&'a crate::dovi::Metadata>,
    pub detect_peak: bool,
    pub mix_frames: bool,
    /// Enable bidirectional block matching. Also enables set_mix.
    pub motion_compensation: bool,
    pub lut: Option<&'a Lut>,
    /// Reserve a dynamic straight RGBA8 overlay up to this size.
    pub overlay_size: Option<[u32; 2]>,
    /// Keep encoded signal values in RGBA16Float. Readback returns 8 bytes/pixel.
    pub float_output: bool,
}
pub(crate) fn lut_data(lut: Option<&Lut>) -> Vec<f32> {
    let Some(lut) = lut else { return vec![0.; 8] };
    let [lo, hi] = lut.domain();
    let mut data = vec![lo[0], lo[1], lo[2], lut.size() as f32];
    data.extend((0..3).map(|i| 1. / (hi[i] - lo[i])));
    data.push(0.);
    data.extend_from_slice(lut.values().as_flattened());
    data
}
impl Plan {
    /// Update the second source and linear-light interpolation weight.
    pub fn set_mix(&mut self, frame: &[u8], weight: f32) -> Result<(), Error> {
        let (second, params) = self.mix.as_ref().ok_or(Error::Layout)?;
        if !(0.0..=1.).contains(&weight) {
            return Err(Error::Layout);
        }
        self.upload(second, frame)?;
        self.queue.write_buffer(params, 28, &weight.to_le_bytes());
        Ok(())
    }
    /// Update the output-space overlay. Supply a zero size and empty data to clear.
    pub fn set_overlay(
        &mut self,
        [x, y]: [u32; 2],
        [w, h]: [u32; 2],
        rgba: &[u8],
    ) -> Result<(), Error> {
        let (buf, limit) = &self.overlay;
        if w > limit[0] || h > limit[1] || rgba.len() != w as usize * h as usize * 4 {
            return Err(Error::Layout);
        }
        self.queue
            .write_buffer(buf, 0, bytemuck::cast_slice(&[x, y, w, h]));
        if !rgba.is_empty() {
            self.queue.write_buffer(buf, 16, rgba);
        }
        Ok(())
    }
}

/// Normalized ST 2094-40 OOTF (HDR10+). Endpoints are implicit.
#[derive(Clone, Copy, Debug)]
pub struct Hdr10Plus<'a> {
    pub target_nits: f32,
    pub knee: [f32; 2],
    pub anchors: &'a [f32],
}
impl Plan {
    /// Apply dynamic HDR10+ data on a St2094_40 plan, or clear to the fallback curve.
    pub fn set_hdr10_plus(&mut self, metadata: Option<Hdr10Plus<'_>>) -> Result<(), Error> {
        let buf = self.hdr10.as_ref().ok_or(Error::Hdr10Plus)?;
        let mut data = [0f32; 20];
        if let Some(m) = metadata {
            if !(1..=15).contains(&m.anchors.len())
                || !(1.0..=10000.).contains(&m.target_nits)
                || !m
                    .knee
                    .iter()
                    .chain(m.anchors)
                    .all(|x| (0.0..=1.0).contains(x))
            {
                return Err(Error::Hdr10Plus);
            }
            data[..4].copy_from_slice(&[
                m.target_nits,
                m.knee[0],
                m.knee[1],
                m.anchors.len() as f32 + 1.,
            ]);
            data[4..4 + m.anchors.len()].copy_from_slice(m.anchors);
        }
        self.queue
            .write_buffer(buf, 144, bytemuck::cast_slice(&data));
        Ok(())
    }
}

impl Plan {
    /// Supply the temporal neighbors for YADIF / BWDIF. Repeat the current
    /// frame at either boundary of a stream.
    pub fn set_neighbors(&mut self, prev: &[u8], next: &[u8]) -> Result<(), Error> {
        let (a, b) = self.neighbors.as_ref().ok_or(Error::Layout)?;
        if prev.len() != self.len || next.len() != self.len {
            return Err(Error::Layout);
        }
        self.upload(a, prev)?;
        self.upload(b, next)?;
        self.needs_neighbors = false;
        Ok(())
    }
}
