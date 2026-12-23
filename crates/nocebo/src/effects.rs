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
/// Signed changes from neutral, in percent (-100..=100) except hue (degrees).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorControls {
    pub brightness: i16,
    pub contrast: i16,
    pub saturation: i16,
    pub hue: i16,
    pub gamma: i16,
    pub temperature: i16,
}
impl ColorControls {
    pub(crate) fn params(self) -> Result<[u8; 32], Error> {
        if !(-180..=180).contains(&self.hue)
            || [
                self.brightness,
                self.contrast,
                self.saturation,
                self.gamma,
                self.temperature,
            ]
            .iter()
            .any(|v| !(-100..=100).contains(v))
        {
            return Err(Error::Controls);
        }
        let percent = |x: i16| f32::from(x) / 100.;
        let (sin, cos) = f32::from(self.hue).to_radians().sin_cos();
        Ok(bytemuck::cast([
            percent(self.brightness),
            1. + percent(self.contrast),
            1. + percent(self.saturation),
            1. / (1. + percent(self.gamma)).max(0.01),
            cos,
            sin,
            percent(self.temperature),
            u8::from(self != Self::default()) as f32,
        ]))
    }
}
impl Plan {
    /// Playback applies this at draw time. Offscreen plans need resubmit().
    pub fn set_color_controls(&mut self, controls: ColorControls) -> Result<(), Error> {
        self.queue
            .write_buffer(&self.uniform, 224, &controls.params()?);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Geometry {
    /// x, y, width, height before rotation.
    pub crop: Option<[u32; 4]>,
    /// Fractional source rectangle [x,y,width,height] in texels, exclusive with crop.
    pub crop_f32: Option<[f32; 4]>,
    pub rotation: Rotation,
    /// Flip the rotated output vertically.
    pub flip_y: bool,
    pub flip_x: bool,
    /// Both passes fields through (weave). Otherwise retain the selected field.
    pub field: Field,
    pub deinterlace: Deinterlace,
    pub bottom_first: bool,
}
impl Geometry {
    /// Zoom within the source crop before rotation. Pan in [-1,1] selects
    /// the left/top edge, center (0), or right/bottom edge of available travel.
    pub fn zoom_pan(mut self, src: [u32; 2], zoom: f32, pan: [f32; 2]) -> Result<Self, Error> {
        if !zoom.is_finite() || zoom < 1. || !pan.iter().all(|x| (-1.0..=1.).contains(x)) {
            return Err(Error::Layout);
        }
        let [x, y, w, h] = self.rect(src)?;
        let size = [w / zoom, h / zoom];
        let mut origin = [x, y];
        for i in 0..2 {
            origin[i] = (origin[i] + ([w, h][i] - size[i]) * ((pan[i] + 1.) * 0.5))
                .min(src[i] as f32 - size[i]);
        }
        self.crop = None;
        self.crop_f32 = Some([origin[0], origin[1], size[0], size[1]]);
        self.rect(src)?;
        Ok(self)
    }
    fn rect(self, src: [u32; 2]) -> Result<[f32; 4], Error> {
        let [sw, sh] = src.map(|v| v as f32);
        let rect = match (self.crop, self.crop_f32) {
            (Some(_), Some(_)) => return Err(Error::Layout),
            (Some(rect), None) => rect.map(|v| v as f32),
            (None, Some(rect)) => rect,
            _ => [0., 0., sw, sh],
        };
        let [x, y, width, height] = rect;
        if !rect.iter().all(|v| v.is_finite())
            || x < 0.
            || y < 0.
            || width <= 0.
            || height <= 0.
            || x > sw - width
            || y > sh - height
        {
            return Err(Error::Layout);
        }
        Ok(rect)
    }
    pub(crate) fn params(self, src: [u32; 2]) -> Result<([u32; 2], [u8; 32]), Error> {
        let rect = self.rect(src)?;
        let [_, _, width, height] = rect;
        let [w, h] = [width, height].map(|v| (v.round() as u32).max(1));
        let dims = if matches!(self.rotation, Rotation::Cw90 | Rotation::Cw270) {
            [h, w]
        } else {
            [w, h]
        };
        let opts = [
            self.rotation as u32 as f32,
            (u32::from(self.flip_x) | (u32::from(self.flip_y) << 1)) as f32,
            if self.deinterlace == Deinterlace::Bob {
                self.field as u32 as f32
            } else {
                0.
            },
            0.,
        ];
        Ok((dims, bytemuck::cast([rect, opts])))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Effects<'a> {
    pub geometry: Geometry,
    pub controls: ColorControls,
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
        self.needs_neighbors = [false; 2];
        Ok(())
    }
}
