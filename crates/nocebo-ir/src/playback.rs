use crate::{Error, Program, Size, Stage, dialect};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Fit {
    Fill,
    #[default]
    Contain,
    Cover,
    ScaleDown,
    Place,
}

/// Pixel aspect is horizontal:vertical after rotation.
#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    pub size: Size,
    pub pixel_aspect: Size,
    pub fit: Fit,
    pub overlay: bool,
    pub dither: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaybackSchedule {
    pub stages: Vec<Stage>,
    /// Plain decoding can sample decoder planes instead of packed bytes.
    pub sample_planes: bool,
    pub video_size: Size,
    pub canvas: Size,
    pub offset: [i32; 2],
    pub overlay: bool,
    pub dither: bool,
}

impl Viewport {
    pub fn video_size(self, source: Size) -> Result<Size, Error> {
        let [w, h] = source;
        let [x, y] = self.pixel_aspect;
        let [cw, ch] = self.size;
        if [w, h, x, y, cw, ch].contains(&0) || cw > i32::MAX as u32 || ch > i32::MAX as u32 {
            return Err(Error::Image);
        }
        let width = f64::from(w) * f64::from(x) / f64::from(y);
        let height = f64::from(h);
        let sx = f64::from(cw) / width;
        let sy = f64::from(ch) / height;
        let scale = match self.fit {
            Fit::Fill => return Ok(self.size),
            Fit::Contain => sx.min(sy),
            Fit::Cover => sx.max(sy),
            Fit::ScaleDown => sx.min(sy).min(1.),
            Fit::Place => 1.,
        };
        let dims = [width, height].map(|v| (v * scale).round().max(1.) as u32);
        if dims.iter().any(|&d| d > i32::MAX as u32) {
            return Err(Error::Image);
        }
        Ok(dims)
    }
}

impl Program {
    /// The viewport sets the final output size. Fit uses post-geometry dimensions.
    pub fn playback(self, viewport: Viewport) -> Result<PlaybackSchedule, Error> {
        dialect::playback(self, viewport, |_| {})
    }
    pub fn inspect_playback(
        self,
        viewport: Viewport,
    ) -> Result<(PlaybackSchedule, Vec<String>), Error> {
        let mut dumps = Vec::new();
        let schedule = dialect::playback(self, viewport, |ir| dumps.push(ir.to_string()))?;
        Ok((schedule, dumps))
    }
}
