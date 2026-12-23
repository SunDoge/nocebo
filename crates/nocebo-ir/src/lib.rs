#![doc = include_str!("../README.md")]
mod dialect;
mod playback;
pub use playback::{Fit, PlaybackSchedule, Viewport};
use snafu::Snafu;

pub type Size = [u32; 2];

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(transparent)]
    Tensor { source: nocebo_tensor::Error },
    #[snafu(display("invalid image dimensions or color domain"))]
    Image,
    #[snafu(display("unsupported video pipeline topology"))]
    Program,
    #[snafu(display("pliron: {message}"))]
    Compiler { message: String },
}

#[derive(Debug, Clone, Copy)]
pub struct Program {
    pub source: Size,
    pub target: Size,
    /// Post-transform dimensions. A same-size rotation or mix is observable.
    pub transform: Option<Size>,
    pub detect_peak: bool,
    pub ewa: bool,
    /// Input effects require the full decode kernel.
    pub extended_decode: bool,
    /// Output effects or float output require the full encode kernel.
    pub extended_encode: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Transform(Size),
    MeasurePeak(Size),
    Ewa(Size),
    Horizontal(Size),
    Vertical(Size),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Schedule {
    Direct,
    /// Decode into linear light, execute these operations in order, then
    /// map to the display and encode. An empty list still requires two kernels.
    Staged(Vec<Stage>),
}

impl Program {
    pub fn new(source: Size, target: Size) -> Self {
        Self {
            source,
            target,
            transform: None,
            detect_peak: false,
            ewa: false,
            extended_decode: false,
            extended_encode: false,
        }
    }
    pub fn compile(self) -> Result<Schedule, Error> {
        dialect::compile(self, |_| {})
    }
    /// Capture the original and optimized SSA modules for diagnostics.
    pub fn inspect(self) -> Result<(Schedule, String, String), Error> {
        let mut dumps = Vec::new();
        let schedule = dialect::compile(self, |ir| dumps.push(ir.to_string()))?;
        let [before, after] = dumps.try_into().map_err(|_| Error::Program)?;
        Ok((schedule, before, after))
    }
}

/// A CNN layer reads named images. Zero denotes the source on input and
/// the doubled result on output. Temporary names may be reassigned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub inputs: Vec<usize>,
    pub output: usize,
}

/// A deadline selection between an enhanced frame and a linear sample of
/// the same source. Only frame boundaries persist across queue submissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalPlan {
    pub(crate) lookahead: usize,
}
impl TemporalPlan {
    pub fn lookahead(self) -> usize {
        self.lookahead
    }
    pub fn slots(self) -> usize {
        self.lookahead + 1
    }
}

#[derive(Debug)]
pub struct Network {
    pub temporal: Option<TemporalPlan>,
    pub size: Size,
    pub doubled: Size,
    pub temporaries: usize,
    pub input: nocebo_tensor::TensorType,
    pub output: nocebo_tensor::TensorType,
    /// Physical feature slot i+1 has type features[i].
    pub features: Vec<nocebo_tensor::TensorType>,
    /// Physical bindings. Slot zero is never used as scratch storage.
    pub layers: Vec<Layer>,
}
impl Network {
    /// Plan a single-frame model for pipelined playback.
    pub fn streaming(
        size: Size,
        layers: &[Layer],
        emit: impl FnMut(&dyn std::fmt::Display),
    ) -> Result<Self, Error> {
        Self::buffered(size, layers, 1, emit)
    }
    /// Compile a bounded window of future model outputs plus the current frame.
    pub fn buffered(
        size: Size,
        layers: &[Layer],
        lookahead: usize,
        emit: impl FnMut(&dyn std::fmt::Display),
    ) -> Result<Self, Error> {
        if !(1..=7).contains(&lookahead) {
            return Err(Error::Program);
        }
        dialect::network(size, layers, lookahead, emit)
    }
    pub fn compile(size: Size, layers: &[Layer]) -> Result<Self, Error> {
        dialect::network(size, layers, 0, |_| {})
    }
    pub fn inspect(
        size: Size,
        layers: &[Layer],
        emit: impl FnMut(&dyn std::fmt::Display),
    ) -> Result<Self, Error> {
        dialect::network(size, layers, 0, emit)
    }
}
