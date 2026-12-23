#![doc = include_str!("../README.md")]
#[cfg(feature = "wgpu")]
mod buffer;
mod storage;
use snafu::Snafu;
use std::ops::Range;
mod types;
pub use storage::{Deleter, ErasedBackend, ManagedMemory, Storage, StorageBackend};
pub use types::{DType, DTypeCode, Device, DeviceId, DeviceType, Layout, StorageKind};

#[derive(Debug, Snafu, PartialEq, Eq)]
pub enum Error {
    #[cfg(feature = "wgpu")]
    #[snafu(display("tensor storage does not expose a wgpu buffer"))]
    NotBuffer,
    #[cfg(feature = "wgpu")]
    #[snafu(display("buffer lacks STORAGE usage"))]
    BufferUsage,
    #[cfg(feature = "wgpu")]
    #[snafu(display(
        "storage offset {offset} must align to {alignment} bytes and size {size} to 4 bytes"
    ))]
    BindingAlignment {
        offset: u64,
        size: u64,
        alignment: u64,
    },
    #[cfg(feature = "wgpu")]
    #[snafu(display("storage binding size {size} exceeds device limit {limit}"))]
    BindingSize { size: u64, limit: u64 },
    #[snafu(display("dtype requires positive lanes and a positive byte-aligned bit width"))]
    DType,
    #[snafu(display("invalid tensor dimensions or axis order"))]
    Shape,
    #[snafu(display("tensor size or stride exceeds u64"))]
    Overflow,
    #[snafu(display("tensor view exceeds its bounds"))]
    Bounds,
    #[snafu(display("incompatible tensor storage or view layout"))]
    Layout,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorType {
    shape: Vec<u32>,
    dtype: DType,
    layout: Layout,
    bytes: u64,
}
impl TensorType {
    /// Dimensions must be positive. An empty shape describes a scalar.
    pub fn new(shape: &[u32], dtype: DType, layout: Layout) -> Result<Self, Error> {
        if shape.contains(&0) || (matches!(layout, Layout::NCHW | Layout::NHWC) && shape.len() != 4)
        {
            return Err(Error::Shape);
        }
        let bytes = shape.iter().try_fold(dtype.byte_size(), |n, &d| {
            n.checked_mul(u64::from(d)).ok_or(Error::Overflow)
        })?;
        Ok(Self {
            shape: shape.to_vec(),
            dtype,
            layout,
            bytes,
        })
    }
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn byte_len(&self) -> u64 {
        self.bytes
    }
    pub fn numel(&self) -> u64 {
        self.bytes / self.dtype.byte_size()
    }
    fn strides(&self) -> Vec<u64> {
        let mut stride = self.dtype.byte_size();
        let mut strides = vec![0; self.shape.len()];
        for (s, &d) in strides.iter_mut().zip(&self.shape).rev() {
            *s = stride;
            stride *= u64::from(d);
        }
        strides
    }
}

/// Views share storage. Linear offsets and strides are always in bytes.
/// Texture tensors represent a whole image and have no linear strides.
#[derive(Clone)]
pub struct Tensor {
    ty: TensorType,
    storage: Storage,
    strides: Option<Vec<u64>>,
    offset: u64,
}
impl Tensor {
    pub fn new(ty: TensorType, storage: Storage) -> Result<Self, Error> {
        if !storage.backend().supports(&ty) {
            return Err(Error::Layout);
        }
        if let Some(len) = storage.byte_len()
            && ty.bytes > len
        {
            return Err(Error::Bounds);
        }
        let strides = (ty.layout.is_dense() && storage.byte_len().is_some()).then(|| ty.strides());
        Ok(Self {
            ty,
            storage,
            strides,
            offset: 0,
        })
    }
    pub fn device(&self) -> Device {
        self.storage.device()
    }
    pub fn ty(&self) -> &TensorType {
        &self.ty
    }
    pub fn storage(&self) -> &Storage {
        &self.storage
    }
    pub fn byte_strides(&self) -> Option<&[u64]> {
        self.strides.as_deref()
    }
    pub fn byte_offset(&self) -> u64 {
        self.offset
    }
    pub fn is_contiguous(&self) -> bool {
        let Some(strides) = self.byte_strides() else {
            return false;
        };
        let mut expected = self.ty.dtype.byte_size();
        for (&d, &s) in self.ty.shape.iter().zip(strides).rev() {
            if d != 1 && s != expected {
                return false;
            }
            expected *= u64::from(d);
        }
        true
    }
    /// The visible region, only for contiguous host views.
    pub fn bytes(&self) -> Option<&[u8]> {
        let data = self.storage.bytes()?;
        if !self.is_contiguous() {
            return None;
        }
        data.get(
            usize::try_from(self.offset).ok()?
                ..usize::try_from(self.offset + self.ty.bytes).ok()?,
        )
    }
    fn view(&self, ty: TensorType, strides: Vec<u64>, offset: u64) -> Result<Self, Error> {
        if !self.storage.backend().supports(&ty) {
            return Err(Error::Layout);
        }
        Ok(Self {
            ty,
            storage: self.storage.clone(),
            strides: Some(strides),
            offset,
        })
    }
    pub fn slice(&self, axis: usize, range: Range<u32>) -> Result<Self, Error> {
        let strides = self.byte_strides().ok_or(Error::Layout)?;
        let mut shape = self.ty.shape.clone();
        let d = shape.get_mut(axis).ok_or(Error::Bounds)?;
        if range.start >= range.end || range.end > *d {
            return Err(Error::Bounds);
        }
        *d = range.end - range.start;
        // A nonempty subrange stays within the checked parent allocation.
        let offset = self.offset + u64::from(range.start) * strides[axis];
        self.view(
            TensorType::new(&shape, self.ty.dtype, self.ty.layout)?,
            strides.to_vec(),
            offset,
        )
    }
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self, Error> {
        let mut strides = self.strides.clone().ok_or(Error::Layout)?;
        if a >= strides.len() || b >= strides.len() {
            return Err(Error::Bounds);
        }
        if a == b {
            return Ok(self.clone());
        }
        let mut shape = self.ty.shape.clone();
        shape.swap(a, b);
        strides.swap(a, b);
        self.view(
            TensorType::new(&shape, self.ty.dtype, Layout::LINEAR)?,
            strides,
            self.offset,
        )
    }
    pub fn reshape(&self, shape: &[u32]) -> Result<Self, Error> {
        if !self.is_contiguous() {
            return Err(Error::Layout);
        }
        let ty = TensorType::new(shape, self.ty.dtype, Layout::LINEAR)?;
        if ty.numel() != self.ty.numel() {
            return Err(Error::Shape);
        }
        let strides = ty.strides();
        self.view(ty, strides, self.offset)
    }
}

#[cfg(feature = "wgpu")]
impl TensorType {
    /// Formats supported by the current four-channel CNN backend.
    pub fn rgba_format(&self) -> Option<wgpu::TextureFormat> {
        use wgpu::TextureFormat as T;
        if self.layout != Layout::NHWC || !matches!(self.shape(), [1, _, _, 4]) {
            return None;
        }
        match self.dtype {
            DType::U8 => Some(T::Rgba8Unorm),
            DType::F16 => Some(T::Rgba16Float),
            _ => None,
        }
    }
}
