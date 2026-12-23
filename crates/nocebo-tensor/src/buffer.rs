use crate::{Error, Storage, Tensor, TensorType};
use wgpu::{BufferBinding, BufferSize, BufferSlice, BufferUsages, Limits};

impl Tensor {
    /// Wrap a suballocation without copying. The tensor starts at the slice
    /// offset and may occupy less than its capacity (e.g. trailing padding).
    pub fn from_buffer_slice(ty: TensorType, slice: BufferSlice<'_>) -> Result<Self, Error> {
        if ty.byte_len() > slice.size() {
            return Err(Error::Bounds);
        }
        let mut tensor = Self::new(ty, Storage::from_buffer(slice.buffer().clone()))?;
        tensor.offset = slice.offset();
        Ok(tensor)
    }

    /// The exact contiguous range, without binding or mapping alignment checks.
    pub fn buffer_slice(&self) -> Result<BufferSlice<'_>, Error> {
        let buffer = self.storage.buffer().ok_or(Error::NotBuffer)?;
        if !self.is_contiguous() {
            return Err(Error::Layout);
        }
        let end = self
            .offset
            .checked_add(self.ty.byte_len())
            .ok_or(Error::Overflow)?;
        if end > buffer.size() {
            return Err(Error::Bounds);
        }
        Ok(buffer.slice(self.offset..end))
    }

    /// Bind the exact range as WGSL storage. Pass the owning device's limits.
    /// The caller must match the shader's element layout and access mode.
    pub fn storage_binding(&self, limits: &Limits) -> Result<BufferBinding<'_>, Error> {
        let slice = self.buffer_slice()?;
        if !slice.buffer().usage().contains(BufferUsages::STORAGE) {
            return Err(Error::BufferUsage);
        }
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
        if !slice.offset().is_multiple_of(alignment) || !slice.size().is_multiple_of(4) {
            return Err(Error::BindingAlignment {
                offset: slice.offset(),
                size: slice.size(),
                alignment,
            });
        }
        if slice.size() > limits.max_storage_buffer_binding_size {
            return Err(Error::BindingSize {
                size: slice.size(),
                limit: limits.max_storage_buffer_binding_size,
            });
        }
        Ok(BufferBinding {
            buffer: slice.buffer(),
            offset: slice.offset(),
            size: BufferSize::new(slice.size()),
        })
    }
}
