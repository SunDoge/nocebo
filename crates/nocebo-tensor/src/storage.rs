use std::{ptr::NonNull, sync::Arc};

/// Receives the allocation base and its original length in bytes.
pub type Deleter = Box<dyn FnOnce(NonNull<u8>, usize) + Send + Sync + 'static>;

/// Unique ownership of a foreign allocation. Share it by moving it into Storage.
pub struct ManagedMemory {
    ptr: NonNull<u8>,
    len: usize,
    release: Option<Deleter>,
}

impl ManagedMemory {
    /// Take responsibility for calling the supplied deleter exactly once.
    ///
    /// # Safety
    /// The region must be a single initialized host allocation, at most
    /// isize::MAX bytes long and valid for shared reads until release. It
    /// must not be mutated or freed elsewhere. Both reading and freeing it
    /// must be valid on any thread. The deleter must match the allocator.
    pub unsafe fn new(ptr: NonNull<u8>, len: usize, release: Deleter) -> Self {
        Self {
            ptr,
            len,
            release: Some(release),
        }
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the constructor contract holds for the lifetime of self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
// SAFETY: the constructor requires thread-independent shared reads and
// destruction. No mutable reference or alternate ownership is exposed.
unsafe impl Send for ManagedMemory {}
unsafe impl Sync for ManagedMemory {}

impl Drop for ManagedMemory {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release(self.ptr, self.len);
        }
    }
}

use crate::{Device, StorageKind, TensorType};
use std::any::Any;

/// Implement this for a resource you own. Metadata and any exposed slice
/// must remain consistent throughout its shared lifetime. Drop releases it.
pub trait StorageBackend: Any {
    fn device(&self) -> Device;
    fn kind(&self) -> StorageKind;
    /// None denotes opaque storage, which must opt in via `supports`.
    fn byte_len(&self) -> Option<u64>;
    fn bytes(&self) -> Option<&[u8]> {
        None
    }
    /// Byte-addressable resources can store unknown scalar codes as raw
    /// bytes. No numerical interpretation is performed here.
    fn supports(&self, ty: &TensorType) -> bool {
        self.byte_len().is_some() && ty.layout().is_dense()
    }
    #[cfg(feature = "wgpu")]
    fn buffer(&self) -> Option<&wgpu::Buffer> {
        None
    }
    #[cfg(feature = "wgpu")]
    fn texture(&self) -> Option<&wgpu::Texture> {
        None
    }
}

// Browser wgpu handles may be restricted to their local thread.
#[cfg(not(target_arch = "wasm32"))]
pub type ErasedBackend = dyn StorageBackend + Send + Sync;
#[cfg(target_arch = "wasm32")]
pub type ErasedBackend = dyn StorageBackend;

impl StorageBackend for Vec<u8> {
    fn device(&self) -> Device {
        Device::CPU
    }
    fn kind(&self) -> StorageKind {
        StorageKind::HOST
    }
    fn byte_len(&self) -> Option<u64> {
        Some(self.len() as u64)
    }
    fn bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}
impl StorageBackend for ManagedMemory {
    fn device(&self) -> Device {
        Device::CPU
    }
    fn kind(&self) -> StorageKind {
        StorageKind::MANAGED
    }
    fn byte_len(&self) -> Option<u64> {
        Some(self.len as u64)
    }
    fn bytes(&self) -> Option<&[u8]> {
        Some(self.bytes())
    }
}

/// A type-erased resource. Clones and views share one backend allocation.
#[derive(Clone)]
pub struct Storage(Arc<ErasedBackend>);
impl Storage {
    pub fn from_backend(backend: Arc<ErasedBackend>) -> Self {
        Self(backend)
    }
    pub fn backend(&self) -> &ErasedBackend {
        self.0.as_ref()
    }
    pub fn device(&self) -> Device {
        self.0.device()
    }
    pub fn kind(&self) -> StorageKind {
        self.0.kind()
    }
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(Arc::new(bytes))
    }
    pub fn from_managed(memory: ManagedMemory) -> Self {
        Self(Arc::new(memory))
    }
    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn bytes(&self) -> Option<&[u8]> {
        self.0.bytes()
    }
    pub fn byte_len(&self) -> Option<u64> {
        self.0.byte_len()
    }
}

#[cfg(feature = "wgpu")]
impl StorageBackend for wgpu::Buffer {
    fn device(&self) -> Device {
        Device::WGPU
    }
    fn kind(&self) -> StorageKind {
        StorageKind::BUFFER
    }
    fn byte_len(&self) -> Option<u64> {
        Some(self.size())
    }
    fn buffer(&self) -> Option<&wgpu::Buffer> {
        Some(self)
    }
}
#[cfg(feature = "wgpu")]
struct TextureStorage {
    // Drop the texture handle before its external lifetime guard.
    texture: wgpu::Texture,
    _owner: Option<Box<dyn Send + Sync>>,
}
#[cfg(feature = "wgpu")]
impl StorageBackend for TextureStorage {
    fn device(&self) -> Device {
        Device::WGPU
    }
    fn kind(&self) -> StorageKind {
        StorageKind::TEXTURE
    }
    fn byte_len(&self) -> Option<u64> {
        None
    }
    fn texture(&self) -> Option<&wgpu::Texture> {
        Some(&self.texture)
    }
    fn supports(&self, ty: &TensorType) -> bool {
        let t = &self.texture;
        t.dimension() == wgpu::TextureDimension::D2
            && t.sample_count() == 1
            && t.mip_level_count() == 1
            && t.depth_or_array_layers() == 1
            && ty.shape() == [1, t.height(), t.width(), 4]
            && ty.rgba_format() == Some(t.format())
    }
}
#[cfg(feature = "wgpu")]
impl Storage {
    pub fn from_buffer(buffer: wgpu::Buffer) -> Self {
        Self(Arc::new(buffer))
    }
    pub fn from_texture(texture: wgpu::Texture) -> Self {
        Self(Arc::new(TextureStorage {
            texture,
            _owner: None,
        }))
    }
    /// Attach a foreign lifetime guard. Any raw HAL import must also respect
    /// its own lifetime contract if handles escape this storage.
    pub fn external_texture(texture: wgpu::Texture, owner: Box<dyn Send + Sync>) -> Self {
        Self(Arc::new(TextureStorage {
            texture,
            _owner: Some(owner),
        }))
    }
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.0.buffer()
    }
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.0.texture()
    }
    /// Call after the last submission that uses a borrowed resource.
    /// Queue progress (submit or poll) drives callback delivery.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn retain_until_done(&self, queue: &wgpu::Queue) {
        let retained = self.clone();
        queue.on_submitted_work_done(move || drop(retained));
    }
}
