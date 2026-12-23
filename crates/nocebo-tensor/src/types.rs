//! Extensible identifiers. Metadata does not imply kernel support.
use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DTypeCode(pub u8);
impl DTypeCode {
    pub const INT: Self = Self(0);
    pub const UINT: Self = Self(1);
    pub const FLOAT: Self = Self(2);
    pub const BFLOAT: Self = Self(4);
}

/// Each logical element contains `lanes` scalars of `bits` bits each.
/// Byte-addressed views currently require byte-aligned scalars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct DType {
    code: DTypeCode,
    bits: u8,
    lanes: u16,
}
impl DType {
    pub const F32: Self = Self {
        code: DTypeCode::FLOAT,
        bits: 32,
        lanes: 1,
    };
    pub const F16: Self = Self {
        code: DTypeCode::FLOAT,
        bits: 16,
        lanes: 1,
    };
    pub const BF16: Self = Self {
        code: DTypeCode::BFLOAT,
        bits: 16,
        lanes: 1,
    };
    pub const I32: Self = Self {
        code: DTypeCode::INT,
        bits: 32,
        lanes: 1,
    };
    pub const I8: Self = Self {
        code: DTypeCode::INT,
        bits: 8,
        lanes: 1,
    };
    pub const U8: Self = Self {
        code: DTypeCode::UINT,
        bits: 8,
        lanes: 1,
    };

    pub const fn new(code: DTypeCode, bits: u8, lanes: u16) -> Result<Self, Error> {
        if bits == 0 || !bits.is_multiple_of(8) || lanes == 0 {
            return Err(Error::DType);
        }
        Ok(Self { code, bits, lanes })
    }
    pub const fn code(self) -> DTypeCode {
        self.code
    }
    pub const fn bits(self) -> u8 {
        self.bits
    }
    pub const fn lanes(self) -> u16 {
        self.lanes
    }
    pub const fn byte_size(self) -> u64 {
        (self.bits / 8) as u64 * self.lanes as u64
    }
}

/// Logical axis order. Custom identifiers are opaque unless a backend
/// explicitly accepts the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Layout(pub u32);
impl Layout {
    pub const LINEAR: Self = Self(0);
    pub const NCHW: Self = Self(1);
    pub const NHWC: Self = Self(2);

    // Keep the original spelling available to callers.
    #[allow(non_upper_case_globals)]
    pub const Linear: Self = Self::LINEAR;
    #[allow(non_upper_case_globals)]
    pub const Nchw: Self = Self::NCHW;
    #[allow(non_upper_case_globals)]
    pub const Nhwc: Self = Self::NHWC;

    pub const fn is_dense(self) -> bool {
        matches!(self, Self::LINEAR | Self::NCHW | Self::NHWC)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DeviceType(pub u32);
impl DeviceType {
    pub const CPU: Self = Self(1);
    pub const CUDA: Self = Self(2);
    pub const VULKAN: Self = Self(7);
    /// Backend-independent wgpu resource. This is a nocebo-local code.
    pub const WGPU: Self = Self(0x8000_0000);
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DeviceId(pub i32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device {
    pub kind: DeviceType,
    /// None when the underlying API does not expose a stable device ordinal.
    pub id: Option<DeviceId>,
}
impl Device {
    pub const CPU: Self = Self {
        kind: DeviceType::CPU,
        id: Some(DeviceId(0)),
    };
    pub const WGPU: Self = Self {
        kind: DeviceType::WGPU,
        id: None,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct StorageKind(pub u32);
impl StorageKind {
    pub const HOST: Self = Self(0);
    pub const MANAGED: Self = Self(1);
    pub const BUFFER: Self = Self(2);
    pub const TEXTURE: Self = Self(3);
}
