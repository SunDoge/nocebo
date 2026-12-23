//! Explicit FFmpeg device decoding and host transfer for the baseline modes.
use ffmpeg_next::{self as ff, ffi::*, frame::Video};
use std::ptr;

#[derive(Clone, Copy, Debug)]
pub enum Hardware {
    Cuda,
    Vaapi,
    DmaBuf,
    Vulkan,
}

// SAFETY: libavcodec provides a readable list terminated by AV_PIX_FMT_NONE.
// Returning NONE declines all software fallback formats.
pub(crate) unsafe extern "C" fn select<const MODE: u8>(
    _: *mut AVCodecContext,
    mut formats: *const AVPixelFormat,
) -> AVPixelFormat {
    use AVPixelFormat::*;
    let desired = if MODE == 2 {
        AV_PIX_FMT_VULKAN
    } else if MODE == 1 {
        AV_PIX_FMT_CUDA
    } else {
        AV_PIX_FMT_VAAPI
    };
    unsafe {
        while *formats != AV_PIX_FMT_NONE {
            if *formats == desired {
                return desired;
            }
            formats = formats.add(1);
        }
    }
    AV_PIX_FMT_NONE
}

impl Hardware {
    pub fn direct(self) -> bool {
        matches!(self, Self::DmaBuf | Self::Vulkan)
    }
    pub fn configure(self, decoder: &mut ff::codec::decoder::Decoder) -> Result<(), ff::Error> {
        use AVHWDeviceType::*;
        let kind = match self {
            Self::Cuda => AV_HWDEVICE_TYPE_CUDA,
            Self::Vaapi | Self::DmaBuf => AV_HWDEVICE_TYPE_VAAPI,
            Self::Vulkan => unreachable!(),
        };
        // SAFETY: this is a fresh, unopened codec context. On success the
        // context owns the device reference and releases it when dropped.
        unsafe {
            let ctx = &mut *decoder.as_mut_ptr();
            let rc = av_hwdevice_ctx_create(
                &mut ctx.hw_device_ctx,
                kind,
                ptr::null(),
                ptr::null_mut(),
                0,
            );
            if rc < 0 {
                return Err(ff::Error::from(rc));
            }
            ctx.get_format = Some(match self {
                Self::Cuda => select::<1>,
                Self::Vaapi | Self::DmaBuf => select::<0>,
                Self::Vulkan => unreachable!(),
            });
        }
        Ok(())
    }

    pub fn download(self, frame: &Video) -> Result<Video, ff::Error> {
        let expected = match self {
            Self::Cuda => ff::format::Pixel::CUDA,
            Self::Vaapi => ff::format::Pixel::VAAPI,
            _ => unreachable!(),
        };
        if frame.format() != expected {
            return Err(ff::Error::InvalidData);
        }
        let mut host = Video::empty();
        // SAFETY: the live hardware frame owns its surface. FFmpeg allocates
        // the destination buffers in a separate, empty AVFrame.
        let rc = unsafe { av_hwframe_transfer_data(host.as_mut_ptr(), frame.as_ptr(), 0) };
        if rc < 0 {
            return Err(ff::Error::from(rc));
        }
        Ok(host)
    }
}
