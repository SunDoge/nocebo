#![doc = include_str!("../README.md")]
use ff::{color, format::Pixel, frame::Video, software::scaling};
pub use ffmpeg_next as ff;
use nocebo::{Format, Settings, color::*};
mod hardware;
pub use hardware::{Hardware, open_decoder};
#[cfg(feature = "vulkan")]
pub mod interop;
pub mod metadata;

#[derive(Debug, snafu::Snafu)]
pub enum Error {
    #[snafu(transparent)]
    Render { source: nocebo::Error },
    #[snafu(transparent)]
    Ffmpeg { source: ff::Error },
    #[snafu(transparent)]
    Device {
        source: nocebo::wgpu::RequestDeviceError,
    },
    #[snafu(display("unsupported frame or graphics backend"))]
    Unsupported,
    #[snafu(display("GPU interop: {reason}"))]
    Interop { reason: String },
    #[snafu(display("invalid FFmpeg frame metadata: {reason}"))]
    Metadata { reason: &'static str },
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, PartialEq)]
pub struct Description {
    pub size: [u32; 2],
    pub aspect: [u32; 2],
    pub format: Format,
    range: Range,
    matrix: Matrix,
    chroma: ChromaLocation,
    primaries: Primaries,
    transfer: Transfer,
    pub dovi: bool,
    pub peak_nits: Option<u16>,
}
impl Description {
    pub fn new(frame: &Video, format: Format) -> Self {
        let sar = frame.aspect_ratio();
        let aspect = if sar.0 > 0 && sar.1 > 0 {
            [sar.0 as u32, sar.1 as u32]
        } else {
            [1, 1]
        };
        let matrix = match frame.color_space() {
            color::Space::BT2020NCL | color::Space::BT2020CL => Matrix::Bt2020,
            color::Space::BT470BG | color::Space::SMPTE170M => Matrix::Bt601,
            color::Space::Unspecified if frame.height() <= 576 => Matrix::Bt601,
            _ => Matrix::Bt709,
        };
        let primaries = match frame.color_primaries() {
            color::Primaries::BT2020 => Primaries::Bt2020,
            color::Primaries::SMPTE432 => Primaries::DisplayP3,
            color::Primaries::Unspecified if matrix == Matrix::Bt2020 => Primaries::Bt2020,
            _ => Primaries::Bt709,
        };
        let transfer = match frame.color_transfer_characteristic() {
            color::TransferCharacteristic::SMPTE2084 => Transfer::Pq,
            color::TransferCharacteristic::ARIB_STD_B67 => Transfer::Hlg,
            color::TransferCharacteristic::IEC61966_2_1 => Transfer::Srgb,
            color::TransferCharacteristic::Linear => Transfer::Linear,
            _ if matches!(format, Format::Rgba8 | Format::Bgra8) => Transfer::Srgb,
            _ => Transfer::Bt1886,
        };
        let range = if frame.color_range() == color::Range::JPEG
            || matches!(
                frame.format(),
                Pixel::YUVJ420P | Pixel::YUVJ422P | Pixel::YUVJ444P
            ) {
            Range::Full
        } else {
            Range::Limited
        };
        let chroma = match frame.chroma_location() {
            ff::chroma::Location::Left => ChromaLocation::Left,
            ff::chroma::Location::TopLeft => ChromaLocation::TopLeft,
            _ => ChromaLocation::Center,
        };
        let dovi = frame
            .side_data(ff::frame::side_data::Type::DOVI_METADATA)
            .is_some();
        let (primaries, transfer) = if dovi {
            (Primaries::Bt2020, Transfer::Pq)
        } else {
            (primaries, transfer)
        };
        Self {
            dovi,
            peak_nits: metadata::peak_nits(frame),
            size: [frame.width(), frame.height()],
            aspect,
            format,
            range,
            matrix,
            chroma,
            primaries,
            transfer,
        }
    }
    pub fn settings(self) -> Settings {
        let hdr = matches!(self.transfer, Transfer::Pq | Transfer::Hlg);
        Settings {
            format: self.format,
            yuv: Yuv {
                range: self.range,
                matrix: self.matrix,
                location: self.chroma,
            },
            source: ColorSpace {
                primaries: self.primaries,
                transfer: self.transfer,
                peak: if hdr {
                    f32::from(self.peak_nits.unwrap_or(1000))
                } else {
                    REFERENCE_WHITE
                },
            },
            tone_map: if hdr { ToneMap::Bt2390 } else { ToneMap::Clip },
            ..Default::default()
        }
    }
}

pub fn native(pixel: Pixel) -> Option<Format> {
    Some(match pixel {
        Pixel::YUV420P | Pixel::YUVJ420P => Format::I420,
        Pixel::YUV422P | Pixel::YUVJ422P => Format::I422,
        Pixel::YUV444P | Pixel::YUVJ444P => Format::I444,
        Pixel::YUV420P10LE => Format::I010,
        Pixel::YUV422P10LE => Format::I210,
        Pixel::YUV444P10LE => Format::I410,
        Pixel::P010LE => Format::P010,
        Pixel::NV12 => Format::Nv12,
        Pixel::RGBA => Format::Rgba8,
        Pixel::BGRA => Format::Bgra8,
        _ => return None,
    })
}

/// Reuses the scaler for formats without a native nocebo representation.
#[derive(Default)]
pub struct Converter {
    scaler: Option<scaling::Context>,
}
impl Converter {
    /// Pack a CPU frame. Pass the original frame for metadata after a hardware download.
    pub fn pack(&mut self, frame: &Video, metadata: &Video) -> Result<(Description, Vec<u8>)> {
        if frame.width() == 0
            || frame.height() == 0
            || (frame.width(), frame.height()) != (metadata.width(), metadata.height())
            || frame.planes() == 0
            || unsafe { !(*frame.as_ptr()).hw_frames_ctx.is_null() }
        {
            return Err(Error::Unsupported);
        }
        let mut converted = Video::empty();
        let native_format = native(frame.format());
        let (format, data) = if let Some(fmt) = native_format {
            (fmt, frame)
        } else {
            let (w, h) = (frame.width(), frame.height());
            if self.scaler.as_ref().is_none_or(|s| {
                (s.input().format, s.input().width, s.input().height) != (frame.format(), w, h)
            }) {
                self.scaler = Some(scaling::Context::get(
                    frame.format(),
                    w,
                    h,
                    Pixel::RGBA,
                    w,
                    h,
                    scaling::Flags::BILINEAR,
                )?);
            }
            self.scaler.as_mut().unwrap().run(frame, &mut converted)?;
            (Format::Rgba8, &converted)
        };
        let desc = Description::new(metadata, format);
        let len = format
            .byte_len(desc.size)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or(Error::Unsupported)?;
        let mut pixels = vec![0; len as usize];
        // SAFETY: the source is a live FFmpeg software frame. Passing the
        // signed linesizes unchanged preserves bottom-up and padded layouts.
        // Alignment 1 gives nocebo's tightly packed layout for these formats.
        let n = unsafe {
            let src = &*data.as_ptr();
            if format
                .layout(desc.size)
                .unwrap()
                .iter()
                .enumerate()
                .any(|(i, (bytes, _))| {
                    src.data[i].is_null() || (src.linesize[i].unsigned_abs() as usize) < *bytes
                })
            {
                return Err(Error::Unsupported);
            }
            ff::ffi::av_image_copy_to_buffer(
                pixels.as_mut_ptr(),
                len,
                src.data.as_ptr().cast(),
                src.linesize.as_ptr(),
                data.format().into(),
                src.width,
                src.height,
                1,
            )
        };
        if n < 0 {
            return Err(ff::Error::from(n).into());
        }
        if n != len {
            return Err(Error::Unsupported);
        }
        Ok((desc, pixels))
    }
}

/// Hold an FFmpeg frame from a host that uses its own C bindings. The returned
/// AVFrame owns independent references to the decoded buffers and side data.
///
/// # Safety
/// `raw` must be a readable AVFrame from the same FFmpeg ABI for this call.
/// Its buffers must follow FFmpeg's reference-counting and write rules.
pub unsafe fn retain_frame(raw: *const ff::ffi::AVFrame) -> Result<Video> {
    if raw.is_null() {
        return Err(Error::Unsupported);
    }
    let mut video = Video::empty();
    // SAFETY: caller supplies a live AVFrame and destination is newly allocated.
    let rc = unsafe { ff::ffi::av_frame_ref(video.as_mut_ptr(), raw) };
    if rc < 0 {
        return Err(ff::Error::from(rc).into());
    }
    Ok(video)
}

impl Converter {
    /// Render a CPU frame for a timeline preview, including per-frame rotation,
    /// active area, sample aspect, source color and single-layer DoVi metadata.
    /// Reuse a Playback instead for sequential playback.
    pub fn preview_rgba8(
        &mut self,
        gpu: &nocebo::Renderer,
        frame: &Video,
        size: [u32; 2],
        controls: nocebo::ColorControls,
    ) -> Result<Vec<u8>> {
        let (desc, pixels) = self.pack(frame, frame)?;
        let dovi = metadata::dolby_vision(frame)?;
        let mut target = nocebo::PlaybackTarget::new(size, nocebo::wgpu::TextureFormat::Rgba8Unorm);
        target.pixel_aspect = desc.aspect;
        let mut geometry = metadata::geometry(frame, None)?;
        geometry.field = metadata::field_order(frame)[0];
        let effects = nocebo::Effects {
            geometry,
            controls,
            dovi: dovi.as_ref(),
            ..Default::default()
        };
        let mut player = gpu.playback(desc.size, target, desc.settings(), effects)?;
        player.video().submit(&pixels)?;
        Ok(player.snapshot_rgba8()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retains_buffers_after_host_releases_frame() {
        let mut frame = Video::new(Pixel::RGBA, 1, 1);
        frame.data_mut(0)[..4].copy_from_slice(&[1, 2, 3, 4]);
        // SAFETY: this is a live frame allocated by the linked library.
        let held = unsafe { retain_frame(frame.as_ptr()) }.unwrap();
        assert_eq!(held.data(0).as_ptr(), frame.data(0).as_ptr());
        drop(frame);
        assert_eq!(
            Converter::default().pack(&held, &held).unwrap().1,
            [1, 2, 3, 4]
        );
    }
    #[test]
    fn signed_stride_preserves_native_layout() {
        let mut frame = Video::new(Pixel::RGBA, 2, 2);
        let stride = frame.stride(0);
        frame.data_mut(0)[..8].fill(11);
        frame.data_mut(0)[stride..stride + 8].fill(37);
        // SAFETY: reverse the two rows without moving the backing AVBufferRef.
        unsafe {
            let f = &mut *frame.as_mut_ptr();
            f.data[0] = f.data[0].add(stride);
            f.linesize[0] *= -1;
        }
        let (desc, data) = Converter::default().pack(&frame, &frame).unwrap();
        assert_eq!(desc.format, Format::Rgba8);
        assert_eq!(data, [[37; 8], [11; 8]].concat());
    }
    #[test]
    fn display_rotation_and_crop() {
        let mut frame = Video::new(Pixel::YUV420P, 32, 16);
        let mut matrix = [0i32; 9];
        // SAFETY: matrix has nine writable entries and frame is exclusively owned.
        unsafe {
            ff::ffi::av_display_rotation_set(matrix.as_mut_ptr(), 90.);
            (*frame.as_mut_ptr()).crop_left = 2;
        }
        let g = metadata::geometry(&frame, Some(matrix)).unwrap();
        assert_eq!(g.rotation, nocebo::Rotation::Cw90);
        assert_eq!(g.crop, Some([2, 0, 30, 16]));
        assert_eq!(metadata::field_order(&frame), [nocebo::Field::Both]);
        assert!(metadata::geometry(&frame, Some([0; 9])).is_err());
    }
}
