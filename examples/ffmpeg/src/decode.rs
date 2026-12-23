//! Demux and software decode on one worker. No FFmpeg objects cross into wgpu.
use crate::{Error, Hardware, Result, audio::Block};
use ff::{
    color,
    format::Pixel,
    frame::Video,
    media::Type,
    software::{resampling, scaling},
};
use ffmpeg_next as ff;
use nocebo::{Format, Plane, Settings, color::*};
use std::sync::mpsc::SyncSender;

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
}
impl Description {
    pub(super) fn new(frame: &Video, format: Format) -> Self {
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
        Self {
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
                peak: if hdr { 1000. } else { REFERENCE_WHITE },
            },
            tone_map: if hdr { ToneMap::Bt2390 } else { ToneMap::Clip },
            ..Default::default()
        }
    }
}

pub enum Pixels {
    Host(Vec<u8>),
    Gpu(std::sync::Arc<Video>),
}
pub struct Picture {
    pub desc: Description,
    pub pixels: Pixels,
    pub pts: f64,
    pub duration: f64,
}

pub enum Media {
    Picture(Picture),
    Sound(Block),
    End,
}
type Tx = SyncSender<Result<Media>>;
fn send(tx: &Tx, msg: Media) -> Result<()> {
    tx.send(Ok(msg)).map_err(|_| Error::Closed)
}

fn native(pixel: Pixel) -> Option<Format> {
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

struct VideoTrack {
    hardware: Option<Hardware>,
    decoder: ff::decoder::Video,
    time_base: f64,
    period: f64,
    next: f64,
    scaler: Option<scaling::Context>,
}
fn drained(e: ff::Error) -> bool {
    e == ff::Error::Eof
        || e == ff::Error::Other {
            errno: ff::error::EAGAIN,
        }
}
impl VideoTrack {
    fn receive(&mut self, tx: &Tx) -> Result<()> {
        loop {
            let mut frame = Video::empty();
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {}
                Err(e) if drained(e) => return Ok(()),
                Err(e) => return Err(e.into()),
            }
            let pts = frame
                .timestamp()
                .or(frame.pts())
                .map(|n| n as f64 * self.time_base)
                .unwrap_or(self.next);
            let duration = frame.packet().duration as f64 * self.time_base;
            let duration = if duration > 0. { duration } else { self.period };
            self.next = pts + duration;
            if self.hardware.is_some_and(Hardware::direct) {
                let format = crate::interop::format(&frame)?;
                let desc = Description::new(&frame, format);
                send(
                    tx,
                    Media::Picture(Picture {
                        desc,
                        pixels: Pixels::Gpu(std::sync::Arc::new(frame)),
                        pts,
                        duration,
                    }),
                )?;
                continue;
            }
            let metadata = frame;
            let downloaded = self.hardware.map(|hw| hw.download(&metadata)).transpose()?;
            let frame = downloaded.as_ref().unwrap_or(&metadata);
            let mut converted = Video::empty();
            // Negative FFmpeg linesizes cannot be represented by Video::data.
            let native_format = native(frame.format())
                .filter(|_| (0..frame.planes()).all(|i| frame.stride(i) <= i32::MAX as usize));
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
            let desc = Description::new(&metadata, format);
            let planes: Vec<_> = (0..data.planes())
                .map(|i| Plane {
                    bytes: data.data(i),
                    stride: data.stride(i),
                    bottom_up: false,
                })
                .collect();
            let pixels = format.pack(desc.size, &planes)?;
            send(
                tx,
                Media::Picture(Picture {
                    desc,
                    pixels: Pixels::Host(pixels),
                    pts,
                    duration,
                }),
            )?;
        }
    }
}

struct AudioTrack {
    index: usize,
    decoder: ff::decoder::Audio,
    base: f64,
    next: Option<f64>,
    rate: u32,
    resampler: Option<resampling::Context>,
}
impl AudioTrack {
    fn receive(&mut self, tx: &Tx) -> Result<()> {
        loop {
            let mut frame = ff::frame::Audio::empty();
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {}
                Err(e) if drained(e) => return Ok(()),
                Err(e) => return Err(e.into()),
            }
            if frame.rate() == 0 || frame.channels() == 0 {
                return Err(ff::Error::InvalidData.into());
            }
            if frame.channel_layout().is_empty() {
                frame.set_channel_layout(ff::ChannelLayout::default(i32::from(frame.channels())));
            }
            let pts = frame
                .timestamp()
                .or(frame.pts())
                .map(|t| t as f64 * self.base)
                .unwrap_or(self.next.unwrap_or(0.));
            if self.next.is_none_or(|n| (n - pts).abs() > 0.05) {
                self.next = Some(pts);
            }
            let def = resampling::context::Definition {
                format: frame.format(),
                channel_layout: frame.channel_layout(),
                rate: frame.rate(),
            };
            if self.resampler.as_ref().is_none_or(|r| *r.input() != def) {
                self.resampler = Some(resampling::Context::get(
                    def.format,
                    def.channel_layout,
                    def.rate,
                    ff::format::Sample::F32(ff::format::sample::Type::Packed),
                    ff::ChannelLayout::STEREO,
                    self.rate,
                )?);
            }
            self.convert(Some(&frame), tx)?;
        }
    }
    fn convert(&mut self, input: Option<&ff::frame::Audio>, tx: &Tx) -> Result<bool> {
        let Some(swr) = &mut self.resampler else {
            return Ok(false);
        };
        let capacity = input.map_or(0, |f| {
            (f.samples() * self.rate as usize).div_ceil(f.rate() as usize)
        }) + 256;
        let mut out =
            ff::frame::Audio::new(swr.output().format, capacity, ff::ChannelLayout::STEREO);
        if let Some(frame) = input {
            swr.run(frame, &mut out)?;
        } else {
            swr.flush(&mut out)?;
        }
        if out.samples() == 0 {
            return Ok(false);
        }
        let pts = self.next.unwrap_or(0.);
        self.next = Some(pts + out.samples() as f64 / f64::from(self.rate));
        send(
            tx,
            Media::Sound(Block {
                pts,
                samples: out.plane::<(f32, f32)>(0).to_vec(),
            }),
        )?;
        Ok(true)
    }
}

fn decoder(stream: &ff::Stream) -> Result<ff::codec::decoder::Decoder> {
    let mut d = ff::codec::context::Context::from_parameters(stream.parameters())?.decoder();
    d.set_packet_time_base(stream.time_base());
    Ok(d)
}

pub fn run(
    mut file: ff::format::context::Input,
    rate: Option<u32>,
    hardware: Option<Hardware>,
    device: Option<&nocebo::wgpu::Device>,
    tx: &Tx,
) -> Result<()> {
    let stream = file
        .streams()
        .best(Type::Video)
        .ok_or(ff::Error::StreamNotFound)?;
    let index = stream.index();
    let fps = f64::from(stream.avg_frame_rate());
    let mut codec = decoder(&stream)?;
    if let Some(hw) = hardware {
        eprintln!("Required decoder device: {hw:?}");
        codec.set_threading(ff::codec::threading::Config::count(1));
        if hw.direct() {
            // Include frames held in the channel, presentation queue and GPU.
            unsafe {
                (*codec.as_mut_ptr()).extra_hw_frames = 20;
            }
        }
        if matches!(hw, Hardware::Vulkan) {
            crate::interop::configure(&mut codec, device.ok_or(Error::Unsupported)?)?;
        } else {
            hw.configure(&mut codec)?;
        }
    }
    // avcodec_find_decoder(AV1) often chooses libdav1d, which bypasses
    // get_format and returns CPU frames. FFmpeg's native AV1 decoder exposes
    // the Vulkan, CUDA and VA-API hwaccels.
    let video_decoder = if hardware.is_some() && codec.id() == ff::codec::Id::AV1 {
        let native = ff::decoder::find_by_name("av1").ok_or(ff::Error::DecoderNotFound)?;
        codec.open_as(native)?.video()?
    } else {
        codec.video()?
    };
    let mut video = VideoTrack {
        hardware,
        decoder: video_decoder,
        time_base: f64::from(stream.time_base()),
        period: if fps > 0. && fps.is_finite() {
            1. / fps
        } else {
            1. / 30.
        },
        next: 0.,
        scaler: None,
    };
    let mut audio = if let Some((rate, s)) = rate.zip(file.streams().best(Type::Audio)) {
        Some(AudioTrack {
            index: s.index(),
            decoder: decoder(&s)?.audio()?,
            base: f64::from(s.time_base()),
            rate,
            next: None,
            resampler: None,
        })
    } else {
        None
    };
    loop {
        let mut packet = ff::Packet::empty();
        match packet.read(&mut file) {
            Ok(()) => {}
            Err(ff::Error::Eof) => break,
            Err(e) => return Err(e.into()),
        }
        if packet.stream() == index {
            video.decoder.send_packet(&packet)?;
            video.receive(tx)?;
        } else if let Some(a) = &mut audio
            && packet.stream() == a.index
        {
            a.decoder.send_packet(&packet)?;
            a.receive(tx)?;
        }
    }
    video.decoder.send_eof()?;
    video.receive(tx)?;
    if let Some(a) = &mut audio {
        a.decoder.send_eof()?;
        a.receive(tx)?;
        while a.convert(None, tx)? {}
    }
    send(tx, Media::End)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_frame_selects_ten_bit_hdr_path() {
        let mut v = Video::new(Pixel::YUV420P10LE, 64, 32);
        v.set_color_space(color::Space::BT2020NCL);
        v.set_color_transfer_characteristic(color::TransferCharacteristic::SMPTE2084);
        let s = Description::new(&v, native(v.format()).unwrap()).settings();
        assert_eq!(s.format, Format::I010);
        assert_eq!(s.source.transfer, Transfer::Pq);
        assert_eq!(s.source.primaries, Primaries::Bt2020);
        assert_eq!(s.tone_map, ToneMap::Bt2390);
    }

    #[test]
    #[ignore = "requires ffmpeg CLI with libx264 and AAC to generate the fixture"]
    fn drains_b_frames_and_resamples_audio_without_a_window() {
        ff::init().unwrap();
        let hw = match std::env::var("NOCEBO_TEST_HWACCEL").as_deref() {
            Ok("cuda") => Some(Hardware::Cuda),
            Ok("vaapi") => Some(Hardware::Vaapi),
            Err(std::env::VarError::NotPresent) => None,
            _ => panic!("expected cuda or vaapi"),
        };
        let path = std::env::temp_dir().join(format!("nocebo-av-{}.mp4", std::process::id()));
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-n",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=318x178:rate=24:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=330:duration=1:sample_rate=44100",
                "-c:v",
                "libx264",
                "-bf",
                "3",
                "-c:a",
                "aac",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let (tx, rx) = std::sync::mpsc::sync_channel(6);
        let worker = std::thread::spawn(move || {
            let result = ff::format::input(&path)
                .map_err(Error::from)
                .and_then(|input| run(input, Some(48000), hw, None, &tx));
            std::fs::remove_file(path).unwrap();
            result
        });
        let (mut count, mut samples, mut end) = (0, 0, false);
        for media in rx {
            assert!(!end);
            match media.unwrap() {
                Media::Picture(p) => {
                    assert_eq!(
                        p.desc.format,
                        if hw.is_some() {
                            Format::Nv12
                        } else {
                            Format::I420
                        }
                    );
                    let Pixels::Host(bytes) = p.pixels else {
                        panic!()
                    };
                    assert_eq!(bytes.len(), 318 * 178 * 3 / 2);
                    assert!((p.pts - count as f64 / 24.).abs() < 0.001);
                    count += 1;
                }
                Media::Sound(b) => {
                    assert!((b.pts - samples as f64 / 48000.).abs() < 0.001);
                    samples += b.samples.len();
                }
                Media::End => end = true,
            }
        }
        worker.join().unwrap().unwrap();
        assert!(end);
        assert_eq!(count, 24);
        assert!((48000..50000).contains(&samples));
    }
}
