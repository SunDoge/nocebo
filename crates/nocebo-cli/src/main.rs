use nocebo::{
    color::{lut::Lut, *},
    *,
};
use snafu::{OptionExt, ResultExt, Snafu};
use std::{
    io::{self, BufRead, Read, Write},
    path::PathBuf,
};
use usage_rs::{Args, Cli, Subcommands};
type Result<T> = std::result::Result<T, CliError>;
#[derive(Debug, Snafu)]
enum CliError {
    #[snafu(transparent)]
    Render { source: nocebo::Error },
    #[snafu(transparent)]
    Lut { source: lut::Error },
    #[snafu(display("cannot read {}: {source}",path.display()))]
    Read { path: PathBuf, source: io::Error },
    #[snafu(context(false), display("raw stream failed: {source}"))]
    Stream { source: io::Error },
    #[snafu(display("cannot process {}: {source}",path.display()))]
    ImageFile {
        path: PathBuf,
        source: image::ImageError,
    },
    #[snafu(display("expected WIDTHxHEIGHT, got {value}"))]
    Size { value: String },
    #[snafu(display("invalid dimension in {value}: {source}"))]
    Dimension {
        value: String,
        source: std::num::ParseIntError,
    },
    #[snafu(display("choose either --icc or --lut"))]
    Profiles,
    #[snafu(display("unknown raw format {value}"))]
    FormatName { value: String },
}

/// Scale and color-convert images and raw video with wgpu.
#[derive(Cli)]
#[usage(bin = "nocebo-cli", version, arg_required_else_help)]
struct App {
    #[usage(subcommand)]
    command: Command,
}
#[derive(Subcommands)]
enum Command {
    /// Resize a PNG or JPEG and write PNG.
    Image(Image),
    /// Read packed video from stdin and write RGBA8 to stdout.
    Raw(Raw),
}
#[derive(Args)]
struct Image {
    input: PathBuf,
    output: PathBuf,
    #[usage(flatten)]
    options: Options,
}
#[derive(Args)]
struct Raw {
    /// P010 defaults to limited BT.2020 PQ, other YUV to limited BT.709.
    #[usage(choices(
        "rgba", "bgra", "rgba16f", "nv12", "i420", "i422", "i444", "i010", "i210", "i410", "p010"
    ))]
    format: String,
    /// Input WIDTHxHEIGHT
    source: String,
    #[usage(flatten)]
    options: Options,
    /// Write little-endian RGBA16Float instead of RGBA8.
    #[usage(long)]
    float_output: bool,
    /// Interpret YUV as full range.
    #[usage(long)]
    full_range: bool,
    /// Signal peak in nits.
    #[usage(long)]
    peak: Option<f32>,
    #[usage(
        long,
        choices(
            "clip",
            "hable",
            "reinhard",
            "mobius",
            "gamma",
            "linear",
            "linearlight",
            "bt2390",
            "bt2446a",
            "spline",
            "st2094-10",
            "st2094-40"
        )
    )]
    tone_map: Option<String>,
    /// Measure the peak of each frame for tone mapping.
    #[usage(long)]
    detect_peak: bool,
}
#[derive(Args)]
struct Options {
    /// Output WIDTHxHEIGHT
    target: String,
    #[usage(
        default = "lanczos3",
        choices(
            "nearest",
            "bilinear",
            "mitchell",
            "catmull-rom",
            "spline36",
            "ewa-lanczos",
            "lanczos3"
        )
    )]
    filter: String,
    /// Apply a .cube 3D LUT in output space.
    #[usage(long)]
    lut: Option<PathBuf>,
    /// Use a destination RGB ICC profile.
    #[usage(long)]
    icc: Option<PathBuf>,
    /// Remove banding before scaling.
    #[usage(long)]
    deband: bool,
    /// Rotate clockwise in degrees.
    #[usage(long, choices("0", "90", "180", "270"), default = "0")]
    rotate: u16,
    /// Trusted WGSL file defining fn hook(rgb:vec3f,pos:vec2u)->vec3f.
    #[usage(long)]
    hook: Option<PathBuf>,
}
fn size(s: &str) -> Result<[u32; 2]> {
    let (w, h) = s.split_once('x').context(SizeSnafu { value: s })?;
    Ok([
        w.parse().context(DimensionSnafu { value: s })?,
        h.parse().context(DimensionSnafu { value: s })?,
    ])
}
impl Options {
    fn plan(
        &self,
        src: [u32; 2],
        mut settings: Settings,
        detect_peak: bool,
        float_output: bool,
    ) -> Result<Plan> {
        settings.filter = match self.filter.as_str() {
            "nearest" => Filter::Nearest,
            "bilinear" => Filter::Bilinear,
            "mitchell" => Filter::Mitchell,
            "catmull-rom" => Filter::CatmullRom,
            "spline36" => Filter::Spline36,
            "ewa-lanczos" => Filter::EwaLanczos,
            _ => Filter::Lanczos3,
        };
        settings.deband = self.deband.then(Deband::default);
        let rotation = match self.rotate {
            90 => Rotation::Cw90,
            180 => Rotation::Cw180,
            270 => Rotation::Cw270,
            _ => Rotation::None,
        };
        let lut = match (&self.lut, &self.icc) {
            (Some(_), Some(_)) => return ProfilesSnafu.fail(),
            (Some(path), None) => Some(Lut::parse_cube(
                &std::fs::read_to_string(path).context(ReadSnafu { path })?,
            )?),
            (None, Some(path)) => Some(Lut::icc(
                None,
                Some(&std::fs::read(path).context(ReadSnafu { path })?),
                33,
            )?),
            _ => None,
        };
        let effects = Effects {
            geometry: Geometry {
                rotation,
                ..Default::default()
            },
            lut: lut.as_ref(),
            detect_peak,
            float_output,
            ..Default::default()
        };
        let dst = size(&self.target)?;
        let gpu = pollster::block_on(Renderer::new())?;
        Ok(if let Some(path) = &self.hook {
            pollster::block_on(gpu.plan_with_hook(
                src,
                dst,
                settings,
                effects,
                &std::fs::read_to_string(path).context(ReadSnafu { path })?,
            ))?
        } else {
            gpu.plan_with(src, dst, settings, effects)?
        })
    }
}
#[snafu::report]
fn main() -> std::result::Result<(), CliError> {
    match App::parse().command {
        Command::Image(args) => {
            let img = image::open(&args.input)
                .context(ImageFileSnafu { path: args.input })?
                .into_rgba8();
            let dst = size(&args.options.target)?;
            let out = args
                .options
                .plan(
                    [img.width(), img.height()],
                    Settings::default(),
                    false,
                    false,
                )?
                .render(&img)?;
            image::save_buffer_with_format(
                &args.output,
                &out,
                dst[0],
                dst[1],
                image::ColorType::Rgba8,
                image::ImageFormat::Png,
            )
            .context(ImageFileSnafu { path: args.output })?;
        }
        Command::Raw(args) => {
            let src = size(&args.source)?;
            let format = match args.format.as_str() {
                "rgba" => Format::Rgba8,
                "bgra" => Format::Bgra8,
                "rgba16f" => Format::Rgba16Float,
                "i422" => Format::I422,
                "i444" => Format::I444,
                "i010" => Format::I010,
                "i210" => Format::I210,
                "i410" => Format::I410,
                "nv12" => Format::Nv12,
                "i420" => Format::I420,
                "p010" => Format::P010,
                _ => return FormatNameSnafu { value: args.format }.fail(),
            };
            let mut settings = Settings {
                format,
                ..Default::default()
            };
            match format {
                Format::P010 => {
                    settings.source = ColorSpace {
                        primaries: Primaries::Bt2020,
                        transfer: Transfer::Pq,
                        peak: 1000.,
                    };
                    settings.yuv.matrix = Matrix::Bt2020;
                    settings.tone_map = ToneMap::Reinhard;
                    if !args.float_output {
                        settings.dither = Some(8);
                    }
                }
                Format::Rgba8 | Format::Bgra8 | Format::Rgba16Float => {}
                _ => settings.source.transfer = Transfer::Bt1886,
            }
            if args.full_range {
                settings.yuv.range = Range::Full;
            }
            if let Some(n) = args.peak {
                settings.source.peak = n;
            }
            if let Some(mode) = args.tone_map {
                settings.tone_map = match mode.as_str() {
                    "hable" => ToneMap::Hable,
                    "reinhard" => ToneMap::Reinhard,
                    "mobius" => ToneMap::Mobius,
                    "gamma" => ToneMap::Gamma,
                    "linear" => ToneMap::Linear,
                    "linearlight" => ToneMap::LinearLight,
                    "bt2390" => ToneMap::Bt2390,
                    "bt2446a" => ToneMap::Bt2446a,
                    "spline" => ToneMap::Spline,
                    "st2094-10" => ToneMap::St2094_10,
                    "st2094-40" => ToneMap::St2094_40,
                    _ => ToneMap::Clip,
                };
            }
            let mut plan = args
                .options
                .plan(src, settings, args.detect_peak, args.float_output)?;
            let mut frame = vec![
                0;
                format
                    .byte_len(src)
                    .context(SizeSnafu { value: args.source })?
            ];
            let mut input = io::stdin().lock();
            let mut output = io::BufWriter::new(io::stdout().lock());
            while !input.fill_buf()?.is_empty() {
                input.read_exact(&mut frame)?;
                plan.render_mapped(&frame, |data, stride, row| {
                    if stride == row {
                        return output.write_all(data);
                    }
                    for line in data.chunks_exact(stride) {
                        output.write_all(&line[..row])?;
                    }
                    Ok(())
                })??;
            }
            output.flush()?;
        }
    }
    Ok(())
}
