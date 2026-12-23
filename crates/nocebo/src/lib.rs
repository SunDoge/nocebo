//! Offscreen video renderer. Reuse a [Plan] for consecutive frames of one format.
use color::*;
pub use nocebo_color as color;
pub use nocebo_filters::{Filter, dither::Dither};
pub use nocebo_grain as grain;
pub use nocebo_runtime as runtime;
pub use nocebo_tensor as tensor;
use std::sync::mpsc;
pub use wgpu;
use wgpu::util::DeviceExt;

#[derive(Debug, snafu::Snafu)]
pub enum Error {
    #[snafu(transparent)]
    Tensor { source: nocebo_tensor::Error },
    #[snafu(transparent)]
    Schedule { source: nocebo_ir::Error },
    #[snafu(transparent)]
    Adapter { source: wgpu::RequestAdapterError },
    #[snafu(transparent)]
    Device { source: wgpu::RequestDeviceError },
    #[snafu(display("invalid or unsupported frame dimensions"))]
    Size,
    #[snafu(display("invalid frame or texture layout"))]
    Layout,
    #[snafu(display("invalid or nonmonotonic timestamp"))]
    Timestamp,
    #[snafu(display("invalid WGSL hook: {source}"))]
    Shader { source: wgpu::Error },
    #[snafu(display("surface acquisition failed: {reason}"))]
    Surface { reason: String },
    #[snafu(display("peak must be 1..=10000 nits and dither depth must be 1..=8"))]
    Color,
    #[snafu(display("color controls require ±100 percent or ±180 degrees for hue"))]
    Controls,
    #[snafu(display("invalid debanding parameters"))]
    Deband,
    #[snafu(display("invalid Dolby Vision metadata or frame configuration"))]
    DolbyVision,
    #[snafu(display("invalid HDR10+ metadata or tone mapping mode"))]
    Hdr10Plus,
    #[snafu(transparent)]
    Grain { source: grain::Error },
    #[snafu(display("expected {expected} bytes, received {actual}"))]
    Length { expected: usize, actual: usize },
    #[snafu(context(false), display("GPU poll failed: {source}"))]
    Poll { source: wgpu::PollError },
    #[snafu(context(false), display("GPU map callback lost: {source}"))]
    Callback { source: std::sync::mpsc::RecvError },
    #[snafu(context(false), display("GPU map failed: {source}"))]
    Mapping { source: wgpu::BufferAsyncError },
    #[snafu(context(false), display("GPU map range failed: {source}"))]
    MapRange { source: wgpu::MapRangeError },
}

pub mod cnn;
pub mod dovi;
mod effects;
pub mod scene;
pub mod timeline;
pub use effects::*;
mod frame;
mod interop;
mod playback;
pub use playback::{Playback, PlaybackTarget, PresentStatus};
mod motion;
pub use frame::{Format, Plane};
pub use interop::{Neighbor, Presenter};

/// Spatial debanding before linearization. Threshold and grain use thousandths
/// of the signal range. Radius is in source pixels.
#[derive(Clone, Copy, Debug)]
pub struct Deband {
    pub iterations: u8,
    pub threshold: f32,
    pub radius: f32,
    pub grain: f32,
}
impl Default for Deband {
    fn default() -> Self {
        Self {
            iterations: 1,
            threshold: 3.,
            radius: 16.,
            grain: 4.,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    pub format: Format,
    pub yuv: Yuv,
    pub source: ColorSpace,
    pub target: ColorSpace,
    pub filter: Filter,
    pub tone_map: ToneMap,
    pub gamut_map: GamutMap,
    /// Quantize with the selected dither method at this many RGB bits per channel.
    pub dither: Option<u8>,
    pub dither_method: Dither,
    pub deband: Option<Deband>,
}
impl Settings {
    fn params(self) -> Result<[u8; 144], Error> {
        let Self {
            format,
            yuv,
            source,
            target,
            tone_map,
            dither,
            ..
        } = self;
        if ![source.peak, target.peak]
            .iter()
            .all(|n| (1.0..=10000.).contains(n))
            || dither.is_some_and(|b| !(1..=8).contains(&b))
        {
            return Err(Error::Color);
        }
        let mut options = [0.; 4];
        if let Some(d) = self.deband {
            if d.iterations > 16
                || !(0.0..=4096.).contains(&d.radius)
                || ![d.threshold, d.grain]
                    .iter()
                    .all(|v| (0.0..=1000.).contains(v))
            {
                return Err(Error::Deband);
            }
            options = [
                d.iterations as f32,
                d.threshold / 1000.,
                d.radius,
                d.grain / 1000.,
            ];
        }
        let modes = [
            format as u32,
            matches!(yuv.range, Range::Limited) as u32,
            source.transfer as u32,
            target.transfer as u32,
        ];
        let [kr, kb] = yuv.matrix.luma();
        let [x, y] = match yuv.location {
            ChromaLocation::Center => [0.5, 0.5],
            ChromaLocation::Left => [0., 0.5],
            ChromaLocation::TopLeft => [0., 0.],
        };
        let [mut r, g, b] = source
            .primaries
            .conversion_to(target.primaries)
            .map(|[x, y, z]| [x, y, z, 0.]);
        r[3] = self.gamut_map as u32 as f32;
        let display = [
            source.peak,
            target.peak,
            tone_map as u32 as f32,
            dither.map_or(0., |n| ((1u32 << n) - 1) as f32),
        ];
        Ok(bytemuck::cast([
            modes.map(f32::from_bits),
            [kr, kb, x, y],
            display,
            r,
            g,
            b,
            source.hlg_params(),
            target.hlg_params(),
            options,
        ]))
    }
}

pub struct Renderer {
    cache: Option<wgpu::PipelineCache>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    direct: wgpu::ComputePipeline,
    decode: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    motion: wgpu::ComputePipeline,
    pyramid: wgpu::ComputePipeline,
    deinterlace: wgpu::ComputePipeline,
    grain: wgpu::ComputePipeline,
    import: wgpu::ComputePipeline,
    import_yuv: [wgpu::ComputePipeline; 3],
    scale: wgpu::ComputePipeline,
    ewa: wgpu::ComputePipeline,
    transform: wgpu::ComputePipeline,
    peak: wgpu::ComputePipeline,
    encode_float: wgpu::ComputePipeline,
    encode: wgpu::ComputePipeline,
}

struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    size: [u32; 2],
}
impl Pass {
    fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
    }
    fn new<const N: usize>(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        size: [u32; 2],
        resources: [wgpu::BindingResource; N],
    ) -> Self {
        let mut binding = 0..;
        let entries = resources.map(|resource| wgpu::BindGroupEntry {
            binding: binding.next().unwrap(),
            resource,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            pipeline: pipeline.clone(),
            group,
            size,
        }
    }
}
/// Compiled frame graph with persistent intermediate textures and filter tables.
pub struct Plan {
    device: wgpu::Device,
    queue: wgpu::Queue,
    src: [u32; 2],
    format: Format,
    passes: Vec<Pass>,
    plane_decoder: Option<interop::PlaneDecoder>,
    // A texture submission has already filled the first linear intermediate.
    decoded_planes: bool,
    input: wgpu::Buffer,
    grain: Option<wgpu::Buffer>,
    dovi: Option<(wgpu::Buffer, wgpu::Buffer)>,
    needs_el: bool,
    neighbors: Option<(wgpu::Buffer, wgpu::Buffer)>,
    needs_neighbors: [bool; 2],
    uniform: wgpu::Buffer,
    hdr10: Option<wgpu::Buffer>,
    import: wgpu::ComputePipeline,
    import_yuv: [wgpu::ComputePipeline; 3],
    peak: Option<wgpu::Buffer>,
    overlay: (wgpu::Buffer, [u32; 2]),
    mix: Option<(wgpu::Buffer, wgpu::Buffer)>,
    flow: Option<wgpu::Texture>,
    len: usize,
    output: wgpu::Texture,
    staging: Option<wgpu::Buffer>,
}

fn weights(filter: Filter, from: u32, to: u32, horizontal: bool) -> Vec<u32> {
    // Dimensions have already been validated against u16 and the device limit.
    let rows = filter.axis(
        (from as u16).try_into().unwrap(),
        (to as u16).try_into().unwrap(),
    );
    let mut words = vec![0; 1 + 3 * rows.len()];
    words[0] = u32::from(horizontal);
    for (i, taps) in rows.into_iter().enumerate() {
        let offset = words.len() as u32;
        words[1 + 3 * i..4 + 3 * i].copy_from_slice(&[
            taps.first,
            taps.weights.len() as u32,
            offset,
        ]);
        words.extend(taps.weights.into_iter().map(f32::to_bits));
    }
    words
}

impl Renderer {
    pub async fn new() -> Result<Self, Error> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;
        let (device, queue) = adapter.request_device(&Default::default()).await?;
        Ok(Self::from_device(device, queue))
    }
    /// The queue must belong to this device with standard WebGPU limits.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let cache = device
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
            .then(|| {
                // SAFETY: an empty cache never imports external driver data.
                unsafe {
                    device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("nocebo"),
                        data: None,
                        fallback: true,
                    })
                }
            });
        Self::with_pipeline_cache(device, queue, cache)
    }
    /// Share a host-managed wgpu cache from this device, including prewarmed pipelines.
    pub fn with_pipeline_cache(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cache: Option<wgpu::PipelineCache>,
    ) -> Self {
        let compile = |label: &str, source: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                module: &module,
                layout: None,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: cache.as_ref(),
            })
        };
        Self {
            grain: compile("grain", nocebo_shaders::GRAIN),
            deinterlace: compile("deinterlace", nocebo_shaders::DEINTERLACE),
            direct: compile("direct", nocebo_shaders::DIRECT),
            decode: compile("decode", nocebo_shaders::DECODE),
            motion: compile("motion", nocebo_shaders::MOTION),
            pyramid: compile("pyramid", nocebo_shaders::PYRAMID),
            composite: compile("composite", nocebo_shaders::COMPOSITE),
            import_yuv: [
                nocebo_shaders::import_yuv(false),
                nocebo_shaders::import_yuv(true),
                nocebo_shaders::import_p010(),
            ]
            .map(|code| compile("import yuv", &code)),
            import: compile("import", nocebo_shaders::IMPORT),
            ewa: compile("ewa", nocebo_shaders::EWA),
            transform: compile("transform", nocebo_shaders::TRANSFORM),
            peak: compile("peak", nocebo_shaders::PEAK),
            encode_float: compile(
                "encode float",
                &nocebo_shaders::ENCODE.replace("rgba8unorm", "rgba16float"),
            ),
            scale: compile("scale", nocebo_shaders::SCALE),
            encode: compile("encode", nocebo_shaders::ENCODE),
            cache,
            device,
            queue,
        }
    }
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.cache.as_ref()
    }
    pub fn plan(&self, src: [u32; 2], dst: [u32; 2], settings: Settings) -> Result<Plan, Error> {
        self.plan_with(src, dst, settings, Effects::default())
    }
    pub fn plan_with(
        &self,
        src: [u32; 2],
        dst: [u32; 2],
        settings: Settings,
        effects: Effects,
    ) -> Result<Plan, Error> {
        self.build(src, dst, settings, effects, None)
    }
    fn build(
        &self,
        src: [u32; 2],
        dst: [u32; 2],
        settings: Settings,
        effects: Effects,
        hook: Option<&wgpu::ComputePipeline>,
    ) -> Result<Plan, Error> {
        Ok(self
            .build_target(src, dst, settings, effects, hook, None)?
            .0)
    }

    fn build_target(
        &self,
        src: [u32; 2],
        dst: [u32; 2],
        settings: Settings,
        effects: Effects,
        hook: Option<&wgpu::ComputePipeline>,
        target: Option<PlaybackTarget>,
    ) -> Result<(Plan, Option<playback::Screen>), Error> {
        use wgpu::BindingResource::TextureView as View;
        use wgpu::{BufferUsages as B, TextureFormat as T, TextureUsages as U};
        let device = &self.device;
        let limits = device.limits();
        let max = limits.max_texture_dimension_2d.min(u16::MAX as u32);
        if src.into_iter().chain(dst).any(|x| x == 0 || x > max) {
            return Err(Error::Size);
        }
        let (scaled_src, transform_params) = effects.geometry.params(src)?;
        let mix_frames = effects.mix_frames || effects.motion_compensation;
        let program = nocebo_ir::Program {
            source: src,
            target: dst,
            transform: (mix_frames || effects.geometry != Geometry::default())
                .then_some(scaled_src),
            detect_peak: effects.detect_peak,
            ewa: settings.filter == Filter::EwaLanczos,
            extended_decode: settings.deband.is_some()
                || effects.grain.is_some()
                || effects.dovi.is_some(),
            extended_encode: hook.is_some()
                || settings.dither.is_some()
                || effects.lut.is_some()
                || effects.overlay_size.is_some()
                || effects.float_output,
        };
        use nocebo_ir::{Schedule, Stage};
        let (direct, stages, dst, presentation) = if let Some(target) = target {
            let mut screen = program.playback(target.viewport(settings, effects))?;
            if screen.video_size.iter().any(|&x| x > max) {
                return Err(Error::Size);
            }
            (
                false,
                std::mem::take(&mut screen.stages),
                screen.video_size,
                Some((target, screen)),
            )
        } else {
            match program.compile()? {
                Schedule::Direct => (true, Vec::new(), dst, None),
                Schedule::Staged(stages) => (false, stages, dst, None),
            }
        };
        let overlay_size = effects.overlay_size.unwrap_or([0; 2]);
        if overlay_size.iter().any(|&x| x > max) {
            return Err(Error::Size);
        }
        let overlay_len = 16 + overlay_size[0] as u64 * overlay_size[1] as u64 * 4;
        if overlay_len
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(Error::Size);
        }
        let len = settings.format.byte_len(src).ok_or(Error::Size)?;
        let padded = (len as u64).next_multiple_of(4);
        if padded > limits.max_storage_buffer_binding_size || padded > limits.max_buffer_size {
            return Err(Error::Size);
        }
        let mut layer_size = 4;
        if let Some(dv) = effects.dovi {
            if !matches!(
                settings.format,
                Format::P010 | Format::I010 | Format::I210 | Format::I410
            ) || settings.source.transfer != Transfer::Pq
                || settings.source.primaries != Primaries::Bt2020
            {
                return Err(Error::DolbyVision);
            }
            if dv.nlq.is_some() {
                layer_size = src[0] as u64 * src[1] as u64 * 12;
            }
        }
        if layer_size
            > limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
        {
            return Err(Error::Size);
        }
        let el = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("enhancement layer"),
            size: layer_size,
            usage: B::STORAGE | B::COPY_DST,
            mapped_at_creation: false,
        });
        let dv_data = effects
            .dovi
            .map(dovi::Metadata::pack)
            .transpose()?
            .unwrap_or_else(|| vec![0.]);
        let dv = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RPU"),
            usage: B::STORAGE | B::COPY_DST,
            contents: bytemuck::cast_slice(&dv_data),
        });
        let mut params = [0u8; 256];
        params[224..].copy_from_slice(&effects.controls.params()?);
        params[..144].copy_from_slice(&settings.params()?);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("color"),
            usage: B::UNIFORM | B::COPY_DST,
            contents: &params,
        });
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("input"),
            size: padded,
            usage: B::STORAGE | B::COPY_DST,
            mapped_at_creation: false,
        });
        let texture = |[width, height]: [u32; 2], format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_SRC,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        };
        let (format, encode) = if effects.float_output {
            (T::Rgba16Float, &self.encode_float)
        } else {
            (T::Rgba8Unorm, &self.encode)
        };
        let mut view = if direct {
            texture(dst, format)
        } else {
            texture(src, T::Rgba16Float)
        }
        .create_view(&Default::default());
        let plane_decoder = if presentation
            .as_ref()
            .is_some_and(|(_, screen)| screen.sample_planes)
            && !matches!(
                settings.format,
                Format::Bgra8 | Format::Rgba8 | Format::Rgba16Float
            ) {
            Some(interop::PlaneDecoder::new(
                device,
                self.cache.clone(),
                settings.format.ten_bit(),
                uniform.clone(),
                view.clone(),
            ))
        } else {
            None
        };
        let mut passes = Vec::new();
        let mut grain_bytes = 4;
        let grain = if let Some(grain) = effects.grain {
            let table = settings.format.grain_table(src, grain)?;
            grain_bytes = len as u64 * if settings.format.ten_bit() { 2 } else { 4 };
            if grain_bytes
                > limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size)
            {
                return Err(Error::Size);
            }
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grain table"),
                    usage: B::STORAGE | B::COPY_DST,
                    contents: bytemuck::cast_slice(&table),
                }),
            )
        } else {
            None
        };
        let grained = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grained planes"),
            usage: B::STORAGE,
            size: grain_bytes,
            mapped_at_creation: false,
        });
        let decode = |passes: &mut Vec<Pass>, input: &wgpu::Buffer, view: &wgpu::TextureView| {
            if let Some(table) = &grain {
                passes.push(Pass::new(
                    device,
                    &self.grain,
                    src,
                    [
                        uniform.as_entire_binding(),
                        input.as_entire_binding(),
                        table.as_entire_binding(),
                        grained.as_entire_binding(),
                    ],
                ));
            }
            passes.push(Pass::new(
                device,
                &self.decode,
                src,
                [
                    uniform.as_entire_binding(),
                    input.as_entire_binding(),
                    View(view),
                    dv.as_entire_binding(),
                    el.as_entire_binding(),
                    grained.as_entire_binding(),
                ],
            ));
        };
        if direct {
            passes.push(Pass::new(
                device,
                &self.direct,
                dst,
                [
                    uniform.as_entire_binding(),
                    input.as_entire_binding(),
                    View(&view),
                ],
            ));
        } else {
            decode(&mut passes, &input, &view);
        }
        let geo = effects.geometry;
        let mut neighbors = None;
        if geo.field != Field::Both && geo.deinterlace != Deinterlace::Bob {
            let cfg = [
                geo.deinterlace as u32,
                geo.field as u32,
                if geo.bottom_first { 2 } else { 1 },
                0,
            ];
            let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("field order"),
                usage: B::UNIFORM,
                contents: bytemuck::cast_slice(&cfg),
            });
            let mut neighbor = || {
                let frame = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("temporal frame"),
                    usage: B::STORAGE | B::COPY_DST,
                    size: padded,
                    mapped_at_creation: false,
                });
                let decoded = texture(src, T::Rgba16Float).create_view(&Default::default());
                decode(&mut passes, &frame, &decoded);
                (frame, decoded)
            };
            let (a, prev) = neighbor();
            let (b, next) = neighbor();
            let progressive = texture(src, T::Rgba16Float).create_view(&Default::default());
            passes.push(Pass::new(
                device,
                &self.deinterlace,
                src,
                [
                    params.as_entire_binding(),
                    View(&prev),
                    View(&view),
                    View(&next),
                    View(&progressive),
                ],
            ));
            neighbors = Some((a, b));
            view = progressive;
        }
        let mut flow = None;
        let mut mix = None;
        let peak = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("peak"),
            size: 4,
            usage: B::STORAGE | B::COPY_DST,
            mapped_at_creation: false,
        });
        let mut current = src;
        let mut detect_peak = false;
        for stage in stages {
            let (size, pipeline, table) = match stage {
                Stage::Transform(size) => {
                    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("geometry"),
                        usage: B::UNIFORM | B::COPY_DST,
                        contents: &transform_params,
                    });
                    let mut other = view.clone();
                    if mix_frames {
                        let second = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("second frame"),
                            size: padded,
                            usage: B::STORAGE | B::COPY_DST,
                            mapped_at_creation: false,
                        });
                        other = texture(src, T::Rgba16Float).create_view(&Default::default());
                        decode(&mut passes, &second, &other);
                        mix = Some((second, params.clone()));
                    }
                    if effects.motion_compensation {
                        flow = Some(self.flow(&mut passes, src, &view, &other));
                    }
                    let flow_view = flow
                        .as_ref()
                        .map(|tex| tex.create_view(&Default::default()))
                        .unwrap_or_else(|| view.clone());
                    let next = texture(size, T::Rgba16Float).create_view(&Default::default());
                    passes.push(Pass::new(
                        device,
                        &self.transform,
                        size,
                        [
                            params.as_entire_binding(),
                            View(&view),
                            View(&other),
                            View(&next),
                            View(&flow_view),
                        ],
                    ));
                    view = next;
                    current = size;
                    continue;
                }
                Stage::MeasurePeak(size) => {
                    passes.push(Pass::new(
                        device,
                        &self.peak,
                        size,
                        [View(&view), peak.as_entire_binding()],
                    ));
                    detect_peak = true;
                    continue;
                }

                Stage::Ewa(size) => (
                    size,
                    &self.ewa,
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("jinc"),
                        usage: B::STORAGE,
                        contents: bytemuck::cast_slice(&nocebo_filters::ewa_table()),
                    }),
                ),
                Stage::Horizontal(size) | Stage::Vertical(size) => {
                    let horizontal = matches!(stage, Stage::Horizontal(_));
                    let axis = usize::from(!horizontal);
                    let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("weights"),
                        usage: B::STORAGE,
                        contents: bytemuck::cast_slice(&weights(
                            settings.filter,
                            current[axis],
                            size[axis],
                            horizontal,
                        )),
                    });
                    (size, &self.scale, table)
                }
            };
            let next = texture(size, T::Rgba16Float).create_view(&Default::default());
            passes.push(Pass::new(
                device,
                pipeline,
                size,
                [table.as_entire_binding(), View(&view), View(&next)],
            ));
            view = next;
            current = size;
        }
        let overlay = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay"),
            size: overlay_len,
            usage: B::STORAGE | B::COPY_DST,
            mapped_at_creation: false,
        });
        let mut output = view.texture().clone();
        let mut screen = None;
        if !direct {
            let lut = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cube"),
                usage: B::STORAGE,
                contents: bytemuck::cast_slice(&effects::lut_data(effects.lut)),
            });
            let noise = match settings.dither_method {
                Dither::Bayer => nocebo_filters::dither::bayer(8).unwrap(),
                Dither::WhiteNoise => vec![1f32],
                Dither::BlueNoise => {
                    static TILE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
                    TILE.get_or_init(|| nocebo_filters::dither::blue_noise(32).unwrap())
                        .clone()
                }
            };
            let dither = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dither"),
                usage: B::STORAGE,
                contents: bytemuck::cast_slice(&noise),
            });
            if let Some((target, layout)) = presentation {
                screen = Some(playback::Screen::new(
                    device,
                    self.cache.as_ref(),
                    target,
                    layout,
                    settings,
                    [
                        uniform.as_entire_binding(),
                        View(&view),
                        lut.as_entire_binding(),
                        peak.as_entire_binding(),
                        overlay.as_entire_binding(),
                        dither.as_entire_binding(),
                    ],
                ));
            } else {
                output = texture(dst, format);
                passes.push(Pass::new(
                    device,
                    hook.unwrap_or(encode),
                    dst,
                    [
                        uniform.as_entire_binding(),
                        View(&view),
                        View(&output.create_view(&Default::default())),
                        lut.as_entire_binding(),
                        peak.as_entire_binding(),
                        overlay.as_entire_binding(),
                        dither.as_entire_binding(),
                    ],
                ));
            }
        }
        Ok((
            Plan {
                device: device.clone(),
                queue: self.queue.clone(),
                src,
                format: settings.format,
                passes,
                plane_decoder,
                decoded_planes: false,
                input,
                import: self.import.clone(),
                import_yuv: self.import_yuv.clone(),
                grain,
                dovi: effects.dovi.map(|_| (dv, el)),
                needs_el: layer_size > 4,
                needs_neighbors: [neighbors.is_some(); 2],
                neighbors,
                uniform: uniform.clone(),
                hdr10: (settings.tone_map == ToneMap::St2094_40).then_some(uniform),
                len,
                output,
                staging: None,
                peak: detect_peak.then_some(peak),
                overlay: (overlay, overlay_size),
                mix,
                flow,
            },
            screen,
        ))
    }
}

impl Plan {
    /// Submit a frame without waiting. The texture is overwritten by the next submission.
    pub fn submit(&mut self, frame: &[u8]) -> Result<&wgpu::Texture, Error> {
        let encoder = self.record(frame)?;
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }

    /// Reprocess the most recent input on the GPU, for example after changing
    /// subtitles. Call after a successful submission. No host frame is uploaded.
    pub fn resubmit(&mut self) -> Result<&wgpu::Texture, Error> {
        self.check_inputs()?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.dispatch(&mut encoder);
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }

    fn check_inputs(&self) -> Result<(), Error> {
        if self.needs_neighbors.contains(&true) {
            return Err(Error::Layout);
        }
        if self.needs_el {
            return Err(Error::DolbyVision);
        }
        Ok(())
    }
    fn record(&mut self, frame: &[u8]) -> Result<wgpu::CommandEncoder, Error> {
        self.check_inputs()?;
        self.upload(&self.input, frame)?;
        self.decoded_planes = false;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.dispatch(&mut encoder);
        Ok(encoder)
    }
    fn upload(&self, buffer: &wgpu::Buffer, frame: &[u8]) -> Result<(), Error> {
        if frame.len() != self.len {
            return Err(Error::Length {
                expected: self.len,
                actual: frame.len(),
            });
        }
        if self.len.is_multiple_of(4) {
            self.queue.write_buffer(buffer, 0, frame);
        } else {
            let mut padded = frame.to_vec();
            padded.resize(self.input.size() as usize, 0);
            self.queue.write_buffer(buffer, 0, &padded);
        }
        Ok(())
    }
    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(buf) = &self.peak {
            encoder.clear_buffer(buf, 0, None);
        }
        for stage in &self.passes[usize::from(self.decoded_planes)..] {
            stage.record(encoder);
        }
    }

    /// Blocking readback for native applications. Returns tightly packed straight RGBA8 or RGBA16Float.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render(&mut self, frame: &[u8]) -> Result<Vec<u8>, Error> {
        self.render_mapped(frame, owned_pixels)
    }
    /// Borrow the mapped result until the callback returns. Arguments are the
    /// entire byte buffer, row stride including padding, and active bytes per row.
    /// Skip padding when writing tightly packed frames.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_mapped<R>(
        &mut self,
        frame: &[u8],
        consume: impl FnOnce(&[u8], usize, usize) -> R,
    ) -> Result<R, Error> {
        let encoder = self.record(frame)?;
        self.readback(&self.output.clone(), encoder, consume)
    }
    /// Read the last submitted texture without rerendering.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn download(&mut self) -> Result<Vec<u8>, Error> {
        self.readback(
            &self.output.clone(),
            self.device.create_command_encoder(&Default::default()),
            owned_pixels,
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn readback<R>(
        &mut self,
        texture: &wgpu::Texture,
        mut encoder: wgpu::CommandEncoder,
        consume: impl FnOnce(&[u8], usize, usize) -> R,
    ) -> Result<R, Error> {
        let size = texture.size();
        let row = size.width
            * if texture.format() == wgpu::TextureFormat::Rgba16Float {
                8
            } else {
                4
            };
        let pitch = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = pitch as u64 * size.height as u64;
        if bytes > self.device.limits().max_buffer_size {
            return Err(Error::Size);
        }
        if self.staging.as_ref().is_some_and(|b| b.size() != bytes) {
            self.staging = None;
        }
        let buffer = self.staging.get_or_insert_with(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        // Release the view before unmapping, including on callback unwind.
        struct Unmap<'a>(&'a wgpu::Buffer);
        impl Drop for Unmap<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }
        let _guard = Unmap(buffer);
        let mapped = buffer.slice(..).get_mapped_range()?;
        Ok(consume(&mapped, pitch as usize, row as usize))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn owned_pixels(data: &[u8], stride: usize, row: usize) -> Vec<u8> {
    if stride == row {
        return data.to_vec();
    }
    let mut pixels = Vec::with_capacity(data.len() / stride * row);
    for line in data.chunks_exact(stride) {
        pixels.extend_from_slice(&line[..row]);
    }
    pixels
}
