//! Experimental GPU execution of a 2x convolution and pixel-shuffle network.
//! The model supplies trusted WGSL. No model weights are linked into nocebo.
use crate::{Error, Pass};
pub use nocebo_ir::{Layer, Network, TemporalPlan};
use nocebo_tensor::{Storage, Tensor, TensorType};
use wgpu::{BindingResource, TextureFormat as T, TextureUsages as U};

/// Slots share immutable pipelines and scratch tensors. Record each frame's
/// complete pass sequence on the same queue before reusing the scratch space.
pub struct Upscaler {
    frames: Vec<Frame>,
    features: Vec<Tensor>,
    temporal: Option<TemporalPlan>,
}

pub struct Frame {
    passes: Vec<Pass>,
    input: Tensor,
    output: Tensor,
}

impl Upscaler {
    /// Each kernel binds inputs in order, then its storage output. The last
    /// kernel additionally binds a linear sampler. Workgroups must be 8x8.
    pub async fn new(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        layers: &[Layer],
        kernels: &[String],
    ) -> Result<Self, Error> {
        Self::build(device, input, layers, kernels, None, None).await
    }
    /// Retain independent input and result textures for pipelined display.
    pub async fn streaming(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        layers: &[Layer],
        kernels: &[String],
    ) -> Result<Self, Error> {
        Self::buffered(device, input, layers, kernels, 1).await
    }
    /// Keep up to seven future frames in addition to the displayed frame.
    pub async fn buffered(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        layers: &[Layer],
        kernels: &[String],
        lookahead: usize,
    ) -> Result<Self, Error> {
        Self::build(device, input, layers, kernels, Some(lookahead), None).await
    }
    /// Compile with the same pipeline cache as the rest of the renderer.
    pub async fn for_renderer(
        gpu: &crate::Renderer,
        input: &wgpu::Texture,
        layers: &[Layer],
        kernels: &[String],
        lookahead: Option<usize>,
    ) -> Result<Self, Error> {
        Self::build(
            gpu.device(),
            input,
            layers,
            kernels,
            lookahead,
            gpu.pipeline_cache(),
        )
        .await
    }
    async fn build(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        layers: &[Layer],
        kernels: &[String],
        lookahead: Option<usize>,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, Error> {
        let size = [input.width(), input.height()];
        if input.format() != T::Rgba8Unorm
            || input.dimension() != wgpu::TextureDimension::D2
            || input.sample_count() != 1
            || input.depth_or_array_layers() != 1
            || !input.usage().contains(U::TEXTURE_BINDING)
            || layers.len() != kernels.len()
        {
            return Err(Error::Layout);
        }
        let net = if let Some(depth) = lookahead {
            Network::buffered(size, layers, depth, |_| {})?
        } else {
            Network::compile(size, layers)?
        };
        if net
            .doubled
            .iter()
            .any(|&n| n > device.limits().max_texture_dimension_2d)
        {
            return Err(Error::Size);
        }
        let allocate = |ty: &TensorType, usage| -> Result<Tensor, Error> {
            let format = ty.rgba_format().ok_or(Error::Layout)?;
            let [1, height, width, 4] = *ty.shape() else {
                return Err(Error::Layout);
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CNN"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                dimension: wgpu::TextureDimension::D2,
                mip_level_count: 1,
                sample_count: 1,
                format,
                usage: U::TEXTURE_BINDING | usage,
                texture_binding_view_dimension: None,
                view_formats: if format == T::Rgba8Unorm {
                    &[T::Rgba8UnormSrgb]
                } else {
                    &[]
                },
            });
            Ok(Tensor::new(ty.clone(), Storage::from_texture(texture))?)
        };

        let features = net
            .features
            .iter()
            .map(|ty| allocate(ty, U::STORAGE_BINDING | U::COPY_SRC))
            .collect::<Result<Vec<_>, _>>()?;

        let view = |t: &Tensor| {
            t.storage()
                .texture()
                .expect("CNN texture")
                .create_view(&Default::default())
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut pipelines = Vec::new();
        for code in kernels {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("CNN layer"),
                source: wgpu::ShaderSource::Wgsl(code.as_str().into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("CNN layer"),
                module: &shader,
                layout: None,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache,
            });
            if let Some(source) = scope.pop().await {
                return Err(Error::Shader { source });
            }
            pipelines.push(pipeline);
        }
        let mut frames = Vec::new();
        for i in 0..net.temporal.map_or(1, TemporalPlan::slots) {
            let input = if i == 0 {
                Tensor::new(net.input.clone(), Storage::from_texture(input.clone()))?
            } else {
                allocate(&net.input, U::RENDER_ATTACHMENT)?
            };
            let output = allocate(&net.output, U::STORAGE_BINDING | U::COPY_SRC)?;
            let views = std::iter::once(&input)
                .chain(&features)
                .map(view)
                .collect::<Vec<_>>();
            let last = view(&output);
            let mut passes = Vec::new();
            for (layer, pipeline) in net.layers.iter().zip(&pipelines) {
                let shuffle = layer.output == 0;
                let target = if shuffle { &last } else { &views[layer.output] };
                let entries: Vec<_> = layer
                    .inputs
                    .iter()
                    .map(|&i| &views[i])
                    .chain([target])
                    .map(BindingResource::TextureView)
                    .chain(shuffle.then_some(BindingResource::Sampler(&sampler)))
                    .enumerate()
                    .map(|(n, resource)| wgpu::BindGroupEntry {
                        binding: n as u32,
                        resource,
                    })
                    .collect();
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CNN bindings"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                if let Some(source) = scope.pop().await {
                    return Err(Error::Shader { source });
                }
                passes.push(Pass {
                    pipeline: pipeline.clone(),
                    group,
                    size: if shuffle { net.doubled } else { size },
                });
            }
            frames.push(Frame {
                passes,
                output,
                input,
            });
        }
        Ok(Self {
            frames,
            features,
            temporal: net.temporal,
        })
    }
    pub fn temporal(&self) -> Option<TemporalPlan> {
        self.temporal
    }
    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }
    pub fn feature_maps(&self) -> usize {
        self.features.len()
    }
    pub fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        self.frames[0].record(encoder)
    }
    pub fn input_tensor(&self) -> &Tensor {
        self.frames[0].input_tensor()
    }
    pub fn output_tensor(&self) -> &Tensor {
        self.frames[0].output_tensor()
    }
    pub fn output(&self) -> &wgpu::Texture {
        self.frames[0].output()
    }
}
impl Frame {
    pub fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        for pass in &self.passes {
            pass.record(encoder);
        }
    }
    pub fn output(&self) -> &wgpu::Texture {
        self.output.storage().texture().expect("CNN output texture")
    }
    pub fn input_tensor(&self) -> &Tensor {
        &self.input
    }
    pub fn output_tensor(&self) -> &Tensor {
        &self.output
    }
}
