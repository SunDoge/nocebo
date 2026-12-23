use crate::{Effects, Error, Format, Plan, Renderer, Settings};
use wgpu::{TextureFormat as T, TextureUsages as U};

impl Renderer {
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// Compile trusted WGSL defining fn hook(rgb:vec3f,pos:vec2u)->vec3f.
    /// Runs on encoded RGB after the 3D LUT and before overlays and dithering.
    pub async fn plan_with_hook(
        &self,
        src: [u32; 2],
        dst: [u32; 2],
        settings: Settings,
        effects: Effects<'_>,
        wgsl: &str,
    ) -> Result<Plan, Error> {
        let mut source = nocebo_shaders::ENCODE.to_owned();
        if effects.float_output {
            source = source.replace("rgba8unorm", "rgba16float");
        }
        source = source.replace("fn hook(rgb:vec3f,pos:vec2u)->vec3f {return rgb;}", wgsl);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("user hook"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("custom encode"),
                module: &module,
                layout: None,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(error) = scope.pop().await {
            return Err(Error::Shader { source: error });
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let plan = self.build(src, dst, settings, effects, Some(&pipeline));
        if let Some(source) = scope.pop().await {
            return Err(Error::Shader { source });
        }
        plan
    }
}
impl Plan {
    pub fn output(&self) -> &wgpu::Texture {
        &self.output
    }
    /// Import a same-device, single-sampled, sampled RGBA/BGRA texture on GPU.
    pub fn submit_texture(&mut self, texture: &wgpu::Texture) -> Result<&wgpu::Texture, Error> {
        if self.needs_neighbors
            || !matches!(self.format, Format::Rgba8 | Format::Rgba16Float)
            || !matches!(
                texture.format(),
                T::Rgba8Unorm | T::Bgra8Unorm | T::Rgba16Float | T::Rgb10a2Unorm
            )
            || !texture.usage().contains(U::TEXTURE_BINDING)
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.sample_count() != 1
            || texture.depth_or_array_layers() != 1
            || [texture.width(), texture.height()] != self.src
        {
            return Err(Error::Layout);
        }
        let view = texture.create_view(&Default::default());
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("import"),
            layout: &self.import.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.input.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.import);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.src[0].div_ceil(8), self.src[1].div_ceil(8), 1);
        }
        self.dispatch(&mut encoder);
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }
}

/// Present an encoded texture to an already configured non-sRGB surface.
pub struct Presenter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: T,
    blitter: wgpu::util::TextureBlitter,
}
impl Presenter {
    pub fn new(renderer: &Renderer, format: T) -> Result<Self, Error> {
        if !matches!(
            format,
            T::Rgba8Unorm | T::Bgra8Unorm | T::Rgba16Float | T::Rgb10a2Unorm
        ) {
            return Err(Error::Layout);
        }
        Ok(Self {
            device: renderer.device.clone(),
            queue: renderer.queue.clone(),
            format,
            blitter: wgpu::util::TextureBlitter::new(&renderer.device, format),
        })
    }
    pub fn blit(&self, src: &wgpu::Texture, dst: &wgpu::Texture) -> Result<(), Error> {
        if dst.format() != self.format
            || !dst.usage().contains(U::RENDER_ATTACHMENT)
            || !src.usage().contains(U::TEXTURE_BINDING)
            || !matches!(
                src.format(),
                T::Rgba8Unorm | T::Rgba16Float | T::Bgra8Unorm | T::Rgb10a2Unorm
            )
            || [src, dst].iter().any(|t| {
                t.dimension() != wgpu::TextureDimension::D2
                    || t.depth_or_array_layers() != 1
                    || t.sample_count() != 1
            })
            || src == dst
        {
            return Err(Error::Layout);
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.blitter.copy(
            &self.device,
            &mut encoder,
            &src.create_view(&Default::default()),
            &dst.create_view(&wgpu::TextureViewDescriptor {
                mip_level_count: Some(1),
                ..Default::default()
            }),
        );
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Returns true if the surface needs reconfiguration after presentation.
    pub fn present(&self, src: &wgpu::Texture, surface: &wgpu::Surface<'_>) -> Result<bool, Error> {
        let (frame, resize) = acquire(surface)?;
        self.blit(src, &frame.texture)?;
        self.queue.present(frame);
        Ok(resize)
    }
}

impl Plan {
    /// Sample both planes of a native NV12/P010 texture without staging.
    /// Requires direct plane sampling in the playback plan. Decoder padding
    /// on the right and bottom is ignored. The caller synchronizes writes.
    pub fn submit_multiplanar(&mut self, texture: &wgpu::Texture) -> Result<&wgpu::Texture, Error> {
        use wgpu::{BindingResource::TextureView as View, TextureAspect as A};
        let decoder = self.plane_decoder.as_mut().ok_or(Error::Layout)?;
        if !matches!(
            (self.format, texture.format()),
            (Format::Nv12, T::NV12) | (Format::P010, T::P010)
        ) || texture.width() < self.src[0]
            || texture.height() < self.src[1]
            || texture.depth_or_array_layers() != 1
            || texture.sample_count() != 1
            || !texture.usage().contains(U::TEXTURE_BINDING)
            || self.needs_neighbors
            || self.needs_el
        {
            return Err(Error::Layout);
        }
        let [y, uv] = [A::Plane0, A::Plane1].map(|aspect| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                aspect,
                format: texture.format().aspect_specific_format(aspect),
                ..Default::default()
            })
        });
        // P010 plane views are normalized floats, unlike separate R16Uint textures.
        let pipeline = if self.format == Format::P010 {
            decoder
                .normalized
                .get_or_insert_with(|| PlaneDecoder::pipeline(&self.device, false))
        } else {
            &decoder.pipeline
        };
        let pass = crate::Pass::new(
            &self.device,
            pipeline,
            self.src,
            [
                decoder.uniform.as_entire_binding(),
                View(&y),
                View(&uv),
                View(&uv),
                View(&decoder.output),
            ],
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        pass.record(&mut encoder);
        self.decoded_planes = true;
        self.dispatch(&mut encoder);
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }
    /// Import same-device sampled Y, U, V or Y, UV textures. Eight-bit planes
    /// use R8Unorm/Rg8Unorm. Ten-bit words use R16Uint/Rg16Uint in host layout.
    pub fn submit_yuv_textures(
        &mut self,
        planes: &[&wgpu::Texture],
    ) -> Result<&wgpu::Texture, Error> {
        let encoder = self.record_yuv(planes)?;
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }
    pub(super) fn record_yuv(
        &mut self,
        planes: &[&wgpu::Texture],
    ) -> Result<wgpu::CommandEncoder, Error> {
        use wgpu::BindingResource::TextureView as View;
        use wgpu::util::DeviceExt;
        let layout = self.format.layout(self.src).ok_or(Error::Layout)?;
        if layout.len() < 2 || layout.len() != planes.len() || self.needs_neighbors || self.needs_el
        {
            return Err(Error::Layout);
        }
        let ten = self.format.ten_bit();
        let paired = planes.len() == 2;
        for (i, (tex, (row, h))) in planes.iter().zip(layout).enumerate() {
            let (format, bytes) = match (ten, paired && i == 1) {
                (false, false) => (T::R8Unorm, 1),
                (false, true) => (T::Rg8Unorm, 2),
                (true, false) => (T::R16Uint, 2),
                (true, true) => (T::Rg16Uint, 4),
            };
            if tex.format() != format
                || tex.dimension() != wgpu::TextureDimension::D2
                || tex.width() as usize != row / bytes
                || tex.height() as usize != h
                || tex.depth_or_array_layers() != 1
                || tex.sample_count() != 1
                || !tex.usage().contains(U::TEXTURE_BINDING)
            {
                return Err(Error::Layout);
            }
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(decoder) = &mut self.plane_decoder {
            decoder.record(&self.device, self.src, planes, &mut encoder);
            self.decoded_planes = true;
            self.dispatch(&mut encoder);
            return Ok(encoder);
        }
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("UV layout"),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: &u32::from(paired).to_le_bytes(),
            });
        let views = planes
            .iter()
            .map(|tex| tex.create_view(&Default::default()))
            .collect::<Vec<_>>();
        let stage = crate::Pass::new(
            &self.device,
            &self.import_yuv[usize::from(ten)],
            self.src,
            [
                View(&views[0]),
                View(&views[1]),
                View(views.last().unwrap()),
                self.input.as_entire_binding(),
                uniform.as_entire_binding(),
            ],
        );
        stage.record(&mut encoder);
        self.dispatch(&mut encoder);
        Ok(encoder)
    }
}

fn acquire(surface: &wgpu::Surface<'_>) -> Result<(wgpu::SurfaceTexture, bool), Error> {
    use wgpu::CurrentSurfaceTexture::*;
    match surface.get_current_texture() {
        Success(frame) => Ok((frame, false)),
        Suboptimal(frame) => Ok((frame, true)),
        other => Err(Error::Surface {
            reason: format!("{other:?}"),
        }),
    }
}

/// A single cached binding set keeps memory bounded for rotating decoder pools.
pub(super) struct PlaneDecoder {
    pipeline: wgpu::ComputePipeline,
    normalized: Option<wgpu::ComputePipeline>,
    uniform: wgpu::Buffer,
    output: wgpu::TextureView,
    cached: Option<(Vec<wgpu::Texture>, crate::Pass)>,
}

impl PlaneDecoder {
    pub(super) fn new(
        device: &wgpu::Device,
        ten: bool,
        uniform: wgpu::Buffer,
        output: wgpu::TextureView,
    ) -> Self {
        Self {
            pipeline: Self::pipeline(device, ten),
            normalized: None,
            uniform,
            output,
            cached: None,
        }
    }
    fn pipeline(device: &wgpu::Device, ten: bool) -> wgpu::ComputePipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sample YUV planes"),
            source: wgpu::ShaderSource::Wgsl(nocebo_shaders::decode_yuv(ten).into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sample YUV planes"),
            module: &module,
            layout: None,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
    fn record(
        &mut self,
        device: &wgpu::Device,
        size: [u32; 2],
        planes: &[&wgpu::Texture],
        encoder: &mut wgpu::CommandEncoder,
    ) {
        use wgpu::BindingResource::TextureView as View;
        if let Some((bound, pass)) = &self.cached
            && bound.iter().eq(planes.iter().copied())
        {
            pass.record(encoder);
            return;
        }
        let views: Vec<_> = planes
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();
        let pass = crate::Pass::new(
            device,
            &self.pipeline,
            size,
            [
                self.uniform.as_entire_binding(),
                View(&views[0]),
                View(&views[1]),
                View(views.last().unwrap()),
                View(&self.output),
            ],
        );
        pass.record(encoder);
        self.cached = Some((planes.iter().copied().cloned().collect(), pass));
    }
}
