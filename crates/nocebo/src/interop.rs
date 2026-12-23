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
                cache: self.cache.as_ref(),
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
/// Temporal reference for motion-adaptive deinterlacing.
#[derive(Clone, Copy, Debug)]
pub enum Neighbor {
    Previous,
    Next,
}
impl Plan {
    fn neighbor(&self, side: Neighbor) -> Result<&wgpu::Buffer, Error> {
        let (a, b) = self.neighbors.as_ref().ok_or(Error::Layout)?;
        Ok(match side {
            Neighbor::Previous => a,
            Neighbor::Next => b,
        })
    }
    /// Keep a GPU-only snapshot of one reference before the decoder recycles it.
    pub fn set_texture_neighbor(
        &mut self,
        side: Neighbor,
        texture: &wgpu::Texture,
    ) -> Result<(), Error> {
        let dst = self.neighbor(side)?;
        let pass = if matches!(texture.format(), T::NV12 | T::P010) {
            let [y, uv] = self.native_views(texture)?;
            self.pack_planes(&[y, uv], dst, true)
        } else {
            self.pack_rgba(texture, dst)?
        };
        self.submit_neighbor(side, pass);
        Ok(())
    }
    pub fn set_yuv_neighbor(
        &mut self,
        side: Neighbor,
        planes: &[&wgpu::Texture],
    ) -> Result<(), Error> {
        self.validate_planes(planes)?;
        let views = planes
            .iter()
            .map(|p| p.create_view(&Default::default()))
            .collect::<Vec<_>>();
        let pass = self.pack_planes(&views, self.neighbor(side)?, false);
        self.submit_neighbor(side, pass);
        Ok(())
    }
    fn submit_neighbor(&mut self, side: Neighbor, pass: crate::Pass) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        pass.record(&mut encoder);
        self.queue.submit([encoder.finish()]);
        self.needs_neighbors[side as usize] = false;
    }
    /// Validate shared device and queue ownership before importing native frames.
    pub fn belongs_to(&self, gpu: &Renderer) -> bool {
        self.device == gpu.device && self.queue == gpu.queue
    }
    pub fn input_layout(&self) -> (Format, [u32; 2]) {
        (self.format, self.src)
    }
    pub fn output(&self) -> &wgpu::Texture {
        &self.output
    }
    /// Import a same-device, single-sampled, sampled RGBA/BGRA texture on GPU.
    pub fn submit_texture(&mut self, texture: &wgpu::Texture) -> Result<&wgpu::Texture, Error> {
        self.check_inputs()?;
        let pass = self.pack_rgba(texture, &self.input)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        pass.record(&mut encoder);
        self.dispatch(&mut encoder);
        self.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }
    fn pack_rgba(&self, texture: &wgpu::Texture, dst: &wgpu::Buffer) -> Result<crate::Pass, Error> {
        if !matches!(self.format, Format::Rgba8 | Format::Rgba16Float)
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
        Ok(crate::Pass::new(
            &self.device,
            &self.import,
            self.src,
            [
                wgpu::BindingResource::TextureView(&view),
                dst.as_entire_binding(),
            ],
        ))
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
    /// Uses direct sampling when available, otherwise packs on GPU. Decoder padding
    /// on the right and bottom is ignored. The caller synchronizes writes.
    pub fn submit_multiplanar(&mut self, texture: &wgpu::Texture) -> Result<&wgpu::Texture, Error> {
        use wgpu::BindingResource::TextureView as View;
        self.check_inputs()?;
        let [y, uv] = self.native_views(texture)?;
        let pass = if let Some(decoder) = self.plane_decoder.as_mut() {
            // P010 plane views are normalized floats, unlike separate R16Uint textures.
            let pipeline = if self.format == Format::P010 {
                decoder.normalized.get_or_insert_with(|| {
                    PlaneDecoder::pipeline(&self.device, false, decoder.cache.as_ref())
                })
            } else {
                &decoder.pipeline
            };
            self.decoded_planes = true;
            crate::Pass::new(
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
            )
        } else {
            self.pack_planes(&[y, uv], &self.input, true)
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        pass.record(&mut encoder);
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
        self.check_inputs()?;
        self.validate_planes(planes)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(decoder) = &mut self.plane_decoder {
            decoder.record(&self.device, self.src, planes, &mut encoder);
            self.decoded_planes = true;
            self.dispatch(&mut encoder);
            return Ok(encoder);
        }
        let views = planes
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect::<Vec<_>>();
        self.pack_planes(&views, &self.input, false)
            .record(&mut encoder);
        self.dispatch(&mut encoder);
        Ok(encoder)
    }
    fn native_views(&self, texture: &wgpu::Texture) -> Result<[wgpu::TextureView; 2], Error> {
        use wgpu::TextureAspect as A;

        if !matches!(
            (self.format, texture.format()),
            (Format::Nv12, T::NV12) | (Format::P010, T::P010)
        ) || texture.width() < self.src[0]
            || texture.height() < self.src[1]
            || texture.depth_or_array_layers() != 1
            || texture.sample_count() != 1
            || !texture.usage().contains(U::TEXTURE_BINDING)
            || texture.dimension() != wgpu::TextureDimension::D2
        {
            return Err(Error::Layout);
        }
        Ok([A::Plane0, A::Plane1].map(|aspect| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                aspect,
                format: texture.format().aspect_specific_format(aspect),
                ..Default::default()
            })
        }))
    }
    fn validate_planes(&self, planes: &[&wgpu::Texture]) -> Result<(), Error> {
        let layout = self.format.layout(self.src).ok_or(Error::Layout)?;
        if layout.len() < 2 || layout.len() != planes.len() {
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
        Ok(())
    }
    fn pack_planes(
        &self,
        views: &[wgpu::TextureView],
        dst: &wgpu::Buffer,
        native: bool,
    ) -> crate::Pass {
        use wgpu::{BindingResource::TextureView as View, util::DeviceExt};
        let [w, h] = self.src;
        let paired = views.len() == 2;
        let [cw, ch] = if native {
            [w.div_ceil(2), h.div_ceil(2)]
        } else {
            let tex = views[1].texture();
            [tex.width(), tex.height()]
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("active plane dimensions"),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::cast_slice(&[w, h, cw, ch | (u32::from(paired) << 31)]),
            });
        let pipeline = if native && self.format == Format::P010 {
            2
        } else {
            usize::from(self.format.ten_bit())
        };
        crate::Pass::new(
            &self.device,
            &self.import_yuv[pipeline],
            self.src,
            [
                View(&views[0]),
                View(&views[1]),
                View(views.last().unwrap()),
                dst.as_entire_binding(),
                uniform.as_entire_binding(),
            ],
        )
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
    cache: Option<wgpu::PipelineCache>,
    pipeline: wgpu::ComputePipeline,
    normalized: Option<wgpu::ComputePipeline>,
    uniform: wgpu::Buffer,
    output: wgpu::TextureView,
    cached: Option<(Vec<wgpu::Texture>, crate::Pass)>,
}

impl PlaneDecoder {
    pub(super) fn new(
        device: &wgpu::Device,
        cache: Option<wgpu::PipelineCache>,
        ten: bool,
        uniform: wgpu::Buffer,
        output: wgpu::TextureView,
    ) -> Self {
        Self {
            pipeline: Self::pipeline(device, ten, cache.as_ref()),
            cache,
            normalized: None,
            uniform,
            output,
            cached: None,
        }
    }
    fn pipeline(
        device: &wgpu::Device,
        ten: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::ComputePipeline {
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
            cache,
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
