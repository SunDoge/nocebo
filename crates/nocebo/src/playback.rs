//! Cache the linear frame across refreshes and draw straight to the attachment.
use crate::{
    Effects, Error, Plan, Renderer, Rotation, Settings,
    color::{Primaries, Transfer},
    scene::Fit,
};
use nocebo_ir::{PlaybackSchedule, Viewport};
use wgpu::{TextureFormat as T, util::DeviceExt};

#[derive(Clone, Copy, Debug)]
pub struct PlaybackTarget {
    pub size: [u32; 2],
    pub format: T,
    pub fit: Fit,
    /// Horizontal:vertical sample aspect ratio before rotation.
    pub pixel_aspect: [u32; 2],
    /// Luminance of sRGB white in the screen-space subtitle layer.
    pub subtitle_nits: f32,
}

impl PlaybackTarget {
    pub fn new(size: [u32; 2], format: T) -> Self {
        Self {
            size,
            format,
            fit: Fit::Contain,
            pixel_aspect: [1, 1],
            subtitle_nits: 203.,
        }
    }
    pub(super) fn viewport(self, settings: Settings, effects: Effects) -> Viewport {
        let mut pixel_aspect = self.pixel_aspect;
        if matches!(effects.geometry.rotation, Rotation::Cw90 | Rotation::Cw270) {
            pixel_aspect.swap(0, 1);
        }
        Viewport {
            size: self.size,
            pixel_aspect,
            fit: self.fit,
            overlay: effects.overlay_size.is_some(),
            dither: settings.dither.is_some(),
        }
    }
}

pub(super) struct Screen {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    target: PlaybackTarget,
    offset: [i32; 2],
}
impl Screen {
    pub(super) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        target: PlaybackTarget,
        layout: PlaybackSchedule,
        settings: Settings,
        resources: [wgpu::BindingResource<'_>; 6],
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("playback"),
            source: wgpu::ShaderSource::Wgsl(nocebo_shaders::PLAYBACK.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("playback"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(target.format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache,
        });
        let [x, y] = layout.offset;
        let flags = u32::from(layout.overlay) | (u32::from(layout.dither) << 1);
        let mut words = [0u32; 16];
        words[..4].copy_from_slice(&[
            x as u32,
            y as u32,
            u32::from(matches!(
                target.format,
                T::Rgba8UnormSrgb | T::Bgra8UnormSrgb
            )),
            flags,
        ]);
        let scale = (target.subtitle_nits / settings.target.peak).min(1.);
        for (slot, row) in words[4..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(Primaries::Bt709.conversion_to(settings.target.primaries))
        {
            slot[..3].copy_from_slice(&row.map(|x| (x * scale).to_bits()));
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("screen"),
            usage: wgpu::BufferUsages::UNIFORM,
            contents: bytemuck::cast_slice(&words),
        });
        let [cfg, view, lut, peak, overlay, noise] = resources;
        let mut binding = 0..;
        let entries = [
            cfg,
            view,
            params.as_entire_binding(),
            lut,
            peak,
            overlay,
            noise,
        ]
        .map(|resource| wgpu::BindGroupEntry {
            binding: binding.next().unwrap(),
            resource,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("screen"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            pipeline,
            group,
            target,
            offset: layout.offset,
        }
    }
    fn check(&self, dst: &wgpu::Texture) -> Result<(), Error> {
        if dst.format() != self.target.format
            || [dst.width(), dst.height()] != self.target.size
            || dst.dimension() != wgpu::TextureDimension::D2
            || dst.sample_count() != 1
            || dst.depth_or_array_layers() != 1
            || !dst.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(Error::Layout);
        }
        Ok(())
    }
    fn record(&self, encoder: &mut wgpu::CommandEncoder, dst: &wgpu::Texture) {
        let view = dst.create_view(&wgpu::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("playback"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum PresentStatus {
    Presented,
    /// Timeout or occlusion. Keep the cached frame and retry on a later refresh.
    Skipped,
    /// Configure the surface again. A suboptimal frame may have been presented.
    Reconfigure,
    /// Recreate the surface before the next presentation attempt.
    Lost,
}

pub struct Playback {
    video: Plan,
    screen: Screen,
}
impl Renderer {
    /// Build a player for a configured surface or offscreen render attachment.
    /// The attachment format determines precision. The cached frame is RGBA16F.
    pub fn playback(
        &self,
        src: [u32; 2],
        target: PlaybackTarget,
        settings: Settings,
        effects: Effects<'_>,
    ) -> Result<Playback, Error> {
        if !matches!(
            target.format,
            T::Rgba8Unorm
                | T::Bgra8Unorm
                | T::Rgba8UnormSrgb
                | T::Bgra8UnormSrgb
                | T::Rgb10a2Unorm
                | T::Rgba16Float
        ) || target.pixel_aspect.contains(&0)
        {
            return Err(Error::Layout);
        }
        if !(1.0..=10000.).contains(&target.subtitle_nits)
            || (matches!(target.format, T::Rgba8UnormSrgb | T::Bgra8UnormSrgb)
                && settings.target.transfer != Transfer::Srgb)
        {
            return Err(Error::Color);
        }
        let (video, screen) =
            self.build_target(src, target.size, settings, effects, None, Some(target))?;
        Ok(Playback {
            video,
            screen: screen.ok_or(Error::Layout)?,
        })
    }
}
impl Playback {
    /// Render the cached frame, bars and overlay into tightly packed RGBA8.
    /// Supports 8-bit RGBA/BGRA attachments, including their sRGB variants.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn snapshot_rgba8(&mut self) -> Result<Vec<u8>, Error> {
        let target = self.screen.target;
        let bgra = match target.format {
            T::Bgra8Unorm | T::Bgra8UnormSrgb => true,
            T::Rgba8Unorm | T::Rgba8UnormSrgb => false,
            _ => return Err(Error::Layout),
        };
        let [width, height] = target.size;
        let device = &self.video.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("playback snapshot"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target.format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        self.record_draw(&mut encoder, &texture)?;
        let mut pixels = self
            .video
            .readback(&texture, encoder, crate::owned_pixels)?;
        if bgra {
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
        Ok(pixels)
    }

    /// The input stage accepts all Plan submission methods, including decoded
    /// GPU planes and timeline samples. Its output is premultiplied linear nits.
    pub fn video(&mut self) -> &mut Plan {
        &mut self.video
    }
    pub fn video_rect(&self) -> ([i32; 2], [u32; 2]) {
        (
            self.screen.offset,
            [self.video.output.width(), self.video.output.height()],
        )
    }
    /// Set a straight-alpha sRGB bitmap in window pixels, including the bars.
    pub fn set_overlay(
        &mut self,
        origin: [u32; 2],
        size: [u32; 2],
        rgba: &[u8],
    ) -> Result<(), Error> {
        self.video.set_overlay(origin, size, rgba)
    }
    /// Upload, process and display in a single queue submission.
    pub fn submit_to(&mut self, frame: &[u8], dst: &wgpu::Texture) -> Result<(), Error> {
        self.screen.check(dst)?;
        let mut encoder = self.video.record(frame)?;
        self.screen.record(&mut encoder, dst);
        self.video.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Record the display transform so downstream GPU effects can share the submission.
    pub fn record_draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::Texture,
    ) -> Result<(), Error> {
        self.screen.check(dst)?;
        self.screen.record(encoder, dst);
        Ok(())
    }
    /// Redraw the cached video with current metadata and OSD, without decoding again.
    pub fn draw(&self, dst: &wgpu::Texture) -> Result<(), Error> {
        let mut encoder = self
            .video
            .device
            .create_command_encoder(&Default::default());
        self.record_draw(&mut encoder, dst)?;
        self.video.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Draw to a configured surface. The caller owns window and surface recovery.
    pub fn present(&self, surface: &wgpu::Surface<'_>) -> Result<PresentStatus, Error> {
        use wgpu::CurrentSurfaceTexture::*;
        let (frame, status) = match surface.get_current_texture() {
            Success(f) => (f, PresentStatus::Presented),
            Suboptimal(f) => (f, PresentStatus::Reconfigure),
            Timeout | Occluded => return Ok(PresentStatus::Skipped),
            Outdated => return Ok(PresentStatus::Reconfigure),
            Lost => return Ok(PresentStatus::Lost),
            Validation => {
                return Err(Error::Surface {
                    reason: "validation failed".into(),
                });
            }
        };
        if [frame.texture.width(), frame.texture.height()] != self.screen.target.size
            || frame.texture.format() != self.screen.target.format
        {
            return Ok(PresentStatus::Reconfigure);
        }
        self.draw(&frame.texture)?;
        self.video.queue.present(frame);
        Ok(status)
    }

    /// Decode and present GPU-owned YUV planes in one submission. Plane layout
    /// and synchronization requirements match Plan::submit_yuv_textures.
    pub fn submit_yuv_to(
        &mut self,
        planes: &[&wgpu::Texture],
        dst: &wgpu::Texture,
    ) -> Result<(), Error> {
        self.screen.check(dst)?;
        let mut encoder = self.video.record_yuv(planes)?;
        self.screen.record(&mut encoder, dst);
        self.video.queue.submit([encoder.finish()]);
        Ok(())
    }
}
