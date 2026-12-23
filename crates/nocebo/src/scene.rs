//! Composite layers with matching primaries and transfer. For linear-light
//! compositing use linear RGBA16Float plans for the input layers.
use crate::{Error, Pass, Renderer};
use wgpu::{
    BindingResource::TextureView as View, TextureFormat as T, TextureUsages as U, util::DeviceExt,
};

pub use nocebo_ir::Fit;
#[derive(Debug, Clone, Copy)]
pub struct Layer<'a> {
    pub texture: &'a wgpu::Texture,
    /// x,y,width,height in canvas pixels. None fills the canvas.
    pub rect: Option<[f32; 4]>,
    pub fit: Fit,
    pub opacity: f32,
    pub z: i32,
    pub start: f64,
    pub end: f64,
}
impl<'a> Layer<'a> {
    pub fn new(texture: &'a wgpu::Texture) -> Self {
        Self {
            texture,
            rect: None,
            fit: Fit::Contain,
            opacity: 1.,
            z: 0,
            start: f64::NEG_INFINITY,
            end: f64::INFINITY,
        }
    }
}
pub struct Compositor {
    canvas: [wgpu::Texture; 2],
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}
impl Renderer {
    pub fn compositor(&self, [width, height]: [u32; 2]) -> Result<Compositor, Error> {
        if [width, height]
            .iter()
            .any(|&x| x == 0 || x > self.device.limits().max_texture_dimension_2d)
        {
            return Err(Error::Size);
        }
        let canvas = std::array::from_fn(|_| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("canvas"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: T::Rgba16Float,
                usage: U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_SRC | U::RENDER_ATTACHMENT,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        });
        Ok(Compositor {
            canvas,
            device: self.device.clone(),
            queue: self.queue.clone(),
            pipeline: self.composite.clone(),
        })
    }
}
impl Compositor {
    /// Draw active layers on transparent black, ordered by z then slice index.
    pub fn render(&mut self, pts: f64, layers: &[Layer]) -> Result<&wgpu::Texture, Error> {
        if !pts.is_finite() {
            return Err(Error::Timestamp);
        }
        let mut active = Vec::new();
        for l in layers {
            if l.start.is_nan() || l.end.is_nan() || l.start >= l.end {
                return Err(Error::Timestamp);
            }
            if pts >= l.start && pts < l.end {
                active.push(l);
            }
        }
        active.sort_by_key(|l| l.z);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let views = self
            .canvas
            .each_ref()
            .map(|t| t.create_view(&Default::default()));
        let size = [self.canvas[0].width(), self.canvas[0].height()];
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &views[0],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        }));
        let mut current = 0;
        for l in active {
            let t = l.texture;
            let rect = l.rect.unwrap_or([0., 0., size[0] as f32, size[1] as f32]);
            if !matches!(
                t.format(),
                T::Rgba16Float | T::Rgba8Unorm | T::Bgra8Unorm | T::Rgb10a2Unorm
            ) || t.dimension() != wgpu::TextureDimension::D2
                || t.sample_count() != 1
                || t.depth_or_array_layers() != 1
                || !t.usage().contains(U::TEXTURE_BINDING)
                || self.canvas.contains(t)
                || !(0.0..=1.0).contains(&l.opacity)
                || !rect.iter().all(|v| v.is_finite())
                || rect[2] <= 0.
                || rect[3] <= 0.
            {
                return Err(Error::Layout);
            }
            let params = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer"),
                    usage: wgpu::BufferUsages::UNIFORM,
                    contents: bytemuck::cast_slice(&[
                        rect,
                        [l.fit as u32 as f32, l.opacity, 0., 0.],
                    ]),
                });
            Pass::new(
                &self.device,
                &self.pipeline,
                size,
                [
                    params.as_entire_binding(),
                    View(&views[current]),
                    View(&t.create_view(&Default::default())),
                    View(&views[1 - current]),
                ],
            )
            .record(&mut encoder);
            current = 1 - current;
        }
        self.queue.submit([encoder.finish()]);
        Ok(&self.canvas[current])
    }
}
