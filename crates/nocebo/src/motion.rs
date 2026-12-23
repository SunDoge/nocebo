use crate::{Pass, Plan, Renderer};
use wgpu::{BindingResource::TextureView as View, util::DeviceExt};

impl Renderer {
    pub(crate) fn flow(
        &self,
        passes: &mut Vec<Pass>,
        size: [u32; 2],
        first: &wgpu::TextureView,
        second: &wgpu::TextureView,
    ) -> wgpu::Texture {
        let texture = |[width, height]: [u32; 2]| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("motion"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        };
        let mut levels = vec![(size, [first.clone(), second.clone()])];
        while levels.len() < 6 {
            let (dim, pair) = levels.last().unwrap();
            if dim[0].min(dim[1]) <= 32 {
                break;
            }
            let half = dim.map(|x| x.div_ceil(2));
            let next = pair.each_ref().map(|src| {
                let view = texture(half).create_view(&Default::default());
                passes.push(Pass::new(
                    &self.device,
                    &self.pyramid,
                    half,
                    [View(src), View(&view)],
                ));
                view
            });
            levels.push((half, next));
        }
        let mut flow = texture([1, 1]);
        for (i, (dim, [a, b])) in levels.into_iter().rev().enumerate() {
            let blocks = dim.map(|x| x.div_ceil(8));
            let out = texture(blocks);
            let radius = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("search radius"),
                    usage: wgpu::BufferUsages::UNIFORM,
                    contents: &(if i == 0 { 4i32 } else { 1i32 }).to_le_bytes(),
                });
            passes.push(Pass::new(
                &self.device,
                &self.motion,
                blocks,
                [
                    View(&a),
                    View(&b),
                    View(&flow.create_view(&Default::default())),
                    View(&out.create_view(&Default::default())),
                    radius.as_entire_binding(),
                ],
            ));
            flow = out;
        }
        flow
    }
}
impl Plan {
    /// RGBA16Float, one vector pair per 8x8 block. RG is forward and BA backward.
    pub fn flow(&self) -> Option<&wgpu::Texture> {
        self.flow.as_ref()
    }
}
