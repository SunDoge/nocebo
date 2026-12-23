//! Runtime adapter for trusted, externally generated Anime4K layer manifests.
use super::*;
use nocebo::cnn::{Layer, Upscaler};
use nocebo::runtime::{Display as Choice, Scheduler};
use wgpu::{TextureFormat as T, TextureUsages as U};

pub struct Model {
    pub buffer_frames: usize,
    name: String,
    layers: Vec<Layer>,
    kernels: Vec<String>,
}

impl Model {
    pub fn load(name: &str, path: Option<PathBuf>) -> Result<Self> {
        let path = path
            .or_else(|| std::env::var_os("NOCEBO_ANIME4K").map(PathBuf::from))
            .ok_or_else(|| Error::Model {
                reason: "set --model to a trusted generated anime4k.rs".into(),
            })?;
        let text = std::fs::read_to_string(&path).map_err(|e| Error::Model {
            reason: format!("{}: {e}", path.display()),
        })?;
        Self::parse(name, &text).ok_or_else(|| Error::Model {
            reason: format!("invalid {} layer manifest in {}", name, path.display()),
        })
    }

    // Parse only the generated data fields. Never compile or execute Rust
    // from the other project. WGSL itself must come from a trusted source.
    fn parse(name: &str, text: &str) -> Option<Self> {
        let name = name.to_ascii_uppercase();
        let header = format!("const {name}: &[Layer] = &[");
        let mut lines = text.lines().skip_while(|l| *l != header);
        lines.next()?;
        let mut layers = Vec::new();
        let mut kernels = Vec::new();
        loop {
            let line = lines.next()?;
            if line == "];" {
                break;
            }
            let (ids, line) = line
                .strip_prefix("Layer { inputs: &[")?
                .split_once("], output: ")?;
            let (out, src) = line.split_once(", code: \"")?;
            let code = src.strip_suffix("\" },")?.replace("\\n", "\n");
            if code.contains(['\\', '"']) || !code.contains("@workgroup_size(8,8)") {
                return None;
            }
            layers.push(Layer {
                inputs: ids
                    .split(',')
                    .map(|s| s.trim().parse().ok())
                    .collect::<Option<_>>()?,
                output: out.parse().ok()?,
            });
            kernels.push(code);
        }
        if layers.len()
            != match name.as_str() {
                "S" => 5,
                "M" => 9,
                "L" => 10,
                _ => return None,
            }
        {
            return None;
        }
        Some(Self {
            buffer_frames: 3,
            name,
            layers,
            kernels,
        })
    }
}

/// Keep native-resolution playback and CNN resources alive across window resizes.
pub struct Video {
    playback: Playback,
    upscale: Option<Screen>,
}
impl Video {
    pub fn new(
        gpu: &Renderer,
        desc: Description,
        target: PlaybackTarget,
        model: Option<&Model>,
        dovi: Option<&nocebo::dovi::Metadata>,
    ) -> Result<Self> {
        Self::build(gpu, desc, target, model, dovi, false)
    }
    pub fn streaming(
        gpu: &Renderer,
        desc: Description,
        target: PlaybackTarget,
        model: Option<&Model>,
        dovi: Option<&nocebo::dovi::Metadata>,
    ) -> Result<Self> {
        Self::build(gpu, desc, target, model, dovi, true)
    }
    fn build(
        gpu: &Renderer,
        desc: Description,
        mut target: PlaybackTarget,
        model: Option<&Model>,
        dovi: Option<&nocebo::dovi::Metadata>,
        streaming: bool,
    ) -> Result<Self> {
        target.pixel_aspect = desc.aspect;
        let upscale = if let Some(model) = model {
            let screen = Screen::new(gpu, desc, target.format, model, streaming)?;
            target = PlaybackTarget::new(desc.size, T::Rgba8Unorm);
            Some(screen)
        } else {
            None
        };
        let playback = gpu.playback(
            desc.size,
            target,
            desc.settings(),
            Effects {
                dovi,
                ..Default::default()
            },
        )?;
        Ok(Self { playback, upscale })
    }
    // Offline benchmark always runs the full model.
    pub fn submit(&mut self, gpu: &Renderer, p: &Picture) -> Result<()> {
        self.record(gpu, p, 0, true)
    }
    fn record(&mut self, gpu: &Renderer, p: &Picture, slot: usize, enhance: bool) -> Result<()> {
        submit(gpu, &mut self.playback, p)?;
        if let Some(screen) = &self.upscale {
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            let frame = &screen.cnn.frames()[slot];
            self.playback.record_draw(
                &mut encoder,
                frame.input_tensor().storage().texture().unwrap(),
            )?;
            if enhance {
                frame.record(&mut encoder);
            }
            gpu.queue().submit([encoder.finish()]);
        }
        Ok(())
    }
    fn poll(&mut self, gpu: &Renderer) -> Result<()> {
        if self.pending() {
            gpu.device()
                .poll(wgpu::PollType::Poll)
                .map_err(nocebo::Error::from)?;
        }
        Ok(())
    }
    pub fn stats(&self) -> Option<nocebo::runtime::Stats> {
        self.upscale
            .as_ref()?
            .scheduler
            .as_ref()
            .map(Scheduler::stats)
    }
    pub fn pending(&self) -> bool {
        self.upscale
            .as_ref()
            .and_then(|s| s.scheduler.as_ref())
            .is_some_and(Scheduler::pending)
    }
    pub fn prefetch(
        &mut self,
        gpu: &Renderer,
        id: u64,
        p: &Picture,
        budget: Duration,
    ) -> Result<()> {
        self.poll(gpu)?;
        let Some(job) = self
            .upscale
            .as_mut()
            .and_then(|s| s.scheduler.as_mut())
            .and_then(|s| s.prepare(id, budget))
        else {
            return Ok(());
        };
        let start = Instant::now();
        self.record(gpu, p, job.slot(), true)?;
        gpu.queue()
            .on_submitted_work_done(move || job.complete(start.elapsed()));
        Ok(())
    }
    pub fn display(&mut self, gpu: &Renderer, id: u64, p: &Picture) -> Result<()> {
        self.poll(gpu)?;
        let Some(screen) = self.upscale.as_mut() else {
            return self.submit(gpu, p);
        };
        let Some(scheduler) = screen.scheduler.as_mut() else {
            return self.submit(gpu, p);
        };
        let choice = scheduler.display(id);
        if choice == Choice::Reuse {
            return Ok(());
        }
        screen.slot = scheduler.slot();
        screen.choice = choice;
        if screen.choice == Choice::Upload {
            let slot = screen.slot;
            self.record(gpu, p, slot, false)?;
        }
        Ok(())
    }
    // A paused comparison has no deadline. For a late frame queue order
    // already guarantees a valid output. Only a bypass needs new compute.
    pub fn freeze(&mut self, gpu: &Renderer) {
        let Some(screen) = self.upscale.as_mut() else {
            return;
        };
        if screen.choice == Choice::Upload {
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            screen.cnn.frames()[screen.slot].record(&mut encoder);
            gpu.queue().submit([encoder.finish()]);
        }
        screen.choice = Choice::Enhanced;
    }
    pub fn toggle_comparison(&mut self) -> Option<bool> {
        let screen = self.upscale.as_mut()?;
        screen.original = !screen.original;
        Some(screen.original)
    }
    #[cfg(test)]
    pub fn result(&self) -> &wgpu::Texture {
        self.upscale.as_ref().unwrap().cnn.output()
    }
    pub fn draw(&self, gpu: &Renderer, dst: &wgpu::Texture) -> Result<()> {
        if let Some(screen) = &self.upscale {
            screen.draw(gpu, dst);
        } else {
            self.playback.draw(dst)?;
        }
        Ok(())
    }
    pub fn present(&self, gpu: &Renderer, surface: &wgpu::Surface<'_>) -> Result<PresentStatus> {
        if self.upscale.is_none() {
            return Ok(self.playback.present(surface)?);
        }
        use wgpu::CurrentSurfaceTexture::*;
        let (frame, status) = match surface.get_current_texture() {
            Success(f) => (f, PresentStatus::Presented),
            Suboptimal(f) => (f, PresentStatus::Reconfigure),
            Timeout | Occluded => return Ok(PresentStatus::Skipped),
            Outdated => return Ok(PresentStatus::Reconfigure),
            Lost => return Ok(PresentStatus::Lost),
            Validation => return Err(Error::Unsupported),
        };
        self.draw(gpu, &frame.texture)?;
        gpu.queue().present(frame);
        Ok(status)
    }
}

struct Screen {
    scheduler: Option<Scheduler>,
    slot: usize,
    choice: Choice,
    cnn: Upscaler,
    pipeline: wgpu::RenderPipeline,
    groups: Vec<[wgpu::BindGroup; 2]>,
    original: bool,
    aspect: f32,
}
impl Screen {
    fn new(
        gpu: &Renderer,
        desc: Description,
        format: T,
        model: &Model,
        streaming: bool,
    ) -> Result<Self> {
        let device = gpu.device();
        let [width, height] = desc.size;
        let input = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("encoded model input"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: T::Rgba8Unorm,
            usage: U::TEXTURE_BINDING | U::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[T::Rgba8UnormSrgb],
        });
        let cnn = pollster::block_on(Upscaler::for_renderer(
            gpu,
            &input,
            &model.layers,
            &model.kernels,
            streaming.then_some(model.buffer_frames),
        ))?;
        eprintln!(
            "Anime4K {}: {} passes, {} feature maps, {}x{} -> {}x{}",
            model.name,
            model.layers.len(),
            cnn.feature_maps(),
            width,
            height,
            width * 2,
            height * 2
        );
        if let Some(plan) = cnn.temporal() {
            eprintln!(
                "Inference buffer: {} future frames, {} slots",
                plan.lookahead(),
                plan.slots()
            );
        }
        let shader = device.create_shader_module(wgpu::include_wgsl!("show.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CNN display"),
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
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: gpu.pipeline_cache(),
        });
        // Sampling through an sRGB view compensates the surface's sRGB write.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let groups = cnn
            .frames()
            .iter()
            .map(|frame| {
                [
                    frame.output(),
                    frame.input_tensor().storage().texture().unwrap(),
                ]
                .map(|tex| {
                    let view = tex.create_view(&wgpu::TextureViewDescriptor {
                        format: Some(if matches!(format, T::Rgba8UnormSrgb | T::Bgra8UnormSrgb) {
                            T::Rgba8UnormSrgb
                        } else {
                            T::Rgba8Unorm
                        }),
                        usage: Some(U::TEXTURE_BINDING),
                        ..Default::default()
                    });
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&sampler),
                            },
                        ],
                    })
                })
            })
            .collect();
        let aspect = width as f32 / height as f32 * desc.aspect[0] as f32 / desc.aspect[1] as f32;
        Ok(Self {
            scheduler: cnn.temporal().map(Scheduler::new),
            slot: 0,
            choice: if streaming {
                Choice::Upload
            } else {
                Choice::Enhanced
            },
            cnn,
            pipeline,
            groups,
            original: false,
            aspect,
        })
    }
    fn draw(&self, gpu: &Renderer, dst: &wgpu::Texture) {
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        let view = dst.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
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
        let (w, h) = (dst.width() as f32, dst.height() as f32);
        let (vw, vh) = (w.min(h * self.aspect), h.min(w / self.aspect));
        pass.set_viewport((w - vw) * 0.5, (h - vh) * 0.5, vw, vh, 0., 1.);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(
            0,
            &self.groups[self.slot][usize::from(self.original || self.choice != Choice::Enhanced)],
            &[],
        );
        pass.draw(0..3, 0..1);
        drop(pass);
        gpu.queue().submit([encoder.finish()]);
    }
}
