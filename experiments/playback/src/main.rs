//! Synthetic NV12 playback at 24 fps. The host owns the event loop.
use nocebo::{
    Effects, Format, Playback, PlaybackTarget, PresentStatus, Renderer, Settings, color::Transfer,
    wgpu,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

const SRC: [u32; 2] = [320, 180];
const PERIOD: Duration = Duration::from_nanos(1_000_000_000 / 24);

struct Demo {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    playback: Playback,
    frame: Vec<u8>,
    count: u32,
    next: Instant,
}
impl Demo {
    fn start(event_loop: &ActiveEventLoop) -> Self {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("nocebo · NV12")
                        .with_inner_size(PhysicalSize::new(640, 480)),
                )
                .unwrap(),
        );
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let renderer = Renderer::from_device(device, queue);
        let size = window.inner_size();
        let config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .unwrap();
        let playback = Self::configure(&renderer, &surface, &config);
        println!("{} {:?}", adapter.get_info().name, config.format);
        Self {
            window,
            surface,
            config,
            renderer,
            playback,
            frame: vec![128; Format::Nv12.byte_len(SRC).unwrap()],
            count: 0,
            next: Instant::now(),
        }
    }
    fn configure(
        gpu: &Renderer,
        surface: &wgpu::Surface<'_>,
        cfg: &wgpu::SurfaceConfiguration,
    ) -> Playback {
        surface.configure(gpu.device(), cfg);
        let target = PlaybackTarget::new([cfg.width, cfg.height], cfg.format);
        let mut settings = Settings {
            format: Format::Nv12,
            ..Default::default()
        };
        settings.source.transfer = Transfer::Bt1886;
        gpu.playback(
            SRC,
            target,
            settings,
            Effects {
                overlay_size: Some([96, 4]),
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn draw(&mut self, event_loop: &ActiveEventLoop) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        if (size.width, size.height) != (self.config.width, self.config.height) {
            self.config.width = size.width;
            self.config.height = size.height;
            self.playback = Self::configure(&self.renderer, &self.surface, &self.config);
        }
        // A moving luminance ramp and a window-space progress indicator.
        for row in self.frame[..320 * 180].as_chunks_mut::<320>().0 {
            for (x, v) in row.iter_mut().enumerate() {
                *v = (16 + (x + 4 * self.count as usize) % 220) as u8;
            }
        }
        self.playback.video().submit(&self.frame).unwrap();
        let width = self.count + 1;
        self.playback
            .set_overlay(
                [8, 8],
                [width, 4],
                &[255, 116, 24, 255].repeat(width as usize * 4),
            )
            .unwrap();
        self.window.pre_present_notify();
        match self.playback.present(&self.surface).unwrap() {
            PresentStatus::Presented => self.count += 1,
            PresentStatus::Skipped => {}
            PresentStatus::Reconfigure => {
                self.surface.configure(self.renderer.device(), &self.config)
            }
            PresentStatus::Lost => panic!("surface lost during smoke test"),
        }
        if self.count == 96 {
            println!("Presented {} frames", self.count);
            event_loop.exit();
        }
        self.next = (self.next + PERIOD).max(Instant::now());
    }
}
#[derive(Default)]
struct App(Option<Demo>);
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.0.get_or_insert_with(|| Demo::start(event_loop));
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.0.as_mut().unwrap().draw(event_loop),
            _ => {}
        }
    }
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(demo) = &self.0 {
            if Instant::now() >= demo.next {
                demo.window.request_redraw();
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(demo.next));
            }
        }
    }
}
fn main() {
    EventLoop::new()
        .unwrap()
        .run_app(&mut App::default())
        .unwrap();
}
