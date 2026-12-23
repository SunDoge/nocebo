//! Desktop file player. All FFmpeg and windowing dependencies are example-local.
mod anime;
mod audio;
mod bench;
mod decode;
use audio::{Clock, Output};
use decode::{Description, Media, Picture};
use ffmpeg_next as ff;
use nocebo_ffmpeg::{Hardware, interop};

use nocebo::{Effects, Playback, PlaybackTarget, PresentStatus, Renderer, wgpu};
use snafu::Snafu;
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};
use usage_rs::Cli;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

/// Play a local video through FFmpeg and nocebo. Space pauses, A compares Anime4K, Esc closes.
#[derive(Cli)]
#[usage(bin = "nocebo-ffmpeg", version, arg_required_else_help)]
struct Args {
    file: PathBuf,
    /// Disable audio decoding and output.
    #[usage(long)]
    mute: bool,
    /// Decode and render every frame offscreen without audio or pacing.
    #[usage(long)]
    benchmark: bool,
    /// Measure at twice the input width and height (benchmark only).
    #[usage(long)]
    double: bool,
    /// Limit benchmark to the first N video frames.
    #[usage(long)]
    frames: Option<usize>,
    /// Experimental Anime4K CNN x2 preset.
    #[usage(long, choices("s", "m", "l"))]
    anime4k: Option<String>,
    /// Trusted external anime4k.rs data file (or set NOCEBO_ANIME4K).
    #[usage(long)]
    model: Option<PathBuf>,
    /// Future Anime4K frames to buffer before starting playback (1-7, default 3).
    #[usage(long)]
    buffer_frames: Option<usize>,
    /// Require hardware decoding. vulkan and dmabuf use shared GPU images.
    #[usage(long, choices("cuda", "vaapi", "vulkan", "dmabuf"))]
    hwaccel: Option<String>,
}
#[derive(Debug, Snafu)]
enum Error {
    #[snafu(display("Anime4K: {reason}"))]
    Model { reason: String },
    #[snafu(display("--double and --frames N require --benchmark and N must be positive"))]
    BenchmarkOptions,
    #[snafu(transparent)]
    Ffmpeg { source: ff::Error },
    #[snafu(transparent)]
    AdapterFrame { source: nocebo_ffmpeg::Error },
    #[snafu(transparent)]
    Render { source: nocebo::Error },
    #[snafu(transparent)]
    Window { source: winit::error::OsError },
    #[snafu(transparent)]
    Event {
        source: winit::error::EventLoopError,
    },
    #[snafu(transparent)]
    Surface { source: wgpu::CreateSurfaceError },
    #[snafu(transparent)]
    Adapter { source: wgpu::RequestAdapterError },
    #[snafu(transparent)]
    Device { source: wgpu::RequestDeviceError },
    #[snafu(display("unsupported window surface"))]
    Unsupported,
    #[snafu(display("GPU interop: {reason}"))]
    Interop { reason: String },
    #[snafu(display("decoder channel closed"))]
    Closed,
    #[snafu(display("no video frames decoded"))]
    Empty,
    #[snafu(display("expected a readable local file: {}",path.display()))]
    File { path: PathBuf },
}
type Result<T> = std::result::Result<T, Error>;

fn submit(gpu: &Renderer, player: &mut Playback, picture: &Picture) -> Result<()> {
    if let Some(m) = picture.dovi.as_deref() {
        player.video().set_dovi(m, None)?;
    }
    match &picture.pixels {
        decode::Pixels::Host(data) => {
            player.video().submit(data)?;
        }
        decode::Pixels::Gpu(frame) => {
            // SAFETY: the worker uses this renderer’s decoder device. The
            // event loop exclusively submits to this queue and keeps the Arc alive.
            unsafe { interop::submit(gpu, player.video(), frame)? };
        }
    }
    Ok(())
}

fn request(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    hw: Option<Hardware>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    if let Some(mode) = hw.filter(|h| h.direct()) {
        let mut failures = Vec::new();
        for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN)) {
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                continue;
            }
            if surface.is_some_and(|s| !adapter.is_surface_supported(s)) {
                failures.push(format!("{} cannot present to this window", info.name));
                continue;
            }
            match interop::open(&adapter, mode) {
                Ok((d, q)) => return Ok((adapter, d, q)),
                Err(e) => failures.push(format!("{} ({e})", info.name)),
            }
        }
        if failures.is_empty() {
            failures.push("no hardware Vulkan adapters found".into());
        }
        return Err(Error::Interop {
            reason: failures.join(", "),
        });
    }
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: surface,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
        ..Default::default()
    }))?;
    Ok((adapter, device, queue))
}
struct Display {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Renderer,
    model: Option<Arc<anime::Model>>,
    plan: Option<(Description, anime::Video)>,
}
impl Display {
    fn new(
        event_loop: &ActiveEventLoop,
        title: &str,
        hw: Option<Hardware>,
        model: Option<Arc<anime::Model>>,
    ) -> Result<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title(title)
                    .with_inner_size(PhysicalSize::new(960, 540)),
            )?,
        );
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = request(&instance, Some(&surface), hw)?;
        let size = window.inner_size();
        let config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or(Error::Unsupported)?;
        surface.configure(&device, &config);
        eprintln!("GPU {} / {:?}", adapter.get_info().name, config.format);
        Ok(Self {
            window,
            surface,
            config,
            gpu: Renderer::from_device(device, queue),
            model,
            plan: None,
        })
    }
    fn configure(&mut self) {
        let size = self.window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(self.gpu.device(), &self.config);
            if self.model.is_none() {
                self.plan = None;
            }
        }
    }
    fn prepare(&mut self, picture: &Picture) -> Result<bool> {
        let desc = picture.desc;
        let rebuild = self.plan.as_ref().is_none_or(|(d, _)| *d != desc);
        if rebuild {
            let target =
                PlaybackTarget::new([self.config.width, self.config.height], self.config.format);
            let plan = anime::Video::streaming(
                &self.gpu,
                desc,
                target,
                self.model.as_deref(),
                picture.dovi.as_deref(),
            )?;
            eprintln!(
                "Video {}x{} {:?} {:?}",
                desc.size[0],
                desc.size[1],
                desc.format,
                desc.settings().source.transfer
            );
            self.plan = Some((desc, plan));
        }
        Ok(rebuild)
    }
    fn draw(&mut self, picture: &Picture, changed: bool, id: u64, paused: bool) -> Result<bool> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        let rebuild = self.prepare(picture)?;
        let (_, player) = self.plan.as_mut().unwrap();
        if changed || rebuild {
            player.display(&self.gpu, id, picture)?;
        }
        if paused {
            player.freeze(&self.gpu);
        }
        self.window.pre_present_notify();
        match player.present(&self.gpu, &self.surface)? {
            PresentStatus::Presented => return Ok(true),
            PresentStatus::Skipped => {}
            PresentStatus::Reconfigure => self.configure(),
            PresentStatus::Lost => return Err(Error::Unsupported),
        }
        Ok(false)
    }
}

struct Player {
    model: Option<Arc<anime::Model>>,
    hardware: Option<Hardware>,
    start: Option<mpsc::Sender<wgpu::Device>>,
    title: String,
    display: Option<Display>,
    audio: Option<Output>,
    rx: mpsc::Receiver<Result<Media>>,
    queue: VecDeque<Picture>,
    current: Option<Picture>,
    clock: Option<Clock>,
    audio_start: Option<f64>,
    audio_end: Option<f64>,
    eof: bool,
    dirty: bool,
    redraw: bool,
    retry: Option<Instant>,
    error: Option<Error>,
    decoded: usize,
    shown: usize,
    audio_samples: usize,
}
impl Player {
    // Fill in decode order. While priming, neither audio nor video advances.
    // Never pre-submit frames from a different stream configuration.
    fn buffer_video(&mut self, clock: Option<Clock>) -> Result<bool> {
        let Some(model) = self.model.as_ref() else {
            return Ok(false);
        };
        let Some(display) = self.display.as_mut() else {
            return Ok(false);
        };
        let Some(first) = self.queue.front() else {
            return Ok(false);
        };
        if clock.is_none() {
            display.prepare(first)?;
        }
        let Some((desc, video)) = display.plan.as_mut() else {
            return Ok(false);
        };
        let count = model.buffer_frames + usize::from(clock.is_none());
        let first_id = (self.decoded - self.queue.len()) as u64 + 1;
        for (i, p) in self.queue.iter().take(count).enumerate() {
            if *desc != p.desc {
                break;
            }
            let budget = clock.map_or(Duration::MAX, |c| {
                Duration::try_from_secs_f64((p.pts - c.position(Instant::now())).max(0.))
                    .unwrap_or_default()
            });
            video.prefetch(&display.gpu, first_id + i as u64, p, budget)?;
            if video.pending() {
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn sync_audio(&self) {
        if let Some(audio) = &self.audio {
            audio.state.lock().unwrap().clock = self.clock;
        }
    }
    fn start_clock(&mut self, pts: f64) {
        self.clock = Some(Clock {
            anchor: Instant::now(),
            pts,
            paused: false,
        });
        self.sync_audio();
    }
    fn fill(&mut self) -> Result<()> {
        let now = self.clock.map(|c| c.position(Instant::now()));
        while !self.eof && self.queue.len() < 8 {
            if let Some(end) = self.audio_end
                && end - now.or(self.audio_start).unwrap_or(end) > 1.0
            {
                break;
            }
            let msg = match self.rx.try_recv() {
                Ok(r) => r?,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err(Error::Closed),
            };
            match msg {
                Media::Picture(p) => {
                    self.decoded += 1;
                    self.queue.push_back(p);
                }
                Media::Sound(block) => {
                    if let Some(audio) = &self.audio {
                        self.audio_start.get_or_insert(block.pts);
                        self.audio_end =
                            Some(block.pts + block.samples.len() as f64 / f64::from(audio.rate));
                        self.audio_samples += block.samples.len();
                        let mut mixer = audio.state.lock().unwrap();
                        // A disconnected output may stop invoking the callback.
                        if let Some(pos) = now {
                            while mixer.blocks.front().is_some_and(|b| {
                                b.pts + b.samples.len() as f64 / f64::from(audio.rate) <= pos
                            }) {
                                mixer.blocks.pop_front();
                            }
                        }
                        mixer.blocks.push_back(block);
                    }
                }
                Media::End => self.eof = true,
            }
        }
        if self.eof && self.decoded == 0 {
            return Err(Error::Empty);
        }
        if self.clock.is_none() && self.current.is_none() {
            let first = self.queue.front().map(|p| p.pts);
            let ready = self.eof
                || self.queue.len() >= self.model.as_ref().map_or(3, |m| m.buffer_frames + 1)
                || self
                    .audio_end
                    .zip(self.audio_start)
                    .is_some_and(|(b, a)| b - a > 1.);
            if ready && let Some(pts) = first.into_iter().chain(self.audio_start).reduce(f64::min) {
                if self.buffer_video(None)? {
                    return Ok(());
                }
                // If video leads, prime the swapchain and first GPU submission
                // before advancing either track. Preserve any audio lead-in.
                if first == Some(pts) {
                    self.current = self.queue.pop_front();
                    self.dirty = true;
                } else {
                    self.start_clock(pts);
                }
            }
        }
        Ok(())
    }
    fn tick(&mut self, events: &ActiveEventLoop) -> Result<()> {
        self.fill()?;
        let Some(display) = &self.display else {
            return Ok(());
        };
        let Some(clock) = self.clock else {
            if self.current.is_some() && self.retry.is_none_or(|t| t <= Instant::now()) {
                display.window.request_redraw();
            }
            events.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(if self.model.is_some() { 2 } else { 5 }),
            ));
            return Ok(());
        };
        let pos = clock.position(Instant::now());
        // For late or variable-rate video present only the latest due frame.
        while self.queue.front().is_some_and(|p| p.pts <= pos) {
            self.current = self.queue.pop_front();
            self.dirty = true;
        }
        if self.eof
            && self.queue.is_empty()
            && !self.dirty
            && self
                .current
                .as_ref()
                .is_some_and(|p| pos >= p.pts + p.duration)
            && self.audio_end.is_none_or(|end| pos >= end)
        {
            events.exit();
            return Ok(());
        }
        let size = display.window.inner_size();
        let visible = size.width > 0 && size.height > 0;
        if visible
            && (self.dirty || self.redraw)
            && self.current.is_some()
            && self.retry.is_none_or(|deadline| Instant::now() >= deadline)
        {
            self.retry = None;
            display.window.request_redraw();
        }
        if clock.paused {
            events.set_control_flow(
                self.retry
                    .filter(|_| visible)
                    .map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
            );
        } else {
            let pending =
                visible && !self.dirty && !self.redraw && self.buffer_video(Some(clock))?;
            let now = clock.position(Instant::now());
            let delay = self.queue.front().map_or(0.005, |p| {
                (p.pts - now).clamp(0.001, if pending { 0.002 } else { 0.04 })
            });
            events.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_secs_f64(delay),
            ));
        }
        Ok(())
    }
    fn check(&mut self, events: &ActiveEventLoop, status: Result<()>) {
        if let Err(e) = status {
            self.error = Some(e);
            events.exit();
        }
    }
}
impl ApplicationHandler for Player {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_none() {
            match Display::new(events, &self.title, self.hardware, self.model.clone()) {
                Ok(d) => {
                    if let Some(start) = self.start.take() {
                        let _ = start.send(d.gpu.device().clone());
                    }
                    self.display = Some(d);
                }
                Err(e) => self.check(events, Err(e)),
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(d) = self.display.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => events.exit(),
                    Key::Character(ref key) if key.eq_ignore_ascii_case("a") => {
                        if let Some(original) = d
                            .plan
                            .as_mut()
                            .and_then(|(_, video)| video.toggle_comparison())
                        {
                            let mode = if original { "Original" } else { "Anime4K" };
                            let pause = if self.clock.is_some_and(|c| c.paused) {
                                " · paused"
                            } else {
                                ""
                            };
                            d.window
                                .set_title(&format!("{} · {mode}{pause}", self.title));
                            self.redraw = true;
                        }
                    }
                    Key::Named(NamedKey::Space) => {
                        if let Some(clock) = &mut self.clock {
                            clock.toggle();
                            self.redraw = true;
                            d.window.set_title(&if clock.paused {
                                format!("{} · paused", self.title)
                            } else {
                                self.title.clone()
                            });
                            self.sync_audio();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(_) => {
                d.configure();
                self.redraw = true;
            }
            WindowEvent::RedrawRequested => {
                if let Some(p) = &self.current {
                    let id = (self.decoded - self.queue.len()) as u64;
                    match d.draw(p, self.dirty, id, self.clock.is_some_and(|c| c.paused)) {
                        Ok(true) => {
                            if self.clock.is_none() {
                                self.start_clock(p.pts);
                            }
                            self.shown += usize::from(self.dirty);
                            self.dirty = false;
                            self.redraw = false;
                            self.retry = None;
                        }
                        Ok(false) => {
                            self.redraw = true;
                            self.retry = Some(Instant::now() + Duration::from_millis(32));
                        }
                        Err(e) => self.check(events, Err(e)),
                    }
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if !events.exiting() {
            let result = self.tick(events);
            self.check(events, result);
        }
    }
}

#[snafu::report]
fn main() -> Result<()> {
    let args = Args::parse();
    if !args.file.is_file() || args.file.to_str().is_none() {
        return Err(Error::File { path: args.file });
    }
    ff::init()?;
    let file = ff::format::input(&args.file)?;
    if file.streams().best(ff::media::Type::Video).is_none() {
        return Err(ff::Error::StreamNotFound.into());
    }
    let hardware = args.hwaccel.as_deref().map(|v| match v {
        "cuda" => Hardware::Cuda,
        "vulkan" => Hardware::Vulkan,
        "dmabuf" => Hardware::DmaBuf,
        "vaapi" => Hardware::Vaapi,
        _ => unreachable!("validated by usage"),
    });
    if args.frames == Some(0) || (!args.benchmark && (args.double || args.frames.is_some())) {
        return Err(Error::BenchmarkOptions);
    }
    if args.model.is_some() && args.anime4k.is_none() {
        return Err(Error::Model {
            reason: "--model requires --anime4k s, m or l".into(),
        });
    }
    let mut model = args
        .anime4k
        .as_deref()
        .map(|name| anime::Model::load(name, args.model))
        .transpose()?;
    if let Some(depth) = args.buffer_frames {
        let Some(m) = model
            .as_mut()
            .filter(|_| !args.benchmark && (1..=7).contains(&depth))
        else {
            return Err(Error::Model {
                reason:
                    "--buffer-frames requires windowed --anime4k playback and a value from 1 to 7"
                        .into(),
            });
        };
        m.buffer_frames = depth;
    }
    if args.benchmark {
        return bench::run(file, hardware, model.as_ref(), args.double, args.frames);
    }
    let audio = if !args.mute && file.streams().best(ff::media::Type::Audio).is_some() {
        Output::open()
            .map_err(|e| eprintln!("Audio unavailable, playing muted: {e}"))
            .ok()
    } else {
        None
    };
    let rate = audio.as_ref().map(|a| a.rate);
    let (tx, rx) = mpsc::sync_channel(6);
    let (start, wait) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let Ok(device) = wait.recv() else { return };
        if let Err(e) = decode::run(file, rate, hardware, Some(&device), &tx) {
            let _ = tx.send(Err(e));
        }
    });
    let mut player = Player {
        model: model.map(Arc::new),
        hardware,
        start: Some(start),
        title: format!("nocebo · {}", args.file.display()),
        display: None,
        audio,
        rx,
        queue: VecDeque::new(),
        current: None,
        clock: None,
        audio_start: None,
        audio_end: None,
        eof: false,
        dirty: false,
        redraw: false,
        retry: None,
        error: None,
        decoded: 0,
        shown: 0,
        audio_samples: 0,
    };
    let mut events = EventLoop::builder();
    // On hybrid desktops a discrete Vulkan Video device may support X11
    // presentation via XWayland but lack a native Wayland presentation path.
    #[cfg(target_os = "linux")]
    if matches!(hardware, Some(Hardware::Vulkan))
        && std::env::var_os("WAYLAND_DISPLAY").is_some()
        && std::env::var_os("DISPLAY").is_some_and(|s| !s.is_empty())
    {
        use winit::platform::x11::EventLoopBuilderExtX11;
        events.with_x11();
        eprintln!("Using X11/XWayland for Vulkan Video presentation");
    }
    events.build()?.run_app(&mut player)?;
    eprintln!(
        "Decoded {}, presented {}, audio sample frames {}",
        player.decoded, player.shown, player.audio_samples
    );
    if let Some(stats) = player
        .display
        .as_ref()
        .and_then(|d| d.plan.as_ref()?.1.stats())
    {
        eprintln!("Inference {stats:?}");
    }
    let error = player.error.take();
    drop(player);
    worker.join().map_err(|_| Error::Closed)?;
    if let Some(e) = error {
        return Err(e);
    }
    Ok(())
}
