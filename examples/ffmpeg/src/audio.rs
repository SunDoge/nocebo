use cpal::{
    FromSample, SampleFormat, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Instant,
};

pub struct Block {
    pub pts: f64,
    pub samples: Vec<(f32, f32)>,
}

#[derive(Clone, Copy)]
pub struct Clock {
    pub anchor: Instant,
    pub pts: f64,
    pub paused: bool,
}
impl Clock {
    pub fn position(self, at: Instant) -> f64 {
        if self.paused {
            return self.pts;
        }
        self.pts + at.saturating_duration_since(self.anchor).as_secs_f64()
            - self.anchor.saturating_duration_since(at).as_secs_f64()
    }
    pub fn toggle(&mut self) {
        let now = Instant::now();
        self.pts = self.position(now);
        self.anchor = now;
        self.paused = !self.paused;
    }
}

#[derive(Default)]
pub struct Mixer {
    pub clock: Option<Clock>,
    pub blocks: VecDeque<Block>,
}
impl Mixer {
    // Timestamp each callback using the estimated time at the speaker.
    // Gaps are silence; late samples are skipped instead of accumulating drift.
    fn fill<T: SizedSample + FromSample<f32>>(
        &mut self,
        out: &mut [T],
        at: Instant,
        config: &cpal::StreamConfig,
    ) {
        let Some(clock) = self.clock.filter(|c| !c.paused) else {
            return;
        };
        let start = clock.position(at);
        let rate = f64::from(config.sample_rate);
        for (i, frame) in out.chunks_exact_mut(config.channels as usize).enumerate() {
            loop {
                let Some(block) = self.blocks.front() else {
                    return;
                };
                let offset = ((start - block.pts) * rate).round() as i64 + i as i64;
                if offset < 0 {
                    break;
                }
                let Some(&(l, r)) = block.samples.get(offset as usize) else {
                    self.blocks.pop_front();
                    continue;
                };
                if frame.len() == 1 {
                    frame[0] = T::from_sample((l + r) * 0.5);
                } else {
                    frame[0] = T::from_sample(l);
                    frame[1] = T::from_sample(r);
                }
                break;
            }
        }
    }
}

pub struct Output {
    pub state: Arc<Mutex<Mixer>>,
    pub rate: u32,
    _stream: cpal::Stream,
}
impl Output {
    pub fn open() -> Result<Self, Box<dyn std::error::Error>> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("no audio device")?;
        let selected = device.default_output_config()?;
        let config = selected.config();
        let state = Arc::new(Mutex::new(Mixer::default()));
        let stream = match selected.sample_format() {
            SampleFormat::F32 => stream::<f32>(&device, &config, state.clone())?,
            SampleFormat::I16 => stream::<i16>(&device, &config, state.clone())?,
            SampleFormat::U16 => stream::<u16>(&device, &config, state.clone())?,
            SampleFormat::I32 => stream::<i32>(&device, &config, state.clone())?,
            _ => return Err("unsupported output sample format".into()),
        };
        stream.play()?;
        Ok(Self {
            state,
            rate: config.sample_rate,
            _stream: stream,
        })
    }
}
fn stream<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    state: Arc<Mutex<Mixer>>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let params = config.clone();
    device.build_output_stream(
        config,
        move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
            out.fill(T::EQUILIBRIUM);
            if let Ok(mut data) = state.try_lock() {
                let t = info.timestamp();
                let latency = t.playback.duration_since(&t.callback).unwrap_or_default();
                data.fill(out, Instant::now() + latency, &params);
            }
        },
        |e| eprintln!("audio stream: {e}"),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_observes_pause_gaps_and_late_samples() {
        let at = Instant::now();
        let config = cpal::StreamConfig {
            channels: 2,
            sample_rate: 48000,
            buffer_size: cpal::BufferSize::Default,
        };
        let mut mixer = Mixer {
            clock: Some(Clock {
                anchor: at,
                pts: 0.,
                paused: true,
            }),
            blocks: VecDeque::from([
                Block {
                    pts: -1.,
                    samples: vec![(1., 1.)],
                },
                Block {
                    pts: 2. / 48000.,
                    samples: vec![(0.25, -0.25), (0.5, -0.5)],
                },
            ]),
        };
        let mut out = [0f32; 8];
        mixer.fill(&mut out, at, &config);
        assert_eq!(out, [0.; 8]);
        assert_eq!(mixer.blocks.len(), 2);
        mixer.clock.as_mut().unwrap().paused = false;
        mixer.fill(&mut out, at, &config);
        assert_eq!(out, [0., 0., 0., 0., 0.25, -0.25, 0.5, -0.5]);
        assert_eq!(mixer.blocks.len(), 1);
    }
}
