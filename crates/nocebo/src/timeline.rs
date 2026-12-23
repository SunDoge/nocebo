//! A timestamp queue with explicit end-of-stream and discontinuity handling.
use crate::{Error, Plan};
use std::collections::VecDeque;

#[derive(Debug)]
pub struct FrameQueue<T> {
    frames: VecDeque<(f64, T)>,
    eof: bool,
    last: Option<f64>,
}
#[derive(Debug)]
pub enum Sample<'a, T> {
    Pending,
    End,
    Single(&'a T),
    Mix {
        first: &'a T,
        second: &'a T,
        weight: f32,
    },
}
impl<T> Default for FrameQueue<T> {
    fn default() -> Self {
        Self {
            frames: VecDeque::new(),
            eof: false,
            last: None,
        }
    }
}
impl<T> FrameQueue<T> {
    pub fn push(&mut self, pts: f64, frame: T) -> Result<(), Error> {
        if self.eof || !pts.is_finite() || self.frames.back().is_some_and(|(t, _)| *t >= pts) {
            return Err(Error::Timestamp);
        }
        self.frames.push_back((pts, frame));
        Ok(())
    }
    pub fn finish(&mut self) {
        self.eof = true;
    }
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    /// Sample in nondecreasing time order. At EOF hold the final frame for
    /// the caller-specified duration. Call reset() before a backwards seek.
    pub fn sample(&mut self, pts: f64, duration: f64) -> Result<Sample<'_, T>, Error> {
        if !pts.is_finite()
            || !duration.is_finite()
            || duration <= 0.
            || self.last.is_some_and(|t| pts < t)
        {
            return Err(Error::Timestamp);
        }
        self.last = Some(pts);
        while self.frames.get(1).is_some_and(|(t, _)| *t <= pts) {
            self.frames.pop_front();
        }
        let Some((t, a)) = self.frames.front() else {
            return Ok(if self.eof {
                Sample::End
            } else {
                Sample::Pending
            });
        };
        Ok(if pts < *t {
            Sample::Pending
        } else if pts == *t {
            Sample::Single(a)
        } else if let Some((end, b)) = self.frames.get(1) {
            Sample::Mix {
                first: a,
                second: b,
                weight: ((pts - t) / (end - t)) as f32,
            }
        } else if !self.eof {
            Sample::Pending
        } else if pts - t < duration {
            Sample::Single(a)
        } else {
            Sample::End
        })
    }
}
impl Plan {
    /// Submit a sample to a mix-enabled plan. Pending and end return None.
    pub fn submit_sample<T: AsRef<[u8]>>(
        &mut self,
        sample: Sample<'_, T>,
    ) -> Result<Option<&wgpu::Texture>, Error> {
        let frame = match sample {
            Sample::Pending | Sample::End => return Ok(None),
            Sample::Single(frame) => {
                if let Some((_, params)) = &self.mix {
                    self.queue.write_buffer(params, 28, &0f32.to_le_bytes());
                }
                frame
            }
            Sample::Mix {
                first,
                second,
                weight,
            } => {
                self.set_mix(second.as_ref(), weight)?;
                first
            }
        };
        self.submit(frame.as_ref()).map(Some)
    }
}
