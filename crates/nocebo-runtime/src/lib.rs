//! Bounded, single-queue execution of a temporal CNN plan. Frame IDs are
//! monotonically increasing decode sequence numbers, independent of PTS.
use nocebo_ir::TemporalPlan;
use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

/// Notify completion from the queue callback. No references to GPU objects
/// or the player are needed, even if the player has already been dropped.
#[must_use]
pub struct Submission {
    slot: usize,
    done: Arc<OnceLock<Duration>>,
}
impl Submission {
    pub fn slot(&self) -> usize {
        self.slot
    }
    pub fn complete(self, elapsed: Duration) {
        let _ = self.done.set(elapsed);
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Display {
    /// The prepared output and its original are available.
    Enhanced,
    /// The original was already uploaded. Do not resubmit a decoder surface.
    Original,
    /// No work was submitted for this frame. Upload only the original.
    Upload,
    /// Surface retry or redraw of the same frame.
    Reuse,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub submitted: u64,
    pub enhanced: u64,
    pub late: u64,
    pub bypassed: u64,
}
pub struct Scheduler {
    stats: Stats,
    plan: TemporalPlan,
    current: Option<u64>,
    slot: usize,
    prepared: Vec<Option<u64>>,
    busy: Option<(u64, Arc<OnceLock<Duration>>)>,
    estimate: Duration,
    late_streak: u8,
    cooldown: u8,
}
impl Scheduler {
    pub fn new(plan: TemporalPlan) -> Self {
        Self {
            stats: Stats::default(),
            plan,
            current: None,
            slot: 0,
            prepared: vec![None; plan.slots()],
            busy: None,
            estimate: Duration::ZERO,
            late_streak: 0,
            cooldown: 0,
        }
    }
    pub fn slot(&self) -> usize {
        self.slot
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    pub fn pending(&self) -> bool {
        self.busy.as_ref().is_some_and(|(_, v)| v.get().is_none())
    }
    fn collect(&mut self) {
        if let Some(&elapsed) = self.busy.as_ref().and_then(|(_, v)| v.get()) {
            self.busy = None;
            self.estimate = if self.estimate.is_zero() {
                elapsed
            } else {
                self.estimate - self.estimate / 4 + elapsed / 4
            };
        }
    }
    fn index(&self, id: u64) -> usize {
        ((id % self.plan.slots() as u64) as usize)
            .checked_sub(1)
            .unwrap_or(self.plan.lookahead())
    }
    /// The first reservation may precede display to prime the video clock.
    /// Keep at most one unfinished dispatch, independent of retained frames.
    pub fn prepare(&mut self, id: u64, remaining: Duration) -> Option<Submission> {
        self.collect();
        let slot = self.index(id);
        let first = self
            .current
            .or_else(|| self.prepared.iter().flatten().min().copied())
            .unwrap_or(id);
        if id < first
            || self.current == Some(id)
            || id - first > self.plan.lookahead() as u64
            || self.prepared[slot].is_some()
            || self.cooldown > 0
            || self.busy.is_some()
            || remaining <= self.estimate.saturating_add(Duration::from_millis(1))
        {
            return None;
        }
        let done = Arc::new(OnceLock::new());
        self.busy = Some((id, done.clone()));
        self.stats.submitted += 1;
        self.prepared[slot] = Some(id);
        Some(Submission { slot, done })
    }
    /// Commit the display choice once per frame ID, even on surface retries.
    /// Queue ordering protects reused slots when a frame is dropped.
    pub fn display(&mut self, id: u64) -> Display {
        if self.current == Some(id) {
            return Display::Reuse;
        }
        self.collect();
        self.current = Some(id);
        for saved in &mut self.prepared {
            if saved.is_some_and(|n| n < id) {
                *saved = None;
            }
        }
        self.slot = self.index(id);
        if self.prepared[self.slot].take() == Some(id) {
            if self.busy.as_ref().is_none_or(|(n, _)| *n != id) {
                self.late_streak = 0;
                self.stats.enhanced += 1;
                Display::Enhanced
            } else {
                // A late dispatch on the same queue can still delay the
                // fallback. Back off before probing the GPU again.
                self.late_streak = (self.late_streak + 1).min(5);
                self.cooldown = 1 << self.late_streak;
                self.stats.late += 1;
                Display::Original
            }
        } else {
            // Relax a stale prediction once per bypassed frame so overload
            // cannot permanently disable inference.
            self.cooldown = self.cooldown.saturating_sub(1);
            self.stats.bypassed += 1;
            self.estimate -= self.estimate / 8;
            Display::Upload
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nocebo_ir::{Layer, Network};
    fn buffered(depth: usize) -> Scheduler {
        let net = Network::buffered(
            [8, 8],
            &[
                Layer {
                    inputs: vec![0],
                    output: 1,
                },
                Layer {
                    inputs: vec![0, 1],
                    output: 0,
                },
            ],
            depth,
            |_| {},
        )
        .unwrap();
        Scheduler::new(net.temporal.unwrap())
    }
    fn scheduler() -> Scheduler {
        let mut s = buffered(1);
        assert_eq!(s.display(1), Display::Upload);
        s
    }
    const BUDGET: Duration = Duration::from_millis(16);
    #[test]
    fn redraw_does_not_consume_next_slot() {
        let mut s = scheduler();
        let job = s.prepare(2, BUDGET).unwrap();
        assert_eq!(job.slot(), 1);
        job.complete(Duration::from_millis(2));
        assert_eq!(s.display(1), Display::Reuse);
        assert_eq!(s.slot(), 0);
        assert!(s.prepare(2, BUDGET).is_none());
        assert_eq!(s.display(2), Display::Enhanced);
        assert_eq!(s.slot(), 1);
        assert_eq!(s.prepare(3, BUDGET).unwrap().slot(), 0);
    }
    #[test]
    fn stale_completion_never_selects_wrong_frame() {
        let mut s = scheduler();
        let job = s.prepare(2, BUDGET).unwrap();
        assert_eq!(s.display(3), Display::Upload);
        assert!(s.prepare(4, BUDGET).is_none());
        job.complete(Duration::from_millis(2));
        assert_eq!(s.display(4), Display::Upload);
        assert!(s.prepare(5, Duration::ZERO).is_none());
        assert!(s.prepare(5, BUDGET).is_some());
    }
    #[test]
    fn repeated_misses_increase_backoff() {
        let mut s = scheduler();
        let mut id = 2;
        for skip in [2, 4, 8] {
            let job = s.prepare(id, BUDGET).unwrap();
            assert_eq!(s.display(id), Display::Original);
            job.complete(Duration::from_millis(3));
            for _ in 0..skip {
                id += 1;
                assert!(s.prepare(id, BUDGET).is_none());
                assert_eq!(s.display(id), Display::Upload);
            }
            id += 1;
        }
        s.prepare(id, BUDGET)
            .unwrap()
            .complete(Duration::from_millis(1));
        assert_eq!(s.display(id), Display::Enhanced);
        assert_eq!(s.stats().late, 3);
    }
    #[test]
    fn late_work_bypasses_then_recovers() {
        let mut s = scheduler();
        let job = s.prepare(2, BUDGET).unwrap();
        assert_eq!(s.display(2), Display::Original);
        job.complete(BUDGET * 2);
        assert_eq!(s.display(2), Display::Reuse);
        assert!(s.prepare(3, BUDGET).is_none());
        for id in 3..11 {
            assert_eq!(s.display(id), Display::Upload);
        }
        assert!(s.prepare(11, BUDGET).is_some());
    }

    #[test]
    fn preroll_wraps_without_exposing_future_results() {
        let mut s = buffered(3);
        for id in 1..=4 {
            let job = s.prepare(id, BUDGET).unwrap();
            assert_eq!(job.slot(), id as usize - 1);
            job.complete(Duration::from_millis(1));
        }
        assert!(s.prepare(5, BUDGET).is_none());
        assert_eq!(s.display(1), Display::Enhanced);
        assert_eq!(s.display(1), Display::Reuse);
        assert!(s.prepare(5, BUDGET).is_none());
        assert_eq!(s.display(2), Display::Enhanced);
        let job = s.prepare(5, BUDGET).unwrap();
        assert_eq!(job.slot(), 0);
        assert_eq!(s.display(4), Display::Enhanced);
        assert!(s.pending());
        job.complete(Duration::from_millis(1));
        assert_eq!(s.display(5), Display::Enhanced);
        assert_eq!(s.stats().late, 0);
    }
}
