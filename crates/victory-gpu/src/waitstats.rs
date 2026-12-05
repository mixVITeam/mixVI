//! mac: what a frame's CPU waits for, and where the GPU sat idle
//! (`VICTORY_METAL_WAIT_STATS=1`, off by default).
//!
//! A title waits for a fence value with `SetEventOnCompletion` and its own
//! `WaitForSingleObject`, which nothing of ours sees. What is timed here is
//! from the registration to the moment the value is reached
//! ([`crate::fence`]'s `set`), which is that wait as long as the title goes
//! straight to sleep afterwards. Every blocking registration is counted
//! against the newest value a queue was given to signal at that moment:
//! `lag0` waits for it (`N`), `lag1` for one behind (`N-1`), `lag2p` for
//! older still. A title that polls `GetCompletedValue` instead shows up in
//! `polls`, not in the fence waits.
//!
//! The GPU's idle time between command buffers comes from the bridge, which
//! reads `GPUStartTime`/`GPUEndTime` on each completed one
//! (`crate::metal::wait_stats_frame` hands over the newest sum). The CPU's own
//! waits in `flush_submits` and at the present cap are timed where they
//! happen.
//!
//! One `metal wait stats` line a second carries the totals and the median and
//! p95 of the per-frame totals (a frame that waited for nothing is a 0
//! sample, so the percentiles are per frame, not per wait).
//!
//! The line is printed from the Metal backend, which only builds for Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Whether `VICTORY_METAL_WAIT_STATS=1` counts and times these waits.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_WAIT_STATS");
        if on {
            tracing::info!(
                "VICTORY_METAL_WAIT_STATS=1: fence waits (and the value each waited for against the newest signalled), fence polls, the GPU's idle gap between command buffers, and present/flush waits, are counted and timed"
            );
        }
        on
    })
}

/// Fence reads the title made (`GetCompletedValue`), since the last line: a
/// poller spends its wait here, where no registration is seen.
static POLLS: AtomicU64 = AtomicU64::new(0);

/// One second of waits.
#[derive(Default)]
struct Window {
    last_frame: Option<u64>,
    frames: u64,
    fence_waits: u64,
    fence_ready: u64,
    fence_ns: u64,
    fence_max_ns: u64,
    lag0: u64,
    lag1: u64,
    lag2p: u64,
    gap_ns: u64,
    gaps: u64,
    flush_calls: u64,
    flush_ns: u64,
    present_waits: u64,
    present_ns: u64,
    /// This frame so far, in ns: the fence waits the title paid, and its own
    /// present and flush waits.
    frame_fence_ns: u64,
    frame_cpu_ns: u64,
    /// Per-frame totals, one sample a frame, for the second's percentiles.
    fence_frames: Vec<u64>,
    gap_frames: Vec<u64>,
    cpu_frames: Vec<u64>,
}

static WINDOW: Mutex<Option<(Instant, Window)>> = Mutex::new(None);

/// Runs `note` on the second in progress, once the switch is on.
fn note(note: impl FnOnce(&mut Window)) {
    if !on() {
        return;
    }
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = &mut window.get_or_insert_with(|| (Instant::now(), Window::default())).1;
    note(w);
}

/// Counts a fence read the title made (`GetCompletedValue`).
pub(crate) fn note_poll() {
    if on() {
        POLLS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts a wait registered for a value the fence had already reached: the
/// title's event is set before it sleeps, so nothing is waited for.
pub(crate) fn note_fence_ready() {
    note(|w| w.fence_ready += 1);
}

/// Counts a wait registered for a value not yet reached, and how far behind
/// `newest` (the newest value a queue was given to signal for that fence at
/// submit) the value is.
pub(crate) fn note_fence_registered(value: u64, newest: u64) {
    note(|w| match lag(newest, value) {
        0 => w.lag0 += 1,
        1 => w.lag1 += 1,
        _ => w.lag2p += 1,
    });
}

/// Adds one fence wait the title was woken from: `waited` is from the
/// registration to the value being reached.
pub(crate) fn note_fence_wait(waited: Duration) {
    let ns = waited.as_nanos() as u64;
    note(|w| {
        w.fence_waits += 1;
        w.fence_ns += ns;
        w.fence_max_ns = w.fence_max_ns.max(ns);
        w.frame_fence_ns += ns;
    });
}

/// Adds one `flush_submits` and how long it waited for the submit worker.
pub(crate) fn note_flush(waited: Duration) {
    let ns = waited.as_nanos() as u64;
    note(|w| {
        w.flush_calls += 1;
        w.flush_ns += ns;
        w.frame_cpu_ns += ns;
    });
}

/// Adds one wait at the present cap (two presents already in flight).
pub(crate) fn note_present(waited: Duration) {
    let ns = waited.as_nanos() as u64;
    note(|w| {
        w.present_waits += 1;
        w.present_ns += ns;
        w.frame_cpu_ns += ns;
    });
}

/// Once a frame, on the present thread: closes the frame just finished and
/// prints the second that ended. `gap_ns` is the GPU's idle time between
/// command buffers since the last call, and `gaps` how many gaps that is.
pub(crate) fn frame(frame: u64, gap_ns: u64, gaps: u64) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (since, w) = window.get_or_insert_with(|| (now, Window::default()));
    if w.last_frame != Some(frame) {
        w.last_frame = Some(frame);
        w.close_frame(gap_ns, gaps);
    }
    let elapsed = now - *since;
    if elapsed < Duration::from_secs(1) {
        return;
    }
    let polls = POLLS.swap(0, Ordering::Relaxed);
    let seconds = elapsed.as_secs_f64();
    let frames = w.frames.max(1) as f64;
    let ms = |ns: u64| ns as f64 / 1e6;
    let (fence_ms, fence_max_ms, gap_ms, flush_ms, present_ms) = (
        ms(w.fence_ns),
        ms(w.fence_max_ns),
        ms(w.gap_ns),
        ms(w.flush_ns),
        ms(w.present_ns),
    );
    let (wait_p50, wait_p95) =
        (ms(percentile(&mut w.fence_frames, 50)), ms(percentile(&mut w.fence_frames, 95)));
    let (gap_p50, gap_p95) = (ms(percentile(&mut w.gap_frames, 50)), ms(percentile(&mut w.gap_frames, 95)));
    let (cpu_p50, cpu_p95) = (ms(percentile(&mut w.cpu_frames, 50)), ms(percentile(&mut w.cpu_frames, 95)));
    tracing::info!(
        frame,
        seconds = format_args!("{seconds:.2}"),
        frames = w.frames,
        fps = format_args!("{:.2}", frames / seconds),
        fence_waits = w.fence_waits,
        fence_ready = w.fence_ready,
        fence_ms = format_args!("{fence_ms:.2}"),
        fence_max_ms = format_args!("{fence_max_ms:.2}"),
        fence_ms_per_frame = format_args!("{:.2}", fence_ms / frames),
        lag0 = w.lag0,
        lag1 = w.lag1,
        lag2p = w.lag2p,
        polls,
        polls_per_frame = format_args!("{:.2}", polls as f64 / frames),
        gap_ms = format_args!("{gap_ms:.2}"),
        gaps = w.gaps,
        gap_ms_per_frame = format_args!("{:.2}", gap_ms / frames),
        flush_calls = w.flush_calls,
        flush_ms = format_args!("{flush_ms:.2}"),
        present_waits = w.present_waits,
        present_ms = format_args!("{present_ms:.2}"),
        wait_p50_ms = format_args!("{wait_p50:.2}"),
        wait_p95_ms = format_args!("{wait_p95:.2}"),
        gap_p50_ms = format_args!("{gap_p50:.2}"),
        gap_p95_ms = format_args!("{gap_p95:.2}"),
        cpu_p50_ms = format_args!("{cpu_p50:.2}"),
        cpu_p95_ms = format_args!("{cpu_p95:.2}"),
        "metal wait stats"
    );
    let last = w.last_frame;
    *since = now;
    *w = Window { last_frame: last, ..Window::default() };
}

impl Window {
    /// Closes the frame in progress: its fence waits and its present/flush
    /// waits become one sample each (0 when it paid none), and the GPU's idle
    /// time since the last frame another.
    fn close_frame(&mut self, gap_ns: u64, gaps: u64) {
        self.frames += 1;
        self.fence_frames.push(std::mem::take(&mut self.frame_fence_ns));
        self.cpu_frames.push(std::mem::take(&mut self.frame_cpu_ns));
        self.gap_frames.push(gap_ns);
        self.gap_ns += gap_ns;
        self.gaps += gaps;
    }
}

/// The `q`th percentile of `samples` (nearest rank), `0` when there are none.
/// Sorts them.
pub(crate) fn percentile(samples: &mut [u64], q: u32) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    let rank = (u64::from(q) * samples.len() as u64).div_ceil(100).max(1) as usize;
    samples[rank.min(samples.len()) - 1]
}

/// How far behind the newest value a queue was given to signal (`newest`) the
/// value a wait asked for is: 0 the newest itself (`N`), 1 one behind
/// (`N-1`), 2 older still.
pub(crate) fn lag(newest: u64, value: u64) -> usize {
    match newest.saturating_sub(value) {
        0 => 0,
        1 => 1,
        _ => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_of_nothing_is_zero() {
        assert_eq!(percentile(&mut [], 50), 0);
        assert_eq!(percentile(&mut [], 95), 0);
    }

    #[test]
    fn percentile_takes_the_nearest_rank_of_unsorted_samples() {
        let mut samples = vec![5, 1, 4, 2, 3];
        assert_eq!(percentile(&mut samples, 0), 1);
        assert_eq!(percentile(&mut samples, 50), 3);
        assert_eq!(percentile(&mut samples, 95), 5);
        assert_eq!(percentile(&mut samples, 100), 5);
        // One frame over 95 per cent of a hundred: the ninety-fifth sample.
        let mut hundred = (1..=100).rev().collect::<Vec<u64>>();
        assert_eq!(percentile(&mut hundred, 95), 95);
    }

    #[test]
    fn lag_tells_the_newest_value_from_one_behind_and_older() {
        assert_eq!(lag(7, 7), 0);
        assert_eq!(lag(7, 6), 1);
        assert_eq!(lag(7, 5), 2);
        // A fence nothing was submitted for yet is not behind anything.
        assert_eq!(lag(0, 9), 0);
    }

    #[test]
    fn a_frame_keeps_one_sample_a_measure_even_when_it_paid_nothing() {
        let mut w = Window { frame_fence_ns: 4_000_000, frame_cpu_ns: 500_000, ..Window::default() };
        w.close_frame(1_500_000, 3);
        w.close_frame(0, 0);
        assert_eq!(w.frames, 2);
        assert_eq!(w.fence_frames, vec![4_000_000, 0]);
        assert_eq!(w.cpu_frames, vec![500_000, 0]);
        assert_eq!(w.gap_frames, vec![1_500_000, 0]);
        assert_eq!(w.gap_ns, 1_500_000);
        assert_eq!(w.gaps, 3);
        assert_eq!(percentile(&mut w.fence_frames, 50), 0);
        assert_eq!(percentile(&mut w.fence_frames, 95), 4_000_000);
    }
}
