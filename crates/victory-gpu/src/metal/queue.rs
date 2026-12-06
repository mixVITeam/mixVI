//! mac: the title's queues on Metal (`VICTORY_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hold::{Held, Item, World};
use crate::list::metal::Segment;
use crate::object::This;
use crate::queue::Written;

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures).
    segments: Vec<Arc<Segment>>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
}

/// Bottom-of-pipe writes and fence signals already submitted to Metal's single
/// FIFO command queue but not yet paid to CPU memory / `crate::fence`.
/// Visible only to `pump()`'s GPU-to-GPU dependency checks so dependent work
/// streams onto the GPU without waiting for a CPU completion round-trip.
struct PendingEntry {
    id: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

fn record_pending(writes: Vec<(u64, Written, usize)>, signals: Vec<(usize, u64)>) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back(PendingEntry { id, writes, signals });
    id
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.retain(|e| !ids.contains(&e.id));
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(&(at, what, bytes)) = e.writes.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(match what {
                Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

struct State {
    /// The frame whose viewed textures were brought up to date.
    refreshed: u64,
    held: Held<Arc<Segment>>,
}

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        overlay: Option<Arc<super::texture::MetalTexture>>,
        timing: Option<super::PresentTiming>,
    },
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

impl SubmitJob {
    fn phase(&self) -> u8 {
        match self {
            Self::Batch { .. } => 2,
            Self::Uploads { .. } => 3,
            Self::Signal { .. } => 4,
            Self::Present { .. } => 5,
            Self::Sync(_) => 6,
        }
    }
}

const SUBMIT_PHASES: [&str; 7] = ["dequeue", "waiting", "batch", "uploads", "signal", "present", "flush"];
static SUBMIT_PHASE: AtomicU8 = AtomicU8::new(0);

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits()`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn record_committed_token(seq: u64, serial: u64) {
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

struct CompletionState {
    /// By serial, in order.
    owed: VecDeque<(u64, Owed)>,
    last: u64,
    /// A caller has removed ready entries and is applying their writes.
    paying: bool,
}

impl CompletionState {
    fn take_ready(&mut self, done: u64, ordered: bool) -> Vec<Owed> {
        if ordered && self.paying {
            return Vec::new();
        }
        let mut ready = Vec::new();
        while self.owed.front().is_some_and(|(serial, _)| *serial <= done) {
            ready.push(self.owed.pop_front().unwrap().1);
        }
        self.paying = ordered && !ready.is_empty();
        ready
    }

    fn take_immediate(&mut self, completed: u64, ordered: bool) -> bool {
        if self.paying || !can_pay_immediately(&self.owed, completed, self.last) {
            return false;
        }
        self.paying = ordered;
        true
    }
}

static STATE: Mutex<State> = Mutex::new(State { refreshed: u64::MAX, held: Held::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState> = Mutex::new(CompletionState {
    owed: VecDeque::new(),
    last: 0,
    paying: false,
});
/// Wakes the completion thread when something is owed.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// At a present of frame `frame` (called on `victory metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    super::memory::trace_reap(frame, "remade textures", super::texture::drain_remade);
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
    REAP_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`) and caps async presents at 1.
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
    requested: Option<Instant>,
) {
    let timing = requested.map(super::PresentTiming::new);
    let Some(m) = super::metal() else {
        return;
    };
    let needs_refit = !m.has_layer() || (frame.is_multiple_of(super::REFIT) && m.window_changed());
    if needs_refit {
        flush_submits();
        let timing = timing.map(|mut t| {
            t.queue();
            t.start();
            t
        });
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        m.present(frame, size, tex_h, ov_h, true, timing);
        return;
    }
    {
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        while *pending >= 2 {
            pending = PRESENT_CV.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay, timing });
}

/// Diagnostic (`VICTORY_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SYNC"))
}

/// Orders CPU writes and signals through one completion owner, even if
/// several threads observe that the GPU has finished the same serial.
fn order_completion() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let ordered = crate::switch::on("VICTORY_METAL_ORDER_COMPLETION");
        if ordered {
            tracing::info!("VICTORY_METAL_ORDER_COMPLETION=1: ordered Metal completion writes and signals");
        }
        ordered
    })
}

/// Report queue state even when the title stops presenting or one queue lock
/// is held indefinitely. Only the diagnostic thread tries these locks.
fn trace_stalls() {
    use std::time::Instant;

    if !crate::switch::on("VICTORY_METAL_STALL_DIAGNOSTICS") {
        return;
    }
    tracing::info!("VICTORY_METAL_STALL_DIAGNOSTICS=1: log queue state when frame progress stops");
    let _ = std::thread::Builder::new().name("victory metal stall trace".into()).spawn(|| {
        let mut previous_frame = 0;
        let mut last_progress = Instant::now();
        let mut reported = false;
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let frame = crate::frame::current();
            if frame != previous_frame {
                previous_frame = frame;
                last_progress = Instant::now();
                reported = false;
            }
            if frame == 0 || reported || last_progress.elapsed() < Duration::from_secs(8) {
                continue;
            }
            reported = true;
            let submit_jobs = SUBMIT.try_lock().ok().map(|jobs| {
                (jobs.len(), jobs.front().map(|job| SUBMIT_PHASES[usize::from(job.phase())]))
            });
            let presents = PENDING_PRESENTS.try_lock().ok().map(|presents| *presents);
            let completion_last_owed_paying = COMPLETION.try_lock().ok().map(|state| {
                (state.last, state.owed.front().map(|(serial, _)| *serial), state.owed.len(), state.paying)
            });
            let pending_writes_and_signals = PENDING.try_lock().ok().map(|pending| pending.len());
            let blocked_queues = STATE.try_lock().ok().map(|state| {
                let waits = state.held.blocked(&read);
                let fences: Vec<_> = state.held.fence_waits().collect();
                (waits, fences)
            });
            tracing::warn!(
                frame, submit_phase = SUBMIT_PHASES[usize::from(SUBMIT_PHASE.load(Ordering::Relaxed))],
                ?submit_jobs, ?presents, ?completion_last_owed_paying, ?pending_writes_and_signals,
                ?blocked_queues, enqueued = ENQUEUED_SEQ.load(Ordering::Acquire),
                committed = COMMITTED_SEQ.load(Ordering::Acquire), finished = FINISHED_SEQ.load(Ordering::Acquire),
                completed_serial = super::metal().map(|metal| metal.completed()),
                "native Metal queue state after eight seconds without a frame"
            );
        }
    });
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        }
        SubmitJob::Present { timing: Some(timing), .. } => timing.queue(),
        _ => {}
    }
    q.push_back(job);
    SUBMIT_CV.notify_one();
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// Pays what every finished serial owes outside any queue lock; returns whether
/// anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let done = m.completed();
    let ordered = order_completion();
    let finished = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).take_ready(done, ordered);
    if finished.is_empty() {
        return false;
    }
    for owed in finished {
        pay(owed);
    }
    finish_payment(ordered);
    true
}

fn finish_payment(ordered: bool) {
    if ordered {
        COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).paying = false;
        OWING.notify_one();
    }
}

fn pay(owed: Owed) {
    let mut texbacks = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for (address, what, bytes) in owed.writes {
        what.write(address as *mut u8, bytes);
    }
    for (fence, value) in owed.signals {
        crate::fence::set(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
}

impl Segment {
    /// Preserve the previous owner's planes before a list reads or writes a
    /// twin. A later UAV access can require its copy before the list starts.
    pub(crate) fn prepare_depth_twins(&self) -> super::Stream {
        use super::texture::TWIN;
        let mut prelude = super::Stream::default();
        for claim in [false, true] {
            for u in &self.twin_uses {
                if (u.first == TWIN || u.late == Some(TWIN)) != claim {
                    continue;
                }
                if claim {
                    u.depth.prepare_shared_twin(true, &mut prelude);
                }
                let Some(newer) = u.depth.twin_newer() else { continue };
                // Another claim in this prelude must see only completed
                // copies, never a write still to come in the segment.
                let (copy, start) = crate::list::metal::twin_submitted(
                    u.first, u.late, None, newer.load(Ordering::Relaxed),
                );
                if let Some(to_depth) = copy {
                    u.depth.record_twin_sync(to_depth, &mut prelude);
                    prelude.barrier();
                }
                newer.store(start, Ordering::Relaxed);
            }
        }
        for u in &self.twin_uses {
            if let (Some(last), Some(newer)) = (u.last, u.depth.twin_newer()) {
                newer.store(last, Ordering::Relaxed);
            }
        }
        for owner in self.twin_owners.values() {
            owner.set_shared_twin_owner();
        }
        prelude
    }
}

/// Runs what may run, queueing ready batches to the async Metal submit worker.
fn pump(s: &mut State) {
    if super::metal().is_none() {
        return;
    }
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(Arc<Segment>, bool)>| {
        let mut batch_words: Vec<u64> = Vec::new();
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        // Hold `BUILDING.read()` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write()` before sampling `pending_token()`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        for (segment, need_barrier) in items {
            o.writes.extend_from_slice(&segment.after);
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.push(super::Stream::BARRIER_WORD);
            }
            if has_commands {
                // Every texture this submission names goes back into the GPU's
                // residency set first if the copy cache had taken it out
                // (`VICTORY_METAL_TEXTURE_CACHE_MB`); the ones a draw reads
                // through a heap slot were noted when it was recorded.
                if crate::metal_residency::texture_evict() {
                    for t in &segment.keep {
                        super::texture::note_used(t);
                    }
                }
                let mut prelude = segment.prepare_depth_twins();
                if !prelude.is_empty() {
                    batch_words.extend_from_slice(prelude.sealed());
                }
                // The title addresses it names, where they are mapped now;
                // skip re-resolution when no active mapping changed since recording
                // (segment.pins already holds every wrap resolved at recording time).
                let resolved = if segment.move_epoch != 0
                    && !segment.pins.had_miss
                    && segment.move_epoch == super::memory::move_epoch()
                {
                    None
                } else {
                    let (res, resolved_pins) = super::memory::collecting(|| {
                        segment.stream.resolved(|va, len, root_view| {
                            if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                        })
                    });
                    o.pins.extend_from(resolved_pins);
                    res
                };
                segment.expand_rects();
                if let Some((w, b)) = resolved {
                    batch_words.extend_from_slice(&w);
                    keep_bytes.push(b);
                } else {
                    batch_words.extend_from_slice(segment.stream.words());
                }
                any_commands = true;
            }
            o.segments.push(segment);
        }
        if !o.writes.is_empty() {
            let pid = record_pending(o.writes.clone(), Vec::new());
            o.pending_ids.push(pid);
        }
        enqueue_submit(SubmitJob::Batch { seq: 0, words: batch_words, keep_bytes, owed: o });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `victory metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(Arc<Segment>, bool)>| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        // `VICTORY_METAL_EARLY_COMMIT=1`: commit once the buffer holds this
        // many encoded segments or this much encode, whichever comes first.
        let early = crate::metal_early::cut();
        let mut chunk: Vec<(Arc<Segment>, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            let (max_segs, max_words) = match early {
                Some(early) => (max_segs.min(early.segs), max_words),
                None => (max_segs, max_words),
            };
            // Nothing is encoded yet here, so the time budget is an estimate
            // from the rate the submit worker measured; with none measured yet
            // the segment budget alone cuts.
            let full = early
                .is_some_and(|early| early.full(non_empty, crate::metal_early::estimate_us(words, 0)));
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words || full) {
                submit_chunk(std::mem::take(&mut chunk));
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk);
        }
    };
    let mut run = |_queue: usize, segments: Vec<Arc<Segment>>| {
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        submit_batch(segments.into_iter().map(|s| (s, true)).collect());
    };
    let mut run_joined = |_queue: Option<usize>, segments: Vec<(Arc<Segment>, bool)>| {
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect());
    };
    let leaves = |s: &Arc<Segment>, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64))?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(Arc<Segment>, bool)], _next: &Arc<Segment>| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), vec![(f, value)]);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&Arc<Segment>]| false;
    held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
        }),
    });
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.writes.extend(o.writes);
            last.signals.extend(o.signals);
            last.pending_ids.extend(o.pending_ids);
            last.segments.extend(o.segments);
            last.pins.extend_from(o.pins);
            last.staging.extend(o.staging);
        }
        _ => owed.push_back((serial, o)),
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    workers();
    // Pay completed GPU work first so `finish_downloads()` / `texback` writes
    // are visible to `sync_heaps()` and `upload_viewed()` on this same frame.
    let t0 = std::time::Instant::now();
    complete();
    let t1 = std::time::Instant::now();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    super::pages::drain_bitmap();
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    crate::descriptor::sync_heaps();
    let t2 = std::time::Instant::now();
    upload_viewed();
    let t3 = std::time::Instant::now();
    let mut s = state();
    for &list in lists {
        for segment in crate::list::metal::segments(list) {
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    pump(&mut s);
    let t4 = std::time::Instant::now();
    COMPLETE_NS.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
    SYNC_HEAPS_NS.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
    PUMP_NS.fetch_add((t4 - t3).as_nanos() as u64, Ordering::Relaxed);
}

/// CPU time in [`upload_viewed`] and submission phases (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static COMPLETE_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_HEAPS_NS: AtomicU64 = AtomicU64::new(0);
static PUMP_NS: AtomicU64 = AtomicU64::new(0);
static ENCODE_NS: AtomicU64 = AtomicU64::new(0);
static REAP_NS: AtomicU64 = AtomicU64::new(0);

/// Command buffers committed to Metal's one queue, and the segments they
/// encoded, since the last frame summary: the frame line's buffers a frame and
/// segments a buffer, with and without `VICTORY_METAL_MERGE_BUFFERS`.
static BUFFERS: AtomicU64 = AtomicU64::new(0);
static BUFFER_SEGMENTS: AtomicU64 = AtomicU64::new(0);

/// [`BUFFERS`] and [`BUFFER_SEGMENTS`], cleared when `clear`.
pub(super) fn buffer_counts(clear: bool) -> (u64, u64) {
    let count = |counter: &AtomicU64| {
        if clear {
            counter.swap(0, Ordering::Relaxed)
        } else {
            counter.load(Ordering::Relaxed)
        }
    };
    (count(&BUFFERS), count(&BUFFER_SEGMENTS))
}

/// Upload, completion, heap sync, queue pump, encode and reap CPU time
/// accumulated since the last summary.
pub(super) fn phase_ns(clear: bool) -> [u64; 6] {
    [&UPLOAD_NS, &COMPLETE_NS, &SYNC_HEAPS_NS, &PUMP_NS, &ENCODE_NS, &REAP_NS].map(|counter| {
        if clear {
            counter.swap(0, Ordering::Relaxed)
        } else {
            counter.load(Ordering::Relaxed)
        }
    })
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
/// Serializes `upload_viewed()` so a concurrent `execute()` thread waits until
/// the frame's `SubmitJob::Uploads` is enqueued before submitting its batch.
static UPLOAD_LOCK: Mutex<()> = Mutex::new(());

fn upload_viewed() {
    let _guard = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let full = {
        let mut s = state();
        if s.refreshed == frame {
            false
        } else {
            s.refreshed = frame;
            true
        }
    };
    // `VICTORY_METAL_TEXTURE_VIEWED_MIPS=1` (nothing without it): copies a
    // view asks finer mips of are made beside the old ones here, so that
    // their first upload is among this submission's, and those the GPU has
    // uploaded take the old ones' slots.
    super::texture::viewedmips::step(frame);
    if !full
        && !super::texture::has_untried()
        && !super::texture::has_material_polls()
        && !super::texture::viewedmips::has_work()
        && !super::larp_textures::pending()
    {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    staging.extend(super::texture::viewedmips::uploads(frame, &mut uploads));
    staging.extend(super::texture::refresh_materials(&mut uploads));
    // mac: textures of larp's handles whose change completed (VICTORY_LARP_MIPS).
    staging.extend(super::larp_textures::drain(&mut uploads));
    if full {
        // `VICTORY_METAL_TEXTURE_VERIFY=<n>` (nothing without it): after the
        // frame's own check, so that what it finds differing is what that
        // check left.
        staging.extend(super::texture::verify::run(frame, &mut uploads));
    }
    UPLOAD_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let pending_id = record_pending(Vec::new(), vec![(fence as usize, value)]);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence read).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        trace_stalls();
        let _ = std::thread::Builder::new().name("victory metal submit".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            let recheck = crate::switch::on("VICTORY_METAL_SUBMIT_RECHECK");
            let mut recovered = 0u32;
            loop {
                let job = {
                    SUBMIT_PHASE.store(0, Ordering::Relaxed);
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() {
                        SUBMIT_PHASE.store(1, Ordering::Relaxed);
                        if recheck {
                            let (next, timeout) = SUBMIT_CV.wait_timeout(q, Duration::from_millis(50))
                                .unwrap_or_else(|e| e.into_inner());
                            q = next;
                            if timeout.timed_out() && !q.is_empty() && recovered < 16 {
                                recovered += 1;
                                tracing::warn!(queued = q.len(), recovered,
                                    "metal submit: timed recheck found queued work after the wait expired");
                            }
                        } else {
                            q = SUBMIT_CV.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    let first = q.pop_front().unwrap();
                    // Coalesce an Uploads job with an immediately-following non-empty Batch,
                    // and coalesce back-to-back queued non-empty Batches up to 56k words so
                    // steady-state CB count stays low while an idle queue still commits immediately.
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, mut stream, staging }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, .. }) if !words.is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, words, keep_bytes, mut owed }) = q.pop_front() else {
                                unreachable!()
                            };
                            let up = stream.sealed();
                            let mut combined = Vec::with_capacity(up.len() + 1 + words.len());
                            combined.extend_from_slice(up);
                            combined.push(super::Stream::BARRIER_WORD);
                            combined.extend_from_slice(&words);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: combined, keep_bytes, owed }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed } = job
                        && !words.is_empty()
                    {
                        const MAX_MERGED_WORDS: usize = 56_000;
                        // `VICTORY_METAL_EARLY_COMMIT=1`: stop merging into a
                        // buffer that already holds its encoded segments or its
                        // encode time, or the small chunks `submit_batch` cut
                        // are made large again here, in front of the commit.
                        let early = crate::metal_early::cut();
                        let mut full = early.is_some_and(|early| {
                            early.full(owed.segments.len(), crate::metal_early::estimate_us(words.len(), 0))
                        });
                        while !full
                            && matches!(
                            q.front(),
                            Some(SubmitJob::Batch { words: next, .. })
                                if !next.is_empty() && words.len() + next.len() <= MAX_MERGED_WORDS
                        ) {
                            let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed }) =
                                q.pop_front()
                            else {
                                unreachable!()
                            };
                            *seq = (*seq).max(next_seq);
                            words.push(super::Stream::BARRIER_WORD);
                            words.extend_from_slice(&next_words);
                            keep_bytes.extend(next_keep);
                            owed.writes.extend(next_owed.writes);
                            owed.signals.extend(next_owed.signals);
                            owed.pending_ids.extend(next_owed.pending_ids);
                            owed.segments.extend(next_owed.segments);
                            owed.pins.extend_from(next_owed.pins);
                            owed.staging.extend(next_owed.staging);
                            full = early.is_some_and(|early| {
                                early.full(owed.segments.len(), crate::metal_early::estimate_us(words.len(), 0))
                            });
                        }
                    }
                    job
                };
                SUBMIT_PHASE.store(job.phase(), Ordering::Relaxed);
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, owed } => {
                        if words.is_empty() {
                            let ordered = order_completion();
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if c.take_immediate(m.completed(), ordered) {
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                pay(owed);
                                finish_payment(ordered);
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        let enc_t0 = std::time::Instant::now();
                        let res = m.submit_words(&words);
                        let encoded_ns = enc_t0.elapsed().as_nanos() as u64;
                        ENCODE_NS.fetch_add(encoded_ns, Ordering::Relaxed);
                        // The rate `VICTORY_METAL_EARLY_COMMIT` estimates the
                        // next buffer's encode time with.
                        crate::metal_early::note_encoded(words.len(), encoded_ns);
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                for (index, segment) in owed.segments.iter().enumerate() {
                                    if segment.preskin_trace_id != 0 {
                                        tracing::info!(seq, serial, index, segment = segment.preskin_trace_id,
                                            barriers = ?segment.stream.barrier_words(), "metal submitted pre-skin trace segment");
                                    }
                                }
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(bad) => {
                                if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                None
                            }
                        };
                        if serial.is_some() {
                            BUFFERS.fetch_add(1, Ordering::Relaxed);
                            BUFFER_SEGMENTS.fetch_add(owed.segments.len() as u64, Ordering::Relaxed);
                        }
                        let mut owed = owed;
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        let enc_t0 = std::time::Instant::now();
                        let res = m.submit(&mut stream);
                        ENCODE_NS.fetch_add(enc_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if res.is_ok() {
                            BUFFERS.fetch_add(1, Ordering::Relaxed);
                        }
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(_) => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        let ordered = order_completion();
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if c.take_immediate(m.completed(), ordered) {
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            crate::fence::set(fence as This, value);
                            finish_pending(&[pending_id]);
                            finish_payment(ordered);
                        }
                    }
                    SubmitJob::Present { frame, size, texture, overlay, mut timing } => {
                        if let Some(timing) = &mut timing {
                            timing.start();
                        }
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        m.present(frame, size, tex_h, ov_h, false, timing);
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("victory metal completion".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() || c.paying {
                        c = OWING.wait_timeout(c, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && !c.paying {
                            drop(c);
                            let mut s = state();
                            if !s.held.is_empty() {
                                // Held work whose waits a title store may meet.
                                pump(&mut s);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                m.wait(next, Duration::from_millis(100));
                if complete() {
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

/// Empty batches and fence signals may pay immediately only once both the GPU
/// has reached `last` and no earlier serial's writes/signals are still queued
/// in `owed` waiting for the completion thread to pay them.
fn can_pay_immediately(owed: &VecDeque<(u64, Owed)>, completed: u64, last: u64) -> bool {
    owed.is_empty() && completed >= last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn fifo_completion_waits_while_earlier_owed_entries_remain_unpaid() {
        let mut owed = VecDeque::new();
        assert!(can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 4, 5));

        // Even once GPU completed >= last, queued unpaid writes/signals must go first.
        owe(&mut owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 99, 5));

        owed.pop_front();
        assert!(can_pay_immediately(&owed, 5, 5));
    }

    #[test]
    fn ordered_completion_waits_for_a_caller_applying_earlier_entries() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(&mut c.owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        let first = c.take_ready(5, true);
        assert_eq!(first[0].signals, [(1, 10)]);
        assert!(c.owed.is_empty() && c.paying);
        assert!(!c.take_immediate(5, true));

        owe(&mut c.owed, 6, Owed { signals: vec![(1, 20)], ..Default::default() });
        assert!(c.take_ready(6, true).is_empty());
        c.paying = false;
        let next = c.take_ready(6, true);
        assert_eq!(next[0].signals, [(1, 20)]);
    }
}
