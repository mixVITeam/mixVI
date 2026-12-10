//! mac: the title's queues on Metal (`MIX_GPU=metal`).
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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::asyncq;
use crate::hold::{Held, Item, World};
use crate::list::metal::Segment;
use crate::object::This;
use crate::pending_writes;
use crate::queue::Written;
use crate::stall_watch::{self, Site};

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    /// The class of the title queue the work came from ([`asyncq`]): only that
    /// class's watermark can say this serial has finished. Everything that is
    /// not a batch (a `Signal` behind work, the uploads) is main queue work
    /// unless it says otherwise. [`asyncq::ANY`] when the serial was borrowed
    /// from the frame's last commit rather than given to this work: then every
    /// class has to have passed it.
    queue: u8,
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

/// What the queue has handed the GPU and not paid yet: the entries in their
/// order, and the same writes by page ([`pending_writes`]), which is what a
/// wait is answered from.
#[derive(Default)]
struct Pending {
    entries: VecDeque<PendingEntry>,
    index: pending_writes::Index,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: LazyLock<Mutex<Pending>> = LazyLock::new(|| Mutex::new(Pending::default()));

fn record_pending(writes: Vec<(u64, Written, usize)>, signals: Vec<(usize, u64)>) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.index.push(id, &writes);
    p.entries.push_back(PendingEntry { id, writes, signals });
    id
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let Pending { entries, index } = &mut *p;
    entries.retain_mut(|e| {
        if ids.contains(&e.id) {
            index.forget(e.id, &e.writes);
            false
        } else {
            true
        }
    });
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let slot = p.index.reaching(wait.address, wait.bytes)?;
    Some(match slot.what {
        Written::Value(v) if slot.at == wait.address && slot.bytes >= u64::from(wait.bytes) => {
            wait.holds_for(v)
        }
        _ => None,
    })
}

fn pending_fence_value(f: usize) -> u64 {
    let paid = crate::fence::value(f as This);
    let mut v = paid;
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.entries.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    drop(p);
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
        /// `MIX_METAL_EARLY_COMMIT_FIRST_SEGS`: this buffer is the head of its
        /// burst, cut smaller than the burst's body, so the worker must not
        /// merge the next buffer into it and make it large again.
        head: bool,
        /// The class of the title queue the piece came from
        /// ([`asyncq`]): counted, and with `MIX_METAL_ASYNC_QUEUE=1` given a
        /// command queue of its own.
        queue: u8,
        /// The one dependency the piece states on the GPU, because its
        /// readiness came from work still in the air ([`edge_for`]).
        wait: (u8, u64),
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
        /// Boxed: an `Owed` is 280 bytes, and the queue holds one enum per
        /// pending job.
        owed: Box<Owed>,
    },
    Uploads {
        seq: u64,
        /// Boxed: a `Stream` is 688 bytes, which would otherwise be the size
        /// of every queued job.
        stream: Box<super::Stream>,
        staging: Vec<super::texture::Staging>,
    },
    /// `MIX_METAL_ASYNC_UPLOAD=1`: the frame's detile, in the place the
    /// [`Self::Uploads`] job used to take (see [`upload_viewed`]). The worker
    /// runs it and commits what it made before it pops anything else. Under
    /// `MIX_DETILE_EARLY=1` (`early`) a thread of its own has made the
    /// copies already, and the worker only commits them.
    Refresh {
        seq: u64,
        frame: u64,
        early: bool,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
        /// The class of the title queue the `Signal` is behind ([`asyncq`]): a
        /// serial of it is only finished when that class says so.
        queue: u8,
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

/// The queue holds one `SubmitJob` per pending command buffer, most of them
/// `Batch`es: the two boxes keep that slot at a `Batch`'s size rather than the
/// 720 bytes an `Uploads` job's own `Stream` made it. Checked where the module
/// is built (`metal` is `#[cfg(windows)]`), by the Windows clippy gate.
const _: () = assert!(std::mem::size_of::<SubmitJob>() <= 336);

impl SubmitJob {
    fn phase(&self) -> u8 {
        match self {
            Self::Batch { .. } => 2,
            Self::Uploads { .. } | Self::Refresh { .. } => 3,
            Self::Signal { .. } => 4,
            Self::Present { .. } => 5,
            Self::Sync(_) => 6,
        }
    }
}

const SUBMIT_PHASES: [&str; 7] = ["dequeue", "waiting", "batch", "uploads", "signal", "present", "flush"];
static SUBMIT_PHASE: AtomicU8 = AtomicU8::new(0);
/// The submit worker's thread id as the stall log numbers threads, so the
/// sites `stall_watch` names can be read against the phase reported here.
static SUBMIT_THREAD: AtomicU32 = AtomicU32::new(0);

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
    /// Removes what has finished, in commit order. A serial's own class is what
    /// says it finished (`MIX_METAL_ASYNC_QUEUE=1`: the compute queue's serials
    /// are not behind the main queue's), and the head that is not finished
    /// holds everything behind it, as one command queue always did.
    fn take_ready(
        &mut self,
        finished: [u64; asyncq::CLASSES],
        committed: [u64; asyncq::CLASSES],
        ordered: bool,
    ) -> Vec<Owed> {
        if ordered && self.paying {
            return Vec::new();
        }
        let mut ready = Vec::new();
        loop {
            let pay = self.owed.front().is_some_and(|(serial, owed)| {
                // With one command queue, every serial is the main queue's:
                // the class is remapped before the watermark is read.
                asyncq::finished_at(finished, committed, asyncq::settled_class(owed.queue), *serial)
            });
            if !pay {
                break;
            }
            ready.push(self.owed.pop_front().unwrap().1);
        }
        self.paying = ordered && !ready.is_empty();
        ready
    }

    fn take_immediate(
        &mut self,
        finished: [u64; asyncq::CLASSES],
        committed: [u64; asyncq::CLASSES],
        ordered: bool,
        class: u8,
    ) -> bool {
        if self.paying || !can_pay_immediately(&self.owed, finished, committed, self.last, class) {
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
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

// From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak):
// while work stays held, the completion thread tests it this often: a title's
// CPU store may let it go with no call of ours (titles wait for the GPU by
// reading a fence's memory), as the D3D12 path's 2 ms timer does.
// `MIX_METAL_HELD_POLL_US=50000` restores the cadence before this, for an
// A/B of the frame gaps it leaves.
static HELD_POLL: LazyLock<Duration> = LazyLock::new(|| {
    let us = match std::env::var("MIX_METAL_HELD_POLL_US") {
        Ok(v) => match v.parse::<u64>() {
            Ok(us) => {
                tracing::info!(us, "MIX_METAL_HELD_POLL_US: how often the completion thread tests held work");
                us.max(50)
            }
            Err(_) => {
                tracing::warn!(value = %v, "MIX_METAL_HELD_POLL_US: not a count of microseconds, using 1000");
                1_000
            }
        },
        Err(_) => 1_000,
    };
    Duration::from_micros(us)
});
/// Nothing held: the long wait, as before.
const IDLE_POLL: Duration = Duration::from_millis(50);
/// Whether any queue holds work, for the completion thread's poll cadence.
static HOLDING: AtomicBool = AtomicBool::new(false);
/// Pieces the completion thread's held-work poll gave, for the frame line.
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak).
fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `mix metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
///
/// `MIX_RAMLINE_BESIDE=1` hands that to [`present_maintenance`] on
/// `mix-ramline` (`crate::metal_ramline`), so the present only signals it
/// and goes on to the swap chain; the present keeps the work only when no
/// thread could be made for it.
fn note_present_on_submit(frame: u64) {
    if ramline_beside()
        && !matches!(
            crate::metal_ramline::hand(frame, present_maintenance),
            crate::metal_ramline::Handed::Ours
        )
    {
        return;
    }
    present_maintenance(frame);
}

/// The maintenance a present owes: the textures remade for this frame, then the
/// deferred frees, the sweeps and the counters of [`super::memory::reap`].
///
/// It runs inside the present by default, and on `mix-ramline` with
/// `MIX_RAMLINE_BESIDE=1`: the same work in the same order, under the same
/// locks the render thread and the submit worker take, so the second thread
/// waits where the present did, not on a lock the present does not hold.
fn present_maintenance(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let started = Instant::now();
    super::memory::trace_reap(frame, "remade textures", super::texture::drain_remade);
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
    REAP_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// `MIX_RAMLINE_BESIDE=1` (off by default): the maintenance above runs on
/// `mix-ramline` instead of inside the present. Off until a run compares
/// it: our own is 0.1-0.4 ms a frame in the middle of the window and up to
/// 4-6.8 ms a frame in the heaviest ones, not the 100-315 ms present spikes of
/// the Windows forks (notes in the branch that added it).
fn ramline_beside() -> bool {
    static BESIDE: LazyLock<bool> = LazyLock::new(|| {
        let on = crate::switch::on("MIX_RAMLINE_BESIDE");
        if on {
            tracing::info!(
                "ram line beside: each present's memory maintenance runs on mix-ramline, not inside the present (MIX_RAMLINE_BESIDE=1)"
            );
        }
        on
    });
    *BESIDE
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
    let _at = stall_watch::enter(Site::Present);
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
        let start = std::time::Instant::now();
        let mut blocked = false;
        while *pending >= 2 {
            blocked = true;
            pending = {
                let _at = stall_watch::enter(Site::PresentCap);
                PRESENT_CV.wait(pending).unwrap_or_else(|e| e.into_inner())
            };
        }
        if blocked {
            crate::waitstats::note_present(start.elapsed());
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay, timing });
}

/// Diagnostic (`MIX_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_SYNC"))
}

/// Orders CPU writes and signals through one completion owner, even if
/// several threads observe that the GPU has finished the same serial.
fn order_completion() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let ordered = crate::switch::on("MIX_METAL_ORDER_COMPLETION");
        if ordered {
            tracing::info!("MIX_METAL_ORDER_COMPLETION=1: ordered Metal completion writes and signals");
        }
        ordered
    })
}

/// Report queue state even when the title stops presenting or one queue lock
/// is held indefinitely. Only the diagnostic thread tries these locks.
fn trace_stalls() {
    use std::time::Instant;

    if !crate::switch::on("MIX_METAL_STALL_DIAGNOSTICS") {
        return;
    }
    tracing::info!("MIX_METAL_STALL_DIAGNOSTICS=1: log queue state when frame progress stops");
    let _ = std::thread::Builder::new().name("mix metal stall trace".into()).spawn(|| {
        let mut previous_frame = 0;
        let mut last_progress = Instant::now();
        let mut reported = false;
        // The sites already named for this stall, so each is said once and a
        // thread that stays stuck does not fill the log.
        let mut named: Vec<(u32, &'static str)> = Vec::new();
        let mut said_nothing_of_ours = false;
        // Whether each lock of ours has had its holder named this stall.
        let mut said_held = [false; crate::stall_watch::Lock::COUNT];
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let frame = crate::frame::current();
            if frame != previous_frame {
                previous_frame = frame;
                last_progress = Instant::now();
                reported = false;
                named.clear();
                said_nothing_of_ours = false;
                said_held = [false; crate::stall_watch::Lock::COUNT];
            }
            if frame == 0 || last_progress.elapsed() < crate::stall_watch::LIMIT {
                continue;
            }
            // Where the threads are, said once each: the title's frame thread
            // is one of them, since it reaches us through this queue.
            let stuck = crate::stall_watch::stuck(crate::stall_watch::LIMIT);
            for (thread, site, held) in stuck {
                if named.iter().any(|&(t, s)| t == thread && s == site) {
                    continue;
                }
                named.push((thread, site));
                tracing::warn!(
                    frame, thread, site, held_ms = held.as_millis() as u64,
                    "a thread has been in this site since before the frame counter stopped"
                );
            }
            // Who holds a lock of ours, said once each: a thread waiting for
            // one of them waits inside the holder's site, so the lines above
            // cannot name it. The site on the line is the one the holder was in
            // when it took the lock, which is where it still is.
            for lock in crate::stall_watch::Lock::ALL {
                let row = lock as usize;
                if std::mem::replace(&mut said_held[row], true)
                    && let Some((thread, site, held)) = crate::stall_watch::holder(lock)
                {
                    tracing::warn!(
                        frame,
                        thread,
                        site,
                        lock = lock.name(),
                        held_ms = held.as_millis() as u64,
                        "a lock of ours has been held since before the frame counter stopped"
                    );
                }
            }
            // Said only once a phase has had long enough to be over the limit
            // and still be running, so that it cannot contradict a site named
            // just after it.
            if !said_nothing_of_ours && named.is_empty() && last_progress.elapsed() >= Duration::from_secs(8) {
                said_nothing_of_ours = true;
                tracing::warn!(
                    frame,
                    "no thread of ours has stayed in one site of the frame path for two seconds: the title has not called us since the frame counter stopped"
                );
            }
            if reported || last_progress.elapsed() < Duration::from_secs(8) {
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
            let pending_writes_and_signals = PENDING.try_lock().ok().map(|pending| pending.entries.len());
            let blocked_queues = STATE.try_lock().ok().map(|state| {
                let waits = state.held.blocked(&read);
                let fences: Vec<_> = state.held.fence_waits().collect();
                (waits, fences)
            });
            tracing::warn!(
                frame, submit_phase = SUBMIT_PHASES[usize::from(SUBMIT_PHASE.load(Ordering::Relaxed))],
                submit_thread = SUBMIT_THREAD.load(Ordering::Relaxed),
                ?submit_jobs, ?presents, ?completion_last_owed_paying, ?pending_writes_and_signals,
                ?blocked_queues, enqueued = ENQUEUED_SEQ.load(Ordering::Acquire),
                committed = COMMITTED_SEQ.load(Ordering::Acquire), finished = FINISHED_SEQ.load(Ordering::Acquire),
                completed_serial = super::metal().map(|metal| metal.completed()),
                // What the detile would be waiting for, when the phase above
                // says it is in one: the staging chunks it allocates from
                // ((`free`, bytes, the most the pool keeps), `None` once a
                // detile holds the pool) and the larp changes it uploads
                // ((changes complete, handles kept), `None` once it holds
                // those).
                staging = ?super::texture::staging_pool(),
                viewed_textures = ?super::texture::viewed_count(),
                larp_backlog = ?super::larp_textures::backlog(),
                "native Metal queue state after eight seconds without a frame"
            );
        }
    });
}

/// A memory value the title's waits read. Counted (`READS`): it is a kernel
/// read of the title's memory, paid once per wait per pump, and the pump's
/// time after the pending search is what one of these costs.
fn read(address: u64, bytes: u8) -> Option<u64> {
    READS.fetch_add(1, Ordering::Relaxed);
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

/// The highest serial committed to each class of the title's queue, the port's
/// own uploads and detile copies included. A piece that ran on work still in the
/// air is ordered behind the last serial its signaller's class committed, which
/// every serial at or below it covers ([`asyncq::edge`]), and a fence `Signal`
/// is owed at the last serial of the class that signals it.
static LAST_SERIAL: asyncq::Committed = asyncq::Committed::new();

/// The serial of the last uploads or detile command buffer committed: the
/// port's own writes into the title's textures, which a piece on another
/// command queue would otherwise overtake.
static UPLOADS_SERIAL: AtomicU64 = AtomicU64::new(0);

/// The class of the title queue `queue` ([`asyncq`]), `queue` being a COM
/// queue object as [`Held`] keys its work: the compute queue's own class, else
/// the main queue's.
fn queue_class(queue: usize) -> u8 {
    asyncq::class(crate::queue::kind(queue))
}

/// `MIX_METAL_ASYNC_QUEUE=1`: the dependency a piece of `waiter`'s class must
/// state on the GPU, `from` naming the class of a fence `Signal` its readiness
/// took from work still in the air. Two things cross the port's own ordering:
///
/// - that `Signal`: the CPU let the piece run without the signaller
///   completing, so with one command queue only the commit order ordered the
///   two, and a second queue needs an event. Which serial: the last one
///   committed to the signaller's class, which covers the `Signal` because it
///   was committed before the CPU saw it;
/// - the port's own uploads and detiles (main queue work): a piece on another
///   class must not read a texture before the copies that made it.
///
/// Nothing when the switch is off, or when the waiter is the class that
/// signalled: its own chain orders that.
fn edge_for(waiter: u8, from: Option<u8>) -> (u8, u64) {
    if !asyncq::on() {
        return asyncq::NO_EDGE;
    }
    let mut edge = asyncq::NO_EDGE;
    if let Some(signaller) = from {
        let serial = LAST_SERIAL.last(signaller);
        edge = asyncq::edge(signaller, waiter, serial);
    }
    if waiter != asyncq::MAIN {
        let uploads = UPLOADS_SERIAL.load(Ordering::Acquire);
        let finished = super::metal().map_or(0, |m| m.finished()[usize::from(asyncq::MAIN)]);
        if uploads != 0 && finished < uploads {
            let e = asyncq::edge(asyncq::MAIN, waiter, uploads);
            if e.1 > edge.1 {
                edge = e;
            }
        }
    }
    edge
}

/// Memory reads by held work's waits since the last frame summary.
static READS: AtomicU64 = AtomicU64::new(0);

/// Segments the pump resolved afresh, and segments it submitted with the
/// addresses they recorded, since the last frame summary: the frame's cuts
/// line reads them as `resolved=` and `kept=`. Before the per-wrap epochs
/// (`MIX_METAL_FINE_EPOCHS`), any wrap change anywhere resolved every
/// segment recorded before it.
static RESOLVED_SEGS: AtomicU64 = AtomicU64::new(0);
static KEPT_SEGS: AtomicU64 = AtomicU64::new(0);

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } | SubmitJob::Refresh { seq, .. } => {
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
    let start = std::time::Instant::now();
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = {
            let _at = stall_watch::enter(Site::Flush);
            cv.wait(done).unwrap_or_else(|e| e.into_inner())
        };
    }
    crate::waitstats::note_flush(start.elapsed());
}

/// Pays what every finished serial owes outside any queue lock; returns whether
/// anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let done = m.finished();
    let ordered = order_completion();
    let committed = LAST_SERIAL.all();
    let finished = COMPLETION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_ready(done, committed, ordered);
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
    let mut snapshots = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
        snapshots.extend(seg.snapshots.iter().cloned());
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    // mac (`MIX_VISHAIR_PROBE`): the hair's visibility output as the GPU
    // left it, counted here and nowhere else - the one measurement that says
    // whether a pass wrote what its reader should see.
    for snapshot in &snapshots {
        let (nonzero, texels, mean) = snapshot.count();
        if snapshot.strand {
            // The raster path's own target, the buffer its reader classifies.
            crate::vishair::note_strand_snapshot(nonzero, texels, mean);
            // mac (`MIX_VISHAIR_PROBE`): and where its texels are, which a
            // whole-frame total cannot say - a head's crown is a few blocks of
            // this picture and a ponytail behind it is another few.
            if crate::vishair::on() {
                crate::vishair::note_strand_blocks(snapshot.blocks(), snapshot.width(), snapshot.height());
            }
        } else {
            crate::vishair::note_snapshot(nonzero, texels, mean);
        }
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

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
/// `at` is the caller, counted: which of the frame's pieces an `execute`, a
/// `Signal`, a fence `Wait`, a ready run or a paid completion gave is the
/// question a frame's command-buffer count is answered by ([`Cuts`]).
fn pump(s: &mut State, at: Cut) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    note(at as usize);
    // Every caller is marked, not only `execute()`: a `Signal`, a fence `Wait`
    // and the submit worker's own pump take the queue's state too, and a stall
    // in one of those has to name where it waits (stall_watch).
    let _at = stall_watch::enter(Site::Pump);
    let State { held, .. } = s;
    // `MIX_METAL_ASYNC_QUEUE=1`: the class of a fence `Signal` a queue's head
    // met from work still in the air, which the piece that runs next on that
    // queue must wait for on the GPU ([`edge_for`]). Per class: this pump walks
    // every one of the title's queues, and one queue's wait orders that queue's
    // piece alone.
    let inflight = asyncq::Inflight::default();
    let fence = |queue: usize, f: usize| {
        let value = pending_fence_value(f);
        if value > crate::fence::value(f as This) {
            inflight.note(queue_class(queue), crate::fence::signal_queue(f as This, value));
        }
        value
    };
    let submit_chunk = |items: Vec<(Arc<Segment>, bool)>, head: bool, queue: u8, wait: (u8, u64)| {
        let mut batch_words: Vec<u64> = Vec::new();
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        // Hold `BUILDING.read()` across the epoch check / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write()` before sampling `pending_token()`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        let _wrap_cache = super::memory::WrapCacheGuard::enter();
        for (segment, need_barrier) in items {
            o.writes.extend_from_slice(&segment.after);
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.push(super::Stream::BARRIER_WORD);
            }
            if has_commands {
                // Every texture this submission names goes back into the GPU's
                // residency set first if the copy cache had taken it out
                // (`MIX_METAL_TEXTURE_CACHE_MB`); the ones a draw reads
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
                // skip re-resolution when none of this segment's pinned wraps
                // was unmapped since recording (and no clipped root view saw an
                // adjacent wrap arrive): `segment.pins` already holds every wrap
                // resolved at recording time.
                let resolved = if super::memory::segment_valid(
                    &segment.pins,
                    segment.unmap_epoch,
                    segment.grow_epoch,
                ) {
                    KEPT_SEGS.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    RESOLVED_SEGS.fetch_add(1, Ordering::Relaxed);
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
        enqueue_submit(SubmitJob::Batch { seq: 0, head, queue, wait, words: batch_words, keep_bytes, owed: Box::new(o) });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `mix metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(Arc<Segment>, bool)>, queue: u8, wait: (u8, u64)| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        // `MIX_METAL_EARLY_COMMIT=1`: commit once the buffer holds this
        // many encoded segments or this much encode, whichever comes first.
        let early = crate::metal_early::cut();
        // `MIX_METAL_EARLY_COMMIT_FIRST_SEGS`: whether a burst's first buffer
        // is cut smaller than its body. Off, no chunk is a head and the
        // worker's merge is exactly as it was.
        let head_cut = early.and_then(|early| early.head_segs()).is_some();
        let mut chunk: Vec<(Arc<Segment>, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (mut max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if let Some(early) = early {
                max_segs = max_segs.min(early.segs);
                // `MIX_METAL_EARLY_COMMIT_FIRST_SEGS`: the burst's head is cut
                // smaller than its body, so the GPU starts on the burst without
                // waiting for the segments behind its first few.
                if first && let Some(head) = early.head_segs() {
                    max_segs = max_segs.min(head);
                }
            }
            // Nothing is encoded yet here, so the time budget is an estimate
            // from the rate the submit worker measured; with none measured yet
            // the segment budget alone cuts.
            let full = early
                .is_some_and(|early| early.full(non_empty, crate::metal_early::estimate_us(words, 0)));
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words || full) {
                submit_chunk(std::mem::take(&mut chunk), first && head_cut, queue, wait);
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
            submit_chunk(chunk, first && head_cut, queue, wait);
        }
    };
    let mut run = |queue: usize, segments: Vec<Arc<Segment>>| {
        // `MIX_METAL_STATS=1`: what each of the title's queues submits
        // (`asyncq`), which is what a second Metal command queue would carry.
        let class = queue_class(queue);
        asyncq::note(class, asyncq::Count::Pieces);
        asyncq::note_by(class, asyncq::Count::Segments, segments.len() as u64);
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        submit_batch(segments.into_iter().map(|s| (s, true)).collect(), class, edge_for(class, inflight.take(class)));
    };
    let mut run_joined = |queue: Option<usize>, segments: Vec<(Arc<Segment>, bool)>| {
        // A piece joined across queues is one command buffer, so it is main
        // queue work whatever queues made it up.
        let class = queue.map_or(asyncq::MAIN, queue_class);
        asyncq::note(class, asyncq::Count::Pieces);
        asyncq::note_by(class, asyncq::Count::Segments, segments.len() as u64);
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect(), class, edge_for(class, inflight.take(class)));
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
        crate::fence::note_submitted(f as This, value);
        let pending_id = record_pending(Vec::new(), vec![(f, value)]);
        // The class of the queue the `Signal` is behind (`signal()` noted it
        // when the title asked), which is what says when it is due.
        let queue = crate::fence::signal_queue(f as This, value);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id, queue });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&Arc<Segment>]| false;
    // What the pump did, for the frame's command-buffer census (`Cut`): the
    // pieces it gave and what it left held, which is what a frame's `cbs` is
    // made of.
    let done = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        // `MIX_METAL_ASYNC_QUEUE=1`: a joined piece is one command buffer, and
        // so one command queue, which is what the switch exists to avoid.
        joining: if asyncq::on() {
            None
        } else {
            Some(crate::hold::Joining {
                leaves: &leaves,
                pending_leaves: Some(&pending_leaves_check),
                can_join: &can_join,
                run: &mut run_joined,
            })
        },
    });
    for (queue, _) in &done.waited {
        asyncq::note(queue_class(*queue), asyncq::Count::Waited);
    }
    for (cut, count) in [
        (Cut::Pieces, done.pieces),
        (Cut::Segments, done.segments),
        (Cut::Splits, done.splits),
        (Cut::Crossed, done.crossed),
        (Cut::Met, done.met_by_piece),
        (Cut::Unknown, done.unknown),
        (Cut::BlockedMemory, done.blocked_memory),
        (Cut::BlockedFence, done.blocked_fence),
    ] {
        if count > 0 {
            CUT[cut as usize].fetch_add(u64::from(count), Ordering::Relaxed);
        }
    }
    // From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak):
    // work that stays held makes the completion thread test it often; what it
    // gave is `report_cuts`' `held_poll`.
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding {
        OWING.notify_one();
    }
    done.pieces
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
    let _at = stall_watch::enter(Site::Execute);
    // Pay completed GPU work first so `finish_downloads()` / `texback` writes
    // are visible to `sync_heaps()` and `upload_viewed()` on this same frame.
    let t0 = std::time::Instant::now();
    {
        let _at = stall_watch::enter(Site::Complete);
        complete();
    }
    let t1 = std::time::Instant::now();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    {
        let _at = stall_watch::enter(Site::DrainBitmap);
        super::pages::drain_bitmap();
    }
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    {
        let _at = stall_watch::enter(Site::SyncHeaps);
        crate::descriptor::sync_heaps();
    }
    let t2 = std::time::Instant::now();
    upload_viewed();
    let t3 = std::time::Instant::now();
    let mut s = {
        let _at = stall_watch::enter(Site::State);
        state()
    };
    let class = queue_class(queue as usize);
    for &list in lists {
        for segment in crate::list::metal::segments(list) {
            let waits = segment.waits.clone();
            asyncq::note_by(class, asyncq::Count::ValueWaits, waits.len() as u64);
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    {
        let _at = stall_watch::enter(Site::Pump);
        pump(&mut s, Cut::Execute);
    }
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
/// CPU time in the frame's detile
/// (`MIX_METAL_ASYNC_UPLOAD=1`, `MIX_DETILE_EARLY=1`), wherever it ran.
static UPLOAD_JOB_NS: AtomicU64 = AtomicU64::new(0);
/// CPU time the submit worker's [`SubmitJob::Refresh`] job spent on the frame's
/// detile: all of it when it makes the copies itself, the wait for the detile
/// thread when that thread made them. The frame line's `detile_wait_ms`.
static DETILE_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Command buffers committed to Metal's one queue, and the segments they
/// encoded, since the last frame summary: the frame line's buffers a frame and
/// segments a buffer, with and without `MIX_METAL_MERGE_BUFFERS`.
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

/// What cut a frame's work into pieces, and so into command buffers: the pump
/// that gave them, why it left a head behind, and what the submit worker did
/// with what was queued behind them.
///
/// A piece becomes one `SubmitJob::Batch` and one command buffer (the worker's
/// merge aside), so these are the reasons a frame has `cbs` buffers, counted
/// rather than inferred from the second-order counts the bridge already keeps
/// (`segs_per_buffer` says a buffer holds 4 segments; not why).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut {
    /// `execute()` gave a piece: an `ExecuteCommandLists` ended with work it
    /// could run.
    Execute,
    /// A title `Signal` pumped: work held behind it became runnable, or the
    /// signal itself was the only thing to do.
    Signal,
    /// A queue fence `Wait` pumped.
    Wait,
    /// `run_ready()` pumped (a present, a fence read).
    Ready,
    /// A paid completion pumped: a serial the GPU finished let held work run.
    Pay,
    /// The completion thread's idle re-check: a title store may have met a
    /// held head's wait.
    Store,
    /// Pieces given to the worker, and the segments in them.
    Pieces,
    Segments,
    /// Pieces the pump gave early because the next head could not join them.
    Splits,
    /// Segments that joined a piece of another queue's.
    Crossed,
    /// Waits a piece's own bottom-of-pipe writes met (so the head joined it
    /// behind a barrier instead of waiting for the GPU).
    Met,
    /// Waits whose comparison is not known, taken as holding.
    Unknown,
    /// Heads left for a later pump because a wait they read does not hold in
    /// memory yet (the GPU writes it): a CPU round trip through the GPU.
    BlockedMemory,
    /// Heads left because a fence `Wait` is not there yet.
    BlockedFence,
    /// Fence `Signal`s queued to the worker.
    Signals,
    /// Batches the worker merged into the buffer it was about to commit
    /// (`MIX_METAL_EARLY_COMMIT` and the 56k-word cap aside).
    Merges,
}

/// The most [`Cut`], for the counters below.
const CUTS: usize = Cut::Merges as usize + 1;

/// [`Cut`] counters since the last frame summary, cleared when read.
static CUT: [AtomicU64; CUTS] = [const { AtomicU64::new(0) }; CUTS];

/// Counts one [`Cut`].
fn note(cut: usize) {
    CUT[cut].fetch_add(1, Ordering::Relaxed);
}

/// [`Cut`] counts since the last call, cleared when `clear`.
fn cut_counts(clear: bool) -> [u64; CUTS] {
    std::array::from_fn(|i| {
        if clear {
            CUT[i].swap(0, Ordering::Relaxed)
        } else {
            CUT[i].load(Ordering::Relaxed)
        }
    })
}

/// Prints the window's [`Cut`] counts per frame, `frames` of them: what a
/// frame's command buffers are made of. Nothing unless a piece was given.
pub(super) fn report_cuts(frame: u64, frames: f64) {
    let c = cut_counts(true);
    // Drained whatever else is printed, so a window with no pieces does not
    // carry its counts into the next one.
    let (searches, examined) = pending_writes::take_counted();
    let read = READS.swap(0, Ordering::Relaxed);
    // Misses `MIX_METAL_WRAP_MEMO` answered without `WRAPS`' read lock: what
    // the 16-slot ring did not, so the line's `wait_reads` are only the ones
    // that still walked the map.
    let memo = crate::wrap_memo::take_hits() as f64 / frames;
    // Wrap changes and what they forced: a segment re-resolves its title
    // addresses only when one of its own wraps went (or a wrap arrived where a
    // root view of it stopped), so `kept` against `segs` is the share the
    // per-wrap epochs spare, and `moves` is how often the old whole-epoch
    // compare would have re-resolved every one of them.
    let (unmaps, grows) = super::memory::take_epoch_notes();
    let resolved_segs = RESOLVED_SEGS.swap(0, Ordering::Relaxed);
    let kept_segs = KEPT_SEGS.swap(0, Ordering::Relaxed);
    // From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola
    // Shuliak): pieces the completion thread's held-work poll gave. It ran
    // every 50 ms before this, so a held head waited a tick; now 1 ms while
    // work is held, and what that gave is here (`store=` is how often it ran).
    let held_poll = POLL_RUNS.swap(0, Ordering::Relaxed) as f64 / frames;
    let at = |cut: Cut| c[cut as usize] as f64 / frames;
    if c[Cut::Pieces as usize] == 0 {
        return;
    }
    tracing::info!(
        frame,
        give = format_args!(
            "exec={:.1} sig={:.1} wait={:.1} ready={:.1} pay={:.1} store={:.1}",
            at(Cut::Execute),
            at(Cut::Signal),
            at(Cut::Wait),
            at(Cut::Ready),
            at(Cut::Pay),
            at(Cut::Store)
        ),
        pieces = format_args!("{:.1}", at(Cut::Pieces)),
        segs = format_args!("{:.1}", at(Cut::Segments)),
        splits = format_args!("{:.1}", at(Cut::Splits)),
        crossed = format_args!("{:.1}", at(Cut::Crossed)),
        met = format_args!("{:.1}", at(Cut::Met)),
        unknown = format_args!("{:.1}", at(Cut::Unknown)),
        blocked_memory = format_args!("{:.1}", at(Cut::BlockedMemory)),
        blocked_fence = format_args!("{:.1}", at(Cut::BlockedFence)),
        signals = format_args!("{:.1}", at(Cut::Signals)),
        merges = format_args!("{:.1}", at(Cut::Merges)),
        held_poll = format_args!("{held_poll:.1}"),
        // What deciding a held head's waits cost: one search of the writes the
        // GPU has not paid for each wait, and how many writes that search
        // looked at (before the page index, every pending write, every time).
        wait_search = format_args!(
            "{:.1} looks/{:.1} writes looked at",
            searches as f64 / frames,
            examined as f64 / frames
        ),
        wait_reads = format_args!("{:.1}", read as f64 / frames),
        memo = format_args!("{memo:.1}"),
        // Wrap removals and adjacent wraps a frame, and the segments they made
        // the pump resolve again: `resolved` + `kept` is the frame's `segs`.
        moves = format_args!(
            "unmap={:.1} grow={:.1} ({})",
            unmaps as f64 / frames,
            grows as f64 / frames,
            super::memory::epochs_mode()
        ),
        resolved = format_args!("{:.1}", resolved_segs as f64 / frames),
        kept = format_args!("{:.1}", kept_segs as f64 / frames),
        "metal cb cuts a frame: what gave each piece, and what it left held"
    );
}

/// Upload, completion, heap sync, queue pump, encode and reap CPU time
/// accumulated since the last summary. `UPLOAD_NS` is the render thread's
/// `upload_viewed()`; under `MIX_METAL_ASYNC_UPLOAD=1` and
/// `MIX_DETILE_EARLY=1` the detile's time is [`UPLOAD_JOB_NS`] off that
/// thread instead, so the two add up to what `upload_ms` used to be.
pub(super) fn phase_ns(clear: bool) -> [u64; 6] {
    [&UPLOAD_NS, &COMPLETE_NS, &SYNC_HEAPS_NS, &PUMP_NS, &ENCODE_NS, &REAP_NS].map(|counter| {
        if clear {
            counter.swap(0, Ordering::Relaxed)
        } else {
            counter.load(Ordering::Relaxed)
        }
    })
}

/// CPU time the submit worker spent detiling a frame's viewed textures
/// (`MIX_METAL_ASYNC_UPLOAD=1`, `MIX_DETILE_EARLY=1`), cleared when
/// `clear`.
pub(super) fn upload_job_ns(clear: bool) -> u64 {
    if clear {
        UPLOAD_JOB_NS.swap(0, Ordering::Relaxed)
    } else {
        UPLOAD_JOB_NS.load(Ordering::Relaxed)
    }
}

/// CPU time the submit worker spent on a frame's detile: making it, or waiting
/// for the detile thread that made it, cleared when `clear`.
pub(super) fn detile_wait_ns(clear: bool) -> u64 {
    if clear {
        DETILE_WAIT_NS.swap(0, Ordering::Relaxed)
    } else {
        DETILE_WAIT_NS.load(Ordering::Relaxed)
    }
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
/// Serializes `upload_viewed()` so a concurrent `execute()` thread waits until
/// the frame's uploads are on the submit queue before submitting its batch.
/// `MIX_METAL_ASYNC_UPLOAD=1` takes it on the submit worker instead, for
/// the frame's full refresh ([`crate::metal_async_upload`]): a job here, the
/// detile and its commit there. `MIX_DETILE_EARLY=1` takes it on the
/// detile thread: the job here, the detile there, its commit on the worker.
static UPLOAD_LOCK: Mutex<()> = Mutex::new(());

fn upload_viewed() {
    let _guard = {
        let _at = stall_watch::enter(Site::UploadLock);
        UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    };
    let _at = stall_watch::enter(Site::UploadViewed);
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
    // `MIX_METAL_TEXTURE_VIEWED_MIPS=1` (nothing without it): copies a
    // view asks finer mips of are made beside the old ones here, so that
    // their first upload is among this submission's, and those the GPU has
    // uploaded take the old ones' slots.
    super::texture::viewedmips::step(frame);
    let pending = super::texture::has_untried()
        || super::texture::has_material_polls()
        || super::texture::viewedmips::has_work()
        || super::larp_textures::pending();
    use crate::metal_async_upload::{self, Route};
    let route = metal_async_upload::route(full, pending, metal_async_upload::mode());
    if route == Route::Nothing {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    if let Route::Worker | Route::Early = route {
        // Detiled and committed in the queue's own order: the copies are
        // committed by the submit worker before the frame's batches, so
        // nothing enqueued after this job can reach the GPU first
        // (`crate::metal_async_upload`).
        //
        // `BUILDING.read()` across the enqueue, as `pump` holds it across its
        // own (`submit_chunk`): a deferred unmap takes `BUILDING.write()`
        // before it samples `pending_token()`, so it captures a token at or
        // after this job's, and cannot free the title's pages while the
        // detile's copy is still to read them. The detile below therefore
        // starts only after that token exists.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        // A frame the detile thread could not be handed stays the worker's, so
        // that the job ahead of the frame's batches is run, not waited on.
        let early = route == Route::Early && detile_thread();
        enqueue_submit(SubmitJob::Refresh { seq: 0, frame, early });
        if early {
            // `MIX_DETILE_EARLY=1`: the detile starts here, on a thread of
            // its own, so it runs while the worker is still committing what it
            // has and the worker's `Refresh` job only commits copies that are
            // already made.
            post_detile(frame);
        }
        return;
    }
    let started = std::time::Instant::now();
    let (uploads, staging) = collect_uploads(frame, full);
    UPLOAD_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: Box::new(uploads), staging });
}

/// A frame's detile made on a thread of its own (`MIX_DETILE_EARLY=1`):
/// the frames whose detile is to be made, in the order their `Refresh` jobs
/// were enqueued, and the copies each made, in the same order.
struct Detiles {
    wanted: VecDeque<u64>,
    made: VecDeque<(u64, super::Stream, Vec<super::texture::Staging>)>,
}
static DETILES: Mutex<Detiles> = Mutex::new(Detiles { wanted: VecDeque::new(), made: VecDeque::new() });
/// Wakes the detile thread when a frame is wanted and the submit worker when
/// one is made. One condition variable for both, notified with `notify_all`
/// so that neither can be the one whose wake-up is lost.
static DETILES_CV: Condvar = Condvar::new();
/// Detiles the detile thread panicked out of, so the panic is said once and
/// counted rather than logged on every frame.
static DETILE_PANICS: AtomicU64 = AtomicU64::new(0);

/// Starts the detile thread, once, and says whether it runs. A thread that
/// could not be started is not an error to hide: every frame it was handed
/// would be a frame the submit worker waited for for ever, so the caller keeps
/// the copies on the worker instead ([`Mode::Worker`]'s path).
///
/// [`Mode::Worker`]: crate::metal_async_upload::Mode::Worker
fn detile_thread() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("mix metal detile".into()).spawn(|| {
            mix_core::thread_qos::mark(mix_core::thread_qos::Role::Frame);
            loop {
                let frame = {
                    let mut d = DETILES.lock().unwrap_or_else(|e| e.into_inner());
                    while d.wanted.is_empty() {
                        d = DETILES_CV.wait(d).unwrap_or_else(|e| e.into_inner());
                    }
                    d.wanted.pop_front().unwrap()
                };
                let started = std::time::Instant::now();
                let guard = {
                    let _lock = stall_watch::enter(Site::UploadLock);
                    UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner())
                };
                let made = {
                    let _detile = stall_watch::enter(Site::Detile);
                    // A detile that panics must not take the frame's copies with
                    // it: the submit worker is waiting on this queue and would
                    // wait for ever. It gets an empty result, so the frame keeps
                    // the pictures it had, once, with the panic said out loud.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        collect_uploads(frame, true)
                    }))
                    .unwrap_or_else(|_| {
                        if DETILE_PANICS.fetch_add(1, Ordering::Relaxed) == 0 {
                            tracing::error!(
                                frame,
                                "metal detile: the detile thread panicked; the frame's copies are skipped"
                            );
                        }
                        (super::Stream::default(), Vec::new())
                    })
                };
                drop(guard);
                // The detile's own CPU time, wherever it ran: this plus the
                // render thread's `UPLOAD_NS` is what `upload_ms` used to be.
                UPLOAD_JOB_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let mut d = DETILES.lock().unwrap_or_else(|e| e.into_inner());
                let (stream, staging) = made;
                d.made.push_back((frame, stream, staging));
                DETILES_CV.notify_all();
            }
        });
        match spawned {
            Ok(_) => true,
            Err(e) => {
                tracing::error!(
                    ?e,
                    "metal detile: the detile thread did not start; the frame's copies stay on the submit worker"
                );
                false
            }
        }
    })
}

/// Hands frame `frame`'s detile to the detile thread. Called with the
/// `Refresh` job already enqueued and only when [`detile_thread`] says it runs:
/// the job's token is what keeps the title's pages until the copy has run, so
/// the read must not start before it exists.
fn post_detile(frame: u64) {
    DETILES.lock().unwrap_or_else(|e| e.into_inner()).wanted.push_back(frame);
    DETILES_CV.notify_all();
}

/// The copies the detile thread made for `frame`, waiting for them while it is
/// still on them. `None` when it holds nothing for this frame, so that the
/// caller makes them itself: the queue's order is what makes the copies safe,
/// and it must not depend on the thread having taken the job.
fn take_detile(frame: u64) -> Option<(super::Stream, Vec<super::texture::Staging>)> {
    use crate::metal_async_upload::Front;
    let _wait = stall_watch::enter(Site::DetileWait);
    let mut d = DETILES.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match crate::metal_async_upload::front(d.made.front().map(|&(f, _, _)| f), frame) {
            Front::Nothing => d = DETILES_CV.wait(d).unwrap_or_else(|e| e.into_inner()),
            Front::Its => {
                let (_, stream, staging) = d.made.pop_front().unwrap();
                return Some((stream, staging));
            }
            Front::Later => return None,
            // Its job will never come back for it, so its copies would never be
            // committed: they go with the stream.
            Front::Older => {
                d.made.pop_front();
            }
        }
    }
}

/// mac: a change of larp's streamed handles landed between two refreshes
/// (`MIX_LARP_STREAM_AHEAD=1`, `larp_textures::stream_ahead`): its drain runs
/// now, on the thread that landed it, instead of at the frame's next refresh.
///
/// This is what `queue::upload_viewed` does for a mid-frame `sync_heaps` upload,
/// on the same lock and through the same job: the copies it records are
/// committed in `SUBMIT`'s order like every other buffer, so a batch enqueued
/// before them cannot run after, and the copies read bytes of ours (the handle's
/// staging), not title pages. Only the drain runs, not the frame's own refresh:
/// `refresh_untried` and the frame's textures are not this thread's business.
///
/// The budget is the frame's, not this thread's: `larp_textures::hand_over` is
/// the frame's own `drain`, with the frame's `Slot` and the frame's `Room`, so a
/// frame detiles no more than it did and the render thread is not asked for
/// anything new --- it waits for `UPLOAD_LOCK`, as it already does for another
/// thread's mid-frame upload, and only for what the frame's budget already
/// allowed.
pub(super) fn ahead() {
    if super::metal().is_none() || !super::larp_textures::pending() {
        return;
    }
    let _guard = {
        let _at = stall_watch::enter(Site::UploadLock);
        UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    };
    let _at = stall_watch::enter(Site::UploadViewed);
    let frame = crate::frame::current();
    let mut uploads = super::Stream::default();
    let staging = super::larp_textures::hand_over(&mut uploads, frame);
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: Box::new(uploads), staging });
}

/// The uploads frame `frame`'s viewed textures need, detiled into a stream of
/// their own, and the staging memory to keep until the GPU has run it: the
/// whole refresh when `full`, else what a mid-frame `sync_heaps` queued since.
/// Runs on the render thread, or on the submit worker under
/// `MIX_METAL_ASYNC_UPLOAD=1`, so nothing here may assume either: it
/// takes only the locks it took before, which is the point of `UPLOAD_LOCK`.
fn collect_uploads(frame: u64, full: bool) -> (super::Stream, Vec<super::texture::Staging>) {
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    staging.extend(super::texture::viewedmips::uploads(frame, &mut uploads));
    staging.extend(super::texture::refresh_materials(&mut uploads));
    // mac: textures of larp's handles whose change completed (MIX_LARP_MIPS),
    // timed apart on the frame line's `upload_parts_ms` because its fill is not
    // a detile of the frame's textures and does not scale with them.
    let larp = std::time::Instant::now();
    staging.extend(super::larp_textures::drain(&mut uploads, frame));
    crate::upload_parts::add(crate::upload_parts::Part::Larp, larp.elapsed());
    if full {
        // `MIX_METAL_TEXTURE_VERIFY=<n>` (nothing without it): after the
        // frame's own check, so that what it finds differing is what that
        // check left.
        staging.extend(super::texture::verify::run(frame, &mut uploads));
    }
    (uploads, staging)
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    crate::fence::note_submitted(fence, value);
    let mut s = state();
    note(Cut::Signals as usize);
    crate::fence::note_signal_queue(fence, value, queue_class(queue as usize));
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s, Cut::Signal);
    } else {
        let pending_id = record_pending(Vec::new(), vec![(fence as usize, value)]);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id, queue: queue_class(queue as usize) });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let class = queue_class(queue as usize);
    asyncq::note(class, asyncq::Count::FenceWaits);
    // A `Wait` for a value another class signals: with one command queue the
    // commit order is what orders it. Where an in-flight Signal meets it the
    // CPU did not even wait for the signaller, so nothing but that order did
    // (`pending_fence_value`, below).
    let signaller = crate::fence::signal_queue(fence, value);
    if asyncq::crosses(signaller, class) {
        asyncq::note(signaller, asyncq::Count::FenceCross);
        if pending_fence_value(fence as usize) >= value {
            asyncq::note(signaller, asyncq::Count::FenceInFlight);
        }
    }
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s, Cut::Wait);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s, Cut::Ready);
}

// From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak):
// [`run_ready`]'s pump unless another thread is at it (a title polling a
// fence's value).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s, Cut::Ready);
    }
}

// From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak).
/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: This, segment: Arc<Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    asyncq::note_by(queue_class(queue as usize), asyncq::Count::ValueWaits, waits.len() as u64);
    s.held.push(queue as usize, Item::Segment(segment, waits));
    pump(&mut s, Cut::Execute);
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: This) -> bool {
    state().held.holds_work(queue as usize)
}

/// Whether any queue holds work, which is what `crate::queue::pump_held` asks
/// before it pumps this queue instead of the D3D12 list (`MIX_GPU` names a
/// backend; a process can have this one's bridge loaded without the switch).
pub(crate) fn any_held() -> bool {
    !state().held.is_empty()
}

/// Parallel command-buffer encode worker count (`MIX_METAL_ENCODE_WORKERS`,
/// default 1: inline on the submit thread with 56k-word batching; set 2..6 to
/// opt into parallel encoding).
fn encode_workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("MIX_METAL_ENCODE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .min(6);
        if n > 1 {
            tracing::info!(workers = n, "metal: parallel command-buffer encode workers (MIX_METAL_ENCODE_WORKERS)");
        }
        n
    })
}

enum EncodeJob {
    Batch {
        cb_handle: u64,
        serial: u64,
        /// The class of the title queue the piece came from ([`asyncq`]).
        queue: u8,
        /// The dependency it states ([`SubmitJob::Batch::wait`]).
        wait: (u8, u64),
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
    },
    Uploads {
        cb_handle: u64,
        serial: u64,
        /// Boxed, as [`SubmitJob::Uploads`] has it: a `Stream` is 688 bytes,
        /// which would otherwise be the size of every job in the pool.
        stream: Box<super::Stream>,
    },
}

struct EncodePoolState {
    queue: VecDeque<EncodeJob>,
    in_flight: usize,
}

static ENCODE_POOL: Mutex<EncodePoolState> = Mutex::new(EncodePoolState { queue: VecDeque::new(), in_flight: 0 });
static ENCODE_WORK_CV: Condvar = Condvar::new();
static ENCODE_DONE_CV: Condvar = Condvar::new();
const MAX_IN_FLIGHT_ENCODES: usize = 8;

fn dispatch_encode(job: EncodeJob) {
    let mut st = ENCODE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    while st.in_flight >= MAX_IN_FLIGHT_ENCODES {
        st = ENCODE_DONE_CV.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.in_flight += 1;
    st.queue.push_back(job);
    ENCODE_WORK_CV.notify_one();
}

fn drain_encodes() {
    let mut st = ENCODE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    while st.in_flight > 0 {
        st = ENCODE_DONE_CV.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

/// Starts, once, the dedicated Metal submit coordinator, parallel encode workers,
/// and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        trace_stalls();
        if crate::wrap_memo::on() {
            tracing::info!(
                "MIX_METAL_WRAP_MEMO=1: the title addresses that find no wrap are kept by address \
                 for a batch, so a segment's re-resolution does not take `WRAPS`' read lock for each \
                 of them; the cb-cuts line counts the ones it answered as `memo=`"
            );
        }
        let n_enc = if sync() { 1 } else { encode_workers() };
        if n_enc > 1 {
            for wid in 0..n_enc {
                let _ = std::thread::Builder::new().name(format!("mix metal enc {wid}")).spawn(|| {
                    mix_core::thread_qos::mark(mix_core::thread_qos::Role::Frame);
                    let Some(m) = super::metal() else { return };
                    loop {
                        let job = {
                            let mut st = ENCODE_POOL.lock().unwrap_or_else(|e| e.into_inner());
                            while st.queue.is_empty() {
                                st = ENCODE_WORK_CV.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            st.queue.pop_front().unwrap()
                        };
                        let enc_t0 = std::time::Instant::now();
                        match job {
                            EncodeJob::Batch { cb_handle, serial, queue, wait, words, keep_bytes } => {
                                if let Err(bad) = m.submit_words_enqueued_on(&words, cb_handle, serial, queue, wait)
                                    && STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0
                                {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                drop(keep_bytes);
                            }
                            EncodeJob::Uploads { cb_handle, serial, mut stream } => {
                                let words = stream.sealed();
                                // A prelude's own small stream: the same
                                // decision as a batch's (`crate::encfence`).
                                crate::encfence::annotate(words);
                                // Uploads and detiles are the main queue's work
                                // ([`upload_viewed`]): never a class of their own.
                                if let Err(bad) = m.submit_words_enqueued(words, cb_handle, serial)
                                    && STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0
                                {
                                    tracing::error!(word = bad, "metal: an upload stream did not decode");
                                }
                            }
                        }
                        ENCODE_NS.fetch_add(enc_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        let mut st = ENCODE_POOL.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = st.in_flight.saturating_sub(1);
                        ENCODE_DONE_CV.notify_all();
                    }
                });
            }
        }
        let _ = std::thread::Builder::new().name("mix metal submit".into()).spawn(move || {
            mix_core::thread_qos::mark(mix_core::thread_qos::Role::Frame);
            SUBMIT_THREAD.store(stall_watch::thread(), Ordering::Relaxed);
            // The one thread that is not the title's: its sites are the
            // encode, the commit and the detile (`stall_watch::report`).
            stall_watch::note_worker();
            let Some(m) = super::metal() else { return };
            let parallel = n_enc > 1;
            let max_merged_words: usize = if parallel { 6_000 } else { 56_000 };
            let recheck = crate::switch::on("MIX_METAL_SUBMIT_RECHECK");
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
                            if matches!(q.front(), Some(SubmitJob::Batch { words, queue: asyncq::MAIN, .. }) if !words.is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, head: _, queue, wait, words, keep_bytes, mut owed }) = q.pop_front() else {
                                unreachable!()
                            };
                            let up = stream.sealed();
                            let mut combined = Vec::with_capacity(up.len() + 1 + words.len());
                            combined.extend_from_slice(up);
                            combined.push(super::Stream::BARRIER_WORD);
                            combined.extend_from_slice(&words);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), head: false, queue, wait, words: combined, keep_bytes, owed }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, head, queue, wait: _, ref mut words, ref mut keep_bytes, ref mut owed } = job
                        && !words.is_empty()
                    {
                        // `MIX_METAL_EARLY_COMMIT=1`: stop merging into a
                        // buffer that already holds its encoded segments or its
                        // encode time, or the small chunks `submit_batch` cut
                        // are made large again here, in front of the commit.
                        // A burst's head is never merged into at all: it was cut
                        // small so the GPU starts on the burst, and merging the
                        // next buffer into it is exactly what that cut undoes.
                        let early = crate::metal_early::cut();
                        let mut full = head || early.is_some_and(|early| {
                            early.full(owed.segments.len(), crate::metal_early::estimate_us(words.len(), 0))
                        });
                        // A queued `Batch` is merged into this one, up to the
                        // word cap and the early cut, with a barrier word
                        // between the two pieces' segments.
                        loop {
                            if full {
                                break;
                            }
                            if matches!(
                                q.front(),
                                Some(SubmitJob::Batch { words: next, queue: next_queue, .. })
                                    if *next_queue == queue
                                        && !next.is_empty()
                                        && words.len() + next.len() <= max_merged_words
                            ) {
                                let Some(SubmitJob::Batch { seq: next_seq, head: _, queue: _, wait: _, words: next_words, keep_bytes: next_keep, owed: next_owed }) =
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
                                note(Cut::Merges as usize);
                                full = early.is_some_and(|early| {
                                    early.full(owed.segments.len(), crate::metal_early::estimate_us(words.len(), 0))
                                });
                                continue;
                            }
                            // A `Signal` or any other job in front keeps its
                            // place: this buffer is committed first.
                            break;
                        }
                        // Which encoders this buffer may start without waiting
                        // for the one before them (`MIX_METAL_ENCODER_FENCES=deps`,
                        // `crate::encfence`). The words are the whole buffer —
                        // every segment's, every prelude's — so the decision
                        // sees one encoder chain, and it is made here because
                        // this is the last place that holds them.
                        crate::encfence::annotate(words);
                    }
                    // Nothing is queued behind it, so it becomes a command
                    // buffer of its own (`MIX_METAL_WAIT_STATS`).
                    if q.is_empty()
                        && matches!(job, SubmitJob::Batch { ref words, .. } if !words.is_empty())
                    {
                        crate::waitstats::note_empty_queue_submit();
                    }
                    job
                };
                SUBMIT_PHASE.store(job.phase(), Ordering::Relaxed);
                match job {
                    SubmitJob::Batch { seq, head: _, queue, wait, words, keep_bytes, owed } => {
                        if words.is_empty() {
                            let ordered = order_completion();
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let mut owed = *owed;
                                // No serial of its own: the frame's last commit,
                                // which no class owns ([`asyncq::ANY`]).
                                owed.queue = asyncq::ANY;
                                let p = if c.take_immediate(m.finished(), LAST_SERIAL.all(), ordered, asyncq::ANY) {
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
                                pump(&mut s, Cut::Pay);
                            }
                            continue;
                        }
                        if parallel && let Some((cb_handle, serial)) = m.begin_submit_on(queue, wait) {
                            for (index, segment) in owed.segments.iter().enumerate() {
                                if segment.preskin_trace_id != 0 {
                                    tracing::info!(seq, serial, index, segment = segment.preskin_trace_id,
                                        barriers = ?segment.stream.barrier_words(), "metal submitted pre-skin trace segment");
                                }
                            }
                            let mut owed = *owed;
                            {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                c.last = c.last.max(serial);
                                owed.serial = serial;
                                owed.queue = queue;
                                owe(&mut c.owed, serial, owed);
                                OWING.notify_one();
                            }
                            LAST_SERIAL.note(queue, serial);
                            record_committed_token(seq, serial);
                            dispatch_encode(EncodeJob::Batch { cb_handle, serial, queue, wait, words, keep_bytes });
                            continue;
                        }
                        let enc_t0 = std::time::Instant::now();
                        let _enc = stall_watch::enter(Site::Encode);
                        let res = m.submit_words(&words, queue, wait);
                        drop(_enc);
                        let encoded_ns = enc_t0.elapsed().as_nanos() as u64;
                        ENCODE_NS.fetch_add(encoded_ns, Ordering::Relaxed);
                        // The rate `MIX_METAL_EARLY_COMMIT` estimates the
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
                        let _commit = stall_watch::enter(Site::Commit);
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
                            // A serial this buffer did not get is the frame's
                            // last commit ([`asyncq::ANY`]).
                            owed.queue = if serial.is_some() { queue } else { asyncq::ANY };
                            owe(&mut c.owed, s, *owed);
                            OWING.notify_one();
                            s
                        };
                        if serial.is_some() {
                            LAST_SERIAL.note(queue, s);
                        }
                        record_committed_token(seq, s);
                        drop(_commit);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        if parallel && let Some((cb_handle, serial)) = m.begin_submit() {
                            UPLOADS_SERIAL.store(serial, Ordering::Release);
                            // Main queue work as any other: a fence `Signal` is
                            // owed at it ([`asyncq::Committed`]).
                            LAST_SERIAL.note(asyncq::MAIN, serial);
                            {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                c.last = c.last.max(serial);
                                owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                OWING.notify_one();
                            }
                            record_committed_token(seq, serial);
                            dispatch_encode(EncodeJob::Uploads { cb_handle, serial, stream });
                            continue;
                        }
                        let enc_t0 = std::time::Instant::now();
                        let _enc = stall_watch::enter(Site::Encode);
                        let res = m.submit(&mut stream);
                        drop(_enc);
                        ENCODE_NS.fetch_add(enc_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if let Ok(serial) = res {
                            BUFFERS.fetch_add(1, Ordering::Relaxed);
                            UPLOADS_SERIAL.store(serial, Ordering::Release);
                            LAST_SERIAL.note(asyncq::MAIN, serial);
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
                    SubmitJob::Refresh { seq, frame, early } => {
                        // `MIX_METAL_ASYNC_UPLOAD=1`: the frame's detile,
                        // run and committed here so that nothing enqueued
                        // behind this job -- the frame's batches above all --
                        // can reach the GPU before the copies its draws read
                        // (`crate::metal_async_upload`). Under
                        // `MIX_DETILE_EARLY=1` the detile thread made them
                        // already, and what is left here is committing them.
                        let job_t0 = std::time::Instant::now();
                        let made = if early { take_detile(frame) } else { None };
                        let (mut stream, staging) = match made {
                            Some(made) => made,
                            None => {
                                let _guard = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                                let _detile = stall_watch::enter(Site::Detile);
                                let made = collect_uploads(frame, true);
                                UPLOAD_JOB_NS.fetch_add(job_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                made
                            }
                        };
                        // What the frame's detile cost this thread: all of it
                        // when it made the copies, the wait for them when the
                        // detile thread did. (`UPLOAD_JOB_NS` is the making
                        // alone, counted above where the copies are made;
                        // `MIX_DETILE_EARLY=1`'s wait is not detiling.)
                        DETILE_WAIT_NS.fetch_add(job_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        // The frame's uploads are the first work the queue
                        // holds, so a parallel encoder may take the commit
                        // itself, as `SubmitJob::Uploads` does.
                        if parallel && !stream.is_empty() && let Some((cb_handle, serial)) = m.begin_submit() {
                            BUFFERS.fetch_add(1, Ordering::Relaxed);
                            // The detile's copies are the port's own writes
                            // into the title's textures: a piece on another
                            // command queue must wait for them
                            // (`MIX_METAL_ASYNC_QUEUE=1`, [`edge_for`]).
                            UPLOADS_SERIAL.store(serial, Ordering::Release);
                            // Main queue work as any other: a fence `Signal` is
                            // owed at it ([`asyncq::Committed`]).
                            LAST_SERIAL.note(asyncq::MAIN, serial);
                            {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                c.last = c.last.max(serial);
                                owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                OWING.notify_one();
                            }
                            record_committed_token(seq, serial);
                            dispatch_encode(EncodeJob::Uploads { cb_handle, serial, stream: Box::new(stream) });
                            continue;
                        }
                        let enc_t0 = std::time::Instant::now();
                        let _enc = stall_watch::enter(Site::Encode);
                        let res = if stream.is_empty() {
                            None
                        } else {
                            Some(m.submit(&mut stream))
                        };
                        drop(_enc);
                        ENCODE_NS.fetch_add(enc_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        let _commit = stall_watch::enter(Site::Commit);
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Some(Ok(serial)) => {
                                    BUFFERS.fetch_add(1, Ordering::Relaxed);
                                    // As above: the detile's copies.
                                    UPLOADS_SERIAL.store(serial, Ordering::Release);
                                    LAST_SERIAL.note(asyncq::MAIN, serial);
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                // Nothing to upload, or a stream that did not
                                // decode: this job's token is the frame's
                                // last commit, as an empty batch's is.
                                _ => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                        drop(_commit);
                    }
                    SubmitJob::Signal { fence, value, pending_id, queue } => {
                        let ordered = order_completion();
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            // Due once the class that signals it has run the
                            // work it is behind: its own last serial, or the
                            // frame's last commit if it has none
                            // ([`asyncq::ANY`]). With one command queue
                            // `LAST_SERIAL` records every commit on the main
                            // queue, the port's own uploads and detiles
                            // included, so this is the frame's last commit of
                            // any class, which is what main paid it at.
                            let committed = LAST_SERIAL.last(queue);
                            let (last, class) =
                                if committed == 0 { (c.last, asyncq::ANY) } else { (committed, queue) };
                            if c.take_immediate(m.finished(), LAST_SERIAL.all(), ordered, class) {
                                true
                            } else {
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        queue: class,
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
                        if parallel {
                            drain_encodes();
                        }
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
                        if parallel {
                            drain_encodes();
                        }
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("mix metal completion".into()).spawn(|| {
            mix_core::thread_qos::mark(mix_core::thread_qos::Role::Frame);
            let Some(m) = super::metal() else { return };
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() || c.paying {
                        // From macbox-gdk 73e1d67 (GPL-3.0-or-later;
                        // (c) 0xjohnny, Mykola Shuliak): held work is tested
                        // every `HELD_POLL` (1 ms), not on the 50 ms idle
                        // tick, so a wait a title store or a CPU Signal meets
                        // does not leave the GPU idle until that tick.
                        let poll = if HOLDING.load(Ordering::Relaxed) { *HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && !c.paying {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state().filter(|s| !s.held.is_empty()) {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s, Cut::Store)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    // A borrowed serial ([`asyncq::ANY`]) is released by
                    // whichever queue committed it, so its event is the main
                    // queue's and `complete()` tests both watermarks.
                    c.owed.front().map_or((0, asyncq::MAIN), |(serial, owed)| {
                        (*serial, if owed.queue == asyncq::ANY { asyncq::MAIN } else { owed.queue })
                    })
                };
                // Each class of the title's queue has its own completion event:
                // a serial is carried by the queue it was committed to.
                m.wait_on(next.0, next.1, Duration::from_millis(100));
                if complete() {
                    let mut s = state();
                    pump(&mut s, Cut::Pay);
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

/// Empty batches and fence signals may pay immediately only once the GPU has
/// reached `last` on the class the entry belongs to - its own queue's watermark,
/// not the slower queue's: `settled` takes the lower of the two, which is below
/// `last` the moment the two classes straddle, so every empty batch and every
/// fence signal would wait for the completion thread's poll instead of paying
/// inline as main paid them - and no earlier serial's writes/signals are still
/// queued in `owed` waiting for the completion thread to pay them.
fn can_pay_immediately(
    owed: &VecDeque<(u64, Owed)>,
    finished: [u64; asyncq::CLASSES],
    committed: [u64; asyncq::CLASSES],
    last: u64,
    class: u8,
) -> bool {
    owed.is_empty() && asyncq::finished_at(finished, committed, asyncq::settled_class(class), last)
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
        assert!(can_pay_immediately(&owed, [5, 0], [5, 0], 5, asyncq::MAIN));
        assert!(!can_pay_immediately(&owed, [4, 0], [4, 0], 5, asyncq::MAIN));

        // Even once GPU completed >= last, queued unpaid writes/signals must go first.
        owe(&mut owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!can_pay_immediately(&owed, [5, 0], [5, 0], 5, asyncq::MAIN));
        assert!(!can_pay_immediately(&owed, [99, 0], [99, 0], 5, asyncq::MAIN));

        owed.pop_front();
        assert!(can_pay_immediately(&owed, [5, 0], [5, 0], 5, asyncq::MAIN));
    }

    /// An empty batch or a fence `Signal` pays inline when the class it belongs
    /// to reached the serial: the other class's newer watermark says nothing
    /// about it, and the lower of the two would never reach it.
    #[test]
    fn an_entry_pays_on_its_own_class_watermark() {
        let owed = VecDeque::new();
        assert!(can_pay_immediately(&owed, [100, 99], [100, 99], 100, asyncq::MAIN));
        assert!(
            can_pay_immediately(&owed, [100, 99], [100, 99], 100, asyncq::COMPUTE),
            "one command queue: the main queue's watermark is the compute queue's"
        );
        assert!(!can_pay_immediately(&owed, [98, 101], [98, 101], 100, asyncq::MAIN));
    }

    #[test]
    fn ordered_completion_waits_for_a_caller_applying_earlier_entries() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(&mut c.owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        let first = c.take_ready([5, 0], [5, 0], true);
        assert_eq!(first[0].signals, [(1, 10)]);
        assert!(c.owed.is_empty() && c.paying);
        assert!(!c.take_immediate([5, 0], [5, 0], true, asyncq::MAIN));

        owe(&mut c.owed, 6, Owed { signals: vec![(1, 20)], ..Default::default() });
        assert!(c.take_ready([6, 0], [6, 0], true).is_empty());
        c.paying = false;
        let next = c.take_ready([6, 0], [6, 0], true);
        assert_eq!(next[0].signals, [(1, 20)]);
    }

    /// `MIX_METAL_ASYNC_QUEUE=1`: an entry of the compute queue's is not paid
    /// when the main queue's watermark passes its serial, and it holds the
    /// main queue's entries behind it until it is.
    #[test]
    fn a_compute_entry_waits_for_the_compute_watermark() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(
            &mut c.owed,
            7,
            Owed { queue: crate::asyncq::COMPUTE, signals: vec![(1, 7)], ..Default::default() },
        );
        owe(&mut c.owed, 9, Owed { signals: vec![(1, 9)], ..Default::default() });
        // The main queue has finished 9; the compute queue has finished nothing.
        assert!(c.take_ready([9, 0], [9, 0], true).is_empty());
        // The compute queue reaching 7 pays it, and then the main entry behind
        // it, which was finished already.
        let paid = c.take_ready([9, 7], [9, 7], true);
        assert_eq!(paid.len(), 2);
        assert_eq!(paid[0].signals, [(1, 7)]);
        assert_eq!(paid[1].signals, [(1, 9)]);
    }

    /// The frame's last commit, borrowed by an entry that has no serial of its
    /// own, is paid by what every class finished: with one command queue that is
    /// the main queue's watermark alone, as main paid it.
    #[test]
    fn a_borrowed_serial_waits_for_the_frame_not_for_one_class() {
        let entry = || Owed { queue: asyncq::ANY, signals: vec![(1, 50)], ..Default::default() };
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(&mut c.owed, 50, entry());
        assert_eq!(c.take_ready([60, 0], [60, 0], true).len(), 1);
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(&mut c.owed, 50, entry());
        assert!(c.take_ready([49, 0], [49, 0], true).is_empty(), "the main queue has not reached it");
    }

    /// A main queue entry is not held up by the compute queue's watermark: its
    /// own class is what pays it.
    #[test]
    fn a_main_entry_is_paid_by_the_main_watermark_alone() {
        let mut c = CompletionState { owed: VecDeque::new(), last: 0, paying: false };
        owe(&mut c.owed, 4, Owed { signals: vec![(1, 4)], ..Default::default() });
        assert_eq!(c.take_ready([4, 0], [4, 0], true).len(), 1);
    }
}
