//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and Grand
//! Theft Auto VI's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Passes over the screen have workers and a longer wait of their own (see
//! [`screen`], from Belobug 18e57db): the title fills its lighting tables
//! with such draws once, at the world's first frame.
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::screen;
use super::small;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`VICTORY_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `VICTORY_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// Its place in an earlier run's order of first use, if it was started
    /// early (mac, `VICTORY_PIPELINE_FIRST_USE_ORDER`); `usize::MAX`: none.
    place: AtomicUsize,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            place: AtomicUsize::new(usize::MAX),
        }
    }

    /// Translates its shaders unless it is made already: what a translator
    /// does ahead of the workers (mac, [`super::ahead`]). A shader another
    /// thread is translating is waited for.
    pub(super) fn translate(&self) {
        if self.made.get().is_some() {
            return;
        }
        for s in &self.shaders {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.translated().is_some()))
                .is_err()
            {
                tracing::error!(shader = ?s, "a shader's translation ahead of its pipeline panicked");
            }
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `VICTORY_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const BUDGET: Duration = Duration::from_millis(500);

/// Tighter per-frame wait budget for non-screen graphics pipelines (mesh,
/// material, particle, decal) during live gameplay (`frame >= 300`), so bursts
/// of new combat shaders compile in the background instead of stalling the
/// frame at 5 fps. Override with `VICTORY_GRAPHICS_BUDGET_MS`.
fn graphics_budget() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_GRAPHICS_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(25)
    }))
}

/// How many pipelines must a frame draw with for the first time before the
/// tight graphics budget stops applying to it (`VICTORY_GRAPHICS_BURST`, 0:
/// off). A cut's first frame brings a whole shot's materials at once, and the
/// 25 ms budget then drops most of their draws: at 8 to 20 fps the shot fills
/// in over the next frames instead, which reads as surfaces changing.
fn burst_threshold() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_GRAPHICS_BURST")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// Pipelines a draw or dispatch drew with for the first time in `frame`.
static FIRST_USES: AtomicU64 = AtomicU64::new(0);
/// The frame [`FIRST_USES`] counts for.
static FIRST_USES_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// A draw or dispatch with `p` for the first time: counts towards the frame's
/// burst, which decides the wait budget ([`burst_threshold`]).
fn note_first_use(frame: u64) -> u64 {
    if FIRST_USES_FRAME.swap(frame, Ordering::Relaxed) != frame {
        FIRST_USES.store(1, Ordering::Relaxed);
        return 1;
    }
    FIRST_USES.fetch_add(1, Ordering::Relaxed) + 1
}

/// The wait `p` may take while frame `frame` has budget left: [`BUDGET`], or
/// the tighter [`graphics_budget`] for a graphics pipeline once the title has
/// been playing a while (`frame >= 300`) and this frame is not a burst of
/// first uses (`burst`, 0: never a burst).
fn budget_for(graphics: bool, frame: u64, first_uses: u64, burst: u64) -> Duration {
    if graphics && frame >= 300 && (burst == 0 || first_uses < burst) {
        graphics_budget()
    } else {
        BUDGET
    }
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    if !p.used.swap(true, Ordering::Relaxed) {
        // Counted in either build: the frame's burst decides the budget.
        #[cfg(feature = "diagnostics")]
        let uses = note_first_use(crate::frame::current());
        #[cfg(not(feature = "diagnostics"))]
        note_first_use(crate::frame::current());
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, || uses.to_string());
    }
    if p.made.get().is_none() {
        start(p, true);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`VICTORY_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let _ = ready(p);
    let result = p.metal.get().and_then(Option::as_ref);
    if result.is_none() {
        note_metal_missing(p);
    }
    result
}

/// Optional evidence for late geometry: distinguish compilation still in
/// progress from intentional skips and permanent shader/pipeline failures.
/// Once per pipeline and reason, so a pending pipeline may later log failed.
fn note_metal_missing(p: &Pending) {
    use std::collections::HashSet;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_METAL_PIPELINE_MISS_LOG").is_ok_and(|v| v == "1")) {
        return;
    }
    let reason = if p.skipped_shader.is_some() {
        "intentionally skipped"
    } else if p.made.get().is_none() {
        "still compiling after wait budget"
    } else {
        "shader translation or Metal pipeline creation failed"
    };
    static SEEN: Mutex<Option<HashSet<(String, &'static str)>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(HashSet::new).insert((p.key.clone(), reason)) {
        tracing::info!(
            frame = crate::frame::current(), key = %p.key, shaders = ?p.shaders,
            reason, queued = waiting(), graphics = p.graphics.is_some(),
            "metal pipeline unavailable at draw or dispatch"
        );
    }
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::Relaxed);
    if first {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if p.made.get().is_none() && !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        // mac: made in the order an earlier run first drew with them.
        if super::ahead::first_use_order()
            && let Some(place) = super::library::early_place(&p.key)
        {
            p.place.store(place, Ordering::Relaxed);
        }
        start(p, false);
    }
}

/// Puts `p` in the queue `queue` (`now`: the one draws wait for): at its
/// end, or, among the pipelines started early and with
/// `VICTORY_PIPELINE_FIRST_USE_ORDER`, at its place in an earlier run's
/// order of first use (mac, [`super::ahead`]).
pub(super) fn put(queue: &mut VecDeque<Arc<Pending>>, p: Arc<Pending>, now: bool) {
    let place = p.place.load(Ordering::Relaxed);
    if now || place == usize::MAX {
        queue.push_back(p);
        return;
    }
    let at = super::ahead::slot(queue.len(), |i| queue[i].place.load(Ordering::Relaxed), place);
    queue.insert(at, p);
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    if p.screen && wait_long(p) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let budget = budget_for(
        p.graphics.is_some(),
        frame,
        FIRST_USES.load(Ordering::Relaxed),
        burst_threshold(),
    );
    let left = budget.saturating_sub(Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    WAITED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (on Metal [`small::limits`]: two thirds of the
/// logical processors, 2 to 12, and two for screen passes, fewer on a Mac under
/// 32 GB; half the logical processors, 2 to 8, on the D3D12 path), started on
/// first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            let n = if crate::metal::on() { small::limits().screen } else { screen::WORKERS };
            tracing::info!(
                workers = n,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            n
        } else if crate::metal::on() {
            small::limits().workers
        } else {
            std::thread::available_parallelism().map_or(2, |n| (n.get() * 2 / 3).clamp(2, 8))
        };
        let name = if p.screen { "victory-pipelines-screen" } else { "victory-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            WAITING.fetch_sub(1, Ordering::Relaxed);
            if p.screen {
                screen::made();
            }
        }
        return;
    }
    // mac: its shaders translated ahead of the workers, if the run has
    // translators (`VICTORY_TRANSLATE_WORKERS`).
    super::ahead::offer(&p, now);
    let (lock, work) = &QUEUES[kind];
    put(&mut lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)], p, now);
    work.notify_one();
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if kind == 0 || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry
        }
        p.make();
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A graphics pipeline waits the tight gameplay budget, unless the frame
    /// is a burst of first uses and the switch is on.
    #[test]
    fn a_burst_of_first_uses_waits_the_long_budget() {
        let tight = graphics_budget();
        assert_eq!(budget_for(true, 400, 3, 8), tight, "a few first uses: the gameplay budget");
        assert_eq!(budget_for(true, 400, 8, 8), BUDGET, "the shot's first frame");
        assert_eq!(budget_for(true, 400, 99, 0), tight, "off by default");
        assert_eq!(budget_for(true, 299, 99, 8), BUDGET, "before gameplay a graphics pipeline waits long");
        assert_eq!(budget_for(false, 400, 99, 8), BUDGET, "a compute pipeline always waits long");
    }

    /// A frame's first uses are counted once per frame, and count again in the
    /// next one.
    #[test]
    fn first_uses_are_counted_per_frame() {
        let f = 987_654;
        assert_eq!(note_first_use(f), 1);
        assert_eq!(note_first_use(f), 2);
        assert_eq!(note_first_use(f + 1), 1, "the next frame starts over");
    }

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                depth_of_field: None,
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            #[cfg(windows)]
            depth_of_field: None,
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }
}
