//! mac: which of the title's queues a submission came from, and what crossed
//! between them (`MIX_METAL_STATS=1`).
//!
//! The console build submits to a graphics queue and a compute queue that run
//! at the same time, and the title's lists are written for that: a compute
//! list waits on a memory value a graphics list writes at its end, and the two
//! are otherwise independent. This port runs every queue on one Metal command
//! queue ([`crate::metal::queue`]), so the GPU's own order is the commit order
//! and nothing overlaps. Deciding whether a second Metal queue would buy
//! anything needs the per-queue numbers first: what each of the title's queues
//! submits, and how much of a compute queue's readiness came from a graphics
//! list that had already *completed* (the CPU waited, so nothing needs
//! ordering) rather than from one still in the air (only the one FIFO queue
//! ordered it, so a second queue would need an event).
//!
//! Two classes: the main queue, which is the graphics queue and everything
//! else the title submits to (copy queues included), and the compute queue,
//! `kind` 2 ([`crate::queue::kind`]). Only the compute queue is ever a
//! candidate for a queue of its own.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The title's graphics queue, and every queue that is not `kind` 2.
pub(super) const MAIN: u8 = 0;
/// The title's compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
pub(super) const COMPUTE: u8 = 1;
/// The classes counted.
pub(super) const CLASSES: usize = 2;

/// Which class a queue of type `kind` belongs to (0 graphics, 2 compute,
/// 3 copy; a console queue's type comes from its description).
pub(super) fn class(kind: u32) -> u8 {
    if kind == 2 { COMPUTE } else { MAIN }
}

/// No cross-queue dependency: `submit_args::wait_serial` 0, serials starting
/// at 1.
pub(super) const NO_EDGE: (u8, u64) = (MAIN, 0);

/// Whether the title's compute queue runs on a command queue of its own
/// (`MIX_METAL_ASYNC_QUEUE=1`; read once). Off, every submission goes to the
/// one command queue in commit order.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_on(std::env::var_os("MIX_METAL_ASYNC_QUEUE").as_deref());
        if on {
            tracing::info!(
                "MIX_METAL_ASYNC_QUEUE=1: the title's compute queue runs on a command queue of its own, \
                 ordered against the main queue by MTLSharedEvent"
            );
        }
        on
    })
}

/// Whether `MIX_METAL_ASYNC_QUEUE`'s value turns the compute queue's own command
/// queue on: set, not empty, and not `0` - exactly what the bridge's
/// `async_queue_on` tests (`v && v[0] && strcmp(v, "0") != 0`), so the two sides
/// cannot read one value differently. They must not: the bridge writes the
/// compute queue's completion word only when its answer is on, and a value that
/// somehow read as on here and off there would pay a compute entry on the main
/// queue's watermark while the GPU still ran it - the ring slot and the pinned
/// resources released under the command buffer.
pub(super) fn parse_on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// The one dependency a submission on `waiter`'s class must state, because its
/// readiness came from `signaller`'s work still in the air: `(signaller,
/// serial)` to wait for, else [`NO_EDGE`]. Work of the same class needs
/// nothing: that class's chain orders it.
pub(super) fn edge(signaller: u8, waiter: u8, serial: u64) -> (u8, u64) {
    if serial == 0 || !crosses(signaller, waiter) {
        NO_EDGE
    } else {
        (signaller, serial)
    }
}

/// The class of a fence `Signal` a pump's readiness took from work still in the
/// air, per class of the queue that met it: the piece that runs next on that
/// class must wait for the signaller on the GPU ([`edge`]). Per class because
/// one `pump` walks every one of the title's queues, and a wait the compute
/// queue's head met orders the compute piece, not whichever piece the pump runs
/// next.
#[derive(Default)]
pub(super) struct Inflight(std::cell::Cell<[Option<u8>; CLASSES]>);

impl Inflight {
    /// Notes that a piece on `waiter`'s class met a `Signal` from `signaller`'s
    /// class still in the air: the first one it met, which is the piece that
    /// runs next on that class.
    pub(super) fn note(&self, waiter: u8, signaller: u8) {
        let mut slots = self.0.get();
        if let Some(slot) = slots.get_mut(usize::from(waiter)) && slot.is_none() {
            *slot = Some(signaller);
            self.0.set(slots);
        }
    }

    /// What `waiter`'s next piece must wait for, and forgets it.
    pub(super) fn take(&self, waiter: u8) -> Option<u8> {
        let mut slots = self.0.get();
        let taken = slots.get_mut(usize::from(waiter))?.take();
        self.0.set(slots);
        taken
    }
}

/// The last serial each class of the title's queue committed, keyed where the
/// watermark that says a serial finished is ([`settled_class`]): with one
/// command queue every commit lands on the main queue's, which is where main
/// read the serial a fence `Signal` was owed at. The port's own uploads and
/// detile copies are main queue work and are recorded here too, so a `Signal`
/// never reaches the title before the copies its work reads have finished.
pub(super) struct Committed([AtomicU64; CLASSES]);

impl Committed {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; CLASSES])
    }

    /// Records `serial`, committed for `class`.
    pub(super) fn note(&self, class: u8, serial: u64) {
        self.0[usize::from(settled_class(class))].store(serial, Ordering::Release);
    }

    /// The last serial `class` committed: what a piece, or a fence `Signal`,
    /// behind that class's work waits for on the GPU.
    pub(super) fn last(&self, class: u8) -> u64 {
        self.0[usize::from(settled_class(class))].load(Ordering::Acquire)
    }

    /// What each class has committed, as [`settled_in`] reads it: a class still
    /// at 0 has never committed, so it holds nothing back.
    pub(super) fn all(&self) -> [u64; CLASSES] {
        std::array::from_fn(|c| self.0[c].load(Ordering::Acquire))
    }
}

/// The class of the queue that signalled each of a fence's values: whether a
/// `Wait` for a value crossed to the other class is a question about *that*
/// value's `Signal`. One class per fence cannot answer it, because a title
/// signals one fence from both queues (a per-frame fence does), and the newest
/// `Signal` would then answer for every older value too.
#[derive(Default)]
pub(super) struct Signals(std::sync::Mutex<std::collections::VecDeque<(u64, u8)>>);

/// How many of a fence's newest `Signal`s its classes are kept for.
const SIGNALS: usize = 8;

impl Signals {
    /// Notes that the queue of `class` was given `value` to signal.
    pub(super) fn note(&self, value: u64, class: u8) {
        let mut ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        ring.push_back((value, class));
        while ring.len() > SIGNALS {
            ring.pop_front();
        }
    }

    /// The class of the `Signal` a `Wait` for `value` is for: the newest one
    /// noted at or below it, else the oldest noted, else the main queue (no
    /// `Signal` of this fence was submitted here).
    pub(super) fn class_at(&self, value: u64) -> u8 {
        let ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        ring.iter()
            .rev()
            .find(|&&(at, _)| at <= value)
            .or_else(|| ring.front())
            .map_or(MAIN, |&(_, class)| class)
    }
}

/// The class whose watermark says a serial of `class` has finished: with the
/// compute queue on the one command queue every serial is the main queue's, and
/// only its watermark is written (`asyncq::on` off). The class itself when the
/// compute queue has one of its own.
pub(super) fn settled_class(class: u8) -> u8 {
    if on() { class } else { MAIN }
}

/// No class: an owed entry whose serial was borrowed from the frame's last
/// commit instead of having one of its own (an empty batch, a batch whose
/// stream did not decode, a fence `Signal` behind no work of its class).
/// Whichever queue committed that serial, everything at or below it has to have
/// run, so every class's watermark has to pass it ([`settled`]): asking one
/// class about a serial the other queue's work made waits for ever.
pub(super) const ANY: u8 = u8::MAX;

/// Whether `serial`, committed to `class`, has finished, given what each class
/// has finished and what each has committed. A serial's own class is the only
/// one that can say; a serial with no class ([`ANY`]) needs every class that
/// has committed anything to have passed it.
pub(super) fn finished_at(
    finished: [u64; CLASSES],
    committed: [u64; CLASSES],
    class: u8,
    serial: u64,
) -> bool {
    finished_at_in(on(), finished, committed, class, serial)
}

/// [`finished_at`], with the switch's answer passed in so a test can ask about
/// two command queues on a host that has none.
pub(super) fn finished_at_in(
    two_queues: bool,
    finished: [u64; CLASSES],
    committed: [u64; CLASSES],
    class: u8,
    serial: u64,
) -> bool {
    if class == ANY {
        return settled_in(two_queues, finished, committed) >= serial;
    }
    finished
        .get(usize::from(class))
        .is_some_and(|&at| at >= serial)
}

/// The highest serial every class has finished: work at or below it is done
/// whichever queue ran it. The switch's answer is passed in ([`on()`] at every
/// caller), so a host test can ask about two command queues it has none of.
///
/// A class that has committed nothing has nothing outstanding, so it holds
/// nothing back - the rule the bridge's `settled_serial` was given
/// (`tools/macos/metal-bridge.sh`). A title that never submits on its compute
/// queue leaves that watermark at 0 for the whole run, and taking it into the
/// minimum would pay no entry that borrows the frame's last commit ([`ANY`]),
/// ever: the completion deque would stop at the first one.
pub(super) fn settled_in(two_queues: bool, finished: [u64; CLASSES], committed: [u64; CLASSES]) -> u64 {
    if !two_queues {
        return finished[usize::from(MAIN)];
    }
    let mut at = finished[usize::from(MAIN)];
    for class in 1..CLASSES {
        if committed[class] != 0 {
            at = at.min(finished[class]);
        }
    }
    at
}

/// What is counted per class, since the last report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Count {
    /// Pieces given to the submit worker (one command buffer each, the
    /// worker's merge aside).
    Pieces,
    /// Segments in those pieces.
    Segments,
    /// Segments of a piece that had waited for the GPU before it ran.
    Waited,
    /// Memory-value waits queued with those segments.
    ValueWaits,
    /// Fence `Wait`s queued on the class.
    FenceWaits,
    /// Fence `Wait`s whose newest `Signal` is on the *other* class.
    FenceCross,
    /// Of those, the ones an in-flight `Signal` met: the CPU let the work
    /// run without the signaller completing, so only the one FIFO command
    /// queue ordered the two.
    FenceInFlight,
    /// The most [`Count`], for the counters below.
    Last,
}

/// The counters, by class.
static COUNTERS: [[AtomicU64; Count::Last as usize]; CLASSES] =
    [const { [const { AtomicU64::new(0) }; Count::Last as usize] }; CLASSES];

/// Counts one thing for `class`.
pub(super) fn note(class: u8, what: Count) {
    note_by(class, what, 1);
}

/// Counts `n` of them.
pub(super) fn note_by(class: u8, what: Count, n: u64) {
    if let Some(row) = COUNTERS.get(usize::from(class)) {
        row[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// The counts since the last call, cleared when `clear`.
fn counts(clear: bool) -> [[u64; Count::Last as usize]; CLASSES] {
    std::array::from_fn(|c| {
        std::array::from_fn(|i| {
            if clear {
                COUNTERS[c][i].swap(0, Ordering::Relaxed)
            } else {
                COUNTERS[c][i].load(Ordering::Relaxed)
            }
        })
    })
}

/// Whether a fence `Wait` on `waiter` for a value `signaller` signals crosses
/// classes, and so is ordered by the one command queue alone: `true` only
/// where the two are different classes.
pub(super) fn crosses(signaller: u8, waiter: u8) -> bool {
    signaller != waiter
}

/// Prints the window's per-class numbers per frame, `frames` of them, and what
/// crossed between the two queues. Nothing until a piece of the compute queue
/// has been given: without one there is no second queue to weigh.
pub(super) fn report(frame: u64, frames: f64) {
    let c = counts(true);
    if c[usize::from(COMPUTE)][Count::Pieces as usize] == 0 {
        return;
    }
    let at = |class: u8, what: Count| -> f64 { c[usize::from(class)][what as usize] as f64 / frames };
    // One class's count against the other's, as the line shows them.
    macro_rules! pair {
        ($what:expr) => {
            format_args!("g={:.1} c={:.1}", at(MAIN, $what), at(COMPUTE, $what))
        };
    }
    // A crossing is counted on the class the `Signal` came from, so the line
    // reads `g->c` as "a compute `Wait` for a value the graphics queue
    // signals".
    macro_rules! crossed {
        ($what:expr) => {
            format_args!("g->c={:.1} c->g={:.1}", at(MAIN, $what), at(COMPUTE, $what))
        };
    }
    tracing::info!(
        frame,
        pieces = format_args!("{}", pair!(Count::Pieces)),
        segs = format_args!("{}", pair!(Count::Segments)),
        waited = format_args!("{}", pair!(Count::Waited)),
        values = format_args!("{}", pair!(Count::ValueWaits)),
        fences = format_args!("{}", pair!(Count::FenceWaits)),
        cross = format_args!("{}", crossed!(Count::FenceCross)),
        inflight = format_args!("{}", crossed!(Count::FenceInFlight)),
        "metal async queues"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's queue types: 0 direct, 1 bundle, 2 compute, 3 copy.
    #[test]
    fn only_the_compute_queue_is_the_compute_class() {
        assert_eq!(class(0), MAIN);
        assert_eq!(class(1), MAIN, "a bundle queue is not a queue of its own");
        assert_eq!(class(2), COMPUTE);
        assert_eq!(class(3), MAIN, "a copy queue stays with the main queue");
    }

    /// A crossing is between two classes only: a wait on a value the same
    /// class signals is ordered by that class's own chain.
    #[test]
    fn a_wait_crosses_only_to_the_other_class() {
        assert!(!crosses(MAIN, MAIN));
        assert!(crosses(COMPUTE, MAIN));
        assert!(crosses(MAIN, COMPUTE));
        assert!(!crosses(COMPUTE, COMPUTE));
    }

    /// Only a dependency that crosses classes is stated, and only for a serial
    /// that exists.
    #[test]
    fn only_a_crossing_dependency_is_stated() {
        assert_eq!(edge(MAIN, COMPUTE, 7), (MAIN, 7));
        assert_eq!(edge(COMPUTE, MAIN, 9), (COMPUTE, 9));
        assert_eq!(edge(MAIN, MAIN, 7), NO_EDGE, "the class's own chain orders it");
        assert_eq!(edge(COMPUTE, COMPUTE, 7), NO_EDGE);
        assert_eq!(edge(MAIN, COMPUTE, 0), NO_EDGE, "no serial, no dependency");
    }

    /// With one command queue every serial is the main queue's, whatever class
    /// the work came from: only the main watermark is written.
    #[test]
    fn the_class_is_the_main_one_while_there_is_one_queue() {
        assert!(!on());
        assert_eq!(settled_class(COMPUTE), MAIN);
        assert_eq!(settled_class(MAIN), MAIN);
    }

    /// A serial has finished only when its own class has passed it: the other
    /// class's watermark says nothing about it.
    #[test]
    fn a_serial_finishes_on_its_own_class_only() {
        let finished = [9, 4];
        let committed = [9, 4];
        assert!(finished_at(finished, committed, MAIN, 9));
        assert!(finished_at(finished, committed, MAIN, 4));
        assert!(!finished_at(finished, committed, MAIN, 10));
        assert!(finished_at(finished, committed, COMPUTE, 4));
        assert!(!finished_at(finished, committed, COMPUTE, 5), "the main queue's 9 does not carry it");
        assert!(!finished_at(finished, committed, COMPUTE, 9));
    }

    /// What every class that has committed anything has finished: the lower of
    /// those, so a borrowed serial is judged by the slower queue - and a queue
    /// that has committed nothing is not one of them, which is the whole of
    /// [`settled_in`]'s rule.
    #[test]
    fn settled_is_what_every_class_finished() {
        assert!(!on(), "the tests run without MIX_METAL_ASYNC_QUEUE");
        assert_eq!(settled_in(false, [9, 4], [9, 4]), 9, "one command queue: the main queue's watermark");
        assert_eq!(settled_in(false, [4, 9], [4, 9]), 4);
        assert_eq!(settled_in(false, [0, 9], [0, 9]), 0);
        assert_eq!(settled_in(true, [9, 4], [9, 4]), 4, "two command queues: the slower one");
        assert_eq!(settled_in(true, [9, 0], [9, 0]), 9, "the compute queue never committed");
        assert_eq!(settled_in(true, [9, 0], [9, 7]), 0, "it has now, and is still at 0");
    }

    /// A count lands on its own class only, and clearing empties every row.
    #[test]
    fn counts_are_per_class_and_clear_together() {
        counts(true);
        note(MAIN, Count::Pieces);
        note_by(COMPUTE, Count::Segments, 3);
        let c = counts(true);
        assert_eq!(c[usize::from(MAIN)], {
            let mut row = [0; Count::Last as usize];
            row[Count::Pieces as usize] = 1;
            row
        });
        assert_eq!(c[usize::from(COMPUTE)][Count::Segments as usize], 3);
        assert_eq!(counts(false), [[0; Count::Last as usize]; CLASSES]);
    }

    /// The switch is read exactly as the bridge's `async_queue_on` reads it: a
    /// value the two sides disagree about would have Rust settle a compute entry
    /// on the main queue's watermark while the bridge ran it on the other queue.
    #[test]
    fn the_switch_is_read_as_the_bridge_reads_it() {
        assert!(!parse_on(None), "unset");
        assert!(!parse_on(Some(OsStr::new(""))), "empty, as in C: `v[0]` is 0");
        assert!(!parse_on(Some(OsStr::new("0"))));
        assert!(parse_on(Some(OsStr::new("1"))));
        assert!(parse_on(Some(OsStr::new("true"))));
        assert!(parse_on(Some(OsStr::new(" 0"))), "the bridge compares the whole value");
        assert!(parse_on(Some(OsStr::new("0 "))));
    }

    /// A `Signal` the compute queue's head met in the air orders the compute
    /// piece, which is the piece that waits for it, and not the graphics
    /// piece the pump happens to run next.
    #[test]
    fn an_inflight_signal_orders_the_queue_that_met_it() {
        let inflight = Inflight::default();
        inflight.note(COMPUTE, MAIN);
        assert_eq!(inflight.take(MAIN), None, "the graphics queue met nothing");
        assert_eq!(inflight.take(COMPUTE), Some(MAIN), "the compute piece waits for the signaller");
        assert_eq!(inflight.take(COMPUTE), None, "taken once");
    }

    /// A serial no class owns - the frame's last commit, which an entry with
    /// none of its own borrows - is answered by what every class finished
    /// ([`settled`]), never by one class's watermark: with the switch off that
    /// is the main queue's alone, which is where main read it.
    #[test]
    fn a_borrowed_serial_is_paid_by_what_every_class_finished() {
        assert_eq!(ANY, u8::MAX);
        assert!(!on(), "the tests run without MIX_METAL_ASYNC_QUEUE");
        assert!(finished_at([60, 0], [60, 0], ANY, 50));
        assert!(finished_at([50, 0], [50, 0], ANY, 50), "at the serial, not past it");
        assert!(!finished_at([49, 0], [49, 0], ANY, 50));
        assert!(
            !finished_at([49, 60], [49, 60], ANY, 50),
            "one command queue: the compute watermark is not read"
        );
    }

    /// A compute class that has committed nothing holds nothing back, with the
    /// compute queue on its own command queue too: this title never submits on
    /// it (`metal async queues` prints only when a window had compute pieces),
    /// so its watermark stays at 0 for the whole run, and a borrowed serial
    /// that waited for it would never be paid - the entry would sit at the head
    /// of the completion deque and the title's fence `Signal` behind it would
    /// wait for the completion thread's poll, every frame. The bridge settled
    /// this for its own ring (`settled_serial`, `mac: settle a compute class
    /// that never commits anything`); this is the port's pay gate asking the
    /// same question.
    #[test]
    fn a_compute_class_that_never_commits_holds_nothing_back() {
        // Two command queues, and the compute one has never committed.
        assert_eq!(
            settled_in(true, [60, 0], [60, 0]),
            60,
            "the compute queue committed nothing, so it has nothing outstanding"
        );
        assert!(finished_at_in(true, [60, 0], [60, 0], ANY, 50), "the borrowed serial is paid");
        // Once it has committed, its watermark is read again: a compute entry
        // still in the air holds the borrowed serial back.
        assert_eq!(settled_in(true, [60, 40], [60, 41]), 40);
        assert!(!finished_at_in(true, [60, 40], [60, 41], ANY, 50));
        // And a class that has committed on the main queue while the compute
        // one has not is still paid at the main watermark alone.
        assert!(finished_at_in(true, [50, 0], [50, 0], ANY, 50));
    }

    /// Every commit is recorded where the watermark that finishes it is read:
    /// with one command queue the port's own uploads - main queue work - are
    /// what a compute queue's fence `Signal` is owed at, as main owed it at the
    /// frame's last commit of any class.
    #[test]
    fn every_commit_lands_where_its_watermark_is_read() {
        let committed = Committed::new();
        assert_eq!(committed.last(COMPUTE), 0);
        committed.note(MAIN, 500);
        assert_eq!(committed.last(COMPUTE), 500, "one command queue: the main queue's serial, whichever class asks");
        committed.note(COMPUTE, 501);
        assert_eq!(committed.last(MAIN), 501);
        assert_eq!(committed.last(COMPUTE), 501);
    }

    /// A fence the title signals from both queues answers each `Wait` with the
    /// class that signalled *its* value, not with the fence's newest one.
    #[test]
    fn a_waits_class_is_the_one_that_signalled_its_value() {
        let signals = Signals::default();
        assert_eq!(signals.class_at(10), MAIN, "nothing noted: as the one command queue");
        signals.note(10, MAIN);
        signals.note(11, COMPUTE);
        assert_eq!(signals.class_at(10), MAIN, "the graphics Signal the wait names");
        assert_eq!(signals.class_at(11), COMPUTE);
        assert_eq!(signals.class_at(12), COMPUTE, "the newest at or below it");
        assert_eq!(signals.class_at(5), MAIN, "older than every Signal noted: the oldest");
    }

    /// Only the newest `SIGNALS` signals are kept: an older value answers with
    /// the oldest class kept, never with one from before it.
    #[test]
    fn the_ring_keeps_the_newest_signals() {
        let signals = Signals::default();
        for value in 1..=(SIGNALS as u64 + 2) {
            signals.note(value, if value == 1 { MAIN } else { COMPUTE });
        }
        assert_eq!(signals.class_at(1), COMPUTE, "the main queue's entry fell out of the ring");
        assert_eq!(signals.class_at(100), COMPUTE);
    }

    /// The first `Signal` a class met is the one its next piece runs behind; a
    /// later one does not replace it (the piece after it is tested afresh).
    #[test]
    fn the_first_signal_a_class_met_stays() {
        let inflight = Inflight::default();
        inflight.note(COMPUTE, MAIN);
        inflight.note(COMPUTE, COMPUTE);
        assert_eq!(inflight.take(COMPUTE), Some(MAIN));
        inflight.note(MAIN, COMPUTE);
        assert_eq!(inflight.take(MAIN), Some(COMPUTE), "each class has its own");
    }
}
