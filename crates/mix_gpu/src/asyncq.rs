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

use std::sync::atomic::{AtomicU64, Ordering};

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
}
