//! mac: shaders translated ahead of the pipeline workers, and the pipelines
//! started early put in the order an earlier run first drew with them
//! (`VICTORY_TRANSLATE_WORKERS=<n>` and `VICTORY_PIPELINE_FIRST_USE_ORDER=1`,
//! both off by default).
//!
//! A pipeline worker ([`super::make`]) translates a pipeline's shaders and
//! then has Metal compile them. How many there are is set by what the
//! compiles cost in memory ([`super::small`]): two, and one for screen
//! passes, on a Mac under 32 GB. The translation is ours, though, and takes
//! processor time and little else, and with a shader cache that has none of
//! a run's translations it is nearly all of the work: an M5 with 24 GB and
//! ten processors spent 558 s translating the opening's 3,512 shaders on
//! those workers (compute programs 463 s of it, 0.39 s each on average and
//! 92 s the longest), while what Metal had to do came from its archives. The
//! same shaders read from the cache take 1.1 s together.
//!
//! The translators here take the queued pipelines in the workers' order
//! (those a draw waits for first) and only translate their shaders; a
//! worker that comes to a shader a translator is at waits for it, as two
//! workers do, and one that finds it translated goes on to Metal at once.
//! So the compiles at once stay what [`super::small`] allows.
//!
//! The order: pipelines an earlier run drew with are started when the title
//! creates them ([`super::make::early`]), in the order it creates them,
//! which is not the order it draws with them. The early list is saved in
//! the order of first use (this run's first), so with the switch the ones
//! started early are made in that order, and what the opening draws first is
//! there first when nothing is in the caches.
//!
//! shortcut: the number of translators is the user's; nothing here looks at
//! how busy the title's own threads are.

use std::sync::OnceLock;

/// The most translators a run gets.
const MOST: usize = 16;

/// Translators beside the pipeline workers (`VICTORY_TRANSLATE_WORKERS`), 0
/// unless set: every shader is then translated by the worker that makes its
/// pipeline, as before.
pub(crate) fn translators() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = parse(std::env::var("VICTORY_TRANSLATE_WORKERS").ok().as_deref());
        if n != 0 {
            tracing::info!(
                translators = n,
                "VICTORY_TRANSLATE_WORKERS: shaders are translated ahead of the pipeline workers"
            );
        }
        n
    })
}

/// The translators a switch value stands for: none if it is unset or not a
/// number, [`MOST`] at most.
fn parse(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(0, |n| n.min(MOST))
}

/// Whether pipelines started early are made in the order an earlier run
/// first drew with them (`VICTORY_PIPELINE_FIRST_USE_ORDER`).
pub(crate) fn first_use_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_PIPELINE_FIRST_USE_ORDER");
        if on {
            tracing::info!(
                "VICTORY_PIPELINE_FIRST_USE_ORDER: pipelines started early are made in an earlier run's order of first use"
            );
        }
        on
    })
}

/// Where an entry of place `place` goes in a queue of `len` entries kept in
/// the order of their places (`place_at`): after the last one of its place
/// or an earlier one, so entries without a place (`usize::MAX`) stay at the
/// end in the order they came.
pub(crate) fn slot(len: usize, place_at: impl Fn(usize) -> usize, place: usize) -> usize {
    let (mut low, mut high) = (0, len);
    while low < high {
        let mid = low + (high - low) / 2;
        if place_at(mid) <= place {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

#[cfg(windows)]
mod queue {
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::super::make::Pending;

    /// Pipelines whose shaders are to be translated: those draws wait for,
    /// then those started early.
    static QUEUE: (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar) = (
        Mutex::new([VecDeque::new(), VecDeque::new()]),
        Condvar::new(),
    );

    /// `p` was queued for the pipeline workers (`now`: a draw waits for it):
    /// its shaders are translated ahead of them, if there are translators.
    pub(crate) fn offer(p: &Arc<Pending>, now: bool) {
        let n = super::translators();
        if n == 0 {
            return;
        }
        static STARTED: OnceLock<()> = OnceLock::new();
        STARTED.get_or_init(|| {
            for i in 0..n {
                let spawned = std::thread::Builder::new()
                    .name(format!("victory-translate-{i}"))
                    .spawn(work);
                if let Err(e) = spawned {
                    tracing::warn!(error = %e, "no shader translator");
                }
            }
        });
        let (lock, work) = &QUEUE;
        let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
        super::super::make::put(&mut queues[usize::from(!now)], p.clone(), now);
        work.notify_one();
    }

    /// A translator: translates the shaders of queued pipelines, those draws
    /// wait for first.
    fn work() {
        // Below the title's threads, as the pipeline workers are.
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
        let (lock, work) = &QUEUE;
        loop {
            let p = {
                let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                        break p;
                    }
                    queues = work.wait(queues).unwrap_or_else(|e| e.into_inner());
                }
            };
            p.translate();
        }
    }
}

#[cfg(windows)]
pub(crate) use queue::offer;

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset, empty or unreadable is no translator; a number is that many,
    /// 16 at most.
    #[test]
    fn the_switch_sets_the_translators() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("")), 0);
        assert_eq!(parse(Some("many")), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some(" 6 ")), 6);
        assert_eq!(parse(Some("100")), MOST);
    }

    /// An entry goes after the ones of its place or an earlier one, and one
    /// without a place to the end, whatever is queued.
    #[test]
    fn a_queue_stays_in_the_order_of_first_use() {
        let none = usize::MAX;
        let at = |places: &[usize], place| slot(places.len(), |i| places[i], place);
        assert_eq!(at(&[], 5), 0);
        assert_eq!(at(&[], none), 0);
        assert_eq!(at(&[2, 4, 9], 0), 0);
        assert_eq!(at(&[2, 4, 9], 4), 2, "after the one of its own place");
        assert_eq!(at(&[2, 4, 9], 5), 2);
        assert_eq!(at(&[2, 4, 9], 10), 3);
        assert_eq!(
            at(&[2, 4, none, none], 7),
            2,
            "before those without a place"
        );
        assert_eq!(at(&[2, 4, none, none], none), 4, "in the order they came");

        // Whatever order the title creates them in, they come out by place.
        let mut queue: Vec<usize> = Vec::new();
        for place in [7, none, 3, 9, 0, none, 3, 1] {
            let at = slot(queue.len(), |i| queue[i], place);
            queue.insert(at, place);
        }
        assert_eq!(queue, [0, 1, 3, 3, 7, 9, none, none]);
    }
}
