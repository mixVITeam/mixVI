//! mac: `VICTORY_METAL_TRACE_CUT_VIEWS=1` counts the descriptor slots whose
//! view a wrap covers only partly, and how many of those the re-mirror ported
//! from macbox-gdk cd4a2e5d14 later woke.
//!
//! A view cut at the end of its first wrap used to keep its cut metadata for
//! good, so every read past the cut returned zero. That is the pre-skin pool's
//! failure (50 MiB, a view over it crosses a wrap), which is why this counter
//! also reports the pool the packed skinning shader writes and how many cuts
//! covered it. Off by default: a cut costs one mutex lock, and only an A/B
//! between two binaries wants that.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What one window of the counter holds.
#[derive(Default)]
struct Counters {
    cuts: u64,
    /// Pages a cut view waits on, so a wake can be attributed to a cut rather
    /// than to any other slot that missed a page.
    cut_pages: HashSet<u64>,
    woken_cut: u64,
    woken_other: u64,
    cuts_total: u64,
    woken_cut_total: u64,
    woken_other_total: u64,
    cuts_on_pool: u64,
    /// The largest cut views of this window: `(address, size, left)`.
    largest: Vec<(u64, u64, u64)>,
    /// The range of the pre-skin pool the packed skinning shader writes.
    pool: Option<(u64, u64)>,
}

static COUNTERS: Mutex<Option<Counters>> = Mutex::new(None);
static START: OnceLock<Instant> = OnceLock::new();
static WINDOWS: AtomicU64 = AtomicU64::new(0);

/// Whether the counter is on (`VICTORY_METAL_TRACE_CUT_VIEWS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_METAL_TRACE_CUT_VIEWS");
        if on {
            tracing::info!("VICTORY_METAL_TRACE_CUT_VIEWS=1: count cut-short descriptor views and their wakes");
        }
        on
    })
}

fn seconds() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_secs()
}

/// A slot's view of `size` bytes at `address` was cut short at `left`, and
/// waits on `wait_va` (0 when the cut view has nothing to wait on).
pub(crate) fn note_cut(address: u64, size: u64, left: u64, wait_va: u64) {
    if !on() {
        return;
    }
    let now = seconds();
    let mut guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let counters = guard.get_or_insert_with(Counters::default);
    counters.cuts += 1;
    counters.cuts_total += 1;
    if counters
        .pool
        .is_some_and(|(base, len)| address < base.saturating_add(len) && base < address.saturating_add(size))
    {
        counters.cuts_on_pool += 1;
    }
    if wait_va != 0 {
        counters.cut_pages.insert(wait_va >> 16);
    }
    counters.largest.push((address, size, left));
    counters.largest.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    counters.largest.truncate(4);
    if now >= WINDOWS.load(Ordering::Relaxed).saturating_mul(5).saturating_add(5) {
        flush(counters, now);
    }
}

/// `pages` had their wrap arrive: the slots waiting on them are re-mirrored.
/// A page a cut view waits on is a cut that the fix repaired; any other is a
/// slot that missed its page for a reason outside this counter.
pub(crate) fn note_woken_pages(pages: &[u64]) {
    if !on() || pages.is_empty() {
        return;
    }
    let mut guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let counters = guard.get_or_insert_with(Counters::default);
    for &page in pages {
        if counters.cut_pages.contains(&page) {
            counters.woken_cut += 1;
            counters.woken_cut_total += 1;
        } else {
            counters.woken_other += 1;
            counters.woken_other_total += 1;
        }
    }
}

/// The pre-skin pool the packed skinning shader writes: what a cut of it costs.
pub(crate) fn note_preskin_pool(base: u64, size: u64) {
    if !on() {
        return;
    }
    let mut guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let counters = guard.get_or_insert_with(Counters::default);
    if counters.pool != Some((base, size)) {
        counters.pool = Some((base, size));
        tracing::info!(base = format_args!("{base:#x}"), size, "metal pre-skin pool for the cut-view counter");
    }
}

fn flush(counters: &mut Counters, now: u64) {
    let window = now / 5;
    WINDOWS.store(window, Ordering::Relaxed);
    if counters.cuts == 0
        && counters.woken_cut == 0
        && counters.woken_other == 0
        && counters.cuts_total == 0
    {
        return;
    }
    tracing::info!(
        window,
        cuts = counters.cuts,
        cut_pages = counters.cut_pages.len(),
        woken_cut = counters.woken_cut,
        woken_other = counters.woken_other,
        cuts_total = counters.cuts_total,
        woken_cut_total = counters.woken_cut_total,
        woken_other_total = counters.woken_other_total,
        cuts_on_pool = counters.cuts_on_pool,
        pool = ?counters.pool.map(|(base, len)| (format!("{base:#x}"), len)),
        largest = ?counters.largest.iter()
            .map(|&(at, size, left)| (format!("{at:#x}"), size, left))
            .collect::<Vec<_>>(),
        "metal cut views in the last 5 s"
    );
    counters.cuts = 0;
    counters.woken_cut = 0;
    counters.woken_other = 0;
    counters.largest.clear();
}
