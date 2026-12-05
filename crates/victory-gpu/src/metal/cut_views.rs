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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What one window of the counter holds.
#[derive(Default)]
struct Counters {
    cuts: u64,
    woken: u64,
    cuts_total: u64,
    woken_total: u64,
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

/// A slot's view of `size` bytes at `address` was cut short at `left`.
pub(crate) fn note_cut(address: u64, size: u64, left: u64) {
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
    counters.largest.push((address, size, left));
    counters.largest.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    counters.largest.truncate(4);
    if now >= WINDOWS.load(Ordering::Relaxed).saturating_mul(5).saturating_add(5) {
        flush(counters, now);
    }
}

/// `slots` slots waiting on a page whose wrap has just arrived are re-mirrored.
pub(crate) fn note_woken(slots: usize) {
    if !on() || slots == 0 {
        return;
    }
    let mut guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let counters = guard.get_or_insert_with(Counters::default);
    counters.woken += slots as u64;
    counters.woken_total += slots as u64;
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
    if counters.cuts == 0 && counters.woken == 0 {
        return;
    }
    tracing::info!(
        window,
        cuts = counters.cuts,
        woken = counters.woken,
        cuts_total = counters.cuts_total,
        woken_total = counters.woken_total,
        cuts_on_pool = counters.cuts_on_pool,
        pool = ?counters.pool.map(|(base, len)| (format!("{base:#x}"), len)),
        largest = ?counters.largest.iter()
            .map(|&(at, size, left)| (format!("{at:#x}"), size, left))
            .collect::<Vec<_>>(),
        "metal cut views in the last 5 s"
    );
    counters.cuts = 0;
    counters.woken = 0;
    counters.largest.clear();
}
