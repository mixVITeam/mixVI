//! mac: the negative cache of title addresses that found no wrap
//! (`MIX_METAL_WRAP_MEMO=1`).
//!
//! A frame re-resolves the title addresses of every segment whose wraps moved
//! (`crate::metal::queue`'s `submit_chunk`), and a segment names hundreds of
//! them that no wrap holds at all: `n27-walk-best-b`'s frame line counts
//! `13,491` lookups a frame that found no wrap, and `1,618,902` over the run.
//! The same addresses come back every frame, so the answer is worth keeping.
//!
//! What kept them was a ring of 16, written as a batch went and cleared when
//! the next batch's `WrapCacheGuard` came in. A batch's segments name far more
//! than 16 missing addresses, so by the time a segment resolves again the ring
//! holds another segment's: every lookup of a missing address walked `WRAPS`
//! under its read lock (`memory::translate`'s `Miss` path). The memo keeps them
//! by address instead — one row of [`MEMO_SLOTS`] per address, probed once —
//! so a batch's whole working set is answered without the lock.
//!
//! The rule here is plain std, so its rules' tests run anywhere
//! (`cargo test -p mix_gpu --lib`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The memo's rows: a power of two, so an address's row is one multiply-shift.
pub(crate) const MEMO_SLOTS: usize = 512;
/// The ring the negative cache was before the memo: off, a batch keeps the last
/// 16 addresses that missed and scans them.
pub(crate) const RING_MISSES: usize = 16;

/// Whether the negative cache is the memo rather than the ring
/// (`MIX_METAL_WRAP_MEMO`, off by default: off is exactly the ring).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_WRAP_MEMO"))
}

/// The row an address is kept in: one multiply-shift, so a proof of the same
/// address lands on the same row.
fn row(va: u64) -> usize {
    (va.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & (MEMO_SLOTS - 1)
}

/// Misses the memo answered without `WRAPS`, cleared when read: the counter
/// that shows the switch fired.
static HITS: AtomicU64 = AtomicU64::new(0);

/// Counts one miss the memo answered.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_hit() {
    HITS.fetch_add(1, Ordering::Relaxed);
}

/// [`HITS`] since the last call, cleared.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn take_hits() -> u64 {
    HITS.swap(0, Ordering::Relaxed)
}

/// A thread's negative cache: `(va, max checked len)` for the addresses that
/// found no wrap, as the memo's rows or as a ring.
pub(crate) struct Misses {
    rows: [(u64, u64); MEMO_SLOTS],
    next: usize,
}

impl Misses {
    pub(crate) const fn new() -> Self {
        Self { rows: [(0, 0); MEMO_SLOTS], next: 0 }
    }

    /// Nothing is kept: a wrap was made or a sweep unnamed a wrap's pages, and
    /// an address one of these answered `Miss` for may be held now.
    /// Off, only the ring's rows are cleared: the rest are never read, and a
    /// full clear is a 32x bigger memset on every wrap a streaming title makes.
    pub(crate) fn clear(&mut self, memo: bool) {
        let used = if memo { MEMO_SLOTS } else { RING_MISSES };
        self.rows[..used].fill((0, 0));
        self.next = 0;
    }

    /// Whether the miss of `[va, va + len)` is kept: the memo's one row, or the
    /// ring's last [`RING_MISSES`].
    pub(crate) fn probe(&self, va: u64, len: u64, memo: bool) -> bool {
        if memo {
            let (mva, mlen) = self.rows[row(va)];
            return mva == va && len <= mlen;
        }
        self.rows[..RING_MISSES].iter().any(|&(mva, mlen)| mva == va && len <= mlen)
    }

    /// Keeps `[va, va + len)` as a miss: its row (evicting whatever was there),
    /// or the next place of the ring.
    pub(crate) fn keep(&mut self, va: u64, len: u64, memo: bool) {
        if memo {
            let at = row(va);
            self.rows[at] = (va, len);
            return;
        }
        self.rows[self.next] = (va, len);
        self.next = (self.next + 1) & (RING_MISSES - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Addresses on rows of their own, so what the memo does is not another
    /// address's hash: `count` of them, page-spaced.
    fn spread(count: usize) -> Vec<u64> {
        let mut addrs: Vec<u64> = Vec::new();
        for i in 0..1_000_000u64 {
            let va = 0x1000_0000 + (i << 12);
            if !addrs.iter().any(|&a| row(a) == row(va)) {
                addrs.push(va);
            }
            if addrs.len() == count {
                break;
            }
        }
        assert_eq!(addrs.len(), count, "{count} addresses on rows of their own");
        addrs
    }

    /// A frame's segments name hundreds of addresses that no wrap holds, and
    /// the same ones every frame (`13,491` a frame in `n27-walk-best-b`). The
    /// ring answers the last 16 of a batch and sends every other lookup of one
    /// back to `WRAPS`; the memo keeps the whole working set, so the second
    /// lookup of each is answered here.
    #[test]
    fn the_memo_keeps_a_batchs_misses_where_the_ring_does_not() {
        let addrs = spread(32);
        let mut ring = Misses::new();
        for &va in &addrs {
            ring.keep(va, 16, false);
        }
        assert!(!ring.probe(addrs[0], 16, false), "the ring forgot the first one");
        assert!(ring.probe(addrs[31], 16, false), "and holds the last");
        let mut memo = Misses::new();
        for &va in &addrs {
            memo.keep(va, 16, true);
        }
        for &va in &addrs {
            assert!(memo.probe(va, 16, true), "{va:#x} is kept by its row");
        }
    }

    /// A row is one address, kept with the range it was checked for: a longer
    /// range was never looked at, and another address on the row takes it.
    #[test]
    fn a_row_is_one_address_and_one_range() {
        let addrs = spread(2);
        let mut memo = Misses::new();
        memo.keep(addrs[0], 16, true);
        assert!(memo.probe(addrs[0], 16, true));
        assert!(!memo.probe(addrs[0], 17, true), "a longer range was not checked");
        assert!(!memo.probe(addrs[1], 16, true), "another address is not kept");
        let collide = (0..1_000_000u64)
            .map(|i| 0x2000_0000 + (i << 12))
            .find(|&va| row(va) == row(addrs[0]))
            .expect("another address on the same row");
        memo.keep(collide, 16, true);
        assert!(memo.probe(collide, 16, true));
        assert!(!memo.probe(addrs[0], 16, true), "the row holds what was put there last");
    }

    /// A wrap arriving (or a sweep) drops what was kept: the address may be
    /// held now.
    #[test]
    fn a_clear_drops_what_the_memo_kept() {
        let addrs = spread(1);
        let mut memo = Misses::new();
        memo.keep(addrs[0], 16, true);
        assert!(memo.probe(addrs[0], 16, true));
        memo.clear(true);
        assert!(!memo.probe(addrs[0], 16, true));
    }

    /// Off, a clear still drops every miss the ring kept.
    #[test]
    fn a_clear_drops_what_the_ring_kept() {
        let addrs = spread(RING_MISSES);
        let mut ring = Misses::new();
        for &va in &addrs {
            ring.keep(va, 16, false);
        }
        assert!(addrs.iter().all(|&va| ring.probe(va, 16, false)));
        ring.clear(false);
        assert!(addrs.iter().all(|&va| !ring.probe(va, 16, false)));
    }
}
