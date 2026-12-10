//! mac: title memory as Metal buffers, with no copy (`MIX_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use super::Handle;
use super::budget::{SpanRow, cold_age, reap_cold, retirable_spans};

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True for an owned span whose only consumers use its root pair. A
    /// general byte-range lookup clears this before it can create a texture
    /// view or a persistent descriptor backed by this span.
    root_only: AtomicBool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
    /// The frame this wrap was last handed to GPU work (`translate`, `span`)
    /// or its pages were named in a page table (`reachable`,
    /// `super::pages::name_buffer`): a wrap nothing has used for
    /// `MIX_METAL_WRAP_IDLE_FRAMES` may have its pages unnamed and leave
    /// the GPU's residency set ([`evict_idle`]), and is named and put back
    /// before the next submission that reaches it.
    pub(crate) last_frame: AtomicU64,
    /// The allocation this wrap's start belongs to (`VirtualQuery`'s
    /// `AllocationBase` when it was made; owned wraps only): memory freed and
    /// committed again at the same address has another one, so the wrap goes
    /// (`MIX_METAL_RELEASE_FREED`).
    pub(crate) allocation: usize,
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Wraps by their start.
static WRAPS: RwLock<BTreeMap<usize, Wrap>> = RwLock::new(BTreeMap::new());
/// Ranges asked for that ran past their wrap, lookups that found none, and
/// lookups of an address of 0.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Lookups that asked where an address of 0 is: an unset slot, not title
/// memory a wrap could hold. Counted apart from [`MISSES`], which is what the
/// title named and the port could not place.
static MISS_AT_ZERO: AtomicU64 = AtomicU64::new(0);
/// Pages wrapped on demand for a draw's buffer slot, where a lookup found no
/// wrap and the title had the memory there ([`translate_slot`]).
static ON_DEMAND_WRAPS: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Wrap and span retirements, and new wraps landing next to a touched one, each
/// recorded in a ring with what changed (`crate::epoch_rings`), so `queue::pump`
/// skips `stream.resolved` unless a segment's own wraps moved
/// (`MIX_METAL_FINE_EPOCHS`, on; `=0` compares the epochs whole as the one
/// `MOVE_EPOCH` did).
pub(crate) use crate::epoch_rings::{
    epochs, fine_on, mode as epochs_mode, note_grown, note_removed as note_removed_wraps,
    take_notes as take_epoch_notes, valid,
};

/// Wraps unnamed and taken out of the GPU residency set since the run began,
/// and their bytes; wraps named again since; and the pairs whose pages are
/// named again (`readd_at`, `readd_place`).
static EVICTED: AtomicU64 = AtomicU64::new(0);
static EVICT_BYTES: AtomicU64 = AtomicU64::new(0);
static RENAMED: AtomicU64 = AtomicU64::new(0);
/// Bumped for every wrap whose pages are unnamed ([`evict_idle`]), so a
/// thread's cached places (whose pair ids may now name the null pair) are
/// dropped.
static EVICT_EPOCH: AtomicU64 = AtomicU64::new(0);
/// The candidates the last sweep found, for the frame line.
static LAST_CANDIDATES: AtomicU64 = AtomicU64::new(0);

/// Wraps one sweep may unname and take out of the GPU's reach, and the bytes
/// they may hold: every change to the set is a kernel operation on it and a
/// page table is rewritten under the wraps' lock, so the sweeps are gentle,
/// as with the budget's own share (`super::budget::choose`).
const EVICTS_PER_SWEEP: usize = 256;
const EVICT_BYTES_PER_SWEEP: u64 = 512 << 20;
/// Spans one sweep of the cold reap retires where the device is under no
/// pressure: macbox-gdk `93de3b7` took phase 10's cap from 256 to 32 for the
/// same reason, that a pass which frees as much as it can hold `BUILDING.write()`
/// long enough to stall descriptor syncs and submissions for tens of
/// milliseconds during fast streaming. Sweeps are 15 frames or 2 s apart
/// (`sweep_due`), so this still lets go of more than the draws make.
const COLD_EVICTS_PER_SWEEP: usize = 32;

/// The frame this wrap was last used in.
#[inline]
fn stamp(w: &Wrap) {
    w.last_frame.store(crate::frame::current(), Ordering::Relaxed);
}

/// The first address in `[va, va + len)` no wrap holds, found by walking from
/// the wrap holding `va` to the wrap that starts where it ends, and so on;
/// `None` where wraps hold all of it. Where a view of the range is cut short,
/// this is the page a wrap must arrive on for the view to be made whole.
///
/// From macbox-gdk cd4a2e5d14.
pub(crate) fn first_gap(va: u64, len: u64) -> Option<u64> {
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let end = va.saturating_add(len);
    let mut at = va;
    while at < end {
        match map.range(..=at as usize).next_back() {
            Some((&start, w)) if (at as usize) - start < w.len => at = (start + w.len) as u64,
            _ => return Some(at),
        }
    }
    None
}

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Returns `true` if every wrap/span recorded in `pins` at `(unmap_epoch,
/// grow_epoch)` is still in place, so `queue::pump` can submit the segment with
/// the addresses it recorded instead of resolving them again
/// (`crate::epoch_rings::valid`).
pub(crate) fn segment_valid(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    valid(
        pins.had_miss,
        &pins.wrap_ids,
        &pins.short_root_ends,
        unmap_epoch,
        grow_epoch,
    )
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

fn find(map: &BTreeMap<usize, Wrap>, va: usize) -> Option<Place> {
    let (&start, w) = map.range(..=va).next_back()?;
    let offset = va - start;
    (offset < w.len).then(|| {
        if !w.touched.load(Ordering::Relaxed) {
            w.touched.store(true, Ordering::Release);
        }
        stamp(w);
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    })
}

/// Returns the exclusive end address of the live wrap containing `at`, if any.
/// Used by descriptor-heap sync (`MIX_METAL_SYNC_FAST=1`) to avoid per-page
/// `VirtualQuery` syscalls when write-watch page protections split an
/// `XMemVirtualAlloc` region into 64 KiB fragments.
pub(crate) fn wrapped_run_end(at: usize) -> Option<usize> {
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&start, w) = map.range(..=at).next_back()?;
    let end = start.saturating_add(w.len);
    (at < end).then_some(end)
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
#[track_caller]
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 16 << 20;
    const MAX_BUF: u64 = 32 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) if len <= MAX_BUF => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(CHUNK - 1)).max(start);
            let hi = lo.saturating_add(2 * CHUNK).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    let va_u = va as usize;
    let mut map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&first, w) = match map.range(..=va_u).next_back() {
        Some((s, w)) if va_u - *s < w.len => (s, w),
        _ => {
            drop(map);
            if ensure_lazy_wrapped(va_u, 1) {
                map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
                match map.range(..=va_u).next_back() {
                    Some((s, w)) if va_u - *s < w.len => (s, w),
                    _ => {
                        MISSES.fetch_add(1, Ordering::Relaxed);
                        note_miss();
                        return None;
                    }
                }
            } else {
                MISSES.fetch_add(1, Ordering::Relaxed);
                note_miss();
                return None;
            }
        }
    };
    let first_end = first + w.len;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let (found, short_root_end) = if first_end >= hi_limit || !map.contains_key(&first_end) {
        (find(&map, va_u), (first_end < hi_limit).then_some(first_end))
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || !map.contains_key(&(s + l)))
                })
                .map(|(&(s, l), w)| {
                    stamp(w);
                    let offset = va_u - s;
                    (
                        Place {
                            handle: w.handle,
                            offset: (w.base_offset + offset) as u64,
                            wrap_offset: offset as u64,
                            gpu: w.gpu + offset as u64,
                            left: w.len - offset,
                            id: w.id,
                            wrap_id: w.wrap_id,
                        },
                        (s + l < hi_limit).then_some(s + l),
                    )
                })
        };
        if let Some((p, short_end)) = fast_span {
            (Some(p), short_end)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get(&run_end) else { break };
                run_end += next.len;
            }
            let short_end = (run_end < hi_limit).then_some(run_end);
            static PREFER_SECTION: OnceLock<bool> = OnceLock::new();
            let prefer_section = *PREFER_SECTION.get_or_init(|| crate::switch::on("MIX_METAL_ROOT_SECTION_SPANS"));
            (
                span_for_root_view(&map, va_u, first, run_end, lo_limit, prefer_section, buf.is_some())
                    .or_else(|| find(&map, va_u)),
                short_end,
            )
        }
    };
    // A root view over a wrap a sweep unnamed (`evict_idle`) names its pages
    // and puts its memory back before the submission that binds it. A span's
    // place does not match the wrap's own instance id, and is left as it is.
    let found = match found {
        Some(p) if p.id.is_none() => {
            drop(map);
            readd_place(va, p).or(Some(p))
        }
        other => other,
    };
    if let Some(end) = short_root_end {
        note_short_root(end);
    }
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        super::budget::touch(p.handle);
    }
    found
}

/// Coalesce earlier pages for nearby root bindings. If all requested bytes
/// already share one physical Metal buffer, keep that zero-copy representation
/// when a preceding title page belongs to another buffer or physical offset.
fn root_span_start(map: &BTreeMap<usize, Wrap>, first: usize, end: usize, lo_limit: usize, prefer_section: bool) -> usize {
    let head = &map[&first];
    let one_section = prefer_section && map.range(first..end).all(|(&at, w)| {
        w.handle == head.handle && head.base_offset.checked_add(at - first) == Some(w.base_offset)
    });
    let mut start = first;
    while start > lo_limit {
        let Some((&at, prev)) = map.range(..start).next_back() else { break };
        if at + prev.len != start || at < lo_limit {
            break;
        }
        if one_section && (prev.handle != head.handle || prev.base_offset.checked_add(first - at) != Some(head.base_offset)) {
            break;
        }
        start = at;
    }
    start
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. Under `WRAPS`' read lock (`map`).
fn span_for_root_view(
    map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize,
    prefer_section: bool, registered_buffer: bool,
) -> Option<Place> {
    let place_of = |start: usize, w: &Wrap| {
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                stamp(w);
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            stamp(w);
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let run_start = root_span_start(map, first, run_end, lo_limit, prefer_section);
    let first_wrap = map.get(&run_start)?;
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    stamp(first_wrap);
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        stamp(next);
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let _span_build;
    let (mut wrap, new_handle) = if same_section {
        _span_build = None;
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                root_only: AtomicBool::new(false),
                touched: AtomicBool::new(true),
                last_frame: AtomicU64::new(crate::frame::current()),
                allocation: 0,
            },
            None,
        )
    } else {
        let m = super::metal()?;
        _span_build = begin_span_creation(run_start);
        if _span_build.is_some() {
            let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
            let exact = (run_start, run_len);
            if let Some(key) = find_key(&spans, cur).or_else(|| spans.contains_key(&exact).then_some(exact)) {
                let existing = spans.get_mut(&key).unwrap();
                if existing.id.is_none() {
                    existing.id = super::pages::add_pair(existing.gpu, existing.len as u64);
                }
                stamp(existing);
                AVOIDED_SPAN_CREATIONS.note_created(run_len);
                return Some(place_of(key.0, existing));
            }
        }
        let made = wrap_writable(m, run_start, run_len)?;
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                root_only: AtomicBool::new(true),
                touched: AtomicBool::new(true),
                last_frame: AtomicU64::new(crate::frame::current()),
                allocation: 0,
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            // A span of its own is another Metal buffer over these pages: it
            // is in the residency set with them, so it may leave it under the
            // same rule (`crate::metal_residency`), and it must, or the pages
            // stay resident through it. A virtual span shares a wrap's buffer
            // and is never registered.
            if wrap.owned {
                super::budget::register_span(wrap.handle, run_len as u64, run_start as u64);
                let source = if registered_buffer { &ROOT_BUFFER_SPANS } else { &ROOT_WINDOW_SPANS };
                source.note_created(run_len);
            }
            if prefer_section && !wrap.owned && run_start > lo_limit
                && map.range(lo_limit..run_start).next_back().is_some_and(|(&at, prev)| at + prev.len == run_start)
            {
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| tracing::info!(run_len, "metal root view reused a physical section at a preceding mapping boundary"));
            }
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        RACED_SPAN_CREATIONS.note_created(run_len);
        m.release(handle);
    }
    existing
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

/// Serialize a native span allocation and its publication by backing start.
/// Lock order is `WRAPS` (read), then the stripe, then `SPANS`. Never acquire
/// a stripe while holding `SPANS`, and leave span lookups free of stripes.
fn begin_span_creation(start: usize) -> Option<std::sync::MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("MIX_METAL_SERIALIZE_SPAN_CREATION")) {
        return None;
    }
    const STRIPES: usize = 128;
    static CREATION: [Mutex<()>; STRIPES] = [const { Mutex::new(()) }; STRIPES];
    let page = start >> 16;
    let stripe = (page ^ (page >> 7)) & (STRIPES - 1);
    Some(CREATION[stripe].lock().unwrap_or_else(|err| err.into_inner()))
}

/// Cumulative creations of native buffers over several title mappings. A
/// virtual span reuses an existing buffer and does not count as an allocation.
struct SpanCreations {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl SpanCreations {
    const fn new() -> Self {
        Self { count: AtomicU64::new(0), bytes: AtomicU64::new(0) }
    }

    fn note_created(&self, len: usize) {
        if trace_span_creations() {
            self.count.fetch_add(1, Ordering::Relaxed);
            self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        }
    }

    fn totals(&self) -> (u64, u64) {
        (self.count.load(Ordering::Relaxed), self.bytes.load(Ordering::Relaxed) >> 20)
    }
}

fn trace_span_creations() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_TRACE_SPAN_CREATIONS"))
}

static ROOT_BUFFER_SPANS: SpanCreations = SpanCreations::new();
static ROOT_WINDOW_SPANS: SpanCreations = SpanCreations::new();
static DIRECT_SPANS: SpanCreations = SpanCreations::new();
static RACED_SPAN_CREATIONS: SpanCreations = SpanCreations::new();
static AVOIDED_SPAN_CREATIONS: SpanCreations = SpanCreations::new();

#[derive(Default)]
struct DirectSpanSizes {
    count: u64,
    requested: u64,
    allocated: u64,
    largest: u64,
}

static DIRECT_SPAN_SITES: Mutex<BTreeMap<&'static std::panic::Location<'static>, DirectSpanSizes>> = Mutex::new(BTreeMap::new());

#[track_caller]
fn note_direct_span(requested: usize, allocated: usize) {
    if !trace_span_creations() {
        return;
    }
    DIRECT_SPANS.note_created(allocated);
    let mut sites = DIRECT_SPAN_SITES.lock().unwrap_or_else(|e| e.into_inner());
    let sizes = sites.entry(std::panic::Location::caller()).or_default();
    sizes.count += 1;
    sizes.requested += requested as u64;
    sizes.allocated += allocated as u64;
    sizes.largest = sizes.largest.max(allocated as u64);
}

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
}

struct WrapCache {
    active: u32,
    next: usize,
    /// The eviction epoch the entries were made in: a sweep that unnamed a
    /// wrap's pages (`evict_idle`) changes every pair id under them.
    epoch: u64,
    /// The wrap epoch the cached misses were made in. A wrap can be made
    /// inside the same batch (`wrap_lazy_chunk` takes no `BUILDING`, and
    /// `translate_root_view` bypasses this cache), and it bumps `WRAP_EPOCH`,
    /// not `EVICT_EPOCH`: a miss that outlived it would answer `Miss` for an
    /// address `WRAPS` now holds.
    wrap_epoch: u64,
    entries: [CachedWrap; 32],
    /// Negative cache of `(va, max_checked_len)` that missed both `WRAPS` and
    /// `LAZY_RANGES` while `BUILDING.read()` is held (`crate::wrap_memo`): a
    /// ring of 16, or with `MIX_METAL_WRAP_MEMO=1` a row per address.
    misses: crate::wrap_memo::Misses,
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            next: 0,
            epoch: 0,
            wrap_epoch: 0,
            entries: [CachedWrap {
                start: 0,
                end: 0,
                base_offset: 0,
                base_gpu: 0,
                handle: 0,
                id: None,
                wrap_id: 0,
            }; 32],
            misses: crate::wrap_memo::Misses::new(),
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// Scoped guard activating the thread-local 8-entry wrap translation cache.
/// Caller MUST hold `BUILDING.read()` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read()`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                c.next = 0;
                for e in &mut c.entries {
                    e.end = 0;
                }
                c.misses.clear(crate::wrap_memo::on());
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
            if c.active == 0 {
                for e in &mut c.entries {
                    e.end = 0;
                }
                c.misses.clear(crate::wrap_memo::on());
            }
        });
    }
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
#[track_caller]
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// [`translate`] for a draw's buffer slot: a vertex or index address the
/// title named. When no wrap holds it and the title has memory committed
/// under it, that page is wrapped now and the lookup made again
/// (`crate::slot_miss`): the bytes are there, only the port's wrap for them
/// is missing (`wrap_committed` saw no commit, or Metal refused the no-copy
/// buffer of a lazily deferred chunk, [`wrap_lazy_chunk`]).
///
/// `MIX_VB_WRAP_RETRY=1` makes that repair ([`crate::slot_miss::retry_on`],
/// off by default); with it off a miss is answered as before and the address
/// space is not queried. The draw's own list lock is the caller's, not this
/// one's, and this takes no `BUILDING`: a heap sync holds `BUILDING` for read
/// and resolves addresses inside it (`descriptor::metal::sync_changed_serial`),
/// so a `BUILDING.write()` here would wait on the thread that holds it. Only
/// [`WRAPS`] is taken, for the insert ([`wrap_page_holding`]).
///
/// Not taking `BUILDING` is also what `unwrap` takes before it removes a wrap,
/// so a title free that lands between the commit this reads and the insert is
/// open to it, exactly as a lazily wrapped chunk's has been since lazy commits
/// shipped: same window, same exposure, and closing both is one change.
pub(crate) fn translate_slot(va: u64, len: u64) -> Option<Place> {
    if let Some(p) = translate(va, len) {
        return Some(p);
    }
    let retry = crate::slot_miss::retry_on();
    if crate::slot_miss::unheld(false, retry, || committed_page(va)) == crate::slot_miss::Unheld::WrapPage
        && wrap_page_holding(va)
    {
        return translate(va, len);
    }
    None
}

/// Whether the title has memory committed under `va`, within the 64 KiB page
/// that holds it: a reservation's hole has none, and a no-copy buffer over one
/// would fault when the GPU read it, so the page the buffer covers is asked
/// for whole.
fn committed_page(va: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    const PAGE: usize = 64 << 10;
    if va == 0 {
        return false;
    }
    let end = ((va as usize) & !(PAGE - 1)).saturating_add(PAGE);
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    let found = unsafe { VirtualQuery(va as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    found != 0
        && info.State == MEM_COMMIT
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= end
}

/// Wraps the 64 KiB page holding `va` when no wrap overlaps it, and returns
/// whether it did. This is the wrap the title's commit should have made and
/// the port has not ([`translate_slot`]): one page, and a page another wrap
/// already covers is left alone rather than torn down, since a draw records
/// here and a teardown drains the GPU.
///
/// Its check and its insert are both under [`WRAPS`]'s own write lock - the
/// table `wrap`, [`wrap_lazy_chunk`] and `unwrap` share - so no other wrap
/// can be inserted, removed or renamed under it, and the re-check after the
/// buffer is made drops the one made for a page that was wrapped meanwhile.
/// The Metal buffer is made before the lock is taken (as
/// [`wrap_lazy_chunk`] does), so readers are not stalled over
/// `VirtualProtect` and `newBufferWithBytesNoCopy`. `BUILDING` is not taken:
/// lock order is `BUILDING` -> [`WRAPS`], and a holder of `WRAPS` waits for
/// nothing.
fn wrap_page_holding(va: u64) -> bool {
    const PAGE: usize = 64 << 10;
    let Some(m) = super::metal() else { return false };
    let at = (va as usize) & !(PAGE - 1);
    let end = at.saturating_add(PAGE);
    // No page at 0: `translate` answers an address of 0 with nothing at all
    // (an unset slot, not a miss to repair), and a wrap keyed 0 would be found
    // by no lookup.
    if at == 0 {
        return false;
    }
    let overlaps = |map: &BTreeMap<usize, Wrap>| {
        map.range(..end).next_back().is_some_and(|(&s, w)| s.saturating_add(w.len) > at)
    };
    if overlaps(&WRAPS.read().unwrap_or_else(|e| e.into_inner())) {
        return false;
    }
    let Some(w) = wrap_writable(m, at, PAGE) else { return false };
    let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    if overlaps(&map) {
        drop(map);
        m.release(w.handle);
        return false;
    }
    let adjacent = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
        || map.get(&end).is_some_and(|next| next.touched.load(Ordering::Acquire));
    let id = super::pages::added(at as u64, PAGE as u64, w.gpu);
    map.insert(
        at,
        Wrap {
            len: PAGE,
            handle: w.handle,
            base_offset: 0,
            gpu: w.gpu,
            id,
            wrap_id: next_wrap_id(),
            owned: true,
            root_only: AtomicBool::new(false),
            touched: AtomicBool::new(false),
            last_frame: AtomicU64::new(crate::frame::current()),
            allocation: allocation_base(at),
        },
    );
    WRAPPED.fetch_add(PAGE as u64, Ordering::Relaxed);
    WRAP_EPOCH.fetch_add(1, Ordering::Release);
    if adjacent {
        note_grown(at);
    }
    drop(map);
    super::budget::register(w.handle, PAGE as u64);
    let seen = ON_DEMAND_WRAPS.fetch_add(1, Ordering::Relaxed);
    if seen.is_multiple_of(64) {
        tracing::debug!(
            at = format_args!("{at:#x}"),
            wraps = seen + 1,
            "metal: wrapped a page a draw named that no wrap held"
        );
    }
    true
}

/// Resolves a raw or structured SRV with the complete byte range declared
/// by its descriptor. Large owned spans can omit unrelated boundary pages.
#[track_caller]
pub(crate) fn translate_buffer_srv(va: u64, len: u64) -> Option<Place> {
    static COMPACT: OnceLock<bool> = OnceLock::new();
    let compact = *COMPACT.get_or_init(|| crate::switch::on("MIX_METAL_COMPACT_BUFFER_SRVS"));
    translate_checked_with_padding(va, len, compact).map(|(p, _)| p)
}

/// Refresh a page already known to Metal. GPU feedback is speculative and
/// must leave lazy CPU allocations to the normal resource-binding path.
pub(crate) fn touch_shader_page(va: u64) -> Option<u32> {
    let place = {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        find(&map, va as usize)?
    };
    let place = if place.id.is_some() { place } else { readd_place(va, place)? };
    super::budget::touch(place.handle);
    place.id
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `unmap_epoch` is unchanged) rather than a multi-wrap span.
#[track_caller]
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    translate_checked_with_padding(va, len, false)
}

#[track_caller]
fn translate_checked_with_padding(va: u64, len: u64, compact: bool) -> Option<(Place, bool)> {
    if va == 0 {
        // An unset slot: the title named no address at all, so no wrap could
        // hold it and none is missing (`wrap_page_holding` has no page at 0
        // either). Counted apart, so the frame line's misses stay the
        // addresses the title named and the port could not place.
        MISS_AT_ZERO.fetch_add(1, Ordering::Relaxed);
        if !fine_on() {
            note_miss();
        }
        return None;
    }
    // Read once: a lookup runs tens of thousands of times a frame.
    let memo = crate::wrap_memo::on();
    enum CacheLookup {
        Hit(Place),
        Miss,
        Unknown,
    }
    match WRAP_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.active == 0 {
            return CacheLookup::Unknown;
        }
        let epoch = EVICT_EPOCH.load(Ordering::Acquire);
        if c.epoch != epoch {
            // A sweep unnamed a wrap's pages (`evict_idle`): every cached
            // place's pair id may name the null pair now.
            c.epoch = epoch;
            for e in &mut c.entries {
                e.end = 0;
            }
            c.misses.clear(memo);
        }
        let wrap_epoch = WRAP_EPOCH.load(Ordering::Acquire);
        if c.wrap_epoch != wrap_epoch {
            // A wrap was made since these misses were cached: the address one
            // of them answered `Miss` for may be in it now, this batch's own
            // wrap included. Only the misses go; the places still hold.
            c.wrap_epoch = wrap_epoch;
            c.misses.clear(memo);
        }
        let Some(end_need) = va.checked_add(len.max(1)) else {
            return CacheLookup::Unknown;
        };
        for e in &c.entries {
            if e.end != 0 && va >= e.start && end_need <= e.end {
                let d = va - e.start;
                return CacheLookup::Hit(Place {
                    handle: e.handle,
                    offset: e.base_offset + d,
                    wrap_offset: d,
                    gpu: e.base_gpu + d,
                    left: (e.end - va) as usize,
                    id: e.id,
                    wrap_id: e.wrap_id,
                });
            }
        }
        if c.misses.probe(va, len, memo) {
            return CacheLookup::Miss;
        }
        CacheLookup::Unknown
    }) {
        CacheLookup::Hit(hit) => {
            collect(hit.handle, hit.wrap_id);
            super::budget::touch(hit.handle);
            return Some((hit, true));
        }
        CacheLookup::Miss => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            if memo {
                // Answered by the memo, not by `WRAPS`: the counter that shows
                // the switch fired.
                crate::wrap_memo::note_hit();
            }
            note_miss();
            return None;
        }
        CacheLookup::Unknown => {}
    }
    let mut map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut place = find(&map, va as usize);
    if (place.is_none() || place.is_some_and(|p| (p.left as u64) < len))
        && has_lazy_overlap(va as usize, (len as usize).max(1))
    {
        drop(map);
        ensure_lazy_wrapped(va as usize, (len as usize).max(1));
        map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        place = find(&map, va as usize);
    }
    let mut is_single = true;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize, compact) {
            Some(span) => {
                is_single = false;
                Some(span)
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    c.misses.keep(va, len, memo);
                }
            });
            None
        }
        other => other,
    };
    let found = if is_single && found.is_some_and(|p| p.id.is_none()) {
        // A sweep unnamed this wrap's pages while it was idle (`evict_idle`):
        // the work about to be recorded reaches it, so its pages are named and
        // its memory is put back before the submission. A span's place has no
        // pair of its own (`span`), and its wraps' pages are named by their
        // own ids.
        drop(map);
        found.and_then(|p| readd_place(va, p))
    } else {
        found
    };
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        // The GPU work now names this memory: it stays in the residency set
        // (and comes back into it if it had left, `crate::metal_residency`).
        super::budget::touch(p.handle);
        if p.id.is_some() && is_single && (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let idx = c.next;
                    c.entries[idx] = CachedWrap {
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                    };
                    c.next = (idx + 1) & 31;
                    c.epoch = EVICT_EPOCH.load(Ordering::Acquire);
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
#[track_caller]
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize, compact: bool) -> Option<Place> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        if w.root_only.load(Ordering::Relaxed) {
            w.root_only.store(false, Ordering::Relaxed);
        }
        stamp(w);
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    stamp(w);
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        let next = map.get(&run_end)?;
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        stamp(next);
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        run_end += next.len;
    }
    let orig_run_end = run_end;
    let orig_run_len = orig_run_end - first;
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let mut _span_build;
    let (run_start, run_len, wrap, new_handle) = if same_section {
        _span_build = None;
        (
            first,
            orig_run_len,
            Wrap {
                len: orig_run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                root_only: AtomicBool::new(false),
                touched: AtomicBool::new(true),
                last_frame: AtomicU64::new(crate::frame::current()),
                allocation: 0,
            },
            None,
        )
    } else {
        // Coalesce tiny cross-section owned spans to aligned 256 KiB chunks (up to 1 MiB)
        // so adjacent 64 KiB physical views share one MTLBuffer without wiring
        // megabytes of untouched pages on small unified-memory Macs.
        const SPAN_CHUNK: usize = 256 << 10;
        const MAX_COALESCE: usize = 1 << 20;
        let mut run_start = first;
        if compact && orig_run_len >= MAX_COALESCE {
            run_start = (va & !(SPAN_CHUNK - 1)).max(first);
            run_end = end.checked_next_multiple_of(SPAN_CHUNK).unwrap_or(orig_run_end).min(orig_run_end);
        } else if orig_run_len < MAX_COALESCE {
            let lo_limit = first & !(SPAN_CHUNK - 1);
            let hi_target = ((run_end.saturating_add(SPAN_CHUNK - 1)) & !(SPAN_CHUNK - 1))
                .min(lo_limit.saturating_add(MAX_COALESCE));
            while run_start > lo_limit {
                let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
                if prev_start + prev.len != run_start || prev_start < lo_limit {
                    break;
                }
                if !prev.touched.load(Ordering::Relaxed) {
                    prev.touched.store(true, Ordering::Release);
                }
                stamp(prev);
                run_start = prev_start;
            }
            while run_end < hi_target {
                let Some(next) = map.get(&run_end) else { break };
                if run_end + next.len > hi_target {
                    break;
                }
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                stamp(next);
                run_end += next.len;
            }
        }
        let coal_len = run_end - run_start;
        let m = super::metal()?;
        _span_build = begin_span_creation(run_start);
        if _span_build.is_some() {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = find_span(&spans) {
                AVOIDED_SPAN_CREATIONS.note_created(coal_len);
                return Some(p);
            }
        }
        let (final_start, final_len, made) = if let Some(made) = wrap_writable(m, run_start, coal_len) {
            (run_start, coal_len, made)
        } else if run_start != first || coal_len != orig_run_len {
            drop(_span_build.take());
            _span_build = begin_span_creation(first);
            if _span_build.is_some() {
                let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
                if let Some(p) = find_span(&spans) {
                    AVOIDED_SPAN_CREATIONS.note_created(orig_run_len);
                    return Some(p);
                }
            }
            let made = wrap_writable(m, first, orig_run_len)?;
            (first, orig_run_len, made)
        } else {
            return None;
        };
        if compact && final_len < orig_run_len {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                tracing::info!(requested_bytes = len, span_bytes = final_len, original_bytes = orig_run_len,
                    "metal compacted a read-only descriptor span");
            });
        }
        (
            final_start,
            final_len,
            Wrap {
                len: final_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                root_only: AtomicBool::new(false),
                touched: AtomicBool::new(true),
                last_frame: AtomicU64::new(crate::frame::current()),
                allocation: 0,
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(run_start, run_len)) {
            w.root_only.store(false, Ordering::Relaxed);
            let offset = va - run_start;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            if wrap.owned {
                super::budget::register_span(wrap.handle, run_len as u64, run_start as u64);
                note_direct_span(len, run_len);
            }
            spans.insert((run_start, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            RACED_SPAN_CREATIONS.note_created(run_len);
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - run_start;
    Some(Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    })
}

/// [`readd_at`] for a place `translate` found under `WRAPS`' read lock, which
/// it has dropped: the same wrap (by instance id) still holds `va`.
fn readd_place(va: u64, stale: Place) -> Option<Place> {
    let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let &start = map.range(..=va as usize).next_back().map(|(s, _)| s)?;
    let offset = va as usize - start;
    let (handle, base, gpu, len, wrap_id) = {
        let w = map.get(&start)?;
        if w.wrap_id != stale.wrap_id || offset >= w.len {
            return None;
        }
        (w.handle, w.base_offset, w.gpu, w.len, w.wrap_id)
    };
    if let Some(w) = map.get_mut(&start)
        && w.id.is_none()
    {
        w.id = super::pages::added(start as u64, len as u64, gpu);
        super::budget::touch(handle);
        RENAMED.fetch_add(1, Ordering::Relaxed);
    }
    Some(Place {
        handle,
        offset: (base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: gpu + offset as u64,
        left: len - offset,
        id: map.get(&start)?.id,
        wrap_id,
    })
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                root_only: AtomicBool::new(false),
                touched: AtomicBool::new(false),
                last_frame: AtomicU64::new(crate::frame::current()),
                allocation: 0,
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            note_grown(at);
        }
        drop(map);
        drop(_building);
        // The view's own wrap is in use from now on, not the section behind it:
        // one 64 KiB view of a 4 MiB section used to put the whole section, and
        // so every other view's memory, back in the residency set for the
        // budget's age. The section comes back when a draw or dispatch
        // translates one of its views, or a shader's address in it is named
        // (`reachable`), which is the only way the GPU reaches it.
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// Committed `XMemVirtualAlloc` regions deferred from eager Metal wrapping
/// (start -> len). Wrapping CPU-only game heaps eagerly pins ~2.5-3 GiB in
/// `device.currentAllocatedSize` on 18 GB Macs even though the GPU never reads
/// them; if any GPU operation touches an address here, [`ensure_lazy_wrapped`]
/// wraps only the aligned region covering that access on demand.
static LAZY_COMMITS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static LAZY_NONEMPTY: AtomicBool = AtomicBool::new(false);
/// Smaller alignment for a 16 GB streaming comparison. The default keeps
/// the 4 MiB windows used by the launch profile.
fn lazy_chunk_bytes() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        if std::env::var("MIX_METAL_LAZY_CHUNK_MB").is_ok_and(|value| value.trim() == "2") {
            tracing::info!("MIX_METAL_LAZY_CHUNK_MB=2: align lazy Metal wraps to 2 MiB");
            2 << 20
        } else {
            4 << 20
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LazyMode {
    Off,
    Cpu,
    All,
}

fn lazy_commit_mode() -> LazyMode {
    static MODE: OnceLock<LazyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let small = crate::metal_residency::small_mac();
        match std::env::var("MIX_METAL_LAZY_COMMITS").ok().as_deref().map(str::trim) {
            Some("0" | "off" | "none") => LazyMode::Off,
            Some("all" | "1") => LazyMode::All,
            Some("cpu") => LazyMode::Cpu,
            _ => if small { LazyMode::All } else { LazyMode::Off },
        }
    })
}

fn has_lazy_overlap(va: usize, len: usize) -> bool {
    if !LAZY_NONEMPTY.load(Ordering::Relaxed) || len == 0 {
        return false;
    }
    let end = va.saturating_add(len);
    let lazy = LAZY_COMMITS.read().unwrap_or_else(|e| e.into_inner());
    if let Some((&s, &l)) = lazy.range(..=va).next_back()
        && s.saturating_add(l) > va
    {
        return true;
    }
    lazy.range(va..end).next().is_some()
}

fn remove_lazy_range(at: usize, len: usize) {
    if !LAZY_NONEMPTY.load(Ordering::Relaxed) {
        return;
    }
    let mut lazy = LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner());
    if len == 0 {
        lazy.remove(&at);
        if lazy.is_empty() {
            LAZY_NONEMPTY.store(false, Ordering::Release);
        }
        return;
    }
    let end = at.saturating_add(len);
    let mut keys: Vec<(usize, usize)> = Vec::new();
    if let Some((&s, &l)) = lazy.range(..=at).next_back()
        && s.saturating_add(l) > at
    {
        keys.push((s, l));
    }
    for (&s, &l) in lazy.range(at..end) {
        if !keys.last().is_some_and(|&(ps, _)| ps == s) {
            keys.push((s, l));
        }
    }
    for (s, l) in keys {
        lazy.remove(&s);
        let se = s.saturating_add(l);
        if s < at {
            lazy.insert(s, at - s);
        }
        if se > end {
            lazy.insert(end, se - end);
        }
    }
    if lazy.is_empty() {
        LAZY_NONEMPTY.store(false, Ordering::Release);
    }
}

/// Wraps the aligned portions of [`LAZY_COMMITS`] that cover `[va, va + len)`.
/// Returns true if at least one chunk was wrapped. Must be called with no `WRAPS` lock held.
fn ensure_lazy_wrapped(va: usize, len: usize) -> bool {
    if !has_lazy_overlap(va, len) {
        return false;
    }
    let req_end = va.saturating_add(len.max(1));
    let chunk_bytes = lazy_chunk_bytes();
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    {
        let mut lazy = LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner());
        let mut keys: Vec<(usize, usize)> = Vec::new();
        if let Some((&s, &l)) = lazy.range(..=va).next_back()
            && s.saturating_add(l) > va
        {
            keys.push((s, l));
        }
        for (&s, &l) in lazy.range(va..req_end) {
            if !keys.last().is_some_and(|&(ps, _)| ps == s) {
                keys.push((s, l));
            }
        }
        for (s, l) in keys {
            let se = s.saturating_add(l);
            let lo = (va.max(s) & !(chunk_bytes - 1)).max(s);
            let hi = req_end.min(se).checked_next_multiple_of(chunk_bytes).unwrap_or(se).min(se);
            if hi <= lo {
                continue;
            }
            lazy.remove(&s);
            if s < lo {
                lazy.insert(s, lo - s);
            }
            if se > hi {
                lazy.insert(hi, se - hi);
            }
            chunks.push((lo, hi - lo));
        }
        if lazy.is_empty() {
            LAZY_NONEMPTY.store(false, Ordering::Release);
        }
    }
    if chunks.is_empty() {
        return false;
    }
    static LOG_DEMAND: AtomicU64 = AtomicU64::new(0);
    for (c_at, c_len) in chunks {
        if LOG_DEMAND.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::info!(
                at = format_args!("{c_at:#x}"),
                mib = c_len >> 20,
                kib = c_len >> 10,
                "metal: lazily wrapped commit chunk on GPU access"
            );
        }
        wrap_lazy_chunk(c_at, c_len, crate::wrap_split::on());
    }
    true
}

/// Wraps a freshly materialized chunk `[at, at + len)` from [`LAZY_COMMITS`]
/// without taking `BUILDING.write()` (callers inside descriptor heap sync
/// already hold `BUILDING.read()`, and lazy chunks never replace existing
/// wraps). Lock order remains strictly `BUILDING` -> `WRAPS`.
#[track_caller]
fn wrap_lazy_chunk(at: usize, len: usize, split_on_refusal: bool) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    // Allocate the Metal wrap before taking `WRAPS.write()` so concurrent
    // readers are not stalled during `VirtualProtect` + `newBufferWithBytesNoCopy`.
    let Some(w) = wrap_writable(m, at, len) else {
        if trace_refused_wrap() {
            let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner());
            report_refused_wrap(&wraps, at, len, std::panic::Location::caller());
        }
        // A no-copy buffer cannot span a hole in the backing memory. Keep
        // the usable portions down to the console's 64 KiB GPU page size.
        let half = if split_on_refusal { crate::wrap_split::half(len) } else { 0 };
        if half != 0 {
            static SPLITS: AtomicU64 = AtomicU64::new(0);
            if SPLITS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(at = format_args!("{at:#x}"), len, "metal: splitting a refused lazy wrap");
            }
            wrap_lazy_chunk(at, half, true);
            wrap_lazy_chunk(at + half, len - half, true);
        } else if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(at = format_args!("{at:#x}"), len, "metal: lazy chunk could not be wrapped");
        }
        return;
    };
    let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let overlaps = map.range(..end).next_back().is_some_and(|(&s, prev)| s.saturating_add(prev.len) > at);
    if overlaps {
        drop(map);
        m.release(w.handle);
        return;
    }
    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
        || map.get(&end).is_some_and(|next| next.touched.load(Ordering::Acquire));
    let id = super::pages::added(at as u64, len as u64, w.gpu);
    map.insert(
        at,
        Wrap {
            len,
            handle: w.handle,
            base_offset: 0,
            gpu: w.gpu,
            id,
            wrap_id: next_wrap_id(),
            owned: true,
            root_only: AtomicBool::new(false),
            touched: AtomicBool::new(false),
            last_frame: AtomicU64::new(crate::frame::current()),
            allocation: allocation_base(at),
        },
    );
    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
    WRAP_EPOCH.fetch_add(1, Ordering::Release);
    if adj_touched {
        note_grown(at);
    }
    super::budget::register(w.handle, len as u64);
}

/// Handles an `XMemVirtualAlloc(MEM_COMMIT)` of `len` bytes at `at` with
/// console protection `protect` and XMem `flags`. CPU-only allocations (or
/// all commits of at least 1 MiB when `MIX_METAL_LAZY_COMMITS=all`) stay
/// lazily tracked until the GPU actually accesses them.
#[track_caller]
pub(crate) fn wrap_committed(at: usize, len: usize, protect: u32, flags: u64) {
    if super::metal().is_none() || len == 0 {
        return;
    }
    // Console GPU protection bits are 0x800..0x40000; XMem flags & 3 == 3 is
    // graphics memory (`memory_kinds.rs`).
    let gpu_bits = (protect & 0x7_f800) != 0;
    let is_graphics = (flags & 3) == 3;
    let is_cpu_only = !is_graphics && !gpu_bits;
    let defer = match lazy_commit_mode() {
        LazyMode::Off => false,
        LazyMode::Cpu => is_cpu_only && len >= (1 << 20),
        LazyMode::All => len >= (64 << 10),
    };
    if len >= (1 << 20) {
        tracing::info!(
            at = format_args!("{at:#x}"),
            mib = len >> 20,
            protect = format_args!("{protect:#x}"),
            flags = format_args!("{flags:#x}"),
            cpu_only = is_cpu_only,
            lazy = defer,
            "metal: XMemVirtualAlloc commit"
        );
    }
    if defer {
        remove_lazy_range(at, len);
        LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner()).insert(at, len);
        LAZY_NONEMPTY.store(true, Ordering::Release);
        return;
    }
    wrap(at, len);
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
#[track_caller]
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    // A title thread inside here holds `BUILDING` for write over most of it,
    // so a frame stuck in `sync_heaps` names the writer (stall_watch).
    let _at = crate::stall_watch::enter(crate::stall_watch::Site::Wrap);
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = map.get(&at) {
            // The same commit, or (with `MIX_METAL_WRAP_DEDUP`) one
            // inside a wrap made for more: either way it is wrapped whole,
            // and tearing it down for a smaller one would drain the GPU for
            // nothing.
            if w.len == len || (w.len > len && super::budget::dedup()) {
                let handle = w.handle;
                drop(map);
                drop(_building);
                super::budget::touch(handle);
                return;
            }
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let wrapped = match wrap_writable(m, at, len) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                let id = super::pages::added(at as u64, len as u64, w.gpu);
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id,
                        wrap_id: next_wrap_id(),
                        owned: true,
                        root_only: AtomicBool::new(false),
                        touched: AtomicBool::new(false),
                        last_frame: AtomicU64::new(crate::frame::current()),
                        allocation: allocation_base(at),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    note_grown(at);
                }
                // A wrap of the title's memory: the residency set holds it
                // until nothing can reach it (`crate::metal_residency`).
                super::budget::register(w.handle, len as u64);
                true
            }
            None => {
                if trace_refused_wrap() {
                    report_refused_wrap(&map, at, len, std::panic::Location::caller());
                }
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                false
            }
        };
        drop(map);
        drop(_building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// A title buffer or window covering `[start, start + len)` is named in the
/// page tables, so a shader may compute an address there from now on: every
/// wrap over it goes back into the GPU residency set first
/// (`crate::metal_residency`).
pub(crate) fn reachable(start: u64, len: u64) {
    let (end, at) = (start.saturating_add(len), start as usize);
    if end <= start {
        return;
    }
    ensure_lazy_wrapped(at, len as usize);
    let mut handles = std::collections::HashSet::new();
    let mut unnamed = Vec::new();
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for (&s, w) in map.range(..end as usize) {
            if s.saturating_add(w.len) > at {
                handles.insert(w.handle);
                stamp(w);
                if w.id.is_none() {
                    unnamed.push(s);
                }
            }
        }
    }
    for handle in handles {
        super::budget::touch(handle);
    }
    // A sweep may have unnamed this wrap's pages (`evict_idle`): a shader can
    // reach them again now, so they are named again before the submission.
    for start in unnamed {
        readd_at(start);
    }
}

/// Names wrap `start`'s pages again, if a sweep unnamed them ([`evict_idle`]):
/// a fresh page-table id with its pair written and the pages owned again
/// (`super::pages::added`), and its memory back in the GPU residency set.
/// Returns whether it named them. Under no other lock.
fn readd_at(start: usize) -> bool {
    let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let Some(w) = map.get_mut(&start) else { return false };
    if w.id.is_some() {
        return false;
    }
    w.id = super::pages::added(start as u64, w.len as u64, w.gpu);
    super::budget::touch(w.handle);
    RENAMED.fetch_add(1, Ordering::Relaxed);
    true
}

/// Wraps `len` bytes of our own memory at `at` (a page table, an upload
/// block): the GPU reaches it through addresses recorded once, which nothing
/// resolves again, so it never leaves the residency set
/// (`crate::metal_residency::permanent`).
#[track_caller]
pub(crate) fn wrap_permanent(at: usize, len: usize) {
    wrap(at, len);
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(w) = map.get(&at) {
        super::budget::permanent(w.handle);
    }
}

/// The allocation `at` belongs to (`VirtualQuery`'s `AllocationBase`, 0 if it
/// is not mapped): a wrap is made for one commit, and a commit of the same
/// memory later is in a new allocation (`MIX_METAL_RELEASE_FREED`).
fn allocation_base(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    if unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return 0;
    }
    info.AllocationBase as usize
}

/// Whether the memory at `at` is still the commit a wrap was made for: its
/// allocation, and committed with access.
fn still_committed(at: usize, allocation: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space.
    if unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return false;
    }
    info.State == MEM_COMMIT && info.Protect != PAGE_NOACCESS && info.AllocationBase as usize == allocation
}

/// Whether a refused wrap is reported (`MIX_METAL_TRACE_REFUSED_WRAP=1`):
/// the range's Windows subregions, the live wraps over it and the call site.
fn trace_refused_wrap() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::switch::on("MIX_METAL_TRACE_REFUSED_WRAP"))
}

/// Reports a refused wrap of `[at, at + len)` at `site`.
///
/// A no-copy buffer needs both ends aligned to the 16 KiB page, every page in
/// one allocation of the task's own, and no other buffer over the memory. The
/// bridge reports the Mach side (alignment, protection, share mode) under the
/// same switch; this reports what Windows sees of the range and which live
/// wraps it would alias.
fn report_refused_wrap(wraps: &BTreeMap<usize, Wrap>, at: usize, len: usize, site: &std::panic::Location<'_>) {
    use std::fmt::Write as _;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut live = String::new();
    for (&s, w) in wraps.range(..end) {
        if s.saturating_add(w.len) > at {
            let _ = write!(live, " {} at {s:#x} len {}", w.wrap_id, w.len);
        }
    }
    let mut regions = String::new();
    let mut here = at;
    while here < end {
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            let _ = write!(regions, " unmapped at {here:#x}");
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        let kind = match info.Type {
            MEM_IMAGE => "image",
            MEM_MAPPED => "mapped",
            MEM_PRIVATE => "private",
            _ => "free",
        };
        let protect = match info.Protect & 0xff {
            PAGE_NOACCESS => "none",
            PAGE_READONLY => "ro",
            PAGE_READWRITE => "rw",
            PAGE_WRITECOPY => "wc",
            PAGE_EXECUTE_READ => "rx",
            PAGE_EXECUTE_READWRITE => "rwx",
            PAGE_EXECUTE_WRITECOPY => "wcx",
            _ => "?",
        };
        let _ = write!(
            regions,
            " {kind} {protect}{} at {here:#x} len {}",
            if info.State == MEM_COMMIT { "" } else { " (not committed)" },
            region_end - here
        );
        here = region_end.max(here + 1);
    }
    tracing::warn!(
        at = format_args!("{at:#x}"),
        len,
        mib = len >> 20,
        site = format_args!("{}:{}", site.file(), site.line()),
        live_wraps = if live.is_empty() { "none" } else { live.trim_start() },
        windows_regions = if regions.is_empty() { "none" } else { regions.trim_start() },
        "metal: refused wrap"
    );
}

/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = m.wrap(at as *const u8, len);
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, a sampled texture copy (carrying its
/// `allocatedSize` bytes so `copy_heap` pressure accounts for pending frees),
/// or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Copy(super::Handle, u64),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a sampled texture copy `handle` occupying `bytes` in `tex_heaps`
/// once no list may still name it, keeping `bytes` accounted in
/// `texture::grave_copy_bytes()` until `m.release(handle)` runs.
pub(crate) fn bury_copy(handle: super::Handle, bytes: u64) {
    if bytes != 0 {
        super::texture::add_grave_bytes(bytes);
    }
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            if bytes != 0 {
                *state.buried_copy_bytes.entry(handle).or_default() += bytes;
            }
            return;
        }
    }
    GRAVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((crate::frame::current(), Gone::Copy(handle, bytes)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
#[derive(Default)]
struct PinState {
    counts: std::collections::HashMap<super::Handle, u32>,
    buried: std::collections::HashSet<super::Handle>,
    buried_copy_bytes: std::collections::HashMap<super::Handle, u64>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: std::collections::HashSet<super::Handle>,
    /// Unique `wrap_id`s of every wrap/span translated into this segment,
    /// checked against [`REMOVED_RING`] in [`segment_valid`].
    wrap_ids: std::collections::HashSet<u64>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
    /// End addresses where a `translate_root_view` stopped early at an unmapped
    /// gap before its upper limit (so only a new wrap starting at one of these
    /// exact addresses can extend a root view in this segment).
    pub(crate) short_root_ends: std::collections::HashSet<usize>,
}

impl Pins {
    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        self.short_root_ends.extend(other.short_root_ends.drain());
        self.wrap_ids.extend(other.wrap_ids.drain());
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        let copy_bytes = state.buried_copy_bytes.remove(&h).unwrap_or(0);
                        to_grave.push((h, copy_bytes));
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for (h, copy_bytes) in to_grave {
        if copy_bytes != 0 {
            grave.push_back((frame, Gone::Copy(h, copy_bytes)));
        } else {
            grave.push_back((frame, Gone::Object(h)));
        }
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn note_short_root(end: usize) {
    if !fine_on() {
        return;
    }
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.short_root_ends.insert(end);
        }
    });
}

fn collect(handle: super::Handle, wrap_id: u64) {
    let fine = fine_on();
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            if fine && wrap_id != 0 {
                pins.wrap_ids.insert(wrap_id);
            }
            if pins.handles.insert(handle) {
                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                let state = state.get_or_insert_with(PinState::default);
                *state.counts.entry(handle).or_default() += 1;
            }
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
type DeferredIdBatch = (u64, Vec<u32>, Vec<u64>);

static DEFERRED_IDS: Mutex<VecDeque<DeferredIdBatch>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready_ids = Vec::new();
    let mut ready_wraps = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids, wrap_ids)) = q.pop_front() {
                ready_ids.extend(ids);
                ready_wraps.extend(wrap_ids);
            }
        }
    }
    if !ready_ids.is_empty() {
        super::pages::free_ids(&ready_ids);
    }
    for wrap_id in ready_wraps {
        crate::descriptor::metal::forget_uses(wrap_id);
    }
}

/// One second's GPU waits, and the frames that second ran: the unmappings
/// that waited (`waits`, of which `drains` drained the whole pipeline), and
/// every wait for a submission token (`serial_waits`, from anywhere).
#[derive(Default)]
struct UnmapWindow {
    last_frame: Option<u64>,
    frames: u64,
    removed: u64,
    waits: u64,
    drains: u64,
    total_ns: u64,
    max_ns: u64,
    serial_waits: u64,
    serial_ns: u64,
    serial_max_ns: u64,
}

static UNMAP_WINDOW: Mutex<Option<(std::time::Instant, UnmapWindow)>> = Mutex::new(None);

/// Whether `MIX_METAL_UNMAP_STATS=1` counts and times the GPU waits an
/// unmapping performs: how much of a frame the drain costs is then read off
/// the `metal unmap waits` lines, one a second.
fn unmap_stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_UNMAP_STATS");
        if on {
            tracing::info!(
                "MIX_METAL_UNMAP_STATS=1: the GPU waits an unmapping performs, and every wait for a submission token, are counted and timed"
            );
        }
        on
    })
}

/// Counts a `finish_removed` call, waited or not.
fn note_removed() {
    let mut window = UNMAP_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    window.get_or_insert_with(|| (std::time::Instant::now(), UnmapWindow::default())).1.removed += 1;
}

/// Adds one unmapping's wait to the second in progress: `drain` if it waited
/// for the whole pipeline (`wait_for_gpu`).
fn note_unmap_wait(waited: std::time::Duration, drain: bool) {
    let mut window = UNMAP_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = &mut window.get_or_insert_with(|| (std::time::Instant::now(), UnmapWindow::default())).1;
    w.waits += 1;
    w.drains += u64::from(drain);
    w.total_ns += waited.as_nanos() as u64;
    w.max_ns = w.max_ns.max(waited.as_nanos() as u64);
}

/// Adds one wait for a submission token to the second in progress, whenever
/// and wherever it was asked for (`wait_for_serial`).
fn note_serial_wait(waited: std::time::Duration) {
    let mut window = UNMAP_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = &mut window.get_or_insert_with(|| (std::time::Instant::now(), UnmapWindow::default())).1;
    w.serial_waits += 1;
    w.serial_ns += waited.as_nanos() as u64;
    w.serial_max_ns = w.serial_max_ns.max(waited.as_nanos() as u64);
}

/// Counts the frame (once, on the present thread) and prints the second that
/// just ended: how often the title paid a GPU wait and how much of a frame it
/// cost, with the longest single wait.
fn unmap_stats_frame(frame: u64) {
    let mut window = UNMAP_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let (since, w) = window.get_or_insert_with(|| (now, UnmapWindow::default()));
    if w.last_frame != Some(frame) {
        w.last_frame = Some(frame);
        w.frames += 1;
    }
    let elapsed = now - *since;
    if elapsed < std::time::Duration::from_secs(1) {
        return;
    }
    let seconds = elapsed.as_secs_f64();
    let frames = w.frames.max(1) as f64;
    let (unmap_ms, unmap_max_ms, serial_ms, serial_max_ms) =
        (w.total_ns as f64 / 1e6, w.max_ns as f64 / 1e6, w.serial_ns as f64 / 1e6, w.serial_max_ns as f64 / 1e6);
    tracing::info!(
        frame,
        seconds = format_args!("{seconds:.2}"),
        frames = w.frames,
        fps = format_args!("{:.2}", frames / seconds),
        removed = w.removed,
        unmaps = w.waits,
        drains = w.drains,
        unmap_ms = format_args!("{unmap_ms:.2}"),
        unmap_max_ms = format_args!("{unmap_max_ms:.2}"),
        unmap_ms_per_frame = format_args!("{:.2}", unmap_ms / frames),
        serial_waits = w.serial_waits,
        serial_ms = format_args!("{serial_ms:.2}"),
        serial_max_ms = format_args!("{serial_max_ms:.2}"),
        "metal unmap waits"
    );
    let last = w.last_frame;
    *since = now;
    *w = UnmapWindow { last_frame: last, ..UnmapWindow::default() };
}

/// Record a slow maintenance phase on the present thread when requested.
pub(super) fn trace_reap<T>(frame: u64, phase: &'static str, run: impl FnOnce() -> T) -> T {
    use std::time::{Duration, Instant};
    static THRESHOLD: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    let Some(threshold) = *THRESHOLD.get_or_init(|| {
        let ms = std::env::var("MIX_METAL_TRACE_REAP_MS").ok()?.parse::<u64>().ok()?;
        (ms != 0).then(|| Duration::from_millis(ms))
    }) else {
        return run();
    };
    let start = Instant::now();
    let result = run();
    let elapsed = start.elapsed();
    if elapsed >= threshold {
        tracing::info!(frame, phase, elapsed_ms = format_args!("{:.2}", elapsed.as_secs_f64() * 1e3),
            "metal slow reaping phase");
    }
    result
}

/// Once a frame: releases what went [`GRAVE_FRAMES`] frames or more before
/// a frame whose submitted work the GPU has run (it runs frames behind:
/// waiting for all of it to be done, the grave never emptied).
///
/// The sweeps count from the newest present whose work has all finished
/// and wait when there is none.
pub(crate) fn reap(frame: u64, last_serial: u64) {
    if unmap_stats() {
        unmap_stats_frame(frame);
    }
    let Some(m) = super::metal() else { return };
    if crate::waitstats::on() {
        super::wait_stats_frame(frame);
    }
    let done = m.completed();
    trace_reap(frame, "deferred ids", drain_deferred_ids);
    // The newest present whose work has all run.
    let mut finished = None;
    {
        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        presents.push_back((frame, last_serial));
        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
            finished = presents.pop_front().map(|(f, _)| f);
        }
    }
    let due = sweep_due(frame);
    let Some(finished) = finished else { return };
    if due && finished > 0 {
        trace_reap(frame, "unused textures", || super::texture::evict_unused(finished));
        trace_reap(frame, "texture residency", || super::texture::evict_copies(finished, m));
        trace_reap(frame, "texture cull", || super::texture::cull(finished));
        trace_reap(frame, "wrap residency", || sweep(finished, m));
    } else if finished > 0 {
        super::texture::cull_after_refusal(finished);
    }
    let mut popped = Vec::new();
    {
        let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
        while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
            if let Some((_, item)) = grave.pop_front() {
                popped.push(item);
            }
        }
    }
    if popped.is_empty() {
        return;
    }
    let mut objects: Vec<(super::Handle, u64)> = Vec::new();
    let mut memories = Vec::new();
    for item in popped {
        match item {
            Gone::Object(h) => objects.push((h, 0)),
            Gone::Copy(h, bytes) => objects.push((h, bytes)),
            Gone::Memory(at) => memories.push(at),
        }
    }
    // Never release a handle that is still pinned; move it to `buried` so
    // it returns to the grave once its last pin drops.
    if !objects.is_empty() {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        objects.retain(|&(h, bytes)| {
            if state.counts.contains_key(&h) {
                state.buried.insert(h);
                if bytes != 0 {
                    *state.buried_copy_bytes.entry(h).or_default() += bytes;
                }
                false
            } else {
                true
            }
        });
    }
    let released_copy_bytes = trace_reap(frame, "grave objects", || {
        let mut released = 0u64;
        for (handle, bytes) in objects {
            m.release(handle);
            super::budget::release(handle);
            released = released.saturating_add(bytes);
        }
        released
    });
    if released_copy_bytes != 0 {
        super::texture::sub_grave_bytes(released_copy_bytes);
    }
    trace_reap(frame, "grave memory", || {
        for at in memories {
            // SAFETY: memory of ours, no longer read.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(at as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
    });
}

/// Frames between sweeps of the GPU residency set, and the longest wall-clock
/// gap between them: at a few frames a second, frames alone would leave a
/// sweep rare exactly while the memory matters most.
const SWEEP_FRAMES: u64 = 15;
const SWEEP_MS: u64 = 2000;
/// The frame and the moment the last sweep ran.
static LAST_SWEEP: AtomicU64 = AtomicU64::new(0);
static LAST_SWEEP_AT: AtomicU64 = AtomicU64::new(0);
/// A backing is only looked at for freed memory once it has gone this many
/// frames unused: a wrap made a moment ago is not queried again.
const RELEASE_AGE: u64 = 30;

/// Milliseconds since the first sweep asked for the clock.
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Whether a sweep is due at `frame`: every [`SWEEP_FRAMES`] frames, and in
/// any case every [`SWEEP_MS`] milliseconds.
fn sweep_due(frame: u64) -> bool {
    let now = now_ms();
    let last_at = LAST_SWEEP_AT.load(Ordering::Relaxed);
    if frame < LAST_SWEEP.load(Ordering::Relaxed).saturating_add(SWEEP_FRAMES)
        && now.saturating_sub(last_at) < SWEEP_MS
    {
        return false;
    }
    LAST_SWEEP.store(frame, Ordering::Relaxed);
    LAST_SWEEP_AT.store(now, Ordering::Relaxed);
    true
}

/// Wraps nothing has handed to GPU work or named in a page table for `idle`
/// frames: their pages are unnamed (`super::pages::unmap`, so the tables name
/// them nothing and they read missing and take no writes) and their memory
/// leaves the GPU residency set. Used again, a wrap is named and put back
/// before the submission that reaches it ([`readd_place`], [`readd_at`]).
///
/// A wrap a live view heap's slot writes through (`View::Unordered`) is never
/// unnamed: a shader's computed writes there would land in the null view and
/// be lost. Nor is one a recorded segment or a submission in flight names
/// (`pinned`). Nor is one whose pages a live window or a registered title
/// buffer still names in a page table (`super::pages::any_covered`), or one
/// that is memory of ours (`crate::metal_residency::is_permanent`): a shader
/// may compute an address in those pages at any moment, and the covered-page
/// fast path in `super::pages::name_holding` only marks the window used — it
/// never names such a wrap again, so an unnamed one would read missing (and
/// take no writes) for good while the table still says the pages are there.
/// Once the window ages out (`super::pages::age`, run first in [`sweep`])
/// the pages are uncovered and the wrap is the sweep's on the next pass.
///
/// A mapped physical-page view shares its section buffer's handle with every
/// other view of it: the section leaves the residency set only when no wrap
/// or span left still names it, or those views' pairs and recorded addresses
/// would point at memory the GPU cannot reach.
///
/// `MIX_METAL_UNNAME=0` turns this off ([`unname`]).
///
/// A pair's index is not given to anyone new until the GPU has run the work
/// submitted so far ([`DEFERRED_IDS`]), so no submission in flight can find a
/// torn pair. Returns how many wraps went and their bytes.
pub(crate) fn evict_idle(frame: u64, m: &super::Metal, idle: u64, pinned: &std::collections::HashSet<super::Handle>) -> (usize, u64) {
    static KEEP_POOLED: OnceLock<bool> = OnceLock::new();
    let keep_pooled = *KEEP_POOLED.get_or_init(|| crate::switch::on("MIX_METAL_KEEP_POOLED_RESIDENT"));
    evict_idle_with_pool_guard(frame, m, idle, pinned, keep_pooled)
}

/// Sum, over each `[start, end)` interval, of its bytes that lie inside the
/// non-overlapping `[start -> end)` ranges of `covered`. Intervals may overlap
/// each other; each counts on its own.
fn intervals_covered_bytes(intervals: &[(usize, usize)], covered: &BTreeMap<usize, usize>) -> u64 {
    let mut total = 0u64;
    for &(start, end) in intervals {
        let first = covered.range(..=start).next_back().map_or(start, |(&s, _)| s);
        for (&s, &e) in covered.range(first..end) {
            let lo = s.max(start);
            let hi = e.min(end);
            total += hi.saturating_sub(lo) as u64;
        }
    }
    total
}

fn evict_idle_with_pool_guard(
    frame: u64,
    m: &super::Metal,
    idle: u64,
    pinned: &std::collections::HashSet<super::Handle>,
    keep_pooled: bool,
) -> (usize, u64) {
    if idle == 0 || !unname() {
        return (0, 0);
    }
    let keep_named = super::budget::keep_named_resident();
    let mut gone: Vec<(super::Handle, usize, usize)> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut bytes = 0u64;
    let mut protected = 0usize;
    {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let starts: Vec<usize> = map
            .iter()
            .filter(|(_, w)| {
                w.id.is_some()
                    && !pinned.contains(&w.handle)
                    && frame.saturating_sub(w.last_frame.load(Ordering::Relaxed)) >= idle
            })
            .filter_map(|(&start, w)| {
                // A page a live window or a registered title buffer still names
                // keeps the wrap named: `name_holding`'s covered-page fast path
                // never names an evicted wrap again. Memory of ours (the page
                // tables, the bitmap, an upload block) is reached through
                // addresses nothing resolves again: it stays however idle it
                // looks.
                if super::budget::is_permanent(w.handle) || super::pages::any_covered(start as u64, w.len as u64) {
                    protected += 1;
                    return None;
                }
                Some(start)
            })
            .collect();
        for start in starts {
            if gone.len() >= EVICTS_PER_SWEEP || bytes >= EVICT_BYTES_PER_SWEEP {
                break;
            }
            let Some((id, len, wrap_id, handle)) =
                map.get(&start).and_then(|w| Some((w.id?, w.len, w.wrap_id, w.handle)))
            else {
                continue;
            };
            if crate::descriptor::metal::wrap_uav_viewed(wrap_id) {
                continue;
            }
            // A slot of a live view heap holds this range's GPU address from
            // the record that made it, and no draw resolves it again: a wrap
            // taken out from under one stays unreachable for as long as the
            // slot names it (`MIX_METAL_KEEP_NAMED_RESIDENT`, as in `sweep`).
            if keep_named && crate::descriptor::metal::wrap_in_use(wrap_id) {
                protected += 1;
                super::budget::note_slot_kept(1);
                continue;
            }
            // A page this wrap holds less of than another keeps that one's
            // name; never its own, which is going (`unmap` gives a page to the
            // wrap holding most of it, and this one is still in the map).
            let (live, _exposed) = super::pages::unmap(id, start as u64, len as u64, |lo, hi| {
                most_of(&map, lo as usize, hi as usize).filter(|&(other, _)| other != id)
            });
            if live {
                ids.push(id);
            }
            if let Some(w) = map.get_mut(&start) {
                w.id = None;
            }
            bytes += len as u64;
            gone.push((handle, start, len));
        }
    }
    if gone.is_empty() {
        return (0, 0);
    }
    EVICT_EPOCH.fetch_add(1, Ordering::AcqRel);
    // The ids go back only once no submission in flight may index their pairs,
    // as an unmapped view's do (`unwrap_deferred`).
    let token = super::queue::pending_token();
    if super::queue::token_finished(token) {
        super::pages::free_ids(&ids);
    } else if !ids.is_empty() {
        DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, ids, Vec::new()));
    }
    if protected != 0 {
        tracing::debug!(
            protected,
            "metal residency: wraps a live window, a registered buffer or the page tables' own memory still names kept their pages"
        );
    }
    // A mapped physical-page view shares its section buffer's handle with every
    // other view of it: the section leaves the residency set only when no wrap
    // or span left still names it, or those views' pairs and recorded addresses
    // would point at memory the GPU cannot reach.
    let mut handles: Vec<super::Handle> = {
        let mut still: std::collections::HashSet<super::Handle> = std::collections::HashSet::new();
        {
            let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
            for (&start, w) in map.iter() {
                if w.id.is_some() || super::pages::any_covered(start as u64, w.len as u64) {
                    still.insert(w.handle);
                }
            }
        }
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            for (&(start, len), w) in spans.iter() {
                if w.id.is_some() || super::pages::any_covered(start as u64, len as u64) {
                    still.insert(w.handle);
                }
            }
        }
        gone.iter().map(|&(handle, ..)| handle).filter(|h| !still.contains(h)).collect()
    };
    if keep_pooled {
        handles.sort_unstable();
        handles.dedup();
        // Pooled physical sections aren't individually registered with the
        // budget. Removing such a section through the bridge really removes
        // its entire MTLHeap, including other live sections. Those sections
        // cannot restore it through budget::touch because they aren't managed.
        let requested = handles.len();
        handles.retain(|&handle| super::budget::is_managed(handle));
        let kept = requested - handles.len();
        if kept != 0 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| tracing::info!(kept, "metal prevented individual pooled buffer removal"));
        }
    }
    if !handles.is_empty() {
        m.residents(&handles, false);
        super::budget::taken(&handles);
    }
    // A wrap whose handle a kept pooled section still holds stayed in the
    // device's memory: its pages are unnamed, but nothing left the residency
    // set, so it is not evicted.
    let stayed: std::collections::HashSet<super::Handle> = if keep_pooled {
        gone.iter().map(|&(handle, ..)| handle).filter(|&handle| !handles.contains(&handle)).collect()
    } else {
        std::collections::HashSet::new()
    };
    let (evicted, evicted_bytes) = evicted_totals(&gone, &stayed);
    EVICTED.fetch_add(evicted, Ordering::Relaxed);
    EVICT_BYTES.fetch_add(evicted_bytes, Ordering::Relaxed);
    (gone.len(), bytes)
}

/// The wraps of `gone` that really left the GPU's residency set, and their
/// bytes: a wrap whose handle is in `kept` still shares its memory with a
/// pooled section nothing may remove individually, so only its pages went.
fn evicted_totals(gone: &[(super::Handle, usize, usize)], kept: &std::collections::HashSet<super::Handle>) -> (u64, u64) {
    gone.iter().filter(|&&(handle, ..)| !kept.contains(&handle)).fold((0, 0), |(count, bytes), &(_, _, len)| {
        (count + 1, bytes.saturating_add(len as u64))
    })
}

/// Logs the breakdown of Metal buffer memory (owned spans, owned wraps, and
/// physical sections) periodically during residency sweeps.
fn log_memory_breakdown() {
    static LOG_SWEEPS: AtomicU64 = AtomicU64::new(0);
    let n = LOG_SWEEPS.fetch_add(1, Ordering::Relaxed);
    if n >= 3 && !n.is_multiple_of(20) {
        return;
    }
    let span_trace = trace_span_creations();
    // Owned-span bytes whose title pages a named (resident) wrap also covers.
    // Metal counts both buffers in its allocated size.
    let span_wrap_double = span_trace.then(|| {
        let intervals: Vec<(usize, usize)> = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            spans.iter().filter(|(_, w)| w.owned).map(|(&(s, _), w)| (s, s.saturating_add(w.len))).collect()
        };
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let now = crate::frame::current();
        let mut named = BTreeMap::new();
        let mut idle = Vec::new();
        for (&s, w) in map.iter().filter(|(_, w)| w.id.is_some()) {
            let end = s.saturating_add(w.len);
            named.insert(s, end);
            if now.saturating_sub(w.last_frame.load(Ordering::Relaxed)) >= 32 {
                idle.push((s, end));
            }
        }
        // Classify each owned span by why its run is not one section's slice:
        // only section boundaries crossed end-to-start (a larger section
        // would make it a virtual span), or scattered pages and owned wraps.
        let section = crate::alias::SECTION_PIECES;
        let mut boundary_only = 0u64;
        for &(s, e) in &intervals {
            let Some((&first, _)) = map.range(..=s).next_back() else { continue };
            let mut prev: Option<(super::Handle, usize, usize, bool)> = None;
            let mut boundary = false;
            let mut other = false;
            for (_, w) in map.range(first..e) {
                if let Some((h, base, len, owned)) = prev {
                    if owned || w.owned {
                        other = true;
                    } else if h == w.handle && base + len == w.base_offset {
                    } else if h != w.handle && base + len == section && w.base_offset == 0 {
                        boundary = true;
                    } else {
                        other = true;
                    }
                }
                prev = Some((w.handle, w.base_offset, w.len, w.owned));
            }
            if boundary && !other {
                boundary_only += (e - s) as u64;
            }
        }
        drop(map);
        // Named wraps a span holds whole and no direct use refreshed lately.
        let span_starts: BTreeMap<usize, usize> = intervals.iter().fold(BTreeMap::new(), |mut m, &(s, e)| {
            let slot = m.entry(s).or_insert(e);
            *slot = (*slot).max(e);
            m
        });
        let longest = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let idle_inside: u64 = idle.iter().filter(|&&(s, e)| {
            span_starts.range(s.saturating_sub(longest)..=s).any(|(_, &span_end)| span_end >= e)
        }).map(|&(s, e)| (e - s) as u64).sum();
        (intervals_covered_bytes(&intervals, &named), idle_inside, boundary_only)
    });
    let (owned_spans, owned_spans_bytes, root_spans_bytes, span_overlap) = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        let mut on = 0usize;
        let mut ob = 0u64;
        let mut roots = 0u64;
        let mut covered_end = 0u64;
        let mut overlap = 0u64;
        for (&(start, _), w) in spans.iter() {
            if w.owned {
                on += 1;
                ob = ob.saturating_add(w.len as u64);
                if w.root_only.load(Ordering::Relaxed) {
                    roots = roots.saturating_add(w.len as u64);
                }
                if span_trace {
                    // The keys are sorted by title address. Count virtual
                    // overlap between owned spans without sampling title bytes.
                    let start = start as u64;
                    let end = start.saturating_add(w.len as u64);
                    overlap += covered_end.min(end).saturating_sub(start);
                    covered_end = covered_end.max(end);
                }
            }
        }
        (on, ob, roots, overlap)
    };
    let (owned_wraps, owned_wrap_bytes, sec_handles, sec_bytes) = {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut ow_n = 0usize;
        let mut ow_b = 0u64;
        let mut secs: std::collections::HashSet<super::Handle> = std::collections::HashSet::new();
        let mut sec_b = 0u64;
        for w in map.values() {
            if w.owned {
                ow_n += 1;
                ow_b = ow_b.saturating_add(w.len as u64);
            } else {
                secs.insert(w.handle);
                sec_b = sec_b.saturating_add(w.len as u64);
            }
        }
        (ow_n, ow_b, secs.len(), sec_b)
    };
    let lazy_bytes: u64 = if LAZY_NONEMPTY.load(Ordering::Relaxed) {
        LAZY_COMMITS.read().unwrap_or_else(|e| e.into_inner()).values().map(|&l| l as u64).sum()
    } else {
        0
    };
    tracing::info!(
        owned_spans,
        owned_spans_mib = owned_spans_bytes >> 20,
        root_spans_mib = root_spans_bytes >> 20,
        owned_wraps,
        owned_wraps_mib = owned_wrap_bytes >> 20,
        lazy_unwrapped_mib = lazy_bytes >> 20,
        section_handles = sec_handles,
        section_mapped_mib = sec_bytes >> 20,
        "metal memory breakdown"
    );
    if span_trace {
        let (root_buffer_count, root_buffer_mib) = ROOT_BUFFER_SPANS.totals();
        let (root_window_count, root_window_mib) = ROOT_WINDOW_SPANS.totals();
        let (direct_count, direct_mib) = DIRECT_SPANS.totals();
        let (raced_count, raced_mib) = RACED_SPAN_CREATIONS.totals();
        let (avoided_count, avoided_mib) = AVOIDED_SPAN_CREATIONS.totals();
        tracing::info!(
            root_buffer_count, root_buffer_mib, root_window_count, root_window_mib,
            direct_count, direct_mib, raced_count, raced_mib, avoided_count, avoided_mib,
            owned_span_va_overlap_mib = span_overlap >> 20,
            owned_span_named_wrap_mib = span_wrap_double.map_or(0, |d| d.0) >> 20,
            idle_wraps_inside_spans_mib = span_wrap_double.map_or(0, |d| d.1) >> 20,
            section_boundary_only_span_mib = span_wrap_double.map_or(0, |d| d.2) >> 20,
            "metal span creations"
        );
        let sites = DIRECT_SPAN_SITES.lock().unwrap_or_else(|e| e.into_inner());
        for (site, sizes) in sites.iter() {
            tracing::info!(
                source = %site,
                count = sizes.count,
                requested_bytes = sizes.requested,
                allocated_bytes = sizes.allocated,
                largest_bytes = sizes.largest,
                "metal direct span allocation site"
            );
        }
    }
}

/// Wraps unnamed and taken out of the GPU's reach, their bytes, wraps named
/// again since, and the candidates the last sweep found (the frame line's).
pub(crate) fn eviction_counts() -> (u64, u64, u64, u64) {
    (
        EVICTED.load(Ordering::Relaxed),
        EVICT_BYTES.load(Ordering::Relaxed),
        RENAMED.load(Ordering::Relaxed),
        LAST_CANDIDATES.load(Ordering::Relaxed),
    )
}

/// `MIX_METAL_UNNAME=0` keeps every wrap's pages named however idle the
/// wrap is: [`evict_idle`] takes nothing out of the page tables or the GPU
/// residency set on idleness alone (the budget's own sweep still runs, with
/// its switches). On by default, as it has been since it arrived.
pub(crate) fn unname() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("MIX_METAL_UNNAME").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => true,
        };
        if !on {
            tracing::info!(
                "MIX_METAL_UNNAME=0: a wrap idle a while keeps its pages named and stays in the GPU residency set"
            );
        }
        on
    })
}

/// Lets go of what the GPU cannot reach, when [`sweep_due`]: the residency set
/// is kept under a budget on a small Mac (`crate::metal_residency`), and wraps
/// over memory the title freed or committed again are released for good
/// (`MIX_METAL_RELEASE_FREED`).
///
/// Nothing a recorded segment or a submission in flight names may go (its
/// [`Pins`]), and neither may a backing with a page a page table names: a
/// shader may compute an address there, and the tables name a page only
/// where a buffer covering it is used.
fn sweep(frame: u64, m: &super::Metal) {
    let settings = super::budget::settings();
    let freed = super::budget::release_freed();
    let cold = reap_cold();
    if settings.is_none() && !freed && !cold {
        return;
    }
    let set = trace_reap(frame, "initial residency snapshot", || m.residency());
    // Only run the expensive full-table `evict_idle` + residency scan when we
    // are actually approaching the device memory budget, the allocation cap,
    // or saw a residency refusal. Running `evict_idle` unconditionally every 2s
    // while 2-3 GiB below budget held `WRAPS.write()` over ~90k wraps and cost
    // 60-70 ms/frame on the Metal submit thread plus constant residency commits.
    let under_pressure = settings.is_some_and(|s| {
        super::budget::pressure(s, set.refused, set.allocated, set.members)
    });
    // The span retirement is the one piece of that maintenance a Mac with room
    // to spare never reaches, and the one whose bytes are kept for the run
    // (`MIX_METAL_TRIM_SPANS_ALWAYS`, and the cold reap, on unless the run
    // sets `MIX_METAL_REAP_COLD=0`). The rest of it stays behind the
    // pressure: `evict_idle` over every wrap is what costs the 60-70 ms.
    let retire_always = settings.is_some_and(|_| super::budget::trim_spans_always()) || cold;
    let cold_idle = cold_age(settings);
    // What the span set holds against what the machine may give it
    // (`super::budget::span_budget`: a share of the physical memory the bridge
    // reported, not of a device budget the heaps and the copies keep the wraps
    // away from). Over it, the coldest spans leave the residency set whatever
    // the pressure says, which is what lets their pages go: `c8-a` ended on
    // 1,785 MiB of them with the device 8,704 MiB under its budget.
    let span_bytes = owned_span_bytes();
    let over_span_budget = super::budget::spans_over(span_bytes, super::budget::span_budget());
    if over_span_budget != 0 {
        trim_spans_to_the_budget(frame, settings, span_bytes, over_span_budget);
    }
    if !under_pressure {
        if retire_always {
            retire_spans(frame, cold_idle, COLD_EVICTS_PER_SWEEP);
        }
        log_memory_breakdown();
        relax(frame, settings);
        return;
    }
    if let Some(settings) = settings {
        // A window of pages made for a root address outside every registered
        // buffer goes once nothing has named an address in it for `idle`
        // frames (`super::pages::age`): its pages read missing, so an address
        // no draw reaches any longer holds the memory holding it in the GPU's
        // reach. Windows used to be 4 MiB and kept for the run, which put all
        // 12.7 GB of the title's memory in the tables within seconds and left
        // the sweep below nothing to take out.
        trace_reap(frame, "page-table aging", || super::pages::age(frame, settings.idle));
    }
    let mut pinned: std::collections::HashSet<super::Handle> = {
        let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.as_ref().map(|s| s.counts.keys().copied().collect()).unwrap_or_default()
    };
    super::texture::extend_linear_parent_handles(&mut pinned);
    if let Some(settings) = settings {
        // A wrap nothing has reached for `idle` frames has its pages unnamed
        // and leaves the set, and is named and put back before the next
        // submission that reaches it: a wrap with one named page could never
        // go, however idle it was, until the tables' windows learned to age.
        // A wrap a live window or a registered buffer still names is never
        // unnamed: the covered-page fast path in `name_holding` would never
        // name it again, and the table says a shader can read it at any
        // moment.
        let idle = settings.idle.max(super::budget::MIN_AGE);
        let (unnamed, bytes) = trace_reap(frame, "idle wrap eviction", || evict_idle(frame, m, idle, &pinned));
        if unnamed != 0 {
            tracing::debug!(
                wraps = unnamed,
                mib = bytes >> 20,
                idle_frames = idle,
                "metal residency: wraps nothing named or used left the GPU's reach"
            );
        }
        retire_spans(frame, cold_idle, EVICTS_PER_SWEEP);
        log_memory_breakdown();
    }
    let mut candidates = super::budget::candidates(&|h| pinned.contains(&h));
    // A span is another Metal buffer over pages whose views are elsewhere, so
    // its reach is what the page tables name over the range it covers.
    candidates.retain(|c| {
        let (start, end) = c.span;
        start == 0 || !super::pages::any_covered(start, end.saturating_sub(start))
    });
    let mut named: std::collections::HashSet<super::Handle> = std::collections::HashSet::new();
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for (&start, w) in map.iter() {
            if named.contains(&w.handle) {
                continue;
            }
            if super::pages::any_covered(start as u64, w.len as u64) {
                named.insert(w.handle);
            }
        }
    }
    candidates.retain(|c| !named.contains(&c.handle));
    // A slot of a live view heap is the third way the GPU reaches a wrap: the
    // heap's twin holds the range's GPU address from the record that made it
    // and no draw resolves it again, so nothing puts the wrap back before the
    // draw that names that slot reads it — unlike a pin or a page table, whose
    // `translate`/`reachable` touch it. Taking one out leaves those draws
    // reading memory the GPU cannot reach: run n27's walk lost the hair, and
    // the client kept the drawing (`MIX_METAL_KEEP_NAMED_RESIDENT`).
    let keep_named = super::budget::keep_named_resident();
    let in_slot = if keep_named {
        trace_reap(frame, "named descriptor buffers", slot_named_handles)
    } else {
        Default::default()
    };
    let (candidates, kept_named) = super::budget::without_slot_named(candidates, &in_slot, keep_named);
    super::budget::note_slot_kept(kept_named);
    LAST_CANDIDATES.store(candidates.len() as u64, Ordering::Relaxed);
    let set = trace_reap(frame, "residency snapshot after maintenance", || m.residency());
    if let Some(settings) = settings {
        // The budget is the device's own count, not the set's: what the
        // device has allocated, of which the wraps are only the part this
        // module may take out (`Residency::allocated`).
        tracing::debug!(
            allocated_mib = set.allocated >> 20,
            budget_mib = settings.budget >> 20,
            working_set_mib = super::budget::working_set() >> 20,
            unspent_mib = settings.budget.saturating_sub(set.allocated) >> 20,
            over_mib = set.allocated.saturating_sub(settings.budget) >> 20,
            candidates = candidates.len(),
            set_mib = set.bytes >> 20,
            "metal residency: the device's allocated bytes against the budget"
        );
    }
    if freed {
        release_uncommitted(frame, &candidates);
    }
    let Some(settings) = settings else { return };
    // A refusal is new news: the GPU was not given memory it needs, so the
    // room has to come out of the set now rather than a sweep at a time.
    static LAST_REFUSED: AtomicU64 = AtomicU64::new(0);
    let refused = set.refused != 0 && set.refused != LAST_REFUSED.swap(set.refused, Ordering::Relaxed);
    if set.refused != 0 {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                refused = set.refused,
                allocations = set.allocations,
                hard = refused,
                "metal residency: the set is at its allocation cap and refused additions; the GPU cannot reach those"
            );
        }
    }
    let chosen = if refused {
        tracing::debug!(refused = set.refused, "metal residency: an addition was refused: the sweep is hard this time");
        super::budget::choose_hard(frame, settings, set.allocated, set.members, &candidates)
    } else {
        super::budget::choose(frame, settings, set.allocated, set.members, &candidates)
    };
    if chosen.is_empty() {
        return;
    }
    trace_reap(frame, "budget eviction commit", || m.residents(&chosen, false));
    let (count, bytes) = super::budget::taken(&chosen);
    if count != 0 {
        tracing::debug!(
            count,
            mib = bytes >> 20,
            allocated_mib = m.residency().allocated >> 20,
            budget_mib = settings.budget >> 20,
            "metal residency: allocations out of the GPU's reach"
        );
    }
}

/// Every handle a live view heap's slot names: the wraps and the span buffers
/// whose wrap instance id `crate::descriptor::metal::wraps_in_use` answers for.
/// A sweep keeps these in the residency set (`MIX_METAL_KEEP_NAMED_RESIDENT`):
/// nothing resolves a slot again, so a backing taken out from under one stays
/// unreachable for as long as the slot names it.
fn slot_named_handles() -> std::collections::HashSet<super::Handle> {
    let in_use = crate::descriptor::metal::wraps_in_use();
    let mut handles = std::collections::HashSet::new();
    if in_use.is_empty() {
        return handles;
    }
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for w in map.values() {
            if in_use.contains(&w.wrap_id) {
                handles.insert(w.handle);
            }
        }
    }
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        for w in spans.values() {
            if in_use.contains(&w.wrap_id) {
                handles.insert(w.handle);
            }
        }
    }
    handles
}

/// The ageing a sweep does whether or not the device is under pressure: every
/// tenth one drops the page windows nothing has named for `idle` frames.
fn relax(frame: u64, settings: Option<super::budget::Settings>) {
    static RELAXED_SWEEPS: AtomicU64 = AtomicU64::new(0);
    if RELAXED_SWEEPS.fetch_add(1, Ordering::Relaxed) % 10 == 9
        && let Some(s) = settings
    {
        super::pages::age(frame, s.idle);
    }
}

/// The bytes of the owned span buffers the set holds: the one number
/// `super::budget::span_budget` is measured against, and the one the memory
/// breakdown prints as `owned_spans_mib` beside `root_spans_mib` (which is
/// part of it).
fn owned_span_bytes() -> u64 {
    let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
    spans.iter().filter(|(_, w)| w.owned).map(|(_, w)| w.len as u64).sum()
}

/// Takes the coldest span buffers out of the GPU's residency set while the span
/// set is over the machine's share of it, then retires the ones a page window
/// does not name (`super::budget::span_budget`).
///
/// This is the change the pressure gate hid. The retirement below only ever
/// considered a span that had already left the set, and only `choose` took one
/// out — under a pressure that needs three quarters of a GiB of the *device*
/// budget, which the heaps, the copies and the wraps over the title's own pages
/// keep this Mac 8,704 MiB away from. So the set grew with the world and stayed
/// (`c8-a`: 174 MiB in the first second, 1,490 at its widest, 1,785 at the
/// end). A span is another Metal buffer over pages a wrap already carries, so
/// leaving the set costs a page-table entry, not a byte of upload: the draw
/// that reaches it again takes it back in, and a retired one is made again the
/// same way it was made the first time (`span`, no copy).
fn trim_spans_to_the_budget(
    frame: u64,
    settings: Option<super::budget::Settings>,
    span_bytes: u64,
    over: u64,
) {
    let Some(s) = settings else { return };
    let budget = super::budget::span_budget();
    let idle = s.idle.max(super::budget::MIN_AGE);
    let pinned: std::collections::HashSet<super::Handle> = {
        let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.as_ref().map(|s| s.counts.keys().copied().collect()).unwrap_or_default()
    };
    let candidates = super::budget::candidates(&|h| pinned.contains(&h));
    // The span budget runs before the device-pressure sweep. Apply the same
    // protection here so a live bindless address survives either path.
    let named_spans: std::collections::HashSet<_> = if super::budget::keep_named_resident() {
        trace_reap(frame, "named descriptor spans", || {
            let live_wraps = crate::descriptor::metal::wraps_in_use();
            SPANS.read().unwrap_or_else(|e| e.into_inner()).values()
                .filter(|span| span.owned && live_wraps.contains(&span.wrap_id))
                .map(|span| span.handle)
                .collect()
        })
    } else {
        Default::default()
    };
    let (take, kept_named) =
        super::budget::spans_to_take(frame, idle, over, &candidates, |handle| named_spans.contains(&handle));
    super::budget::note_slot_kept(kept_named);
    let (taken, taken_bytes) = if take.is_empty() { (0, 0) } else { super::budget::taken(&take) };
    // The ones just taken out are what the retirement may now let go: a span
    // whose pages a page table still names stays, as it always has, unless
    // `MIX_METAL_TRIM_RESIDENT_SPANS` says otherwise.
    let resident = super::budget::trim_resident_spans();
    let (retired, retired_bytes, _roots) =
        trace_reap(frame, "span budget retirement", || trim_idle_spans(frame, idle, true, false, resident, EVICTS_PER_SWEEP));
    if taken != 0 || retired != 0 {
        tracing::info!(
            spans_mib = span_bytes >> 20,
            budget_mib = budget >> 20,
            over_mib = over >> 20,
            taken,
            taken_mib = taken_bytes >> 20,
            retired,
            retired_mib = retired_bytes >> 20,
            "metal span budget: cold span buffers left the residency set"
        );
    }
}

/// Retires the cached span buffers nothing has reached for `idle` frames,
/// under `MIX_METAL_TRIM_IDLE_SPANS` (a span over a run of wraps),
/// `MIX_METAL_TRIM_IDLE_ROOT_SPANS` (a root view's own pair) and
/// `MIX_METAL_TRIM_RESIDENT_SPANS` (one still in the residency set), and
/// under all three at once while the cold reap is on
/// (`MIX_METAL_REAP_COLD`, on unless the run sets it to `0`): that is the
/// set macbox-gdk f40cdf1's phase 10 kept freeing every 30 frames, and why the
/// buffer heaps there stopped leaking `+720 MB` under memory pressure. The
/// cold reap's other half is phase 20, the typed buffer views
/// ([`reap_cold_views`]).
///
/// A sweep runs it both under pressure and, with
/// `MIX_METAL_TRIM_SPANS_ALWAYS` or the cold reap, without: on a Mac whose
/// budget the title's commits do not reach, the retirement is the only
/// maintenance whose bytes are kept for the run, and the rest of the
/// maintenance costs far more than it is worth there. `max` is how many spans
/// that sweep may retire: the sweep's own cap under pressure, and
/// [`COLD_EVICTS_PER_SWEEP`] without it.
///
/// No pinned span is a candidate before the cap is applied (it is dropped by
/// the rule, not by the loop), so a long-lived `spans_buf` cannot starve the
/// cold `spans_root` ones the way it did before macbox-gdk `553b72c`.
///
/// Every candidate is asked `super::pages::any_covered` and `wrap_in_use`
/// before it goes, as `evict_idle` asks them at each of its own sites — being
/// in the residency set is no exemption from either, since with the cold reap
/// on (the default) the set holds nearly every span.
fn retire_spans(frame: u64, idle: u64, max: usize) {
    static TRIM_SPANS: OnceLock<bool> = OnceLock::new();
    static TRIM_ROOT_SPANS: OnceLock<bool> = OnceLock::new();
    let cold = reap_cold();
    let trim_nonresident = cold || *TRIM_SPANS.get_or_init(|| crate::switch::on("MIX_METAL_TRIM_IDLE_SPANS"));
    let trim_roots = cold || *TRIM_ROOT_SPANS.get_or_init(|| crate::switch::on("MIX_METAL_TRIM_IDLE_ROOT_SPANS"));
    let resident = cold || super::budget::trim_resident_spans();
    if !(trim_nonresident || trim_roots || resident) {
        return;
    }
    let (retired, bytes, roots) = trace_reap(frame, "idle span retirement", || {
        trim_idle_spans(frame, idle, trim_nonresident, trim_roots, resident, max)
    });
    if retired != 0 {
        tracing::info!(retired, mib = bytes >> 20, roots, "metal retired cold span buffers");
    }
    if cold {
        let views = trace_reap(frame, "cold typed views", || reap_cold_views(frame, idle));
        if views != 0 {
            tracing::info!(views, "metal retired cold typed views");
        }
    }
}

/// The other half of the cold reap: the typed buffer views no live descriptor
/// slot has named for `idle` frames
/// (`crate::descriptor::metal::evict_cold_typed`, macbox-gdk f40cdf1's phase
/// 20). The scan of the heaps it makes is exact only while no sync writes a
/// slot, so it runs under `BUILDING.write()`, and what goes is buried outside
/// it, once the GPU has run what it was given.
fn reap_cold_views(frame: u64, idle: u64) -> usize {
    let gone = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        crate::descriptor::metal::evict_cold_typed(frame, idle)
    };
    let count = gone.len();
    for view in gone {
        bury_view(view);
    }
    count
}

/// Retires cached Metal buffers once the GPU has no user left. A root-only
/// span owns a separate pair, never the underlying address-table pages.
fn trim_idle_spans(
    frame: u64,
    idle: u64,
    trim_nonresident: bool,
    trim_roots: bool,
    allow_resident: bool,
    max: usize,
) -> (usize, u64, usize) {
    let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
    let _wraps = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let nonresident = if trim_nonresident { super::budget::nonresident_spans() } else { Default::default() };
    if !trim_roots && nonresident.is_empty() && !allow_resident {
        return (0, 0, 0);
    }
    let mut pinned: std::collections::HashSet<super::Handle> = {
        let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.as_ref().map(|s| s.counts.keys().copied().collect()).unwrap_or_default()
    };
    super::texture::extend_linear_parent_handles(&mut pinned);
    let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
    let rows: Vec<SpanRow> = spans
        .iter()
        .map(|(&key, w)| SpanRow {
            key,
            last: w.last_frame.load(Ordering::Relaxed),
            owned: w.owned,
            root_only: w.root_only.load(Ordering::Relaxed),
            in_set: w.id.is_some(),
            out_of_set: nonresident.contains(&w.handle),
            handle: w.handle,
        })
        .collect();
    let candidates = retirable_spans(&rows, frame, idle, &pinned, trim_nonresident, trim_roots, allow_resident);
    let mut retired = 0;
    let mut bytes = 0;
    let mut roots = 0;
    let mut ids = Vec::new();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    for (row, root, _) in candidates {
        let key = row.key;
        if retired >= max || bytes >= EVICT_BYTES_PER_SWEEP {
            break;
        }
        let w = &spans[&key];
        // Asked for every candidate, as `evict_idle` asks it at each of its
        // own sites: a span the residency set still holds is no exception to
        // it. It used to be asked only of a span out of the set, which was
        // `MIX_METAL_TRIM_RESIDENT_SPANS`'s gate — and the cold reap turns
        // that gate on for every run, so the question went unasked on the
        // default path, where a window naming the span's pages would have been
        // left reading missing for good (`evict_idle`'s rule:
        // `super::pages::name_holding`'s fast path only marks the window used,
        // it never names such a wrap again). `wrap_in_use` answers from the
        // descriptor heaps' uses, not from the page tables, so it is no
        // substitute. A page-bitmap read, against a sweep already capped at
        // `COLD_EVICTS_PER_SWEEP` spans.
        if super::pages::any_covered(key.0 as u64, key.1 as u64)
            || crate::descriptor::metal::wrap_in_use(w.wrap_id)
        {
            continue;
        }
        let Some(w) = spans.remove(&key) else { continue };
        if let Some(id) = w.id
            && super::pages::unmap_pair(id)
        {
            // Root pairs are read only through arguments whose segments pin
            // this span until GPU completion. No pin can start under WRAPS.write().
            ids.push(id);
        }
        for view in crate::descriptor::metal::wrap_gone(w.wrap_id) {
            bury_view(view);
        }
        removed_wrap_ids.push(w.wrap_id);
        bury_wrap(&w);
        retired += 1;
        bytes += w.len as u64;
        roots += usize::from(root);
    }
    super::pages::free_ids(&ids);
    // Any retirement invalidates a list's recorded root views. A pin only
    // proves a span is live when the resolve that made it is still the
    // only path to it, and a recording's root-view cache returns the place
    // it stored without resolving again, so it never re-pins
    // (`list::metal::translate_root_view_cached`). A retired root span's
    // pair id may be another span's by now, so the cache has to be dropped
    // either way: every retired span's `wrap_id` goes into the ring, whether
    // or not it still had a pair.
    note_removed_wraps(&removed_wrap_ids);
    (retired, bytes, roots)
}

/// Releases the owned wraps, over backings nothing can reach, whose memory
/// the title freed or freed and committed again (`VirtualQuery`).
fn release_uncommitted(frame: u64, candidates: &[super::budget::Candidate]) {
    let idle: std::collections::HashSet<super::Handle> = candidates
        .iter()
        .filter(|c| frame.saturating_sub(c.last_used) >= RELEASE_AGE)
        .map(|c| c.handle)
        .collect();
    if idle.is_empty() {
        return;
    }
    let mut suspects = Vec::new();
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for (&start, w) in map.iter() {
            if w.owned && w.allocation != 0 && idle.contains(&w.handle) {
                suspects.push((start, w.len, w.allocation));
            }
        }
    }
    let gone: Vec<(usize, usize)> =
        suspects.into_iter().filter(|&(start, _, allocation)| !still_committed(start, allocation)).map(|(start, len, _)| (start, len)).collect();
    if gone.is_empty() {
        return;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let mut all = Removed::default();
        for (start, len) in gone {
            all.absorb(remove_in(&mut map, start, len));
        }
        all
    };
    let count = removed.wraps.len() as u64;
    if removed.is_empty() {
        return;
    }
    finish_removed(removed);
    if count != 0 {
        let (bytes, ..) = counts();
        tracing::debug!(count, wrapped_mib = bytes >> 20, "metal residency: wraps over memory the title freed or committed again released");
    }
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
fn wait_for_gpu() {
    if unmap_stats() {
        let start = std::time::Instant::now();
        wait_for_serial(super::queue::pending_token());
        note_unmap_wait(start.elapsed(), true);
    } else {
        wait_for_serial(super::queue::pending_token());
    }
}

/// Waits until the GPU has finished submission token `token` (with the same
/// error-state bailout as [`wait_for_gpu`]).
pub(crate) fn wait_for_serial(token: u64) {
    let start = unmap_stats().then(std::time::Instant::now);
    wait_for_serial_until(token);
    if let Some(start) = start {
        note_serial_wait(start.elapsed());
    }
}

fn wait_for_serial_until(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let (started, errors) = (std::time::Instant::now(), m.errors());
    while m.completed() < serial {
        if m.errors() > 0 {
            // Once Metal enters an error state, encodeSignalEvent does not fire
            // on ignored command buffers even though completion handlers still
            // advance `m.completed()`. Avoid stalling 2 s per unmap.
            std::thread::sleep(std::time::Duration::from_millis(1));
            if m.errors() != errors || started.elapsed() > std::time::Duration::from_millis(200) {
                break;
            }
            continue;
        }
        if m.wait(serial, std::time::Duration::from_secs(2)) >= serial {
            break;
        }
        if m.errors() != errors {
            break;
        }
    }
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if waited > std::time::Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<Handle>,
    linear_wrap_ids: Vec<u64>,
    wrap_ids: Vec<u64>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty() && self.linear_wrap_ids.is_empty()
    }

    /// Takes `other`'s wraps, ids and views as its own.
    fn absorb(&mut self, other: Removed) {
        self.any_unmapped |= other.any_unmapped;
        self.needs_wait |= other.needs_wait;
        self.wraps.extend(other.wraps);
        self.ids.extend(other.ids);
        self.views.extend(other.views);
        self.linear_wrap_ids.extend(other.linear_wrap_ids);
    }
}

fn finish_removed(removed: Removed) {
    if unmap_stats() {
        note_removed();
    }
    if !removed.linear_wrap_ids.is_empty() {
        super::texture::evict_linear_wraps(&removed.linear_wrap_ids);
    }
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        wait_for_gpu();
    }
    super::pages::free_ids(&removed.ids);
    for wrap_id in removed.wrap_ids {
        crate::descriptor::metal::forget_uses(wrap_id);
    }
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

/// A zero-size release at the reservation base includes committed islands
/// on the far side of a reserved hole.
fn reservation_len(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut end = at;
    loop {
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is a valid value; the query fills it.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: VirtualQuery only inspects the current process's mapping.
        if unsafe { VirtualQuery(end as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
            || info.AllocationBase as usize != at
        {
            break;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= end {
            break;
        }
        end = next;
    }
    end - at
}

pub(crate) fn unmap_title_memory(at: usize, len: usize) {
    unmap_title_memory_spanning(at, len, release_spans_reservation(crate::wrap_split::on(), crate::descriptor::metal::sync_fast_on()));
}

/// Whether a zero-size (whole-allocation) release takes every wrap in the
/// reservation, not only the one starting at the address: the lazy-wrap split
/// needs it, and so does the descriptor sync fast path
/// (`MIX_METAL_SYNC_FAST`), whose `wrapped_run_end` trusts any wrap still
/// in the map — one left over a page the title has freed is a page the sync
/// then reads.
fn release_spans_reservation(lazy_split: bool, sync_fast: bool) -> bool {
    lazy_split || sync_fast
}

fn unmap_title_memory_spanning(at: usize, len: usize, spanning: bool) {
    unwrap(at, if len == 0 && spanning { reservation_len(at) } else { len });
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
pub(crate) fn unwrap(at: usize, len: usize) {
    if super::metal().is_none() {
        return;
    }
    let _at = crate::stall_watch::enter(crate::stall_watch::Site::Unwrap);
    remove_lazy_range(at, len);
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    super::metal()?;
    let _at = crate::stall_watch::enter(crate::stall_watch::Site::Unwrap);
    remove_lazy_range(at, len);
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if removed.is_empty() {
        return None;
    }
    if !removed.linear_wrap_ids.is_empty() {
        super::texture::evict_linear_wraps(&removed.linear_wrap_ids);
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits()`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            for wrap_id in removed.wrap_ids {
                crate::descriptor::metal::forget_uses(wrap_id);
            }
            None
        } else {
            if !removed.ids.is_empty() || !removed.wrap_ids.is_empty() {
                DEFERRED_IDS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back((token, removed.ids, removed.wrap_ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        for wrap_id in removed.wrap_ids {
            crate::descriptor::metal::forget_uses(wrap_id);
        }
        None
    };
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

fn remove_in(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> Removed {
    let mut removed = Removed::default();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    // Spans over any of it go first (with their typed views).
    {
        let end = at.saturating_add(len.max(1));
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let lo = at.saturating_sub(max_len);
        let gone: Vec<(usize, usize)> = spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k).collect();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::take_wrap_views(w.wrap_id));
                removed.wrap_ids.push(w.wrap_id);
                if super::texture::has_linear_zero_copy() {
                    removed.linear_wrap_ids.push(w.wrap_id);
                }
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: walking back from the end, the ones that reach
    // past `at` come first, and the first that ends before it ends the run.
    let end = at.saturating_add(len);
    let overlapping: Vec<usize> =
        map.range(..end).rev().take_while(|&(&start, w)| start + w.len > at).map(|(&start, _)| start).collect();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &*map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::take_wrap_views(w.wrap_id);
            removed.wrap_ids.push(w.wrap_id);
            if super::texture::has_linear_zero_copy() {
                removed.linear_wrap_ids.push(w.wrap_id);
            }
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    note_removed_wraps(&removed_wrap_ids);
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap, lookups of an address of 0, pages wrapped on
/// demand for a draw's buffer) so far - all since the run began, none of them
/// per frame or per line.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
        MISS_AT_ZERO.load(Ordering::Relaxed),
        ON_DEMAND_WRAPS.load(Ordering::Relaxed),
    )
}

/// Held by the tests that count what `budget::taken` did (an eviction or a
/// sweep counts for the process): another test's eviction in parallel is one
/// more.
#[cfg(test)]
pub(crate) fn counting_tests() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    #[test]
    fn span_bytes_under_named_wraps_count_each_span() {
        let covered: super::BTreeMap<usize, usize> = [(0, 100), (100, 150), (300, 400)].into_iter().collect();
        // Fully covered, partly covered across a gap, overlapping spans, and none.
        assert_eq!(super::intervals_covered_bytes(&[(10, 140)], &covered), 130);
        assert_eq!(super::intervals_covered_bytes(&[(120, 350)], &covered), 30 + 50);
        assert_eq!(super::intervals_covered_bytes(&[(0, 50), (25, 75)], &covered), 100);
        assert_eq!(super::intervals_covered_bytes(&[(150, 300)], &covered), 0);
    }

    use super::*;

    /// A lookup of an address of 0 is an unset slot, not a wrap the port
    /// failed to make: it is counted apart, so the frame line's misses stay
    /// what the title named and the port could not place. Before this, every
    /// unset slot in every descriptor heap and every vertex slot of a draw
    /// raised the "found no wrap" count that show-ow2 was read for.
    #[test]
    fn a_lookup_of_an_address_of_zero_is_not_a_missing_wrap() {
        let _held = counting_tests();
        let (.., misses, at_zero, _) = counts();
        assert!(translate_checked(0, 4096).is_none(), "an address of 0 is nowhere");
        assert!(translate_checked(0, 4).is_none());
        let (.., misses_after, at_zero_after, _) = counts();
        assert_eq!(at_zero_after - at_zero, 2, "counted apart");
        assert_eq!(misses_after, misses, "and not among the missing wraps");
    }

    #[test]
    fn shader_feedback_leaves_cpu_only_commits_lazy() {
        if super::super::metal().is_none() {
            println!("SKIPPED shader feedback: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 1 << 20;
        // SAFETY: our own allocation, released after the Metal wrap is removed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner()).insert(at, len);
        LAZY_NONEMPTY.store(true, Ordering::Release);
        assert!(touch_shader_page(at as u64).is_none());
        assert!(has_lazy_overlap(at, 1));
        assert!(translate(at as u64, 1).is_some());
        assert!(touch_shader_page(at as u64).is_some());
        unwrap(at, len);
        // SAFETY: the bridge no longer retains this test allocation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn lazy_wrap_materializes_only_the_requested_window() {
        let _held = counting_tests();
        if super::super::metal().is_none() {
            println!("SKIPPED lazy_wrap_materializes_only_the_requested_window: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MIB: usize = 1 << 20;
        const PAGE: usize = 64 << 10;
        // SAFETY: private test storage with room to align an 8 MiB range.
        let allocation = unsafe { VirtualAlloc(std::ptr::null(), 12 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(allocation, 0);
        let start = allocation.next_multiple_of(4 * MIB);
        LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner()).insert(start, 8 * MIB);
        LAZY_NONEMPTY.store(true, Ordering::Release);

        let address = start + 3 * MIB;
        assert!(ensure_lazy_wrapped(address, PAGE));
        assert_eq!(wrapped_run_end(address), Some(start + 4 * MIB));
        assert!(has_lazy_overlap(start + 4 * MIB, PAGE));
        let smaller = std::env::var("MIX_METAL_LAZY_CHUNK_MB").is_ok_and(|value| value.trim() == "2");
        assert_eq!(has_lazy_overlap(start, PAGE), smaller);
        assert_eq!(wrapped_run_end(start).is_none(), smaller);

        unwrap(start, 8 * MIB);
        // SAFETY: the complete lazy range and its test wrap have been removed.
        unsafe { VirtualFree(allocation as *mut _, 0, MEM_RELEASE) };
    }

    /// A miss cached early in a batch must not answer for a wrap the same batch
    /// made later. The guest can commit and the GPU reach memory while the pump
    /// holds `BUILDING.read()`: `wrap_committed` writes `LAZY_COMMITS` with no
    /// `BUILDING` write, and `wrap_lazy_chunk` deliberately takes none either,
    /// so a wrap can arrive inside an active `WrapCacheGuard`. The negative
    /// cache used to be invalidated by `EVICT_EPOCH` only, which a wrap does not
    /// bump: it bumps `WRAP_EPOCH`.
    #[test]
    fn a_wrap_made_after_a_miss_in_the_same_batch_still_translates() {
        let _held = counting_tests();
        let _m = match super::super::metal() {
            Some(m) => m,
            None => {
                println!("SKIPPED a_wrap_made_after_a_miss_in_the_same_batch_still_translates: no Metal bridge");
                return;
            }
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 1 << 20;
        // SAFETY: our own allocation, released after the wrap is removed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let guard = WrapCacheGuard::enter();
        // The GPU names this address before the guest has committed it for the
        // GPU: the lookup misses, and the miss is cached for this batch.
        assert!(translate(at as u64, 16).is_none());
        // Mid-batch the guest commits it (`wrap_committed` puts it in
        // `LAZY_COMMITS`) and the GPU reaches it (`pages::name_buffer` ->
        // `reachable`), so a wrap over it exists from now on.
        LAZY_COMMITS.write().unwrap_or_else(|e| e.into_inner()).insert(at, LEN);
        LAZY_NONEMPTY.store(true, Ordering::Release);
        reachable(at as u64, LEN as u64);
        // `ensure_lazy_wrapped` normally consumes the range; belt and braces.
        remove_lazy_range(at, LEN);
        assert!(wrapped_run_end(at).is_some(), "the batch made a wrap over the address");
        // The same address, later in the same batch: the cached miss answers
        // without looking at `WRAPS`, so the wrap just made is invisible.
        assert!(
            translate(at as u64, 16).is_some(),
            "a wrap made in this batch is still translated"
        );
        drop(guard);
        unwrap(at, LEN);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    fn map(wraps: &[(usize, usize, u64)]) -> BTreeMap<usize, Wrap> {
        wraps
            .iter()
            .map(|&(at, len, gpu)| {
                (
                    at,
                    Wrap {
                        len,
                        handle: at as u64,
                        base_offset: 0,
                        gpu,
                        id: Some(at as u32 >> 16),
                        wrap_id: at as u64,
                        owned: true,
                        root_only: AtomicBool::new(false),
                        touched: AtomicBool::new(false),
                        last_frame: AtomicU64::new(0),
                        allocation: 0,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn root_span_preserves_a_contiguous_physical_section() {
        const PAGE: usize = 64 << 10;
        let mut wraps = map(&[(PAGE, PAGE, 0), (2 * PAGE, PAGE, 0), (3 * PAGE, PAGE, 0), (4 * PAGE, PAGE, 0)]);
        for i in 2..=4 {
            let w = wraps.get_mut(&(i * PAGE)).unwrap();
            w.handle = 7;
            w.base_offset = i * PAGE;
        }
        let start = |wraps: &BTreeMap<usize, Wrap>, enabled| root_span_start(wraps, 3 * PAGE, 5 * PAGE, PAGE, enabled);
        assert_eq!(start(&wraps, true), 2 * PAGE);
        assert_eq!(start(&wraps, false), PAGE);
        wraps.get_mut(&(2 * PAGE)).unwrap().base_offset = 0;
        assert_eq!(start(&wraps, true), 3 * PAGE, "a physical offset gap ends backward coalescing");
        wraps.get_mut(&(4 * PAGE)).unwrap().handle = 8;
        assert_eq!(start(&wraps, true), PAGE, "a request across sections keeps the contiguous title range");
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // Use ranges larger than the small-span coalescing limit so the two
        // requests cannot legitimately resolve to a single pre-expanded view.
        const PART: usize = 1 << 20;
        // SAFETY: the test owns this committed reservation until both spans are gone.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PART, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + k * PART, PART);
        }
        let short = translate(base as u64, (2 * PART) as u64).expect("2 MiB span");
        let long = translate(base as u64, (3 * PART) as u64).expect("3 MiB span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        // Each span of its own is another Metal buffer over these pages, so the
        // budget counts it and knows the range it covers
        // (`MIX_METAL_WRAP_BUDGET_MB`, `crate::metal_residency`).
        let candidates = super::super::budget::candidates(&|_| false);
        let of = |handle: u64| candidates.iter().find(|c| c.handle == handle).copied();
        for (place, len) in [(short, 2 * PART), (long, 3 * PART)] {
            let c = of(place.handle).expect("the span is a backing");
            assert_eq!(c.bytes, len as u64);
            assert_eq!(c.span, (base as u64, (base + len) as u64));
        }
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 * PART)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 * PART)), "longer span is tracked");
        }
        unwrap(base, 3 * PART);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 * PART)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 * PART)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn simultaneous_root_and_direct_requests_share_one_owned_span() {
        let _held = counting_tests();
        if super::super::metal().is_none() {
            println!("SKIPPED simultaneous_root_and_direct_requests_share_one_owned_span: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PART: usize = 1 << 20;
        const LEN: usize = 4 * PART;
        const WORKERS: usize = 8;
        // SAFETY: this reservation is used only by the test and its scoped workers.
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for offset in (0..LEN).step_by(PART) {
            wrap(base + offset, PART);
        }

        let raced_before = RACED_SPAN_CREATIONS.count.load(Ordering::Relaxed);
        let started = std::sync::Barrier::new(WORKERS);
        let places = std::thread::scope(|scope| {
            (0..WORKERS)
                .map(|worker| {
                    let started = &started;
                    scope.spawn(move || {
                        let map = WRAPS.read().unwrap();
                        started.wait();
                        if worker % 2 == 0 {
                            span_for_root_view(&map, base, base, base + LEN, base, true, false)
                        } else {
                            span(&map, base, LEN, false)
                        }.expect("covering Metal buffer")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert!(places.iter().all(|p| p.handle == places[0].handle && p.gpu == places[0].gpu));
        assert!(places.iter().step_by(2).all(|p| p.id.is_some() && p.id == places[0].id));
        assert_eq!(SPANS.read().unwrap()[&(base, LEN)].handle, places[0].handle);
        if trace_span_creations() && crate::switch::on("MIX_METAL_SERIALIZE_SPAN_CREATION") {
            assert_eq!(RACED_SPAN_CREATIONS.count.load(Ordering::Relaxed), raced_before);
        }
        unwrap(base, LEN);
        // SAFETY: the workers have exited and no GPU command references the pages.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn an_idle_nonresident_span_keeps_its_title_pages_when_recreated() {
        let _held = counting_tests();
        let Some(m) = super::super::metal() else {
            println!("SKIPPED an_idle_nonresident_span_keeps_its_title_pages_when_recreated: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 1 << 16;
        const LEN: usize = 2 * PAGE;
        // SAFETY: these pages belong to this test until the wraps go away.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u32>();
        assert!(!memory.is_null());
        // SAFETY: the newly allocated range starts with an aligned writable word.
        unsafe { memory.write(0x1234_5678) };
        let base = memory as usize;
        wrap(base, PAGE);
        wrap(base + PAGE, PAGE);
        let (prior, pins) = collecting(|| translate(base as u64, LEN as u64).expect("cross-wrap span"));
        assert!(prior.id.is_none());
        m.resident(prior.handle, false);
        super::super::budget::taken(&[prior.handle]);
        let frame = crate::frame::current().saturating_add(90);
        trim_idle_spans(frame, 64, true, false, false, EVICTS_PER_SWEEP);
        assert!(SPANS.read().unwrap().contains_key(&(base, LEN)), "a recorded span stays cached");
        drop(pins);

        trim_idle_spans(frame, 64, true, false, false, EVICTS_PER_SWEEP);
        assert!(!SPANS.read().unwrap().contains_key(&(base, LEN)), "the cold span was retired");
        let revived = translate(base as u64, LEN as u64).expect("new span over the same pages");
        assert_ne!(revived.wrap_id, prior.wrap_id);
        // SAFETY: trimming the Metal view preserves the title mapping above.
        assert_eq!(unsafe { memory.read() }, 0x1234_5678);
        unwrap(base, LEN);
        // SAFETY: the title memory is no longer wrapped by this test.
        unsafe { VirtualFree(memory.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn compact_buffer_span_keeps_the_full_descriptor_range() {
        let _held = counting_tests();
        let Some(m) = super::super::metal() else {
            println!("SKIPPED compact_buffer_span_keeps_the_full_descriptor_range: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const REGION: usize = 1 << 20;
        const LEN: usize = 32;
        // SAFETY: a fresh title range owned by this test.
        let memory = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * REGION, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        }.cast::<u8>();
        assert!(!memory.is_null());
        let base = memory as usize;
        wrap(base, REGION);
        wrap(base + REGION, REGION);
        super::super::pages::name_buffer(base as u64, (2 * REGION) as u64);

        let address = (base + REGION - LEN / 2) as u64;
        let (prior, single) = translate_checked_with_padding(address, LEN as u64, true).unwrap();
        assert!(!single);
        assert!(prior.left >= LEN && prior.left < REGION);
        assert_eq!(translate(address, LEN as u64).unwrap().wrap_id, prior.wrap_id);

        let mut stream = super::super::Stream::default();
        stream.fill(prior.handle, prior.offset, LEN as u64, 0x6d);
        let serial = m.submit(&mut stream).expect("fill across the original wraps");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: the title pages remain owned by this test and the GPU is done.
        let bytes = unsafe { std::slice::from_raw_parts(memory.add(REGION - LEN / 2), LEN) };
        assert_eq!(bytes, &[0x6d; LEN]);

        unwrap(base, REGION);
        wrap(base, REGION);
        let (replaced, _) = translate_checked_with_padding(address, LEN as u64, true).unwrap();
        assert_ne!(replaced.wrap_id, prior.wrap_id);
        super::super::pages::buffer_released(base as u64, (2 * REGION) as u64);
        unwrap(base, 2 * REGION);
        // SAFETY: the GPU is done and the ranges have been unwrapped.
        unsafe { VirtualFree(memory.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn cold_root_only_span_retires_after_coverage_and_pins_end() {
        let _held = counting_tests();
        let Some(m) = super::super::metal() else {
            println!("SKIPPED cold_root_only_span_retires_after_coverage_and_pins_end: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 1 << 16;
        const LEN: usize = 2 * PAGE;
        // SAFETY: a fresh, aligned title range owned by this test.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!memory.is_null());
        let base = memory as usize;
        wrap(base, PAGE);
        wrap(base + PAGE, PAGE);
        super::super::pages::name_buffer(base as u64, LEN as u64);
        let (prior, pins) = collecting(|| translate_root_view(base as u64).expect("owned root span"));
        let id = prior.id.expect("root pair");
        assert!(SPANS.read().unwrap()[&(base, LEN)].root_only.load(Ordering::Relaxed));

        let frame = crate::frame::current().saturating_add(90);
        drop(pins);
        trim_idle_spans(frame, 64, false, true, false, EVICTS_PER_SWEEP);
        assert!(SPANS.read().unwrap().contains_key(&(base, LEN)), "the named pages keep the span");
        assert!(super::super::pages::named_at(base as u64));
        assert!(super::super::pages::named_at((base + PAGE) as u64));

        let (same, pins) = collecting(|| translate_root_view(base as u64).expect("the same named span"));
        assert_eq!(same.wrap_id, prior.wrap_id);
        super::super::pages::buffer_released(base as u64, LEN as u64);
        trim_idle_spans(frame, 64, false, true, false, EVICTS_PER_SWEEP);
        assert!(SPANS.read().unwrap().contains_key(&(base, LEN)), "the recorded root pair is still pinned");
        drop(pins);
        trim_idle_spans(frame, 64, false, true, false, EVICTS_PER_SWEEP);
        assert!(!SPANS.read().unwrap().contains_key(&(base, LEN)));
        assert!(!super::super::pages::unmap_pair(id), "the old root pair was cleared");

        let (revived, pins) = collecting(|| translate_root_view(base as u64).expect("recreated root span"));
        assert_ne!(revived.wrap_id, prior.wrap_id);
        let mut stream = super::super::Stream::default();
        stream.fill(revived.handle, (PAGE - 4) as u64, 8, 0x7d);
        let serial = m.submit(&mut stream).expect("fill both pages through the new span");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        drop(pins);
        // SAFETY: these bytes are on both sides of the page boundary and the GPU write is complete.
        let bytes = unsafe { std::slice::from_raw_parts(memory.add(PAGE - 4), 8) };
        assert_eq!(bytes, &[0x7d; 8]);

        let direct = translate((base + PAGE - 4) as u64, 8).expect("a buffer view can reuse the root span");
        assert_eq!(direct.wrap_id, revived.wrap_id);
        trim_idle_spans(frame, 64, false, true, false, EVICTS_PER_SWEEP);
        assert!(SPANS.read().unwrap().contains_key(&(base, LEN)), "a general byte-range lookup prevents early retirement");
        unwrap(base, LEN);
        // SAFETY: the title pages belong to this test and have been unwrapped.
        unsafe { VirtualFree(memory.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn a_section_kept_resident_is_not_counted_as_evicted() {
        const PAGE: usize = 1 << 16;
        // Two views of one pooled section (handle 7) and one buffer of its own.
        let gone = [(7, 0, PAGE), (7, PAGE, PAGE), (9, 0x2_0000, 2 * PAGE)];
        assert_eq!(evicted_totals(&gone, &Default::default()), (3, (4 * PAGE) as u64), "nothing kept: every wrap left");
        let stayed = [(7, 0, PAGE), (7, PAGE, PAGE)].into_iter().map(|(handle, ..): (super::Handle, usize, usize)| handle).collect();
        assert_eq!(
            evicted_totals(&gone, &stayed),
            (1, (2 * PAGE) as u64),
            "a pooled section kept resident still holds its views' memory"
        );
    }

    #[test]
    fn retiring_a_root_only_span_rebases_recorded_views() {
        let _held = counting_tests();
        let name = "retiring_a_root_only_span_rebases_recorded_views";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 1 << 16;
        const LEN: usize = 2 * PAGE;
        // SAFETY: a fresh, aligned title range owned by this test.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!memory.is_null());
        let base = memory as usize;
        wrap(base, PAGE);
        wrap(base + PAGE, PAGE);
        let (prior, pins) = collecting(|| translate_root_view(base as u64).expect("owned root span"));
        assert!(prior.id.is_some(), "a root view binds through a heap pair");
        let frame = crate::frame::current().saturating_add(90);
        drop(pins);
        let before = epochs();
        let (retired, _, roots) = trim_idle_spans(frame, 64, false, true, false, EVICTS_PER_SWEEP);
        assert!(retired >= 1 && roots >= 1, "the idle root-only span was retired");
        assert!(!SPANS.read().unwrap().contains_key(&(base, LEN)));
        // A recording's root-view cache hands back the place it stored without
        // resolving again, so it never re-pins: retiring the span has to be
        // enough for the next recorded command to resolve the address afresh
        // (`list::metal::with` clears on a new `unmap_epoch`).
        assert_ne!(
            epochs(),
            before,
            "a root-only retirement still rebases recorded views, whose pair id may belong to another span now"
        );
        unwrap(base, LEN);
        // SAFETY: the title pages belong to this test and have been unwrapped.
        unsafe { VirtualFree(memory.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn a_cold_pooled_section_does_not_remove_its_heap() {
        let _held = counting_tests();
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_cold_pooled_section_does_not_remove_its_heap: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED a_cold_pooled_section_does_not_remove_its_heap: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 1 << 16;
        let cold = crate::alias::MetalPhysicalHeap::new(PAGE).expect("cold pooled section");
        let active = crate::alias::MetalPhysicalHeap::new(PAGE).expect("active pooled section");
        let (cold_handle, cold_offset, cold_gpu) = cold.slice(0);
        let (active_handle, active_offset, active_gpu) = active.slice(0);
        if super::super::budget::is_managed(cold_handle) {
            println!("SKIPPED a_cold_pooled_section_does_not_remove_its_heap: dedicated sections configured");
            return;
        }
        // SAFETY: these views belong to this test, and the sections outlive them.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: as above, a page of it a view.
        assert!(unsafe { cold.alias_view(base, 0, PAGE) });
        // SAFETY: as above, the next page a view.
        assert!(unsafe { active.alias_view(base + PAGE, 0, PAGE) });
        wrap_slice(base, PAGE, cold_handle, cold_offset, cold_gpu);
        wrap_slice(base + PAGE, PAGE, active_handle, active_offset, active_gpu);
        let owned_at = base + 2 * PAGE;
        wrap(owned_at, PAGE);
        let owned_handle = translate(owned_at as u64, PAGE as u64).unwrap().handle;
        assert!(super::super::budget::is_managed(owned_handle));
        let pinned = WRAPS.read().unwrap().values().filter_map(|w| {
            (w.handle != cold_handle && w.handle != owned_handle).then_some(w.handle)
        }).collect();
        let before = m.residency();
        assert!(before.staging_used >= (2 * PAGE) as u64, "the test uses the native shared buffer pool");
        let frame = crate::frame::current().saturating_add(4);
        assert_eq!(evict_idle_with_pool_guard(frame, m, 2, &pinned, true), (2, (2 * PAGE) as u64));
        assert!(WRAPS.read().unwrap()[&base].id.is_none(), "the cold page still becomes unnamed");
        let after = m.residency();
        assert_eq!(after.heaps, before.heaps, "unnaming one pooled child keeps its allocation resident");
        assert!(after.evicted_bytes > before.evicted_bytes, "the independently managed buffer still leaves residency");
        let mut stream = super::super::Stream::default();
        stream.fill(active_handle, active_offset as u64, 16, 0x67);
        let serial = m.submit(&mut stream).expect("sibling section write");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: the GPU has finished writing to the still-mapped section.
        assert_eq!(unsafe { (base as *const u8).add(PAGE).read() }, 0x67);
        assert_eq!(m.errors(), 0);
        unwrap(base, 3 * PAGE);
        // SAFETY: nothing may access the test views again.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_physical_section_is_one_small_buffer_of_its_own() {
        let _held = counting_tests();
        let name = "a_physical_section_is_one_small_buffer_of_its_own";
        // With pooling disabled, one named page may pin its 32 MiB section.
        assert_eq!(crate::alias::section_pages() * (64 << 10), crate::alias::SECTION_PIECES);
        assert_eq!(crate::alias::SECTION_PIECES, 32 << 20);
        if !std::env::var("MIX_METAL_POOL_SECTIONS").is_ok_and(|v| v.trim() == "0") {
            println!("SKIPPED {name}: needs MIX_METAL_POOL_SECTIONS=0");
            return;
        }
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let cap = crate::alias::SECTION_PIECES;
        let heap = crate::alias::MetalPhysicalHeap::new(cap).expect("a section");
        let (handle, offset, gpu) = heap.slice(0);
        assert_eq!(offset, 0, "the section starts at its buffer's start");
        // The section is a backing of its own: the residency budget counts it,
        // and it can leave the set without the others (`crate::metal_residency`).
        let candidates = crate::metal_residency::candidates(&|_| false);
        let mine = candidates.iter().find(|c| c.handle == handle);
        assert!(mine.is_some_and(|c| c.bytes == cap as u64), "the section is a managed backing of its size");
        m.resident(handle, false);
        let (count, bytes) = crate::metal_residency::taken(&[handle]);
        assert_eq!((count, bytes), (1, cap as u64));
        // A view of one of its pages still maps and translates after that.
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: fresh 64 KiB pages to remap the section's first page onto.
        let view = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(view, 0);
        // SAFETY: the view is ours and the section outlives it.
        assert!(unsafe { heap.alias_view(view, 0, 1 << 16) });
        wrap_slice(view, 1 << 16, handle, offset, gpu);
        let place = translate(view as u64, 16).expect("the view is wrapped");
        assert_eq!(place.handle, handle);
        let (_, _, _, back_in) = crate::metal_residency::counts();
        assert!(back_in >= 1, "using the section puts it back in the residency set");
        unwrap(view, 1 << 16);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(view as *mut _, 0, MEM_RELEASE) };
        drop(heap);
    }

    #[test]
    fn lazy_wrap_keeps_gpu_pages_on_both_sides_of_a_hole() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED lazy_wrap_keeps_gpu_pages_on_both_sides_of_a_hole: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        // SAFETY: reserve four aligned GPU pages, committing only the two ends.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        for address in [at, at + 3 * PAGE] {
            // SAFETY: committing a page of the reservation above.
            assert_eq!(unsafe { VirtualAlloc(address as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize, address);
        }
        wrap_lazy_chunk(at, 4 * PAGE, true);
        assert!(translate((at + PAGE) as u64, 16).is_none());
        let mut stream = super::super::Stream::default();
        for (address, value) in [(at, 0x36), (at + 3 * PAGE, 0x94)] {
            let p = translate(address as u64, 16).expect("committed GPU page beside the hole");
            stream.fill(p.handle, p.offset, 16, value);
        }
        let serial = m.submit(&mut stream).expect("GPU writes to both pages");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: GPU writes completed and both addresses are committed.
        assert_eq!(unsafe { *(at as *const u8) }, 0x36);
        // SAFETY: as above.
        assert_eq!(unsafe { *((at + 3 * PAGE) as *const u8) }, 0x94);
        assert_eq!(reservation_len(at), 4 * PAGE);
        unwrap(at, reservation_len(at));
        assert!(translate(at as u64, 16).is_none());
        assert!(translate((at + 3 * PAGE) as u64, 16).is_none());
        // SAFETY: our reservation, no longer in use.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_wrap_taken_out_of_the_residency_set_comes_back_when_it_is_used_again() {
        let _held = counting_tests();
        let name = "a_wrap_taken_out_of_the_residency_set_comes_back_when_it_is_used_again";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 1 << 20;
        // SAFETY: fresh pages we wrap and fill on the GPU.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        wrap(at, LEN);
        let before = translate(at as u64, 16).expect("wrapped");
        // What the sweep does when nothing can reach a wrap: out of the
        // residency set, alive and at the same address.
        let (_, out_before, _, _) = super::super::budget::counts();
        m.residents(&[before.handle], false);
        let (count, bytes) = super::super::budget::taken(&[before.handle]);
        assert_eq!((count, bytes), (1, LEN as u64), "the backend counts the wrap it took out");
        // Used again: put back before the GPU names it.
        let after = translate(at as u64, 16).expect("still wrapped");
        assert_eq!((after.handle, after.gpu), (before.handle, before.gpu), "same wrap, same address");
        let (_, out, _, back_in) = super::super::budget::counts();
        assert_eq!(out, out_before + 1, "taken out once");
        assert!(back_in >= 1, "and put back when it was used again");
        let mut s = super::super::Stream::default();
        s.fill(after.handle, 0, 0x100, 0x5a);
        s.barrier();
        s.copy((after.handle, 0), (after.handle, 0x2000), 0x100);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        // SAFETY: inside our pages, and the GPU is done.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 0x2100) };
        assert!(bytes[0x2000..0x2100].iter().all(|&b| b == 0x5a), "the GPU read the wrap put back");
        assert_eq!(m.errors(), 0, "no command buffer failed");
        unwrap(at, LEN);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address()` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        // A root descriptor starts in page 2. Page 1 is an earlier slice of
        // the same heap, whereas the detached page 0 now has its own buffer.
        wrap(base, PAGE);
        let root = {
            let map = WRAPS.read().unwrap();
            span_for_root_view(&map, base + 2 * PAGE, base + 2 * PAGE, base + 4 * PAGE, base, true, true)
                .expect("root section span")
        };
        assert!(root.id.is_some());
        assert_eq!(root.handle, sec_handle);
        assert_eq!(root.gpu, sec_gpu + (2 * PAGE) as u64);
        assert_eq!(root.offset, (2 * PAGE) as u64);
        assert_eq!(root.wrap_offset, PAGE as u64);
        assert_eq!(root.left, 2 * PAGE);
        let mut s = super::super::Stream::default();
        s.copy((root.handle, root.offset + PAGE as u64), (dst_place.handle, dst_place.offset), 4);
        let serial = m.submit(&mut s).expect("copy a word from the final page of the root span");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: the GPU completed the copy into our live destination.
        assert_eq!(unsafe { (dst as *const u32).read_volatile() }, 0xa500_0003);

        unwrap(base, PAGE);
        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wrapped_run_end_returns_live_wrap_end_and_none_after_unwrap() {
        let name = "wrapped_run_end_returns_live_wrap_end_and_none_after_unwrap";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 2 * (1 << 16);
        // SAFETY: fresh aligned allocation owned by this test.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(mem, 0);
        assert_eq!(wrapped_run_end(mem), None);
        wrap(mem, LEN);
        assert_eq!(wrapped_run_end(mem), Some(mem + LEN));
        assert_eq!(wrapped_run_end(mem + (1 << 16) + 123), Some(mem + LEN));
        assert_eq!(wrapped_run_end(mem + LEN), None);
        unwrap(mem, LEN);
        assert_eq!(wrapped_run_end(mem), None);
        // SAFETY: unwrapped and owned by this test.
        unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) };
    }

    /// A zero-size release takes every wrap in the reservation, not only the one
    /// starting at the address: the descriptor sync fast path
    /// (`MIX_METAL_SYNC_FAST`) trusts `wrapped_run_end`, so a wrap left over
    /// a page the title has freed is a page the sync then reads.
    #[test]
    fn a_zero_size_release_removes_every_wrap_in_the_reservation() {
        let name = "a_zero_size_release_removes_every_wrap_in_the_reservation";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // The fast path widens the release on its own, and the split still does.
        assert!(release_spans_reservation(false, true), "the sync fast path spans the reservation");
        assert!(release_spans_reservation(true, false), "the lazy-wrap split spans the reservation");
        assert!(!release_spans_reservation(false, false), "with neither, the release stays narrow");
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 1 << 16;
        // SAFETY: fresh reservations of ours, two wraps in each.
        let (whole, narrow) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
                VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
            )
        };
        assert_ne!(whole, 0);
        assert_ne!(narrow, 0);
        for at in [whole, narrow] {
            wrap(at, PAGE);
            wrap(at + PAGE, PAGE);
            assert_eq!(reservation_len(at), 2 * PAGE, "one reservation, two wraps");
            assert_eq!(wrapped_run_end(at + PAGE), Some(at + 2 * PAGE));
        }
        // What the fast path asks for: both wraps go, so nothing answers for the
        // freed page any more.
        unmap_title_memory_spanning(whole, 0, true);
        assert_eq!(wrapped_run_end(whole), None);
        assert_eq!(wrapped_run_end(whole + PAGE), None, "the release takes both wraps");
        // The narrow release, which the fast path took before: the second wrap
        // outlives the free, which is the read this test's fix closes.
        unmap_title_memory_spanning(narrow, 0, false);
        assert_eq!(wrapped_run_end(narrow), None, "the wrap starting at the address goes");
        assert_eq!(wrapped_run_end(narrow + PAGE), Some(narrow + 2 * PAGE), "and the one after it stays");
        unwrap(narrow + PAGE, PAGE);
        assert_eq!(wrapped_run_end(narrow + PAGE), None);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(whole as *mut _, 0, MEM_RELEASE);
            VirtualFree(narrow as *mut _, 0, MEM_RELEASE);
        }
    }
}
