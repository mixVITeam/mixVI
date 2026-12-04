//! mac: what of the title's memory the GPU keeps in reach
//! (`VICTORY_METAL_WRAP_BUDGET_MB`, `VICTORY_METAL_WRAP_IDLE_FRAMES`).
//!
//! Every wrap of title memory, and every shared buffer backing XMem physical
//! pages, is untracked (`MTLResourceHazardTrackingModeUntracked`) and made
//! resident when it is made: an untracked resource the residency set does not
//! hold cannot be touched by the GPU at all. So the set grows with everything
//! the title ever commits; on an 18 GB M3 Pro it held 13.3 GiB in 132
//! allocations, the device's whole working set, and the driver then failed
//! command buffers with `kIOGPUCommandBufferCallbackErrorOutOfMemory` while
//! the rest of the game's memory went to swap.
//!
//! The set may hold less than the title has committed. A backing allocation
//! taken out of it stays alive, keeps its address and stays readable on the
//! CPU; only the GPU's reach goes until it is put back. The GPU reaches title
//! memory in exactly two ways, and both are known here:
//!
//! - a command buffer names a wrap's address: recorded or resolved through
//!   [`crate::metal::memory::translate`], which pins the wrap
//!   (`crate::metal::memory::Pins`) until that submission has completed on the
//!   GPU;
//! - a shader computes an address: it finds the memory through the page table
//!   (`crate::metal::pages`), which names a page only while a title buffer
//!   covering it is used (`name_buffer`, `name_holding`).
//!
//! So an allocation nothing pinned and none of whose pages a table names is
//! out of reach: it may leave the set ([`choose`]). Anything that translates
//! an address in it, or names a page of it, puts it back first ([`touch`],
//! `crate::metal::memory::reachable`).
//!
//! A wrap nothing has reached for `idle` frames is out of reach even where a
//! table names one of its pages: the sweep has its pages unnamed and takes it
//! out of the set (`crate::metal::memory::evict_idle`), and the next
//! submission that reaches it names them and puts it back first. A wrap a live
//! view heap's slot writes through (`View::Unordered`) is never unnamed: a
//! shader's writes there would land in the null view. Nor is a wrap whose
//! pages a live window or a registered title buffer still names in a table, or
//! one that is memory of ours: the covered-page fast path in
//! `crate::metal::pages::name_holding` never names an evicted wrap again, so
//! those pages would read missing for good while the table still says they are
//! there. `VICTORY_METAL_UNNAME=0` turns the idleness unname off
//! (`crate::metal::memory::unname`).
//!
//! The room is kept under a budget by least recently used, and allocations
//! not used for many frames are let go even under it. The budget is the
//! device's, not the set's: what counts against it is everything the device
//! has allocated ([`Settings::budget`], `Residency::allocated`: the set's own
//! bytes, the pooled heaps, the textures' own allocations and what is outside
//! the set entirely), less a headroom left to the rest of the game. Run jd-21
//! measured the set holding 12,404 MiB of wraps on a device that had allocated
//! 13,490 of its 13,639 MiB working set: a budget over the wraps alone cannot
//! bind there. Both are sized for a small Mac: on 32 GB or more the backend
//! keeps every allocation resident, as before, unless a switch says otherwise.
//! The rules are here, outside the Windows-only backend, so their tests run on
//! any host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// A Metal handle (`crate::metal::Handle`).
pub(crate) type Handle = u64;

/// A backing allocation the GPU can be given.
#[derive(Clone, Copy, Debug)]
struct Backing {
    bytes: u64,
    /// The frame [`touch`] last saw an address in it.
    last_used: u64,
    /// In the residency set now.
    resident: bool,
    /// Memory of ours, not the title's: always resident (the page tables and
    /// the upload buffers are reached through heap slots and stream words
    /// that nothing re-resolves).
    permanent: bool,
    /// For a span, the title address range it covers: a span is another buffer
    /// over pages whose views are elsewhere, so the sweep asks the page tables
    /// about this range rather than about the wraps it spans. `(0, 0)`: ask
    /// about the wraps over the backing instead.
    span: (u64, u64),
    /// A sampled texture's copy. Not counted with the wraps, and not taken out
    /// by their sweep: the texture cache keeps it to its own cap and its own
    /// age (`super::texture::evict_unused`).
    texture: bool,
}

/// The backing allocations this module moves in and out of the residency set.
static BACKINGS: Mutex<Option<HashMap<Handle, Backing>>> = Mutex::new(None);
/// True once an allocation has been taken out: [`touch`] skips the map until.
static TAKEN: AtomicBool = AtomicBool::new(false);
/// Bytes of the managed backings that are in the residency set.
static RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocations taken out and put back so far, and the bytes taken out.
static OUT: AtomicU64 = AtomicU64::new(0);
static OUT_BYTES: AtomicU64 = AtomicU64::new(0);
static BACK_IN: AtomicU64 = AtomicU64::new(0);

/// A backing that may be taken out now, as the sweep found it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub(crate) handle: Handle,
    pub(crate) bytes: u64,
    pub(crate) last_used: u64,
    /// The title address range a span covers (`(0, 0)`: none of its own).
    pub(crate) span: (u64, u64),
}

/// What the two switches say: the room managed backings may take, and how
/// long one may go unused before it is let go regardless.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    /// Bytes the device may have allocated, 0: no cap. This is the device's
    /// whole allocation, not the set's own bytes: the wraps yield to the
    /// heaps, the texture copies, our own buffers and what is outside the set
    /// (`Residency::allocated`).
    pub(crate) budget: u64,
    /// Frames, 0: never let go for idleness alone.
    pub(crate) idle: u64,
    /// Allocations the residency set may hold, 0: no cap. A set of many
    /// thousands is a kernel accounting bug's playground
    /// (`Memory object not found in fMemoryCountedSet`, a 12,146 allocation
    /// set), so the sweeps keep it small.
    pub(crate) max_allocs: u64,
}

/// A backing is let go only once it has gone this many frames unused, so a
/// section a frame merely skipped is not taken out and put back every sweep.
/// It counts frames the GPU has finished: 30 of them is far more than the
/// queue ever runs behind, and the churn of a short age (a fifth of the
/// allocations restored each sweep) was most of the residency traffic.
pub(crate) const MIN_AGE: u64 = 30;

/// Allocations one sweep may take out. Every change to the set is a kernel
/// operation on a set the kernel accounts, so the sweeps are gentle: the next
/// one picks up where this left off.
const TAKES_PER_SWEEP: usize = 256;

/// A hard sweep, after the set refused an addition the GPU needs: the frames
/// of age it still insists on (what a frame running now or one frame back
/// names stays), and the allocations it may take. A refusal means the set is
/// at the library's cap or the device is full, and nothing pinned and nothing
/// young may move, so the room has to come from what is a couple of frames old
/// -- at once, rather than a quarter of a GiB a sweep.
const HARD_AGE: u64 = 2;
const HARD_TAKES: usize = 1024;

/// Allocations the residency set may hold on a small Mac: the wraps and
/// pieces of a few GiB, not the tens of thousands a per-texture allocation
/// reached before the copies went back into pooled heaps.
const MAX_ALLOCS: u64 = 4096;

/// The Mac's memory below which the switches default on: a smaller Mac's
/// working set is smaller than the title's commits.
const SMALL_MAC: u64 = 32 << 30;

/// Frames of no use after which a backing is let go on a small Mac, and after
/// which a wrap the GPU cannot reach has its pages unnamed and leaves the set
/// (`crate::metal::memory::evict_idle`). 600 frames was twelve seconds at the
/// title's 50 frames a minute and left the device over its budget for whole
/// minutes at a time; 100 is about two seconds there and still far more than
/// the queue runs behind.
const SMALL_MAC_IDLE: u64 = 100;

/// The device's room the budget leaves to everything the GPU backend does not
/// manage: the title's own GPU work in flight, the driver's allocations, the
/// window's drawables and the rest of the game. Between the set's bytes and the
/// working set there has to be somewhere for the driver to put a command
/// buffer's scratch and for the next texture copy to land, or the driver fails
/// command buffers with `kIOGPUCommandBufferCallbackErrorOutOfMemory` while
/// the title goes to swap.
pub(crate) const HEADROOM: u64 = 512 << 20;

static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
/// Whether the Mac is a small one: what the switches left unset default to.
static SMALL: OnceLock<bool> = OnceLock::new();
/// The device's working set in bytes, as the bridge reported it at start-up.
static WORKING_SET: AtomicU64 = AtomicU64::new(0);
/// The Mac's physical memory in bytes, as [`announce`] was given it.
static PHYSICAL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn settings() -> Option<Settings> {
    SETTINGS.get().copied().flatten()
}

/// The device's working set in bytes, as the bridge reported it (0: unknown).
pub(crate) fn working_set() -> u64 {
    WORKING_SET.load(Ordering::Relaxed)
}

/// Whether this is a small Mac (under 32 GB of memory): what the switches
/// left unset default to. Unknown counts as large, so nothing moves.
pub(crate) fn small_mac() -> bool {
    SMALL.get().copied().unwrap_or(false)
}

/// A small Mac with at least this much memory has room for a larger texture
/// cache: on a 24 GB M5 the device held 13.6 GiB of a 17.7 GiB working set
/// with the larger cache, against 11.4 GiB with the small Mac's.
const ROOMY_MAC: u64 = 20 << 30;

/// Whether this is a small Mac with room to spare (20 GB to under 32 GB):
/// the texture cache's defaults are larger there
/// (`crate::metal::texture`). Unknown memory counts as not roomy.
pub(crate) fn roomy_mac() -> bool {
    small_mac() && PHYSICAL.load(Ordering::Relaxed) >= ROOMY_MAC
}

/// Reads and reports the two switches. Called once the device is up, with
/// its memory (`physical` bytes, `working_set` bytes of GPU memory).
pub(crate) fn announce(physical: u64, working_set: u64) {
    PHYSICAL.store(physical, Ordering::Relaxed);
    let small = *SMALL.get_or_init(|| physical != 0 && physical < SMALL_MAC);
    WORKING_SET.store(working_set, Ordering::Relaxed);
    let settings = SETTINGS.get_or_init(|| {
        let budget = match std::env::var("VICTORY_METAL_WRAP_BUDGET_MB").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().map_or(0, |mb| mb << 20),
            // The device's working set less a headroom for everything that is
            // not ours to take: the budget is answered on the device's own
            // count of what it has allocated (`Residency::allocated`), so the
            // heaps, the texture copies and what is outside the set all count
            // against it and the wraps yield to them.
            None => {
                if small {
                    working_set.saturating_sub(HEADROOM)
                } else {
                    0
                }
            }
        };
        let idle = match std::env::var("VICTORY_METAL_WRAP_IDLE_FRAMES").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().unwrap_or(0),
            None => {
                if small {
                    SMALL_MAC_IDLE
                } else {
                    0
                }
            }
        };
        let max_allocs = match std::env::var("VICTORY_METAL_RESIDENCY_MAX_ALLOCS").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().unwrap_or(0),
            None => {
                if small {
                    MAX_ALLOCS
                } else {
                    0
                }
            }
        };
        Some(Settings { budget, idle, max_allocs }).filter(|s| s.budget != 0 || s.idle != 0 || s.max_allocs != 0)
    });
    let physical_mib = physical >> 20;
    match *settings {
        Some(Settings { budget, idle, max_allocs }) => tracing::info!(
            small,
            physical_mib,
            working_set_mib = working_set >> 20,
            budget_mib = budget >> 20,
            headroom_mib = HEADROOM >> 20,
            idle_frames = idle,
            max_allocs,
            "metal residency: the device's allocated bytes are held to the working set less a headroom, and wraps and \
             physical sections leave the residency set when the GPU cannot reach them (VICTORY_METAL_WRAP_BUDGET_MB, \
             VICTORY_METAL_WRAP_IDLE_FRAMES)"
        ),
        None => tracing::info!(
            small,
            physical_mib,
            working_set_mib = working_set >> 20,
            "metal residency: every wrap and physical section stays resident (small Macs default to a budget)"
        ),
    }
}

/// Whether wraps over freed or recommitted title memory are released each
/// sweep (`VICTORY_METAL_RELEASE_FREED`, on below 32 GB).
pub(crate) fn release_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("VICTORY_METAL_RELEASE_FREED").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => small_mac(),
        };
        if on {
            tracing::info!(
                "VICTORY_METAL_RELEASE_FREED: wraps over memory the title freed, or freed and committed again, are \
                 released on the next residency sweep"
            );
        }
        on
    })
}

/// Whether a sampled texture's copy may leave the GPU's residency set when the
/// texture cache is over its cap (`VICTORY_METAL_TEXTURE_CACHE_MB`):
/// `VICTORY_METAL_TEXTURE_EVICT`, on below 32 GB. Off, copies are suballocated
/// from the pooled heaps and stay resident for the run, as before.
pub(crate) fn texture_evict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Off, everywhere, unless asked for: taking texture copies in and out
        // of the set does not give their memory back (a private copy stays
        // allocated), and a set of 12,146 allocations panicked the kernel
        // (`Memory object not found in fMemoryCountedSet`, IOGPUGroupMemory).
        // Copies are freed and recreated instead
        // (`super::texture`'s culling); this stays as the experiment it was.
        let on = match std::env::var("VICTORY_METAL_TEXTURE_EVICT").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => false,
        };
        if on {
            tracing::info!(
                "VICTORY_METAL_TEXTURE_EVICT: a copy of a title texture leaves the GPU's residency set while the \
                 copy cache is over its cap, and comes back when a draw names it again"
            );
        }
        on
    })
}

/// `VICTORY_METAL_WRAP_DEDUP` (on below 32 GB): a commit of memory a wrap
/// already covers keeps that wrap instead of tearing it down and making a
/// smaller one (a GPU drain and a residency round trip for nothing). Spans
/// over runs of adjacent wraps are left alone: one is the only way a range
/// crossing two buffers has a single GPU address, and replacing one nothing
/// tells us is unpinned could pull it from under a submission in flight.
pub(crate) fn dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_METAL_WRAP_DEDUP").ok().as_deref() {
        Some(value) => value.trim() != "0",
        None => small_mac(),
    })
}

/// A new backing allocation, resident from the start.
pub(crate) fn register(handle: Handle, bytes: u64) {
    register_kind(handle, bytes, false);
}

fn register_kind(handle: Handle, bytes: u64, permanent: bool) {
    if handle == 0 || bytes == 0 {
        return;
    }
    let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(old) = map.insert(
        handle,
        Backing { bytes, last_used: crate::frame::current(), resident: true, permanent, span: (0, 0), texture: false },
    ) && old.resident
        && !old.texture
    {
        RESIDENT_BYTES.fetch_sub(old.bytes, Ordering::Relaxed);
    }
    RESIDENT_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// A span of `bytes` over the title address range `[start, start + bytes)`:
/// registered as a backing of its own, whose reach is what the page tables
/// name over that range.
pub(crate) fn register_span(handle: Handle, bytes: u64, start: u64) {
    register(handle, bytes);
    let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = map.as_mut().and_then(|m| m.get_mut(&handle)) {
        b.span = (start, start.saturating_add(bytes));
    }
}

/// A sampled texture's copy: a backing of its own that only the texture
/// cache's cap may take out (`VICTORY_METAL_TEXTURE_CACHE_MB`), and only when
/// nothing is drawing it. A texture is not a span and its reach is not the
/// page tables: the cache decides, in `super::texture::evict_unused`.
pub(crate) fn register_texture(handle: Handle, bytes: u64) {
    if handle == 0 || bytes == 0 {
        return;
    }
    let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    map.insert(
        handle,
        Backing {
            bytes,
            last_used: crate::frame::current(),
            resident: true,
            permanent: false,
            span: (0, 0),
            texture: true,
        },
    );
}

/// Marks a backing as memory of ours (after `register`), never taken out.
pub(crate) fn permanent(handle: Handle) {
    let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = map.as_mut().and_then(|m| m.get_mut(&handle)) {
        b.permanent = true;
    }
}

/// Whether `handle` is memory of ours, always resident: the page tables, the
/// written-pages bitmap, an upload block. Reached through addresses nothing
/// resolves again, so the idle sweep (`crate::metal::memory::evict_idle`)
/// never unnames its wrap however idle it looks.
pub(crate) fn is_permanent(handle: Handle) -> bool {
    let map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().and_then(|m| m.get(&handle)).is_some_and(|b| b.permanent)
}

/// The allocation behind `handle` was released: forget it.
pub(crate) fn release(handle: Handle) {
    let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = map.as_mut().and_then(|m| m.remove(&handle))
        && b.resident
        && !b.texture
    {
        RESIDENT_BYTES.fetch_sub(b.bytes, Ordering::Relaxed);
    }
}

/// The GPU work now names memory in the allocation behind `handle`: it is in
/// use this frame, and goes back into the residency set if it had left it.
pub(crate) fn touch(handle: Handle) {
    if !TAKEN.load(Ordering::Relaxed) {
        return;
    }
    let mut back_in = false;
    {
        let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(b) = map.as_mut().and_then(|m| m.get_mut(&handle)) else { return };
        b.last_used = crate::frame::current();
        if !b.resident {
            b.resident = true;
            if !b.texture {
                RESIDENT_BYTES.fetch_add(b.bytes, Ordering::Relaxed);
            }
            back_in = true;
        }
    }
    if back_in {
        restore(handle);
        BACK_IN.fetch_add(1, Ordering::Relaxed);
    }
}

/// Puts a backing taken out back into the GPU residency set.
#[cfg(windows)]
fn restore(handle: Handle) {
    if let Some(m) = crate::metal::metal() {
        m.resident(handle, true);
    }
}

#[cfg(not(windows))]
fn restore(_handle: Handle) {}

/// The backings that may leave the residency set now: resident, not ours, and
/// not named by a pin.
pub(crate) fn candidates(pinned: &dyn Fn(Handle) -> bool) -> Vec<Candidate> {
    let map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_ref() else { return Vec::new() };
    map.iter()
        .filter(|&(&handle, b)| b.resident && !b.permanent && !b.texture && !pinned(handle))
        .map(|(&handle, b)| Candidate { handle, bytes: b.bytes, last_used: b.last_used, span: b.span })
        .collect()
}

/// Whether `handle` is a backing this module may take out of the residency set
/// (a span, a section, a wrap, a sampled texture's own copy).
pub(crate) fn is_managed(handle: Handle) -> bool {
    let map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|m| m.contains_key(&handle))
}

/// Cached views over multiple title wraps that already left GPU residency.
#[cfg(windows)]
pub(crate) fn nonresident_spans() -> std::collections::HashSet<Handle> {
    let map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
    map.iter()
        .flat_map(|backings| backings.iter())
        .filter_map(|(&handle, backing)| (!backing.resident && backing.span.0 != 0).then_some(handle))
        .collect()
}

/// Marks `handles` as out of the residency set; their bytes taken out.
pub(crate) fn taken(handles: &[Handle]) -> (u64, u64) {
    let mut count = 0;
    let mut bytes = 0;
    {
        let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else { return (0, 0) };
        for &handle in handles {
            let Some(b) = map.get_mut(&handle) else { continue };
            if b.resident {
                b.resident = false;
                if !b.texture {
                    RESIDENT_BYTES.fetch_sub(b.bytes, Ordering::Relaxed);
                }
                count += 1;
                bytes += b.bytes;
            }
        }
    }
    if count != 0 {
        TAKEN.store(true, Ordering::Release);
        OUT.fetch_add(count, Ordering::Relaxed);
        OUT_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
    (count, bytes)
}

/// How much is in the set, and how much the sweeps took out and put back.
pub(crate) fn counts() -> (u64, u64, u64, u64) {
    (
        RESIDENT_BYTES.load(Ordering::Relaxed),
        TAKEN.load(Ordering::Relaxed).then(|| OUT.load(Ordering::Relaxed)).unwrap_or(0),
        OUT_BYTES.load(Ordering::Relaxed),
        BACK_IN.load(Ordering::Relaxed),
    )
}

/// Which of `candidates` to take out now, in the order to take them: those
/// unused for `idle` frames, then least recently used until the device's
/// allocated bytes are under `budget` and the set holds no more than
/// `max_allocs` (`resident` is what the device has allocated now, `allocs`
/// what the set holds before any is taken out).
///
/// Never more than [`TAKES_PER_SWEEP`]: the sweeps are gentle with a set the
/// kernel accounts, and the next one carries on.
///
/// Pure, so the rules have tests: `now` is the frame the GPU has finished, and
/// a candidate's `last_used` the last frame it was named in.
pub(crate) fn choose(
    now: u64,
    settings: Settings,
    resident: u64,
    allocs: u64,
    candidates: &[Candidate],
) -> Vec<Handle> {
    choose_with(now, settings, MIN_AGE, TAKES_PER_SWEEP, resident, allocs, candidates)
}

/// [`choose`] when the set has refused an allocation the GPU needs
/// (`Residency::refused` grew): the same rules, but a backing two frames old
/// may go and one sweep may take a thousand, since the memory has to come from
/// somewhere now and everything the GPU can reach is pinned until it is done
/// with it.
pub(crate) fn choose_hard(
    now: u64,
    settings: Settings,
    resident: u64,
    allocs: u64,
    candidates: &[Candidate],
) -> Vec<Handle> {
    choose_with(now, settings, HARD_AGE, HARD_TAKES, resident, allocs, candidates)
}

fn choose_with(
    now: u64,
    settings: Settings,
    min_age: u64,
    takes: usize,
    resident: u64,
    allocs: u64,
    candidates: &[Candidate],
) -> Vec<Handle> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut left: Vec<Candidate> = Vec::new();
    let mut bytes = resident;
    let mut allocs = allocs;
    for &c in candidates {
        if settings.idle != 0 && now.saturating_sub(c.last_used) >= settings.idle {
            out.push(c.handle);
            bytes = bytes.saturating_sub(c.bytes);
            allocs = allocs.saturating_sub(1);
        } else {
            left.push(c);
        }
    }
    fn over(settings: Settings, bytes: u64, allocs: u64) -> bool {
        (settings.budget != 0 && bytes > settings.budget) || (settings.max_allocs != 0 && allocs > settings.max_allocs)
    }
    if !over(settings, bytes, allocs) {
        return out;
    }
    left.sort_by_key(|c| c.last_used);
    for c in left {
        if !over(settings, bytes, allocs) || out.len() >= takes {
            break;
        }
        if now.saturating_sub(c.last_used) < min_age {
            break;
        }
        out.push(c.handle);
        bytes = bytes.saturating_sub(c.bytes);
        allocs = allocs.saturating_sub(1);
    }
    out.truncate(takes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two tests below use the module's one table, which the rest of the
    /// crate's tests do not.
    static LOCK: Mutex<()> = Mutex::new(());

    fn c(handle: Handle, bytes: u64, last_used: u64) -> Candidate {
        Candidate { handle, bytes, last_used, span: (0, 0) }
    }

    /// The default settings a test uses when it names none: a budget on, no
    /// idleness, no allocation cap.
    fn s(budget: u64, idle: u64) -> Settings {
        Settings { budget, idle, max_allocs: 0 }
    }

    #[test]
    fn nothing_is_taken_out_with_both_switches_off() {
        let off = s(0, 0);
        let all = [c(1, 1 << 20, 0), c(2, 1 << 20, 0)];
        assert!(choose(1000, off, 2 << 20, 2, &all).is_empty());
    }

    #[test]
    fn beyond_the_budget_the_least_recently_used_go_first() {
        let ss = s(2 << 20, 0);
        let all = [c(1, 1 << 20, 40), c(2, 1 << 20, 10), c(3, 1 << 20, 20)];
        // The device has allocated 3 MiB, 2 MiB of room: the oldest one,
        // handle 2.
        assert_eq!(choose(50, ss, 3 << 20, 3, &all), vec![2]);
        // 1 MiB of room: both older ones, in the order they went unused.
        let ss = s(1 << 20, 0);
        let mut got = choose(50, ss, 3 << 20, 3, &all);
        got.sort_unstable();
        assert_eq!(got, vec![2, 3]);
        // Exactly at the budget: nothing.
        let ss = s(3 << 20, 0);
        assert!(choose(50, ss, 3 << 20, 3, &all).is_empty());
    }

    #[test]
    fn the_budget_counts_what_the_device_has_allocated_beside_the_wraps() {
        // jd-21: the set held 12,404 MiB and the device 13,490 of a 13,639 MiB
        // working set. A budget over the set alone (working_set / 2) was
        // already far over; the device's own count with a 512 MiB headroom is
        // over by 363 MiB and the oldest wraps go.
        let working_set = 13_639_u64 << 20;
        let ss = Settings { budget: working_set - HEADROOM, idle: SMALL_MAC_IDLE, max_allocs: 0 };
        assert_eq!(ss.budget >> 20, 13_127);
        let allocated = 13_490_u64 << 20;
        let all = [c(1, 512 << 20, 10), c(2, 512 << 20, 20)];
        // 363 MiB over: the oldest wrap (512 MiB) goes, and now there is room
        // to spare.
        assert_eq!(choose(100, ss, allocated, 20_000, &all), vec![1]);
        let most = |resident: u64| choose(100, ss, resident, 20_000, &[c(1, 512 << 20, 10), c(2, 64 << 20, 20)]);
        assert_eq!(most(ss.budget), Vec::<Handle>::new(), "at the budget nothing goes");
        assert_eq!(most(ss.budget + (64 << 20)), vec![1], "over it, the least recently used");
        // The wraps alone in the set do not answer for the device: under the
        // device's budget, nothing of the title's memory leaves.
        assert!(choose(100, ss, 12_404 << 20, 20_000, &[c(1, 512 << 20, 10)]).is_empty());
    }

    #[test]
    fn a_backing_used_this_frame_is_never_taken_out_for_the_budget() {
        let ss = s(1, 0);
        let all = [c(1, 1 << 20, 99), c(2, 1 << 20, 100)];
        // Both are younger than MIN_AGE, so the budget cannot be met and
        // nothing goes: taking out what a frame is using would put it back
        // at once.
        assert!(choose(100, ss, 2 << 20, 2, &all).is_empty());
        let all = [c(1, 1 << 20, 50)];
        assert_eq!(choose(100, ss, 1 << 20, 1, &all), vec![1], "older than the minimum goes");
    }

    #[test]
    fn idleness_lets_a_backing_go_under_the_budget() {
        let ss = s(8 << 20, 600);
        let all = [c(1, 1 << 20, 100), c(2, 1 << 20, 700), c(3, 1 << 20, 500)];
        // At frame 1000: 1 has gone 900 frames unused, 2 has gone 300 and 3
        // has gone 500.
        assert_eq!(choose(1000, ss, 3 << 20, 3, &all), vec![1]);
        // At frame 1200, 3 has gone 700 too.
        assert_eq!(choose(1200, ss, 3 << 20, 3, &all), vec![1, 3]);
    }

    #[test]
    fn a_set_over_its_allocation_cap_lets_go_of_the_least_recently_used() {
        let ss = Settings { budget: 1 << 40, idle: 0, max_allocs: 2 };
        let all = [c(1, 64 << 10, 10), c(2, 64 << 10, 20), c(3, 64 << 10, 30), c(4, 64 << 10, 99)];
        // Four allocations in a set of two: the two oldest go, the one a frame
        // is using stays.
        let mut got = choose(100, ss, 4 << 16, 4, &all);
        got.sort_unstable();
        assert_eq!(got, vec![1, 2]);
        // At the cap already: nothing.
        assert!(choose(100, ss, 2 << 16, 2, &all).is_empty());
        // Many allocations and no candidate old enough: nothing goes, and the
        // sweep says so on its line rather than thrashing.
        let young = [c(1, 64 << 10, 99), c(2, 64 << 10, 99)];
        assert!(choose(100, ss, 2 << 16, 9000, &young).is_empty());
    }

    #[test]
    fn a_hard_sweep_takes_what_a_refused_addition_needs() {
        let ss = s(1 << 20, 0);
        let all = [c(1, 1 << 20, 98), c(2, 1 << 20, 99)];
        // 2 MiB against 1 MiB of room, both named a frame or two ago: the
        // gentle sweep takes nothing, the hard one the oldest.
        assert!(choose(100, ss, 2 << 20, 2, &all).is_empty());
        assert_eq!(choose_hard(100, ss, 2 << 20, 2, &all), vec![1], "the oldest of what is two frames old");
        // What the frame running now names is not the hard sweep's either.
        assert!(choose_hard(100, ss, 2 << 20, 2, &[c(1, 1 << 20, 99)]).is_empty());
        // And a hard sweep takes more than a gentle one in a set far over.
        let all: Vec<Candidate> = (0..2000).map(|k| c(k as u64 + 1, 1 << 20, 0)).collect();
        assert_eq!(choose_hard(1000, ss, 2000 << 20, 2000, &all).len(), HARD_TAKES);
    }

    #[test]
    fn one_sweep_takes_out_at_most_its_share() {
        let ss = s(1, 0);
        let all: Vec<Candidate> = (0..1000).map(|k| c(k as u64 + 1, 1 << 20, 0)).collect();
        let got = choose(1000, ss, 1000 << 20, 1000, &all);
        assert_eq!(got.len(), TAKES_PER_SWEEP, "a set is changed gently");
    }

    #[test]
    fn a_pinned_or_our_own_backing_is_never_a_candidate() {
        let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        register(0xaaa1, 1 << 20);
        register(0xaaa2, 1 << 20);
        permanent(0xaaa2);
        // The table is the process's: other tests register backings in it too,
        // so only this test's two are looked at.
        let mine = |c: &Candidate| c.handle == 0xaaa1 || c.handle == 0xaaa2;
        // 0xaaa1 is named by a recorded segment or a submission in flight.
        let got: Vec<Handle> = candidates(&|h| h == 0xaaa1).into_iter().filter(mine).map(|c| c.handle).collect();
        assert!(got.is_empty(), "one is in flight, the other is ours");
        let got: Vec<Handle> = candidates(&|_| false).into_iter().filter(mine).map(|c| c.handle).collect();
        assert_eq!(got, vec![0xaaa1], "the title's memory, when nothing names it");
        release(0xaaa1);
        release(0xaaa2);
        let got: Vec<Handle> = candidates(&|_| false).into_iter().filter(mine).map(|c| c.handle).collect();
        assert!(got.is_empty(), "a released allocation is forgotten");
    }

    #[test]
    fn a_backing_taken_out_is_in_use_again_on_the_next_touch() {
        let _held = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        register(0xbbb1, 4 << 20);
        let before = counts().0;
        let (count, bytes) = taken(&[0xbbb1]);
        assert_eq!((count, bytes), (1, 4 << 20));
        assert_eq!(counts().0, before - (4 << 20));
        // A touch puts it back (the residency set itself is the backend's).
        touch(0xbbb1);
        assert_eq!(counts().0, before);
        let (_, out, out_bytes, back) = counts();
        assert!(out >= 1 && out_bytes >= 4 << 20 && back >= 1);
        release(0xbbb1);
    }

    #[test]
    fn the_defaults_are_a_budget_only_below_32_gb() {
        // The rule `announce` applies, without the environment.
        let small = |physical: u64| physical != 0 && physical < SMALL_MAC;
        assert!(small(16 << 30));
        assert!(small(24 << 30));
        assert!(!small(32 << 30));
        assert!(!small(64 << 30));
        assert!(!small(0), "unknown memory keeps every allocation resident, as before");
        // The working set less the headroom left to the rest of the device,
        // which on this Mac is 13.3 GiB.
        let working_set = 13_320_007_324_u64;
        assert_eq!((working_set.saturating_sub(HEADROOM)) >> 20, 12_190);
        assert_eq!(HEADROOM, 512 << 20);
    }
}
