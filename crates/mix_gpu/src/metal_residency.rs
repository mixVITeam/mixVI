//! mac: what of the title's memory the GPU keeps in reach
//! (`MIX_METAL_WRAP_BUDGET_MB`, `MIX_METAL_WRAP_IDLE_FRAMES`).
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
//! memory through three paths:
//!
//! - a command buffer names a wrap's address: recorded or resolved through
//!   [`crate::metal::memory::translate`], which pins the wrap
//!   (`crate::metal::memory::Pins`) until that submission has completed on the
//!   GPU;
//! - a shader computes an address: it finds the memory through the page table
//!   (`crate::metal::pages`), which names a page only while a title buffer
//!   covering it is used (`name_buffer`, `name_holding`);
//! - a shader reads a GPU address already stored in a live view-heap slot.
//!   This path does not call `translate` or `reachable`, so a sweep needs to
//!   leave its backing resident when `MIX_METAL_KEEP_NAMED_RESIDENT=1`.
//!
//! A sweep can consider a backing once none of these paths names it. Anything
//! that translates an address in it or names a page of it puts it back first
//! ([`touch`], `crate::metal::memory::reachable`).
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
//! there. `MIX_METAL_UNNAME=0` turns the idleness unname off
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

use std::collections::{HashMap, HashSet};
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
/// Incremented whenever [`taken`] moves any allocation out of the set, so
/// per-thread [`touch`] caches know they must re-check `BACKINGS`.
static TAKEN_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Bytes of the managed backings that are in the residency set.
static RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocations taken out and put back so far, and the bytes taken out.
static OUT: AtomicU64 = AtomicU64::new(0);
static OUT_BYTES: AtomicU64 = AtomicU64::new(0);
static BACK_IN: AtomicU64 = AtomicU64::new(0);
/// Allocations [`without_slot_named`] kept resident because a live view heap's
/// slot names them.
static SLOT_KEPT: AtomicU64 = AtomicU64::new(0);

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

/// Allocations the residency set may hold on a small Mac: enough headroom for
/// larp's per-chunk stream pager (4,300–6,300 live buffers in Jason's House)
/// while staying safely below the bridge's 8,192 hard cap and far below the
/// 12,146-allocation kernel accounting bug.
const MAX_ALLOCS: u64 = 7168;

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

/// The share of the machine's memory the cached span buffers may take: one
/// thirty-second of what the bridge reports at start-up, 768 MiB of a 24 GB
/// Mac and 2 GiB of a 64 GB one ([`span_budget`]).
///
/// A span is a Metal buffer made for one cached view whose range crosses two
/// of the title's wrapped buffers (`super::memory::span`), and the set of them
/// only grows while the world streams: `c8-a` held 174 MiB in its first
/// second, 1,490 MiB at its widest in the middle of an explore script, and
/// 1,785 MiB at the end (460 MiB of it root views, which the same figure
/// counts), while its device budget read 8,704 MiB unspent. Nothing bounded
/// the set but a retirement [`pressure`] gates, and this Mac never reaches a
/// budget of three quarters of the driver's working set. A thirty-second of
/// the machine does not depend on that number: the span set is a copy of
/// ranges the title already owns, so what it may hold should be a share of the
/// machine rather than a share of a budget the heaps and the copies never let
/// the wraps reach.
pub(crate) const SPAN_SHARE: u64 = 32;

/// The share of the span budget a sweep may leave unused before it acts at all:
/// an eighth of it ([`spans_over`]).
pub(crate) const SPAN_SLACK: u64 = 8;

/// The device's room the budget leaves to everything the GPU backend does not
/// manage: the title's own GPU work in flight, the driver's allocations, the
/// window's drawables and the rest of the game. Between the set's bytes and the
/// working set there has to be somewhere for the driver to put a command
/// buffer's scratch and for the next texture copy to land, or the driver fails
/// command buffers with `kIOGPUCommandBufferCallbackErrorOutOfMemory` while
/// the title goes to swap.
pub(crate) const HEADROOM: u64 = 512 << 20;

/// The Mac's memory at or below which the budget keeps room for what is not
/// the GPU's: a 16 GB Mac's working set is about 11.8 GiB, which leaves 4.2 GiB
/// of the machine for macOS, Wine and Rosetta, so the working set less
/// [`HEADROOM`] holds the GPU above the point where macOS swaps (about 10 GiB
/// allocated) before a sweep starts to trim.
const TIGHT_MAC: u64 = 16 << 30;
/// What a Mac at or below [`TIGHT_MAC`] keeps for the system, Wine and Rosetta:
/// 6.5 GiB, so the device is held to 9.5 GiB and `device_mib` stays under the
/// swap cliff (issue #94).
const TIGHT_MAC_OS_RESERVE: u64 = 6_656 << 20;

/// The device's budget where `MIX_METAL_WRAP_BUDGET_MB` says nothing: the
/// working set less [`HEADROOM`], and at most the physical memory less
/// [`TIGHT_MAC_OS_RESERVE`] on a Mac at or below [`TIGHT_MAC`]. Pure, so the
/// sizes have tests; a Mac above that class, this one included, keeps the
/// working set less the headroom.
fn default_budget(physical: u64, working_set: u64) -> u64 {
    let working_set_budget = working_set.saturating_sub(HEADROOM);
    if physical != 0 && physical <= TIGHT_MAC {
        working_set_budget.min(physical.saturating_sub(TIGHT_MAC_OS_RESERVE))
    } else {
        working_set_budget
    }
}

/// The budget's margin at which a sweep must run its maintenance: the device
/// is then a quarter of a GiB from the budget, which covers the 2 s a sweep can
/// wait (`crate::metal::memory::SWEEP_MS`) several times over. Three quarters
/// of a GiB had the maintenance — 60-70 ms a sweep, holding `WRAPS.write()`
/// over every wrap — running while the device was still 700 MiB of the title's
/// commits away from the budget.
pub(crate) const PRESSURE_HEADROOM: u64 = 256 << 20;

/// The allocation cap's margin at which a sweep must run its maintenance: a
/// frame adds a few hundred allocations, so the set stays that far ahead of
/// the cap rather than at it.
pub(crate) const PRESSURE_ALLOCS: u64 = 256;

static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
/// Whether the Mac is a small one: what the switches left unset default to.
static SMALL: OnceLock<bool> = OnceLock::new();
/// The device's working set in bytes, as the bridge reported it at start-up.
static WORKING_SET: AtomicU64 = AtomicU64::new(0);
/// The machine's physical memory in bytes, as the bridge reported it at
/// start-up (0: unknown). What [`span_budget`] is a share of: a budget in MiB
/// would be a number from the Mac it was measured on.
static PHYSICAL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn settings() -> Option<Settings> {
    SETTINGS.get().copied().flatten()
}

/// Whether the device is near enough its room that a sweep must run its
/// maintenance: an add the set refused, the budget within
/// [`PRESSURE_HEADROOM`], or the set within [`PRESSURE_ALLOCS`] of its cap. A
/// setting of 0 is no cap and never fires.
///
/// The maintenance costs 60-70 ms a frame while it runs (it holds `WRAPS.write()`
/// over every wrap), so it waits for one of these. What that leaves unreached
/// is the span retirement, which [`trim_spans_always`] takes out of the gate.
pub(crate) fn pressure(settings: Settings, refused: u64, allocated: u64, members: u64) -> bool {
    refused != 0
        || (settings.budget != 0 && allocated.saturating_add(PRESSURE_HEADROOM) >= settings.budget)
        || (settings.max_allocs != 0 && members.saturating_add(PRESSURE_ALLOCS) >= settings.max_allocs)
}

/// The device's working set in bytes, as the bridge reported it (0: unknown).
pub(crate) fn working_set() -> u64 {
    WORKING_SET.load(Ordering::Relaxed)
}

/// The machine's physical memory in bytes, as the bridge reported it (0:
/// unknown). What [`span_budget`] is a share of.
pub(crate) fn physical() -> u64 {
    PHYSICAL.load(Ordering::Relaxed)
}

/// The bytes of span buffers the port may hold (`MIX_METAL_SPAN_BUDGET_MB`,
/// unset: [`SPAN_SHARE`] of the machine's physical memory, `0`: no budget).
pub(crate) fn span_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let asked = std::env::var("MIX_METAL_SPAN_BUDGET_MB")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok());
        let budget = span_budget_of(physical(), asked);
        match (budget, asked) {
            (0, _) => tracing::info!(
                "metal span budget: the cached span buffers are kept for the run (MIX_METAL_SPAN_BUDGET_MB=0, or \
                 the machine's memory unknown)"
            ),
            (_, Some(_)) => tracing::info!(
                budget_mib = budget >> 20,
                "metal span budget: the cached span buffers are held to MIX_METAL_SPAN_BUDGET_MB"
            ),
            (_, None) => tracing::info!(
                physical_mib = physical() >> 20,
                share = SPAN_SHARE,
                budget_mib = budget >> 20,
                "metal span budget: the cached span buffers are held to a share of the machine's memory"
            ),
        }
        budget
    })
}

/// [`span_budget`]'s rule, pure so the sizes have tests: `asked` is what the
/// switch said in MiB (None: unset), and the budget is that, else a
/// [`SPAN_SHARE`] of `physical`. An unknown machine (0) is no budget, so
/// nothing moves where the bridge reported nothing.
pub(crate) fn span_budget_of(physical: u64, asked: Option<u64>) -> u64 {
    match asked {
        Some(mib) => mib << 20,
        None => physical / SPAN_SHARE,
    }
}

/// What a span set of `bytes` has to give back to be under `budget`: nothing
/// while it is within [`SPAN_SLACK`] of the share, else the whole excess.
///
/// The margin is there so the boundary does not churn: a set a MiB over would
/// have one span taken out a sweep, every sweep, as the draws keep putting back
/// the one that went; an eighth of the share (96 MiB at 24 GB) is a span or two
/// either side of a whole sweep's take.
pub(crate) fn spans_over(bytes: u64, budget: u64) -> u64 {
    if budget == 0 {
        return 0;
    }
    let over = bytes.saturating_sub(budget);
    if over < budget / SPAN_SLACK { 0 } else { over }
}

/// The span backings to take out of the residency set now, coldest first, to
/// give back `over` bytes: spans only (a wrap, a section or a texture copy is
/// not this budget's to spend), each unused `idle` frames, none pinned. Exclude
/// spans reached through live view-heap slots when `in_slot` protects them.
/// A draw can use the address already in the slot without resolving the span
/// again. Return the number of candidates skipped because a slot names them.
///
/// Pure, so the rule has tests without a device.
pub(crate) fn spans_to_take(
    now: u64,
    idle: u64,
    over: u64,
    candidates: &[Candidate],
    in_slot: impl Fn(Handle) -> bool,
) -> (Vec<Handle>, u64) {
    if over == 0 || idle == 0 {
        return (Vec::new(), 0);
    }
    let mut spans: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.span.0 != 0 && c.span.1 > c.span.0 && now.saturating_sub(c.last_used) >= idle)
        .collect();
    spans.sort_unstable_by_key(|c| (c.last_used, c.handle));
    let mut out = Vec::new();
    let mut given = 0u64;
    let mut kept = 0u64;
    for c in spans {
        if given >= over || out.len() >= TAKES_PER_SWEEP {
            break;
        }
        if in_slot(c.handle) {
            kept += 1;
            continue;
        }
        out.push(c.handle);
        given = given.saturating_add(c.bytes);
    }
    (out, kept)
}

/// Whether this is a small Mac (under 32 GB of memory): what the switches
/// left unset default to. Unknown counts as large, so nothing moves.
pub(crate) fn small_mac() -> bool {
    SMALL.get().copied().unwrap_or(false)
}

/// The frames a cached span buffer or a typed buffer view has to go unused
/// before the cold reap lets it go where the budget's own idle rule says
/// nothing: the age macbox-gdk `f40cdf1`'s phase 10 and phase 20 used. A span
/// is another Metal buffer over pages a wrap already carries, and a typed view
/// is made again by the next slot that names it, so a minute of frames is a
/// cache hit given up, not a picture.
pub(crate) const COLD_IDLE: u64 = 60;

/// [`reap_cold`]'s rule, pure so it has a test: on unless the run says `0`.
pub(crate) fn cold_reap_of(value: Option<&std::ffi::OsStr>) -> bool {
    crate::switch::value_is_on_by_default(value)
}

/// Whether the cold reap runs (`MIX_METAL_REAP_COLD`, on unless the run
/// sets it to `0`, read once). It is the pass macbox-gdk `f40cdf1` restored:
/// phase 10 retired the cold span buffers, phase 20 the cold typed buffer
/// views, and without them the buffer heaps leaked `+720 MB` under memory
/// pressure. `MIX_METAL_REAP_COLD=0` is the A/B arm: nothing frees a cold
/// span buffer or a cold typed buffer view until the device is over its
/// budget, which on a Mac with room to spare is never.
pub(crate) fn reap_cold() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cold_reap_of(std::env::var_os("MIX_METAL_REAP_COLD").as_deref());
        if !on {
            tracing::info!(
                "MIX_METAL_REAP_COLD=0: a cold span buffer and a cold typed buffer view stay until the device is over its budget"
            );
        }
        on
    })
}

/// The age the idle retirement insists on: the budget's own rule
/// ([`Settings::idle`], [`MIN_AGE`] at the least), and while the cold reap is
/// on, [`COLD_IDLE`] — a Mac with room to spare has no budget setting at all,
/// and the cold reap is the only thing that ages a span there.
pub(crate) fn cold_age(settings: Option<Settings>) -> u64 {
    let budget_idle = settings.map_or(0, |s| s.idle.max(MIN_AGE));
    if reap_cold() { budget_idle.max(COLD_IDLE) } else { budget_idle }
}

/// One cached span, as `super::memory::trim_idle_spans` sees it: what it is,
/// when it was last reached, and what still names it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpanRow {
    pub(crate) key: (usize, usize),
    /// The frame it was last reached in.
    pub(crate) last: u64,
    pub(crate) owned: bool,
    pub(crate) root_only: bool,
    /// It has a pair of its own in the address tables (`Wrap::id`).
    pub(crate) in_set: bool,
    /// Out of the GPU's residency set ([`nonresident_spans`]): a span the
    /// budget took out, free to go.
    pub(crate) out_of_set: bool,
    pub(crate) handle: Handle,
}

/// The spans of `rows` the idle retirement may take at `frame`, coldest first, each
/// with whether it is a root view's own pair and whether it is still in the
/// GPU's residency set: an owned span, idle `idle` frames or more, a handle no
/// submission in flight names (`pinned`), and one of the kinds
/// `trim_nonresident`, `trim_roots` and `allow_resident` let go.
///
/// Pure, so the rule has tests without a device. That a live descriptor-heap
/// slot names the span's wrap is the other half of the fence, and it is
/// checked on each candidate as it goes (`descriptor::metal::wrap_in_use`),
/// as it has been since the retirement arrived.
pub(crate) fn retirable_spans(
    rows: &[SpanRow],
    frame: u64,
    idle: u64,
    pinned: &std::collections::HashSet<Handle>,
    trim_nonresident: bool,
    trim_roots: bool,
    allow_resident: bool,
) -> Vec<(SpanRow, bool, bool)> {
    let mut out: Vec<(SpanRow, bool, bool)> = rows
        .iter()
        .filter_map(|row| {
            // A span out of the residency set is free to go; one still in it
            // is another buffer over pages its own wraps name, so releasing it
            // takes nothing out of a page table (`MIX_METAL_TRIM_RESIDENT_SPANS`).
            let root = trim_roots && row.in_set && row.root_only;
            let resident = !row.out_of_set && allow_resident;
            (row.owned
                && (root || (trim_nonresident && (row.out_of_set || resident)))
                && !pinned.contains(&row.handle)
                && frame.saturating_sub(row.last) >= idle)
                .then_some((*row, root, resident))
        })
        .collect();
    out.sort_unstable_by_key(|(row, _, _)| (row.last, row.key));
    out
}

/// Whether a typed buffer view may go, its wrap having been idle `idle` frames:
/// no live descriptor-heap slot names the view (`named`), so the GPU reads no
/// `resource_id` of it, and it has gone `idle` frames unused, so the next slot
/// that names its range makes it again.
///
/// Pure, so the rule has a test without a device.
pub(crate) fn cold_typed_view_goes(frame: u64, last: u64, idle: u64, named: bool) -> bool {
    idle != 0 && !named && frame.saturating_sub(last) >= idle
}

/// Reads and reports the two switches. Called once the device is up, with
/// its memory (`physical` bytes, `working_set` bytes of GPU memory).
pub(crate) fn announce(physical: u64, working_set: u64) {
    let small = *SMALL.get_or_init(|| physical != 0 && physical < SMALL_MAC);
    WORKING_SET.store(working_set, Ordering::Relaxed);
    PHYSICAL.store(physical, Ordering::Relaxed);
    let settings = SETTINGS.get_or_init(|| {
        let budget = match std::env::var("MIX_METAL_WRAP_BUDGET_MB").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().map_or(0, |mb| mb << 20),
            // The device's working set less a headroom for everything that is
            // not ours to take: the budget is answered on the device's own
            // count of what it has allocated (`Residency::allocated`), so the
            // heaps, the texture copies and what is outside the set all count
            // against it and the wraps yield to them. A Mac with 16 GB keeps
            // room for the system besides (`default_budget`).
            None => {
                if small {
                    default_budget(physical, working_set)
                } else {
                    0
                }
            }
        };
        let idle = match std::env::var("MIX_METAL_WRAP_IDLE_FRAMES").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().unwrap_or(0),
            None => {
                if small {
                    SMALL_MAC_IDLE
                } else {
                    0
                }
            }
        };
        let max_allocs = match std::env::var("MIX_METAL_RESIDENCY_MAX_ALLOCS").ok().as_deref() {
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
    let tight_mac = physical != 0 && physical <= TIGHT_MAC;
    match *settings {
        Some(Settings { budget, idle, max_allocs }) => tracing::info!(
            small,
            physical_mib,
            working_set_mib = working_set >> 20,
            budget_mib = budget >> 20,
            headroom_mib = HEADROOM >> 20,
            tight_mac,
            os_reserve_mib = tight_mac.then_some(TIGHT_MAC_OS_RESERVE >> 20),
            idle_frames = idle,
            max_allocs,
            "metal residency: the device's allocated bytes are held to the working set less a headroom, and wraps and \
             physical sections leave the residency set when the GPU cannot reach them (MIX_METAL_WRAP_BUDGET_MB, \
             MIX_METAL_WRAP_IDLE_FRAMES)"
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
/// sweep (`MIX_METAL_RELEASE_FREED`, on below 32 GB).
pub(crate) fn release_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("MIX_METAL_RELEASE_FREED").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => small_mac(),
        };
        if on {
            tracing::info!(
                "MIX_METAL_RELEASE_FREED: wraps over memory the title freed, or freed and committed again, are \
                 released on the next residency sweep"
            );
        }
        on
    })
}

/// Whether a sampled texture's copy may leave the GPU's residency set when the
/// texture cache is over its cap (`MIX_METAL_TEXTURE_CACHE_MB`):
/// `MIX_METAL_TEXTURE_EVICT`, on below 32 GB. Off, copies are suballocated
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
        let on = match std::env::var("MIX_METAL_TEXTURE_EVICT").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => false,
        };
        if on {
            tracing::info!(
                "MIX_METAL_TEXTURE_EVICT: a copy of a title texture leaves the GPU's residency set while the \
                 copy cache is over its cap, and comes back when a draw names it again"
            );
        }
        on
    })
}

/// Whether idle span buffers are retired even when the device is under no
/// pressure (`MIX_METAL_TRIM_SPANS_ALWAYS`, off by default).
///
/// A cached view that crosses two buffers is its own Metal buffer
/// (`super::memory::span`), and [`pressure`] is the only thing that lets a
/// sweep retire one. On a Mac whose working set the title's commits never
/// reach, the sweep runs nothing but its page ageing and the span set is kept
/// for the run: one 9 minute run ended on 1,199 spans at 1,785 MiB (460 MiB of
/// it root views) with the device at 8,969 MiB of a 17,674 MiB budget, and
/// every byte of it is an allocation the device counts.
pub(crate) fn trim_spans_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_METAL_TRIM_SPANS_ALWAYS").ok().as_deref() {
        Some(value) => value.trim() != "0",
        None => false,
    })
}

/// Whether a span buffer still in the GPU's residency set may be retired
/// (`MIX_METAL_TRIM_RESIDENT_SPANS`, off by default).
///
/// Without it a span that is not a root view has to have left the set first
/// ([`nonresident_spans`]), and only the pressure branch's [`choose`] takes
/// one out, so a span the sweep could retire is one the sweep must first have
/// had a reason to take out. Retiring a resident span releases one handle,
/// which takes it out of the set itself.
pub(crate) fn trim_resident_spans() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_METAL_TRIM_RESIDENT_SPANS").ok().as_deref() {
        Some(value) => value.trim() != "0",
        None => false,
    })
}

/// `MIX_METAL_WRAP_DEDUP` (on below 32 GB): a commit of memory a wrap
/// already covers keeps that wrap instead of tearing it down and making a
/// smaller one (a GPU drain and a residency round trip for nothing). Spans
/// over runs of adjacent wraps are left alone: one is the only way a range
/// crossing two buffers has a single GPU address, and replacing one nothing
/// tells us is unpinned could pull it from under a submission in flight.
pub(crate) fn dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_METAL_WRAP_DEDUP").ok().as_deref() {
        Some(value) => value.trim() != "0",
        None => small_mac(),
    })
}

/// Whether a backing a live view heap's slot names stays in the residency set
/// (`MIX_METAL_KEEP_NAMED_RESIDENT`, off by default).
///
/// A sweep may take out only a backing nothing can reach. Two of the three
/// ways to be reached are put back by whatever names the backing again
/// ([`touch`] from `crate::metal::memory::translate` and
/// `crate::metal::memory::reachable`): one a submission in flight pins
/// (`crate::metal::memory::Pins`), and one whose pages a page table names, so
/// taking one out costs a round trip and nothing else.
///
/// A slot of a live view heap is the third way, and no draw re-resolves it:
/// the heap's twin holds the range's GPU address from the record that made it
/// (`crate::descriptor::metal`), and every draw that names that slot reads it
/// straight. Taking the backing out from under a live slot leaves those draws
/// reading memory the GPU cannot reach — the hair's strand buffers in run
/// n27's walk, silently, for the life of the slot
/// (`crate::descriptor::metal::wrap_in_use` is the same question, asked before
/// a span is freed). On, such a backing is never taken out and its pages are
/// never unnamed; every slot the title stops naming frees its wrap, so this is
/// a cap on what is resident, not a leak.
pub(crate) fn keep_named_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("MIX_METAL_KEEP_NAMED_RESIDENT").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => false,
        };
        if on {
            tracing::info!(
                "MIX_METAL_KEEP_NAMED_RESIDENT: an allocation a live view heap's slot names never leaves the \
                 GPU's residency set, nor do its pages leave the page tables"
            );
        }
        on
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
/// cache's cap may take out (`MIX_METAL_TEXTURE_CACHE_MB`), and only when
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
struct TouchCache {
    frame: u64,
    epoch: u64,
    next: usize,
    handles: [Handle; 32],
}

impl TouchCache {
    const fn new() -> Self {
        Self { frame: u64::MAX, epoch: u64::MAX, next: 0, handles: [0; 32] }
    }
}

thread_local! {
    static TOUCH_CACHE: std::cell::RefCell<TouchCache> = const { std::cell::RefCell::new(TouchCache::new()) };
}

pub(crate) fn touch(handle: Handle) {
    if !TAKEN.load(Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    let epoch = TAKEN_EPOCH.load(Ordering::Acquire);
    let hit = TOUCH_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.frame != frame || c.epoch != epoch {
            c.frame = frame;
            c.epoch = epoch;
            c.next = 0;
            c.handles = [0; 32];
            return false;
        }
        handle != 0 && c.handles.contains(&handle)
    });
    if hit {
        return;
    }
    let mut back_in = false;
    {
        let mut map = BACKINGS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(b) = map.as_mut().and_then(|m| m.get_mut(&handle)) else { return };
        b.last_used = frame;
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
    if handle != 0 {
        TOUCH_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.frame == frame && c.epoch == epoch {
                let idx = c.next;
                c.handles[idx] = handle;
                c.next = (idx + 1) & 31;
            }
        });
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

/// `candidates` less the backings a live view heap's slot names, while `keep`
/// says so ([`keep_named_resident`]): what a sweep may take out now, and how
/// many it kept.
///
/// Pure, so the rule has a test: `in_slot` is the one answer
/// `crate::descriptor::metal::wrap_in_use` gives for every wrap, taken once a
/// sweep rather than once a backing.
pub(crate) fn without_slot_named(
    candidates: Vec<Candidate>,
    in_slot: &HashSet<Handle>,
    keep: bool,
) -> (Vec<Candidate>, u64) {
    if !keep || in_slot.is_empty() {
        return (candidates, 0);
    }
    let before = candidates.len();
    let kept: Vec<Candidate> = candidates.into_iter().filter(|c| !in_slot.contains(&c.handle)).collect();
    let how_many = (before - kept.len()) as u64;
    (kept, how_many)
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
        TAKEN_EPOCH.fetch_add(1, Ordering::Release);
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
        if TAKEN.load(Ordering::Relaxed) { OUT.load(Ordering::Relaxed) } else { 0 },
        OUT_BYTES.load(Ordering::Relaxed),
        BACK_IN.load(Ordering::Relaxed),
    )
}

/// How many backings [`without_slot_named`] kept resident because a live view
/// heap's slot names them, since the run began.
pub(crate) fn slot_kept() -> u64 {
    SLOT_KEPT.load(Ordering::Relaxed)
}

/// [`without_slot_named`] kept `how_many` backings resident this sweep.
pub(crate) fn note_slot_kept(how_many: u64) {
    if how_many != 0 {
        SLOT_KEPT.fetch_add(how_many, Ordering::Relaxed);
    }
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

    /// The three ways a backing the GPU can still reach is kept: a pin, a page
    /// a page table names, and a slot of a live view heap. The first two are
    /// the caller's filter (`super::memory::sweep`); this is the third, and
    /// without it a wrap the title keeps bound is evicted and its draws read
    /// memory the GPU cannot reach, since a slot is never resolved again
    /// (`crate::descriptor::metal`). Run n27's walk lost the hair this way.
    #[test]
    fn a_backing_a_live_view_heap_slot_names_is_kept_when_asked() {
        let all = vec![c(1, 1 << 20, 0), c(2, 1 << 20, 0), c(3, 1 << 20, 0)];
        let in_slot: HashSet<Handle> = [2].into_iter().collect();
        // Off (the default): the sweep may take it out like any other.
        let (kept, how_many) = without_slot_named(all.clone(), &in_slot, false);
        assert_eq!(kept.len(), 3);
        assert_eq!(how_many, 0);
        // On: only the ones no slot names are left for the sweep's own rules.
        let (kept, how_many) = without_slot_named(all, &in_slot, true);
        assert_eq!(kept.iter().map(|c| c.handle).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(how_many, 1, "the counter says what the rule kept");
        // Nothing in use, or nothing asked: the list is the list.
        assert_eq!(without_slot_named(vec![c(1, 8, 0)], &HashSet::new(), true), (vec![c(1, 8, 0)], 0));
    }

    /// A span of `at` with the facts `super::memory::trim_idle_spans` reads off
    /// it: owned, still in the GPU's residency set, one of the title's own
    /// ranges.
    fn span(at: usize, last: u64, handle: Handle) -> SpanRow {
        SpanRow { key: (at, 0x1_0000), last, owned: true, root_only: false, in_set: true, out_of_set: false, handle }
    }

    /// The retirement reaches a cold span buffer and not one the GPU is not
    /// done with. Before this, `out_of_set` and `resident` both asked for a
    /// span with no pair in the address tables, and almost every span has one
    /// (`pages::add_pair` at the wrap of its range), so the pass retired root
    /// views and nothing else: the class macbox-gdk `f40cdf1`'s phase 10 kept
    /// freed was untouched.
    #[test]
    fn a_cold_span_is_retired_and_one_a_frame_or_a_pin_names_is_not() {
        let cold = span(0x1000, 0, 1);
        let young = span(0x2000, 180, 2);
        // A submission in flight names this handle (`PIN_STATE`): its addresses
        // are read by work the GPU has not run yet.
        let in_flight = span(0x3000, 0, 3);
        let mut root = span(0x5000, 0, 6);
        root.root_only = true;
        // A virtual span over wraps of ours: not the cache's to release.
        let mut virtual_span = span(0x6000, 0, 7);
        virtual_span.owned = false;
        // A span the budget took out of the residency set: free to go.
        let mut out_of_set = span(0x7000, 0, 8);
        out_of_set.in_set = false;
        out_of_set.out_of_set = true;
        let rows = [cold, young, in_flight, root, virtual_span, out_of_set];
        let pinned: std::collections::HashSet<Handle> = [3].into_iter().collect();
        // Every kind of the idle retirement, the nonresident spans and the
        // resident ones alike.
        let idle = 60;
        let go = retirable_spans(&rows, 200, idle, &pinned, true, true, true);
        assert_eq!(
            go.iter().map(|(row, root, resident)| (row.key.0, *root, *resident)).collect::<Vec<_>>(),
            vec![(0x1000, false, true), (0x5000, true, true), (0x7000, false, false)],
            "the cold span, the cold root span and the one out of the set go; the young one, the one a frame names and the virtual one stay"
        );
        // None of the three kinds asked for: nothing retirable at all, however
        // cold the span is.
        assert!(retirable_spans(&rows, 200, idle, &pinned, false, false, false).is_empty());
    }

    /// The threshold is the threshold: a span a frame short of `idle` stays,
    /// and the ones that go come coldest first, as the sweep's cap takes them.
    #[test]
    fn a_span_a_frame_short_of_the_threshold_stays() {
        let rows = [span(0x1000, 141, 1), span(0x2000, 100, 2), span(0x3000, 0, 3)];
        let none = std::collections::HashSet::new();
        assert_eq!(
            retirable_spans(&rows, 200, 60, &none, true, true, true).iter().map(|(row, ..)| row.key.0).collect::<Vec<_>>(),
            vec![0x3000, 0x2000],
            "the two that are 60 frames cold or older, coldest first; the one 59 frames of use stays"
        );
    }

    /// `MIX_METAL_REAP_COLD`: on when the run says nothing, off only for
    /// `0`. A run compares by switching it off, and a run that says nothing
    /// about it keeps the pass.
    #[test]
    fn the_cold_reap_is_on_unless_the_run_sets_it_to_zero() {
        assert!(cold_reap_of(None), "unset: on");
        assert!(!cold_reap_of(Some(std::ffi::OsStr::new("0"))), "=0: the A/B arm");
        for value in ["1", "", "true", "yes"] {
            assert!(cold_reap_of(Some(std::ffi::OsStr::new(value))), "{value:?}");
        }
    }

    /// The age the cold reap insists on never falls back to the budget's own
    /// zero: a Mac with room to spare has no settings at all, and the cold reap
    /// is the only thing there that ages a span.
    #[test]
    fn the_cold_age_has_a_threshold_even_with_no_budget_settings() {
        assert_eq!(cold_age(None), COLD_IDLE);
        assert_eq!(cold_age(Some(s(0, 0))), COLD_IDLE, "the budget's MIN_AGE at the least");
        assert_eq!(cold_age(Some(s(0, 600))), 600, "a longer idle rule wins");
    }

    /// macbox-gdk `f40cdf1`'s phase 20: a typed buffer view goes once no live
    /// descriptor-heap slot names it and it has gone `idle` frames unused; one
    /// a slot still names stays, because the GPU reads its `resource_id` when
    /// the slot is bound.
    #[test]
    fn a_cold_typed_view_goes_and_one_a_slot_names_or_a_frame_short_stays() {
        assert!(cold_typed_view_goes(1_000, 900, COLD_IDLE, false), "100 frames unused, unwrapped: gone");
        assert!(!cold_typed_view_goes(1_000, 900, COLD_IDLE, true), "a live slot names it");
        assert!(!cold_typed_view_goes(1_000, 941, COLD_IDLE, false), "59 frames unused: still warm");
        assert!(!cold_typed_view_goes(1_000, 900, 0, false), "no idle rule at all: nothing goes on idleness");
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
    fn the_sweep_runs_near_the_budget_the_cap_or_a_refusal_and_not_before() {
        let small = Settings { budget: 17_674 << 20, idle: SMALL_MAC_IDLE, max_allocs: MAX_ALLOCS };
        let allocated = 8_969_u64 << 20;
        assert!(!pressure(small, 0, allocated, 3_000), "half the budget and a thousand allocations under the cap");
        // The budget's own margin: 256 MiB, no more. Three quarters of a GiB
        // had the maintenance (60-70 ms a sweep, `WRAPS.write()` over every
        // wrap) running while the device was still 700 MiB of commits away
        // from the budget; a quarter of one covers the 2 s a sweep can wait
        // (`crate::metal::memory::SWEEP_MS`) several times over.
        assert_eq!(PRESSURE_HEADROOM, 256 << 20);
        let edge = (17_674 << 20) - PRESSURE_HEADROOM;
        assert!(pressure(small, 0, edge, 3_000), "within the budget's margin");
        assert!(!pressure(small, 0, edge - (1 << 20), 3_000), "a MiB further off");
        // The cap's: 256 allocations, no more.
        let edge = MAX_ALLOCS - PRESSURE_ALLOCS;
        assert!(pressure(small, 0, allocated, edge), "within the cap's margin");
        assert!(!pressure(small, 0, allocated, edge - 1), "one allocation further off");
        // A refusal needs no margin: the GPU asked for something it did not get.
        assert!(pressure(small, 1, 0, 0));
        // A setting of 0 is no cap, and no cap never fires.
        let uncapped = Settings { budget: 0, idle: SMALL_MAC_IDLE, max_allocs: 0 };
        assert!(!pressure(uncapped, 0, u64::MAX >> 1, u64::MAX >> 1));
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

    /// A span candidate: a backing over the title range `start..start + bytes`.
    fn sp(handle: Handle, bytes: u64, last_used: u64, start: u64) -> Candidate {
        Candidate { handle, bytes, last_used, span: (start, start + bytes) }
    }

    #[test]
    fn the_span_budget_is_a_share_of_the_machine_not_a_number_from_another_one() {
        // This Mac: hw.memsize 24 GiB, a thirty-second of it 768 MiB.
        assert_eq!(span_budget_of(25_769_803_776, None) >> 20, 768);
        // A 64 GB Mac gets 2 GiB for the same share, which is the point: the
        // set is a copy of ranges the title already owns, so what it may hold
        // scales with the machine and not with a working set measured on one.
        assert_eq!(span_budget_of(68_719_476_736, None) >> 20, 2048);
        // A machine the bridge said nothing about is no budget: nothing moves.
        assert_eq!(span_budget_of(0, None), 0);
        // The switch is a number of MiB, and 0 is no budget at all.
        assert_eq!(span_budget_of(25_769_803_776, Some(512)) >> 20, 512);
        assert_eq!(span_budget_of(25_769_803_776, Some(0)), 0);
    }

    #[test]
    fn the_span_set_gives_back_exactly_what_it_holds_over_the_budget() {
        // c8-a's end: 1,785 MiB of spans against this Mac's 768 MiB share.
        assert_eq!(spans_over(1785 << 20, 768 << 20) >> 20, 1017);
        // Under it, and exactly on it, nothing is asked back.
        assert_eq!(spans_over(700 << 20, 768 << 20), 0);
        assert_eq!(spans_over(768 << 20, 768 << 20), 0);
        // And within the slack either side of it, so the boundary does not
        // take one span a sweep as the draws put back the one that went.
        assert_eq!(spans_over((768 + 95) << 20, 768 << 20), 0);
        assert_eq!(spans_over((768 + 96) << 20, 768 << 20) >> 20, 96);
        // No budget is no bound.
        assert_eq!(spans_over(9 << 30, 0), 0);
    }

    #[test]
    fn spans_go_out_coldest_first_and_never_one_a_frame_can_reach() {
        let spans = [
            sp(1, 64 << 20, 10, 0x1000),      // the coldest span
            sp(2, 64 << 20, 50, 0x9000),      // older than the minimum
            sp(3, 64 << 20, 99, 0x11000),     // used this frame
            c(4, 64 << 20, 1),                // a wrap: not this budget's to spend
        ];
        let unprotected = |_| false;
        // Idle 30 frames at frame 100: 3 is one frame old and 4 is not a span.
        assert_eq!(spans_to_take(100, MIN_AGE, 64 << 20, &spans, unprotected), (vec![1], 0));
        // Asking for two of them takes 1 and then 2, in the order they went cold.
        assert_eq!(spans_to_take(100, MIN_AGE, 128 << 20, &spans, unprotected), (vec![1, 2], 0));
        // The cold split span is still in use through a live slot and the
        // selector uses the remaining idle span to recover space.
        let in_slot = HashSet::from([1, 3, 4]);
        assert_eq!(spans_to_take(100, MIN_AGE, 128 << 20, &spans, |h| in_slot.contains(&h)), (vec![2], 1));
        // Under the budget nothing goes, and a span with no idle rule at all
        // (a setting of 0) is never taken out on idleness.
        assert_eq!(spans_to_take(100, MIN_AGE, 0, &spans, unprotected), (Vec::new(), 0));
        assert_eq!(spans_to_take(100, 0, 1 << 30, &spans, unprotected), (Vec::new(), 0));
        // A backing whose range is empty is not a span of the title's memory.
        let odd = [Candidate { handle: 5, bytes: 64 << 20, last_used: 1, span: (0x1000, 0x1000) }];
        assert_eq!(spans_to_take(100, MIN_AGE, 1 << 30, &odd, unprotected), (Vec::new(), 0));
    }

    #[test]
    fn sweeps_bring_the_span_set_down_to_the_machines_share_and_leave_the_hot_ones() {
        // c8-a's end: 1,785 MiB in 1,199 spans over a 24 GB Mac, about 1.5 MiB
        // each, and 32 of them a frame or two old (the ones the draws running
        // now reach).
        let budget = span_budget_of(25_769_803_776, None);
        let (each, spans) = (3 << 19, 1199);
        let mut set: Vec<(Handle, u64, u64)> = (0..spans)
            .map(|i| (i as Handle + 1, each, if i < 32 { 5_000 + i } else { 100 }))
            .collect();
        let mut assembles = 0;
        loop {
            assembles += 1;
            assert!(assembles < 64, "the sweeps converge");
            let bytes: u64 = set.iter().map(|&(_, b, _)| b).sum();
            let over = spans_over(bytes, budget);
            let candidates: Vec<Candidate> =
                set.iter().map(|&(h, b, last)| sp(h, b, last, 0x1000 + h * each)).collect();
            let (take, _) = spans_to_take(5_010, MIN_AGE, over, &candidates, |_| false);
            if over == 0 {
                assert!(take.is_empty());
                break;
            }
            assert!(!take.is_empty(), "over the budget with {} cold spans to give: something goes", spans - 32);
            set.retain(|&(h, _, _)| !take.contains(&h));
        }
        let left: u64 = set.iter().map(|&(_, b, _)| b).sum();
        assert!(left <= budget + budget / SPAN_SLACK, "{left} bytes left is within the share's slack");
        assert!(left > budget - (256 << 20), "and not far under it: {left} bytes");
        let hot: Vec<Handle> = set.iter().filter(|&&(_, _, last)| last >= 5_000).map(|&(h, _, _)| h).collect();
        assert_eq!(hot.len(), 32, "every span a frame had just reached is still in the set");
        assert_eq!(set.iter().filter(|&&(h, _, _)| h <= 32).count(), 32, "the cold ones are what went");
    }

    #[test]
    fn idleness_lets_a_backing_go_under_the_budget() {        let ss = s(8 << 20, 600);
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
        // which on an 18 GB Mac is 13.3 GiB.
        let working_set = 13_320_007_324_u64;
        assert_eq!((working_set.saturating_sub(HEADROOM)) >> 20, 12_190);
        assert_eq!(default_budget(18 << 30, working_set) >> 20, 12_190);
        // On a 16 GB Mac the working set is about 11.8 GiB, and the budget the
        // working set less the headroom gives (11,612 MiB) is past the point
        // where macOS swaps with Wine and Rosetta in the machine: 6.5 GiB is
        // kept for them, so the device is held to 9.5 GiB.
        assert_eq!((12_124_u64 << 20).saturating_sub(HEADROOM) >> 20, 11_612, "what the rule gave before");
        assert_eq!(default_budget(16 << 30, 12_124 << 20) >> 20, 9_728);
        // This Mac (24 GB, 17.8 GiB of working set) is above the tight class and
        // keeps the budget its measured run read: 17,674 MiB.
        assert_eq!(default_budget(24 << 30, 18_186 << 20) >> 20, 17_674);
        // A Mac whose memory the bridge did not report keeps the plain rule.
        assert_eq!(default_budget(0, 12_124 << 20) >> 20, 11_612);
        assert_eq!(HEADROOM, 512 << 20);
    }
}
