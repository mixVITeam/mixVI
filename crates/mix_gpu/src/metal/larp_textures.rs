//! mac: the Metal textures of larp's streamed-texture handles
//! (`MIX_LARP_MIPS=1`; `crate::larp_mips` keeps the handles). Ported
//! from larp's `larp-gpu` `mips.rs` and `texevents.rs` (GPL-3.0-or-later,
//! GIMZZY build), on unified memory: where the title kept its streamed
//! levels in a range of its own memory (resident beside the copy made from
//! it), a handle's levels live only in a Metal texture of ours.
//!
//! The reads of a change land in the handle's staging bytes (the range as
//! the title's memory would hold it, laid out by the class's console
//! layout, smaller levels nearest the start). When the change is complete
//! its texture is made ([`super::texture::external_texture_chain`]) with the
//! levels from the change's first on, every one of them detiled and
//! uploaded at the next texture refresh ([`drain`]), and from then on the
//! title's views of the handle show it ([`texture`]); the texture shown
//! before is retired once the GPU work queued before it has finished.
//!
//! A drain makes what one frame may pay for: `MIX_LARP_DRAIN_MS` (4 ms a
//! frame, [`drain_ms`]) of its time and that budget in bytes
//! ([`crate::larp_drain::room`], 7.8 MiB). The changes it does not reach stay
//! complete in the ready list, in their order, and are the next frames' work
//! ([`crate::larp_drain::Slot`], [`crate::larp_drain::stops`]); a change whose
//! levels do not fit the frame's bytes is uploaded a piece a frame
//! ([`crate::larp_drain::pieces`]). A burst of completed changes is what a
//! scene's stream-in is: one drain of it took 76.97 ms on the frame's own path
//! in `c8-a` (`drain_max_ms`) and 65.27 ms in `n18-last`, of which the making
//! was 2.46 ms and the detile of 128.36 MiB was 58.21 (`drain_parts_ms`) ---
//! the byte bound is what those drains were missing.
//!
//! A handle never shows part of a change: a texture is put in a handle's place
//! (`h.shown`) only when its last piece is in, so a view sees the picture before
//! the change or the whole of the one it brings. A change stopped at a piece
//! waits in [`State::partial`] with its bytes, and the frames after go on from
//! the row it stopped at.
//!
//! `MIX_LARP_MIPS_IN_PLACE` makes that texture the handle's one for the
//! levels it brings and the headroom a cap allows
//! ([`super::texture::external_texture_chain`],
//! [`crate::larp_mips::chain_floor`]), so a later change that brings a
//! coarser level fills it in place instead of making another texture; only a
//! finer level than the texture was allocated for makes a new one.
//!
//! shortcut: the levels a change keeps are uploaded again from the staging
//! bytes, which stay with the handle while it lives, where larp copies them
//! on the card and frees its buffers. The memory saving is the title's range
//! (no longer resident); the staging is ours, on the CPU side.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crate::larp_mips::{Event, Mips, Range};
use crate::resource::ResourceDesc;

use super::texture::{
    ExternalUpload, MetalTexture, Staging, copy_external_levels, external_texture_chain, retire_remade, upload_externals,
};

/// D3D12's 3D dimension, as resource descriptions carry it.
const TEXTURE_3D: u32 = 4;

/// Whether the port runs (`MIX_LARP_MIPS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MIX_LARP_MIPS").as_deref() == Ok("1"))
}

/// Whether a replaced handle's slots keep the old picture until the next
/// `sync_forgotten` swaps in the new one (`MIX_LARP_MIPS_LINGER=1`).
pub(crate) fn linger() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MIX_LARP_MIPS_LINGER").as_deref() == Ok("1"))
}

struct Handle {
    desc: ResourceDesc,
    /// None where the console layout of the description is not known: the
    /// handle is kept, its levels are not uploaded. Shared, so the fill can
    /// hold the layout of every change it takes while it runs with the state
    /// released ([`crate::larp_fill`]).
    layout: Option<Arc<mix_formats::texture::Layout>>,
    slices: u32,
    /// The range's bytes as landed since the last texture was made: made on
    /// the first read, dropped once its texture is uploaded unless the title
    /// reads the texture on the CPU (`cpu_read`).
    staging: Option<Vec<u8>>,
    /// Bytes of the range as laid out (the staging's size when made).
    size: usize,
    cpu_read: bool,
    /// The texture the title's views show.
    shown: Option<Arc<MetalTexture>>,
}

#[derive(Default)]
struct State {
    mips: Mips,
    handles: HashMap<u64, Handle>,
    /// Handles of loaded textures (a resource's, placed whole), not streamed.
    loaded: std::collections::HashSet<u64>,
    /// Changes complete and not yet uploaded: (handle, first level).
    ready: Vec<(u64, u32)>,
    /// The frame each handle's last change completed in, for the wait it has
    /// for its drain (`crate::larp_drain::Wait`): the number the 5 s line's
    /// `ready_wait_med` and `ready_wait_max` are read from. A handle's entry is
    /// its last change's, and it goes when a drain takes the handle.
    landed_at: HashMap<u64, u64>,
    /// Changes whose texture is made and only part of its levels uploaded: the
    /// drain stopped at a [`crate::larp_drain::Piece`]. Their bytes are in the
    /// `Change` itself, so nothing of them is lost while they wait, and the
    /// handle shows the texture only when the last piece is in.
    partial: Vec<Change>,
    /// Textures this drain stopped using, retired outside the handle state:
    /// `retire` empties or requeues the slots that show one, and a slot sync
    /// resolves through this same state.
    retired: Vec<Arc<MetalTexture>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // The stall report names whoever holds this and the site they took it in
    // (`MIX_METAL_STALL_DIAGNOSTICS=1`): a thread waiting for it is in
    // another thread's site, so no site line can name the holder.
    let _held = crate::stall_watch::hold(crate::stall_watch::Lock::LarpState);
    f(g.get_or_insert_with(State::default))
}

/// The resource description in a view's 14 words (words 1 and 13 are
/// padding).
fn desc_of(words: &[u32; 14]) -> ResourceDesc {
    let mut w = *words;
    (w[1], w[13]) = (0, 0);
    // SAFETY: 56 bytes in the description's layout, as `resource::texture_at` reads them.
    unsafe { w.as_ptr().cast::<ResourceDesc>().read_unaligned() }
}

/// A handle for `range`; `None` where the console layout of its
/// description is not known (the title keeps its range then).
pub(crate) fn hand_out(range: Range) -> Option<u64> {
    let desc = desc_of(&range.desc);
    let layout = crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| Arc::new(p.layout.clone())));
    if layout.is_none() {
        tracing::debug!(texinfo = format_args!("{:#x}", range.texinfo), "larp mips: no console layout for a handle's description");
    }
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    HAND_OUTS.fetch_add(1, Ordering::Relaxed);
    Some(with(|s| {
        let handle = s.mips.hand_out(range);
        let size = layout.as_ref().map_or(range.size as usize, |l| l.size as usize);
        s.handles.insert(handle, Handle { desc, layout, slices, staging: None, size, cpu_read: range.cpu_read, shown: None });
        handle
    }))
}

/// Whether reads of the handle are still to land.
pub(crate) fn reads_pending(handle: u64) -> bool {
    with(|s| s.mips.reads_pending(handle))
}

/// Opens a change of `handle` to the levels from `first` on.
pub(crate) fn set_levels(handle: u64, first: u32) -> bool {
    with(|s| s.mips.set_levels(handle, first).is_ok())
}

/// Where a read of `len` bytes of the range from `offset` lands, for the
/// level set the read is for from `first` on; None when there is none to read
/// into (the change it belongs to completed) and `MIX_HAIR_FIX` is off,
/// where the title's read would be given a null destination.
pub(crate) fn read_into(handle: u64, offset: u64, len: usize, first: u32) -> Option<*mut u8> {
    with(|s| s.mips.read_into_set(handle, offset, len, first).ok())
}

/// A level set the title's residency update asked for: `coarse` where it starts
/// above title level 0 (`class.first(w) != 0`), `none` where it asks for no
/// level at all. This is the demand the whole path is about: a set that starts
/// above level 0 draws a hair card from an averaged level, and its alpha test
/// discards every pixel of it.
pub(crate) fn note_ask(coarse: bool, none: bool) {
    if none {
        ASKS_NONE.fetch_add(1, Ordering::Relaxed);
    } else if coarse {
        ASKS_COARSE.fetch_add(1, Ordering::Relaxed);
    } else {
        ASKS_FINE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Reads handed no destination: the title's read not made, which leaves the
/// range on the level set it had.
pub(crate) fn note_unrouted() {
    UNROUTED.fetch_add(1, Ordering::Relaxed);
}

/// The change being read is issued.
pub(crate) fn issued(handle: u64) {
    with(|s| {
        if let Ok(events) = s.mips.issued(handle) {
            apply(s, events);
        }
    });
}

/// Whether `[at, at + len)` lies in a buffer of a handle's read (a storage
/// request's destination).
pub(crate) fn is_read_buffer(at: usize, len: usize) -> bool {
    on() && with(|s| s.mips.buffer_of(at, len).is_some())
}

/// A storage request into a handle's read buffer has ended. With
/// [`stream_ahead`] on, a change this completes is handed over now, on this
/// thread, instead of at the frame's next refresh ([`hand_over`]).
pub(crate) fn landed(at: usize, len: usize, ok: bool) {
    let completed = with(|s| {
        let before = s.ready.len();
        let events = s.mips.landed(at, len, ok);
        apply(s, events);
        // `apply` pushes a change of a handle when its last read lands, so a
        // longer ready list is a change that is whole now.
        stream_ahead() && s.ready.len() > before
    });
    if completed {
        super::queue::ahead();
    }
}

fn apply(s: &mut State, events: Vec<Event>) {
    for e in events {
        match e {
            Event::Landed { handle, offset, bytes, failed, .. } => {
                if failed {
                    tracing::debug!(handle = format_args!("{handle:#x}"), "larp mips: a read into a handle failed");
                }
                if let Some(h) = s.handles.get_mut(&handle) {
                    let size = h.size;
                    let staging = h.staging.get_or_insert_with(|| vec![0u8; size]);
                    let at = offset as usize;
                    let end = (at + bytes.len()).min(staging.len());
                    if at < end {
                        staging[at..end].copy_from_slice(&bytes[..end - at]);
                    }
                }
            }
            Event::Complete { handle, first, .. } => {
                // The frame it completed in, which is the wait this change has
                // for its drain (`crate::larp_drain::Wait`). A handle's newer
                // change replaces the frame: the older one is the one the take
                // drops.
                s.landed_at.insert(handle, crate::frame::current());
                s.ready.push((handle, first));
            }
        }
    }
}

/// Whether a loaded texture's handle is released when the title releases the
/// texture that was placed at it (`MIX_LARP_LOADED_RELEASE`, on unless set
/// to `0`: no loaded handle goes then, the old behaviour, and a handle the
/// title has finished with keeps its Metal texture and its staging for the run).
///
/// A handle of a **loaded** texture is handed out for one texture placed whole
/// in title memory ([`hand_out_loaded`]), and the title's `tex_release` for
/// that texture is the end of it: nothing names the handle any more, so nothing
/// can show its texture. `c8-a` kept every one of them -- 450 at the start,
/// 35,613 of its 56,261 handles at the end, and the count never fell in nine
/// minutes while the streamed half rose and fell by thousands -- because
/// [`field_names`] says which field names the handle and never acted on it.
pub(crate) fn loaded_release() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on_unless_off("MIX_LARP_LOADED_RELEASE"))
}

/// The handle goes; its texture is retired after the GPU work before it.
pub(crate) fn release(handle: u64) {
    let (shown, partial) = with(|s| {
        let _ = s.mips.release(handle);
        s.ready.retain(|(h, _)| *h != handle);
        s.landed_at.remove(&handle);
        s.loaded.remove(&handle);
        // A change the drain stopped at a piece of goes with the handle: its
        // texture was never shown, so nothing is left to show it, and the bytes
        // it was made from have no one to go to. Its texture goes back with the
        // handle's (`retire`, outside the state: it resolves the slots that show
        // one).
        let mut keep = Vec::with_capacity(s.partial.len());
        let mut stopped = Vec::new();
        for c in std::mem::take(&mut s.partial) {
            if c.handle == handle {
                if let Some(Fit::Made(t)) = c.into {
                    stopped.push(Arc::new(*t));
                }
            } else {
                keep.push(c);
            }
        }
        s.partial = keep;
        let shown = s.handles.remove(&handle).and_then(|h| h.shown);
        (shown, stopped)
    });
    if let Some(shown) = shown {
        retire(shown, Slots::Leave);
    }
    for t in partial {
        retire(t, Slots::Leave);
    }
}

/// The texture the title placed at a loaded handle's memory was released
/// (`tex_release`): the handle nothing names any more goes with it, and its
/// Metal texture and its staging with the handle ([`release`]). `memory` is
/// the field the title's texture kept, `address` its resource object's; what
/// it returns is the handle the texture named, released or not by the switch.
///
/// The handle is counted as named whatever [`loaded_release`] says, so a run
/// with the switch off still says how often the title finishes with one -- that
/// is what tells a leak from a resident set.
pub(crate) fn loaded_texture_released(memory: u64, address: u64) -> Option<u64> {
    let handle = with(|s| crate::larp_mips::named_loaded_handle(memory, address, |h| s.loaded.contains(&h)))?;
    LOADED_NAMED.fetch_add(1, Ordering::Relaxed);
    if !loaded_release() {
        return Some(handle);
    }
    release(handle);
    LOADED_RELEASED.fetch_add(1, Ordering::Relaxed);
    Some(handle)
}

/// What the slots that show a retired texture do.
enum Slots {
    /// Keep the picture they hold and be made again: the texture was grown
    /// under `MIX_LARP_MIPS_IN_PLACE`.
    Keep,
    /// Emptied and made again with the new one.
    Strip,
    /// Untouched: a released handle's texture.
    Leave,
}

fn retire(old: Arc<MetalTexture>, slots: Slots) {
    match slots {
        // The slots that show it are made again and keep the picture they hold
        // until the next frame mirrors the one that replaced it: a handle's
        // texture grown from the levels a change brings takes the finer ones
        // without its slots ever pointing at nothing.
        Slots::Keep => {
            crate::descriptor::metal::requeue_texture(&old);
        }
        // Empty them, as mixVI does for a texture it replaces, and make them
        // again with the new one. Emptying them leaves a 1x1 stand-in over
        // zeros until the next `sync_forgotten`, and the frame recorded between
        // the two samples it: a changed character's face, hair or clothes drawn
        // black (`MIX_LARP_MIPS_LINGER` keeps the old picture there
        // instead).
        Slots::Strip => {
            if linger() {
                LINGERED.fetch_add(crate::descriptor::metal::requeue_texture(&old) as u64, Ordering::Relaxed);
            } else {
                STRIPPED.fetch_add(crate::descriptor::metal::strip_texture_requeue(&old, true) as u64, Ordering::Relaxed);
            }
        }
        // A released handle's texture stays in the slots that show it until the
        // title writes them again (larp's linger): made again at once, they had
        // nothing to show in between (hair gone for a moment at a handle's
        // hand-over, 6 December). The slots hold their own reference.
        Slots::Leave => {}
    }
    let bytes = old.footprint_bytes();
    let _ = super::texture::EXTERNAL_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |b| Some(b.saturating_sub(bytes)));
    retire_remade(old);
}

/// Whether completed changes, or the rest of a change a drain stopped at a piece
/// of, wait for [`drain`].
pub(crate) fn pending() -> bool {
    on() && with(|s| !s.ready.is_empty() || !s.partial.is_empty())
}

/// What waits for [`drain`], for the stall diagnostic: the changes complete and
/// not yet uploaded, and the handles kept, or `None` while a detile holds the
/// handle state (the diagnostic must not wait for a lock to report a stall).
pub(crate) fn backlog() -> Option<(usize, usize)> {
    let state = STATE.try_lock().ok()?;
    let state = state.as_ref()?;
    Some((state.ready.len() + state.partial.len(), state.handles.len()))
}

/// The most texels one [`drain`] detiles, whatever its room: the rest wait for
/// the next refresh, so a burst of completed changes (the title streams many
/// textures at a scene's start) cannot ask for its whole size at once. It is the
/// bound of record when there is no room at all (`MIX_LARP_DRAIN_MS=0`); the
/// room ([`crate::larp_drain::room`]) is what a bounded drain stops at.
const DRAIN_BYTES: u64 = 256 << 20;

/// Whether one [`drain`] stops at [`crate::larp_mips::BURST_CHANGES`]
/// changes as well as at [`DRAIN_BYTES`] (`MIX_LARP_BURST_FIX=1`, off by
/// default: a bounded drain spreads a burst over the frames that follow
/// instead of making it all in one hold of `STATE` -- the lock every view of
/// a handle takes, [`texture`] and [`note_view`]). [`DRAIN_BYTES`] bounds the
/// bytes one drain uploads but not how many textures it makes.
pub(crate) fn burst_fix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_LARP_BURST_FIX"))
}

/// The window's drains, and its longest one's time, changes, texels and
/// split ([`crate::larp_drain::Worst`]): a burst is read off these as a
/// backlog (`waiting`) that a bounded drain works off over several frames, and
/// a long drain says which part of it was long.
static WORST: Mutex<crate::larp_drain::Worst> = Mutex::new(crate::larp_drain::Worst {
    drains: 0,
    ns: 0,
    jobs: 0,
    bytes: 0,
    parts: crate::larp_drain::Parts { take: 0, make: 0, upload: 0, copy: 0 },
});

static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The window's waits for a hand-over, in frames
/// ([`crate::larp_drain::Wait`]): the number the 5 s line's `ready_wait_med`
/// and `ready_wait_max` are read from.
static WAITS: Mutex<crate::larp_drain::Wait> = Mutex::new(crate::larp_drain::Wait::new());
/// Drains a landed change asked for ([`hand_over`]), and the CPU time they took
/// in the window: the cost the frame path does not pay, so it is not in
/// `upload_parts_ms`.
static AHEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Textures made for a handle that already had one: a change grew it because
/// it brought a level finer than the texture was allocated for.
static REMAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Handles handed out: the textures made are one per hand-out, not one per
/// change, so this is what a run's `textures_made` is read against.
static HAND_OUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUPERSEDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Slots emptied to a 1x1 stand-in by a handle's replacement, and slots left
/// showing the old picture instead (`MIX_LARP_MIPS_LINGER`).
static STRIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LINGERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Changes uploaded into a handle's own texture, so made nothing (`MIX_LARP_MIPS_IN_PLACE`).
static IN_PLACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Texture releases that named a loaded handle, and the handles that went with
/// them ([`loaded_texture_released`]).
static LOADED_NAMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOADED_RELEASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a change is handed over at its landing, on the thread that landed it,
/// instead of at the frame's next refresh (`MIX_LARP_STREAM_AHEAD=1`; off by
/// default until a game A/B).
///
/// The drain runs at the texture refresh ([`drain`], from `queue::upload_viewed`
/// before a submission), so a change whose reads all land after the frame's last
/// submission waits for the next frame's first one --- a refresh it did not need
/// to wait for. `a21-ctl`/`a22-ctl` drain 1.6-2.1 times a frame at the median and
/// 7.4 at the worst, so most changes already go in their own frame; what is left
/// is that last gap, up to a `frame_ms` (44-49 ms at those runs' fps), which is
/// what `crate::larp_drain::Wait` now measures. With this on, the change is
/// drained where it lands, inside the same frame's budget: the same
/// [`crate::larp_drain::Slot`] and the same [`crate::larp_drain::Room`], so a
/// frame detiles no more than it did, and the work is on the dstorage worker's
/// thread rather than the frame's ([`hand_over`]).
pub(crate) fn stream_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_LARP_STREAM_AHEAD"))
}

/// Whether a handle's texture is made once at its whole chain and later
/// changes upload only the levels they bring into it (`MIX_LARP_MIPS_IN_PLACE=1`).
/// Off: every change makes a texture of the levels from its first on and
/// copies the levels it keeps from the one shown.
pub(crate) fn in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_LARP_MIPS_IN_PLACE"))
}

/// The most bytes a handle's texture may hold, headroom included
/// (`MIX_LARP_MIPS_CHAIN_CAP` = KiB; unset asks for the whole chain, v1's
/// rule, and `0` for nothing beyond the levels a change brings).
///
/// Headroom is what lets a later change of the handle fill the texture instead
/// of making another one. Level sizes fall by four per level, so a level of
/// headroom costs about four times the levels below it: at 8,733 MiB the whole
/// chain was 5.5 times the ~1,591 MiB of levels actually streamed, and almost
/// no handle ever filled the difference. 0 gives that back and leaves the
/// remake for a change finer than the texture was allocated for.
fn chain_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let value = std::env::var_os("MIX_LARP_MIPS_CHAIN_CAP")?;
        let text = value.to_str()?;
        match text.trim().parse::<u64>() {
            Ok(kib) => Some(kib << 10),
            Err(_) => {
                tracing::warn!(
                    value = text,
                    "larp mips: MIX_LARP_MIPS_CHAIN_CAP is not a number of KiB; the whole chain is allocated"
                );
                None
            }
        }
    })
}

/// The most time one frame may spend draining (`MIX_LARP_DRAIN_MS`,
/// milliseconds a frame; unset 4, and `0` for no bound at all, the old drain).
///
/// A drain's cost is per change (a Metal texture made) and per byte (the
/// change's levels detiled into staging, about 1.5 ms a MiB under Rosetta), and
/// a scene's stream-in completes hundreds of changes between two frames: one
/// drain took 76.97 ms in `c8-a` against a 1.5 ms median drain, on the frame's
/// own path. With the bound the rest of the changes stay `ready` and are the
/// frames after's work ([`crate::larp_drain::Slot`]); a drain that reaches it
/// takes the change it is on and stops, so the bound is a frame's budget and
/// not a change's --- a change is still made and installed whole.
fn drain_ms() -> std::time::Duration {
    /// The budget the night's runs are read against: 4 ms a frame. The drain
    /// runs inside the frame's upload job, which is `w:detile` 3.24 ms a frame
    /// in `c8-a` (median, up to 12.37) and of which the drain is a part, at
    /// 210 drains over the ~109 frames of a 5 s window; so 4 ms is at or above
    /// what the drain already spends a frame, and what it cuts is the tail
    /// (`drain_max_ms` 11.08 median, 76.97 worst). The switch says what to
    /// compare it against.
    const DEFAULT: std::time::Duration = std::time::Duration::from_micros(4_000);
    static MS: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let Some(value) = std::env::var_os("MIX_LARP_DRAIN_MS") else {
            return DEFAULT;
        };
        let text = value.to_str().unwrap_or_default();
        match text.trim().parse::<f64>() {
            Ok(ms) if ms.is_finite() && ms >= 0.0 => std::time::Duration::from_secs_f64(ms / 1e3),
            _ => {
                tracing::warn!(
                    value = text,
                    "larp mips: MIX_LARP_DRAIN_MS is not a number of milliseconds; the 4 ms budget is used"
                );
                DEFAULT
            }
        }
    })
}

/// This frame's allowance for the drain ([`drain_ms`]): one [`crate::larp_drain::Slot`]
/// for the whole process, opened again when the frame changes, so the two
/// drains a frame can have are one frame's work.
static BUDGET: Mutex<Option<crate::larp_drain::Slot>> = Mutex::new(None);

/// The allowance of the frame this drain makes for; `None` when there is no
/// bound (`per_frame` 0, the switch off).
fn frame_allowance(frame: u64, per_frame: std::time::Duration) -> Option<crate::larp_drain::Slot> {
    let mut slot = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    crate::larp_drain::allowance(&mut slot, frame, std::time::Instant::now(), per_frame)
}

/// The bytes of the frame this drain makes for are the frame's:
/// [`crate::larp_drain::Room`], opened by its first drain and spent by each
/// drain of it, so a frame that drains it, hands a change over at a landing and
/// drains again detiles one room between them, not three. Every drain of the
/// port runs under the queue's `UPLOAD_LOCK` (`upload_viewed`, its detile thread
/// and `queue::ahead`), so the room is read and spent without a race.
static ROOM: Mutex<crate::larp_drain::Room> = Mutex::new(crate::larp_drain::Room::new());

/// What `frame` has left of its room: the bytes this drain may detile.
fn frame_room(frame: u64, per_frame: std::time::Duration) -> u64 {
    let mut room = ROOM.lock().unwrap_or_else(|e| e.into_inner());
    room.open(frame, crate::larp_drain::room(per_frame)).left()
}

/// Charges what a drain of `frame` detiled against the frame's room.
fn spend_room(bytes: u64) {
    ROOM.lock().unwrap_or_else(|e| e.into_inner()).spend(bytes);
}

/// Whether `t` is a texture of `desc`'s shape, declared to the end of its
/// chain: one a change of `desc` may upload into, once it holds that change's
/// levels (else the change's texture replaces it).
fn same_shape(t: &MetalTexture, desc: &ResourceDesc, match_mip_extent: bool) -> bool {
    let from = t.first_mip();
    let shift = if match_mip_extent { from } else { 0 };
    let extent = |n: u32| n.checked_shr(shift).unwrap_or(0).max(1);
    // A volume's `depth_or_layers` is its depth, everything else's is its
    // array size (as `external` makes them).
    let depth_or_layers = match desc.dimension {
        TEXTURE_3D => extent(u32::from(desc.depth_or_array_size)),
        _ => u32::from(desc.depth_or_array_size).max(1),
    };
    let mips = crate::resource::mip_count(desc);
    let levels = if from < mips { mips - from } else { return false };
    t.mips == levels
        && t.console_format == desc.format
        && t.width == extent(desc.width as u32)
        && t.height == extent(desc.height)
        && t.depth_or_layers == depth_or_layers
        && t.target == super::texture::gpu_target(desc)
        && (!match_mip_extent || (t.kind == super::texture::kind::THREE) == (desc.dimension == TEXTURE_3D))
}

/// Whether a change of `desc` bringing the levels from `first` on fills `t` as
/// it is: its shape, and it holds every level the change brings (the levels
/// from `first` coarser are the ones a change can add).
fn takes_in_place(t: &MetalTexture, desc: &ResourceDesc, first: u32, match_mip_extent: bool) -> bool {
    t.first_mip() <= first && same_shape(t, desc, match_mip_extent)
}

/// The bytes of title levels `[from, to)` of `layout`, every slice.
fn levels_bytes(layout: &mix_formats::texture::Layout, from: u32, to: u32, slices: u32) -> u64 {
    let element = u64::from(layout.desc.element_bytes);
    let mut bytes = 0u64;
    for mip in from..to {
        let Some(info) = layout.mips.get(mip as usize) else { continue };
        bytes += u64::from(info.width) * element * u64::from(info.height) * u64::from(layout.subresource_depth(mip)) * u64::from(slices);
    }
    bytes
}

/// The texture a change of a handle goes into.
enum Fit {
    /// The texture the handle already shows: its levels arrive in place.
    Kept(Arc<MetalTexture>),
    /// A texture made for this change.
    Made(Box<MetalTexture>),
}

/// Makes and uploads the textures of the changes complete since the last
/// call, into `stream`, up to [`DRAIN_BYTES`], [`drain_ms`] of this frame's
/// time and (with [`burst_fix`]) [`crate::larp_mips::BURST_CHANGES`] changes;
/// the handles show them from now on. A handle with several changes complete
/// gets the last one's only.
pub(crate) fn drain(stream: &mut super::Stream, frame: u64) -> Vec<Staging> {
    drain_in(stream, frame, drain_ms())
}

/// [`drain`] with its per-frame budget given: the switch's value is read once
/// for the process ([`drain_ms`]), so a test says its own.
fn drain_in(stream: &mut super::Stream, frame: u64, per_frame: std::time::Duration) -> Vec<Staging> {
    if !on() {
        return Vec::new();
    }
    static KEEP_COMPLETE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static MATCH_MIP_EXTENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let options = FillOptions {
        in_place: in_place(),
        keep_complete: *KEEP_COMPLETE.get_or_init(|| crate::switch::on("MIX_LARP_KEEP_COMPLETE_TEXTURES")),
        match_mip_extent: *MATCH_MIP_EXTENT.get_or_init(|| crate::switch::on("MIX_LARP_MATCH_MIP_EXTENT")),
        cap: chain_cap().unwrap_or(u64::MAX),
    };
    // The most changes this drain takes: all of them unless the burst fix is on.
    let most = if burst_fix() { crate::larp_mips::BURST_CHANGES } else { usize::MAX };
    let started = std::time::Instant::now();
    // The bytes this frame may detile and upload: the same budget in bytes
    // ([`crate::larp_drain::room`]), less what the frame's drains before this
    // one spent ([`ROOM`]). A change bigger than this is uploaded over the
    // frames after it, a piece a frame, and is shown only when whole.
    let room = frame_room(frame, per_frame);
    // The take's own time, read by the fill's last step: it runs inside
    // `larp_fill::fill`, under the handle state, so the closure keeps it.
    let take_us = std::cell::Cell::new(0u64);
    // The handle state is held to take the changes and to record what the fill
    // made, never across the fill: a staging chunk Metal cannot pool is a
    // `VirtualAlloc` + `memory::wrap`, which takes the memory table's build
    // lock for write, and a slot sync holds that for read while it resolves a
    // slot through `texture`, which takes this state. Holding it across the
    // fill was the cycle `c6-a` froze in (`crate::larp_fill`). The line is
    // printed after the state is let go for the same reason twice over: the
    // pager it asks holds its state across that same write (`c7-a`).
    let made = crate::larp_fill::fill(
        &STATE,
        || crate::stall_watch::hold(crate::stall_watch::Lock::LarpState),
        |s| {
            let at = std::time::Instant::now();
            let taken = take(s.get_or_insert_with(State::default), most);
            take_us.set(at.elapsed().as_micros() as u64);
            taken
        },
        // The frame's allowance is opened here, not before the take: the take is
        // the ready list's dedup, which a 40,000-change burst makes long, and a
        // frame whose budget the take ate would make no texture at all and the
        // backlog would never move. Opened here it is the making's own time, and
        // a frame that has a backlog always makes its first change.
        |taken| fill(taken, options, stream, frame_allowance(frame, per_frame), room),
        |s, taken, made| install(s.get_or_insert_with(State::default), taken, made, started, take_us.get()),
        |made| {
            count(made);
            if let Some(numbers) = made.numbers.take() {
                emit_report(numbers);
            }
        },
    );
    for t in made.requeued {
        crate::descriptor::metal::requeue_texture(&t);
    }
    for (old, slots) in made.retired {
        retire(old, slots);
    }
    // What this drain detiled is the frame's now: the next drain of the same
    // frame has what is left, and a frame detiles one room.
    spend_room(made.detiled);
    made.staging
}

/// The drain a landed change asks for (`MIX_LARP_STREAM_AHEAD=1`,
/// [`stream_ahead`]): the frame's own [`drain`], with the frame's own budget ---
/// the same [`crate::larp_drain::Slot`] and the same [`crate::larp_drain::Room`]
/// --- taken on the thread that landed the change instead of at the frame's next
/// refresh. What it detiles is in `AHEAD_NS`, not in the frame's
/// `upload_parts_ms`: the frame's own thread does not pay for it.
pub(crate) fn hand_over(stream: &mut super::Stream, frame: u64) -> Vec<Staging> {
    let started = std::time::Instant::now();
    let made = drain_in(stream, frame, drain_ms());
    AHEAD.fetch_add(1, Ordering::Relaxed);
    AHEAD_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    made
}

/// What one change needs, read under the handle state before the fill runs
/// with it released: its description, layout and bytes, the texture the
/// handle shows now, and what the fill adds to it.
struct Change {
    handle: u64,
    first: u32,
    desc: ResourceDesc,
    /// None where the console layout of the handle's description is not
    /// known: the change makes nothing.
    layout: Option<Arc<mix_formats::texture::Layout>>,
    slices: u32,
    /// The change's landed bytes: moved out of the handle where the fill lets
    /// them go anyway, copied where the title still reads them (a texture it
    /// reads on the CPU, or one whole in title memory).
    tiled: Option<Vec<u8>>,
    /// The texture the handle shows now.
    kept: Option<Arc<MetalTexture>>,
    /// The texture the change goes into, made by the fill.
    into: Option<Fit>,
    /// The levels of it to upload, and whether they grow the texture the
    /// slots already show.
    levels: (u32, u32),
    /// Where this change's upload got to ([`crate::larp_drain::At`]): the frames
    /// after a drain that stopped at a piece go on from it.
    at: crate::larp_drain::At,
    /// A piece of it is still to upload: its texture is made and not shown, and
    /// the drain after this one goes on from `at`.
    incomplete: bool,
    /// Whether `fill` left this change for a later drain (`made.left`) because
    /// the frame budget stopped it: only then should `install` put `tiled`
    /// back into `h.staging`.
    deferred: bool,
    grow: bool,
    /// The texture a made one copies its kept levels from.
    from: Option<Arc<MetalTexture>>,
    /// The frames between its last read landing and the drain that took it
    /// (`crate::larp_drain::Wait`): what `MIX_LARP_STREAM_AHEAD` shortens.
    waited: u32,
}

#[derive(Default)]
struct Made {
    staging: Vec<Staging>,
    requeued: Vec<Arc<MetalTexture>>,
    retired: Vec<(Arc<MetalTexture>, Slots)>,
    /// Changes the byte bound left for the next refresh.
    left: Vec<(u64, u32)>,
    /// The frames each change this drain took waited for it, in frames
    /// ([`crate::larp_drain::Wait`]).
    waits: Vec<u32>,
    handled: u64,
    /// The texels the fill detiled and staged, and where its time went.
    detiled: u64,
    parts: crate::larp_drain::Parts,
    /// The drain's own time, read at the end of [`install`]: the number
    /// `drain_max_ms` is, so the parts are read against the same drain.
    elapsed: std::time::Duration,
    /// The 5 s line's numbers, when it is due: read under the handle state,
    /// printed after it is released (the line asks the pager, which takes the
    /// memory table's build lock while it holds its own state).
    numbers: Option<ReportSnapshot>,
}

/// Takes this drain's changes under the handle state: the last completed
/// change of each handle, in completion order, up to the bound, with what the
/// fill needs to make their textures without the state. The bound's leftovers
/// stay in `ready`, so `pending` keeps routing each frame to the worker while
/// the fill runs.
fn take(s: &mut State, most: usize) -> Vec<Change> {
    // The last completed change of each handle, in completion order: the ready
    // list a scene's burst fills (15,641 changes at once in `c5-warm`) is one
    // pass and a bound, both rules of `larp_mips`.
    let (latest, superseded) = crate::larp_mips::latest_changes(&std::mem::take(&mut s.ready));
    SUPERSEDED.fetch_add(superseded, Ordering::Relaxed);
    let (taken, rest) = crate::larp_mips::take_changes(latest, most);
    s.ready = rest;
    // The changes a drain before this one stopped at a piece are older than any
    // that completed since --- those this drain takes and those it leaves in
    // `s.ready` both, since the leftovers are the later completions --- so a
    // handle with either drops its partial one: the newer change's bytes are the
    // handle's, and the partial texture was never shown. Two changes of one
    // handle are never in flight: that is how a texture came to be made for a
    // handle whose bytes had gone (`n-warm`, `n-a`, `n-e`).
    let mut partial = std::mem::take(&mut s.partial);
    let mut changes = Vec::with_capacity(partial.len() + taken.len());
    for c in partial.drain(..) {
        if taken.iter().any(|(handle, _)| *handle == c.handle) || s.ready.iter().any(|(handle, _)| *handle == c.handle) {
            if let Some(Fit::Made(t)) = c.into {
                s.retired.push(Arc::new(*t));
            }
            continue;
        }
        changes.push(c);
    }
    let now = crate::frame::current();
    for (handle, first) in taken {
        let waited = s.landed_at.remove(&handle).map_or(0, |landed| now.saturating_sub(landed) as u32);
        let Some(h) = s.handles.get_mut(&handle) else { continue };
        // A handle's bytes go once they are uploaded, unless the title reads
        // them on the CPU or the texture is whole in title memory: those are
        // copied, so a read of them finds them where the fill found them.
        let hold = h.cpu_read || s.loaded.contains(&handle);
        let tiled = if hold { h.staging.clone() } else { h.staging.take() };
        changes.push(Change {
            handle,
            first,
            desc: h.desc,
            layout: h.layout.clone(),
            slices: h.slices,
            tiled,
            kept: h.shown.clone(),
            into: None,
            levels: (0, 0),
            at: crate::larp_drain::At::default(),
            incomplete: false,
            deferred: false,
            grow: false,
            from: None,
            waited,
        });
    }
    changes
}

#[derive(Clone, Copy, Default)]
struct FillOptions {
    in_place: bool,
    keep_complete: bool,
    match_mip_extent: bool,
    /// The most a handle's texture may hold including headroom. An unbounded
    /// allocation uses `u64::MAX`.
    cap: u64,
}

/// Makes and uploads the textures the taken changes need, with the handle
/// state released ([`crate::larp_fill::fill`]'s middle step): this is the work
/// that takes a staging chunk, and with it the memory table's build lock.
/// `allowance` is this frame's ([`frame_allowance`]) and `room` its bytes
/// ([`crate::larp_drain::room`]): the changes it does not reach go back to
/// `made.left` and are the next frame's, and one it is partway through is
/// uploaded a piece at a time --- its texture is made, but the handle shows it
/// only when the last piece is in, so no picture is ever part of a change.
fn fill(
    taken: &mut [Change],
    options: FillOptions,
    stream: &mut super::Stream,
    allowance: Option<crate::larp_drain::Slot>,
    room: u64,
) -> Made {
    let FillOptions { in_place, keep_complete, match_mip_extent, cap } = options;
    let mut made = Made::default();
    let mut bytes = 0u64;
    let making = std::time::Instant::now();
    for c in taken.iter_mut() {
        if c.into.is_some() {
            // A change the drain before this one stopped at a piece of: its
            // texture is made, and what is left of its levels is the upload
            // lane's. It is never put back with the changes that wait --- its
            // texture and the piece it got to are with it --- and its bytes are
            // charged, so the frames it takes do not also make new textures
            // behind it.
            made.handled += 1;
            if let Some(layout) = c.layout.clone() {
                let (from, to) = c.levels;
                bytes += levels_bytes(&layout, c.first + from, c.first + to, c.slices);
            }
            continue;
        }
        // A frame with a backlog always makes its first change, whatever the
        // budget says: the frame's allowance is opened before the take and may
        // be gone by now, and a drain that stopped before its first change would
        // leave the backlog where it is for the frame after, and the one after
        // that. The bytes are the frame's room ([`crate::larp_drain::room`]) as
        // well as the burst's ([`DRAIN_BYTES`]): a change's cost is its levels
        // detiled, and the room is what a frame may pay of it.
        if made.handled > 0
            && (bytes >= room || crate::larp_drain::stops(bytes, DRAIN_BYTES, allowance, std::time::Instant::now()))
        {
            c.deferred = true;
            made.left.push((c.handle, c.first));
            continue;
        }
        made.handled += 1;
        let Some(layout) = c.layout.clone() else { continue };
        let slices = c.slices;
        let kept = c.kept.clone();
        // A handle's texture, made once, takes the new levels as they come;
        // one of another shape is replaced as before.
        let reuse = if in_place {
            kept.clone().filter(|t| takes_in_place(t, &c.desc, c.first, match_mip_extent))
        } else {
            None
        };
        if let Some(t) = reuse {
            // Title levels this change adds; the texture's own are those less
            // its first, which is the title level its level 0 is.
            let Some((from, to)) = crate::larp_mips::levels_to_upload(c.first, t.loaded_from()) else {
                continue;
            };
            if keep_complete && c.tiled.is_none() {
                continue;
            }
            bytes += levels_bytes(&layout, from, to, slices);
            c.levels = crate::larp_mips::own_levels(from, to, t.first_mip());
            c.into = Some(Fit::Kept(t));
            continue;
        }
        let mips = crate::resource::mip_count(&c.desc);
        if c.first >= mips {
            tracing::debug!(handle = format_args!("{:#x}", c.handle), first = c.first, "larp mips: no Metal texture for a change");
            continue;
        }
        let (from, levels, grow) = match (&kept, in_place) {
            (None, true) => {
                // Its first change: the levels it brings, and the headroom the
                // cap allows finer than them, so a later change fills this
                // texture instead of making another one.
                let from = crate::larp_mips::chain_floor(c.first, mips, cap, |level| {
                    levels_bytes(&layout, level, level + 1, slices)
                });
                let levels = crate::larp_mips::own_levels(c.first, mips, from);
                (from, levels, false)
            }
            _ => {
                // Upload finer levels and copy the levels already shown.
                let new_to = match &kept {
                    Some(o) if match_mip_extent => o.loaded_from().max(o.first_mip()).saturating_sub(c.first),
                    Some(o) if o.first_mip() > c.first => o.first_mip() - c.first,
                    Some(_) => 0,
                    None => mips - c.first,
                };
                // A change finer than the texture was allocated for grows it:
                // same shape, so its slots keep their picture.
                let grow = in_place && kept.as_ref().is_some_and(|o| same_shape(o, &c.desc, match_mip_extent));
                (c.first, (0, new_to), grow)
            }
        };
        // Keep the displayed texture if the update needs staging that is
        // no longer available. A discarded update needs no Metal allocation.
        if c.tiled.is_none() && levels.1 > levels.0 {
            tracing::debug!(handle = format_args!("{:#x}", c.handle), "larp mips: a change with no bytes to upload");
            continue;
        }
        let loaded_from = if in_place { c.first } else { 0 };
        let Some(t) = external_texture_chain(c.handle as usize, &c.desc, from, loaded_from) else {
            tracing::debug!(handle = format_args!("{:#x}", c.handle), first = c.first, "larp mips: no Metal texture for a change");
            continue;
        };
        // What this change detiles: the levels it brings, which is what the
        // frame's room ([`crate::larp_drain::room`]) is spent on and what
        // `drain_max_mib` prints.
        bytes += levels_bytes(&layout, from + levels.0, from + levels.1, slices);
        c.levels = levels;
        c.grow = grow;
        c.from = kept;
        c.into = Some(Fit::Made(Box::new(t)));
    }
    // One staging batch for every texture of this drain.
    made.parts.make = making.elapsed().as_micros() as u64;
    let uploading = std::time::Instant::now();
    let mut items: Vec<ExternalUpload<'_>> = Vec::new();
    let mut item_of: Vec<usize> = Vec::new();
    for (index, c) in taken.iter().enumerate() {
        if c.levels.1 <= c.levels.0 {
            continue;
        }
        let texture = match c.into.as_ref() {
            Some(Fit::Kept(t)) => t.as_ref(),
            Some(Fit::Made(t)) => t.as_ref(),
            None => continue,
        };
        let (Some(layout), Some(tiled)) = (c.layout.as_deref(), c.tiled.as_deref()) else { continue };
        items.push(ExternalUpload { texture, layout, tiled, slices: c.slices, levels: c.levels, at: c.at });
        item_of.push(index);
    }
    let (st, progress, detiled) = upload_externals(&items, stream, room);
    drop(items);
    // What went, and where each change stopped: one whose pieces are not all in
    // is not installed, and is the frames after's work.
    for (k, ran) in progress.into_iter().enumerate() {
        let c = &mut taken[item_of[k]];
        if keep_complete && ran.failed {
            // A replacement with missing rows must never become the visible
            // texture. The current stream may still reference it until its
            // submission finishes.
            if let Some(Fit::Made(t)) = c.into.take() {
                made.retired.push((Arc::new(*t), Slots::Leave));
            }
            c.incomplete = false;
            tracing::debug!(handle = c.handle, "larp mips: preserving the texture after an incomplete upload");
            continue;
        }
        c.at = ran.at;
        c.incomplete = !ran.complete;
    }
    made.staging.extend(st);
    made.detiled = detiled;
    made.parts.upload = uploading.elapsed().as_micros() as u64;
    let copying = std::time::Instant::now();
    for c in taken.iter_mut() {
        // A change whose levels are not all in is not shown yet: the kept levels
        // of a remade texture are copied on the frame that completes it.
        if c.incomplete {
            continue;
        }
        match c.into.as_mut() {
            Some(Fit::Kept(t)) => {
                t.note_loaded_from(c.first);
                IN_PLACE.fetch_add(u64::from(c.levels.1 - c.levels.0), Ordering::Relaxed);
                made.requeued.push(t.clone());
            }
            Some(Fit::Made(t)) => {
                if let Some(old) = &c.from {
                    // Allocated headroom has no pixels to preserve. This also
                    // keeps the copy from overwriting fresh uploads to those levels.
                    let from = if match_mip_extent { c.first.max(old.loaded_from()) } else { c.first };
                    copy_external_levels(old, t, from, c.slices, stream);
                    REMAKES.fetch_add(1, Ordering::Relaxed);
                }
                MADE.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
    }
    made.parts.copy = copying.elapsed().as_micros() as u64;
    made
}

/// Records what the fill made in the handles it made it for, under the handle
/// state again ([`crate::larp_fill::fill`]'s last step).
fn install(s: &mut State, taken: &mut Vec<Change>, made: &mut Made, started: std::time::Instant, take_us: u64) {
    made.parts.take = take_us;
    for c in taken.drain(..) {
        made.waits.push(c.waited);
        let Some(h) = s.handles.get_mut(&c.handle) else {
            // The handle went while the fill ran with the state released: the
            // title released the texture it was placed at
            // ([`loaded_texture_released`]). The texture this drain made for it
            // is no one's, so it goes back and its bytes with it, instead of
            // staying counted in `texture_mib` for the rest of the run.
            if let Some(Fit::Made(t)) = c.into {
                made.retired.push((Arc::new(*t), Slots::Leave));
            }
            continue;
        };
        if c.incomplete {
            // The drain stopped at a piece of this change: its texture is made
            // and not shown, its bytes are still the change's, and the drain
            // after this one goes on from `c.at`. The handle goes on showing the
            // texture it showed before --- which is why a texture is never
            // half: only a whole one is ever put in a handle's place.
            s.partial.push(c);
            continue;
        }
        // The title reads this handle's bytes on the CPU, or holds them whole in
        // title memory: they are copied, not moved, and stay where the fill found
        // them.
        let held = h.cpu_read || s.loaded.contains(&c.handle);
        if c.into.is_none() {
            // Restore `c.tiled` ONLY when the budget bound deferred this change
            // to `made.left` for the next drain. Changes skipped permanently
            // (`layout == None`, `levels_to_upload == None`, or failed texture
            // creation) are not re-queued, so putting their bytes back into
            // `h.staging` orphans the `Vec<u8>` until handle release.
            if c.deferred && !held && h.staging.is_none() {
                h.staging = c.tiled;
            }
            continue;
        }
        if let Some(Fit::Made(t)) = c.into {
            let fresh = Arc::new(*t);
            if let Some(old) = h.shown.replace(fresh) {
                made.retired.push((old, if c.grow { Slots::Keep } else { Slots::Strip }));
            }
        }
        // Its bytes are the texture's now, and the take already had them out of
        // the handle. What is in `staging` here landed while the fill ran, and it
        // is the next change's: clearing it would drop the bytes that change is
        // made of, which is how a handle came to show a texture with nothing in
        // it (`n-warm`, `n-a`, `n-e`).
    }
    // The changes the byte bound left behind are older than any that completed
    // while the fill ran (`landed` on the pager's thread): the state was not
    // held across it, so `ready` holds those now and they go after.
    let mut ready = std::mem::take(&mut made.left);
    ready.append(&mut s.ready);
    s.ready = ready;
    // The textures the take and this install stopped using: retired by the drain
    // with no lock of ours held (`retire` resolves the slots that show one, and
    // that takes this state).
    made.retired.extend(s.retired.drain(..).map(|t| (t, Slots::Leave)));
    // The drain's own time, and the line's numbers when it is due: taken here,
    // under the state, and counted and printed after it is released (`count`,
    // `report`).
    made.elapsed = started.elapsed();
    made.numbers = snapshot_report(s);
}

/// The drain that just ran into the window's counters, before the line that
/// may follow it: the longest one keeps its split and its texels beside its
/// time, so the line's `drain_max_ms` says what that time went on.
fn count(made: &Made) {
    let mut worst = WORST.lock().unwrap_or_else(|e| e.into_inner());
    worst.note(made.elapsed.as_nanos() as u64, made.handled, made.detiled, made.parts);
    let mut waits = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    for frames in &made.waits {
        waits.note(*frames);
    }
}

/// What the port's 5 s line says of the handle state, read under it: the line
/// itself asks the pager, which holds its state across a `BUILDING.write`, so
/// the line is printed with no lock of ours held ([`emit_report`]).
struct ReportSnapshot {
    /// Frames since the last line, as the pager's per-frame rates are read.
    frames: f64,
    handles: usize,
    loaded: usize,
    waiting: usize,
    staging_mib: usize,
    staging_loaded_mib: usize,
    staging_streamed_mib: usize,
    /// Changes a drain stopped at a piece of: their texture is made and the
    /// frames after upload the rest of their levels.
    partial: usize,
    /// Bytes of the textures held for loaded handles: the ones a title's
    /// texture release takes away ([`loaded_release`]).
    loaded_texture_mib: usize,
    coarse_handles: usize,
    read_buffers: usize,
}

/// The 5 s line's numbers, when it is due, read under the handle state: the
/// line counts the drain it is taken in.
fn snapshot_report(s: &State) -> Option<ReportSnapshot> {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return None;
    }
    let frames = last.map_or(150.0, |t| (t.elapsed().as_secs_f64() * 30.0).max(1.0));
    *last = Some(std::time::Instant::now());
    let mut staging_loaded_bytes = 0usize;
    let mut staging_streamed_bytes = 0usize;
    for (handle, h) in &s.handles {
        let len = h.staging.as_ref().map_or(0, Vec::len);
        if s.loaded.contains(handle) {
            staging_loaded_bytes += len;
        } else {
            staging_streamed_bytes += len;
        }
    }
    let staging_mib = (staging_loaded_bytes + staging_streamed_bytes) >> 20;
    let staging_loaded_mib = staging_loaded_bytes >> 20;
    let staging_streamed_mib = staging_streamed_bytes >> 20;
    // The loaded handles' textures: a resource placed whole in title memory has
    // one of ours as well, and the title's release of that resource is what may
    // take it away (`loaded_texture_released`).
    let loaded_texture_mib: usize = s
        .handles
        .iter()
        .filter(|(handle, _)| s.loaded.contains(handle))
        .filter_map(|(_, h)| h.shown.as_ref().map(|t| t.footprint_bytes()))
        .sum::<u64>() as usize
        >> 20;
    // Handles whose texture holds none of title level 0: the sets a hair card
    // is drawn from. A coarse ask that lands on one of these stays coarse until
    // the title asks for a finer set, so this says whether the state is
    // permanent or a moment (0 when the texture is fine).
    let coarse_handles = s
        .handles
        .values()
        .filter(|h| h.shown.as_ref().is_some_and(|t| t.first_mip() != 0 || t.loaded_from() != 0))
        .count();
    Some(ReportSnapshot {
        frames,
        handles: s.handles.len(),
        loaded: s.loaded.len(),
        waiting: s.ready.len(),
        partial: s.partial.len(),
        staging_mib,
        staging_loaded_mib,
        staging_streamed_mib,
        loaded_texture_mib,
        coarse_handles,
        read_buffers: s.mips.open_buffers(),
    })
}

/// A line every 5 s while the port runs, with no lock of ours held.
fn emit_report(n: ReportSnapshot) {
    let ReportSnapshot {
        frames,
        handles,
        loaded,
        waiting,
        partial,
        staging_mib,
        staging_loaded_mib,
        staging_streamed_mib,
        loaded_texture_mib,
        coarse_handles,
        read_buffers,
    } = n;
    // The allocator of streamed memory's line beside it (larp's pager):
    // hand-outs, refusals for the budget or the arena, the title's counter.
    // It takes the pager's state, and the pager takes the memory table's build
    // lock for write while it holds it, so the handle state may not be held
    // here.
    crate::larp_pager::line(frames);
    crate::larp_pager::sweep();
    // The window's drains, and its longest one with them: this line is the
    // drain that prints it, counted by `count` before `emit_report` was called.
    let worst = WORST.lock().unwrap_or_else(|e| e.into_inner()).take();
    // The window's waits for a hand-over: the changes it took, the middle
    // one's wait and the longest, in frames.
    let waits = WAITS.lock().unwrap_or_else(|e| e.into_inner()).take();
    tracing::info!(
        handles,
        loaded,
        waiting,
        drains = worst.drains,
        drain_max_jobs = worst.jobs,
        drain_max_ms = format_args!("{:.2}", worst.max_ms()),
        drain_max_mib = format_args!("{:.2}", worst.max_mib()),
        drain_parts_ms = worst.parts.ms(),
        drain_budget_ms = format_args!("{:.2}", drain_ms().as_secs_f64() * 1e3),
        drain_room_mib = format_args!("{:.2}", crate::larp_drain::room(drain_ms()) as f64 / 1048576.0),
        drain_partial = partial,
        ready_waits = waits.taken,
        ready_wait_med = waits.med(),
        ready_wait_max = waits.max,
        stream_ahead = u8::from(stream_ahead()),
        drains_ahead = AHEAD.swap(0, Ordering::Relaxed),
        drain_ahead_ms = format_args!("{:.2}", AHEAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6),
        burst_fix = u8::from(burst_fix()),
        read_buffers,
        reads_opened = crate::larp_mips::take_reads_opened(),
        reads_unrouted = UNROUTED.swap(0, Ordering::Relaxed),
        asks_fine = ASKS_FINE.swap(0, Ordering::Relaxed),
        asks_coarse = ASKS_COARSE.swap(0, Ordering::Relaxed),
        asks_none = ASKS_NONE.swap(0, Ordering::Relaxed),
        coarse_handles,
        hair_fix = u8::from(crate::larp_mips::fix()),
        textures_made = MADE.load(Ordering::Relaxed),
        remakes = REMAKES.load(Ordering::Relaxed),
        hand_outs = HAND_OUTS.load(Ordering::Relaxed),
        levels_in_place = IN_PLACE.load(Ordering::Relaxed),
        superseded = SUPERSEDED.load(Ordering::Relaxed),
        slots_stripped = STRIPPED.swap(0, Ordering::Relaxed),
        slots_lingered = LINGERED.swap(0, Ordering::Relaxed),
        texture_mib = super::texture::EXTERNAL_BYTES.load(Ordering::Relaxed) >> 20,
        loaded_texture_mib,
        loaded_named = LOADED_NAMED.load(Ordering::Relaxed),
        loaded_released = LOADED_RELEASED.load(Ordering::Relaxed),
        loaded_release = u8::from(loaded_release()),
        chain_cap_kib = chain_cap().map_or(-1, |bytes| (bytes >> 10) as i64),
        staging_mib,
        staging_loaded_mib,
        staging_streamed_mib,
        views_shown = VIEWS_SHOWN.swap(0, Ordering::Relaxed),
        views_coarse = VIEWS_COARSE.swap(0, Ordering::Relaxed),
        views_not_yet = VIEWS_NONE.swap(0, Ordering::Relaxed),
        views_unknown_handle = VIEWS_UNKNOWN.load(Ordering::Relaxed),
        views_other_format = VIEWS_FORMAT.load(Ordering::Relaxed),
        loaded_all_zero = LOADED_ZERO.load(Ordering::Relaxed),
        "larp mips (5 s)"
    );
}

/// Whether reads should be made for the handle's open change (larp answers
/// some from textures it kept; this port keeps none).
pub(crate) fn wants_reads(handle: u64) -> bool {
    with(|s| s.handles.contains_key(&handle))
}

/// A handle for a loaded texture: its `size` bytes are whole in title
/// memory at `memory` now, and are copied and uploaded as one change.
pub(crate) fn hand_out_loaded(desc: [u32; 14], memory: usize, size: u64) -> Option<u64> {
    let range = Range { kind: crate::larp_mips::Kind::Whole, desc, first: 0, size, ..Range::default() };
    let handle = hand_out(range)?;
    with(|s| {
        if let Some(h) = s.handles.get_mut(&handle) {
            let mut staging = vec![0u8; h.size];
            let n = (size as usize).min(staging.len());
            // SAFETY: the title's bytes of the texture, whole at `memory` (its caller's contract).
            let bytes = unsafe { std::slice::from_raw_parts(memory as *const u8, n) };
            staging[..n].copy_from_slice(bytes);
            if bytes.iter().all(|&b| b == 0) {
                let z = LOADED_ZERO.fetch_add(1, Ordering::Relaxed);
                if z < 8 {
                    tracing::info!(memory = format_args!("{memory:#x}"), size, "larp mips: a loaded texture's bytes are all zero at its hand-out");
                }
            }
            h.staging = Some(staging);
        }
        s.loaded.insert(handle);
        if let Ok(events) = s.mips.issued(handle) {
            apply(s, events);
        }
    });
    Some(handle)
}

/// Whether `handle` is a loaded texture's.
pub(crate) fn is_loaded(handle: u64) -> bool {
    with(|s| s.loaded.contains(&handle))
}

/// A level of a handle's texture as a plain image, from its staging bytes:
/// (bytes, width, height, depth or slices, bytes of a row of blocks, rows of
/// a slice).
pub(crate) fn level_image(handle: u64, level: u32) -> Option<(Vec<u8>, u32, u32, u32, u32, u32)> {
    with(|s| {
        let h = s.handles.get(&handle)?;
        let layout = h.layout.as_ref()?;
        let Some(staging) = h.staging.as_ref() else {
            tracing::debug!(handle = format_args!("{handle:#x}"), level, "larp mips: a CPU read of a texture whose bytes went to the GPU");
            return None;
        };
        let info = layout.mips.get(level as usize)?;
        let element = layout.desc.element_bytes as usize;
        let row = info.width as usize * element;
        let image = row * info.height as usize;
        let depth = layout.subresource_depth(level);
        let planes = if depth > 1 { depth } else { h.slices };
        let mut out = vec![0u8; image * planes as usize];
        if depth > 1 {
            layout.detile(staging, level, 0, &mut out, row, image).ok()?;
        } else {
            for slice in 0..h.slices {
                let at = slice as usize * image;
                layout.detile(staging, level, slice, &mut out[at..at + image], row, image).ok()?;
            }
        }
        let level_of = |n: u32| (n >> level).max(1);
        Some((out, level_of(h.desc.width as u32), level_of(h.desc.height.max(1)), planes, row as u32, info.height))
    })
}

/// The first `len` bytes of the handle's memory as the title placed them.
pub(crate) fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    with(|s| s.handles.get(&handle).and_then(|h| h.staging.as_ref()).map(|st| st[..len.min(st.len())].to_vec()))
}

static VIEWS_NONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEWS_SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEWS_FORMAT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEWS_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOADED_ZERO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Views of a handle's texture that holds none of title level 0 yet.
static VIEWS_COARSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Level sets the title's residency update asked for, by where they start.
static ASKS_FINE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASKS_COARSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASKS_NONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Reads handed no destination, so not made.
static UNROUTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Diagnostics: a view of `handle` with description `desc` asked for its
/// texture and got `shown`.
pub(crate) fn note_view(handle: u64, desc: &ResourceDesc, shown: Option<&MetalTexture>) {
    let Some(t) = shown else {
        let known = with(|s| s.handles.contains_key(&handle));
        if known {
            VIEWS_NONE.fetch_add(1, Ordering::Relaxed);
        } else {
            let n = VIEWS_UNKNOWN.fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                tracing::info!(handle = format_args!("{handle:#x}"), format = desc.format, "larp mips: a view of a handle not (or no longer) known");
            }
        }
        return;
    };
    VIEWS_SHOWN.fetch_add(1, Ordering::Relaxed);
    // A texture that holds none of title level 0 yet: the view reads the finest
    // level it does hold (`crate::larp_mips::view_levels`), so a card
    // alpha-tested against it is drawn from the average of its coarse ones.
    if t.first_mip() != 0 || t.loaded_from() != 0 {
        VIEWS_COARSE.fetch_add(1, Ordering::Relaxed);
    }
    if desc.format != t.console_format {
        let n = VIEWS_FORMAT.fetch_add(1, Ordering::Relaxed);
        if n < 16 {
            tracing::info!(
                handle = format_args!("{handle:#x}"),
                view_format = desc.format,
                texture_format = t.console_format,
                width = desc.width,
                height = desc.height,
                "larp mips: a view of a handle in another format than its texture"
            );
        }
    }
}

/// The texture the title's views of `handle` show; `None` before its first
/// change is complete.
pub(crate) fn texture(handle: u64) -> Option<Arc<MetalTexture>> {
    with(|s| s.handles.get(&handle).and_then(|h| h.shown.clone()))
}

/// This file's tests drive the one handle state the process has --- `pending`
/// is every handle's backlog, not a test's --- so they run one at a time, and
/// the burst change bound is on as they take the lock.
///
/// [`burst_fix`] caches the process's first read, and [`drain`] is what reads
/// it: a test that drained before setting `MIX_LARP_BURST_FIX` would leave
/// the switch off for every test after it in the same binary, and which test
/// drains first is not something a test can know (libtest orders by name, a
/// filter runs a subset, the default runs several at once). Set here, the
/// switch is on before any test's first drain.
#[cfg(all(test, windows))]
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the lock is held, so no other test here is between setting a
    // switch and reading one.
    unsafe { std::env::set_var("MIX_LARP_BURST_FIX", "1") };
    one
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn a_handles_landed_levels_reach_its_metal_texture_once_its_change_completes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_handles_landed_levels_reach_its_metal_texture_once_its_change_completes: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switch is first read; tests here read it alike.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let res = crate::resource::test_texture_mips(16, 16, 28, 1, 2);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        // SAFETY: a description is 56 bytes, read back as its 14 words.
        let words: [u32; 14] = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let size = layout.size as usize;
        let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size: size as u64, ..Range::default() };
        let handle = hand_out(range).expect("a handle");
        assert!(texture(handle).is_none(), "nothing shown before the change completes");
        let at = read_into(handle, 0, size, 0).expect("a read buffer");
        let tiled: Vec<u8> = (0..size).map(|i| (i * 31 % 251) as u8).collect();
        // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at, size) };
        assert!(is_read_buffer(at as usize, size));
        landed(at as usize, size, true);
        assert!(!pending(), "not issued yet");
        issued(handle);
        assert!(pending());
        let mut stream = super::super::Stream::default();
        let staging = drain(&mut stream, 0);
        assert!(!staging.is_empty(), "levels uploaded");
        let t = texture(handle).expect("shown after the drain");
        assert_eq!((t.width, t.height, t.mips), (16, 16, 2));
        // Level 0 back from the GPU equals the level detiled on the CPU.
        let element = layout.desc.element_bytes as usize;
        let info = &layout.mips[0];
        let row = info.width as usize * element;
        let image = row * info.height as usize;
        let mut expected = vec![0u8; image];
        layout.detile(&tiled, 0, 0, &mut expected, row, image).expect("detiled");
        let buffer = m.new_buffer(image).expect("readback buffer");
        stream.download(t.handle, 0, 0, [0; 3], [16, 16, 1], buffer.handle, 0, row as u64, image as u64);
        let serial = m.submit(&mut stream).expect("submitted");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: the GPU has finished writing the shared buffer.
        let got = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, image) };
        assert_eq!(got, &expected[..]);
        drop(staging);
        release(handle);
        assert!(texture(handle).is_none());
        m.release(buffer.handle);
    }
}

/// The burst the two frozen runs had: a scene's stream-in completes tens of
/// thousands of changes between two drains, and one drain made every one of
/// their textures inside one hold of `STATE`. Needs the bridge, so it runs on
/// the Windows target only; the ready list's own rules (the one-pass dedup and
/// the bound) are tested on the host in [`crate::larp_mips`].
#[cfg(all(test, windows))]
mod burst {
    use super::*;

    /// The handles a scene's stream-in completes at once (`c5-warm` 15,641,
    /// `c5-a` 41,053).
    const HANDLES: usize = 40_000;

    /// The 14 words of a 16 x 16 two-level texture description: one
    /// [`hand_out`] knows the console layout of, small enough that 40,000 of
    /// them are a few MiB of staging.
    pub(super) fn words() -> [u32; 14] {
        // dimension TEXTURE_2D, padding, alignment, width 16, height 16,
        // depth_or_array_size 1 and mip_levels 2, format 28, one sample, no
        // quality, console layout 1, no flags, padding.
        [3, 0, 0, 0, 16, 0, 16, 1 | (2 << 16), 28, 1, 0, 1, 0, 0]
    }

    /// A handle whose change has completed: handed out, read into, landed and
    /// issued, as the title's reads and its residency update do.
    fn a_completed_change(words: [u32; 14], size: u64) -> u64 {
        let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size, ..Range::default() };
        let handle = hand_out(range).expect("a handle");
        let at = read_into(handle, 0, size as usize, 0).expect("a read buffer");
        // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
        unsafe { std::ptr::write_bytes(at, 0x5a, size as usize) };
        landed(at as usize, size as usize, true);
        issued(handle);
        handle
    }

    /// The burst change bound is on before any drain of this binary reads it,
    /// whichever test ran first: [`burst_fix`] caches the process's first read,
    /// so a drain that came before the switch was set leaves it off here, and
    /// the burst test below then measures the unbounded drain.
    #[test]
    fn the_burst_bound_is_on_before_any_drain_reads_it() {
        let _one = one_at_a_time();
        assert!(
            burst_fix(),
            "the burst change bound is off: `burst_fix` caches the process's first read, and a drain \
             read it before this file's tests set `MIX_LARP_BURST_FIX`"
        );
    }

    #[test]
    fn a_scenes_burst_of_handles_is_drained_in_bounded_work() {
        let _one = one_at_a_time();
        // SAFETY: set before the port is first read; nothing else in this
        // binary hands a handle out.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        // The lock above turned the burst change bound on before any drain of
        // this binary read it, whichever test ran first;
        // `the_burst_bound_is_on_before_any_drain_reads_it` is that test.
        assert!(burst_fix());
        let words = words();
        let size = crate::resource::texture_layout(&desc_of(&words))
            .expect("a console layout")
            .planes[0]
            .layout
            .size;
        for _ in 0..HANDLES {
            a_completed_change(words, size);
        }
        assert_eq!(with(|s| s.ready.len()), HANDLES, "every change waits for a drain");

        let mut stream = super::super::Stream::default();
        let started = std::time::Instant::now();
        // No budget: this test is the change bound's.
        let _ = drain_in(&mut stream, 0, std::time::Duration::ZERO);
        let held = started.elapsed();
        assert_eq!(
            with(|s| s.ready.len()),
            HANDLES - crate::larp_mips::BURST_CHANGES,
            "one drain takes the bound's changes and the rest wait for the frames that follow"
        );
        assert!(held < std::time::Duration::from_millis(250), "a drain of the bound took {held:?}");
        // The backlog works off, and no drain goes past the bound.
        let mut frame = 1;
        while pending() {
            let _ = drain_in(&mut stream, frame, std::time::Duration::ZERO);
            frame += 1;
        }
        assert_eq!(with(|s| s.ready.len()), 0, "the rest of the burst drains");
        assert!(
            WORST.lock().unwrap_or_else(|e| e.into_inner()).jobs <= crate::larp_mips::BURST_CHANGES as u64,
            "no drain went past the bound"
        );
    }

    /// The budget's own test, on the drain itself: a burst's changes are made
    /// `MIX_LARP_DRAIN_MS` at a time, each frame pays one frame's work, and
    /// every handle ends up showing a whole texture --- never a half-made one
    /// (a change is made and installed whole, and `texture` shows only
    /// installed ones) and none left behind (`pending` is false at the end).
    #[test]
    fn a_frames_budget_spreads_a_burst_over_frames_and_installs_every_change() {
        let Some(_m) = super::super::metal() else {
            println!("SKIPPED a_frames_budget_spreads_a_burst_over_frames_and_installs_every_change: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switches are first read.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let words = words();
        let size = crate::resource::texture_layout(&desc_of(&words))
            .expect("a console layout")
            .planes[0]
            .layout
            .size;
        const HANDLES: usize = 24;
        let mut handles = Vec::new();
        for _ in 0..HANDLES {
            handles.push(a_completed_change(words, size));
        }
        let mut stream = super::super::Stream::default();
        // A budget below what one change costs --- its room is no bytes at all
        // --- so the drain cannot make them all in one frame whatever the
        // machine: the first frame makes one, and the frame after makes the next.
        let budget = std::time::Duration::from_nanos(1);
        let mut frames = Vec::new();
        while pending() && frames.len() < 1_000 {
            // What is left of the burst: the changes nothing has made yet and
            // the ones a drain stopped at a piece of. A drain takes every change
            // out of the ready list into `partial` on its first frame, so the
            // ready list alone stops moving while the burst is worked off.
            frames.push(with(|s| s.ready.len() + s.partial.len()));
            let _ = drain_in(&mut stream, frames.len() as u64, budget);
        }
        assert!(!pending(), "every change is installed eventually, {HANDLES} handles over {frames:?}");
        assert!(frames.len() > 1, "one frame paid for the whole burst: {frames:?}");
        // No frame leaves more of the burst behind than it found: the budget
        // spreads it, it does not lose a change. A frame may hold the count --- it
        // takes a change out of the ready list a piece at a time (`State::partial`)
        // and the change stays there until its last piece is in --- so the count is
        // what must not grow, and the pipeline drains empty at the end above.
        for pair in frames.windows(2) {
            assert!(pair[1] <= pair[0], "a frame left more work than it found: {frames:?}");
        }
        for h in &handles {
            let t = texture(*h).unwrap_or_else(|| panic!("{h:#x} shows nothing after the frames paid"));
            // The whole change, not part of it: its levels are all there.
            assert_eq!((t.width, t.height, t.mips), (16, 16, 2), "a handle shows a whole texture");
        }
    }

    /// The frames after a bounded one upload the bytes of the change they make:
    /// a change the bound leaves keeps the handle's bytes, and the drain that
    /// makes it next uploads them. Taken again with none (`n-warm`, `n-a`,
    /// `n-e`), it makes a texture with nothing in it and the handle shows that:
    /// a scene's textures as stale copy-heap blocks, as another texture's data,
    /// or as half of each.
    #[test]
    fn the_frames_after_a_bounded_drain_upload_bytes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED the_frames_after_a_bounded_drain_upload_bytes: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switches are first read.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let words = words();
        let layout = crate::resource::texture_layout(&desc_of(&words)).expect("a console layout").planes[0].layout.clone();
        let size = layout.size as usize;
        const HANDLES: u64 = 8;
        let mut handles = Vec::new();
        for index in 0..HANDLES {
            let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size: size as u64, ..Range::default() };
            let handle = hand_out(range).expect("a handle");
            let at = read_into(handle, 0, size, 0).expect("a read buffer");
            // A pattern of its own per handle, so a texture made from another
            // handle's bytes, or from the copy heap, cannot pass.
            let tiled: Vec<u8> = (0..size).map(|i| ((i * 31 + index as usize * 7) % 251) as u8).collect();
            // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
            unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at, size) };
            landed(at as usize, size, true);
            issued(handle);
            handles.push((handle, tiled));
        }
        let mut stream = super::super::Stream::default();
        // The staging of every drain, held until the stream is submitted: its
        // buffers are the uploads recorded in `stream`.
        let mut held = Vec::new();
        // Gone the moment the frame's allowance is opened, so a frame makes its
        // first change and leaves the rest whatever the machine is doing.
        let budget = std::time::Duration::from_nanos(1);
        let mut frames = 0;
        while pending() && frames < 1_000 {
            frames += 1;
            let staged = drain_in(&mut stream, frames, budget);
            assert!(!staged.is_empty(), "frame {frames} made a change and uploaded none of its bytes");
            held.extend(staged);
            // What it left keeps the handle's bytes for the frame after.
            let lost = with(|s| {
                s.ready
                    .iter()
                    .filter(|(handle, _)| {
                        s.handles
                            .get(handle)
                            .is_some_and(|h| h.staging.is_none() && !h.cpu_read && !s.loaded.contains(handle))
                    })
                    .map(|(handle, _)| *handle)
                    .collect::<Vec<_>>()
            });
            assert!(lost.is_empty(), "the changes frame {frames} left kept no bytes: {lost:x?}");
        }
        assert!(!pending(), "every change is installed, in {frames} frames");
        assert!(frames > 1, "one frame paid for the whole burst");
        // Every handle shows the bytes its own change landed, level 0 read back
        // from the GPU: the frames after the bound uploaded them.
        let element = layout.desc.element_bytes as usize;
        let info = &layout.mips[0];
        let row = info.width as usize * element;
        let image = row * info.height as usize;
        let mut buffers = Vec::new();
        for (handle, _) in &handles {
            let t = texture(*handle).unwrap_or_else(|| panic!("{handle:#x} shows nothing"));
            let buffer = m.new_buffer(image).expect("readback buffer");
            stream.download(t.handle, 0, 0, [0; 3], [16, 16, 1], buffer.handle, 0, row as u64, image as u64);
            buffers.push(buffer);
        }
        let serial = m.submit(&mut stream).expect("submitted");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for ((handle, tiled), buffer) in handles.iter().zip(&buffers) {
            let mut expected = vec![0u8; image];
            layout.detile(tiled, 0, 0, &mut expected, row, image).expect("detiled");
            // SAFETY: the GPU has finished writing the shared buffer.
            let got = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, image) };
            assert_eq!(got, &expected[..], "{handle:#x} shows bytes its own change did not bring");
        }
        drop(held);
        for buffer in &buffers {
            m.release(buffer.handle);
        }
    }

    /// The drain's room, on the drain itself: a change whose levels do not fit
    /// one frame's bytes is uploaded a piece a frame, and the handle shows it
    /// --- all of it, and its own bytes --- only when the last piece is in. Both
    /// levels are read back from the GPU and compared with the change's own
    /// bytes, so a texture made from another change's data, from the copy heap,
    /// or half of it (the `n-warm`, `n-a`, `n-e` corruption) cannot pass.
    #[test]
    fn a_change_uploaded_a_piece_a_frame_is_shown_whole_and_holds_its_own_bytes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_change_uploaded_a_piece_a_frame_is_shown_whole_and_holds_its_own_bytes: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switches are first read.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let words = words();
        let layout = crate::resource::texture_layout(&desc_of(&words)).expect("a console layout").planes[0].layout.clone();
        let size = layout.size as usize;
        let element = layout.desc.element_bytes as usize;
        // A pattern of its own per handle, so a texture made from another
        // change's bytes cannot pass.
        const HANDLES: u64 = 3;
        let mut handles = Vec::new();
        for index in 0..HANDLES {
            let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size: size as u64, ..Range::default() };
            let handle = hand_out(range).expect("a handle");
            let at = read_into(handle, 0, size, 0).expect("a read buffer");
            let tiled: Vec<u8> = (0..size).map(|i| ((i * 31 + index as usize * 7) % 251) as u8).collect();
            // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
            unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at, size) };
            landed(at as usize, size, true);
            issued(handle);
            handles.push((handle, tiled));
        }
        let mut stream = super::super::Stream::default();
        // No room at all (a budget under a microsecond): a frame takes one piece
        // of one change, and the rest of the change waits for the frame after.
        let budget = std::time::Duration::from_nanos(1);
        let mut held = Vec::new();
        let mut drains = 0;
        while pending() && drains < 1_000 {
            drains += 1;
            let staged = drain_in(&mut stream, drains, budget);
            held.extend(staged);
            // A handle whose change is not all in shows the texture it showed
            // before --- nothing --- and never a part-uploaded one.
            let half = with(|s| {
                s.handles
                    .iter()
                    .filter(|(handle, h)| s.partial.iter().any(|c| c.handle == **handle) && h.shown.is_some())
                    .map(|(handle, _)| *handle)
                    .collect::<Vec<_>>()
            });
            assert!(half.is_empty(), "drain {drains} showed a texture its change is not all in: {half:x?}");
        }
        assert!(!pending(), "every change is installed, in {drains} drains");
        assert!(drains > HANDLES, "{HANDLES} changes of two levels each took {drains} drains: none was split");
        // Every handle shows its own bytes, on level 0 and on the level the
        // frame after it completed.
        let mut buffers = Vec::new();
        for (handle, _) in &handles {
            let t = texture(*handle).unwrap_or_else(|| panic!("{handle:#x} shows nothing"));
            assert_eq!((t.width, t.height, t.mips), (16, 16, 2), "a handle shows a whole texture");
            for level in 0..2u32 {
                let info = &layout.mips[level as usize];
                let row = info.width as usize * element;
                let image = row * info.height as usize;
                let buffer = m.new_buffer(image).expect("readback buffer");
                stream.download(
                    t.handle,
                    level,
                    0,
                    [0; 3],
                    [info.width.max(1), info.height.max(1), 1],
                    buffer.handle,
                    0,
                    row as u64,
                    image as u64,
                );
                buffers.push((*handle, level, buffer, row, image));
            }
        }
        let serial = m.submit(&mut stream).expect("submitted");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for (handle, level, buffer, row, image) in &buffers {
            let (_, tiled) = handles.iter().find(|(h, _)| h == handle).expect("a handle");
            let mut expected = vec![0u8; *image];
            layout.detile(tiled, *level, 0, &mut expected, *row, *image).expect("detiled");
            // SAFETY: the GPU has finished writing the shared buffer.
            let got = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, *image) };
            assert_eq!(got, &expected[..], "{handle:#x} level {level} shows bytes its own change did not bring");
        }
        drop(held);
        for (_, _, buffer, _, _) in &buffers {
            m.release(buffer.handle);
        }
    }

    /// A change a drain stopped at a piece of is the oldest a handle has: when a
    /// newer change of the same handle completes, the next take drops the
    /// partial one and the handle shows the newer change's bytes, whole. Two
    /// changes of one handle in flight at once is how a texture came to be made
    /// for a handle whose bytes had gone (`n-warm`, `n-a`, `n-e`): the partial
    /// one holds those bytes, and the texture the newer one is made in would be
    /// uploaded from nothing.
    #[test]
    fn a_newer_change_of_a_handle_drops_the_partial_one_and_shows_its_own_bytes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_newer_change_of_a_handle_drops_the_partial_one_and_shows_its_own_bytes: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switches are first read.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let words = words();
        let layout = crate::resource::texture_layout(&desc_of(&words)).expect("a console layout").planes[0].layout.clone();
        let size = layout.size as usize;
        let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size: size as u64, ..Range::default() };
        let handle = hand_out(range).expect("a handle");
        let mut stream = super::super::Stream::default();
        // The staging of every drain, held until the stream is submitted.
        let mut held = Vec::new();
        // A pattern per change, so a texture made of the other change's bytes, of
        // half of each, or of the copy heap cannot pass.
        let older: Vec<u8> = (0..size).map(|i| (i * 29 % 241) as u8).collect();
        let newer: Vec<u8> = (0..size).map(|i| ((i * 53 + 7) % 251) as u8).collect();
        let at = read_into(handle, 0, size, 0).expect("a read buffer");
        // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
        unsafe { std::ptr::copy_nonoverlapping(older.as_ptr(), at, size) };
        landed(at as usize, size, true);
        issued(handle);
        // A frame with no room: one piece of the change, and the handle shows
        // nothing of it.
        let budget = std::time::Duration::from_nanos(1);
        held.extend(drain_in(&mut stream, 1, budget));
        assert_eq!(with(|s| s.partial.len()), 1, "the change is a piece of the way in");
        assert!(texture(handle).is_none(), "a change stopped at a piece is not shown");
        // The handle's newer change: the title opens one for its levels and
        // reads into it, and it completes.
        assert!(set_levels(handle, 0), "a change for the newer levels");
        let at = read_into(handle, 0, size, 0).expect("a read buffer for the newer change");
        // SAFETY: the read buffer's own `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(newer.as_ptr(), at, size) };
        landed(at as usize, size, true);
        issued(handle);
        let mut drains = 1;
        while pending() && drains < 1_000 {
            drains += 1;
            held.extend(drain_in(&mut stream, drains, budget));
        }
        assert!(!pending(), "every change is installed, in {drains} drains");
        assert_eq!(with(|s| s.partial.len()), 0, "the partial change went with the newer one");
        // What the handle shows is the newer change's bytes, its levels both, read
        // back from the GPU: none of the older change's, and none of the copy
        // heap's.
        let t = texture(handle).expect("the newer change is shown");
        assert_eq!((t.width, t.height, t.mips), (16, 16, 2), "a handle shows a whole texture");
        let element = layout.desc.element_bytes as usize;
        let mut buffers = Vec::new();
        for level in 0..2u32 {
            let info = &layout.mips[level as usize];
            let row = info.width as usize * element;
            let image = row * info.height as usize;
            let buffer = m.new_buffer(image).expect("readback buffer");
            stream.download(
                t.handle,
                level,
                0,
                [0; 3],
                [info.width.max(1), info.height.max(1), 1],
                buffer.handle,
                0,
                row as u64,
                image as u64,
            );
            buffers.push((level, buffer, row, image));
        }
        let serial = m.submit(&mut stream).expect("submitted");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for (level, buffer, row, image) in &buffers {
            let mut expected = vec![0u8; *image];
            layout.detile(&newer, *level, 0, &mut expected, *row, *image).expect("detiled");
            // SAFETY: the GPU has finished writing the shared buffer.
            let got = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, *image) };
            assert_eq!(got, &expected[..], "{handle:#x} level {level} shows bytes the older change brought");
        }
        drop(held);
        for (_, buffer, _, _) in &buffers {
            m.release(buffer.handle);
        }
    }
}

/// A loaded texture's handle goes with the texture that was placed at it, and
/// its Metal texture with the handle ([`loaded_texture_released`]): the bytes
/// the copy heap held come back and nothing shows the handle again. Needs the
/// bridge; the rule itself is tested on the host in [`crate::larp_mips`].
#[cfg(all(test, windows))]
mod loaded {
    use super::*;

    #[test]
    fn a_released_textures_loaded_handle_takes_its_metal_texture_with_it() {
        let Some(_m) = super::super::metal() else {
            println!("SKIPPED a_released_textures_loaded_handle_takes_its_metal_texture_with_it: no Metal bridge");
            return;
        };
        let _one = one_at_a_time();
        // SAFETY: set before the switches are first read; nothing else in this
        // binary hands a handle out by now.
        unsafe { std::env::set_var("MIX_LARP_MIPS", "1") };
        let words = super::burst::words();
        let layout = crate::resource::texture_layout(&desc_of(&words)).expect("a console layout").planes[0].layout.clone();
        let size = layout.size as usize;
        // The title's bytes of the texture, whole at its memory at the hand-out.
        let tiled: Vec<u8> = (0..size).map(|i| (i * 37 % 251) as u8).collect();
        let handle = hand_out_loaded(words, tiled.as_ptr() as usize, size as u64).expect("a handle");
        assert!(is_loaded(handle));
        let mut stream = super::super::Stream::default();
        let staging = drain(&mut stream, 0);
        let shown = texture(handle).expect("the loaded handle shows its texture");
        let bytes = shown.footprint_bytes();
        assert!(bytes > 0, "a texture of its own");
        let before = super::super::texture::EXTERNAL_BYTES.load(Ordering::Acquire);
        // The texture the title placed at the handle is released: the handle
        // goes with it.
        assert_eq!(loaded_texture_released(handle, 0), Some(handle));
        assert!(!is_loaded(handle), "the handle went with its texture");
        assert!(texture(handle).is_none(), "nothing shows it any more");
        assert!(super::super::texture::EXTERNAL_BYTES.load(Ordering::Acquire) + bytes <= before, "its bytes went back");
        // ... and its staging with it, so a CPU read of it finds nothing.
        assert!(memory_start(handle, 8).is_none());
        drop(staging);
    }
}

#[cfg(test)]
mod staging_tests {
    use super::*;

    fn test_handle(layout: Option<Arc<mix_formats::texture::Layout>>, staging: Vec<u8>) -> Handle {
        Handle {
            desc: desc_of(&[0; 14]),
            layout,
            slices: 1,
            size: staging.len(),
            staging: Some(staging),
            cpu_read: false,
            shown: None,
        }
    }

    #[test]
    fn a_reduced_mip_allocation_keeps_its_texels_when_reused_or_grown() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_reduced_mip_allocation_keeps_its_texels_when_reused_or_grown: no Metal bridge");
            return;
        };
        let mut words = burst::words();
        words[7] = 1 | (3 << 16);
        let desc = desc_of(&words);
        let layout = Arc::new(crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone());
        let options = FillOptions {
            in_place: true,
            keep_complete: true,
            match_mip_extent: true,
            cap: levels_bytes(&layout, 1, 3, 1),
        };
        let size = layout.size as usize;
        for first in [1, 0] {
            let handle = 0x1001;
            let mut state = State::default();
            state.handles.insert(handle, Handle {
                desc, layout: Some(layout.clone()), slices: 1, size, staging: Some(vec![0x2e; size]),
                cpu_read: false, shown: None,
            });
            state.ready.push((handle, 2));
            let mut stream = super::super::Stream::default();
            let mut taken = take(&mut state, usize::MAX);
            let mut initial = fill(&mut taken, options, &mut stream, None, u64::MAX);
            install(&mut state, &mut taken, &mut initial, std::time::Instant::now(), 0);
            let old = state.handles[&handle].shown.clone().expect("coarse texture");
            assert_eq!((old.first_mip(), old.loaded_from()), (1, 2), "level one is allocated headroom");

            state.handles.get_mut(&handle).unwrap().staging = Some(vec![0x6d; size]);
            state.ready.push((handle, first));
            let mut taken = take(&mut state, usize::MAX);
            let mut update = fill(&mut taken, options, &mut stream, None, u64::MAX);
            install(&mut state, &mut taken, &mut update, std::time::Instant::now(), 0);
            let shown = state.handles[&handle].shown.as_ref().expect("updated texture");
            assert_eq!(shown.first_mip(), first);
            assert_eq!(shown.loaded_from(), first);
            assert_eq!(Arc::ptr_eq(shown, &old), first == 1, "reuse only when the level is allocated");
            assert_eq!(update.retired.len(), usize::from(first == 0));
            if first == 0 {
                assert!(matches!(update.retired[0].1, Slots::Keep), "reuse the old slots until they switch");
            }

            let mut readbacks = Vec::new();
            for title_level in first..3 {
                let mip = &layout.mips[title_level as usize];
                let row = u64::from(mip.width) * 4;
                let bytes = row * u64::from(mip.height);
                let buffer = m.new_buffer(bytes as usize).expect("readback buffer");
                stream.download(shown.handle, title_level - first, 0, [0; 3], [mip.width, mip.height, 1],
                    buffer.handle, 0, row, bytes);
                readbacks.push((buffer, bytes as usize, if title_level == 2 { 0x2e } else { 0x6d }));
            }
            let serial = m.submit(&mut stream).expect("submitted");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            for (buffer, bytes, expected) in readbacks {
                // SAFETY: the GPU has finished writing the shared buffer.
                let got = unsafe { std::slice::from_raw_parts(buffer.cpu as *const u8, bytes) };
                assert!(got.iter().all(|&byte| byte == expected), "transition to level {first}, expected {expected:#x}");
                m.release(buffer.handle);
            }
            for (texture, slots) in update.retired {
                retire(texture, slots);
            }
            drop(old);
            let shown = state.handles.remove(&handle).unwrap().shown.unwrap();
            retire(shown, Slots::Leave);
        }
    }

    #[test]
    fn a_change_without_required_staging_never_allocates_a_texture() {
        if super::super::metal().is_none() {
            println!("SKIPPED a_change_without_required_staging_never_allocates_a_texture: no Metal bridge");
            return;
        }
        let handle = 0x1001;
        let desc = desc_of(&burst::words());
        let layout = Arc::new(crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone());
        let original = Arc::new(external_texture_chain(handle as usize, &desc, 1, 1).expect("coarse texture"));
        for in_place in [false, true] {
            for shown in [None, Some(original.clone())] {
                let mut state = State::default();
                state.handles.insert(handle, Handle {
                    desc, layout: Some(layout.clone()), slices: 1, size: layout.size as usize,
                    staging: None, cpu_read: false, shown: shown.clone(),
                });
                state.ready.push((handle, 0));
                let mut taken = take(&mut state, usize::MAX);
                let mut stream = super::super::Stream::default();
                let options = FillOptions { in_place, ..FillOptions::default() };
                let mut made = fill(&mut taken, options, &mut stream, None, u64::MAX);
                assert!(made.retired.is_empty(), "a texture was allocated and then discarded");
                install(&mut state, &mut taken, &mut made, std::time::Instant::now(), 0);
                assert_eq!(
                    state.handles[&handle].shown.as_ref().map(|t| t.handle), shown.as_ref().map(|t| t.handle),
                    "the handle keeps its original visible texture",
                );
            }
        }
        retire(original, Slots::Leave);
    }

    #[test]
    fn a_replacement_with_missing_texture_bytes_keeps_the_displayed_mip() {
        if super::super::metal().is_none() {
            println!("SKIPPED a_replacement_with_missing_texture_bytes_keeps_the_displayed_mip: no Metal bridge");
            return;
        }
        let handle = 0x1001;
        let desc = desc_of(&burst::words());
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let original = Arc::new(external_texture_chain(handle as usize, &desc, 1, 1).expect("coarse texture"));
        let mut state = State::default();
        state.handles.insert(handle, Handle {
            desc,
            layout: Some(Arc::new(layout)),
            slices: 1,
            size: 1,
            staging: Some(vec![0; 1]),
            cpu_read: false,
            shown: Some(original.clone()),
        });
        state.ready.push((handle, 0));
        let mut taken = take(&mut state, usize::MAX);
        let mut stream = super::super::Stream::default();
        let options = FillOptions { keep_complete: true, ..FillOptions::default() };
        let mut made = fill(&mut taken, options, &mut stream, None, u64::MAX);
        install(&mut state, &mut taken, &mut made, std::time::Instant::now(), 0);
        let shown = state.handles[&handle].shown.as_ref().expect("previous texture");
        assert!(Arc::ptr_eq(shown, &original), "the truncated replacement never became visible");
        assert_eq!(made.retired.len(), 1, "the failed replacement was retired");
        for (texture, slots) in made.retired {
            retire(texture, slots);
        }
        drop(state);
        retire(original, Slots::Leave);
    }

    #[test]
    fn permanent_skip_drops_staging_while_budget_deferral_restores_it() {
        let mut s = State::default();
        let h_perm = 0x1001u64;
        let h_first = 0x1002u64;
        let h_deferred = 0x1003u64;

        // Handle 1 has `layout: None` and no `handled` work needed: `fill` will
        // permanently skip it (`into == None`, `deferred == false`).
        s.handles.insert(h_perm, test_handle(None, vec![0xAA; 4096]));
        // Handle 2 has `layout: None` too so `fill` increments `handled` on it
        // (`handled == 1`) without calling Metal, then handle 3 hits a 0-byte room
        // budget and is marked `deferred = true` into `made.left`.
        s.handles.insert(h_first, test_handle(None, vec![0xBB; 4096]));
        s.handles.insert(h_deferred, test_handle(None, vec![0xCC; 8192]));

        s.ready.push((h_perm, 0));
        s.ready.push((h_first, 0));
        s.ready.push((h_deferred, 0));

        // Take only h_perm on first drain so it is guaranteed permanently skipped with room=1.
        let mut s_single = State::default();
        s_single.handles.insert(h_perm, test_handle(None, vec![0xAA; 4096]));
        s_single.ready.push((h_perm, 0));
        let mut stream = super::super::Stream::default();
        let mut taken = take(&mut s_single, usize::MAX);
        let mut made = fill(&mut taken, FillOptions::default(), &mut stream, None, 1);
        assert!(made.left.is_empty());
        assert!(!taken[0].deferred);
        install(&mut s_single, &mut taken, &mut made, std::time::Instant::now(), 0);
        assert!(
            s_single.handles[&h_perm].staging.is_none(),
            "non-deferred skipped change must not orphan bytes in h.staging"
        );

        // Now verify that when `handled > 0` and room == 0, `c` is marked `deferred = true`
        // and its staging bytes are preserved for the next drain.
        let mut taken2 = take(&mut s, usize::MAX);
        let mut made2 = fill(&mut taken2, FillOptions::default(), &mut stream, None, 0);
        assert_eq!(made2.left, vec![(h_first, 0), (h_deferred, 0)]);
        assert!(!taken2[0].deferred);
        assert!(taken2[1].deferred);
        assert!(taken2[2].deferred);
        install(&mut s, &mut taken2, &mut made2, std::time::Instant::now(), 0);
        assert!(s.handles[&h_perm].staging.is_none());
        assert_eq!(s.handles[&h_first].staging.as_deref(), Some(&vec![0xBB; 4096][..]));
        assert_eq!(s.handles[&h_deferred].staging.as_deref(), Some(&vec![0xCC; 8192][..]));
    }
}
