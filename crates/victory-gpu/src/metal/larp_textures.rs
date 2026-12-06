//! mac: the Metal textures of larp's streamed-texture handles
//! (`VICTORY_LARP_MIPS=1`; `crate::larp_mips` keeps the handles). Ported
//! from larp's `larp-gpu` `mips.rs` and `texevents.rs` (GPL-3.0-or-later,
//! GIMZZY build), on unified memory: where the title kept its streamed
//! levels in a range of its own memory (resident beside the copy made from
//! it), a handle's levels live only in a Metal texture of ours.
//!
//! The reads of a change land in the handle's staging bytes (the range as
//! the title's memory would hold it, laid out by the class's console
//! layout, smaller levels nearest the start). When the change is complete
//! its texture is made ([`super::texture::external_texture`]) with the
//! levels from the change's first on, every one of them detiled and
//! uploaded at the next texture refresh ([`drain`]), and from then on the
//! title's views of the handle show it ([`texture`]); the texture shown
//! before is retired once the GPU work queued before it has finished.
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

use super::texture::{ExternalUpload, MetalTexture, Staging, copy_external_levels, external_texture, retire_remade, upload_externals};

/// D3D12's 3D dimension, as resource descriptions carry it.
const TEXTURE_3D: u32 = 4;

/// Whether the port runs (`VICTORY_LARP_MIPS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LARP_MIPS").as_deref() == Ok("1"))
}

/// Whether a replaced handle's slots keep the old picture until the next
/// `sync_forgotten` swaps in the new one (`VICTORY_LARP_MIPS_LINGER=1`).
pub(crate) fn linger() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LARP_MIPS_LINGER").as_deref() == Ok("1"))
}

struct Handle {
    desc: ResourceDesc,
    /// None where the console layout of the description is not known: the
    /// handle is kept, its levels are not uploaded.
    layout: Option<victory_formats::texture::Layout>,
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
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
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
    let layout = crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.clone()));
    if layout.is_none() {
        tracing::debug!(texinfo = format_args!("{:#x}", range.texinfo), "larp mips: no console layout for a handle's description");
    }
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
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

/// Where a read of `len` bytes of the range from `offset` lands.
pub(crate) fn read_into(handle: u64, offset: u64, len: usize) -> Option<*mut u8> {
    with(|s| s.mips.read_into(handle, offset, len).ok())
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

/// A storage request into a handle's read buffer has ended.
pub(crate) fn landed(at: usize, len: usize, ok: bool) {
    with(|s| {
        let events = s.mips.landed(at, len, ok);
        apply(s, events);
    });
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
            Event::Complete { handle, first, .. } => s.ready.push((handle, first)),
        }
    }
}

/// The handle goes; its texture is retired after the GPU work before it.
pub(crate) fn release(handle: u64) {
    let old = with(|s| {
        let _ = s.mips.release(handle);
        s.ready.retain(|(h, _)| *h != handle);
        s.loaded.remove(&handle);
        s.handles.remove(&handle).and_then(|h| h.shown)
    });
    if let Some(old) = old {
        retire(old, false);
    }
}

fn retire(old: Arc<MetalTexture>, replaced: bool) {
    // A texture a newer change of its handle replaces: the slots that show it
    // are made again with the new one, as MIXVI does for a texture it
    // replaces. A released handle's texture stays in the slots that show it
    // until the title writes them again (larp's linger): made again at once,
    // they had nothing to show in between (hair gone for a moment at a
    // handle's hand-over, 6 December). The slots hold their own reference.
    if replaced {
        // Emptying them leaves a 1x1 stand-in over zeros until the next
        // `sync_forgotten`, and the frame recorded between the two samples it:
        // a changed character's face, hair or clothes drawn black
        // (`VICTORY_LARP_MIPS_LINGER` keeps the old picture there instead).
        if linger() {
            LINGERED.fetch_add(crate::descriptor::metal::requeue_texture(&old) as u64, Ordering::Relaxed);
        } else {
            STRIPPED.fetch_add(crate::descriptor::metal::strip_texture_requeue(&old, true) as u64, Ordering::Relaxed);
        }
    }
    let bytes = old.footprint_bytes();
    let _ = super::texture::EXTERNAL_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |b| Some(b.saturating_sub(bytes)));
    retire_remade(old);
}

/// Whether completed changes wait for [`drain`].
pub(crate) fn pending() -> bool {
    on() && with(|s| !s.ready.is_empty())
}

/// The most bytes of textures one [`drain`] makes and uploads: the rest wait
/// for the next refresh, so a burst of completed changes (the title streams
/// many textures at a scene's start) cannot ask for its whole size at once.
const DRAIN_BYTES: u64 = 256 << 20;

static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUPERSEDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Slots emptied to a 1x1 stand-in by a handle's replacement, and slots left
/// showing the old picture instead (`VICTORY_LARP_MIPS_LINGER`).
static STRIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LINGERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Makes and uploads the textures of the changes complete since the last
/// call, into `stream`, up to [`DRAIN_BYTES`]; the handles show them from now
/// on. A handle with several changes complete gets the last one's only.
pub(crate) fn drain(stream: &mut super::Stream) -> Vec<Staging> {
    if !on() {
        return Vec::new();
    }
    let mut staging = Vec::new();
    let mut retired = Vec::new();
    with(|s| {
        // The last completed change of each handle, in completion order.
        let mut latest: Vec<(u64, u32)> = Vec::new();
        for (handle, first) in std::mem::take(&mut s.ready) {
            if let Some(at) = latest.iter().position(|(h, _)| *h == handle) {
                latest.remove(at);
                SUPERSEDED.fetch_add(1, Ordering::Relaxed);
            }
            latest.push((handle, first));
        }
        let mut bytes = 0u64;
        let mut rest = Vec::new();
        let mut made: Vec<(u64, MetalTexture, u32)> = Vec::new();
        for (handle, first) in latest {
            if bytes >= DRAIN_BYTES {
                rest.push((handle, first));
                continue;
            }
            let Some(h) = s.handles.get(&handle) else { continue };
            if h.layout.is_none() {
                continue;
            }
            let Some(t) = external_texture(handle as usize, &h.desc, first) else {
                tracing::debug!(handle = format_args!("{handle:#x}"), first, "larp mips: no Metal texture for a change");
                continue;
            };
            bytes += 2 * t.footprint_bytes();
            made.push((handle, t, first));
        }
        // What each texture takes: levels new since the texture shown (from
        // the staging), and the levels it keeps (copied from that texture).
        let plan: Vec<(u32, u32, Option<Arc<MetalTexture>>)> = made
            .iter()
            .map(|(handle, t, first)| {
                let old = s.handles.get(handle).and_then(|h| h.shown.clone());
                let new_to = match &old {
                    // Levels below the old first are new; those from it on are kept.
                    Some(o) if o.first_mip() > *first => o.first_mip() - first,
                    Some(_) => 0,
                    None => t.mips,
                };
                (0, new_to, old)
            })
            .collect();
        // One staging batch for every texture of this drain.
        let items: Vec<ExternalUpload<'_>> = made
            .iter()
            .zip(&plan)
            .filter(|(_, (from, to, _))| to > from)
            .filter_map(|((handle, t, _), (from, to, _))| {
                let h = s.handles.get(handle)?;
                Some(ExternalUpload {
                    texture: t,
                    layout: h.layout.as_ref()?,
                    tiled: h.staging.as_deref()?,
                    slices: h.slices,
                    levels: (*from, *to),
                })
            })
            .collect();
        let (st, _done) = upload_externals(&items, stream);
        drop(items);
        staging.extend(st);
        for ((handle, t, first), (_, _, old)) in made.into_iter().zip(plan) {
            let Some(h) = s.handles.get_mut(&handle) else { continue };
            if let Some(old) = &old {
                copy_external_levels(old, &t, first, h.slices, stream);
            }
            MADE.fetch_add(1, Ordering::Relaxed);
            if !h.cpu_read && !s.loaded.contains(&handle) {
                h.staging = None;
            }
            if let Some(old) = h.shown.replace(Arc::new(t)) {
                retired.push(old);
            }
        }
        s.ready = rest;
        report(s);
    });
    for old in retired {
        retire(old, true);
    }
    staging
}

/// A line every 5 s while the port runs.
fn report(s: &State) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return;
    }
    let frames = last.map_or(150.0, |t| (t.elapsed().as_secs_f64() * 30.0).max(1.0));
    *last = Some(std::time::Instant::now());
    // The allocator of streamed memory's line beside it (larp's pager):
    // hand-outs, refusals for the budget or the arena, the title's counter.
    crate::larp_pager::line(frames);
    crate::larp_pager::sweep();
    let staging_mib: usize = s.handles.values().filter_map(|h| h.staging.as_ref().map(Vec::len)).sum::<usize>() >> 20;
    tracing::info!(
        handles = s.handles.len(),
        loaded = s.loaded.len(),
        waiting = s.ready.len(),
        read_buffers = s.mips.open_buffers(),
        textures_made = MADE.load(Ordering::Relaxed),
        superseded = SUPERSEDED.load(Ordering::Relaxed),
        slots_stripped = STRIPPED.swap(0, Ordering::Relaxed),
        slots_lingered = LINGERED.swap(0, Ordering::Relaxed),
        texture_mib = super::texture::EXTERNAL_BYTES.load(Ordering::Relaxed) >> 20,
        staging_mib,
        views_shown = VIEWS_SHOWN.swap(0, Ordering::Relaxed),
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

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn a_handles_landed_levels_reach_its_metal_texture_once_its_change_completes() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED a_handles_landed_levels_reach_its_metal_texture_once_its_change_completes: no Metal bridge");
            return;
        };
        // SAFETY: set before the switch is first read; tests here read it alike.
        unsafe { std::env::set_var("VICTORY_LARP_MIPS", "1") };
        let res = crate::resource::test_texture_mips(16, 16, 28, 1, 2);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        // SAFETY: a description is 56 bytes, read back as its 14 words.
        let words: [u32; 14] = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let size = layout.size as usize;
        let range = Range { kind: crate::larp_mips::Kind::InPlace, desc: words, first: 0, size: size as u64, ..Range::default() };
        let handle = hand_out(range).expect("a handle");
        assert!(texture(handle).is_none(), "nothing shown before the change completes");
        let at = read_into(handle, 0, size).expect("a read buffer");
        let tiled: Vec<u8> = (0..size).map(|i| (i * 31 % 251) as u8).collect();
        // SAFETY: the read buffer's own `size` bytes, as a storage request writes them.
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at, size) };
        assert!(is_read_buffer(at as usize, size));
        landed(at as usize, size, true);
        assert!(!pending(), "not issued yet");
        issued(handle);
        assert!(pending());
        let mut stream = super::super::Stream::default();
        let staging = drain(&mut stream);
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
