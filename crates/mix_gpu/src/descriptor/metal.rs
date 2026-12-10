//! mac: a shader-visible title heap's Metal twin (`MIX_GPU=metal`): an
//! array of Apple's shader-converter descriptor entries (24 bytes: GPU
//! address, texture view id, metadata) in the title's slot order, in memory
//! of ours wrapped for the GPU. Translated shaders index it at the title's
//! slot positions, as they index the D3D12 path's host heap.
//!
//! Entries come from the views the title's records name (`view_at`): a
//! buffer or constant buffer is its range's GPU address (through the wraps
//! of title memory, `crate::metal::memory`) and size; a sampler, a Metal
//! sampler state (one per distinct description); a texture, its Metal
//! view's id.
//!
//! A view heap's twin also serves shaders that read title memory at
//! addresses they compute: after the title's slots, a pair of entries per
//! wrap and a page table naming them (`crate::metal::pages`), and the view
//! addresses (`mix_shader::emit`, "View addresses"), four dwords per
//! slot as the D3D12 path's host heap keeps them. Draws and dispatches with
//! no view heap bound use a twin of our own with no title slots ([`own`]).
//!
//! As translated shaders expect of the host's heaps (`mix_shader::emit`,
//! "Heap indices" and "Buffer views at computed heap indices"): a view
//! heap's twin has at least `HEAP_VIEWS` entries and a sampler heap's
//! `HEAP_SAMPLERS`, those past the title's slots and the pairs null (the
//! null raw views at `NULL_BUFFER_VIEW` and the index below among them), and
//! a view heap's twin keeps the view-stride table (root SRV `t255`), a dword
//! per index: the stride and integer kind of the buffer view there, 0 for
//! none. Without them shaders indexing the heap read past its end (wild
//! descriptors) and found no buffer view at computed indices.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::makes::Batch;
use super::{VIEW_TAG, View, view_at};
use crate::metal::pages::{self, Ours, Table};
use crate::metal::{Handle, SamplerArgs};
use crate::object::This;
use crate::standin_why::StandIn;

/// The CPU-fed textures bound in one slot, by view id.
/// Fast integer hasher for descriptor slot indices, wrap IDs, and `(heap, chunk)` keys,
/// avoiding SipHash overhead on hot descriptor syncs and `USES` updates.
#[derive(Default)]
struct SlotHasher(u64);

impl std::hash::Hasher for SlotHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

type FastHash = std::hash::BuildHasherDefault<SlotHasher>;
type SlotMap<V> = HashMap<u32, V, FastHash>;
type FastMap<K, V> = HashMap<K, V, FastHash>;
type FastSet<K> = std::collections::HashSet<K, FastHash>;

type SlotTextures = SlotMap<Arc<crate::metal::texture::MetalTexture>>;

/// Slots waiting for a wrap, per 64 KiB page.
type MissedWaits = HashMap<u64, Vec<(usize, u32)>>;

/// Deferred refill targets, per slot.
type DeferredTargets = HashMap<usize, Vec<(usize, u32)>>;

/// A Metal sampler's handle and resource id, by the description's words.
type Samplers = HashMap<[u32; 13], (Handle, u64)>;

/// Preserve the location that title ray shaders read from an acceleration
/// structure SRV. The shader traverses the title's nodes through its page
/// table, so this is a title address and has no converter texture or buffer view.
fn shader_address_words(view: Option<&View>, records: bool, bvh_roots: bool) -> [u32; 4] {
    if bvh_roots && let Some(address) = view.and_then(bvh_view_address) {
        return [address as u32, (address >> 32) as u32, 0, 0];
    }
    super::host::address_words(view, records)
}

pub(crate) fn bvh_view_address(view: &View) -> Option<u64> {
    let View::Shader(0, Some(desc)) = view else { return None };
    // The aligned SRV union starts at dword 4 with the 48-bit title location.
    (desc[1] == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32)
        .then(|| u64::from(desc[4]) | u64::from(desc[5] & 0xffff) << 32)
}

/// One entry, as the converter's runtime lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) gpu: u64,
    pub(crate) view: u64,
    pub(crate) metadata: u64,
}

/// Whether Metal descriptor-heap sync fast paths are enabled
/// (`MIX_METAL_SYNC_FAST=1`, off by default): bypasses `VirtualQuery` via
/// `wrapped_run_end`, uses single `u128` slot scans, stripe-aligned parallel
/// sync, and zero-allocation inline constant/placed buffer mirroring.
pub(crate) fn sync_fast_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_SYNC_FAST");
        if on {
            tracing::info!(
                "MIX_METAL_SYNC_FAST=1: Metal descriptor sync bypasses VirtualQuery on wrapped ranges and uses inline buffer fast paths"
            );
        }
        on
    })
}

/// Checks region readability at `at`, bypassing `VirtualQuery` via
/// `wrapped_run_end` when `fast` is enabled.
#[inline]
fn region_at(at: usize, fast: bool) -> (usize, bool) {
    if fast && let Some(wend) = crate::metal::memory::wrapped_run_end(at) {
        return (wend, true);
    }
    crate::host::source_region(at)
}

/// Writes a 24-byte converter descriptor entry without exposing a torn
/// `(gpu, metadata)` pair to a concurrently executing GPU shader: zeroes
/// `metadata` first (bounds = 0), updates `view` and `gpu`, then publishes
/// the new `metadata`.
///
/// # Safety
/// `dst` must point to a valid, 8-byte-aligned `Entry` in writable memory.
pub(crate) unsafe fn write_entry(dst: *mut Entry, entry: Entry) {
    // SAFETY: `Entry` is `#[repr(C)]` of three `u64`s (8-byte aligned).
    let words = unsafe { &*(dst.cast::<[AtomicU64; 3]>()) };
    words[2].store(0, Ordering::Release);
    words[1].store(entry.view, Ordering::Release);
    words[0].store(entry.gpu, Ordering::Release);
    words[2].store(entry.metadata, Ordering::Release);
}

/// Sentinel stored in `MetalHeap::keys` by [`forget_uses`] so `mirror` still
/// re-syncs a forgotten slot if the title later writes or clears it, while
/// clean unwritten null slots (`0`) can be skipped without locking.
const FORGOTTEN_KEY: u64 = u64::MAX;
/// Sentinel stored in `MetalHeap::keys` for a slot viewing a GPU target
/// texture that has not yet been allocated: skipped in O(1) by speculative
/// heap scans (`make_deferred`/`make_all_deferred`), still re-mirrored on
/// explicit draws (`needs_mirror` is true), and woken via
/// [`wake_target_memory`] the moment anything creates the target at its
/// memory.
const DEFERRED_TARGET_KEY: u64 = u64::MAX - 1;

/// Stripes of per-slot locks on [`MetalHeap`]: concurrent `mirror` calls
/// cannot tear `entries[index]` against `keys[index]`.
const SLOT_LOCKS: usize = 256;

/// Precomputed immutable metadata for non-typed inline `View::Placed` buffer
/// shapes (`resource[0] == 1 && !typed`), cached per-thread by `shape_id` so
/// `sync_changed_serial` mirrors placed buffer views without constructing
/// `ViewPin` or re-parsing `D3D12_*_DESC` fields.
#[derive(Clone, Copy)]
struct PlacedBufMeta {
    unordered: bool,
    buf_offset: u64,
    buf_size: u64,
    stand_in: u64,
    has_host_range: bool,
    host_offset: u64,
    records_word: u32,
    stride_val: u32,
}

const PLACED_META_CACHE_LEN: usize = 256;
type PlacedMetaCacheEntry = Option<(u32, Option<PlacedBufMeta>)>;
thread_local! {
    /// Direct-mapped cache from `shape_id` to `Option<PlacedBufMeta>` (`None`
    /// means texture or typed buffer shape: use full `write_view_made`).
    static PLACED_META_CACHE: std::cell::RefCell<Box<[PlacedMetaCacheEntry; PLACED_META_CACHE_LEN]>> =
        std::cell::RefCell::new(Box::new([None; PLACED_META_CACHE_LEN]));
}

fn placed_buf_meta_from_shape(shape: super::inline::Shape) -> Option<PlacedBufMeta> {
    let (unordered, resource, rest) = shape;
    if resource[0] != 1 {
        return None;
    }
    let desc10: [u32; 10] = rest[..10].try_into().ok()?;
    let words_at = if unordered { 2 } else { 4 };
    let is_typed = desc10[1] == 1 && desc10[0] != 0 && (desc10[8] & 1) == 0 && desc10[words_at + 3] == 0;
    if is_typed {
        return None;
    }
    let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let (buf_offset, buf_size) = buffer_range(&desc10, unordered, len);
    let mut desc16 = [0u32; 16];
    desc16[..10].copy_from_slice(&desc10);
    desc16[12..].copy_from_slice(&rest[10..]);
    let dummy = View::Placed(unordered, resource, desc16);
    let (has_host_range, host_offset) = match super::host::buffer_range(&dummy) {
        Some((off, _)) => (true, off),
        None => (false, 0),
    };
    let records_word = super::host::address_words(Some(&dummy), crate::shader_cache::descriptor_as_data())[2];
    let stride_val = super::host::view_stride(&dummy) | super::host::view_kind(&dummy);
    let stand = stand_in(desc10[0]).unwrap_or(0);
    Some(PlacedBufMeta {
        unordered,
        buf_offset,
        buf_size,
        stand_in: stand,
        has_host_range,
        host_offset,
        records_word,
        stride_val,
    })
}

#[inline]
fn placed_buf_meta(shape_id: u32) -> Option<PlacedBufMeta> {
    let slot = (shape_id as usize) & (PLACED_META_CACHE_LEN - 1);
    let hit = PLACED_META_CACHE.with(|c| match c.borrow()[slot] {
        Some((cid, meta)) if cid == shape_id => Some(meta),
        _ => None,
    });
    if let Some(meta) = hit {
        return meta;
    }
    let shape = super::inline::shape_by_id(shape_id)?;
    let meta = placed_buf_meta_from_shape(shape);
    PLACED_META_CACHE.with(|c| {
        c.borrow_mut()[slot] = Some((shape_id, meta));
    });
    meta
}
/// Set in [`MetalHeap::slot_wraps`] above a wrap instance id when the slot's
/// view is unordered (`View::Unordered`): a shader may write through it.
const UAV_BIT: u64 = 1 << 63;
/// The wrap instance id in a `slot_wraps` word, without [`UAV_BIT`].
const WRAP_MASK: u64 = UAV_BIT - 1;
/// Chunk size (`1 << WRAP_CHUNK_SHIFT` = 1,024 slots) used by [`USES`] so
/// per-slot buffer rewrites stay lock-free once their wrap is registered in the
/// chunk, while `forget_uses` only scans chunks that touched the gone wrap.
const WRAP_CHUNK_SHIFT: usize = 10;

/// Metadata collected while building one Metal heap entry (avoids TLS traffic).
#[derive(Default)]
struct SlotMeta {
    wrap_id: u64,
    /// True if the slot's view is unordered: a shader may write through it, so
    /// the pages of the wrap it names must keep being named
    /// (`crate::metal::pages`), or the writes are lost in the null view.
    uav: bool,
    null_view: u64,
    missed_va: u64,
    /// The shadow typed view (`ShadowTyped::serial`) this slot's view is, with
    /// a reference taken for it (`MIX_METAL_SHADOW_REFS=1`); 0 for none.
    shadow: u64,
    texture: Option<Arc<crate::metal::texture::MetalTexture>>,
    depth: Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
    texback: Option<usize>,
    /// True if a sampled texture's copy was not made: the slot names a
    /// stand-in and is marked for the next draw that samples it to make the
    /// copy (`MIX_METAL_TEXTURE_CULL`).
    deferred: bool,
    /// Why the slot is left on a stand-in, as a [`StandIn`] (`None`: it is
    /// not), so the frame line can say which reason dominates.
    stand_in: Option<StandIn>,
    /// True when the slot's view is a raw or structured buffer, which is given
    /// the stand-in texture buffer by design ([`buffer_view`], [`buffer`]):
    /// the shader reads its data by address, so a stand-in there is not
    /// content missing ([`MetalHeap::buffer_by_design`]).
    buffer_by_design: bool,
    /// Non-zero when this slot views an uncreated GPU target at `memory` that
    /// should wake when that target is created.
    deferred_target_memory: usize,
    /// The console memory this slot's view names, whatever made it deferred
    /// (`0` when the view names none): what [`keeps_last_picture`] compares a
    /// kept picture against under `MIX_GHOST_FIX`.
    deferred_memory: usize,
    /// True when this slot should stay skipped by speculative scans
    /// (`DEFERRED_TARGET_KEY`: unwritten target SRVs and depth UAVs).
    skip_speculative_target: bool,
    /// The title texture whose copy was asked for and brought nothing for want
    /// of its memory, to be woken when that memory arrives
    /// (`crate::standin_retry`, `MIX_METAL_STANDIN_FIX`); 0 when this slot
    /// is not one.
    retry_resource: usize,
}

/// What a slot stopped holding when it was made, released outside the locks
/// it was made under.
type Dropped = (
    Option<Arc<crate::metal::texture::MetalTexture>>,
    Option<(Arc<crate::metal::texture::MetalTexture>, bool)>,
);

/// What the make of one record gives every slot of a sync's batch that names
/// it: the entry its view resolves to, what that asks of the slot
/// ([`SlotMeta`]), the view's address words and stride, and the view itself,
/// pinned until the batch ends (`None`: a record whose view is not current,
/// or one named whole, which names no resource object to pin).
#[derive(Default)]
struct Made {
    entry: Entry,
    meta: SlotMeta,
    words: [u32; 4],
    stride: u32,
    view: Option<super::ViewPin>,
    /// The GPU targets' epoch before this make: a slot whose target this
    /// make created is made again now rather than left on its stand-in
    /// (`write_view_made`), as it was when the read was the slot's own.
    target_epoch_before: u64,
}

/// What the make of one record named whole gives every slot of the batch
/// that names it (a constant buffer view, or a placed view the inline path
/// writes): its entry, and the wrap, null view and miss the slot keeps.
struct InlineMade {
    entry: Entry,
    wrap_id: u64,
    null_view: u64,
    uav: u64,
    missed_va: u64,
}

/// A sync's makes, kept by the thread from one sync to the next (the room,
/// not the makes: `Batch::clear` drops those).
struct Batches {
    views: Batch<Made>,
    inline: Batch<InlineMade>,
}

impl Batches {
    /// Empty makes, sharing a key's make with the slots that name it
    /// (`MIX_HEAP_MAKES_ONCE`) or, off, making each slot's its own.
    fn new(share: bool) -> Self {
        Batches { views: Batch::new(share), inline: Batch::new(share) }
    }

    /// Drops what the batch made and empties it: called outside the locks a
    /// batch is made under, so that a view's and a texture's references go
    /// there.
    fn clear(&mut self) {
        self.views.clear();
        self.inline.clear();
    }

    /// The makes the batch has made.
    fn len(&self) -> usize {
        self.views.len() + self.inline.len()
    }
}

thread_local! {
    /// The makes of this thread's last heap sync, and its room.
    static MADE: std::cell::RefCell<Batches> =
        std::cell::RefCell::new(Batches::new(crate::mac_switches::heap_makes_once()));
}

/// A title heap's Metal twin.
pub(crate) struct MetalHeap {
    sampler: bool,
    count: u32,
    entries: *mut Entry,
    bytes: usize,
    handle: Handle,
    /// The record key each slot was made from (generation << 32 | index;
    /// 0: null or never made).
    keys: Box<[AtomicU64]>,
    /// The wrap instance id currently referenced by each slot (0 if none),
    /// its top bit set when the slot's view is unordered ([`UAV_BIT`]), and the
    /// stand-in texture buffer id used if that wrap is forgotten.
    slot_wraps: Box<[AtomicU64]>,
    /// The shadow each slot holds a reference to (`MIX_METAL_SHADOW_REFS=1`,
    /// [`shadow_unref`]); 0 for none.
    slot_shadows: Box<[AtomicU64]>,
    slot_nulls: Box<[AtomicU64]>,
    /// Why each slot holds a stand-in rather than the picture its record names
    /// ([`StandIn`]'s discriminant, 0 for a slot that holds its own picture):
    /// what the frame line says the stand-ins a draw named are still there for
    /// (`stuck_why`).
    stand: Box<[AtomicU8]>,
    /// Per-chunk 8-entry lock-free cache of `wrap_id`s already registered in
    /// [`USES`] for `(self, chunk)` (`Release`-stored only after `USES` insert).
    chunk_seen: Box<[[AtomicU64; 8]]>,
    /// Per-slot stripe locks guarding `entries`/`addresses`/`strides`/`keys`
    /// and the currently-bound CPU-fed texture per slot (for `live_slots`).
    slot_locks: Box<[Mutex<SlotTextures>]>,
    /// Lock-free bitset mirroring keys in `slot_locks` so non-texture slots skip HashMap lookup.
    tex_bits: Box<[AtomicU64]>,
    /// The slots whose view is a raw or structured buffer, given a stand-in
    /// texture buffer by design ([`SlotMeta::buffer_by_design`]).
    buffer_bits: Box<[AtomicU64]>,
    /// The slots showing a picture their bind kept because the view they now
    /// name is not made yet (`MIX_METAL_KEEP_STALE`), for the frame line's
    /// count by program (`MIX_STANDIN_BY_PROGRAM`,
    /// [`crate::keep_stale::by_program_line`]).
    kept_bits: Box<[AtomicU64]>,
    /// Of those, the slots whose kept picture is another texture's than the one
    /// their record now names ([`crate::keep_stale::other_texture`]): what
    /// D3D12's null view would have read as zeros, and what
    /// `MIX_KEEP_STALE_STRICT` drops.
    kept_other_bits: Box<[AtomicU64]>,
    /// Lock-free bitset mirroring slots whose `keys[i] == FORGOTTEN_KEY`, so
    /// `make_deferred_budget` skips empty 64-slot windows in O(1).
    deferred_bits: Box<[AtomicU64]>,
    /// The frame of the last whole scan.
    scanned: AtomicU64,
    /// The frame a heap-direct draw last made every deferred slot
    /// ([`MetalHeap::make_all_deferred`]).
    made_all: AtomicU64,
    /// The frame this heap last woke its waiting slots
    /// ([`MetalHeap::wake_stand_ins`]); a frame records many draws, and the
    /// wake is once a frame.
    retried: AtomicU64,
    /// Wrapping scan cursor for [`MetalHeap::make_all_deferred`] so stopping
    /// when speculative room runs out resumes past the already-visited prefix
    /// rather than starving higher heap slots.
    deferred_cursor: AtomicU32,
    /// Cached readable `VirtualQuery` region `[reg_start, reg_end)` for this
    /// heap's title memory, tied to `wrap_epoch()` so unmaps invalidate it.
    reg_start: AtomicU64,
    reg_end: AtomicU64,
    reg_epoch: AtomicU64,
    /// Slots made null by [`forget_uses`] waiting to be re-mirrored once new
    /// wraps arrive, and the wrap epoch when we last checked them.
    forgotten: Mutex<Vec<u32>>,
    forgotten_epoch: AtomicU64,
    /// Slots whose copy was asked for and brought nothing for want of the
    /// title texture's memory, woken a bounded number a frame once that memory
    /// is there (`crate::standin_retry`, `MIX_METAL_STANDIN_FIX`).
    retry: Mutex<crate::standin_retry::Pending>,
    /// Demoted textures that the speculative scan should refill ahead of new guesses.
    demoted: Mutex<Vec<u32>>,
    /// A view heap's page table, view addresses and shared read-only view marks.
    memory: Option<(Arc<Table>, Ours, Arc<Ours>)>,
    /// A view heap's view-stride table.
    strides: Option<Ours>,
    /// Slots currently viewing a depth/stencil texture: `(texture, unordered)`.
    depth_slots: RwLock<HashMap<u32, (Arc<crate::metal::texture::MetalTexture>, bool)>>,
    /// Lock-free bitset mirroring keys in `depth_slots` so non-depth slots skip locking.
    depth_bits: Box<[AtomicU64]>,
    /// Slots holding an unordered view of a texture kind named by `crate::texback`.
    texback_slots: RwLock<HashMap<u32, usize>>,
    /// Lock-free bitset mirroring keys in `texback_slots`.
    texback_bits: Box<[AtomicU64]>,
}

// SAFETY: the entries are plain memory written slot by slot; the handle is a
// retained Metal object.
unsafe impl Send for MetalHeap {}
// SAFETY: as above.
unsafe impl Sync for MetalHeap {}

impl MetalHeap {
    /// A twin of `count` slots, all null. Returned in `Arc` so its address is
    /// fixed in memory before any slot registers itself in [`USES`].
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Arc<MetalHeap>> {
        let m = crate::metal::metal()?;
        // A view heap's pairs after its slots (`crate::metal::pages`), below
        // the null views; at least as many entries as shaders may index.
        let (views, samplers) = (mix_shader::emit::HEAP_VIEWS as usize, mix_shader::emit::HEAP_SAMPLERS as usize);
        let entries_count = if sampler {
            (count as usize).max(samplers)
        } else {
            let pairs_end = count as usize + pages::PAIR_ENTRIES as usize;
            if pairs_end > mix_shader::emit::NULL_BUFFER_VIEW as usize - 1 {
                tracing::warn!(count, "metal: a view heap too large for its pairs below the null views");
            }
            pairs_end.max(views)
        };
        let bytes = (entries_count * size_of::<Entry>()).next_multiple_of(1 << 16);
        // SAFETY: a fresh, zeroed allocation of ours.
        let entries = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<Entry>();
        if entries.is_null() {
            return None;
        }
        let Some(w) = m.wrap(entries.cast(), bytes) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(entries.cast(), 0, MEM_RELEASE) };
            return None;
        };
        let keys = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_wraps = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_shadows = (0..count).map(|_| AtomicU64::new(0)).collect();
        let slot_nulls = (0..count).map(|_| AtomicU64::new(0)).collect();
        let stand = (0..count).map(|_| AtomicU8::new(0)).collect();
        let chunks = (count as usize).div_ceil(1 << WRAP_CHUNK_SHIFT);
        let chunk_seen = (0..chunks).map(|_| [const { AtomicU64::new(0) }; 8]).collect();
        // Every entry a null one to begin with: the title's unwritten slots
        // and indices past them read as the console reads zeroed
        // descriptors (nothing, of any type), where an entry of zeros names
        // texture or sampler id 0, which faults the GPU.
        let null = unwritten(sampler);
        for i in 0..entries_count {
            // SAFETY: inside the entries.
            unsafe { entries.add(i).write(null) };
        }
        let mut heap = MetalHeap {
            sampler,
            count,
            entries,
            bytes,
            handle: w.handle,
            keys,
            slot_wraps,
            slot_shadows,
            slot_nulls,
            stand,
            chunk_seen,
            slot_locks: (0..SLOT_LOCKS).map(|_| Mutex::new(SlotTextures::default())).collect(),
            tex_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            buffer_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            kept_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            kept_other_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            deferred_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            scanned: AtomicU64::new(u64::MAX),
            made_all: AtomicU64::new(u64::MAX),
            retried: AtomicU64::new(u64::MAX),
            deferred_cursor: AtomicU32::new(0),
            reg_start: AtomicU64::new(0),
            reg_end: AtomicU64::new(0),
            reg_epoch: AtomicU64::new(u64::MAX),
            forgotten: Mutex::new(Vec::new()),
            forgotten_epoch: AtomicU64::new(0),
            retry: Mutex::new(crate::standin_retry::Pending::new(crate::standin_retry::MAX)),
            demoted: Mutex::new(Vec::new()),
            memory: None,
            strides: None,
            depth_slots: RwLock::new(HashMap::new()),
            depth_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            texback_slots: RwLock::new(HashMap::new()),
            texback_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        };
        if !sampler {
            // The null views shaders read where a slot holds no buffer view:
            // null raw views with a stand-in for typed accesses (a texture
            // buffer id 0 faults the GPU).
            let null = Entry { gpu: 0, view: stand_in(0).unwrap_or(0), metadata: 0 };
            for i in [mix_shader::emit::NULL_BUFFER_VIEW - 1, mix_shader::emit::NULL_BUFFER_VIEW] {
                if (i as usize) < entries_count {
                    // SAFETY: inside the entries.
                    unsafe { entries.add(i as usize).write(null) };
                }
            }
            // Pairs are raw buffer views: stride 4.
            heap.strides = Ours::new((entries_count * 4).next_multiple_of(1 << 16));
            if let Some(strides) = &heap.strides {
                for i in count as usize..(count as usize + pages::PAIR_ENTRIES as usize).min(entries_count) {
                    // SAFETY: inside the table, a dword per entry.
                    unsafe { strides.at.cast::<u32>().add(i).write(4) };
                }
            }
            let addresses = Ours::new((entries_count * 16).next_multiple_of(1 << 16));
            let marks = pages::shared_unmarked(entries_count);
            heap.memory = pages::table(entries, count).zip(addresses).zip(marks).map(|((t, a), m)| (t, a, m));
            if heap.memory.is_none() {
                tracing::warn!(count, "metal: no page table for a view heap: its title memory reads read 0");
            }
        }
        let heap = Arc::new(heap);
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(Arc::as_ptr(&heap) as usize, Arc::downgrade(&heap));
        Some(heap)
    }

    /// A view heap's page table and view addresses (GPU addresses, the
    /// root SRVs `t0` and `t1` in the memory space).
    pub(crate) fn memory(&self) -> Option<(u64, u64)> {
        self.memory.as_ref().map(|(t, a, _)| (t.gpu(), a.gpu))
    }

    /// A view heap's view-stride table (GPU address, the root SRV `t255`).
    pub(crate) fn strides(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu)
    }

    /// A view heap's view marks (GPU address, the root SRV `VIEW_MARKS` in
    /// the memory space): none marks anything on Metal.
    pub(crate) fn marks(&self) -> Option<u64> {
        self.memory.as_ref().map(|(_, _, m)| m.gpu)
    }

    /// A view heap's index of wrap `id`'s raw SRV (its UAV is next), else
    /// of the null pair (`crate::metal::pages`).
    pub(crate) fn pair_index(&self, id: Option<u32>) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.pair_index(id))
    }

    /// Where a view heap's pairs start among its entries.
    pub(crate) fn pair_first(&self) -> Option<u32> {
        self.memory.as_ref().map(|(t, _, _)| t.first())
    }

    /// The Metal buffer of its entries, to bind at buffer 0 or 1.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    /// Returns the converter entry and its byte offset for a paired GPU probe.
    pub(crate) fn probe_entry(&self, index: u32) -> Option<(u64, Entry)> {
        let index = index as usize;
        if index >= self.count as usize {
            return None;
        }
        let stripe = (index >> 8) & (SLOT_LOCKS - 1);
        let _slot = self.slot_locks[stripe].lock().unwrap_or_else(|err| err.into_inner());
        // SAFETY: the index is in range and entries are accessed as three atomic words.
        let words = unsafe { &*self.entries.add(index).cast::<[AtomicU64; 3]>() };
        let entry = Entry {
            gpu: words[0].load(Ordering::Acquire),
            view: words[1].load(Ordering::Acquire),
            metadata: words[2].load(Ordering::Acquire),
        };
        Some(((index * size_of::<Entry>()) as u64, entry))
    }

    /// The title-address words a translated shader reads for this slot.
    pub(crate) fn probe_view_address(&self, index: u32) -> Option<[u32; 4]> {
        let index = index as usize;
        if index >= self.count as usize {
            return None;
        }
        let (_, addresses, _) = self.memory.as_ref()?;
        let stripe = (index >> 8) & (SLOT_LOCKS - 1);
        let _slot = self.slot_locks[stripe].lock().unwrap_or_else(|err| err.into_inner());
        // SAFETY: the buffer holds 16 bytes per slot. The stripe blocks CPU writes to it.
        Some(unsafe { addresses.at.cast::<[u32; 4]>().add(index).read() })
    }

    /// If slot `index` views a depth/stencil texture, returns `(texture, unordered)`.
    pub(crate) fn depth_at(&self, index: u32) -> Option<(Arc<crate::metal::texture::MetalTexture>, bool)> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.depth_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.depth_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).cloned()
    }

    /// The texture slot `index` names, if it names one: what a draw reads, for
    /// the record path to note the copy is in use this frame (a copy out of the
    /// GPU's residency set comes back, `MIX_METAL_TEXTURE_CACHE_MB`).
    pub(crate) fn tex_at(&self, index: u32) -> Option<Arc<crate::metal::texture::MetalTexture>> {
        let idx = index as usize;
        if idx >= self.count as usize || (self.tex_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        let sid = (idx >> 8) & (SLOT_LOCKS - 1);
        self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner()).get(&index).cloned()
    }

    /// The title memory the slot's view is bound at, 0 when it has none: a
    /// buffer view whose address no wrap held is bound at 0, so a shader's
    /// byte-addressed access through it reaches nothing (`crate::uav_standin`:
    /// with no address *and* the stand-in for its view, a store through the
    /// slot cannot land anywhere, and the dispatch that would make it is the
    /// one a fix can safely leave out).
    #[inline]
    pub(crate) fn address_at(&self, index: u32) -> u64 {
        if index >= self.count {
            return 0;
        }
        // SAFETY: inside our entries.
        unsafe { self.entries.add(index as usize).read() }.gpu
    }

    /// Marks the texture at slot `index` as sampled this frame without cloning its `Arc`.
    #[inline]
    pub(crate) fn note_sampled_at(&self, index: u32) {
        let idx = index as usize;
        if idx >= self.count as usize || (self.tex_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return;
        }
        let sid = (idx >> 8) & (SLOT_LOCKS - 1);
        let stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = stripe.get(&index) {
            crate::metal::texture::note_sampled(t);
        }
    }

    /// Stores `val` into `keys[idx]` and keeps `deferred_bits` in sync so
    /// `make_deferred_budget` skips empty 64-slot windows in O(1).
    #[inline]
    fn set_key(&self, idx: usize, val: u64) {
        self.keys[idx].store(val, Ordering::Release);
        let bit = 1u64 << (idx & 63);
        let word = &self.deferred_bits[idx >> 6];
        if val == FORGOTTEN_KEY {
            if (word.load(Ordering::Relaxed) & bit) == 0 {
                word.fetch_or(bit, Ordering::Release);
            }
        } else if (word.load(Ordering::Relaxed) & bit) != 0 {
            word.fetch_and(!bit, Ordering::Release);
        }
    }

    /// Cached `VirtualQuery` readability check for `at` in this heap's title
    /// memory, avoiding repeated `VirtualQuery` syscalls across frames while
    /// invalidating automatically when `wrap_epoch()` advances.
    #[inline]
    fn source_region_cached(&self, at: u64) -> (u64, bool) {
        let epoch = crate::metal::memory::wrap_epoch();
        if self.reg_epoch.load(Ordering::Acquire) == epoch {
            let start = self.reg_start.load(Ordering::Relaxed);
            let end = self.reg_end.load(Ordering::Relaxed);
            if at >= start && at < end {
                return (end, true);
            }
        }
        let (base, end, ok) = crate::host::source_region_bounds(at as usize);
        if ok {
            self.reg_start.store(base as u64, Ordering::Relaxed);
            self.reg_end.store(end as u64, Ordering::Relaxed);
            self.reg_epoch.store(epoch, Ordering::Release);
        }
        (end as u64, ok)
    }

    /// If slot `index` holds an unordered view of a `crate::texback` texture, returns its title resource.
    pub(crate) fn texback_at(&self, index: u32) -> Option<This> {        let idx = index as usize;
        if idx >= self.count as usize || (self.texback_bits[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) == 0 {
            return None;
        }
        self.texback_slots.read().unwrap_or_else(|e| e.into_inner()).get(&index).map(|&r| r as This)
    }

    /// Makes every slot's entry again where its record changed: slot `i`'s
    /// record at `start + i * step`.
    pub(crate) fn scan(&self, start: u64, step: u64) {
        // Check region readability with `region_at` (`wrapped_run_end` when
        // `MIX_METAL_SYNC_FAST=1`, otherwise `source_region`).
        let fast = sync_fast_on();
        // A large heap's walk runs once a frame, so it fans out over rayon's
        // threads in chunks of `SCAN_CHUNK` slots (whole `slot_locks` stripes).
        // `mirror` is made for that: it takes the slot's stripe lock and reads
        // the record again under it, as `sync_ranges_parallel`'s workers
        // already rely on, and `region_at` keeps no state.
        const SCAN_CHUNK: u32 = 4096;
        if self.count >= 2 * SCAN_CHUNK {
            use rayon::prelude::*;
            (0..self.count.div_ceil(SCAN_CHUNK)).into_par_iter().for_each(|c| {
                let first = c * SCAN_CHUNK;
                self.scan_slots(first, (first + SCAN_CHUNK).min(self.count), start, step, fast);
            });
            return;
        }
        self.scan_slots(0, self.count, start, step, fast);
    }

    /// [`MetalHeap::scan`] over slots `first..end`, with its own cursor over
    /// readable regions.
    fn scan_slots(&self, first: u32, end: u32, start: u64, step: u64, fast: bool) {
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        for i in first..end {
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (region_end, ok) = region_at(at as usize, fast);
                reg_end = region_end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                self.mirror(i, at);
            }
        }
    }

    /// Re-mirrors any slots forgotten by [`forget_uses`] once new wraps have
    /// arrived since the last check.
    pub(crate) fn sync_forgotten(&self, start: u64, step: u64) {
        let epoch = crate::metal::memory::wrap_epoch();
        if self.forgotten_epoch.load(Ordering::Acquire) == epoch {
            return;
        }
        let mut slots = {
            let mut list = self.forgotten.lock().unwrap_or_else(|e| e.into_inner());
            if list.is_empty() {
                self.forgotten_epoch.store(epoch, Ordering::Release);
                return;
            }
            self.forgotten_epoch.store(epoch, Ordering::Release);
            std::mem::take(&mut *list)
        };
        slots.sort_unstable();
        slots.dedup();
        let fast = sync_fast_on();
        let mut reg_end = 0u64;
        let mut reg_ok = false;
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for i in slots {
            if i >= self.count {
                continue;
            }
            let at = start + u64::from(i) * step;
            if at >= reg_end {
                let (end, ok) = region_at(at as usize, fast);
                reg_end = end as u64;
                reg_ok = ok;
            }
            if reg_ok {
                match ranges.last_mut() {
                    Some((_, last)) if *last == i => *last = i + 1,
                    _ => ranges.push((i, i + 1)),
                }
            }
        }
        if !ranges.is_empty() {
            self.sync_ranges(&ranges, start, step);
        }
    }

    /// The resource id slot `index` holds — a texture's or a texture buffer's
    /// — `0` when it holds none (an id of 0 faults the GPU where a D3D12 null
    /// view reads 0, so a slot a draw reads should never be 0). What the ray
    /// probe's line names (`crate::ray_probe`), because a slot's texture and
    /// buffer fields cannot: both kinds of view are renamed to an id here.
    #[inline]
    pub(crate) fn bound_view(&self, index: u32) -> u64 {
        if index >= self.count {
            return 0;
        }
        // SAFETY: inside our entries.
        unsafe { self.entries.add(index as usize).read() }.view
    }

    /// Whether slot `index` holds the port's null because its record names no
    /// view at all: the title never wrote that descriptor (or wrote zeros, a
    /// null view on the console), so the slot keeps [`unwritten`] — nothing of
    /// the title's — and every read through it is 0, as a D3D12 null view
    /// reads. Distinct from [`Self::stands_in`], which cannot answer this: a
    /// buffer slot keeps no null of the kind that compares, so a buffer slot
    /// that resolved and one that never did both answer no there.
    #[inline]
    pub(crate) fn no_record(&self, index: u32) -> bool {
        index < self.count && self.keys[index as usize].load(Ordering::Acquire) == 0
    }

    /// Whether slot `index` names a texture whose copy was not made, or was
    /// freed (`MIX_METAL_TEXTURE_CULL`): it holds a stand-in until a draw
    /// that samples it makes the copy.
    #[inline]
    pub(crate) fn deferred_at(&self, index: u32) -> bool {
        index < self.count && self.keys[index as usize].load(Ordering::Acquire) == FORGOTTEN_KEY
    }

    /// Whether slot `index` holds a stand-in rather than a picture: it shows
    /// the null view its record falls back to (a texture slot with no copy),
    /// or it is marked to be made again ([`StandIn`], which a slot whose make
    /// failed is not). What a draw that reads it shows is missing content,
    /// whatever put the stand-in there.
    #[inline]
    pub(crate) fn stands_in(&self, index: u32) -> bool {
        if index >= self.count {
            return false;
        }
        let idx = index as usize;
        if self.keys[idx].load(Ordering::Acquire) == FORGOTTEN_KEY {
            return true;
        }
        let null = self.slot_nulls[idx].load(Ordering::Relaxed);
        // A buffer view's slot keeps no null (0), so only texture slots can
        // stand in this way.
        null != 0 && {
            // SAFETY: inside our entries.
            unsafe { self.entries.add(idx).read() }.view == null
        }
    }

    /// Why slot `index` holds a stand-in rather than the picture its record
    /// names, as [`StandIn`] recorded it when the slot was last written
    /// (`None` for a slot that recorded none, which is not the same as one
    /// holding its own picture: read [`Self::stands_in`] for that). What the
    /// frame line breaks the stand-ins a draw named into (`stuck_why`).
    #[inline]
    pub(crate) fn stand_in_reason(&self, index: u32) -> Option<StandIn> {
        if index >= self.count {
            return None;
        }
        StandIn::of(self.stand[index as usize].load(Ordering::Relaxed))
    }

    /// Notes why slot `idx` holds a stand-in rather than the picture its record
    /// names (`None`: it holds its own picture), for `stuck_why`.
    #[inline]
    fn note_stand(&self, idx: usize, why: Option<StandIn>) {
        self.stand[idx].store(why.map_or(0, StandIn::byte), Ordering::Relaxed);
    }

    /// Whether slot `index` holds its stand-in by design: its view is a raw or
    /// structured buffer, which is given a stand-in texture buffer only so a
    /// typed access through it cannot fault, while the shader reads its data
    /// by address ([`buffer_view`]). A slot that says this is not content
    /// missing, so the frame line counts it apart from the stand-ins a draw
    /// samples ([`crate::descriptor::metal::note_buffer_by_design`]).
    #[inline]
    pub(crate) fn buffer_by_design(&self, index: u32) -> bool {
        index < self.count
            && (self.buffer_bits[index as usize >> 6].load(Ordering::Relaxed) & (1u64 << (index & 63))) != 0
    }

    /// Whether slot `index` shows a picture its bind kept because the view it
    /// now names is not made yet (`MIX_METAL_KEEP_STALE`), and whether that
    /// picture is another texture's than the one the slot's record names
    /// (`Some(true)`: [`crate::keep_stale::other_texture`]). What the frame
    /// line's by-program count is made of (`MIX_STANDIN_BY_PROGRAM`).
    #[inline]
    pub(crate) fn kept_stale(&self, index: u32) -> Option<bool> {
        if index >= self.count {
            return None;
        }
        let idx = index as usize;
        let bit = 1u64 << (idx & 63);
        if (self.kept_bits[idx >> 6].load(Ordering::Acquire) & bit) == 0 {
            return None;
        }
        Some((self.kept_other_bits[idx >> 6].load(Ordering::Acquire) & bit) != 0)
    }

    /// Notes that slot `idx` now shows a picture its bind kept, `other` when it
    /// is another texture's than the one its record names, or (`None`) its own
    /// picture or a stand-in. Nothing while the count is off.
    #[inline]
    fn note_kept(&self, idx: usize, kept: Option<bool>) {
        if !crate::keep_stale::count_on() {
            return;
        }
        let bit = 1u64 << (idx & 63);
        match kept {
            Some(other) => {
                self.kept_bits[idx >> 6].fetch_or(bit, Ordering::Release);
                if other {
                    self.kept_other_bits[idx >> 6].fetch_or(bit, Ordering::Release);
                } else {
                    self.kept_other_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                }
            }
            None => {
                self.kept_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                self.kept_other_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
            }
        }
    }

    /// Maximum deferred texture slots resolved per frame during speculative
    /// heap scans (`MIX_METAL_DEFERRED_PER_FRAME`, 0 = unlimited). Caps
    /// single-frame upload stalls during streaming bursts while `deferred_cursor`
    /// resumes cleanly on the next frame.
    fn deferred_per_frame() -> usize {
        if cfg!(test) {
            return usize::MAX;
        }
        static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *LIMIT.get_or_init(|| {
            match std::env::var("MIX_METAL_DEFERRED_PER_FRAME").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
                Some(0) => usize::MAX,
                Some(n) => n,
                None => if crate::metal_residency::small_mac() { 1024 } else { usize::MAX },
            }
        })
    }

    /// Makes the copies of deferred slots `[first, last)` (slot `i`'s record
    /// at `start + i * step`): what a draw reaching them at offsets it
    /// computes may sample (`MIX_METAL_TEXTURE_CULL`). No draw is seen to
    /// sample them, so they take only the cache's spare room and stop there
    /// (`MIX_METAL_TEXTURE_CACHE_MB`): the rest keep their stand-in.
    ///
    /// Returns `Some(next_slot)` if the scan stopped early because speculative
    /// room ran out or the per-frame budget was reached, or `None` when
    /// `[first, last)` was scanned to completion.
    pub(crate) fn make_deferred(&self, first: u32, last: u32, start: u64, step: u64) -> Option<u32> {
        let mut unlimited = usize::MAX;
        self.make_deferred_budget(first, last, start, step, &mut unlimited)
    }

    fn make_deferred_budget(&self, first: u32, last: u32, start: u64, step: u64, budget: &mut usize) -> Option<u32> {
        if self.sampler {
            return None;
        }
        // A refusal still holds new copies off: nothing can be made until the
        // sweep that frees room has run, so the scan would only repeat itself
        // (`REFUSED_FRAMES`, run jd-21's 275,280 refusals).
        if crate::metal::texture::waiting_after_refusal() {
            return Some(first);
        }
        let last = last.min(self.count);
        if first >= last {
            return None;
        }
        let mut slots: Vec<(u32, u64)> = Vec::new();
        let (mut reg_end, mut reg_ok) = (0u64, false);
        let first_word = (first as usize) >> 6;
        let last_word = ((last as usize) - 1) >> 6;
        for w in first_word..=last_word {
            let mut bits = self.deferred_bits[w].load(Ordering::Acquire);
            if bits == 0 {
                continue;
            }
            let base = (w as u32) << 6;
            if base < first {
                bits &= !0u64 << (first - base);
            }
            if base + 64 > last {
                bits &= !0u64 >> (base + 64 - last);
            }
            while bits != 0 {
                let tz = bits.trailing_zeros();
                bits &= bits - 1;
                let i = base + tz;
                if *budget == 0 {
                    if !slots.is_empty() {
                        if !crate::metal::texture::speculative_room() {
                            return Some(slots[0].0);
                        }
                        crate::metal::texture::speculative(|| self.sync_changed(&slots, true));
                        slots.clear();
                    }
                    return Some(i);
                }
                if slots.len() >= 32 {
                    if !crate::metal::texture::speculative_room() {
                        return Some(slots[0].0);
                    }
                    crate::metal::texture::speculative(|| self.sync_changed(&slots, true));
                    slots.clear();
                }
                if !self.deferred_at(i) {
                    continue;
                }
                let at = start + u64::from(i) * step;
                if at >= reg_end {
                    let (end, ok) = self.source_region_cached(at);
                    reg_end = end;
                    reg_ok = ok;
                }
                if reg_ok {
                    slots.push((i, at));
                    *budget = budget.saturating_sub(1);
                }
            }
        }
        if !slots.is_empty() {
            if !crate::metal::texture::speculative_room() {
                return Some(slots[0].0);
            }
            crate::metal::texture::speculative(|| self.sync_changed(&slots, true));
        }
        None
    }

    /// For a draw whose shader takes views from the heap at indices it
    /// computes (`HostShader::heap`): once per frame `frame`, makes deferred
    /// slots' copies into the cache's spare room only, and pins none: the
    /// host cannot see which slots it reads, and making (and holding) the
    /// whole heap blew through the cap (run jd-13: 6.3 GB of copies on an
    /// 18 GB Mac). Slots past the room keep their stand-in, and the copies
    /// draws do not sample are freed under pressure
    /// (`MIX_METAL_TEXTURE_CULL`, `MIX_METAL_TEXTURE_CACHE_MB`).
    pub(crate) fn make_all_deferred(&self, frame: u64, start: u64, step: u64) {
        if self.sampler || self.count == 0 || self.made_all.swap(frame, Ordering::AcqRel) == frame {
            return;
        }
        let mut budget = Self::deferred_per_frame();
        if crate::metal::texture::requeue_demoted() {
            self.refill_demoted(start, step, &mut budget);
        }
        let cur = self.deferred_cursor.load(Ordering::Relaxed) % self.count;
        if let Some(stopped) = self.make_deferred_budget(cur, self.count, start, step, &mut budget) {
            self.deferred_cursor.store(stopped % self.count, Ordering::Relaxed);
            return;
        }
        if cur > 0
            && let Some(stopped) = self.make_deferred_budget(0, cur, start, step, &mut budget)
        {
            self.deferred_cursor.store(stopped % self.count, Ordering::Relaxed);
            return;
        }
        self.deferred_cursor.store(0, Ordering::Relaxed);
    }

    /// Refills evicted slots through the normal speculative path and charges
    /// them to the same frame budget as the rest of the heap scan.
    fn refill_demoted(&self, start: u64, step: u64, budget: &mut usize) {
        if crate::metal::texture::waiting_after_refusal() || !crate::metal::texture::speculative_room() {
            return;
        }
        let mut slots = std::mem::take(&mut *self.demoted.lock().unwrap_or_else(|e| e.into_inner()));
        slots.retain(|&index| self.deferred_at(index));
        slots.sort_unstable();
        slots.dedup();
        let mut next = 0;
        while next < slots.len() && *budget > 0 {
            let first = slots[next];
            let run = slots[next..].windows(2).position(|p| p[1] != p[0] + 1)
                .map_or(slots.len(), |end| next + end + 1);
            let end = slots[run - 1] + 1;
            if let Some(stopped) = self.make_deferred_budget(first, end, start, step, budget) {
                next += (stopped - first) as usize;
                break;
            }
            next = run;
        }
        if next > 0 {
            static REPORTED: AtomicU64 = AtomicU64::new(0);
            if REPORTED.fetch_add(1, Ordering::Relaxed) < 8 {
                let restored = slots[..next].iter().filter(|&&index| self.tex_at(index).is_some()).count();
                tracing::info!(attempted = next, restored, pending = slots.len() - next,
                    "metal demoted texture slots revisited");
            }
        }
        if next < slots.len() {
            self.demoted.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots[next..]);
        }
    }

    /// The record key slot `index` was made from (0: null or never made), as
    /// the sync that reads the title's records compares against it.
    #[inline]
    pub(crate) fn made(&self, index: u32) -> u64 {
        self.keys.get(index as usize).map_or(0, |key| key.load(Ordering::Acquire))
    }

    /// Makes the slots a sync found changed (`reports::take_changed` read and
    /// compared their records): the same writes [`Self::sync_ranges`] makes
    /// from what it finds itself.
    pub(crate) fn sync_slots(&self, changed: &[(u32, u64)]) {
        self.sync_changed(changed, false);
    }

    /// Whether frame `frame` has not had its whole scan yet (and takes it).
    pub(crate) fn scan_due(&self, frame: u64) -> bool {
        self.scanned.swap(frame, Ordering::Relaxed) != frame
    }

    /// Lock-free check whether slot `index` at `handle` differs from its mirrored key.
    #[inline]
    pub(crate) fn needs_mirror(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the caller passes a mapped descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let cur = self.keys[index as usize].load(Ordering::Acquire);
        !((tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0))
    }

    /// Mirrors a batch of changed `(index, handle)` slots, sorting by slot index
    /// so adjacent slots in the same stripe share one stripe lock, one `VIEWS`
    /// read lock, one `WrapCacheGuard`, and one sharded `USES` update.
    pub(crate) fn sync_indices(&self, slots: &mut [(u32, u64)], create: bool) {
        if slots.is_empty() {
            return;
        }
        if slots.len() > 1 {
            slots.sort_unstable_by_key(|&(idx, _)| idx);
            let mut w = 1usize;
            for r in 1..slots.len() {
                if slots[r].0 != slots[w - 1].0 {
                    slots[w] = slots[r];
                    w += 1;
                }
            }
            self.sync_changed(&slots[..w], create);
            return;
        }
        self.sync_changed(slots, create);
    }

    fn scan_changed_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) -> Vec<(u32, u64)> {
        let mut changed = Vec::new();
        let step_u = step as usize;
        for &(first, last) in ranges {
            let end = last.min(self.count);
            if first >= end {
                continue;
            }
            let keys = &self.keys[first as usize..end as usize];
            let mut ptr = (start + u64::from(first) * step) as *const u8;
            for (off, slot_key) in keys.iter().enumerate() {
                // SAFETY: caller verified the region containing `[first, end)` is mapped,
                // and every descriptor slot is at least 16 bytes (tag at +0, [i, gen] at +4..+12).
                let raw = unsafe { ptr.cast::<u128>().read_unaligned() };
                let expected = if (raw as u32) == VIEW_TAG { (raw >> 32) as u64 } else { 0 };
                if slot_key.load(Ordering::Relaxed) != expected {
                    changed.push((first + off as u32, ptr as u64));
                }
                // SAFETY: advances within the caller-verified mapped range.
                ptr = unsafe { ptr.add(step_u) };
            }
        }
        changed
    }

    /// Mirrors changed slots across mapped slot ranges `ranges` (each `[first, last)`
    /// in ascending order), fast-skipping unchanged/clean-null slots inline and
    /// hoisting `BUILDING.read()`, `WrapCacheGuard`, per-stripe locks, `VIEWS.read()`,
    /// and sharded `USES` updates across all ranges.
    pub(crate) fn sync_ranges(&self, ranges: &[(u32, u32)], start: u64, step: u64) {
        let changed = if sync_fast_on() {
            self.scan_changed_ranges(ranges, start, step)
        } else {
            let mut changed = Vec::new();
            for &(first, last) in ranges {
                let end = last.min(self.count);
                for idx in first..end {
                    let handle = start + u64::from(idx) * step;
                    // SAFETY: caller verified the region containing `handle` is mapped.
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    let cur = self.keys[idx as usize].load(Ordering::Acquire);
                    if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                        continue;
                    }
                    changed.push((idx, handle));
                }
            }
            changed
        };
        if changed.is_empty() {
            return;
        }
        self.sync_changed(&changed, false);
    }

    /// Scans `ranges` and balances the resulting changed slots across Rayon
    /// workers along 256-slot stripe boundaries so dense dirty pages never
    /// stack onto a single worker while sibling workers scan clean pages.
    pub(crate) fn sync_ranges_parallel(&self, ranges: &[(u32, u32)], slots_n: u64, start: u64, step: u64) {
        if ranges.is_empty() {
            return;
        }
        let changed = if slots_n >= 32_768 && ranges.len() >= 8 {
            use rayon::prelude::*;
            let workers = rayon::current_num_threads().clamp(1, 6);
            let chunk = ranges.len().div_ceil(workers);
            let parts: Vec<Vec<(u32, u64)>> = ranges
                .par_chunks(chunk)
                .map(|slice| self.scan_changed_ranges(slice, start, step))
                .collect();
            let total_changed: usize = parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total_changed);
            for part in parts {
                merged.extend(part);
            }
            merged
        } else {
            self.scan_changed_ranges(ranges, start, step)
        };
        if changed.is_empty() {
            return;
        }
        if changed.len() >= 256 {
            use rayon::prelude::*;
            let workers = rayon::current_num_threads().clamp(1, 6);
            let target = changed.len().div_ceil(workers).max(64);
            let mut slices: Vec<&[(u32, u64)]> = Vec::with_capacity(workers);
            let mut pos = 0usize;
            while pos < changed.len() {
                let mut end = (pos + target).min(changed.len());
                // Align cut to a 256-slot stripe boundary so sibling workers do
                // not contend on the same `slot_locks` stripe.
                if end < changed.len() {
                    let stripe = changed[end - 1].0 >> 8;
                    while end < changed.len() && (changed[end].0 >> 8) == stripe {
                        end += 1;
                    }
                }
                slices.push(&changed[pos..end]);
                pos = end;
            }
            if slices.len() >= 2 {
                slices.par_iter().for_each(|slice| self.sync_changed_serial(slice, false, true));
                return;
            }
        }
        self.sync_changed_serial(&changed, false, true);
    }

    fn sync_changed(&self, changed: &[(u32, u64)], create: bool) {
        if changed.len() == 1 {
            let (idx, handle) = changed[0];
            let mut drop_item = None;
            // One slot is one make, out of the locks' way with the rest of
            // what the slot stopped holding.
            let mut made = None;
            {
                let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
                let sid = (idx as usize >> 8) & (SLOT_LOCKS - 1);
                let _held = StripeHeld::enter();
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the caller verified the page containing `handle` is mapped.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = u64::from(generation) << 32 | u64::from(i);
                let cur = self.keys[idx as usize].load(Ordering::Acquire);
                let noted = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                    None
                } else if tag != VIEW_TAG || key == 0 {
                    drop_item = self.clear_in_stripe(&mut stripe, idx);
                    None
                } else {
                    let view = view_at(i, generation);
                    let this = self.make_view(view, create);
                    let (d, n) = self.write_view_made(&mut stripe, idx, key, &this, None);
                    drop_item = d;
                    made = Some(this);
                    n
                };
                drop(stripe);
                if let Some((wrap_id, chunk)) = noted {
                    self.note_use_chunk(wrap_id, chunk);
                }
            }
            drop(made);
            drop(drop_item);
            return;
        }
        let inline_fast = sync_fast_on();
        // mac: a strict bind (a program `MIX_KEEP_STALE_STRICT` names) is
        // answered on the thread that made it (`crate::keep_stale::strict_now`
        // is that thread's), and the split below runs its buckets on rayon's
        // threads, which would not see it: such a bind takes the serial path,
        // the same writes in the same order. One bind never holds the 192 slots
        // the split asks for (`descriptor_split::MIN_SLOTS`), so this costs a
        // check.
        if crate::keep_stale::strict_now() {
            self.sync_changed_serial(changed, create, inline_fast);
            return;
        }
        if changed.len() >= crate::descriptor_split::MIN_SLOTS
            && self.sync_changed_split(changed, create, inline_fast)
        {
            return;
        }
        self.sync_changed_serial(changed, create, inline_fast);
    }

    /// Syncs `changed` in parallel when it holds two or more slot-stripe
    /// buckets: reports whether it split, leaving the caller's own call to make
    /// when every slot falls in one bucket anyway.
    ///
    /// This thread's own bucket runs here rather than on a task of its own: a
    /// spawn and its park/wake is the round trip the split is meant to save,
    /// and the split is asked for 25,000 to 40,000 slot names a world frame.
    fn sync_changed_split(&self, changed: &[(u32, u64)], create: bool, inline_fast: bool) -> bool {
        let (buckets, held) = crate::descriptor_split::split(changed);
        if held < 2 {
            crate::descriptor_split::recycle(buckets);
            return false;
        }
        let own = buckets.iter().position(|b| !b.is_empty()).unwrap_or(0);
        rayon::scope(|s| {
            for (index, bucket) in buckets.iter().enumerate() {
                if index != own && !bucket.is_empty() {
                    s.spawn(move |_| self.sync_changed_serial(bucket, create, inline_fast));
                }
            }
            self.sync_changed_serial(&buckets[own], create, inline_fast);
        });
        crate::descriptor_split::recycle(buckets);
        true
    }

    fn sync_changed_serial(&self, changed: &[(u32, u64)], create: bool, inline_fast: bool) {
        MADE.with(|made| {
            let mut made = made.borrow_mut();
            self.sync_changed_batch(changed, create, inline_fast, &mut made);
        });
    }

    /// [`MetalHeap::sync_changed_serial`] with the thread's makes given
    /// (`crate::descriptor::makes`): every slot of the batch that names the
    /// same record is given the one make of it, which is what the call would
    /// have made for each of them.
    fn sync_changed_batch(&self, changed: &[(u32, u64)], create: bool, inline_fast: bool, made: &mut Batches) {
        // What the last batch made, if anything is left of it: dropped here,
        // where no lock a make is written under is held.
        made.clear();
        let mut drops = Vec::new();
        let inline_fast = !self.sampler && inline_fast;
        let mut slots_made = 0u64;
        {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let _wrap_cache = crate::metal::memory::WrapCacheGuard::enter();
            let mut noted: Vec<(u64, u32)> = Vec::new();
            let mut stripe_live: Vec<(u32, u64)> = Vec::new();
            let mut stripe_ids: Vec<usize> = Vec::new();
            // The records of this strip whose make the batch has not made yet,
            // in the order their slots come: their make's place (taken, still
            // empty), their view's place and generation, and their key. One
            // `VIEWS` read for all of them.
            let mut pending: Vec<(usize, (u32, u32), u64)> = Vec::new();
            let epoch_before = crate::metal::memory::wrap_epoch();
            let mut pos = 0usize;
            while pos < changed.len() {
                let sid = (changed[pos].0 as usize >> 8) & (SLOT_LOCKS - 1);
                let mut end_pos = pos + 1;
                while end_pos < changed.len() && ((changed[end_pos].0 as usize >> 8) & (SLOT_LOCKS - 1)) == sid {
                    end_pos += 1;
                }
                let _held = StripeHeld::enter();
                let mut stripe = self.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner());
                stripe_live.clear();
                stripe_ids.clear();
                pending.clear();
                for &(idx, handle) in &changed[pos..end_pos] {
                    // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
                    // SAFETY: the caller verified the page containing `handle` is mapped.
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let key = u64::from(generation) << 32 | u64::from(i);
                    let cur = self.keys[idx as usize].load(Ordering::Acquire);
                    if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                        continue;
                    }
                    if tag != VIEW_TAG || key == 0 {
                        if let Some(d) = self.clear_in_stripe(&mut stripe, idx) {
                            drops.push(d);
                        }
                    } else if inline_fast && let Some((addr, size)) = super::inline::constant_parts(i, generation) {
                        let stand = stand_in(0).unwrap_or(0);
                        let id = made
                            .inline
                            .id(key, || self.make_inline(addr, u64::from(size), stand, false, false, false));
                        slots_made += 1;
                        let (d, n) = self.write_inline_made(
                            &mut stripe,
                            idx,
                            key,
                            made.inline.get(id),
                            [0; 4],
                            4,
                            epoch_before,
                        );
                        if let Some(d) = d {
                            drops.push(d);
                        }
                        if let Some(n) = n {
                            noted.push(n);
                        }
                    } else if inline_fast
                        && let Some((shape_id, addr)) = super::inline::placed_parts(i, generation)
                        && let Some(pm) = placed_buf_meta(shape_id)
                    {
                        let va = addr.wrapping_add(pm.buf_offset);
                        let words = if pm.has_host_range {
                            let ha = addr.wrapping_add(pm.host_offset);
                            [ha as u32, (ha >> 32) as u32 & 0xFFFF, pm.records_word, 0]
                        } else {
                            [0, 0, pm.records_word, 0]
                        };
                        let id = made.inline.id(key, || {
                            self.make_inline(va, pm.buf_size, pm.stand_in, true, pm.unordered, !pm.unordered)
                        });
                        slots_made += 1;
                        let (d, n) = self.write_inline_made(
                            &mut stripe,
                            idx,
                            key,
                            made.inline.get(id),
                            words,
                            pm.stride_val,
                            epoch_before,
                        );
                        if let Some(d) = d {
                            drops.push(d);
                        }
                        if let Some(n) = n {
                            noted.push(n);
                        }
                    } else {
                        stripe_live.push((idx, key));
                        // The make of the record, or its place taken for the
                        // one this strip makes below, once its view is pinned.
                        let made_before = made.views.len();
                        let id = made.views.id(key, Made::default);
                        if made.views.len() != made_before {
                            pending.push((id, (i, generation), key));
                        }
                        stripe_ids.push(id);
                    }
                }
                if !pending.is_empty() {
                    // One `VIEWS` read for every record of the strip whose
                    // make the batch has not made: each is pinned once, and
                    // its make given to every slot that names it.
                    let records: Vec<(u32, u32)> = pending.iter().map(|&(_, parts, _)| parts).collect();
                    let pins = super::views_at_batch(&records);
                    debug_assert_eq!(pins.len(), pending.len(), "a pin a queued record");
                    for ((id, _, _), pin) in pending.iter().zip(pins) {
                        made.views.fill(*id, self.make_view(pin, create));
                    }
                }
                debug_assert_eq!(stripe_live.len(), stripe_ids.len(), "a make for every slot of the strip");
                for (&(idx, key), &id) in stripe_live.iter().zip(&stripe_ids) {
                    // With the fast path off this is the whole sync, so it reads the
                    // epoch per slot, as it did before the fast path hoisted it.
                    slots_made += 1;
                    let (drop_item, use_item) = self.write_view_made(
                        &mut stripe,
                        idx,
                        key,
                        made.views.get(id),
                        inline_fast.then_some(epoch_before),
                    );
                    if let Some(d) = drop_item {
                        drops.push(d);
                    }
                    if let Some(u) = use_item {
                        noted.push(u);
                    }
                }
                pos = end_pos;
            }
            if !noted.is_empty() {
                self.note_uses_batch(&mut noted);
            }
        }
        drop(drops);
        super::reports::made_once(made.len() as u64, slots_made);
        // The batch's makes, dropped outside the locks they were made under:
        // a view's pin and a texture's reference go here.
        made.clear();
    }

    #[inline]
    /// Slot `idx` now holds a reference to shadow `shadow` (0: none); the one
    /// it held before goes back (`MIX_METAL_SHADOW_REFS=1`).
    fn set_slot_shadow(&self, idx: usize, shadow: u64) {
        if !shadow_refs() && shadow == 0 {
            return;
        }
        let old = self.slot_shadows[idx].swap(shadow, Ordering::AcqRel);
        if old != 0 {
            shadow_unref(old);
        }
    }

    fn chunk_has_wrap(&self, chunk: u32, wrap_id: u64) -> bool {
        for s in &self.chunk_seen[chunk as usize] {
            if s.load(Ordering::Acquire) == wrap_id {
                return true;
            }
        }
        false
    }

    #[inline]
    fn chunk_mark_wrap(&self, chunk: u32, wrap_id: u64) {
        let row = &self.chunk_seen[chunk as usize];
        for s in row {
            let cur = s.load(Ordering::Relaxed);
            if cur == wrap_id {
                return;
            }
            if cur == 0 && s.compare_exchange(0, wrap_id, Ordering::Release, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        let slot = ((wrap_id ^ (wrap_id >> 17)) as usize) & 7;
        row[slot].store(wrap_id, Ordering::Release);
    }

    /// Clears slot `index` to unwritten while holding `BUILDING.read()` and its stripe lock.
    fn clear_in_stripe(
        &self,
        stripe: &mut SlotTextures,
        index: u32,
    ) -> Option<Dropped> {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        self.slot_wraps[idx_u].store(0, Ordering::Relaxed);
        self.slot_nulls[idx_u].store(0, Ordering::Relaxed);
        self.note_stand(idx_u, None);
        self.buffer_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), unwritten(self.sampler)) };
        // A cleared slot shows no picture at all, kept or otherwise.
        self.note_kept(idx_u, None);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write([0; 4]) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(0) };
        }
        self.set_key(idx_u, 0);
        (old_tex.is_some() || old_depth.is_some()).then_some((old_tex, old_depth))
    }

    /// The make of a record named whole (a `View::Constant` or a non-typed
    /// `View::Placed` buffer view, the inline path's): what its memory
    /// resolves to, and the wrap, null view and miss the slot keeps. The same
    /// for every slot that names the record, so a batch makes it once.
    fn make_inline(
        &self,
        va: u64,
        size: u64,
        stand: u64,
        null_view_always_stand: bool,
        unordered: bool,
        compact_srv: bool,
    ) -> InlineMade {
        pages::name_holding(va, size);
        let place = if compact_srv {
            crate::metal::memory::translate_buffer_srv(va, size)
        } else {
            crate::metal::memory::translate(va, size)
        };
        match place {
            Some(p) => InlineMade {
                entry: Entry { gpu: p.gpu, view: stand, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) },
                wrap_id: p.wrap_id,
                null_view: stand,
                uav: if unordered { UAV_BIT } else { 0 },
                missed_va: 0,
            },
            None => InlineMade {
                entry: Entry { gpu: 0, view: stand, metadata: 0 },
                wrap_id: 0,
                null_view: if null_view_always_stand { stand } else { 0 },
                uav: 0,
                missed_va: va,
            },
        }
    }

    /// Zero-allocation fast path for inline `View::Constant` and non-typed
    /// `View::Placed` buffer views: writes the batch's make of the slot's
    /// record (`make_inline`) into slot `index` while holding `BUILDING.read`
    /// and the stripe lock.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn write_inline_made(
        &self,
        stripe: &mut SlotTextures,
        index: u32,
        key: u64,
        made: &InlineMade,
        words: [u32; 4],
        stride_val: u32,
        epoch_before: u64,
    ) -> (Option<Dropped>, Option<(u64, u32)>) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let InlineMade { entry, wrap_id, null_view, uav, missed_va } = *made;
        let mut old_tex = None;
        let mut old_depth = None;
        if (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
            old_tex = stripe.remove(&index);
            if let Some(old) = &old_tex {
                crate::metal::texture::remove_slot(old);
            }
        }
        if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        self.slot_wraps[idx_u].store(wrap_id | uav, Ordering::Relaxed);
        // This path is for buffers alone (a `View::Constant` and a placed
        // buffer view that is not typed, which `placed_buf_meta` refuses): the
        // stand-in texture buffer they take is by design.
        self.buffer_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), entry) };
        // This path keeps no picture (`write_view_made` is where a slot
        // keeps one): whatever it kept before is replaced here.
        self.note_kept(idx_u, None);
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot.
            unsafe { strides.at.cast::<u32>().add(idx_u).write(stride_val) };
        }
        if missed_va != 0 {
            let heap_addr = self as *const MetalHeap as usize;
            let page = missed_va >> 16;
            let retry_now = {
                note_missed_slot(page, heap_addr, index);
                crate::metal::memory::wrap_epoch() != epoch_before
                    && crate::metal::memory::translate(missed_va, 1).is_some()
            };
            if retry_now {
                self.set_key(idx_u, FORGOTTEN_KEY);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else {
                self.set_key(idx_u, key);
            }
        } else {
            self.set_key(idx_u, key);
        }
        let drop_item = (old_tex.is_some() || old_depth.is_some()).then_some((old_tex, old_depth));
        (drop_item, wrap_noted)
    }

    /// The make of the record `key` names, from its view (none: a record
    /// whose view is no longer current): the entry the view resolves to, what
    /// that asks of the slot, and the address words and stride the view
    /// writes. It depends on the record and not on the slot, so a sync's
    /// batch makes it once for every slot that names it ([`Batches`]); the
    /// pin it is given keeps the view's resources until the batch ends.
    fn make_view(&self, view: Option<super::ViewPin>, create: bool) -> Made {
        // Before the make, as every slot read it before its own: a make that
        // creates a GPU target bumps the epoch, and a slot that deferred on
        // that target is then made again at once (`write_view_made`).
        let target_epoch_before = crate::metal::texture::target_epoch();
        let mut meta = SlotMeta::default();
        let entry = match view.as_deref() {
            Some(v) => entry(v, self.sampler, &mut meta, create),
            None => unwritten(self.sampler),
        };
        static BUFFER_METADATA_ONCE: OnceLock<bool> = OnceLock::new();
        let combined = if self.memory.is_some()
            && self.strides.is_some()
            && *BUFFER_METADATA_ONCE.get_or_init(|| crate::switch::on("MIX_METAL_BUFFER_METADATA_ONCE"))
        {
            view.as_deref().and_then(|v| {
                super::host::buffer_address_and_stride(v, crate::shader_cache::descriptor_as_data())
            })
        } else {
            None
        };
        let words = if let Some((words, _)) = combined {
            words
        } else if self.memory.is_some() {
            static BVH_ROOTS: OnceLock<bool> = OnceLock::new();
            let bvh_roots = *BVH_ROOTS.get_or_init(|| crate::switch::on("MIX_METAL_BVH_ROOT_VIEWS"));
            shader_address_words(view.as_deref(), crate::shader_cache::descriptor_as_data(), bvh_roots)
        } else {
            [0; 4]
        };
        let stride = if let Some((_, stride)) = combined {
            stride
        } else if self.strides.is_some() {
            view.as_deref().map_or(0, |v| super::host::view_stride(v) | super::host::view_kind(v))
        } else {
            0
        };
        Made { entry, meta, words, stride, view, target_epoch_before }
    }

    /// Writes the batch's make of the record `key` (`make_view`) into slot
    /// `index` while holding `BUILDING.read()` and its stripe lock.
    #[allow(clippy::type_complexity)]
    fn write_view_made(
        &self,
        stripe: &mut SlotTextures,
        index: u32,
        key: u64,
        made: &Made,
        epoch_before: Option<u64>,
    ) -> (Option<Dropped>, Option<(u64, u32)>) {
        let idx_u = index as usize;
        let bit = 1u64 << (idx_u & 63);
        let had_tex = (self.tex_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0;
        let mut old_tex = None;
        let mut old_depth = None;
        let view = made.view.as_deref();
        let meta = &made.meta;
        // `Some` is the fast path's one read for the whole sync; `None` reads it
        // here, for this slot, as every write did before the fast path shared it.
        let epoch_before = epoch_before.unwrap_or_else(crate::metal::memory::wrap_epoch);
        // The make's own read, before it: a target it created is one this slot
        // can be made to show at once.
        let target_epoch_before = made.target_epoch_before;
        let null_view = meta.null_view;
        // mac: a texture slot whose own new picture is not made yet keeps the
        // one it showed (`MIX_METAL_KEEP_STALE`), as a replaced larp
        // handle's slots do, instead of a 1x1 stand-in over zeros. The slot is
        // still marked FORGOTTEN, so the next draw that samples it makes the
        // copy. A slot the title has rebound to a *different* texture keeps
        // nothing (`crate::keep_stale`): see the rule below.
        // A writable view, a depth slot and a texback slot keep the stand-in:
        // a write into a picture the title no longer owns, or into a copy the
        // cache holds, is worse than zeros.
        let writable = matches!(
            view,
            Some(super::View::Unordered(..)) | Some(super::View::Placed(true, ..))
        );
        let (keeps, other, refused_other) = if meta.deferred && !writable && keep_stale() {
            let bit = 1u64 << (idx_u & 63);
            // SAFETY: inside our entries.
            let prev = unsafe { self.entries.add(idx_u).read() };
            let prev_null = self.slot_nulls[idx_u].load(Ordering::Relaxed);
            // Whether the picture this slot shows is another texture's than
            // the one its record now names: the case the rule below refuses, so
            // that a shader reads the texture that resource is, or its null
            // view's zeros, as D3D12 would.
            let shows = stripe.get(&index).map(|t| t.memory);
            let other = crate::keep_stale::other_texture(meta.deferred_memory, shows);
            // The picture may stand in only for the slot's own texture, whose
            // copy or target is late: `MIX_GHOST_FIX` (on by default) drops
            // it where the title has rebound the slot to another texture, so
            // the draw shows that texture — made by its own recording, which
            // mirrors a slot without a picture before it encodes
            // (`needs_mirror`) — or D3D12's zeros while there is nothing to
            // make. `MIX_KEEP_STALE_STRICT` narrows the same case for the
            // programs it names.
            let own = !crate::keep_stale::refuse_rebound(
                ghost_fix() || crate::keep_stale::strict_now(),
                meta.deferred_memory,
                shows,
            );
            // The keep the slot's own picture would get: the narrowing above
            // removes only the case where it is not, which is what the frame
            // line counts as a refused one.
            let would_keep = self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit == 0
                && self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit == 0
                && crate::keep_stale::keeps_last_picture(
                    had_tex,
                    prev.view != 0 && prev.view != prev_null,
                    prev_null,
                    null_view,
                    true,
                );
            (would_keep && own, other, would_keep && !own)
        } else {
            (false, false, false)
        };
        let (entry, new_tex) = if keeps {
            KEPT_STALE.fetch_add(1, Ordering::Relaxed);
            // Of those, the ones kept because that picture is the texture the
            // view names (`slots_kept_same`): every keep with `MIX_GHOST_FIX`
            // on, and the rest of the KEEP_STALE case a run turned it off for.
            if !other {
                KEPT_SAME.fetch_add(1, Ordering::Relaxed);
            }
            // The entry keeps the old picture's view, and its texture stays in
            // the slot's own map (`same_tex` below), so nothing is taken out.
            // SAFETY: inside our entries.
            let kept = unsafe { self.entries.add(idx_u).read() };
            (kept, stripe.get(&index).cloned())
        } else {
            // A picture the slot could have kept were it the slot's own
            // texture, refused because it is another resource's
            // (`slots_refused_other`): the slots this rule changes.
            if refused_other {
                REFUSED_OTHER.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(why) = meta.stand_in {
                stood_in(why);
            }
            (made.entry, meta.texture.clone())
        };
        // The entry kept is the old one: so is its shadow; the reference taken
        // for the new view goes back (`MIX_METAL_SHADOW_REFS`).
        let new_shadow = if keeps {
            if meta.shadow != 0 {
                shadow_unref(meta.shadow);
            }
            None
        } else {
            Some(meta.shadow)
        };
        // Which slots a draw reads a kept picture through, and which of those
        // are another texture's, for the frame line's count by program
        // (`MIX_STANDIN_BY_PROGRAM`).
        self.note_kept(idx_u, keeps.then_some(other));
        // Why this slot's own picture is not there, for the frame line's
        // `stuck_why`: a slot that kept the picture it showed before is the
        // same reason, and one that has its picture records none.
        self.note_stand(idx_u, meta.stand_in);
        let new_depth = meta.depth.clone();
        let new_texback = meta.texback;
        let wrap_id = meta.wrap_id;
        let words = made.words;
        let stride_val = made.stride;
        let has_view = view.is_some();
        self.slot_nulls[idx_u].store(null_view, Ordering::Relaxed);
        let uav = if meta.uav { UAV_BIT } else { 0 };
        self.slot_wraps[idx_u].store(wrap_id | uav, Ordering::Relaxed);
        if let Some(shadow) = new_shadow {
            self.set_slot_shadow(idx_u, shadow);
        }
        let chunk = index >> WRAP_CHUNK_SHIFT;
        let wrap_noted = (wrap_id != 0 && !self.chunk_has_wrap(chunk, wrap_id)).then_some((wrap_id, chunk));
        if new_tex.is_some() || had_tex {
            let same_tex = match (if had_tex { stripe.get(&index) } else { None }, new_tex.as_ref()) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same_tex {
                old_tex = match new_tex {
                    Some(t) => {
                        crate::metal::texture::add_slot(&t);
                        self.tex_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
                        stripe.insert(index, t)
                    }
                    None => {
                        self.tex_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
                        stripe.remove(&index)
                    }
                };
                if let Some(old) = &old_tex {
                    crate::metal::texture::remove_slot(old);
                }
            }
        }
        if let Some(dt) = new_depth {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, dt);
            self.depth_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.depth_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            old_depth = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.depth_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        if let Some(tb) = new_texback {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).insert(index, tb);
            self.texback_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else if (self.texback_bits[idx_u >> 6].load(Ordering::Relaxed) & bit) != 0 {
            self.texback_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index);
            self.texback_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        // A raw or structured buffer view's stand-in is by design; every other
        // view's is content the slot has not got (`buffer_by_design`).
        if meta.buffer_by_design {
            self.buffer_bits[idx_u >> 6].fetch_or(bit, Ordering::Release);
        } else {
            self.buffer_bits[idx_u >> 6].fetch_and(!bit, Ordering::Release);
        }
        // SAFETY: inside our entries.
        unsafe { write_entry(self.entries.add(idx_u), entry) };
        if let Some((_, addresses, _)) = &self.memory {
            // SAFETY: the view addresses hold 16 bytes per slot.
            unsafe { addresses.at.cast::<[u32; 4]>().add(idx_u).write(words) };
        }
        if let Some(strides) = &self.strides {
            // SAFETY: the stride table holds a dword per slot; publish after `entries`
            // and `addresses` so `buffer_guard` never observes a non-zero stride early.
            unsafe { (&*strides.at.cast::<AtomicU32>().add(idx_u)).store(stride_val, Ordering::Release) };
        }
        if meta.missed_va != 0 {
            let heap_addr = self as *const MetalHeap as usize;
            let page = meta.missed_va >> 16;
            let retry_now = {
                note_missed_slot(page, heap_addr, index);
                crate::metal::memory::wrap_epoch() != epoch_before
                    && crate::metal::memory::translate(meta.missed_va, 1).is_some()
            };
            if retry_now {
                self.set_key(idx_u, FORGOTTEN_KEY);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else if meta.deferred {
                // No copy yet: the next draw that samples this slot makes it.
                self.set_key(idx_u, FORGOTTEN_KEY);
            } else {
                self.set_key(idx_u, if has_view { key } else { 0 });
            }
        } else if meta.deferred_target_memory != 0 || meta.skip_speculative_target {
            let mut retry_now = false;
            if meta.deferred_target_memory != 0 {
                let heap_addr = self as *const MetalHeap as usize;
                note_deferred_target(meta.deferred_target_memory, heap_addr, index);
                retry_now = crate::metal::texture::target_epoch() != target_epoch_before
                    && crate::metal::texture::has_target_at(meta.deferred_target_memory);
            }
            if retry_now {
                self.set_key(idx_u, FORGOTTEN_KEY);
                self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                self.forgotten_epoch.store(u64::MAX, Ordering::Release);
            } else if meta.skip_speculative_target {
                self.set_key(idx_u, DEFERRED_TARGET_KEY);
            } else {
                self.set_key(idx_u, FORGOTTEN_KEY);
            }
        } else if meta.deferred {
            self.set_key(idx_u, FORGOTTEN_KEY);
        } else {
            self.set_key(idx_u, if has_view { key } else { 0 });
        }
        let drop_item = (old_tex.is_some() || old_depth.is_some()).then_some((old_tex, old_depth));
        // The copy this slot asked for brought nothing for want of the title
        // texture's memory: it keeps its stand-in under its own key (nothing
        // re-mirrors it) and waits there for that memory, to be woken when it
        // arrives (`MIX_METAL_STANDIN_FIX`, [`Self::wake_stand_ins`]).
        if meta.retry_resource != 0 {
            match self.retry.lock().unwrap_or_else(|e| e.into_inner()).note(index, meta.retry_resource) {
                crate::standin_retry::Noted::Queued => note_retry_queued(),
                crate::standin_retry::Noted::Dropped => note_retry_dropped(),
                crate::standin_retry::Noted::Held | crate::standin_retry::Noted::Given => {}
            }
        }
        (drop_item, wrap_noted)
    }

    /// Wakes, once a frame, the slots whose copy brought nothing for want of
    /// the title texture's memory, now that it is placed
    /// (`MIX_METAL_STANDIN_FIX`, [`crate::standin_retry`]): at most
    /// `per_frame` slots a frame, each made again here, the way a slot waiting
    /// on a GPU target is woken when that target is created
    /// ([`wake_target_memory`]). A slot whose record names no texture, or names
    /// one whose memory is still not placed, keeps its stand-in and stays
    /// queued: it is not rebuilt. A slot woken [`crate::standin_retry::MAX_WAKES`]
    /// times without its picture is left alone, and one whose record page is
    /// not mapped stays queued.
    pub(crate) fn wake_stand_ins(&self, frame: u64, start: u64, step: u64) {
        if self.retried.swap(frame, Ordering::AcqRel) == frame {
            return;
        }
        // A refusal still holds new copies off, and a make needs room in the
        // cache: waking these now would only be refused, and they would leave
        // the queue marked as repaired (`MIX_METAL_TEXTURE_CACHE_MB`).
        if crate::metal::texture::waiting_after_refusal() || !crate::metal::texture::speculative_room() {
            // Counted, so a window that woke nothing says whether it was held
            // back here every frame or had no slot to ask for.
            RETRIES_REFUSED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let woken = {
            let mut retry = self.retry.lock().unwrap_or_else(|e| e.into_inner());
            if retry.is_empty() {
                return;
            }
            retry.ready(
                |resource| {
                    crate::standin_retry::memory_placed(
                        crate::resource::texture_memory(resource as This).map(|(at, _)| at as usize),
                    )
                },
                crate::standin_retry::per_frame(),
            )
        };
        if woken.is_empty() {
            return;
        }
        WOKEN.fetch_add(woken.len() as u64, Ordering::Relaxed);
        let mut slots: Vec<(u32, u64)> = Vec::with_capacity(woken.len());
        let mut unmapped: Vec<(u32, usize)> = Vec::new();
        for &(index, resource) in &woken {
            let at = start + u64::from(index) * step;
            if crate::host::source_region(at as usize).1 {
                if self.forget_failed_make(index) {
                    slots.push((index, at));
                }
            } else {
                unmapped.push((index, resource));
            }
        }
        if !unmapped.is_empty() {
            // Its record's page is not mapped, so it cannot be made from here:
            // held, or it would be dropped for good.
            let mut retry = self.retry.lock().unwrap_or_else(|e| e.into_inner());
            for &(index, resource) in &unmapped {
                match retry.note(index, resource) {
                    crate::standin_retry::Noted::Queued => note_retry_queued(),
                    crate::standin_retry::Noted::Dropped => note_retry_dropped(),
                    crate::standin_retry::Noted::Held | crate::standin_retry::Noted::Given => {}
                }
            }
        }
        if slots.is_empty() {
            return;
        }
        // Ascending, so slots of one stripe share one lock and one pass
        // (`sync_changed_serial`).
        slots.sort_unstable_by_key(|&(index, _)| index);
        RETRIES_ASKED.fetch_add(slots.len() as u64, Ordering::Relaxed);
        crate::metal::texture::speculative(|| self.sync_changed(&slots, true));
        let mut landed = 0u64;
        let mut unrepaired = 0u64;
        for &(index, _) in &slots {
            if self.stands_in(index) {
                unrepaired += 1;
            } else {
                landed += 1;
            }
        }
        RETRIES_LANDED.fetch_add(landed, Ordering::Relaxed);
        RETRIES_UNREPAIRED.fetch_add(unrepaired, Ordering::Relaxed);
    }

    /// Allow one retry of the record already mirrored into this slot.
    fn forget_failed_make(&self, index: u32) -> bool {
        let idx = index as usize;
        let _held = StripeHeld::enter();
        let _stripe = self.slot_locks[(idx >> 8) & (SLOT_LOCKS - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.stand_in_reason(index) != Some(StandIn::MakeFailed) {
            return false;
        }
        // The ordinary sync skips a record whose key already matches. Only
        // clear a failed make under the same lock that publishes a new view.
        self.set_key(idx, FORGOTTEN_KEY);
        true
    }

    /// Makes slot `index`'s entry from the title's record at `handle`.
    pub(crate) fn mirror(&self, index: u32, handle: u64) {
        if index >= self.count {
            return;
        }
        // SAFETY: the caller passes a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let slot = &self.keys[index as usize];
        let cur = slot.load(Ordering::Acquire);
        if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
            return;
        }
        let mut made = None;
        let drop_item = {
            let _building = crate::metal::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let _held = StripeHeld::enter();
            let mut stripe = self.slot_locks[(index as usize >> 8) & (SLOT_LOCKS - 1)].lock().unwrap_or_else(|e| e.into_inner());
            // Re-read under the stripe lock so a slower thread cannot overwrite a newer record.
            // SAFETY: the caller passes a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            let cur = slot.load(Ordering::Acquire);
            let (drop_item, noted) = if (tag == VIEW_TAG && key != 0 && cur == key) || ((tag != VIEW_TAG || key == 0) && cur == 0) {
                (None, None)
            } else if tag != VIEW_TAG || key == 0 {
                (self.clear_in_stripe(&mut stripe, index), None)
            } else {
                let view = view_at(i, generation);
                let this = self.make_view(view, false);
                let written = self.write_view_made(&mut stripe, index, key, &this, None);
                made = Some(this);
                written
            };
            drop(stripe);
            if let Some((wrap, chunk)) = noted {
                self.note_use_chunk(wrap, chunk);
            }
            drop_item
        };
        drop(made);
        drop(drop_item);
    }

    /// Empties every slot that names `t`, overwrites its GPU entry with a live
    /// 1x1 stand-in matching `t`'s texture kind and scalar type before `t`'s
    /// last `Arc` drops, and marks it for re-resolution; returns how many. The
    /// freed texture's resource id is then in no slot, and the next draw that
    /// samples one of them makes a new copy (`MIX_METAL_TEXTURE_CULL`).
    #[cfg(test)]
    pub(crate) fn strip_texture(&self, t: &Arc<crate::metal::texture::MetalTexture>) -> usize {
        self.strip_texture_requeue(t, false)
    }

    /// Like [`MetalHeap::strip_texture`], optionally re-queueing every stripped
    /// slot in `self.forgotten` so the next `sync_forgotten` (before the next
    /// submission or heap-direct draw) immediately redirects those slots to a
    /// replacement texture (e.g. a remade target).
    /// Batch version of [`strip_texture_requeue`]:
    /// acquires each `slot_locks` stripe once across the entire batch of
    /// evicted textures instead of scanning all 64 stripes per texture.
    pub(crate) fn strip_textures_batch(&self, batch: &[Arc<crate::metal::texture::MetalTexture>], demote: bool) -> usize {
        if batch.is_empty() {
            return 0;
        }
        let mut by_ptr: HashMap<usize, (&Arc<crate::metal::texture::MetalTexture>, Entry, usize)> =
            HashMap::with_capacity(batch.len());
        for t in batch {
            let fallback = if self.sampler {
                unwritten(true)
            } else {
                Entry { view: null_texture(t.kind, t.console_format, false).unwrap_or(0), ..Entry::default() }
            };
            by_ptr.insert(Arc::as_ptr(t) as usize, (t, fallback, 0));
        }
        let mut total_gone = 0usize;
        let mut demoted = Vec::new();
        let mut old_arcs = Vec::new();
        let mut old_depths = Vec::new();
        for stripe in self.slot_locks.iter() {
            let mut s = stripe.lock().unwrap_or_else(|e| e.into_inner());
            if s.is_empty() {
                continue;
            }
            let mut stripe_gone: Vec<(u32, usize, Entry)> = Vec::new();
            for (&index, arc) in s.iter() {
                let ptr = Arc::as_ptr(arc) as usize;
                if let Some(&(_, fb, _)) = by_ptr.get(&ptr) {
                    stripe_gone.push((index, ptr, fb));
                }
            }
            if stripe_gone.is_empty() {
                continue;
            }
            for (index, ptr, fallback) in stripe_gone {
                if let Some(old) = s.remove(&index) {
                    old_arcs.push(old);
                    if let Some(entry) = by_ptr.get_mut(&ptr) {
                        entry.2 += 1;
                    }
                }
                let idx = index as usize;
                if idx < self.count as usize {
                    let bit = 1u64 << (idx & 63);
                    self.tex_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                    if (self.depth_bits[idx >> 6].load(Ordering::Relaxed) & bit) != 0 {
                        if let Some(d) = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index) {
                            old_depths.push(d);
                        }
                        self.depth_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                    }
                    // SAFETY: inside our entries.
                    unsafe { write_entry(self.entries.add(idx), fallback) };
                    // The texture the picture came from is gone: the slot shows
                    // a stand-in, not a kept picture any more.
                    self.note_kept(idx, None);
                    self.set_key(idx, FORGOTTEN_KEY);
                    if demote && !self.sampler {
                        demoted.push(index);
                    }
                }
                total_gone += 1;
            }
        }
        if !demoted.is_empty() {
            self.demoted.lock().unwrap_or_else(|e| e.into_inner()).extend(demoted);
        }
        {
            let mut ds = self.depth_slots.write().unwrap_or_else(|e| e.into_inner());
            if !ds.is_empty() {
                let extra: Vec<u32> = ds
                    .iter()
                    .filter(|(_, (dt, _))| by_ptr.contains_key(&(Arc::as_ptr(dt) as usize)))
                    .map(|(&i, _)| i)
                    .collect();
                for index in extra {
                    if let Some(d) = ds.remove(&index) {
                        old_depths.push(d);
                    }
                    let idx = index as usize;
                    if idx < self.count as usize {
                        self.depth_bits[idx >> 6].fetch_and(!(1u64 << (idx & 63)), Ordering::Release);
                    }
                }
            }
        }
        for (_, (t, _, count)) in by_ptr {
            for _ in 0..count {
                crate::metal::texture::remove_slot(t);
            }
        }
        drop(old_arcs);
        drop(old_depths);
        total_gone
    }

    pub(crate) fn strip_texture_requeue(&self, t: &Arc<crate::metal::texture::MetalTexture>, requeue: bool) -> usize {
        let fallback = if self.sampler {
            unwritten(true)
        } else {
            Entry { view: null_texture(t.kind, t.console_format, false).unwrap_or(0), ..Entry::default() }
        };
        let mut gone = Vec::new();
        let mut old_arcs = Vec::new();
        let mut old_depths = Vec::new();
        for stripe in self.slot_locks.iter() {
            let mut s = stripe.lock().unwrap_or_else(|e| e.into_inner());
            let mut stripe_gone = Vec::new();
            for (&index, arc) in s.iter() {
                if Arc::ptr_eq(arc, t) {
                    stripe_gone.push(index);
                }
            }
            if stripe_gone.is_empty() {
                continue;
            }
            for index in stripe_gone {
                if let Some(old) = s.remove(&index) {
                    old_arcs.push(old);
                }
                let idx = index as usize;
                if idx < self.count as usize {
                    let bit = 1u64 << (idx & 63);
                    self.tex_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                    if (self.depth_bits[idx >> 6].load(Ordering::Relaxed) & bit) != 0 {
                        if let Some(d) = self.depth_slots.write().unwrap_or_else(|e| e.into_inner()).remove(&index) {
                            old_depths.push(d);
                        }
                        self.depth_bits[idx >> 6].fetch_and(!bit, Ordering::Release);
                    }
                    // Overwrite the entry atomically with a live 1x1 stand-in so
                    // no shader can read a dead `MTLResourceID` after `t` drops.
                    // SAFETY: inside our entries.
                    unsafe { write_entry(self.entries.add(idx), fallback) };
                    // The texture the picture came from is gone: the slot shows
                    // a stand-in, not a kept picture any more.
                    self.note_kept(idx, None);
                    // The record has not changed: mark the slot to be made again.
                    self.set_key(idx, FORGOTTEN_KEY);
                }
                gone.push(index);
            }
        }
        // Defensively clear any depth_slots entry naming `t` that did not live
        // in `slot_locks`.
        {
            let mut ds = self.depth_slots.write().unwrap_or_else(|e| e.into_inner());
            let extra: Vec<u32> = ds.iter().filter(|(_, (dt, _))| Arc::ptr_eq(dt, t)).map(|(&i, _)| i).collect();
            for index in extra {
                if let Some(d) = ds.remove(&index) {
                    old_depths.push(d);
                }
                let idx = index as usize;
                if idx < self.count as usize {
                    self.depth_bits[idx >> 6].fetch_and(!(1u64 << (idx & 63)), Ordering::Release);
                }
            }
        }
        for _ in 0..old_arcs.len() {
            crate::metal::texture::remove_slot(t);
        }
        if !gone.is_empty() && requeue {
            self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&gone);
            self.forgotten_epoch.store(u64::MAX, Ordering::Release);
        }
        drop(old_depths);
        drop(old_arcs);
        gone.len()
    }

    /// Marks every slot that names `t` to be made again from its record by
    /// the next `sync_forgotten`, and leaves its entry as it is: the slot
    /// keeps showing `t` until then, where [`MetalHeap::strip_texture`] puts
    /// a stand-in. Three callers, one per switch: a copy replaced in the
    /// texture cache by one of the same key
    /// (`MIX_METAL_TEXTURE_VIEWED_MIPS=1`), where the slot finds the new
    /// copy; a handle's texture whose levels grew in place
    /// (`MIX_LARP_MIPS_IN_PLACE=1`, `crate::metal::larp_textures`), the
    /// same texture viewed from a finer level; and a handle's texture
    /// replaced under `MIX_LARP_MIPS_LINGER=1`, which keeps the old
    /// picture rather than a 1x1 stand-in.
    pub(crate) fn requeue_texture(&self, t: &Arc<crate::metal::texture::MetalTexture>) -> usize {
        let mut again = Vec::new();
        for stripe in self.slot_locks.iter() {
            let s = stripe.lock().unwrap_or_else(|e| e.into_inner());
            for (&index, arc) in s.iter() {
                if Arc::ptr_eq(arc, t) && index < self.count {
                    self.set_key(index as usize, FORGOTTEN_KEY);
                    again.push(index);
                }
            }
        }
        if !again.is_empty() {
            self.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&again);
            self.forgotten_epoch.store(u64::MAX, Ordering::Release);
        }
        again.len()
    }

    /// Records that chunk `chunk` of this heap references wrap `wrap_id`, then
    /// publishes `wrap_id` in `chunk_seen[chunk]` so subsequent slots in this
    /// chunk referencing the same wrap skip `USES` completely.
    fn note_use_chunk(&self, wrap_id: u64, chunk: u32) {
        let me = self as *const MetalHeap as usize;
        {
            let mut uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
            uses.get_or_insert_with(UseMap::default).entry(wrap_id).or_default().insert((me, chunk));
        }
        self.chunk_mark_wrap(chunk, wrap_id);
    }

    /// Records a batch of `(wrap_id, chunk)` uses grouped by shard so each
    /// shard lock is acquired at most once per batch.
    fn note_uses_batch(&self, items: &mut [(u64, u32)]) {
        let me = self as *const MetalHeap as usize;
        if items.len() == 1 {
            let (wrap_id, chunk) = items[0];
            self.note_use_chunk(wrap_id, chunk);
            return;
        }
        items.sort_unstable_by_key(|&(wrap_id, chunk)| ((wrap_id as usize) & (USE_SHARDS - 1), wrap_id, chunk));
        let mut i = 0;
        while i < items.len() {
            let shard = (items[i].0 as usize) & (USE_SHARDS - 1);
            let mut j = i + 1;
            while j < items.len() && ((items[j].0 as usize) & (USE_SHARDS - 1)) == shard {
                j += 1;
            }
            {
                let mut uses = USES[shard].lock().unwrap_or_else(|e| e.into_inner());
                let map = uses.get_or_insert_with(UseMap::default);
                let mut prev = (0u64, u32::MAX);
                for &(wrap_id, chunk) in &items[i..j] {
                    if (wrap_id, chunk) == prev {
                        continue;
                    }
                    prev = (wrap_id, chunk);
                    map.entry(wrap_id).or_default().insert((me, chunk));
                }
            }
            let mut prev = (0u64, u32::MAX);
            for &(wrap_id, chunk) in &items[i..j] {
                if (wrap_id, chunk) == prev {
                    continue;
                }
                prev = (wrap_id, chunk);
                self.chunk_mark_wrap(chunk, wrap_id);
            }
            i = j;
        }
    }
}

/// A view heap twin of our own with no title slots, for draws and
/// dispatches that bind none (title memory through its page table only).
pub(crate) fn own() -> Option<&'static MetalHeap> {
    static OWN: std::sync::OnceLock<Option<Arc<MetalHeap>>> = std::sync::OnceLock::new();
    OWN.get_or_init(|| MetalHeap::new(false, 0)).as_deref()
}

/// Live heap twins by pinned `Arc::as_ptr` address (`Weak` so upgrading is
/// memory-safe and a moved stack value can never be registered).
static LIVE: Mutex<Option<HashMap<usize, Weak<MetalHeap>>>> = Mutex::new(None);
/// Takes `t` out of every slot that names it, so its last `Arc` can go and the
/// next draw that samples those slots makes its copy again
/// (`MIX_METAL_TEXTURE_CULL`). Each emptied slot is marked for
/// re-resolution, so no draw reads the freed copy's resource id: the slot is
/// made again, with a new copy, before the draw that needs it is recorded.
#[allow(dead_code)]
pub(crate) fn strip_texture(t: &Arc<crate::metal::texture::MetalTexture>) {
    strip_texture_requeue(t, false);
}

/// Batch version of [`strip_texture`] so `cull()` strips dozens of evicted
/// textures in a single pass over all heaps' `slot_locks`.
pub(crate) fn strip_textures_batch(batch: &[Arc<crate::metal::texture::MetalTexture>], demote: bool) {
    if batch.is_empty() {
        return;
    }
    if STRIPES_HELD.with(|c| c.get()) != 0 {
        let mut q = PENDING_STRIPS.lock().unwrap_or_else(|e| e.into_inner());
        for t in batch {
            q.push((t.clone(), false));
        }
        return;
    }
    let heaps: Vec<Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.as_ref().map(|m| m.values().filter_map(std::sync::Weak::upgrade).collect()).unwrap_or_default()
    };
    for h in &heaps {
        h.strip_textures_batch(batch, demote);
    }
}

/// `MIX_METAL_TEXTURE_GPU_TRACE` (the frame summary's `tex_slot_audit`,
/// asked for with the trace on only): over every live view heap now, slots
/// that hold a sampled copy; slots left on a stand-in to be made again
/// (their copy not made, refused or taken out); slots whose copy has seen no
/// upload and no GPU write; slots whose copy is not the one the texture
/// cache holds for its key any more; and slots whose copy holds no mip as
/// fine as its views have named. The copies of the last three are said by
/// the trace, once a state.
pub(crate) fn audit_textures() -> [u64; 5] {
    use crate::metal::texture::{gputrace, viewedmips};
    let mut out = [0u64; 5];
    if !gputrace::on() {
        return out;
    }
    let heaps: Vec<Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.as_ref().map(|m| m.values().filter_map(std::sync::Weak::upgrade).collect()).unwrap_or_default()
    };
    let mut found: Vec<(Arc<crate::metal::texture::MetalTexture>, &'static str, u32)> = Vec::new();
    for h in heaps.iter().filter(|h| !h.sampler) {
        for idx in 0..h.count as usize {
            if h.keys[idx].load(Ordering::Relaxed) == FORGOTTEN_KEY
                && h.tex_bits[idx >> 6].load(Ordering::Relaxed) & (1u64 << (idx & 63)) == 0
            {
                out[1] += 1;
            }
        }
        for stripe in h.slot_locks.iter() {
            let s = stripe.lock().unwrap_or_else(|e| e.into_inner());
            for (&index, t) in s.iter() {
                if t.target {
                    continue;
                }
                out[0] += 1;
                let (tried, gpu, _, lacks) = t.audit_state();
                let what = if !tried && !gpu {
                    out[2] += 1;
                    "audit-not-uploaded"
                } else if !viewedmips::is_current(t) {
                    out[3] += 1;
                    "audit-not-in-cache"
                } else if lacks {
                    out[4] += 1;
                    "audit-lacks-mip"
                } else {
                    continue;
                };
                if found.len() < 64 {
                    found.push((t.clone(), what, index));
                }
            }
        }
    }
    for (t, what, index) in found {
        gputrace::mark_state(&t, what, format_args!("slot={index}"));
    }
    out
}

thread_local! {
    /// How many `slot_locks` stripes this thread holds while it resolves
    /// entries (`texture_of` can replace a texture mid-write).
    static STRIPES_HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// Strips asked for while this thread held a stripe: done once it lets go.
static PENDING_STRIPS: Mutex<Vec<(Arc<crate::metal::texture::MetalTexture>, bool)>> = Mutex::new(Vec::new());
/// Re-queues asked for while this thread held a stripe, as [`PENDING_STRIPS`].
static PENDING_REQUEUES: Mutex<Vec<Arc<crate::metal::texture::MetalTexture>>> = Mutex::new(Vec::new());

/// Marks a stripe held by this thread. Stripping visits every stripe, so a
/// strip asked for under a held stripe (`make_view` -> `entry` ->
/// `texture_of` replacing an aliased or remade target) waited on its own
/// lock forever and froze the loading screen; it is queued instead and runs
/// when the last held stripe is let go. Declare it before the stripe's guard
/// so it drops after it.
pub(crate) struct StripeHeld(());

impl StripeHeld {
    pub(crate) fn enter() -> Self {
        STRIPES_HELD.with(|c| c.set(c.get() + 1));
        StripeHeld(())
    }
}

impl Drop for StripeHeld {
    fn drop(&mut self) {
        let left = STRIPES_HELD.with(|c| {
            let n = c.get().saturating_sub(1);
            c.set(n);
            n
        });
        if left == 0 {
            let pending = std::mem::take(&mut *PENDING_STRIPS.lock().unwrap_or_else(|e| e.into_inner()));
            for (t, requeue) in pending {
                strip_texture_requeue(&t, requeue);
            }
            let requeues = std::mem::take(&mut *PENDING_REQUEUES.lock().unwrap_or_else(|e| e.into_inner()));
            for t in requeues {
                requeue_texture(&t);
            }
        }
    }
}

/// Like [`strip_texture`], optionally re-queueing stripped slots so the next
/// `sync_forgotten` immediately re-mirrors them onto a replacement texture.
pub(crate) fn strip_texture_requeue(t: &Arc<crate::metal::texture::MetalTexture>, requeue: bool) -> usize {
    if STRIPES_HELD.with(|c| c.get()) != 0 {
        PENDING_STRIPS.lock().unwrap_or_else(|e| e.into_inner()).push((t.clone(), requeue));
        return 0;
    }
    let heaps: Vec<Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.as_ref().map(|m| m.values().filter_map(std::sync::Weak::upgrade).collect()).unwrap_or_default()
    };
    let mut slots = 0usize;
    for heap in &heaps {
        slots += heap.strip_texture_requeue(t, requeue);
    }
    if slots != 0 {
        tracing::debug!(
            slots,
            requeue,
            memory = format_args!("{:#x}", t.memory),
            "metal textures: a freed texture left its slots to be made again"
        );
    }
    slots
}

/// [`MetalHeap::requeue_texture`] on every live heap, returning how many slots
/// it marked: like [`strip_texture_requeue`] without emptying the slots, every
/// slot that names `t` is marked to be made again, so the next `sync_forgotten`
/// re-mirrors it while a draw in between keeps the picture it holds. Three
/// callers, one per switch: a sampled copy replaced by one of the same key
/// (`MIX_METAL_TEXTURE_VIEWED_MIPS=1`); a handle's texture whose levels
/// arrive in place (`MIX_LARP_MIPS_IN_PLACE=1`), which takes the finer ones
/// without its slots ever pointing at nothing; and a handle's texture replaced
/// under `MIX_LARP_MIPS_LINGER=1`. Asked for while this thread holds a
/// stripe, it is queued and runs when the last stripe is let go.
pub(crate) fn requeue_texture(t: &Arc<crate::metal::texture::MetalTexture>) -> usize {
    if STRIPES_HELD.with(|c| c.get()) != 0 {
        PENDING_REQUEUES.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        return 0;
    }
    let heaps: Vec<Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.as_ref().map(|m| m.values().filter_map(std::sync::Weak::upgrade).collect()).unwrap_or_default()
    };
    let mut slots = 0usize;
    for heap in &heaps {
        slots += heap.requeue_texture(t);
    }
    slots
}

/// Sharded by wrap instance id: the `(twin, chunk)` 1,024-slot chunks that
/// contain slots made from that wrap (`forget_uses` scans each chunk's
/// `slot_wraps` under `BUILDING.write()`).
const USE_SHARDS: usize = 64;
type UseMap = FastMap<u64, FastSet<(usize, u32)>>;
static USES: [Mutex<Option<UseMap>>; USE_SHARDS] = [const { Mutex::new(None) }; USE_SHARDS];

#[inline]
fn use_shard(wrap_id: u64) -> &'static Mutex<Option<UseMap>> {
    &USES[(wrap_id as usize) & (USE_SHARDS - 1)]
}

/// Whether any live view heap's slot currently references `wrap_id` (SRV, CBV,
/// or UAV). Used before freeing an idle owned span so no descriptor heap slot
/// is ever left pointing at a released GPU address.
pub(crate) fn wrap_in_use(wrap_id: u64) -> bool {
    if wrap_id == 0 {
        return false;
    }
    let list = {
        let uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = uses.as_ref() else { return false };
        let Some(list) = map.get(&wrap_id) else { return false };
        list.iter().copied().collect::<Vec<_>>()
    };
    if list.is_empty() {
        return false;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else { continue };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.slot_wraps.len());
        for slot in first..last {
            if (h.slot_wraps[slot].load(Ordering::Relaxed) & WRAP_MASK) == wrap_id {
                return true;
            }
        }
    }
    false
}

/// Every wrap instance id a live view heap's slot currently names (SRV, CBV or
/// UAV): [`wrap_in_use`] for all of them at once. Each descriptor chunk can
/// appear under many wrap ids in [`USES`]. Read its current slots once.
///
/// The sweep keeps what this answers out of the residency set
/// (`crate::metal_residency::without_slot_named`): a slot holds the range's GPU
/// address from the record that made it and no draw resolves it again, so a
/// wrap taken out from under a live slot leaves those draws reading memory the
/// GPU cannot reach.
pub(crate) fn wraps_in_use() -> std::collections::HashSet<u64> {
    let mut out = std::collections::HashSet::new();
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    if heaps.is_empty() {
        return out;
    }
    let mut chunks = FastSet::default();
    for shard in &USES {
        let uses = shard.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = uses.as_ref() else { continue };
        chunks.extend(map.values().flat_map(|uses| uses.iter().copied()));
    }
    for (heap, chunk) in chunks {
        let Some(h) = heaps.get(&heap) else { continue };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.slot_wraps.len());
        let Some(slots) = h.slot_wraps.get(first..last) else { continue };
        // The reverse index also contains old bindings. The live slot words
        // decide which addresses the GPU can still read.
        out.extend(slots.iter().map(|word| word.load(Ordering::Relaxed) & WRAP_MASK).filter(|&id| id != 0));
    }
    out
}

/// Whether a live heap has an unordered view of a wrap. GPU writes still
/// need the named pages even when the wrap has otherwise gone idle.
pub(crate) fn wrap_uav_viewed(wrap_id: u64) -> bool {
    if wrap_id == 0 {
        return false;
    }
    let list = {
        let uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = uses.as_ref() else { return false };
        let Some(list) = map.get(&wrap_id) else { return false };
        list.iter().copied().collect::<Vec<_>>()
    };
    if list.is_empty() {
        return false;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else { continue };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.slot_wraps.len());
        for slot in first..last {
            if h.slot_wraps[slot].load(Ordering::Relaxed) == wrap_id | UAV_BIT {
                return true;
            }
        }
    }
    false
}

/// Slots forgotten because the wrap they named went.
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Slots made null because their wrap went, so far.
#[cfg(test)]
pub(crate) fn forgotten() -> u64 {
    FORGOTTEN.load(Ordering::Relaxed)
}

/// Whether a slot whose new picture is not made yet keeps the one it showed
/// (`MIX_METAL_KEEP_STALE=1`) instead of a 1x1 stand-in over zeros. A draw
/// that samples the stand-in reads black, and a camera cut needs many textures
/// at once: a handled texture's first level, or the one a cut's new wrap
/// brings, arrives after the submissions that already sample the slot.
pub(crate) fn keep_stale() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_KEEP_STALE"))
}

/// `MIX_GHOST_FIX` (on by default, `0` off): narrows [`keep_stale`] to what
/// its own purpose asks for — a slot may keep the picture it showed while its
/// view is not made yet only if that picture is of the console memory the view
/// names. See `crate::keep_stale`, where the rule and its tests live.
pub(crate) use crate::keep_stale::ghost_fix;

/// Slots left showing their last picture instead of a 1x1 stand-in
/// ([`keep_stale`]), and slots left with the stand-in anyway: the picture they
/// wanted was not made and they had none of their own to keep.
static KEPT_STALE: AtomicU64 = AtomicU64::new(0);
static STOOD_IN: AtomicU64 = AtomicU64::new(0);

/// Of [`KEPT_STALE`], the slots whose picture is the texture their view now
/// names (`crate::keep_stale::same_texture`): the case `MIX_METAL_KEEP_STALE`
/// was written for, and the one the black pops of a camera cut need.
static KEPT_SAME: AtomicU64 = AtomicU64::new(0);
/// Slots whose picture was another texture's and is not kept
/// (`crate::keep_stale::refuse_rebound`, `MIX_GHOST_FIX` on by default):
/// the slots this rule changes. They take the stand-in, and the draw that
/// samples one makes that texture before it encodes, or reads zeros as D3D12
/// would where it cannot be made.
static REFUSED_OTHER: AtomicU64 = AtomicU64::new(0);

/// Slots a draw named in its root table while they held a stand-in
/// ([`MetalHeap::stands_in`]), and how many of those still held one after the
/// make the draw's own recording does (`sync_indices(.., create = true)`).
/// `slots_stood_in` counts slot rebuilds, most of them in heaps no draw reads;
/// these two count what is actually on screen: the first is what a frame
/// samples as missing content, the second what it goes on sampling black.
static SAMPLED_STAND_IN: AtomicU64 = AtomicU64::new(0);
static SAMPLED_AFTER_MAKE: AtomicU64 = AtomicU64::new(0);

/// A draw named a slot that held a stand-in ([`SAMPLED_STAND_IN`]).
pub(crate) fn note_sampled_stand_in() {
    SAMPLED_STAND_IN.fetch_add(1, Ordering::Relaxed);
}

/// A draw named a slot that held a stand-in and still does after its make
/// ([`SAMPLED_AFTER_MAKE`]), with the reason the slot recorded
/// ([`MetalHeap::stand_in_reason`]; `None` is counted as `other`).
pub(crate) fn note_sampled_after_make(why: Option<StandIn>) {
    SAMPLED_AFTER_MAKE.fetch_add(1, Ordering::Relaxed);
    crate::standin_why::note_stuck(why);
}

/// Slot stand-ins a draw named whose stand-in is by design
/// ([`MetalHeap::buffer_by_design`]): the slot's view is a raw or structured
/// buffer, whose stand-in texture buffer only keeps a typed access from
/// faulting while the data is read by address. Left out of the two counts
/// above and of the by-program tally, and counted here instead, so a frame
/// line's totals stay checkable against the lines that came before this rule
/// (`slots_stood_in_sampled + buffer_by_design` is what `slots_stood_in_sampled`
/// counted, and likewise for `_stuck`).
static BUFFER_BY_DESIGN: AtomicU64 = AtomicU64::new(0);

/// A draw named a slot whose stand-in is by design ([`BUFFER_BY_DESIGN`]).
pub(crate) fn note_buffer_by_design() {
    BUFFER_BY_DESIGN.fetch_add(1, Ordering::Relaxed);
}

/// How many of the slots the window's draws named held a stand-in that is by
/// design, since the last call.
pub(crate) fn buffer_by_design_stats() -> u64 {
    BUFFER_BY_DESIGN.swap(0, Ordering::Relaxed)
}

/// `(slots_stood_in_sampled, slots_stood_in_sampled_stuck)` since the last
/// call: stand-ins a draw in the window actually named, and those the make it
/// caused did not repair.
pub(crate) fn sampled_stand_in_stats() -> (u64, u64) {
    (
        SAMPLED_STAND_IN.swap(0, Ordering::Relaxed),
        SAMPLED_AFTER_MAKE.swap(0, Ordering::Relaxed),
    )
}

/// Makes that brought nothing, split by whether the view names a title texture
/// at all: one with no texture behind it (a null record) can never have a copy
/// made, so asking again is only worth doing for the other kind.
static MAKE_FAILED_NO_TEXTURE: AtomicU64 = AtomicU64::new(0);
static MAKE_FAILED_WITH_TEXTURE: AtomicU64 = AtomicU64::new(0);
/// Slots `MIX_METAL_STANDIN_FIX` woken because the memory their view
/// needed has arrived ([`MetalHeap::wake_stand_ins`]): the wake itself, before
/// the make, including any whose record page is not mapped and so go back in
/// the queue.
static WOKEN: AtomicU64 = AtomicU64::new(0);

/// Asks `MIX_METAL_STANDIN_FIX` made: the woken slots made again, the ones
/// whose make brought their picture, the ones made again and still standing in,
/// and the ones a heap had no room to remember.
static RETRIES_ASKED: AtomicU64 = AtomicU64::new(0);
static RETRIES_LANDED: AtomicU64 = AtomicU64::new(0);
static RETRIES_UNREPAIRED: AtomicU64 = AtomicU64::new(0);
static RETRIES_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Slots a heap took in to wake (`standin_queued` on the frame line): a window
/// whose `make_failed_why` names textures and whose `standin_queued` is 0 says
/// the queue was never fed, which is what `n18-last`'s `standin_woken=0` was —
/// every failed make there named no texture at all.
static RETRIES_QUEUED: AtomicU64 = AtomicU64::new(0);

/// Frames the stand-in wake was held back (`standin_refused_room`): a refusal
/// still holds new copies off, or the cache had no room, so the queue was not
/// asked and its slots are still waiting.
static RETRIES_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Counts a make that brought nothing, with the reason that decides whether a
/// retry can ever repair it ([`crate::mac_switches::retry_failed_make`]).
fn note_make_failed(with_texture: bool) {
    if with_texture {
        MAKE_FAILED_WITH_TEXTURE.fetch_add(1, Ordering::Relaxed);
    } else {
        MAKE_FAILED_NO_TEXTURE.fetch_add(1, Ordering::Relaxed);
    }
}

/// `(make_failed_no_texture, make_failed_with_texture)` since the last call.
pub(crate) fn make_failed_stats() -> (u64, u64) {
    (
        MAKE_FAILED_NO_TEXTURE.swap(0, Ordering::Relaxed),
        MAKE_FAILED_WITH_TEXTURE.swap(0, Ordering::Relaxed),
    )
}

/// Counts nothing here: a heap at its cap of remembered slots leaves this one
/// on its stand-in (`crate::standin_retry::Pending::note`).
fn note_retry_dropped() {
    RETRIES_DROPPED.fetch_add(1, Ordering::Relaxed);
}

/// Counts a slot a heap took in to wake, `standin_queued` on the frame line.
fn note_retry_queued() {
    RETRIES_QUEUED.fetch_add(1, Ordering::Relaxed);
}

/// `(queued, refused_a_frame)` since the last call: the slots the stand-in fix
/// is waiting for, and the frames it could not ask for them.
pub(crate) fn standin_queue_stats() -> (u64, u64) {
    (RETRIES_QUEUED.swap(0, Ordering::Relaxed), RETRIES_REFUSED.swap(0, Ordering::Relaxed))
}

/// `(asked, landed, unrepaired, dropped)` since the last call: the slots a
/// wake made again, how many of those got their picture, how many were made
/// again and are still standing in, and how many a heap had no room to remember
/// (`MIX_METAL_STANDIN_FIX`).
pub(crate) fn standin_retry_stats() -> (u64, u64, u64, u64) {
    (
        RETRIES_ASKED.swap(0, Ordering::Relaxed),
        RETRIES_LANDED.swap(0, Ordering::Relaxed),
        RETRIES_UNREPAIRED.swap(0, Ordering::Relaxed),
        RETRIES_DROPPED.swap(0, Ordering::Relaxed),
    )
}

/// Slots a heap woke because the memory their view needed has arrived, since
/// the last call (`standin_woken` on the frame line): the wake that replaces
/// the bounded retry that never ran.
pub(crate) fn standin_woken_stats() -> u64 {
    WOKEN.swap(0, Ordering::Relaxed)
}

/// Counts one slot left on a stand-in, with its reason.
fn stood_in(why: StandIn) {
    STOOD_IN.fetch_add(1, Ordering::Relaxed);
    crate::standin_why::note_stood_in(why);
}

/// Stand-in bookkeeping for the frame summary: `(kept_stale, stood_in)` since
/// the last call, slots that a draw in the window found without a new picture,
/// and that count broken up by why ([`StandIn`],
/// [`crate::standin_why::stood_in_stats`]).
pub(crate) fn stale_stats() -> (u64, u64, crate::standin_why::WhyCounts) {
    (
        KEPT_STALE.swap(0, Ordering::Relaxed),
        STOOD_IN.swap(0, Ordering::Relaxed),
        crate::standin_why::stood_in_stats(),
    )
}

/// What the window's slots without a new picture were: `(kept_same,
/// refused_other)`, the slots it kept because the picture is the texture their
/// view names, and the slots whose picture was another texture's and was
/// dropped (`MIX_GHOST_FIX`).
pub(crate) fn kept_stats() -> (u64, u64) {
    (KEPT_SAME.swap(0, Ordering::Relaxed), REFUSED_OTHER.swap(0, Ordering::Relaxed))
}

/// Wrap instance `wrap_id` is gone: every slot still made from it is null
/// until made again (a typed view's texture buffer and the wrap's GPU
/// addresses are gone), but for the slots that showed a texture of their own,
/// which keep that picture (`MIX_METAL_KEEP_STALE`).
pub(crate) fn forget_uses(wrap_id: u64) {
    let Some(list) = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|u| u.remove(&wrap_id)) else {
        return;
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let default_stand = stand_in(0).unwrap_or(0);
    for (heap, chunk) in list {
        let Some(h) = heaps.get(&heap) else {
            continue;
        };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        let mut added = Vec::new();
        let keep = keep_stale();
        for slot in first..last {
            let word = h.slot_wraps[slot].load(Ordering::Relaxed);
            if word & WRAP_MASK == wrap_id {
                h.slot_wraps[slot].store(0, Ordering::Relaxed);
                h.set_key(slot, FORGOTTEN_KEY);
                // The slot's view stride goes with the view it named: a
                // translated shader reads a buffer view's stride out of the
                // table whatever the entry holds, so a word left behind walks
                // the stand-in below (or the picture a slot keeps) at the dead
                // view's stride -- 4 bytes a texel for a typed view, a
                // structured one's own. Cleared before the entry, so a sync on
                // another thread reads the two together.
                if let Some(strides) = &h.strides {
                    // SAFETY: the stride table holds a dword per slot.
                    unsafe { strides.at.cast::<u32>().add(slot).write(0) };
                }
                // mac: a slot that shows a texture of its own keeps that
                // picture (`MIX_METAL_KEEP_STALE`) until its record names
                // a live wrap again; the stand-in below reads as black, which
                // is what a cut's props showed for 0.6 s (6 December). A
                // buffer view's address is gone, and a writable view must not
                // write into a picture the title no longer owns: those keep
                // the stand-in.
                let keeps = keep
                    && word & UAV_BIT == 0
                    && (h.tex_bits[slot >> 6].load(Ordering::Relaxed) & (1u64 << (slot & 63))) != 0;
                if keeps {
                    KEPT_STALE.fetch_add(1, Ordering::Relaxed);
                    // The record still names the memory the picture is of (its
                    // wrap went, not the view): counted as the slot's own
                    // picture, never as another texture's.
                    KEPT_SAME.fetch_add(1, Ordering::Relaxed);
                    h.note_stand(slot, None);
                } else {
                    stood_in(StandIn::WrapGone);
                    h.note_stand(slot, Some(StandIn::WrapGone));
                    let null_view = h.slot_nulls[slot].load(Ordering::Relaxed);
                    let view = if null_view != 0 { null_view } else { default_stand };
                    // SAFETY: inside its entries.
                    unsafe { write_entry(h.entries.add(slot), Entry { view, ..Entry::default() }) };
                }
                // The record still names the memory the picture is of (its
                // wrap went, not the view): this keep is never another
                // texture's.
                h.note_kept(slot, keeps.then_some(false));
                added.push(slot as u32);
            }
        }
        if !added.is_empty() {
            FORGOTTEN.fetch_add(added.len() as u64, Ordering::Relaxed);
            h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&added);
        }
    }
}

/// Slots whose buffer lookup missed a wrap, keyed by 64 KiB page (`va >> 16`),
/// so only newly arriving wraps covering that exact page re-queue those slots.
static MISSED_WAITS: Mutex<Option<MissedWaits>> = Mutex::new(None);
static MISSED_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_missed_slot(page: u64, heap: usize, slot: u32) {
    let mut map = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let list = map.get_or_insert_with(HashMap::new).entry(page).or_default();
    if !list.contains(&(heap, slot)) {
        list.push((heap, slot));
        MISSED_WAITS_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Wakes any descriptor slots waiting on pages inside `[at .. at + len)`.
pub(crate) fn wraps_arrived(at: u64, len: u64) {
    if len == 0 || MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let first_page = at >> 16;
    let last_page = at.saturating_add(len - 1) >> 16;
    let woken: Vec<(usize, u32)> = {
        let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let pages: Vec<u64> = if (last_page - first_page) < map.len() as u64 {
            (first_page..=last_page).filter(|p| map.contains_key(p)).collect()
        } else {
            map.keys().copied().filter(|&p| p >= first_page && p <= last_page).collect()
        };
        if pages.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for p in pages {
            if let Some(list) = map.remove(&p) {
                MISSED_WAITS_COUNT.fetch_sub(list.len(), Ordering::Release);
                out.extend(list);
            }
        }
        out
    };
    if woken.is_empty() {
        return;
    }
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let mut by_heap: HashMap<usize, Vec<u32>> = HashMap::new();
    for (heap, slot) in woken {
        by_heap.entry(heap).or_default().push(slot);
    }
    for (heap, slots) in by_heap {
        let Some(h) = heaps.get(&heap) else { continue };
        for &slot in &slots {
            if (slot as usize) < h.keys.len() {
                h.set_key(slot as usize, FORGOTTEN_KEY);
            }
        }
        h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots);
        h.forgotten_epoch.store(u64::MAX, Ordering::Release);
    }
}

fn forget_missed_heap(heap: usize) {
    if MISSED_WAITS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = MISSED_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let mut removed = 0usize;
    map.retain(|_, list| {
        let before = list.len();
        list.retain(|&(h, _)| h != heap);
        removed += before - list.len();
        !list.is_empty()
    });
    if removed > 0 {
        MISSED_WAITS_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

/// Slots whose view pointed at an uncreated GPU target, keyed by the target's
/// base memory address, so creating that target immediately wakes and mirrors
/// those slots without allocating hundreds of unused targets during speculative
/// heap scans.
static DEFERRED_TARGETS: Mutex<Option<DeferredTargets>> = Mutex::new(None);
static DEFERRED_TARGETS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_deferred_target(memory: usize, heap: usize, slot: u32) {
    let mut guard = DEFERRED_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let list = guard.get_or_insert_with(HashMap::new).entry(memory).or_default();
    if !list.contains(&(heap, slot)) {
        list.push((heap, slot));
        DEFERRED_TARGETS_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Number of descriptor slots currently waiting on uncreated GPU targets.
pub(crate) fn deferred_target_slots() -> usize {
    DEFERRED_TARGETS_COUNT.load(Ordering::Relaxed)
}

/// Wakes any deferred descriptor slots waiting on a GPU target at `memory`.
pub(crate) fn wake_target_memory(memory: usize) {
    if memory == 0 || DEFERRED_TARGETS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let woken = {
        let mut guard = DEFERRED_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let Some(list) = map.remove(&memory) else { return };
        DEFERRED_TARGETS_COUNT.fetch_sub(list.len(), Ordering::Release);
        list
    };
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    let mut by_heap: HashMap<usize, Vec<u32>> = HashMap::new();
    for (heap, slot) in woken {
        by_heap.entry(heap).or_default().push(slot);
    }
    for (heap, slots) in by_heap {
        let Some(h) = heaps.get(&heap) else { continue };
        for &slot in &slots {
            if (slot as usize) < h.keys.len() {
                h.set_key(slot as usize, FORGOTTEN_KEY);
            }
        }
        h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&slots);
        h.forgotten_epoch.store(u64::MAX, Ordering::Release);
    }
}

/// Drops any deferred target wait entries for `memory` when no title resource
/// remains at that address.
pub(crate) fn forget_deferred_target_memory(memory: usize) {
    if memory == 0 || DEFERRED_TARGETS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = DEFERRED_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(list) = guard.as_mut().and_then(|m| m.remove(&memory)) {
        DEFERRED_TARGETS_COUNT.fetch_sub(list.len(), Ordering::Release);
    }
}

fn forget_deferred_target_heap(heap: usize) {
    if DEFERRED_TARGETS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = DEFERRED_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let mut removed = 0usize;
    map.retain(|_, list| {
        let before = list.len();
        list.retain(|&(h, _)| h != heap);
        removed += before - list.len();
        !list.is_empty()
    });
    if removed > 0 {
        DEFERRED_TARGETS_COUNT.fetch_sub(removed, Ordering::Release);
    }
}

impl Drop for MetalHeap {
    fn drop(&mut self) {
        let self_addr = self as *const MetalHeap as usize;
        // The references its slots hold go back with them.
        for shadow in self.slot_shadows.iter() {
            let shadow = shadow.swap(0, Ordering::AcqRel);
            if shadow != 0 {
                shadow_unref(shadow);
            }
        }
        forget_missed_heap(self_addr);
        forget_deferred_target_heap(self_addr);
        for stripe in self.slot_locks.iter() {
            let textures = std::mem::take(&mut *stripe.lock().unwrap_or_else(|e| e.into_inner()));
            for (_, t) in textures {
                crate::metal::texture::remove_slot(&t);
            }
        }
        if let Some(live) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            live.remove(&self_addr);
        }
        // The page table writes pairs into the entries: no longer.
        if let Some((table, _, _)) = &self.memory {
            pages::forget(table);
        }
        // Lists recorded or running may still read it: released and freed
        // frames on (`metal::memory::bury`).
        crate::metal::memory::bury(self.handle);
        crate::metal::memory::bury_memory(self.entries.cast());
        let _ = self.bytes;
    }
}

/// A buffer view's range from its description words: (offset, size) in
/// bytes, given the buffer's size. SRV and UAV descriptions differ in where
/// the buffer fields are.
pub(crate) fn buffer_range(desc: &[u32; 10], unordered: bool, len: u64) -> (u64, u64) {
    let (format, dimension) = (desc[0], desc[1]);
    const BUFFER: u32 = 1;
    const RAW: u32 = 1;
    if dimension != BUFFER {
        return (0, len);
    }
    // SRV: union at word 4; UAV: at word 2 (no component mapping).
    let at = if unordered { 2 } else { 4 };
    let first = u64::from(desc[at]) | u64::from(desc[at + 1]) << 32;
    let (elements, stride) = (u64::from(desc[at + 2]), u64::from(desc[at + 3]));
    // The flags are word 8 in both.
    let flags = desc[8];
    let size = if flags & RAW != 0 {
        4
    } else if stride != 0 {
        stride
    } else {
        crate::resource::element(format).map_or(4, |(bytes, _)| bytes)
    };
    let offset = (first * size).min(len);
    (offset, (elements * size).min(len - offset))
}

fn entry(view: &View, sampler: bool, meta: &mut SlotMeta, create: bool) -> Entry {
    match view {
        View::Constant(address, size) => {
            pages::name_holding(*address, u64::from(*size));
            buffer(*address, u64::from(*size), meta)
        }
        View::Shader(resource, desc) | View::Unordered(resource, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            match crate::resource::buffer_bytes(*resource as This) {
                Some((at, len)) => buffer_view(at as u64, len, desc.as_ref(), unordered, meta),
                None => {
                    // What the slot takes if the view's wrap goes, and what a
                    // picture it cannot get is compared against: a texture of
                    // the type it declares, not the buffer stand-in
                    // `forget_uses` falls back to on 0 (`MIX_METAL_KEEP_STALE`).
                    let stand = null_view(desc.as_ref(), unordered);
                    meta.null_view = stand.view;
                    match texture_entry(*resource as This, desc.as_ref(), unordered, meta, create) {
                        Some(e) => e,
                        None => {
                            meta.depth = None;
                            meta.texback = None;
                            stand
                        }
                    }
                }
            }
        }
        // Views of memory the title placed itself, as the D3D12 path makes
        // them: a texture's as a view of the title texture made at that
        // memory, a buffer's as a view of the memory's range.
        View::Placed(unordered, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if resource[0] == 1 {
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                buffer_view(address, len, words.as_ref(), *unordered, meta)
            } else if address == 0 {
                null_view(desc[..10].try_into().ok(), *unordered)
            } else {
                match super::host::placed_texture(view) {
                    Some(v) => entry(&v, sampler, meta, create),
                    None => {
                        note_placed_miss(resource, desc);
                        null_view(desc[..10].try_into().ok(), *unordered)
                    }
                }
            }
        }
        View::Sampler(words) if sampler => sampler_entry(*words),
        View::ConsoleSampler(words) if sampler => {
            let d = crate::sampler::console(words, true);
            let b = d.BorderColor;
            sampler_entry([
                d.Filter.0 as u32,
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
                d.MipLODBias.to_bits(),
                d.MaxAnisotropy,
                d.ComparisonFunc.0 as u32,
                b[0].to_bits(),
                b[1].to_bits(),
                b[2].to_bits(),
                b[3].to_bits(),
                d.MinLOD.to_bits(),
                d.MaxLOD.to_bits(),
            ])
        }
        _ => unwritten(sampler),
    }
}

/// The entry of a slot the title has not written (or holds no view of
/// ours): for views, a 2D null texture over zeros (its type unknown; a
/// mismatch reads nothing, id 0 faults); for samplers, a linear, clamped
/// sampler.
fn unwritten(sampler: bool) -> Entry {
    static ENTRIES: std::sync::OnceLock<[Entry; 2]> = std::sync::OnceLock::new();
    let e = ENTRIES.get_or_init(|| {
        let view = Entry { gpu: 0, view: null_texture(2, 0, false).unwrap_or(0), metadata: 0 };
        // D3D12_SAMPLER_DESC: linear, clamp, no bias, anisotropy 1, never,
        // border 0, LOD 0 to max.
        let sampler = sampler_entry([0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, f32::MAX.to_bits()]);
        [view, sampler]
    });
    e[usize::from(sampler)]
}

/// The entry of a view Metal has nothing for (D3D12's null views, made
/// with no resource, and views of textures not made): reads give 0 and
/// writes are dropped, as through D3D12's null view of that dimension, the
/// D3D12 path's `null_like`. A typed access must still find a texture of
/// the view's type and kind: through id 0 it faults or hangs the GPU.
fn null_view(desc: Option<&[u32; 10]>, unordered: bool) -> Entry {
    let (dxgi, dimension) = desc.map_or((0, 4), |d| (d[0], d[1]));
    // A buffer: no range, and a texture buffer for typed accesses.
    if dimension == 1 {
        return Entry { view: stand_in(dxgi).unwrap_or(0), ..Entry::default() };
    }
    // Metal texture types by D3D12 view dimension, as `texture_entry`, but
    // 1D as 2D: the title fills empty slots with null 1D views its shaders
    // read as 2D textures; D3D12's null views (and the console's) have no
    // type, Metal's textures do (shader validation: "Invalid texture type
    // MTLTextureType1D bound to shader, expected MTLTextureType2D").
    let kind = match dimension {
        2 => 2,
        3 => 3,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => 2,
    };
    Entry { view: null_texture(kind, dxgi, unordered).unwrap_or(0), ..Entry::default() }
}

/// A 1×1 texture of Metal type `kind` over zeros of ours, of DXGI format
/// `dxgi`'s kind (float, unsigned or signed): what null views of that type
/// name. Made once per type and kind; shaders may write the ones not
/// multisampled.
fn null_texture(kind: u64, dxgi: u32, _unordered: bool) -> Option<u64> {
    use crate::metal::format::mtl;
    static FAST_NULLS: [[AtomicU64; 3]; 9] = [const { [const { AtomicU64::new(0) }; 3] }; 9];
    static MADE_NULLS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);
    let (fk, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1usize, mtl::RGBA32_UINT),
        Some(true) => (2usize, mtl::RGBA32_SINT),
        None => (0usize, mtl::RGBA32_FLOAT),
    };
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        let id = cell.load(Ordering::Acquire);
        if id != 0 {
            return Some(id);
        }
    }
    let mut made = MADE_NULLS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(&id) = made.get(&(kind, format)) {
        if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
            cell.store(id, Ordering::Release);
        }
        return Some(id);
    }
    let multisampled = kind == 4 || kind == 8;
    let t = crate::metal::metal()?.texture(crate::metal::TextureArgs {
        kind,
        format,
        width: 1,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: if multisampled { 4 } else { 1 },
        // Shader read and write (not multisampled), pixel-format views.
        usage: 1 | 0x10 | if multisampled { 0 } else { 2 },
        // Shared: fresh pages of zeros.
        storage: 0,
        ..Default::default()
    })?;
    made.insert((kind, format), t.resource_id);
    if let Some(cell) = FAST_NULLS.get(kind as usize).and_then(|row| row.get(fk)) {
        cell.store(t.resource_id, Ordering::Release);
    }
    Some(t.resource_id)
}

/// Views of memory the title placed itself with no title texture there
/// (`host::placed_texture`): counted, the first few logged.
static PLACED_MISSES: AtomicU64 = AtomicU64::new(0);

fn note_placed_miss(resource: &[u32; 14], desc: &[u32; 16]) {
    if PLACED_MISSES.fetch_add(1, Ordering::Relaxed) < 6 {
        tracing::warn!(?resource, ?desc, "metal: a placed texture view with no title texture at its memory");
    }
}

/// D3D12 `Shader4ComponentMapping` plus format channel-order differences as
/// Metal's packed `ViewArgs.swizzle` (0 for identity; bit 32 marks a non-identity
/// swizzle so an all-zero channel map is not mistaken for identity).
fn srv_swizzle(format: u64, mapping: u32) -> u64 {
    use crate::metal::format::mtl;
    // MTLTextureSwizzle: Zero=0, One=1, Red=2, Green=3, Blue=4, Alpha=5.
    let base: [u8; 4] = match format {
        // D3D12 X32_TYPELESS_G8X24_UINT / X24_TYPELESS_G8_UINT places stencil in G;
        // Metal X32_Stencil8 places stencil in R.
        mtl::X32_STENCIL8 => [0, 2, 0, 1],
        // D3D12 B4G4R4A4_UNORM [B,G,R,A] vs Metal ABGR4Unorm [A,B,G,R].
        mtl::ABGR4_UNORM => [3, 4, 5, 2],
        _ => [2, 3, 4, 5],
    };
    let m = if mapping == 0 { 0x1688 } else { mapping };
    let mut ch = [0u8; 4];
    for (c, out) in ch.iter_mut().enumerate() {
        *out = match (m >> (3 * c)) & 7 {
            s @ 0..=3 => base[s as usize],
            4 => 0,
            5 => 1,
            _ => base[c],
        };
    }
    if ch == [2, 3, 4, 5] {
        0
    } else {
        u64::from(ch[0])
            | (u64::from(ch[1]) << 8)
            | (u64::from(ch[2]) << 16)
            | (u64::from(ch[3]) << 24)
            | (1u64 << 32)
    }
}

/// A texture entry for a shader-resource (or unordered-access) view of title
/// texture `resource` with D3D12 view description `desc` (none: all of it
/// in its own format): its Metal view's id. The texture is listed for the
/// uploads before submissions (`crate::metal::texture::refresh_viewed`).
fn texture_entry(
    resource: This,
    desc: Option<&[u32; 10]>,
    unordered: bool,
    meta: &mut SlotMeta,
    create: bool,
) -> Option<Entry> {
    use crate::metal::format;
    // In the view's format where Metal views the texture's so, else the
    // memory's texture in that format. A slot made where a copy may not be
    // made takes only one that exists and is left to the draw that samples it
    // (`MIX_METAL_TEXTURE_CULL`): the title prepares far more textures
    // while loading than a frame draws.
    let asked = desc.map(|d| d[0]).unwrap_or(0);
    // `MIX_GHOST_FIX`: the memory this view names, recorded on every
    // deferral so a kept picture can be told from another texture's.
    let names = crate::resource::texture_memory(resource).map_or(0, |(m, _)| m as usize);
    // Defer uncreated GPU targets during non-creating heap syncs or speculative
    // scans (for SRVs and depth UAVs): unwritten targets read as zeros (same as
    // `null_view`) and depth UAVs only sync via explicit root descriptor tables.
    // Waiting SRV slots wake automatically via `wake_target_memory` the instant
    // any render pass, clear, copy, or explicit draw creates the target.
    let target_defer = if let Some((memory, rdesc)) = crate::resource::texture_memory(resource) {
        let is_target = rdesc.flags & (1 | 2 | 4) != 0;
        if is_target {
            let is_depth = rdesc.flags & 2 != 0 || format::has_depth(crate::metal::texture::pixel_of(&rdesc));
            let skip_spec = !unordered || is_depth;
            let spec = crate::metal::texture::is_speculative();
            let should_defer = (!create && crate::metal::texture::cull_on()) || (spec && skip_spec);
            should_defer.then_some((memory as usize, skip_spec, is_depth))
        } else {
            None
        }
    } else {
        None
    };
    // `MIX_METAL_TEXTURE_VIEWED_MIPS=1` (nothing without it): a copy
    // made for this slot starts at the view's most detailed mip, as read
    // below (a shader-resource view's first word; mip 0 for a default
    // view, a multisampled one, and an unordered view, which is written).
    let view_mip = match desc {
        Some(d) if !unordered && !matches!(d[1], 6 | 7) => d[4],
        _ => 0,
    };
    let t = if let Some((memory, skip_spec, is_depth)) = target_defer {
        match crate::metal::texture::cached_as(resource, asked) {
            Some(t) => t,
            None => {
                // A depth UAV never wakes on DSV creation (otherwise creating
                // a shadow map DSV would eagerly allocate an unused depth
                // twin), where any other view of a target wakes when it is
                // created.
                if unordered && is_depth {
                    meta.stand_in = Some(StandIn::TargetDepth);
                } else {
                    meta.deferred_target_memory = memory;
                    meta.stand_in = Some(StandIn::TargetWaiting);
                }
                meta.skip_speculative_target = skip_spec;
                meta.deferred = true;
                meta.deferred_memory = names;
                crate::metal::texture::note_target_deferred();
                return None;
            }
        }
    } else if create || !crate::metal::texture::cull_on() {
        crate::metal::texture::take_refused();
        let made = crate::metal::texture::viewedmips::with_view(view_mip, || match asked {
            0 => crate::metal::texture::texture(resource),
            dxgi => crate::metal::texture::texture_as(resource, dxgi),
        });
        match made {
            Some(t) => t,
            // Refused at the cache's cap: the slot keeps its stand-in and a
            // later draw asks again once idle copies are freed
            // (`MIX_METAL_TEXTURE_CACHE_MB`).
            None if crate::metal::texture::take_refused() => {
                meta.deferred = true;
                meta.stand_in = Some(StandIn::Refused);
                meta.deferred_memory = names;
                return None;
            }
            // The copy was asked for and brought nothing: the slot keeps its
            // stand-in under its own record's key, so nothing asks again
            // unless the title rewrites the slot. Where the record names a
            // title texture whose memory has not been placed yet (still
            // streaming) the copy may still arrive, so the slot waits for that
            // memory and is woken when it is there (`MIX_METAL_STANDIN_FIX`,
            // crate::standin_retry), not marked to be made again: a mark
            // re-mirrors the slot on every sync covering its page (54,909
            // rebuilds a frame in run iso4-a against 2,052, and the title's
            // threads paid for it).
            None => {
                // Whether the record names a texture at all: one with no
                // texture behind it (a null record) can never have a copy made,
                // so only a named one is worth waiting for, and only a named
                // one is a picture the frame is missing. Every make that failed
                // in every window of runs c6-a/b and c7-a/warm was of the null
                // kind (`make_failed_why=(N, 0)`), which is why the switch
                // asked nothing: a null record's resource address is 0, and
                // `make_view` notes a slot only for a nonzero one.
                let names_texture = crate::resource::texture_memory(resource).is_some();
                meta.stand_in = Some(if names_texture { StandIn::MakeFailed } else { StandIn::MakeNull });
                note_make_failed(names_texture);
                if crate::mac_switches::retry_failed_make(
                    crate::mac_switches::standin_fix(),
                    names_texture,
                ) {
                    meta.retry_resource = resource as usize;
                }
                return None;
            }
        }
    } else {
        match crate::metal::texture::cached_as(resource, asked) {
            Some(t) => t,
            None => {
                meta.deferred = true;
                meta.stand_in = Some(StandIn::NotCached);
                meta.deferred_memory = names;
                return None;
            }
        }
    };
    // And one that holds no mip as fine as the view names is replaced by one
    // that does before the slot is written: no view shows fewer mips than
    // it names (`viewedmips::raise_now`).
    let t = crate::metal::texture::viewedmips::raise_now(&t, view_mip.min(t.title_mips().saturating_sub(1))).unwrap_or(t);
    meta.texture = Some(t.clone());
    if format::has_depth(t.format) || format::has_stencil(t.format) {
        meta.depth = Some((t.clone(), unordered));
    }
    let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
    if unordered {
        crate::metal::texture::note_unordered(&t);
        if crate::texback::wanted(resource) {
            meta.texback = Some(resource as usize);
        }
        // Depth/stencil textures written via compute UAV route to their writable
        // colour twin (matching `crate::twin` on D3D12, e.g. 16-bit material depth
        // and shadow-map copies).
        if format::has_depth(t.format) || format::has_stencil(t.format) {
            let twin = t.depth_twin()?;
            let (dxgi, dimension, level, slice, slices, plane) = match desc {
                Some(d) => {
                    let w = &d[2..];
                    let plane = match d[1] {
                        4 => w[1] as usize,
                        5 => w[3] as usize,
                        _ => 0,
                    };
                    let (lvl, sl, sls) = match d[1] {
                        3 | 5 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                        _ => (w[0], 0, 1),
                    };
                    (d[0], d[1], lvl, sl, sls, plane)
                }
                None => (0, 4, 0, 0, 1, 0),
            };
            let pt = twin.planes.get(plane)?;
            let kind = match dimension {
                2 => 2,
                3 => 3,
                4 => 2,
                5 => 3,
                _ => pt.kind,
            };
            let level = level.min(pt.mips.saturating_sub(1));
            let max_slices = pt.depth_or_layers.max(1);
            let slice = slice.min(max_slices.saturating_sub(1));
            let slices = if matches!(kind, 0 | 2) { 1 } else { slices.min(max_slices.saturating_sub(slice)).max(1) };
            let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
            let is_int = super::host::integer_format(pc).is_some() || matches!(pc, 22 | 47);
            let view_format = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                if pc == 0 || is_int { format::mtl::R16_UINT } else { format::mtl::R16_UNORM }
            } else if pc == 0 || is_int {
                format::mtl::R32_UINT
            } else {
                format::mtl::R32_FLOAT
            };
            let view = pt.view((view_format, kind, level, 1, slice, slices, 0))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
    }
    // Single-sample RGB9E5_FLOAT textures are backed by R32_UINT so aliased
    // UAVs can write them without remaking; default/format-0 SRVs view as
    // RGB9E5, which is what decodes the shared exponent
    // (`crate::metal::format::rgb9e5_storage`). What the copy was made from
    // says so, not the record its handle names now: a handle re-pointed at
    // another resource's memory (`MIX_ALIAS_BLAME`'s family) would
    // otherwise sample the packed bits as floats.
    let rgb9e5_default = !unordered && crate::metal::format::rgb9e5_storage(t.format, t.console_format);
    let total_mips = t.title_mips();
    let Some(d) = desc else {
        crate::metal::texture::note_viewed_mip(&t, 0);
        crate::metal::texture::gputrace::ev(&t, "view", format_args!("default view, unordered={unordered}"));
        let format = if rgb9e5_default { format::mtl::RGB9E5_FLOAT } else { t.format };
        let swizzle = if unordered { 0 } else { srv_swizzle(format, 0x1688) };
        if format != t.format || swizzle != 0 {
            let slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
            let view = t.view((format, t.kind, 0, total_mips, 0, slices, swizzle))?;
            return Some(Entry { gpu: 0, view: view.resource_id, metadata: 0 });
        }
        return Some(Entry { gpu: 0, view: t.resource_id, metadata: 0 });
    };
    let (dxgi, dimension) = (d[0], d[1]);
    // Metal texture types by D3D12 view dimension (SRV and UAV numbering
    // agree for these): 1D/1D array are backed by 2D/2D array of height 1
    // because Apple's Metal Shader Converter lowers DXIL Texture1D/1DArray
    // accesses to texture2d / texture2d_array; 2D, 2D array, 2D MS, 2D MS
    // array, 3D, cube, cube array.
    let raw_kind = match dimension {
        2 => 2,
        3 => 3,
        4 => 2,
        5 => 3,
        6 => 4,
        7 => 8,
        8 => 7,
        9 => 5,
        10 => 6,
        _ => t.kind,
    };
    let kind = if t.kind == 7 { 7 } else { raw_kind };
    // The view's mips and slices: SRVs (most detailed mip, mip count, then
    // first slice and count for arrays) from word 4; UAVs (one mip, then
    // first slice and count) from word 2. Clamping uses title mip coordinates
    // (`total_mips = first_mip + t.mips`) so `t.view` / `copy_levels` maps
    // them cleanly onto a low-detail copy without double-subtracting `first_mip`.
    let (level, levels, slice, slices) = if unordered {
        let w = &d[2..];
        match dimension {
            3 | 5 => (w[0], 1, w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
            _ => (w[0], 1, 0, 1),
        }
    } else {
        let w = &d[4..];
        let levels = |first: u32, n: u32| all(n, total_mips.saturating_sub(first)).min(total_mips.saturating_sub(first)).max(1);
        match dimension {
            3 | 5 => (w[0], levels(w[0], w[1]), w[2], all(w[3], t.depth_or_layers.saturating_sub(w[2]))),
            7 => (0, 1, w[0], all(w[1], t.depth_or_layers.saturating_sub(w[0]))),
            6 => (0, 1, 0, 1),
            10 => (w[0], levels(w[0], w[1]), w[2], all(w[3].saturating_mul(6), t.depth_or_layers.saturating_sub(w[2]))),
            9 => (w[0], levels(w[0], w[1]), 0, 6.min(t.depth_or_layers)),
            _ => (w[0], levels(w[0], w[1]), 0, 1),
        }
    };
    // Clamp level/levels and slice/slices to the texture's actual extents:
    // console/D3D12 descriptors frequently pass 15 / 4095 for "all remaining".
    let level = level.min(total_mips.saturating_sub(1));
    let levels = levels.min(total_mips.saturating_sub(level)).max(1);
    crate::metal::texture::note_viewed_mip(&t, level);
    crate::metal::texture::gputrace::ev(&t, "view", format_args!("mip={level} levels={levels} dimension={dimension} unordered={unordered}"));
    let max_slices = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
    let slice = if t.kind == 7 { 0 } else { slice.min(max_slices.saturating_sub(1)) };
    let avail = max_slices.saturating_sub(slice).max(1);
    let mut slices = if t.kind == 7 || matches!(kind, 0 | 2 | 4) { 1 } else { slices.min(avail).max(1) };
    if kind == 5 {
        if avail < 6 {
            return None;
        }
        slices = 6;
    } else if kind == 6 {
        if avail < 6 {
            return None;
        }
        slices = (slices / 6).max(1) * 6;
    }
    let requested = if dxgi == 0 { format::mtl::INVALID } else { t.packed_color_view(format::pixel(crate::resource::pc_format(dxgi))) };
    // The depth/stencil plane a shader-resource view reads: its record asks for
    // one by its plane slice (or by naming a stencil format outright), and the
    // port binds that plane — the depth plane otherwise, which is what a plain
    // `R32G8X24_TYPELESS` read is (`crate::stencil_probe::view_asks_stencil`).
    let stencil_plane = !unordered && crate::stencil_probe::view_asks_stencil(Some(d));
    let format = if t.format == format::mtl::DEPTH32_FLOAT_STENCIL8
        && (stencil_plane
            // `MIX_STENCIL_VIEW`: a localising switch, not a fix. A record
            // that names the depth/stencil texture's own typeless format (19)
            // binds its stencil plane whatever its plane slice says, so one run
            // says whether the stencil in the channel the pass reads changes
            // what the pass does (`crate::stencil_probe`; `srv_swizzle` already
            // puts an `X32_Stencil8` view's stencil in G, which is where Metal's
            // read of it puts R).
            || (crate::stencil_probe::view_on()
                && crate::stencil_probe::stencil_plane_for(dxgi, unordered, t.samples)))
    {
        format::mtl::X32_STENCIL8
    } else if dxgi == 0 {
        if rgb9e5_default { format::mtl::RGB9E5_FLOAT } else { t.format }
    } else if unordered
        && requested == format::mtl::RGB9E5_FLOAT
        && crate::metal::format::rgb9e5_storage(t.format, t.console_format)
        && crate::mac_switches::e5_fix()
    {
        // `MIX_E5_FIX`: Apple GPUs have no shader-writable RGB9E5Float, so
        // an unordered view asking for one in an R32UINT copy of a title
        // R9G9B9E5 texture takes the copy's own bits (the R32_UINT alias the
        // title makes for the same memory) rather than a view whose writes the
        // GPU drops.
        t.format
    } else if format::has_depth(t.format) || format::has_stencil(t.format) || requested == format::mtl::INVALID {
        t.format
    } else {
        requested
    };
    // `MIX_ALIAS_BLAME`: a view that asked for the shared exponent of a
    // title R9G9B9E5 texture (`dxgi` 67, or no format at all) and did not get
    // it reads or writes its packed bits (`crate::alias_blame`).
    if (dxgi == 0 || requested == format::mtl::RGB9E5_FLOAT)
        && format::rgb9e5_storage(t.format, t.console_format)
        && format != format::mtl::RGB9E5_FLOAT
    {
        crate::alias_blame::note_undecoded(t.memory, unordered, format);
    }
    let swizzle = if unordered { 0 } else { srv_swizzle(format, d[2]) };
    let Some(view) = t.view((format, kind, level, levels, slice, slices, swizzle)) else {
        static VIEW_FAILS: AtomicU64 = AtomicU64::new(0);
        if VIEW_FAILS.fetch_add(1, Ordering::Relaxed) < 12 {
            tracing::warn!(
                t_fmt = t.format, t_kind = t.kind, t_mips = t.mips, t_layers = t.depth_or_layers,
                format, kind, level, levels, slice, slices, swizzle = format_args!("{swizzle:#x}"),
                unordered, ?d, "metal: texture_entry view failed"
            );
        }
        return None;
    };
    let min_lod_bits = if unordered {
        0u32
    } else {
        let w = &d[4..];
        let raw = match dimension {
            2 | 8 | 9 => w[2],
            4 => w[3],
            3 | 10 => w[4],
            5 => w[5],
            _ => 0,
        };
        let clamp = f32::from_bits(raw);
        // `ResourceMinLODClamp` is in title mip space, whereas the Metal view's
        // mip 0 corresponds to title mip `level.max(t.first_mip())` — or a
        // handle's finest uploaded level where that is coarser.
        let view_base = t.view_base(level);
        if clamp.is_finite() && clamp > 0.0 {
            (clamp - view_base as f32).max(0.0).to_bits()
        } else {
            0
        }
    };
    Some(Entry { gpu: 0, view: view.resource_id, metadata: u64::from(min_lod_bits) })
}

/// A buffer view's entry: `len` bytes of title memory at `at`, as view
/// description `desc` (none: all of it) of a shader-resource or unordered
/// view says. Typed views are counted: made as raw ones for now.
fn buffer_view(at: u64, len: u64, desc: Option<&[u32; 10]>, unordered: bool, meta: &mut SlotMeta) -> Entry {
    let (offset, size) = desc.map_or((0, len), |d| buffer_range(d, unordered, len));
    // Shaders may reach it at computed addresses too (`crate::metal::pages`).
    pages::name_holding(at + offset, size);
    // A typed view (a format, neither raw nor structured): a texture buffer
    // in its format, starting where the view does.
    let typed = desc.filter(|d| {
        let words = if unordered { 2 } else { 4 };
        d[1] == 1 && d[0] != 0 && d[8] & 1 == 0 && d[words + 3] == 0
    });
    let place = if !unordered && typed.is_none() {
        crate::metal::memory::translate_buffer_srv(at + offset, size)
    } else {
        crate::metal::memory::translate(at + offset, size)
    };
    let entry = match place {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            meta.uav = unordered;
            if typed.is_none() && (p.left as u64) < size {
                // Cut short: re-mirror this slot when the rest arrives.
                // From macbox-gdk cd4a2e5d14.
                meta.missed_va = cut_waits_on(at + offset, size);
            }
            Entry { gpu: p.gpu, view: 0, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if at + offset != 0 {
                meta.missed_va = at + offset;
            }
            Entry::default()
        }
    };
    // What the slot takes when its wrap goes: a stand-in, typed or not.
    let stand = stand_in(desc.map_or(0, |d| d[0])).unwrap_or(0);
    meta.null_view = stand;
    if let Some(d) = typed {
        match typed_view(place, at + offset, size, d[0], unordered, meta) {
            Ok(id) => return Entry { view: id, ..entry },
            // A typed access must find a texture buffer: id 0 faults the GPU
            // where D3D12's null view takes it. A stand-in of the format's
            // kind reads 0 and takes the writes.
            Err(why) => {
                if why == 3 && at + offset != 0 {
                    meta.missed_va = at + offset;
                }
                return Entry { view: stand, ..entry };
            }
        }
    }
    // A raw or structured view: the console keeps a format in every buffer
    // descriptor, and shaders may issue typed accesses through views described
    // as raw or structured. A stand-in texture buffer prevents a GPU fault.
    // The shader reads the data by address, so the stand-in is no content
    // missing ([`MetalHeap::buffer_by_design`]).
    meta.buffer_by_design = true;
    Entry { view: stand, ..entry }
}

/// The default float stand-in texture buffer resource id (0 if unavailable).
pub(crate) fn stand_in_default() -> u64 {
    stand_in(0).unwrap_or(0)
}

/// A texture buffer typed accesses may go through where a view has none of
/// its own, for DXGI format `dxgi`'s kind (float, unsigned or signed
/// integer): 64K texels of four 32-bit channels over zeros of ours, made
/// once per kind.
fn stand_in(dxgi: u32) -> Option<u64> {
    use crate::metal::format::mtl;
    static STAND_INS: [std::sync::OnceLock<Option<(crate::metal::pages::Ours, u64)>>; 3] =
        [const { std::sync::OnceLock::new() }; 3];
    let (kind, format) = match super::host::integer_format(crate::resource::pc_format(dxgi)) {
        Some(false) => (1, mtl::RGBA32_UINT),
        Some(true) => (2, mtl::RGBA32_SINT),
        None => (0, mtl::RGBA32_FLOAT),
    };
    STAND_INS[kind]
        .get_or_init(|| {
            const TEXELS: u64 = 1 << 16;
            let zeros = crate::metal::pages::Ours::new((TEXELS * 16) as usize)?;
            let v = crate::metal::metal()?.buffer_view(zeros.handle(), 0, TEXELS, format, 16)?;
            Some((zeros, v.resource_id))
        })
        .as_ref()
        .map(|(_, id)| *id)
}

/// A typed buffer view kept for a wrap: its Metal handle, the resource id a
/// slot names it by, and the frame it was last handed out on (what
/// [`evict_cold_typed`] ages it by).
struct TypedView {
    view: Handle,
    id: u64,
    last: AtomicU64,
}

/// Sharded by wrap instance id: typed buffer views keyed by `wrap_id` ->
/// `(buffer handle, offset in it, texels, Metal format) -> view`.
/// Keying by `wrap_id` makes [`wrap_gone`] O(1) instead of scanning the shard.
const TYPED_SHARDS: usize = 16;
type TypedKey = (Handle, u64, u64, u64);
type TypedMap = HashMap<u64, HashMap<TypedKey, TypedView>>;
static TYPED: [RwLock<Option<TypedMap>>; TYPED_SHARDS] = [const { RwLock::new(None) }; TYPED_SHARDS];
/// The typed buffer views alive over every shard: below [`TYPED_CAP`] there is
/// nothing for [`evict_cold_typed`] to look at.
static TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn typed_shard(wrap_id: u64) -> &'static RwLock<Option<TypedMap>> {
    &TYPED[(wrap_id as usize) & (TYPED_SHARDS - 1)]
}

/// Shadow typed SRV buffers for formats Metal lacks natively (`RGB32` `dxgi=6/7/8`,
/// widened 12->16 B/element to `RGBA32`) and for unaligned (`offset % 16 != 0`)
/// typed SRVs. Keyed by `wrap_id` so [`wrap_gone`] releases them in O(1).
struct ShadowTyped {
    view_handle: Handle,
    buf_handle: Handle,
    resource_id: u64,
    /// Bytes it holds (its own buffer's, or its share of a packed block).
    bytes: u64,
    /// `buf_handle` is a block of [`shadow_pack`], shared with others.
    packed: bool,
    /// Its number in [`SHADOW_SERIALS`] (`MIX_METAL_SHADOW_REFS=1`).
    serial: u64,
    /// Heap slots holding its view (`MIX_METAL_SHADOW_REFS=1`): taken under
    /// `SHADOW_TYPED`'s read lock, and the shadow is released under its write
    /// lock once none is left, so no slot is handed a released view.
    refs: AtomicU32,
}

/// mac: `MIX_METAL_SHADOW_REFS=1` (off by default): a shadow typed view is
/// released once no heap slot holds it, not only when its wrap goes. A wrap
/// lives as long as the title's allocation: a long-lived buffer the title
/// views at ever new offsets (RGB32 views, widened) made a shadow per offset
/// that only the wrap's end released -- about 800 a minute, 50 MiB a minute of
/// GPU memory, standing still at one spot.
fn shadow_refs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_SHADOW_REFS");
        if on {
            tracing::info!("MIX_METAL_SHADOW_REFS=1: shadow typed views are released once no heap slot holds them");
        }
        on
    })
}

/// Shadows by serial: the wrap and key they are kept under in [`SHADOW_TYPED`].
static SHADOW_SERIALS: Mutex<Option<HashMap<u64, (u64, ShadowKey)>>> = Mutex::new(None);
static SHADOW_SERIAL: AtomicU64 = AtomicU64::new(1);

/// A heap slot no longer holds shadow `serial`: the last one releases it (its
/// view and buffer go to [`crate::metal::memory::bury`], after the GPU work
/// that may still read them).
fn shadow_unref(serial: u64) {
    let Some((wrap_id, key)) =
        SHADOW_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&serial).copied())
    else {
        return;
    };
    let last = {
        let guard = SHADOW_TYPED.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref().and_then(|m| m.get(&wrap_id)).and_then(|w| w.get(&key)) {
            Some(s) if s.serial == serial => {
                let refs = s.refs.load(Ordering::Acquire);
                refs != 0 && s.refs.fetch_sub(1, Ordering::AcqRel) == 1
            }
            _ => false,
        }
    };
    if !last {
        return;
    }
    let mut gone = Vec::new();
    {
        let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { return };
        let Some(w) = map.get_mut(&wrap_id) else { return };
        // Taken again between the two locks: kept.
        if !w.get(&key).is_some_and(|s| s.serial == serial && s.refs.load(Ordering::Acquire) == 0) {
            return;
        }
        let s = w.remove(&key).expect("checked above");
        if w.is_empty() {
            map.remove(&wrap_id);
        }
        SHADOW_TYPED_COUNT.fetch_sub(1, Ordering::Relaxed);
        SHADOW_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(|m| m.remove(&serial));
        SHADOW_RELEASED.fetch_add(1, Ordering::Relaxed);
        shadow_release(s, &mut gone);
    }
    for h in gone.into_iter().filter(|&h| h != 0) {
        crate::metal::memory::bury(h);
    }
}

/// Shadows [`shadow_unref`] released (the `metal shadows made` line).
static SHADOW_RELEASED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn shadow_released() -> u64 {
    SHADOW_RELEASED.load(Ordering::Relaxed)
}

/// Shadows alive and the bytes they hold (the frame line's `shadows`).
static SHADOW_TYPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The shadow typed views alive and the bytes they hold, and the bytes of
/// the packed blocks (`MIX_METAL_SHADOW_PACK`) holding them.
/// Shadows made since the start by the path that made them: outside any wrap
/// (wrap id 0, never released by `wrap_gone`), an RGB32 widen, an unaligned
/// typed view (the frame line's `shadows_made`, leak diagnosis).
static SHADOW_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn shadow_made() -> [u64; 3] {
    [0, 1, 2].map(|i| SHADOW_MADE[i].load(Ordering::Relaxed))
}

pub(crate) fn shadow_stats() -> (usize, u64, u64) {
    (SHADOW_TYPED_COUNT.load(Ordering::Relaxed), SHADOW_TYPED_BYTES.load(Ordering::Relaxed), shadow_pack::block_bytes())
}

/// Releases shadow `s`'s view and buffer (or its share of a packed block)
/// once in-flight GPU work is done: the handles go to `out`.
fn shadow_release(s: ShadowTyped, out: &mut Vec<Handle>) {
    SHADOW_TYPED_BYTES.fetch_sub(s.bytes, Ordering::Relaxed);
    out.push(s.view_handle);
    if s.packed {
        out.extend(shadow_pack::free(s.buf_handle));
    } else {
        out.push(s.buf_handle);
    }
}

/// mac (`MIX_METAL_SHADOW_PACK=1`, off by default): shadow typed views
/// packed into shared 4 MiB blocks instead of a buffer each. A shadow is
/// copied once when made and lives until its wrap goes; most are far below
/// 64 KiB, but a buffer of its own is a 64 KiB multiple (`make_buffer`'s
/// pooled heaps), so thousands of them hold hundreds of MiB. Here each takes
/// its size rounded to 256 bytes in a block; a block is released once every
/// shadow in it is gone. Space is never handed out twice (a bump allocator),
/// so the GPU never reads a slot written again; contents and lifetimes are
/// as before. Shadows above 1 MiB keep a buffer of their own.
mod shadow_pack {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::metal::Handle;

    const BLOCK: usize = 4 << 20;
    const ALIGN: usize = 256;
    pub(super) const MAX_PACKED: usize = 1 << 20;

    struct Block {
        cpu: usize,
        used: usize,
        live: usize,
    }

    #[derive(Default)]
    struct Packer {
        blocks: HashMap<Handle, Block>,
        current: Option<Handle>,
    }

    static PACKER: Mutex<Option<Packer>> = Mutex::new(None);
    static BLOCK_BYTES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var("MIX_METAL_SHADOW_PACK").is_ok_and(|v| v == "1");
            if on {
                tracing::info!("MIX_METAL_SHADOW_PACK: shadow typed views share 4 MiB blocks, each its size rounded to 256 bytes");
            }
            on
        })
    }

    pub(super) fn block_bytes() -> u64 {
        BLOCK_BYTES.load(Ordering::Relaxed)
    }

    /// Room for `len` bytes, zeroed and never used before: the block, the
    /// offset in it and the CPU address. `None` if no block could be made.
    pub(super) fn alloc(len: usize) -> Option<(Handle, u64, usize)> {
        let len = len.next_multiple_of(ALIGN).max(ALIGN);
        let mut guard = PACKER.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.get_or_insert_with(Packer::default);
        let fits = p.current.and_then(|h| p.blocks.get(&h)).is_some_and(|b| b.used + len <= BLOCK);
        if !fits {
            let m = crate::metal::metal()?;
            let buf = m.new_buffer(BLOCK)?;
            BLOCK_BYTES.fetch_add(BLOCK as u64, Ordering::Relaxed);
            // The full block before: released if nothing in it lives.
            if let Some(old) = p.current.replace(buf.handle)
                && p.blocks.get(&old).is_some_and(|b| b.live == 0)
            {
                p.blocks.remove(&old);
                BLOCK_BYTES.fetch_sub(BLOCK as u64, Ordering::Relaxed);
                crate::metal::memory::bury(old);
            }
            p.blocks.insert(buf.handle, Block { cpu: buf.cpu, used: 0, live: 0 });
        }
        let handle = p.current?;
        let b = p.blocks.get_mut(&handle)?;
        let at = b.used;
        b.used += len;
        b.live += 1;
        Some((handle, at as u64, b.cpu + at))
    }

    /// One shadow in block `handle` is gone: the block, to be released once
    /// in-flight work is done, if nothing in it lives and it takes no more.
    pub(super) fn free(handle: Handle) -> Option<Handle> {
        let mut guard = PACKER.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.as_mut()?;
        let b = p.blocks.get_mut(&handle)?;
        b.live = b.live.saturating_sub(1);
        if b.live == 0 && p.current != Some(handle) {
            p.blocks.remove(&handle);
            BLOCK_BYTES.fetch_sub(BLOCK as u64, Ordering::Relaxed);
            return Some(handle);
        }
        None
    }
}

type ShadowKey = (u64, u64, u32);
type ShadowMap = HashMap<u64, HashMap<ShadowKey, ShadowTyped>>;
static SHADOW_TYPED: RwLock<Option<ShadowMap>> = RwLock::new(None);
static SHADOW_TYPED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Copies (or widens 12->16 B/element when `widen_w` is `Some`) `src_bytes`
/// from title memory `address` into shared Metal buffer memory `dst_cpu`.
fn fill_shadow_typed(address: u64, src_bytes: usize, dst_cpu: usize, widen_w: Option<u32>, tmp: &mut Vec<u8>) -> bool {
    tmp.resize(src_bytes, 0);
    if !crate::host::read_into(address as *const u8, &mut tmp[..src_bytes]) {
        return false;
    }
    if let Some(w) = widen_w {
        let count = src_bytes / 12;
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `count * 16` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u32, count * 4) };
        for i in 0..count {
            let s = i * 12;
            dst[i * 4] = u32::from_le_bytes(tmp[s..s + 4].try_into().unwrap());
            dst[i * 4 + 1] = u32::from_le_bytes(tmp[s + 4..s + 8].try_into().unwrap());
            dst[i * 4 + 2] = u32::from_le_bytes(tmp[s + 8..s + 12].try_into().unwrap());
            dst[i * 4 + 3] = w;
        }
    } else {
        // SAFETY: `dst_cpu` is a live Metal shared buffer of at least `src_bytes` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_cpu as *mut u8, src_bytes) };
        dst.copy_from_slice(&tmp[..src_bytes]);
    }
    true
}

/// mac (`MIX_METAL_SHADOW_UNWRAPPED=1`, **off by default**): a typed view of
/// memory **no wrap holds** is served by a copy of the title's bytes, which is
/// how main's `e0a698ea` made it. Off, the view is refused (`Err(3)`, the
/// stand-in and a slot waiting on the address) as it was before that commit.
///
/// Off, because the copy cannot be kept current and cannot be released:
///
/// - It is made once under `wrap_id` 0, and a shadow is refreshed by the wrap
///   it was made from being released or re-read - and there is none, so nothing
///   tells it the title wrote. `MetalHeap::mirror` does not even re-make a slot
///   whose descriptor record is unchanged (the same generation and index), so
///   the copy is not re-requested per frame either: a title that writes such a
///   buffer every frame reads its first-frame contents for the life of the
///   slot (a dynamic vertex buffer, a video plane, a phone screen).
/// - `next_wrap_id` never returns 0 and `take_wrap_views` is only called with a
///   real wrap id, so no path releases one: a session grows by a 64 KiB to 1 MiB
///   buffer per distinct address, plus its view, and `device_mib` climbs.
///
/// Making it current needs a per-frame walk of these entries, and a long session
/// holds thousands of shadows (`shadows=8061` in one run's frame line), so the
/// walk would copy megabytes a frame on a path that is not a wrap's zero copy.
/// Releasing one needs the slots that name its resource id, which nothing keeps
/// (freeing it would leave a slot naming a buried resource, and the descriptor
/// layer never re-makes that slot to notice). A refused view is bounded and never
/// stale, and the wrap that later holds the memory repairs the slot through
/// `missed_va` - the same way a cut view is repaired.
fn shadow_unwrapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MIX_METAL_SHADOW_UNWRAPPED").is_ok_and(|v| v == "1");
        if on {
            tracing::info!(
                "MIX_METAL_SHADOW_UNWRAPPED=1: a typed view of memory no wrap holds copies the \
                 title's bytes once, and keeps them (stale once it is written, never released)"
            );
        }
        on
    })
}

// A view's typed twin is described by the view's own fields; bundling them would only copy them.
#[allow(clippy::too_many_arguments)]
fn shadow_typed_view(
    wrap_id: u64,
    address: u64,
    src_bytes: u64,
    dxgi: u32,
    mtl_format: u64,
    texels: u64,
    dst_elem_bytes: u64,
    widen_w: Option<u32>,
    held: &mut u64,
) -> Result<u64, usize> {
    const MAX_SHADOW_BYTES: u64 = 16 << 20;
    let refs = shadow_refs();
    let dst_bytes = texels.checked_mul(dst_elem_bytes).ok_or(0usize)?;
    if src_bytes == 0 || dst_bytes == 0 || dst_bytes > MAX_SHADOW_BYTES {
        return Err(0);
    }
    let key = (address, src_bytes, dxgi);
    if let Some(id) = SHADOW_TYPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&wrap_id))
        .and_then(|w| w.get(&key))
        .map(|s| {
            // Taken under the read lock: `shadow_unref` releases only under
            // the write lock, after testing that none is held.
            if refs {
                s.refs.fetch_add(1, Ordering::AcqRel);
                *held = s.serial;
            }
            s.resource_id
        })
    {
        return Ok(id);
    }
    let m = crate::metal::metal().ok_or(4usize)?;
    // Packed into a shared block (`MIX_METAL_SHADOW_PACK`), or a buffer
    // of its own: a 64 KiB multiple so `make_buffer` suballocates from
    // `buf_heaps` with no residency churn.
    let packed = (shadow_pack::on() && dst_bytes as usize <= shadow_pack::MAX_PACKED)
        .then(|| shadow_pack::alloc(dst_bytes as usize))
        .flatten();
    let (buf_handle, offset, cpu, bytes) = match packed {
        Some((h, at, cpu)) => (h, at, cpu, (dst_bytes as usize).next_multiple_of(256) as u64),
        None => {
            let alloc_len = (dst_bytes as usize).next_multiple_of(65536);
            let buf = m.new_buffer(alloc_len).ok_or(4usize)?;
            (buf.handle, 0, buf.cpu, alloc_len as u64)
        }
    };
    let shadow = |view_handle: Handle, resource_id: u64| ShadowTyped {
        view_handle,
        buf_handle,
        resource_id,
        bytes,
        packed: packed.is_some(),
        serial: 0,
        refs: AtomicU32::new(0),
    };
    let mut tmp = Vec::new();
    let _ = fill_shadow_typed(address, src_bytes as usize, cpu, widen_w, &mut tmp);
    let Some(v) = m.buffer_view(buf_handle, offset, texels, mtl_format, dst_elem_bytes) else {
        let mut gone = Vec::new();
        SHADOW_TYPED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        shadow_release(shadow(0, 0), &mut gone);
        // No view was made: only the buffer (or block share) goes.
        for h in gone.into_iter().filter(|&h| h != 0) {
            crate::metal::memory::bury(h);
        }
        return Err(4);
    };
    SHADOW_TYPED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    let mut guard = SHADOW_TYPED.write().unwrap_or_else(|e| e.into_inner());
    let entry = guard.get_or_insert_with(HashMap::new).entry(wrap_id).or_default();
    if let Some(existing) = entry.get(&key) {
        let id = existing.resource_id;
        if refs {
            existing.refs.fetch_add(1, Ordering::AcqRel);
            *held = existing.serial;
        }
        drop(guard);
        let mut gone = Vec::new();
        shadow_release(shadow(v.handle, v.resource_id), &mut gone);
        for h in gone {
            crate::metal::memory::bury(h);
        }
        return Ok(id);
    }
    let id = v.resource_id;
    let mut made = shadow(v.handle, id);
    if refs {
        made.serial = SHADOW_SERIAL.fetch_add(1, Ordering::Relaxed);
        made.refs = AtomicU32::new(1);
        *held = made.serial;
        SHADOW_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(made.serial, (wrap_id, key));
    }
    entry.insert(key, made);
    SHADOW_TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
    let path = if wrap_id == 0 { 0 } else if widen_w.is_some() { 1 } else { 2 };
    SHADOW_MADE[path].fetch_add(1, Ordering::Relaxed);
    Ok(id)
}

/// A texture buffer for a typed view of `size` bytes of title memory at
/// `address` in DXGI format `dxgi`: its resource id. Widens `RGB32` SRVs
/// (`dxgi=6/7/8`) to `RGBA32`, clamps to the available contiguous wrap prefix,
/// and shadows unaligned (`offset % 16 != 0`) typed SRVs so shaders read real
/// data instead of zeros.
fn typed_view(
    place: Option<crate::metal::memory::Place>,
    address: u64,
    size: u64,
    dxgi: u32,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Result<u64, usize> {
    let made = typed_view_inner(place, address, size, dxgi, unordered, meta);
    // mac: why a **writable** view could not be made, for the frame line
    // (`crate::uav_standin`): a slot on the stand-in is a store that lands in
    // the port's dummy, and the reason says whether a later frame can repair
    // it or nothing can without a different rule.
    if unordered
        && let Err(why) = made
    {
        crate::uav_standin::note_refusal(why);
    }
    made
}

/// [`typed_view`]'s body: the texture buffer for `size` bytes of title memory
/// at `address`, or the code that says why not (`0` a format or size no texel
/// reader takes, `1` a block-compressed record, `2` an offset unordered views
/// cannot align, `3` a range no wrap holds, `4` a view Metal refused).
fn typed_view_inner(
    place: Option<crate::metal::memory::Place>,
    address: u64,
    size: u64,
    dxgi: u32,
    unordered: bool,
    meta: &mut SlotMeta,
) -> Result<u64, usize> {
    use crate::metal::format;
    let pc = crate::resource::pc_format(dxgi);
    let (bytes, block) = crate::resource::element(dxgi).ok_or(0usize)?;
    if bytes == 0 || size < bytes {
        return Err(0);
    }
    if block != 1 {
        return Err(1);
    }
    let Some(place) = place else {
        if !unordered && address >= 0x10000 && size <= (1 << 20) && shadow_unwrapped() {
            let (end, readable) = crate::host::source_region(address as usize);
            let avail = end.saturating_sub(address as usize) as u64;
            if readable && avail >= bytes {
                let format = format::pixel(pc);
                if format != format::mtl::INVALID {
                    let width = size.min(avail) / bytes;
                    if width > 0 {
                        return shadow_typed_view(0, address, width * bytes, dxgi, format, width, bytes, None, &mut meta.shadow);
                    }
                }
            }
        }
        if address >= 0x10000 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 12 {
                tracing::warn!(address = format_args!("{address:#x}"), size, dxgi, "metal: a typed view outside any wrap");
            }
        }
        return Err(3);
    };
    let avail = place.left as u64;
    if avail < size {
        // Re-mirror this slot if tail pages arrive later, while reading the valid prefix now.
        if address != 0 {
            meta.missed_va = address.saturating_add(avail);
        }
        if avail < bytes {
            return Err(3);
        }
    }
    let effective = size.min(avail);
    // 3-channel 32-bit typed SRVs (`R32G32B32_FLOAT/UINT/SINT`, dxgi=6/7/8):
    // Metal has no 96-bit texture buffer format, so widen to RGBA32 (matching D3D12).
    if matches!(pc, 6..=8) {
        if unordered {
            return Err(0);
        }
        let (mtl_fmt, w) = match pc {
            6 => (format::mtl::RGBA32_FLOAT, 1.0f32.to_bits()),
            7 => (format::mtl::RGBA32_UINT, 1u32),
            _ => (format::mtl::RGBA32_SINT, 1u32),
        };
        let texels = effective / 12;
        return shadow_typed_view(place.wrap_id, address, texels * 12, dxgi, mtl_fmt, texels, 16, Some(w), &mut meta.shadow);
    }
    let format = format::pixel(pc);
    if format == format::mtl::INVALID {
        return Err(0);
    }
    let width = effective / bytes;
    if place.offset % 16 != 0 {
        if unordered {
            return Err(2);
        }
        return shadow_typed_view(place.wrap_id, address, width * bytes, dxgi, format, width, bytes, None, &mut meta.shadow);
    }
    let key = (place.handle, place.offset, width, format);
    let shard = typed_shard(place.wrap_id);
    if let Some(tv) = shard
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&place.wrap_id))
        .and_then(|w| w.get(&key))
    {
        tv.last.store(crate::frame::current(), Ordering::Relaxed);
        return Ok(tv.id);
    }
    let mut typed = shard.write().unwrap_or_else(|e| e.into_inner());
    let by_wrap = typed.get_or_insert_with(HashMap::new).entry(place.wrap_id).or_default();
    if let Some(tv) = by_wrap.get(&key) {
        tv.last.store(crate::frame::current(), Ordering::Relaxed);
        return Ok(tv.id);
    }
    let v = crate::metal::metal().and_then(|m| m.buffer_view(place.handle, place.offset, width, format, bytes)).ok_or(4usize)?;
    by_wrap.insert(key, TypedView { view: v.handle, id: v.resource_id, last: AtomicU64::new(crate::frame::current()) });
    TYPED_COUNT.fetch_add(1, Ordering::Relaxed);
    Ok(v.resource_id)
}

/// Wrap instance `wrap_id` is released (`crate::metal::memory`): the slots
/// made from it are made null, and its typed views are removed in O(1) and
/// returned to be buried once in-flight GPU work finishes.
pub(crate) fn take_wrap_views(wrap_id: u64) -> Vec<Handle> {
    let mut views = Vec::new();
    if let Some(removed) = typed_shard(wrap_id)
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&wrap_id))
    {
        TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        views.extend(removed.into_values().map(|tv| tv.view));
    }
    if SHADOW_TYPED_COUNT.load(Ordering::Relaxed) != 0
        && let Some(removed) = SHADOW_TYPED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&wrap_id))
    {
        SHADOW_TYPED_COUNT.fetch_sub(removed.len(), Ordering::Relaxed);
        let mut serials = SHADOW_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
        for s in removed.into_values() {
            // Slots still holding it give nothing back (`shadow_unref` finds
            // no serial).
            if let Some(m) = serials.as_mut() {
                m.remove(&s.serial);
            }
            shadow_release(s, &mut views);
        }
    }
    views
}

pub(crate) fn wrap_gone(wrap_id: u64) -> Vec<Handle> {
    forget_uses(wrap_id);
    take_wrap_views(wrap_id)
}

/// How many typed buffer views the run keeps before [`evict_cold_typed`] looks
/// at them: a live descriptor slot's view is the point of the cache, and a few
/// thousand of them is a working set, not a leak.
const TYPED_CAP: usize = 2048;

/// Retires the typed buffer views no live descriptor-heap slot has named for
/// `idle` frames, and returns their handles to bury once the GPU has run what
/// it was given (`crate::metal::memory::bury_view`).
///
/// This is macbox-gdk `f40cdf1`'s phase 20, the pass that kept a long-lived
/// ring or heap wrap from accumulating hundreds of thousands of leaked
/// `MTLTexture` buffer views in `Malloc Tiny`. A view goes only when nothing
/// names its `resource_id`: the slot a shader reads it through holds that id,
/// and the GPU reads it when the slot is bound, so a view a slot still names
/// stays ([`crate::metal_residency::cold_typed_view_goes`]). The scan is the
/// one [`wrap_in_use`] makes — the chunks [`USES`] records for the wrap — and
/// the caller holds `memory::BUILDING.write()`, so no sync can install a view
/// between the scan and the removal.
pub(crate) fn evict_cold_typed(frame: u64, idle: u64) -> Vec<Handle> {
    if TYPED_COUNT.load(Ordering::Relaxed) <= TYPED_CAP {
        return Vec::new();
    }
    // The wraps that have a view cold enough to go: what the heap scan below
    // has to look for. Nothing else is looked at.
    let mut wraps: Vec<u64> = Vec::new();
    for shard in &TYPED {
        let guard = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_ref() else { continue };
        for (&wrap_id, by_wrap) in map {
            if by_wrap.values().any(|tv| frame.saturating_sub(tv.last.load(Ordering::Relaxed)) >= idle) {
                wraps.push(wrap_id);
            }
        }
    }
    if wraps.is_empty() {
        return Vec::new();
    }
    let named = named_view_ids(&wraps);
    let mut gone = Vec::new();
    for shard in &TYPED {
        let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_mut() else { continue };
        map.retain(|_, by_wrap| {
            let before = by_wrap.len();
            by_wrap.retain(|_, tv| {
                if !crate::metal_residency::cold_typed_view_goes(frame, tv.last.load(Ordering::Relaxed), idle, named.contains(&tv.id)) {
                    return true;
                }
                gone.push(tv.view);
                false
            });
            TYPED_COUNT.fetch_sub(before - by_wrap.len(), Ordering::Relaxed);
            !by_wrap.is_empty()
        });
    }
    gone
}

/// The resource ids of the typed buffer views the live descriptor heaps' slots
/// name from any of `wraps`: every slot of a chunk [`USES`] records for one of
/// them whose `slot_wraps` word still says it (the chunks [`wrap_in_use`]
/// scans, collecting the view instead of answering whether there is one).
fn named_view_ids(wraps: &[u64]) -> FastSet<u64> {
    let mut chunks: Vec<(usize, u32)> = Vec::new();
    for &wrap_id in wraps {
        let uses = use_shard(wrap_id).lock().unwrap_or_else(|e| e.into_inner());
        let Some(list) = uses.as_ref().and_then(|map| map.get(&wrap_id)) else { continue };
        chunks.extend(list.iter().copied());
    }
    let mut named = FastSet::default();
    if chunks.is_empty() {
        return named;
    }
    chunks.sort_unstable();
    chunks.dedup();
    let wanted: FastSet<u64> = wraps.iter().copied().collect();
    let heaps: HashMap<usize, Arc<MetalHeap>> = {
        let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        live.iter().flatten().filter_map(|(&addr, w)| Some((addr, w.upgrade()?))).collect()
    };
    for (heap, chunk) in chunks {
        let Some(h) = heaps.get(&heap) else { continue };
        let first = (chunk as usize) << WRAP_CHUNK_SHIFT;
        let last = ((chunk as usize + 1) << WRAP_CHUNK_SHIFT).min(h.count as usize);
        for slot in first..last {
            if !wanted.contains(&(h.slot_wraps[slot].load(Ordering::Relaxed) & WRAP_MASK)) {
                continue;
            }
            // SAFETY: inside the heap's entries, which `write_entry` stores as
            // three atomic words, so this reads a whole view id, old or new.
            let words = unsafe { &*h.entries.add(slot).cast::<[AtomicU64; 3]>() };
            let view = words[1].load(Ordering::Acquire);
            if view != 0 {
                named.insert(view);
            }
        }
    }
    named
}

/// The address a slot waits on for a view of `size` bytes at `address` that
/// was cut short: the first address of the range no wrap holds (a wrap
/// arriving there wakes the slot). 0 where wraps hold all of it.
///
/// From macbox-gdk cd4a2e5d14: a view cut at the end of its first wrap used to
/// keep its cut metadata forever, so every read past the cut returned zero —
/// which is the pre-skin pool's 299 positions when its view crosses a wrap.
fn cut_waits_on(address: u64, size: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    crate::metal::memory::first_gap(address, size).unwrap_or(0)
}

/// A buffer entry for `size` bytes of title memory at `address`: its GPU
/// address and size, or null where no wrap holds it.
fn buffer(address: u64, size: u64, meta: &mut SlotMeta) -> Entry {
    let view = stand_in(0).unwrap_or(0);
    // A constant buffer is read by address: its stand-in texture buffer is
    // there for a typed access that cannot fault, not for missing content.
    meta.buffer_by_design = true;
    match crate::metal::memory::translate(address, size) {
        Some(p) => {
            meta.wrap_id = p.wrap_id;
            meta.null_view = view;
            if (p.left as u64) < size {
                // Cut short: re-mirror this slot when the rest arrives, as the
                // typed path does. From macbox-gdk cd4a2e5d14.
                meta.missed_va = cut_waits_on(address, size);
            }
            Entry { gpu: p.gpu, view, metadata: size.min(p.left as u64).min(u64::from(u32::MAX)) }
        }
        None => {
            if address != 0 {
                meta.missed_va = address;
            }
            Entry { gpu: 0, view, metadata: 0 }
        }
    }
}

/// mac: `MIX_MIP_BIAS_LOG=1`, log only: what the title's samplers carry
/// in their bias word, which Metal honours from macOS 26 and the bridge now
/// passes (`sampler_args`). It says whether the title asks for a bias at all,
/// so a run with and without it tells whether the plumbing can change the
/// picture. Logged once for each of the first eight values and then at every
/// thousandth non-zero sampler; nothing changes in what is drawn.
fn note_bias(bits: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: OnceLock<bool> = OnceLock::new();
    static SAMPLERS: AtomicU64 = AtomicU64::new(0);
    static BIASED: AtomicU64 = AtomicU64::new(0);
    static SEEN: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("MIX_MIP_BIAS_LOG").is_ok_and(|v| v.trim() == "1")) {
        return;
    }
    let total = SAMPLERS.fetch_add(1, Relaxed) + 1;
    if bits == 0 {
        return;
    }
    let biased = BIASED.fetch_add(1, Relaxed) + 1;
    let seen = SEEN.get_or_init(|| Mutex::new(Vec::new()));
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 8 && !seen.contains(&bits) {
        seen.push(bits);
        tracing::info!(
            bias = f32::from_bits(bits),
            distinct = seen.len(),
            "MIX_MIP_BIAS_LOG: a bias the title's samplers ask for (MipLODBias, now Metal's lodBias)"
        );
    }
    if biased == 1 || biased.is_multiple_of(1000) {
        tracing::info!(biased, total, "MIX_MIP_BIAS_LOG: samplers with a non-zero bias");
    }
}

/// Metal sampler states by D3D12 description, made once each.
static SAMPLERS: RwLock<Option<Samplers>> = RwLock::new(None);

/// A sampler entry for a D3D12 sampler description (as 13 words: filter,
/// address U V W, LOD bias, anisotropy, compare, border RGBA, LOD min and
/// max): the Metal sampler's id, and its LOD bias in the metadata.
fn sampler_entry(words: [u32; 13]) -> Entry {
    note_bias(words[4]);
    if let Some(&(_, id)) = SAMPLERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&words)) {
        return Entry { gpu: id, view: 0, metadata: u64::from(words[4]) };
    }
    let mut map = SAMPLERS.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let id = match map.get(&words) {
        Some(&(_, id)) => id,
        None => {
            let Some(m) = crate::metal::metal() else { return Entry::default() };
            let Some(s) = m.sampler(sampler_args(&words)) else { return Entry::default() };
            map.insert(words, (s.handle, s.resource_id));
            s.resource_id
        }
    };
    Entry { gpu: id, view: 0, metadata: u64::from(words[4]) }
}

/// The table Apple's converter adds after a root signature's parameters
/// when it has static samplers (its reflection: a `Table` of slot and space
/// −1 at the end of the top-level argument buffer): a sampler entry per
/// static sampler, in the root signature's order, as heap entries are. The
/// shaders read it for the samplers they do not make constant; without it
/// they read a pointer from past the arguments (shader validation: a load
/// at offset 32 of a 32-byte argument buffer). Tables are shared by every
/// pipeline with the same samplers; their GPU address.
pub(crate) fn static_sampler_table(samplers: &[mix_shader::emit::root::RootSampler]) -> Option<u64> {
    if samplers.is_empty() {
        return None;
    }
    // D3D12_SAMPLER_DESC words: the filter the host takes, address modes,
    // LOD bias, anisotropy, comparison, border colour, LOD range.
    let words: Vec<[u32; 13]> = samplers
        .iter()
        .map(|r| {
            let s = &r.sampler;
            // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black,
            // opaque white (and their integer forms).
            let border = match s.border {
                1 | 3 => [0.0, 0.0, 0.0, 1.0],
                2 | 4 => [1.0, 1.0, 1.0, 1.0],
                _ => [0.0f32; 4],
            };
            [
                r.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                border[0].to_bits(),
                border[1].to_bits(),
                border[2].to_bits(),
                border[3].to_bits(),
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        })
        .collect();
    struct Tables {
        made: HashMap<Vec<[u32; 13]>, u64>,
        blocks: Vec<pages::Ours>,
        used: usize,
    }
    static TABLES: Mutex<Option<Tables>> = Mutex::new(None);
    const BLOCK: usize = 1 << 20;
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let t = tables.get_or_insert_with(|| Tables { made: HashMap::new(), blocks: Vec::new(), used: BLOCK });
    if let Some(&gpu) = t.made.get(&words) {
        return Some(gpu);
    }
    let bytes = words.len() * size_of::<Entry>();
    if bytes > BLOCK {
        return None;
    }
    if t.used + bytes > BLOCK {
        t.blocks.push(pages::Ours::new(BLOCK)?);
        t.used = 0;
    }
    let block = t.blocks.last()?;
    for (i, w) in words.iter().enumerate() {
        let e = sampler_entry(*w);
        // SAFETY: inside the block: `used + bytes` fits.
        unsafe { block.at.add(t.used).cast::<Entry>().add(i).write(e) };
    }
    let gpu = block.gpu + t.used as u64;
    t.used += bytes;
    t.made.insert(words, gpu);
    Some(gpu)
}

/// Metal's `lodBias` range: S4.6, as D3D12's MipLODBias is `[-16, 15.99]`.
const MIN_LOD_BIAS: f32 = -16.0;
const MAX_LOD_BIAS: f32 = 15.99;

/// A D3D12 sampler description as Metal's.
fn sampler_args(w: &[u32; 13]) -> SamplerArgs {
    let filter = w[0];
    let linear = |bit: u32| u64::from(filter >> bit & 1);
    let anisotropic = filter & 0x40 != 0;
    let comparison = filter & 0x180 == 0x80;
    // D3D12 address modes (wrap 1, mirror 2, clamp 3, border 4, mirror
    // once 5) as Metal's.
    let address = |m: u32| match m {
        1 => 2,
        2 => 3,
        4 => 5,
        5 => 1,
        _ => 0,
    };
    // Metal's border colours: transparent black 0, opaque black 1, opaque
    // white 2. Depth/shadow samplers often specify (1, 0, 0, 0) for far-plane
    // white in R; map both (1, 1, 1, 1) and (1, 0, 0, 0) to opaque white.
    let (r, g, b, a) = (f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10]));
    let border = if r >= 0.5 && (a >= 0.5 || (g < 0.5 && b < 0.5)) {
        2
    } else if a >= 0.5 {
        1
    } else {
        0
    };
    let lod_min_f = f32::from_bits(w[11]);
    let lod_min = if lod_min_f.is_finite() { lod_min_f.max(0.0) } else { 0.0 };
    let lod_max_f = f32::from_bits(w[12]);
    let lod_max = if lod_max_f.is_finite() { lod_max_f.max(lod_min) } else { f32::MAX };
    // D3D12's MipLODBias word as Metal's `lodBias` (macOS 26): S4.6, so
    // [-16, 15.99], the range D3D12 gives the same field. Metal's samplers
    // were made with no bias at all before, so every deliberate blur or
    // sharpen in the title's own samplers was dropped.
    let bias_f = f32::from_bits(w[4]);
    let lod_bias = if bias_f.is_finite() { bias_f.clamp(MIN_LOD_BIAS, MAX_LOD_BIAS) } else { 0.0 };
    SamplerArgs {
        min: if anisotropic { 1 } else { linear(4) },
        mag: if anisotropic { 1 } else { linear(2) },
        // Metal: not mipmapped 0, nearest 1, linear 2.
        mip: 1 + linear(0),
        u: address(w[1]),
        v: address(w[2]),
        w: address(w[3]),
        compare: if comparison { crate::pipeline::metal::compare(windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC(w[6] as i32)) } else { 0 },
        anisotropy: if anisotropic { u64::from(w[5].clamp(1, 16)) } else { 1 },
        lod_min: u64::from(lod_min.to_bits()),
        lod_max: u64::from(lod_max.to_bits()),
        border,
        lod_bias: u64::from(lod_bias.to_bits()),
        normalized: 1,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stencil-plane view's channel map: D3D12's `X32_TYPELESS_G8X24_UINT`
    /// puts the stencil in **G**, Metal's `X32_Stencil8` returns it in **R**, so
    /// the view has to move R to G — which is what makes the `.g` a typed load
    /// reads the stencil, and the reason a record that asks for the plane
    /// (`crate::stencil_probe::view_asks_stencil`) needs no swizzle work of its
    /// own. The depth plane keeps D3D12's channel order.
    #[test]
    fn a_stencil_plane_view_puts_the_stencil_in_g() {
        use crate::metal::format::mtl;
        // Packed as `ViewArgs.swizzle`: a byte a channel, bit 32 set for a
        // non-identity map.
        let map = srv_swizzle(mtl::X32_STENCIL8, 0x1688);
        assert_eq!(map & 0xff, 0, "R: D3D12's X32 view reads 0 there");
        assert_eq!((map >> 8) & 0xff, 2, "G: Metal's Red, where the stencil is");
        assert_eq!((map >> 16) & 0xff, 0, "B: 0");
        assert_eq!((map >> 24) & 0xff, 1, "A: 1");
        assert_ne!(map & (1 << 32), 0, "not the identity map");
        assert_eq!(srv_swizzle(mtl::DEPTH32_FLOAT_STENCIL8, 0x1688), 0, "the depth plane is D3D12's own order");
    }

    /// A typed view of memory **no wrap holds** is refused by default: the slot
    /// takes the stand-in and waits on the address, and nothing is copied.
    ///
    /// Main's `e0a698ea` copied the title's bytes once under `wrap_id` 0 instead
    /// (`MIX_METAL_SHADOW_UNWRAPPED=1` brings it back). Nothing can tell
    /// that copy the title wrote - it is refreshed by its wrap, and it has none -
    /// so it froze at its first-frame contents, and nothing released it
    /// (`take_wrap_views` is only called with a real wrap id), so a session grew
    /// by a buffer per distinct address. Refusing is bounded, is never stale, and
    /// a wrap that arrives repairs the slot through `missed_va`.
    #[test]
    fn a_typed_view_of_memory_no_wrap_holds_is_refused_and_copies_nothing() {
        if shadow_unwrapped() {
            println!("SKIPPED a_typed_view_of_memory_no_wrap_holds_is_refused_and_copies_nothing: MIX_METAL_SHADOW_UNWRAPPED is set");
            return;
        }
        // SAFETY: our own allocation, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        let before = SHADOW_TYPED_COUNT.load(Ordering::Relaxed);
        let mut meta = SlotMeta::default();
        // R32_FLOAT over 16 elements, no wrap holding the memory.
        assert_eq!(
            typed_view_inner(None, at, 64, 41, false, &mut meta),
            Err(3),
            "a typed access has no texture buffer to name, so the slot takes the stand-in"
        );
        assert_eq!(SHADOW_TYPED_COUNT.load(Ordering::Relaxed), before, "and no copy is kept");
        assert_eq!(meta.missed_va, 0, "the refusal path leaves the waiting address to `buffer_view`");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Packed shadows (`MIX_METAL_SHADOW_PACK`) never share bytes, stay
    /// 256-byte aligned, roll over to a new block when one is full, and a
    /// full block goes once its last shadow does (the current one stays).
    /// Wine, Metal.
    #[test]
    fn packed_shadows_never_overlap_and_free_their_blocks() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED packed_shadows_never_overlap_and_free_their_blocks: no Metal bridge");
            return;
        }
        let sizes = [100usize, 4096, 300, 65_536, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 17];
        let got: Vec<(Handle, u64, usize)> = sizes.iter().map(|&n| shadow_pack::alloc(n).expect("room")).collect();
        let mut by_block: HashMap<Handle, Vec<(u64, u64)>> = HashMap::new();
        for (&(h, at, cpu), &n) in got.iter().zip(&sizes) {
            assert_eq!(at % 256, 0, "aligned");
            assert_ne!(cpu, 0);
            by_block.entry(h).or_default().push((at, at + n.next_multiple_of(256) as u64));
        }
        for ranges in by_block.values_mut() {
            ranges.sort_unstable();
            assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "no byte handed out twice");
            assert!(ranges.last().unwrap().1 <= 4 << 20, "inside the block");
        }
        assert!(by_block.len() >= 2, "four 1 MiB shadows after the rest roll over");
        let first = got[0].0;
        let last = got.last().unwrap().0;
        assert_ne!(first, last);
        // The full first block goes with its last shadow; the current one stays.
        let mut released = Vec::new();
        for &(h, ..) in &got {
            if let Some(gone) = shadow_pack::free(h) {
                released.push(gone);
            }
        }
        assert!(released.contains(&first), "the full block is released");
        assert!(!released.contains(&last), "the current block stays");
        for h in released {
            crate::metal::memory::bury(h);
        }
    }

    #[test]
    fn acceleration_structure_srv_preserves_its_title_address() {
        let mut desc = [0; 10];
        desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        desc[4] = 0x2345_6700;
        desc[5] = 0x12;
        assert_eq!(shader_address_words(Some(&View::Shader(0, Some(desc))), true, true),
            [0x2345_6700, 0x12, 0, 0]);
        assert_eq!(shader_address_words(Some(&View::Shader(0, Some(desc))), true, false), [0; 4]);
        assert_eq!(shader_address_words(None, true, true), [0; 4]);
        let constant = View::Constant(0x8_1234_0000, 256);
        assert_eq!(shader_address_words(Some(&constant), true, true),
            shader_address_words(Some(&constant), true, false));
    }

    #[cfg(mix_dxc_metal)]
    const TYPED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-typed.dxil"));

    /// Typed buffer views as texture buffers (`typed_view`): typed-test.hlsl
    /// reads 16 RGBA8 unorm texels through a typed SRV made from a view
    /// description and writes 3i + 1 through an R32 uint typed UAV, every
    /// value checked.
    #[cfg(mix_dxc_metal)]
    #[test]
    fn typed_buffer_views_read_and_write_in_their_format() {
        use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_buffer_views_read_and_write_in_their_format";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(TYPED, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MIX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, uav, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [data, uav, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // Title buffers, so naming them leaves no window over memory
            // other tests take after (`pages::name_holding`).
            pages::name_buffer(at, 1 << 16);
        }
        // Texel k (from element 4, so 16 bytes in): bytes (k, 2k, 3k, 255).
        for k in 0..64u64 {
            // SAFETY: inside `data`.
            unsafe { ((data + (4 + k) * 4) as *mut [u8; 4]).write([k as u8, 2 * k as u8, 3 * k as u8, 255]) };
        }
        // An RGBA8_UNORM SRV of 64 elements from element 4; an R32_UINT UAV of 64.
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[4], srv[6]) = (28, 1, 4, 64);
        let mut uav_desc = [0u32; 10];
        (uav_desc[0], uav_desc[1], uav_desc[4]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(data, 1 << 16, Some(&srv), false, &mut SlotMeta::default()),
            buffer_view(uav, 1 << 16, Some(&uav_desc), true, &mut SlotMeta::default()),
            buffer(out, 1 << 16, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "texture buffers made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // SAFETY: the outputs' first words; the GPU is done.
        let (floats, words) = unsafe { (std::slice::from_raw_parts(out as *const f32, 64), std::slice::from_raw_parts(uav as *const u32, 16)) };
        for k in 0..16 {
            let want = [k as f32 / 255.0, 2.0 * k as f32 / 255.0, 3.0 * k as f32 / 255.0, 1.0];
            for (j, w) in want.iter().enumerate() {
                assert!((floats[k * 4 + j] - w).abs() < 1e-3, "texel {k} channel {j}: {} for {w}", floats[k * 4 + j]);
            }
            assert_eq!(words[k], 3 * k as u32 + 1, "element {k} written in its format");
        }
        for at in [data, uav, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, uav, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// A view over a range only its first page is wrapped for is cut at the
    /// end of that page, and the slot waits on the page that is missing: the
    /// wrap that covers it wakes the slot, so the rest is mirrored. Before
    /// cd4a2e5d14 the buffer and raw paths kept the cut forever, so every read
    /// past it returned zero (the pre-skin pool's 299 positions).
    fn partly_wrapped_view_waits(name: &str, make: fn(u64, &mut SlotMeta) -> Entry) {
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = make(at, &mut meta);
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        assert_ne!(e.gpu, 0, "the wrapped page is read now");
        assert_eq!(e.metadata, 1 << 16, "cut at the end of the wrapped page");
        assert_eq!(meta.missed_va, at + (1 << 16), "the slot waits on the page that is missing");
    }

    #[test]
    fn a_buffer_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_buffer_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| {
            buffer(at, 2 << 16, meta)
        });
    }

    #[test]
    fn a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest() {
        partly_wrapped_view_waits("a_raw_buffer_view_that_is_only_partly_wrapped_waits_for_the_rest", |at, meta| {
            buffer_view(at, 2 << 16, None, false, meta)
        });
    }

    /// A view over three pages with the first two wrapped (as two wraps) is cut
    /// by the third: its slot waits on that page, not on the second, which it
    /// has, and which no wrap will arrive on again.
    #[test]
    fn a_view_cut_by_a_gap_further_on_waits_on_the_gap() {
        let name = "a_view_cut_by_a_gap_further_on_waits_on_the_gap";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        crate::metal::memory::wrap(at as usize + (1 << 16), 1 << 16);
        assert_eq!(crate::metal::memory::first_gap(at, 3 << 16), Some(at + (2 << 16)));
        assert_eq!(crate::metal::memory::first_gap(at, 2 << 16), None, "two pages are all wrapped");
        let mut meta = SlotMeta::default();
        let e = buffer(at, 3 << 16, &mut meta);
        assert_ne!(e.gpu, 0, "the wrapped pages are read now");
        assert_eq!(meta.missed_va, at + (2 << 16), "the slot waits on the page no wrap holds");
        note_missed_slot(meta.missed_va >> 16, Arc::as_ptr(&h) as usize, 2);
        h.keys[2].store(9, Ordering::Release);
        crate::metal::memory::wrap(at as usize + (2 << 16), 1 << 16);
        assert_eq!(h.keys[2].load(Ordering::Acquire), FORGOTTEN_KEY, "the gap was wrapped: the slot is made again");
        for page in [2, 1, 0] {
            crate::metal::memory::unwrap(at as usize + (page << 16), 0);
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A slot whose view missed every wrap waits on that 64 KiB page, and the
    /// wrap that covers the page wakes it to be made again.
    #[test]
    fn a_slot_that_missed_its_page_is_woken_when_a_wrap_covers_it() {
        let name = "a_slot_that_missed_its_page_is_woken_when_a_wrap_covers_it";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let mut meta = SlotMeta::default();
        let e = buffer(at, 4096, &mut meta);
        assert_eq!(e.gpu, 0, "no wrap holds the page yet");
        assert_eq!(meta.missed_va, at, "the slot names the page it waits on");
        note_missed_slot(meta.missed_va >> 16, Arc::as_ptr(&h) as usize, 3);
        h.keys[3].store(77, Ordering::Release);
        crate::metal::memory::wrap(at as usize, 1 << 16);
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "woken, to be made again");
        assert!(h.forgotten.lock().unwrap_or_else(|e| e.into_inner()).contains(&3));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_failed_make_retries_the_same_descriptor_when_its_texture_arrives() {
        let Some(heap) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_failed_make_retries_the_same_descriptor_when_its_texture_arrives: no Metal bridge");
            return;
        };
        // SAFETY: a fresh page for the title heap record.
        let address = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(address, 0);
        let texture = crate::resource::test_texture_mips(64, 64, 71, 0, 4);
        let (memory, _) = crate::resource::texture_memory(texture).unwrap();
        super::super::record(address, super::super::View::Shader(texture as usize, None));
        // SAFETY: record wrote the first three words of the page.
        let [_, index, generation] = unsafe { (address as *const [u32; 3]).read() };
        let key = u64::from(generation) << 32 | u64::from(index);
        heap.set_key(0, key);
        heap.note_stand(0, Some(StandIn::MakeFailed));

        let slots = [(0, address)];
        heap.sync_changed(&slots, true);
        assert!(heap.tex_at(0).is_none(), "an ordinary sync skips the unchanged record");
        assert!(heap.forget_failed_make(0));
        heap.sync_changed(&slots, true);
        assert_eq!(heap.tex_at(0).map(|texture| texture.memory), Some(memory as usize));
        assert!(!heap.forget_failed_make(0), "a successful make keeps its key");
        assert_eq!(heap.keys[0].load(Ordering::Acquire), key);

        drop(heap);
        crate::metal::texture::forget_at(memory as u64);
        // SAFETY: the heap is dropped and the record is no longer used.
        unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_placed_buffer_view_is_the_range_of_its_memory() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_placed_buffer_view_is_the_range_of_its_memory: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // A buffer of 64 KiB; a raw SRV of 0x20 elements from element 0x10.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 16;
        let mut desc = [0u32; 16];
        desc[0] = 39;
        desc[1] = 1;
        desc[4] = 0x10;
        desc[6] = 0x20;
        desc[8] = 1;
        desc[10] = at as u32;
        desc[11] = (at >> 32) as u32;
        let e = entry(&View::Placed(false, resource, desc), false, &mut SlotMeta::default(), true);
        let base = crate::metal::memory::translate(at, 1).expect("wrapped").gpu;
        assert_eq!((e.gpu, e.metadata), (base + 0x40, 0x80));
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(mix_dxc_metal)]
    const BOUNDS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-bounds.dxil"));

    /// D3D12 reads 0 past a view's end and drops writes there, and titles
    /// count on it; through Metal, where the entry's length is all that
    /// bounds a raw view, such accesses must not fault the GPU either:
    /// bounds-test.hlsl, reading and writing 16 MiB past 256-byte views.
    #[cfg(mix_dxc_metal)]
    #[test]
    fn accesses_past_a_views_end_read_zero_and_do_not_fault() {
        use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "accesses_past_a_views_end_read_zero_and_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(BOUNDS, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MIX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            // As title buffers (see the typed test).
            pages::name_buffer(at, 1 << 16);
        }
        // SAFETY: inside `data`.
        unsafe { std::slice::from_raw_parts_mut(data as *mut u32, 1 << 14) }.fill(0x1234_5678);
        // An R32_UINT typed SRV of 64 elements.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[6]) = (42, 1, 64);
        let entries = [
            Entry::default(),
            buffer(data, 256, &mut SlotMeta::default()),
            buffer_view(data, 256, Some(&typed), false, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[2].view != 0, "a texture buffer: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let past = 16u32 << 20;
        let arguments: Vec<u8> = [1u32, 2, 3, past].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        let errors = m.errors();
        // SAFETY: the output's first words; the GPU is done.
        let got = unsafe { std::slice::from_raw_parts(out as *const u32, 32) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert_eq!(errors, 0, "an access past a view's end faulted the GPU");
        assert!(got.iter().all(|&w| w == 0), "reads past the end give 0: {got:x?}");
    }

    #[test]
    fn null_views_name_a_texture_of_their_type_and_kind() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED null_views_name_a_texture_of_their_type_and_kind: no Metal bridge");
            return;
        }
        // A null 2D R32_UINT SRV, a 3D RGBA16F one, a cube, a 2D array UAV.
        let srv = |dxgi: u32, dimension: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (dxgi, dimension);
            d
        };
        let views = [srv(42, 4), srv(10, 8), srv(28, 9), srv(28, 5)];
        assert_eq!(null_view(Some(&srv(42, 2)), false).view, null_view(Some(&srv(42, 4)), false).view, "a null 1D view is a 2D one");
        let ids: Vec<u64> = views.iter().map(|d| null_view(Some(d), false).view).collect();
        assert!(ids.iter().all(|&id| id != 0), "every null view names a texture: {ids:x?}");
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), ids.len(), "one per type and kind");
        assert_eq!(null_view(Some(&srv(42, 4)), true).view, ids[0], "made once");
        // A null typed buffer view: no range, a texture buffer.
        let b = null_view(Some(&srv(42, 1)), false);
        assert_eq!((b.gpu, b.metadata), (0, 0));
        assert_ne!(b.view, 0);
    }

    #[cfg(mix_dxc_metal)]
    const OOB_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-oob-write.dxil"));

    /// D3D12 drops writes past a view's end; through Metal they must not
    /// fault or hang the GPU either: oob-write-test.hlsl stores 64K
    /// elements past a typed buffer view of 64 and a null 3D texture.
    #[cfg(mix_dxc_metal)]
    #[test]
    fn writes_past_a_views_end_do_not_fault() {
        use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "writes_past_a_views_end_do_not_fault";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(OOB_WRITE, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MIX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (data, out, heap) = (alloc(), alloc(), alloc());
        for at in [data, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // An R32_UINT typed UAV of 64 elements; a null 3D UAV.
        let mut typed = [0u32; 10];
        (typed[0], typed[1], typed[4]) = (42, 1, 64);
        let mut volume = [0u32; 10];
        (volume[0], volume[1]) = (2, 8);
        let entries = [
            Entry::default(),
            buffer_view(data, 256, Some(&typed), true, &mut SlotMeta::default()),
            null_view(Some(&volume), true),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 1 << 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [data, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [data, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "writes past a view's end faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    #[cfg(mix_dxc_metal)]
    const KIND: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-kind.dxil"));

    /// The title's shaders read integer-format typed views as floats (a
    /// typed multiply over R16G16B16A16_UINT views hung the GPU in the
    /// world): kind-test.hlsl must run to its end through Metal.
    #[cfg(mix_dxc_metal)]
    #[test]
    fn typed_views_read_in_another_kind_do_not_hang() {
        use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
        let name = "typed_views_read_in_another_kind_do_not_hang";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(KIND, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MIX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        // SAFETY: fresh allocations of ours.
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let (a, b, out, heap) = (alloc(), alloc(), alloc(), alloc());
        for at in [a, b, out] {
            crate::metal::memory::wrap(at as usize, 1 << 16);
            pages::name_buffer(at, 1 << 16);
        }
        // R16G16B16A16_UINT UAVs of 64 elements.
        let mut d = [0u32; 10];
        (d[0], d[1], d[4]) = (12, 1, 64);
        let entries = [
            Entry::default(),
            buffer_view(a, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer_view(b, 512, Some(&d), true, &mut SlotMeta::default()),
            buffer(out, 256, &mut SlotMeta::default()),
        ];
        assert!(entries[1].view != 0 && entries[2].view != 0, "views made: {entries:?}");
        // SAFETY: the heap's first four entries.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), heap as *mut Entry, 4) };
        let heap_wrap = m.wrap(heap as *const u8, 1 << 16).expect("wrap the heap");
        let arguments: Vec<u8> = [1u32, 2, 3, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap_wrap.handle, 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        let finished = m.wait(serial, std::time::Duration::from_secs(10)) >= serial;
        let errors = m.errors();
        // SAFETY: the output's first words, once the GPU is done.
        let done = unsafe { std::slice::from_raw_parts(out as *const u32, 16) }.to_vec();
        for at in [a, b, out] {
            pages::buffer_released(at, 1 << 16);
            crate::metal::memory::unwrap(at as usize, 0);
        }
        m.release(heap_wrap.handle);
        m.release(pipeline.handle);
        for at in [a, b, out, heap] {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
        assert!(finished, "the GPU did not finish");
        assert_eq!(errors, 0, "a typed view read in another kind faulted the GPU");
        assert!(done.iter().all(|&w| w == 1), "the shader ran to its end: {done:?}");
    }

    /// A wrap a live view heap's slot writes through (`View::Unordered`) is
    /// never unnamed by a sweep: a shader's computed writes there would land in
    /// the null view and be lost (`crate::metal::memory::evict_idle`).
    #[test]
    fn a_wrap_a_uav_slot_writes_is_never_unnamed() {
        let name = "a_wrap_a_uav_slot_writes_is_never_unnamed";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let Some(m) = crate::metal::metal() else { return };
        let _held = crate::metal::memory::counting_tests();
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::pages::name_buffer(at, 1 << 16);
        crate::metal::memory::wrap(at as usize, 1 << 16);
        // An R32_UINT unordered view of 16 elements from element 4.
        let mut desc = [0u32; 10];
        (desc[0], desc[1], desc[2], desc[4]) = (42, 1, 4, 16);
        let mut meta = SlotMeta::default();
        let e = buffer_view(at, 1 << 16, Some(&desc), true, &mut meta);
        assert_ne!(e.gpu, 0, "a UAV buffer view names the wrap");
        assert!(meta.uav && meta.wrap_id != 0, "and is remembered as one");
        // SAFETY: inside the entries.
        unsafe { h.entries.add(1).write(e) };
        h.slot_wraps[1].store(meta.wrap_id | UAV_BIT, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 1 >> WRAP_CHUNK_SHIFT);
        assert!(wrap_uav_viewed(meta.wrap_id), "the heap's slot writes through it");
        // Idle for a hundred frames: it is not unnamed. Every other backing is
        // pinned, so nothing but this wrap is looked at.
        let ours = crate::metal::memory::translate(at, 4).expect("wrapped").handle;
        let pinned: std::collections::HashSet<u64> = crate::metal_residency::candidates(&|_| false)
            .into_iter()
            .map(|c| c.handle)
            .filter(|&h| h != ours)
            .collect();
        crate::metal::memory::evict_idle(1_000, m, 100, &pinned);
        assert!(crate::metal::pages::named_at(at + 0x100), "a page a UAV slot writes is never unnamed");
        // The same wrap with the write view gone, and its buffer no longer
        // registered (a registered buffer's pages are never the sweep's), is
        // the sweep's to take.
        h.slot_wraps[1].store(meta.wrap_id, Ordering::Relaxed);
        assert!(!wrap_uav_viewed(meta.wrap_id));
        crate::metal::pages::buffer_released(at, 1 << 16);
        // The view named the page (`pages::name_holding` makes it a window), and
        // a page a live window still names keeps the wrap named whatever idle it
        // is. A frame ages such a window out before its sweep (`pages::age`,
        // which the frame loop calls; the first call spends the "named since the
        // last look" bit and the second expires it), so this is what two frames
        // do to the one this test's own view made.
        crate::metal::pages::age(1_000, 100);
        crate::metal::pages::age(1_000, 100);
        crate::metal::memory::evict_idle(1_000, m, 100, &pinned);
        assert!(!crate::metal::pages::named_at(at + 0x100), "an unordered view was all that kept it");
        crate::metal::pages::buffer_released(at, 1 << 16);
        crate::metal::memory::unwrap(at as usize, 0);
        drop(h);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn slots_made_from_a_wrap_are_null_once_it_goes() {
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED slots_made_from_a_wrap_are_null_once_it_goes: no Metal bridge");
            return;
        };
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let mut meta = SlotMeta::default();
        let e = buffer(at + 256, 4096, &mut meta);
        assert_ne!(e.gpu, 0, "a buffer entry");
        assert_ne!(meta.wrap_id, 0, "the wrap it came from");
        // SAFETY: inside the entries.
        unsafe { h.entries.add(3).write(e) };
        h.keys[3].store(77, Ordering::Release);
        h.slot_nulls[3].store(5, Ordering::Relaxed);
        h.slot_wraps[3].store(meta.wrap_id, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 3 >> WRAP_CHUNK_SHIFT);
        assert!(wraps_in_use().contains(&meta.wrap_id), "the residency snapshot keeps a live descriptor backing");
        h.slot_wraps[3].store(0, Ordering::Relaxed);
        assert!(!wraps_in_use().contains(&meta.wrap_id), "an old reverse-index entry alone keeps no backing resident");
        h.slot_wraps[3].store(meta.wrap_id, Ordering::Relaxed);
        let before = forgotten();
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(3).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 5, 0), "the slot is null, with its stand-in");
        assert_eq!(h.keys[3].load(Ordering::Acquire), FORGOTTEN_KEY, "marked forgotten and made again when next named");
        assert!(forgotten() > before);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A freed copy's resource id is in no slot, and the first draw that
    /// samples an emptied slot is told to make the slot again (with a new
    /// copy) rather than reading the id of the copy that was freed
    /// (`MIX_METAL_TEXTURE_CULL`).
    #[test]
    fn a_stripped_copy_leaves_no_slot_naming_it_and_is_made_again() {
        let name = "a_stripped_copy_leaves_no_slot_naming_it_and_is_made_again";
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let res = crate::resource::test_texture(16, 16, 87, 0);
        let t = crate::metal::texture::texture(res).expect("a sampled copy");
        let index = 3u32;
        // A slot naming it, as `write_view_made` leaves one.
        // SAFETY: inside the entries.
        unsafe { h.entries.add(index as usize).write(Entry { gpu: 0, view: t.resource_id, metadata: 0 }) };
        let sid = (index as usize >> 8) & (SLOT_LOCKS - 1);
        h.slot_locks[sid].lock().unwrap_or_else(|e| e.into_inner()).insert(index, t.clone());
        h.tex_bits[index as usize >> 6].fetch_or(1u64 << (index & 63), Ordering::Release);
        h.keys[index as usize].store(0x1234, Ordering::Release);
        crate::metal::texture::add_slot(&t);
        assert!(h.tex_at(index).is_some(), "the slot names it to begin with");
        let stripped = h.strip_texture(&t);
        assert_eq!(stripped, 1, "one slot named the copy");
        assert!(h.tex_at(index).is_none(), "no slot names the freed copy any more");
        // SAFETY: inside the entries.
        let after = unsafe { h.entries.add(index as usize).read() };
        assert_ne!(after.view, t.resource_id, "freed copy's resource id must be overwritten in the heap entry");
        assert_ne!(after.view, 0, "stripped slot must hold a live 1x1 stand-in, not resource id 0");
        assert_eq!(
            h.keys[index as usize].load(Ordering::Acquire),
            FORGOTTEN_KEY,
            "the next draw makes the slot, and a copy, again"
        );
        // SAFETY: a fresh page to hold a view record.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        // SAFETY: inside our page.
        unsafe { (at as *mut [u32; 3]).write_unaligned([VIEW_TAG, 1, 1]) };
        assert!(h.needs_mirror(index, at), "so the draw that samples it resolves it again");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A slot whose copy was deferred holds a stand-in until something
    /// makes it: a draw reaching it past its table's first slot (a texture
    /// array it indexes) or a heap-direct draw (`HostShader::heap`) makes it,
    /// where the draw's own slot alone left the rest flat
    /// (`MIX_METAL_TEXTURE_CULL`).
    #[test]
    fn deferred_slots_a_draw_reaches_by_index_are_made() {
        let name = "deferred_slots_a_draw_reaches_by_index_are_made";
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let step = 64u64;
        // SAFETY: a fresh page to hold the heap's records.
        let start = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let a = crate::resource::test_texture(16, 16, 87, 0);
        let b = crate::resource::test_texture(32, 32, 87, 0);
        super::super::record(start + 2 * step, super::super::View::Shader(a as usize, None));
        super::super::record(start + 5 * step, super::super::View::Shader(b as usize, None));
        // The frame's scan makes no copy.
        h.sync_ranges(&[(0, 8)], start, step);
        assert!(h.deferred_at(2) && h.deferred_at(5), "both slots wait for a draw");
        assert!(h.tex_at(2).is_none() && h.tex_at(5).is_none(), "and name no copy");
        // A draw reads slot 3 and indexes on into its array: slot 5 is made.
        h.make_deferred(3 + 1, 8, start, step);
        assert!(h.tex_at(5).is_some() && !h.deferred_at(5), "the slot the draw reaches has its copy");
        assert!(h.deferred_at(2), "a slot before it is left to its own draws");
        // A heap-direct draw may read any slot: slot 2 is made too.
        h.make_all_deferred(crate::frame::current(), start, step);
        assert!(h.tex_at(2).is_some() && !h.deferred_at(2), "every slot has its copy");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }

    /// A heap-direct draw over a heap far larger than the cache makes copies
    /// only into the cap's spare room, and a copy a draw needs at the cap is
    /// refused (its slot keeps the stand-in) rather than going over it: run
    /// jd-13 made and pinned the whole heap, 6.3 GB on an 18 GB Mac
    /// (`MIX_METAL_TEXTURE_CACHE_MB`).
    #[test]
    fn a_large_heap_scan_mirrors_every_chunk_edge() {
        let name = "a_large_heap_scan_mirrors_every_chunk_edge";
        // Past two 4096-slot chunks, so `scan` takes its parallel walk and
        // the last chunk is a short one.
        const SLOTS: u32 = 2 * 4096 + 3;
        let Some(h) = MetalHeap::new(false, SLOTS) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        crate::metal::texture::reset_for_test();
        let step = 64u64;
        let bytes = (u64::from(SLOTS) * step) as usize;
        // SAFETY: a fresh, zeroed region to hold the heap's records.
        let start = unsafe {
            VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        let views = [0, 4095, 4096, 8191, 8192, SLOTS - 1];
        for &i in &views {
            let t = crate::resource::test_texture(16, 16, 87, 0);
            let view = super::super::View::Shader(t as usize, None);
            super::super::record(start + u64::from(i) * step, view);
        }
        h.scan(start, step);
        let mirrored: Vec<u32> =
            (0..SLOTS).filter(|&i| h.deferred_at(i) || h.tex_at(i).is_some()).collect();
        crate::metal::texture::reset_for_test();
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
        assert_eq!(mirrored, views, "each recorded slot is mirrored, at every chunk edge");
    }

    #[test]
    fn a_heap_direct_draw_over_a_large_heap_holds_the_copy_cap() {
        use crate::metal::texture::{TEST_CAP, copy_bytes, refused_copies};
        let name = "a_heap_direct_draw_over_a_large_heap_holds_the_copy_cap";
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        const SLOTS: u32 = 512;
        let Some(h) = MetalHeap::new(false, SLOTS) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        crate::metal::texture::reset_for_test();
        let step = 64u64;
        // SAFETY: a fresh region to hold the heap's records.
        let start = unsafe {
            VirtualAlloc(std::ptr::null(), (u64::from(SLOTS) * step) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        // 512 textures of 64 KiB each: 32 MiB if every copy were made.
        for i in 0..SLOTS {
            let t = crate::resource::test_texture(128, 128, 87, 0);
            super::super::record(start + u64::from(i) * step, super::super::View::Shader(t as usize, None));
        }
        h.sync_ranges(&[(0, SLOTS)], start, step);
        assert!((0..SLOTS).all(|i| h.deferred_at(i)), "no copy is made before a draw");
        // A cap with 4 MiB of spare room for speculative copies.
        let spare = 4u64 << 20;
        let cap = (copy_bytes() + spare) * 4 / 3;
        TEST_CAP.store(cap, Ordering::Release);
        h.make_all_deferred(crate::frame::current(), start, step);
        let made: Vec<u32> = (0..SLOTS).filter(|&i| h.tex_at(i).is_some()).collect();
        let made_bytes: u64 = made.iter().filter_map(|&i| h.tex_at(i)).map(|t| t.est_bytes()).sum();
        let held = copy_bytes();
        let left = (0..SLOTS).filter(|&i| h.deferred_at(i)).count();
        assert!(!made.is_empty(), "spare room is filled");
        assert!(held <= cap, "copies held {held} stay under the cap {cap}");
        assert!(made_bytes <= spare + (1 << 20), "the heap made {made_bytes} bytes, over its {spare} of room");
        // These textures have one level, so no smaller mip can stand in for a
        // copy past the room: those slots keep their stand-in.
        assert!(left > 0, "slots past the room keep their stand-in");
        // At the cap, a slot a draw reads is refused, not made over it.
        TEST_CAP.store(copy_bytes().max(1), Ordering::Release);
        crate::metal::texture::clear_refusal_hold();
        let slot = (0..SLOTS).find(|&i| h.deferred_at(i)).unwrap();
        let before = refused_copies().0;
        h.sync_indices(&mut [(slot, start + u64::from(slot) * step)], true);
        let after_bytes = copy_bytes();
        let refused = refused_copies().0 > before;
        let still = h.deferred_at(slot) && h.tex_at(slot).is_none();
        TEST_CAP.store(0, Ordering::Release);
        crate::metal::texture::reset_for_test();
        assert!(refused && still, "a copy over the cap is refused and the slot keeps its stand-in");
        assert!(after_bytes <= cap, "the refusal took no bytes");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }

    /// Run jd-22: oversized 1-mip textures at low heap indices were refused past
    /// `full_mib` (3/4 cap) and set `RETRY_AT`, aborting `make_all_deferred`
    /// while `limit_mib` (7/8 cap) still had room and starving all higher heap
    /// slots forever. Oversized 1-mip refusals must NOT stall the scan: later
    /// slots that fit the low-detail room must still be created, and repeated
    /// scans must not keep recounting the same refused slots. Wine, Metal.
    #[test]
    fn oversized_single_mip_refusals_do_not_starve_later_deferred_slots() {
        use crate::metal::texture::{TEST_CAP, copy_bytes, refused_copies, reset_for_test, speculative_room, waiting_after_refusal};
        let name = "oversized_single_mip_refusals_do_not_starve_later_deferred_slots";
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        const OVERSIZED: u32 = 40;
        const SMALL: u32 = 8;
        const SLOTS: u32 = OVERSIZED + SMALL;
        let Some(h) = MetalHeap::new(false, SLOTS) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        reset_for_test();
        let step = 64u64;
        // SAFETY: a fresh region to hold the heap's records.
        let start = unsafe {
            VirtualAlloc(std::ptr::null(), (u64::from(SLOTS) * step) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        // Fill the cache with one 4 MiB filler so a cap of 5.33 MiB puts us
        // past full_mib (3/4 cap = 4 MiB) with ~680 KiB left under limit_mib
        // (7/8 cap = 4.67 MiB).
        let filler_res = crate::resource::test_texture(1024, 1024, 87, 0);
        let filler = crate::metal::texture::speculative(|| crate::metal::texture::texture(filler_res)).expect("filler");
        let cap = (copy_bytes() + 4096) * 4 / 3;
        TEST_CAP.store(cap, Ordering::Release);

        // Slots 0..40 (> 1 batch of 32): 1-mip 1024x1024 (4 MiB > 512 KiB).
        for i in 0..OVERSIZED {
            let t = crate::resource::test_texture(1024, 1024, 87, 0);
            super::super::record(start + u64::from(i) * step, super::super::View::Shader(t as usize, None));
        }
        // Slots 40..48: small 64x64 (16 KiB <= 512 KiB) that fit low-detail room.
        for i in OVERSIZED..SLOTS {
            let t = crate::resource::test_texture(64, 64, 87, 0);
            super::super::record(start + u64::from(i) * step, super::super::View::Shader(t as usize, None));
        }
        h.sync_ranges(&[(0, SLOTS)], start, step);
        assert!((0..SLOTS).all(|i| h.deferred_at(i)), "all slots start deferred");

        let frame = crate::frame::current().wrapping_add(10);
        h.make_all_deferred(frame, start, step);
        assert!(!waiting_after_refusal(), "oversized 1-mip refusals must not engage global RETRY_AT while low-detail room remains");
        assert!(speculative_room(), "speculative low-detail room must remain open");
        for i in OVERSIZED..SLOTS {
            assert!(h.tex_at(i).is_some() && !h.deferred_at(i), "later slot {i} must not be starved by earlier oversized 1-mip refusals");
        }
        let refused_after_first = refused_copies().0;
        // Re-running on the next frame must cool-off the same oversized slots
        // instead of counting another 40 refusals.
        h.make_all_deferred(frame + 1, start, step);
        assert_eq!(refused_copies().0, refused_after_first, "cooled oversized slots must not be recounted every frame");

        TEST_CAP.store(0, Ordering::Release);
        drop(filler);
        reset_for_test();
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }

    /// A low-detail copy (`first_mip > 0`) must clamp SRV mip ranges in title
    /// mip space (not copy mip space) so views of all mips keep every level the
    /// copy holds and `ResourceMinLODClamp` is shifted by `max(level, first_mip)`
    /// rather than double-clamping into coarse mips. Wine, Metal.
    #[test]
    fn low_detail_view_maps_title_mips_and_min_lod_clamp() {
        use crate::metal::texture::{TEST_CAP, copy_bytes, reset_for_test};
        let name = "low_detail_view_maps_title_mips_and_min_lod_clamp";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        reset_for_test();
        // 512x512 RGBA8 with full mip chain (10 title mips). Cap to 64 KiB so
        // a low-detail copy (`first_mip > 0`) is created.
        let res = crate::resource::test_texture_mips(512, 512, 87, 0, 0);
        let cap = copy_bytes() + (64 << 10);
        TEST_CAP.store(cap, Ordering::Release);
        let t = crate::metal::texture::texture(res).expect("low-detail copy");
        let first_mip = t.first_mip();
        let total_mips = t.title_mips();
        assert!(first_mip >= 2, "expected low-detail copy with first_mip >= 2, got {first_mip}");
        assert_eq!(total_mips, 10, "512x512 full chain has 10 title mips");

        // SRV viewing the full chain (MostDetailedMip=0, MipLevels=u32::MAX)
        // with ResourceMinLODClamp = first_mip + 1.5.
        let mut srv = [0u32; 10];
        srv[0] = 87; // DXGI_FORMAT_B8G8R8A8_UNORM
        srv[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        srv[2] = 0x1688; // default component mapping
        srv[4] = 0; // MostDetailedMip
        srv[5] = u32::MAX; // MipLevels (all)
        srv[6] = 0; // PlaneSlice
        srv[7] = ((first_mip as f32) + 1.5).to_bits(); // ResourceMinLODClamp
        let mut meta = SlotMeta::default();
        let e = texture_entry(res, Some(&srv), false, &mut meta, true).expect("full-chain SRV on low-detail copy");
        assert_eq!(e.view, t.resource_id, "full-chain SRV must reuse the low-detail texture directly without truncating its mips");
        assert_eq!(f32::from_bits(e.metadata as u32), 1.5, "ResourceMinLODClamp must be shifted relative to first_mip");

        // SRV with ResourceMinLODClamp finer than first_mip clamps to 0.0.
        srv[7] = ((first_mip - 1) as f32).to_bits();
        let mut meta2 = SlotMeta::default();
        let e2 = texture_entry(res, Some(&srv), false, &mut meta2, true).expect("fine-clamp SRV");
        assert_eq!(e2.metadata, 0, "ResourceMinLODClamp finer than first_mip must clamp to copy mip 0");

        // SRV viewing the coarsest title mip (level = total_mips - 1 >= t.mips)
        // must map to the coarsest copy mip rather than being clamped early.
        srv[4] = total_mips - 1;
        srv[5] = 1;
        srv[7] = ((total_mips - 1) as f32).to_bits();
        let mut meta3 = SlotMeta::default();
        let e3 = texture_entry(res, Some(&srv), false, &mut meta3, true).expect("coarsest-mip SRV");
        assert_ne!(e3.view, 0, "coarsest title mip view must succeed");
        assert_eq!(e3.metadata, 0, "min LOD clamp at the view's own base mip must be 0");

        TEST_CAP.store(0, Ordering::Release);
        drop(t);
        reset_for_test();
    }

    #[test]
    fn slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes() {
        // Simulates `Heap::metal()` calling `scan()` on a freshly created twin
        // before moving it into a `OnceLock`.
        if crate::metal::metal().is_none() {
            println!("SKIPPED slots_noted_before_moving_a_twin_are_still_forgotten_when_its_wrap_goes: no Metal bridge");
            return;
        }
        let cell: std::sync::OnceLock<Arc<MetalHeap>> = std::sync::OnceLock::new();
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let placed = cell.get_or_init(|| {
            let Some(h) = MetalHeap::new(false, 8) else {
                panic!("Metal bridge required");
            };
            let mut meta = SlotMeta::default();
            let e = buffer(at + 128, 1024, &mut meta);
            assert_ne!(e.gpu, 0);
            assert_ne!(meta.wrap_id, 0);
            // SAFETY: inside the entries.
            unsafe { h.entries.add(2).write(e) };
            h.keys[2].store(99, Ordering::Release);
            h.slot_nulls[2].store(7, Ordering::Relaxed);
            h.slot_wraps[2].store(meta.wrap_id, Ordering::Relaxed);
            h.note_use_chunk(meta.wrap_id, 2 >> WRAP_CHUNK_SHIFT);
            h
        });
        // SAFETY: inside the entries.
        let before = unsafe { placed.entries.add(2).read() };
        assert_ne!(before.gpu, 0, "live entry found before unwrap");
        crate::metal::memory::unwrap(at as usize, 0);
        // SAFETY: inside the entries.
        let after = unsafe { placed.entries.add(2).read() };
        assert_eq!((after.gpu, after.view, after.metadata), (0, 7, 0), "slot forgotten after moving twin");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_slot_whose_wrap_goes_keeps_no_view_stride() {
        if crate::metal::metal().is_none() {
            println!("SKIPPED a_slot_whose_wrap_goes_keeps_no_view_stride: no Metal bridge");
            return;
        }
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        crate::metal::memory::wrap(at as usize, 1 << 16);
        let Some(h) = MetalHeap::new(false, 8) else {
            panic!("Metal bridge required");
        };
        let mut meta = SlotMeta::default();
        let e = buffer(at + 128, 1024, &mut meta);
        assert_ne!(meta.wrap_id, 0);
        // SAFETY: inside the entries.
        unsafe { h.entries.add(2).write(e) };
        h.keys[2].store(99, Ordering::Release);
        h.slot_wraps[2].store(meta.wrap_id, Ordering::Relaxed);
        h.note_use_chunk(meta.wrap_id, 2 >> WRAP_CHUNK_SHIFT);
        let strides = h.strides.as_ref().expect("the view-stride table");
        // SAFETY: inside the table, a dword per slot.
        let set_stride = |i: usize, word: u32| unsafe { strides.at.cast::<u32>().add(i).write(word) };
        // SAFETY: inside the table, a dword per slot.
        let stride = |i: usize| unsafe { strides.at.cast::<u32>().add(i).read() };
        // A raw buffer view's word, as a sync writes it.
        set_stride(2, 4);
        assert_eq!(stride(2), 4);
        crate::metal::memory::unwrap(at as usize, 0);
        assert_eq!(h.keys[2].load(Ordering::Acquire), FORGOTTEN_KEY, "the slot is made again when next named");
        assert_eq!(stride(2), 0, "the stride went with the view");
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn unwritten_slots_name_a_null_texture_or_sampler_not_id_0() {
        let Some(views) = MetalHeap::new(false, 16) else {
            println!("SKIPPED unwritten_slots_name_a_null_texture_or_sampler_not_id_0: no Metal bridge");
            return;
        };
        let samplers = MetalHeap::new(true, 16).expect("a sampler heap twin");
        // A title slot never written, and an index past the title's slots.
        for i in [3usize, 100_000] {
            // SAFETY: inside the entries.
            let (v, s) = unsafe { (views.entries.add(i).read(), samplers.entries.add(i.min(1000)).read()) };
            assert_ne!(v.view, 0, "view slot {i}: a null texture");
            assert_ne!(s.gpu, 0, "sampler slot {i}: a sampler");
        }
    }

    #[test]
    fn a_view_heap_twin_covers_every_index_shaders_may_take() {
        use mix_shader::emit::{HEAP_SAMPLERS, HEAP_VIEWS, NULL_BUFFER_VIEW};
        let Some(h) = MetalHeap::new(false, 8) else {
            println!("SKIPPED a_view_heap_twin_covers_every_index_shaders_may_take: no Metal bridge");
            return;
        };
        assert!(h.bytes >= HEAP_VIEWS as usize * size_of::<Entry>(), "{} bytes", h.bytes);
        let strides = h.strides.as_ref().expect("the view-stride table");
        // SAFETY: inside the table, a dword per entry.
        let stride = |i: usize| unsafe { strides.at.cast::<u32>().add(i).read() };
        assert_eq!(stride(0), 0, "an empty title slot");
        assert_eq!(stride(8), 4, "the first pair: a raw view");
        assert_eq!(stride(NULL_BUFFER_VIEW as usize), 0);
        for i in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW] {
            // SAFETY: inside the entries.
            let e = unsafe { h.entries.add(i as usize).read() };
            assert_eq!((e.gpu, e.metadata), (0, 0), "the null raw views");
            assert_ne!(e.view, 0, "a stand-in texture buffer for typed accesses");
        }
        let samplers = MetalHeap::new(true, 4).expect("a sampler heap twin");
        assert!(samplers.bytes >= HEAP_SAMPLERS as usize * size_of::<Entry>());
    }

    #[test]
    fn buffer_views_take_their_ranges_from_their_descriptions() {
        // A raw SRV: R32_TYPELESS, buffer, mapping, pad, first 16, 64 elements, stride 0, flags RAW.
        let raw = [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0];
        assert_eq!(buffer_range(&raw, false, 4096), (64, 256));
        // A structured UAV: unknown format, buffer, first 2, 10 elements of 48 bytes.
        let structured = [0, 1, 2, 0, 10, 48, 0, 0, 0, 0];
        assert_eq!(buffer_range(&structured, true, 4096), (96, 480));
        // A typed SRV of RGBA32F: 16 bytes an element; clipped to the buffer.
        let typed = [2, 1, 0x1688, 0, 4, 0, 1000, 0, 0, 0];
        assert_eq!(buffer_range(&typed, false, 1024), (64, 960));
    }

    #[test]
    fn d3d12_samplers_become_metal_samplers() {
        // Linear everything, wrap, LOD 0..13.
        let s = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 13.0f32.to_bits()]);
        assert_eq!((s.min, s.mag, s.mip, s.u), (1, 1, 2, 2));
        // Point, clamp; comparison less-equal; opaque white border.
        let c = sampler_args(&[0x80, 3, 4, 3, 0, 1, 4, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0]);
        assert_eq!((c.min, c.mag, c.mip, c.u, c.v, c.compare, c.border), (0, 0, 1, 0, 5, 3, 2));
        // Anisotropic.
        let a = sampler_args(&[0x55, 1, 1, 1, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((a.min, a.mag, a.anisotropy), (1, 1, 8));
        // Negative MinLOD and inverted MaxLOD clamp to Metal's valid range.
        let clamped = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, (-10.0f32).to_bits(), (-5.0f32).to_bits()]);
        assert_eq!(f32::from_bits(clamped.lod_min as u32), 0.0);
        assert_eq!(f32::from_bits(clamped.lod_max as u32), 0.0);
        let inverted = sampler_args(&[0x15, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 4.0f32.to_bits(), 2.0f32.to_bits()]);
        assert_eq!(f32::from_bits(inverted.lod_min as u32), 4.0);
        assert_eq!(f32::from_bits(inverted.lod_max as u32), 4.0);
        // The title's MipLODBias word (4) is Metal's `lodBias`: none by
        // default, a negative one kept (sharper), out-of-range clamped to
        // Metal's S4.6 range and a non-finite word dropped.
        let bias = |b: f32| f32::from_bits(sampler_args(&[0x15, 1, 1, 1, b.to_bits(), 1, 0, 0, 0, 0, 0, 0, 0]).lod_bias as u32);
        assert_eq!(bias(0.0), 0.0);
        assert_eq!(bias(-0.85), -0.85);
        assert_eq!(bias(2.5), 2.5);
        assert_eq!(bias(-40.0), MIN_LOD_BIAS);
        assert_eq!(bias(40.0), MAX_LOD_BIAS);
        assert_eq!(bias(f32::NAN), 0.0);
    }

    #[test]
    fn read_only_typed_buffer_views_succeed_on_metal() {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED read_only_typed_buffer_views_succeed_on_metal: no Metal bridge");
            return;
        };
        let b = m.new_buffer(65536).expect("shared buffer");
        for (fmt, bpp) in [(crate::metal::format::mtl::RGBA8_UNORM_SRGB, 4u64), (crate::metal::format::mtl::RGB9E5_FLOAT, 4u64)] {
            let v = m.buffer_view(b.handle, 0, 16, fmt, bpp).expect("read-only typed buffer view");
            assert_ne!(v.resource_id, 0);
            m.release(v.handle);
        }
        m.release(b.handle);
    }

    /// Speculative heap scans defer uncreated target SRVs and depth UAVs
    /// (avoiding allocating unused render targets and depth twins), and
    /// creating the target later wakes the waiting SRV slots automatically.
    /// Stripping/remaking a target overwrites its GPU entry with a safe null
    /// view and re-mirrors it onto the replacement texture. Wine, Metal.
    #[test]
    fn speculative_scan_defers_unwritten_targets_and_wakes_and_redirects_slots() {
        let name = "speculative_scan_defers_unwritten_targets_and_wakes_and_redirects_slots";
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        let Some(h) = MetalHeap::new(false, 16) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let step = 64u64;
        // SAFETY: a fresh page to hold the heap's records.
        let start = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        let rt_res = crate::resource::test_texture_flags(64, 64, 28, 0, 1); // R8G8B8A8_UNORM RT
        let depth_res = crate::resource::test_texture_flags(64, 64, 53, 0, 2 | 4); // R16_TYPELESS DSV+UAV
        let (rt_mem, rt_desc) = crate::resource::texture_memory(rt_res).expect("rt memory");
        let (d_mem, d_desc) = crate::resource::texture_memory(depth_res).expect("depth memory");

        // Slot 1: SRV of RT. Slot 2: SRV of Depth. Slot 3: UAV of Depth.
        super::super::record(start + step, super::super::View::Shader(rt_res as usize, None));
        super::super::record(start + 2 * step, super::super::View::Shader(depth_res as usize, None));
        super::super::record(start + 3 * step, super::super::View::Unordered(depth_res as usize, 0, None));

        // Initial non-creating scan defers all three without allocating targets.
        h.sync_ranges(&[(0, 8)], start, step);
        assert!(crate::metal::texture::cached(rt_mem as usize, &rt_desc).is_none(), "RT not allocated on initial scan");
        assert!(crate::metal::texture::cached(d_mem as usize, &d_desc).is_none(), "depth not allocated on initial scan");

        // Heap-direct speculative scan MUST NOT allocate unwritten target SRVs or depth UAVs/twins!
        h.make_all_deferred(crate::frame::current().wrapping_add(7), start, step);
        assert!(crate::metal::texture::cached(rt_mem as usize, &rt_desc).is_none(), "speculative scan deferred unwritten RT SRV");
        assert!(crate::metal::texture::cached(d_mem as usize, &d_desc).is_none(), "speculative scan deferred unwritten depth UAV/SRV");
        assert!(h.tex_at(1).is_none() && h.tex_at(2).is_none() && h.tex_at(3).is_none());

        // Now a render pass creates the RT: wake_target_memory queues slot 1, and
        // sync_forgotten immediately populates slot 1 with the live RT resource id!
        let rt_tex = crate::metal::texture::texture(rt_res).expect("render pass creates RT");
        h.sync_forgotten(start, step);
        let bound_rt = h.tex_at(1).expect("woken SRV slot now tracks target texture");
        assert!(Arc::ptr_eq(&bound_rt, &rt_tex));
        // SAFETY: reading slot 1 of our heap entries.
        let entry1 = unsafe { h.entries.add(1).read() };
        assert_eq!(entry1.view, rt_tex.resource_id, "slot 1 GPU entry points to live RT");

        // Creating the depth target as a DSV wakes its SRV (slot 2) WITHOUT
        // eagerly creating a depth twin for its UAV (slot 3)!
        let d_tex = crate::metal::texture::texture(depth_res).expect("DSV creates depth target");
        h.sync_forgotten(start, step);
        assert!(h.tex_at(2).is_some(), "depth SRV slot woke on DSV creation");
        assert!(h.tex_at(3).is_none(), "depth UAV slot stayed deferred so no unused depth twin was created");
        assert!(d_tex.twin_newer().is_none(), "no unused depth twin allocated");

        // Stripping the RT overwrites its GPU entry with a safe null texture and
        // clears slot_locks so no stale resource_id survives.
        let old_rid = rt_tex.resource_id;
        assert_eq!(h.strip_texture_requeue(&rt_tex, true), 1);
        assert!(h.tex_at(1).is_none());
        // SAFETY: reading slot 1 of our heap entries.
        let stripped_entry = unsafe { h.entries.add(1).read() };
        assert_ne!(stripped_entry.view, old_rid, "stripped slot no longer holds dead resource_id");
        assert_ne!(stripped_entry.view, 0, "stripped slot holds valid null texture id");

        // Cleanup
        drop((bound_rt, rt_tex, d_tex));
        crate::metal::texture::forget_at(rt_mem as u64);
        crate::metal::texture::forget_at(d_mem as u64);
        let _ = crate::metal::texture::drain_remade();
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }

    /// `MIX_METAL_KEEP_STALE`: a slot whose *own* picture is not made yet
    /// (the record asks for another block view of the same texture) keeps the one it
    /// showed, still marked to be made again, and the draw that samples it
    /// makes the copy as before. This is the case the switch was written for:
    /// a camera cut needs many pictures at once and the stand-in reads black.
    #[test]
    fn a_slot_whose_own_picture_is_pending_keeps_the_one_it_shows() {
        let name = "a_slot_whose_own_picture_is_pending_keeps_the_one_it_shows";
        // SAFETY: set before the switches are first read in this process.
        unsafe { std::env::set_var("MIX_METAL_KEEP_STALE", "1") };
        // A draw's sync leaves a copy it may not make (`MIX_METAL_TEXTURE_CULL`).
        // SAFETY: as above.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !keep_stale() {
            println!("SKIPPED {name}: the switch was read off before this test");
            return;
        }
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling is off");
            return;
        }
        let Some(heap) = MetalHeap::new(false, 16) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh page for the title heap records.
        let address = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(address, 0);
        const BC1_UNORM: u32 = 71;
        const BC4_UNORM: u32 = 80;
        const TEXTURE2D: u32 = 4;
        const DEFAULT_COMPONENT_MAPPING: u32 = 5768;
        let own = crate::resource::test_texture_mips(64, 64, BC1_UNORM, 0, 4);
        let (memory, _) = crate::resource::texture_memory(own).unwrap();

        super::super::record(address, super::super::View::Shader(own as usize, None));
        heap.sync_indices(&mut [(0, address)], true);
        let shown = heap.tex_at(0).expect("the picture it shows");
        let shown_view = heap.probe_entry(0).unwrap().1.view;

        // BC4 uses the same block size but needs a separate Metal copy. A
        // non-creating sync waits for it while the slot still names this memory.
        let view = [BC4_UNORM, TEXTURE2D, DEFAULT_COMPONENT_MAPPING, 0, 0, 4, 0, 0, 0, 0];
        super::super::record(address, super::super::View::Shader(own as usize, Some(view)));
        heap.mirror(0, address);
        assert!(heap.deferred_at(0), "the slot is still to be made again");
        assert!(
            heap.tex_at(0).is_some_and(|t| Arc::ptr_eq(&t, &shown)),
            "and keeps the picture it showed rather than reading zeros"
        );
        assert_eq!(
            heap.probe_entry(0).unwrap().1.view,
            shown_view,
            "a draw samples that same texture's last picture, not zeros"
        );

        // The draw that samples it makes the new copy and keeps the address.
        heap.sync_indices(&mut [(0, address)], true);
        let current = heap.tex_at(0).unwrap();
        assert_eq!(current.memory, memory as usize);
        assert!(!Arc::ptr_eq(&current, &shown));
        assert!(!heap.deferred_at(0));

        drop(heap);
        crate::metal::texture::forget_at(memory as u64);
        // SAFETY: the heap is dropped and the records are no longer used.
        unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) };
    }

    /// `MIX_GHOST_FIX` (on by default): a slot the title has rebound to a
    /// *different* texture keeps no picture at all, so a draw shows that
    /// texture — made by its own recording before it encodes — or D3D12's
    /// zeros, never the previous texture's. This test used to assert the
    /// opposite on two different textures ("a draw samples its own picture, not
    /// zeros" over `assert_ne!(first_memory, later_memory)`): a rebound slot
    /// kept the first texture's picture, so a temporal resolve reading its
    /// history through the slot blended toward another resource's image and
    /// never rejected it — defect 13's ghost trails.
    #[test]
    fn a_slot_rebound_to_another_texture_shows_it_not_the_old_picture() {
        let name = "a_slot_rebound_to_another_texture_shows_it_not_the_old_picture";
        // SAFETY: set before the switches are first read in this process.
        unsafe { std::env::set_var("MIX_METAL_KEEP_STALE", "1") };
        // SAFETY: as above.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !keep_stale() {
            println!("SKIPPED {name}: the switch was read off before this test");
            return;
        }
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED {name}: culling is off");
            return;
        }
        if !ghost_fix() {
            println!("SKIPPED {name}: MIX_GHOST_FIX=0 keeps the old rule");
            return;
        }
        let Some(heap) = MetalHeap::new(false, 16) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        // SAFETY: a fresh page for the title heap records.
        let address = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(address, 0);
        let first = crate::resource::test_texture_mips(64, 64, 28, 0, 4);
        let later = crate::resource::test_texture_mips(32, 32, 28, 0, 4);
        let (first_memory, _) = crate::resource::texture_memory(first).unwrap();
        let (later_memory, _) = crate::resource::texture_memory(later).unwrap();
        assert_ne!(first_memory, later_memory);

        super::super::record(address, super::super::View::Shader(first as usize, None));
        heap.sync_indices(&mut [(0, address)], true);
        let shown_view = heap.probe_entry(0).unwrap().1.view;

        // A view of a different texture, whose copy a draw's sync (no
        // creating) may not make: the slot is rebound, and the picture it
        // holds is of the texture it no longer names.
        super::super::record(address, super::super::View::Shader(later as usize, None));
        heap.mirror(0, address);
        assert!(heap.deferred_at(0), "the slot is still to be made again");
        assert!(
            heap.tex_at(0).is_none(),
            "another texture's picture is not kept: the slot holds none of its own"
        );
        assert_ne!(
            heap.probe_entry(0).unwrap().1.view,
            shown_view,
            "a draw reads the stand-in over zeros, not the first texture's picture"
        );
        assert!(heap.needs_mirror(0, address), "the draw that samples it makes that texture");

        // The draw's own recording makes it, so the frame shows that texture.
        heap.sync_indices(&mut [(0, address)], true);
        assert_eq!(heap.tex_at(0).unwrap().memory, later_memory as usize);
        assert_ne!(heap.probe_entry(0).unwrap().1.view, shown_view);
        assert!(!heap.deferred_at(0));

        drop(heap);
        crate::metal::texture::forget_at(first_memory as u64);
        crate::metal::texture::forget_at(later_memory as u64);
        // SAFETY: the heap is dropped and the records are no longer used.
        unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn draw_sync_resolves_a_rebound_deferred_texture_slot() {
        if !crate::metal::texture::cull_on() {
            println!("SKIPPED draw_sync_resolves_a_rebound_deferred_texture_slot: culling is off");
            return;
        }
        let Some(heap) = MetalHeap::new(false, 16) else {
            println!("SKIPPED draw_sync_resolves_a_rebound_deferred_texture_slot: no Metal bridge");
            return;
        };
        // SAFETY: a fresh page for the title heap records.
        let address = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(address, 0);
        let first = crate::resource::test_texture_mips(64, 64, 28, 0, 4);
        let later = crate::resource::test_texture_mips(32, 32, 28, 0, 4);
        let (first_memory, _) = crate::resource::texture_memory(first).unwrap();
        let (later_memory, _) = crate::resource::texture_memory(later).unwrap();
        assert_ne!(first_memory, later_memory);

        super::super::record(address, super::super::View::Shader(first as usize, None));
        heap.sync_indices(&mut [(0, address)], true);
        assert_eq!(heap.tex_at(0).unwrap().memory, first_memory as usize);

        super::super::record(address, super::super::View::Shader(later as usize, None));
        heap.mirror(0, address);
        assert!(heap.deferred_at(0));
        assert!(heap.needs_mirror(0, address));
        assert!(heap.tex_at(0).is_none());
        let placeholder = heap.probe_entry(0).unwrap().1.view;
        super::super::record(address + 64, super::super::View::Shader(later as usize, None));
        heap.mirror(1, address + 64);
        assert!(heap.deferred_at(1));

        heap.sync_indices(&mut [(0, address)], true);
        assert_eq!(heap.tex_at(0).unwrap().memory, later_memory as usize);
        assert_ne!(heap.probe_entry(0).unwrap().1.view, placeholder);
        assert!(!heap.deferred_at(0));
        assert!(!heap.needs_mirror(0, address));
        assert!(heap.tex_at(1).is_none());

        drop(heap);
        crate::metal::texture::forget_at(first_memory as u64);
        crate::metal::texture::forget_at(later_memory as u64);
        // SAFETY: the heap is dropped and the records are no longer used.
        unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn demoted_texture_uses_next_speculative_slot_budget() {
        let Some(heap) = MetalHeap::new(false, 16) else {
            println!("SKIPPED demoted_texture_uses_next_speculative_slot_budget: no Metal bridge");
            return;
        };
        // SAFETY: address space for the test.
        let start = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(start, 0);
        let step = 64;
        let resource = crate::resource::test_texture_mips(64, 64, 28, 0, 4);
        let (memory, _) = crate::resource::texture_memory(resource).expect("title texture memory");
        let address = start + 5 * step;
        super::super::record(address, super::super::View::Shader(resource as usize, None));
        heap.sync_indices(&mut [(5, address)], true);
        let old = heap.tex_at(5).expect("populated slot before culling");
        assert_eq!(heap.strip_textures_batch(&[old], true), 1);
        assert!(heap.deferred_at(5));
        assert!(heap.tex_at(5).is_none());

        let mut budget = 1;
        heap.refill_demoted(start, step, &mut budget);
        assert_eq!(budget, 0);
        assert!(heap.tex_at(5).is_some());
        assert!(!heap.deferred_at(5));

        drop(heap);
        crate::metal::texture::forget_at(memory as u64);
        // SAFETY: the descriptor heap that could reference the records was dropped.
        unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn placed_buf_meta_matches_full_view_resolution() {
        // Test raw SRV, structured SRV, and structured UAV placed buffer shapes,
        // and confirm typed buffers return `None` (falling back to full path).
        let mut resource = [0u32; 14];
        resource[0] = 1; // BUFFER
        resource[4] = 65536; // width lo
        let cases: &[(bool, [u32; 10], bool)] = &[
            (false, [39, 1, 0x1688, 0, 16, 0, 64, 0, 1, 0], true), // raw SRV
            (false, [0, 1, 0x1688, 0, 4, 0, 32, 48, 0, 0], true),  // structured SRV
            (true, [0, 1, 2, 0, 10, 48, 0, 0, 0, 0], true),        // structured UAV
            (false, [2, 1, 0x1688, 0, 4, 0, 100, 0, 0, 0], false), // typed SRV -> fallback
        ];
        let addr = 0x1_2345_0000u64;
        for &(unordered, desc10, expect_fast) in cases {
            let mut rest = [0u32; 14];
            rest[..10].copy_from_slice(&desc10);
            let meta = placed_buf_meta_from_shape((unordered, resource, rest));
            assert_eq!(meta.is_some(), expect_fast);
            if let Some(pm) = meta {
                assert_eq!(pm.unordered, unordered);
                let mut desc16 = [0u32; 16];
                desc16[..10].copy_from_slice(&desc10);
                (desc16[10], desc16[11]) = (addr as u32, (addr >> 32) as u32);
                let full_view = View::Placed(unordered, resource, desc16);
                let expected_words = super::super::host::address_words(
                    Some(&full_view),
                    crate::shader_cache::descriptor_as_data(),
                );
                let actual_words = if pm.has_host_range {
                    let ha = addr.wrapping_add(pm.host_offset);
                    [ha as u32, (ha >> 32) as u32 & 0xFFFF, pm.records_word, 0]
                } else {
                    [0, 0, pm.records_word, 0]
                };
                assert_eq!(actual_words, expected_words);
                let expected_stride =
                    super::super::host::view_stride(&full_view) | super::super::host::view_kind(&full_view);
                assert_eq!(pm.stride_val, expected_stride);
                assert_eq!((pm.buf_offset, pm.buf_size), buffer_range(&desc10, unordered, 65536));
            }
        }
    }

    /// The inline fast path mirrors constant and placed buffer slots without
    /// building a `ViewPin`; with it off the same slots go through
    /// `write_view_made`. Sync the same records into two heaps, one path
    /// each, and every slot word must match: the entry, the null view, the wrap
    /// id with its UAV bit, the address words and the stride. Once through
    /// `sync_changed_serial` and once with enough changed slots for the split.
    #[test]
    fn a_full_sync_matches_the_inline_fast_path_slot_for_slot() {
        let name = "a_full_sync_matches_the_inline_fast_path_slot_for_slot";
        const SLOTS: u32 = 512;
        let heaps = || {
            (
                MetalHeap::new(false, SLOTS),
                MetalHeap::new(false, SLOTS),
                MetalHeap::new(false, SLOTS),
                MetalHeap::new(false, SLOTS),
            )
        };
        let (Some(serial_full), Some(serial_fast), Some(split_full), Some(split_fast)) = heaps() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: pages of ours: one for the records, one for the memory they view.
        let (record, mem) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64,
                VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64,
            )
        };
        assert_ne!(record, 0);
        assert_ne!(mem, 0);
        crate::metal::memory::wrap(mem as usize, 1 << 16);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1 << 16;
        // A structured UAV of 10 48-byte elements, and a typed SRV of RGBA32F.
        let mut structured = [0u32; 16];
        structured[..10].copy_from_slice(&[0, 1, 2, 0, 10, 48, 0, 0, 0, 0]);
        let (addr, hi) = ((mem + 4096) as u32, ((mem + 4096) >> 32) as u32);
        (structured[10], structured[11]) = (addr, hi);
        let mut typed = [0u32; 16];
        typed[..10].copy_from_slice(&[2, 1, 0x1688, 0, 4, 0, 1000, 0, 0, 0]);
        let (addr, hi) = ((mem + 8192) as u32, ((mem + 8192) >> 32) as u32);
        (typed[10], typed[11]) = (addr, hi);
        let mut changed = Vec::with_capacity(SLOTS as usize);
        for i in 0..SLOTS {
            let at = record + u64::from(i) * 64;
            let named = |view: &View| super::super::inline::words(view, true).expect("a record the fast path names");
            let (tag, words) = match i % 4 {
                // A constant buffer view: the inline constant path.
                0 => (VIEW_TAG, named(&View::Constant(mem + u64::from(i % 64) * 64, 128))),
                // A structured UAV: the inline placed path, with the UAV bit.
                1 => (VIEW_TAG, named(&View::Placed(true, resource, structured))),
                // A typed SRV: no inline shape, so both paths write it as a view.
                2 => (VIEW_TAG, named(&View::Placed(false, resource, typed))),
                // A slot the title cleared: both paths clear it.
                _ => (0, [0, 0]),
            };
            // SAFETY: inside our record page, 64 bytes a slot.
            unsafe { (at as *mut [u32; 3]).write_unaligned([tag, words[0], words[1]]) };
            changed.push((i, at));
        }
        assert!(changed.len() >= 300, "enough changed slots for the split");
        let stride = |h: &MetalHeap, i: usize| {
            let strides = h.strides.as_ref().expect("the view-stride table");
            // SAFETY: inside the table, a dword per slot.
            unsafe { strides.at.cast::<u32>().add(i).read() }
        };
        let compare = |full: &MetalHeap, fast: &MetalHeap, how: &str| {
            for i in 0..SLOTS as usize {
                let what = format!("{how}: slot {i}");
                assert_eq!(full.probe_entry(i as u32), fast.probe_entry(i as u32), "{what}: entry");
                assert_eq!(full.slot_nulls[i].load(Ordering::Relaxed), fast.slot_nulls[i].load(Ordering::Relaxed), "{what}: null view");
                assert_eq!(full.slot_wraps[i].load(Ordering::Relaxed), fast.slot_wraps[i].load(Ordering::Relaxed), "{what}: wrap and UAV bit");
                assert_eq!(full.probe_view_address(i as u32), fast.probe_view_address(i as u32), "{what}: address words");
                assert_eq!(stride(full, i), stride(fast, i), "{what}: stride");
            }
        };
        serial_full.sync_changed_serial(&changed, false, false);
        serial_fast.sync_changed_serial(&changed, false, true);
        compare(&serial_full, &serial_fast, "sync_changed_serial");
        assert!(split_full.sync_changed_split(&changed, false, false), "the split is reached");
        assert!(split_fast.sync_changed_split(&changed, false, true));
        compare(&split_full, &split_fast, "sync_changed_split");

        crate::metal::memory::unwrap(mem as usize, 1 << 16);
        drop((serial_full, serial_fast, split_full, split_fast));
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(record as *mut _, 0, MEM_RELEASE);
            VirtualFree(mem as *mut _, 0, MEM_RELEASE);
        }
    }

    /// A batch's makes are the makes a sync made a slot at a time: sync the
    /// same records into two heaps, one making each distinct record once for
    /// all the slots that name it (`MIX_HEAP_MAKES_ONCE`,
    /// `crate::descriptor::makes`) and one making each slot its own, and
    /// every slot word must match — for a batch of duplicates, one of
    /// distinct records, and one of both. And a record that changed is made
    /// again: no slot is given a batch's make of the record it stopped
    /// naming.
    #[test]
    fn a_batchs_makes_match_a_make_a_slot() {
        let name = "a_batchs_makes_match_a_make_a_slot";
        const SLOTS: u32 = 512;
        let (Some(once), Some(each)) = (MetalHeap::new(false, SLOTS), MetalHeap::new(false, SLOTS)) else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let step = 64u64;
        // SAFETY: a fresh region to hold the heaps' records, and one to view.
        let start = unsafe {
            VirtualAlloc(std::ptr::null(), (u64::from(SLOTS) * step) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        // SAFETY: a fresh region the views name, wrapped for the GPU.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        crate::metal::memory::wrap(memory, 1 << 16);
        assert_ne!(start, 0);
        // A texture a slot may name: one per distinct record the shapes below
        // make, the same ones in both heaps.
        let textures: Vec<This> = (0..SLOTS).map(|i| crate::resource::test_texture(8 + u64::from(i % 8), 8, 87, 0)).collect();
        let name_slot = |slot: u32, texture: u32| {
            super::super::record(start + u64::from(slot) * step, super::super::View::Shader(textures[texture as usize] as usize, None));
        };
        let stride = |h: &MetalHeap, i: usize| {
            let strides = h.strides.as_ref().expect("the view-stride table");
            // SAFETY: inside the table, a dword per slot.
            unsafe { strides.at.cast::<u32>().add(i).read() }
        };
        let compare = |how: &str| {
            for i in 0..SLOTS {
                let what = format!("{how}: slot {i}");
                let at = i as usize;
                assert_eq!(once.probe_entry(i), each.probe_entry(i), "{what}: entry");
                assert_eq!(once.slot_nulls[at].load(Ordering::Relaxed), each.slot_nulls[at].load(Ordering::Relaxed), "{what}: null view");
                assert_eq!(once.slot_wraps[at].load(Ordering::Relaxed), each.slot_wraps[at].load(Ordering::Relaxed), "{what}: wrap and UAV bit");
                assert_eq!(once.probe_view_address(i), each.probe_view_address(i), "{what}: address words");
                assert_eq!(stride(&once, at), stride(&each, at), "{what}: stride");
                assert_eq!(once.made(i), each.made(i), "{what}: the record it was made from");
                let (a, b) = (once.tex_at(i), each.tex_at(i));
                assert_eq!(
                    a.as_ref().map(|t| (t.resource_id, Arc::strong_count(t) > 0)),
                    b.as_ref().map(|t| (t.resource_id, Arc::strong_count(t) > 0)),
                    "{what}: the copy it shows"
                );
            }
        };
        // A shape gives a slot the texture it names; synced with `create` off
        // (a heap's scan) and once on (a draw's own make).
        let sync = |shape: &dyn Fn(u32) -> u32, create: bool, how: &str| {
            for slot in 0..SLOTS {
                name_slot(slot, shape(slot));
            }
            let changed: Vec<(u32, u64)> =
                (0..SLOTS).map(|slot| (slot, start + u64::from(slot) * step)).collect();
            once.sync_changed_batch(&changed, create, true, &mut Batches::new(true));
            each.sync_changed_batch(&changed, create, true, &mut Batches::new(false));
            compare(how);
            changed.len()
        };
        // Every slot naming one of eight records: the batch makes eight.
        let duplicates = sync(&|slot| slot % 8, false, "duplicates");
        assert_eq!(duplicates, SLOTS as usize);
        // Whether a scan that may not make copies makes them or leaves the slot
        // to the draw that samples it (`MIX_METAL_TEXTURE_CULL`, on by
        // default on a Mac under 32 GiB of memory).
        if crate::metal::texture::cull_on() {
            assert!(
                once.tex_at(0).is_none() && once.stands_in(0),
                "a scan that may not make copies leaves slot 0 to its draw"
            );
        } else {
            assert!(once.tex_at(0).is_some() && once.tex_at(511).is_some(), "the slots have their copies");
        }
        // Every slot its own record.
        sync(&|slot| slot % SLOTS, false, "all distinct");
        // Runs of four naming one record, the rest their own.
        sync(&|slot| if slot % 8 < 4 { slot % 8 } else { slot % SLOTS }, false, "mixed");
        // And the same with the copies made for the batch (`create`).
        sync(&|slot| if slot % 8 < 4 { slot % 8 } else { slot % SLOTS }, true, "mixed, creating");
        // Constant buffer views, named whole in their records as the title
        // writes them (`MIX_VIEW_INLINE`): runs of eight at one address,
        // the rest at their own. The batch resolves (and names the pages of)
        // one address once for the eight slots that name it.
        let named = |view: &View| super::super::inline::words(view, true).expect("a record the fast path names");
        for slot in 0..SLOTS {
            // SAFETY: inside our record page.
            let at = start + u64::from(slot) * step;
            let address = memory as u64 + u64::from(slot / 8) * 256;
            let [i, generation] = named(&View::Constant(address, 128));
            // SAFETY: inside our record page.
            unsafe { (at as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
        }
        let changed: Vec<(u32, u64)> = (0..SLOTS).map(|slot| (slot, start + u64::from(slot) * step)).collect();
        once.sync_changed_batch(&changed, false, true, &mut Batches::new(true));
        each.sync_changed_batch(&changed, false, true, &mut Batches::new(false));
        compare("constant buffer views");
        // What a shader reads for a slot is the address its entry binds. A
        // record the batch names whole has its address-word journal written as
        // zeros with stride 4 (`write_inline_made`), so that table is not where
        // a constant buffer view's address shows.
        let address = |h: &MetalHeap, slot: u32| h.probe_entry(slot).expect("an entry").1.gpu;
        assert_eq!(address(&once, 0), address(&once, 1), "the slots of one constant buffer view name one buffer");
        assert_ne!(address(&once, 0), address(&once, 8), "the next run names its own");
        // A record that changed: slot 3 stops naming its batch's record and
        // names another's, and is made from that, in both heaps.
        let changed = [(3u32, start + 3 * step)];
        name_slot(3, 1);
        once.sync_changed_batch(&changed, false, true, &mut Batches::new(true));
        each.sync_changed_batch(&changed, false, true, &mut Batches::new(false));
        compare("a record that changed");
        assert_eq!(
            once.probe_entry(3).map(|(_, e)| e.view),
            once.tex_at(3).map(|t| t.resource_id),
            "slot 3 shows the copy of the record it names now"
        );
        crate::metal::memory::unwrap(memory, 1 << 16);
        drop((once, each));
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(start as *mut _, 0, MEM_RELEASE);
            VirtualFree(memory as *mut _, 0, MEM_RELEASE);
        }
    }

}
