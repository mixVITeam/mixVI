//! mac: title textures as Metal textures (`MIX_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::copy_index::CopyIndex;
use crate::object::This;
use crate::resource::ResourceDesc;

pub(crate) mod gputrace;
pub(crate) mod mipswap;
pub(crate) mod viewedmips;
pub(crate) mod verify;

/// What a dirty check found made: clean flags, spans copied and zeroed, and
/// the bytes it counted.
type DirtyTake = (bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64);

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Pool key for shared compute-writable depth twin planes: depth textures with
/// the same dimensions, array layers, mips, kind, and plane formats reuse one
/// shared colour twin instead of allocating hundreds of per-shadow-map twins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SharedTwinKey {
    kind: u64,
    plane0_fmt: u64,
    plane1_fmt: u64,
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
}

/// Shared backing colour planes for depth/stencil UAV writes.
pub(crate) struct SharedTwinPlanes {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    /// The depth texture whose data currently lives in `planes` when its
    /// `DepthTwin::newer` is `TWIN` or `BOTH`.
    owner: Mutex<Option<Weak<MetalTexture>>>,
}

static SHARED_DEPTH_TWINS: Mutex<Option<HashMap<SharedTwinKey, Weak<SharedTwinPlanes>>>> = Mutex::new(None);

/// Live unique shared depth twin plane sets: `(count, bytes)`.
pub(crate) fn depth_twins() -> (u64, u64) {
    let mut guard = SHARED_DEPTH_TWINS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else {
        return (0, 0);
    };
    let mut count = 0u64;
    let mut bytes = 0u64;
    map.retain(|_, w| {
        if let Some(shared) = w.upgrade() {
            count += 1;
            bytes += shared.planes.iter().map(|p| p.est_bytes).sum::<u64>();
            true
        } else {
            false
        }
    });
    (count, bytes)
}

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) shared: Arc<SharedTwinPlanes>,
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// The subresources of it the card wrote (`crate::card_mips`), when it
    /// wrote some and not all: with `MIX_CARD_MIPS_TRACK`, the others are
    /// uploaded from title memory as any title texture's are.
    card: Mutex<crate::card_mips::Writes>,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<mix_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    /// Times the checksum of memory no write watch covers changed after the
    /// first upload (`MIX_METAL_UNTRACKED_TRACE=1` reports it per texture).
    poll_changes: AtomicU32,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Last frame in which a material draw requested a full source check.
    material_polled: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The title mip level that is this copy's level 0. `0` for the whole
    /// chain; a low-detail copy, made where a whole one would be refused at
    /// the cache's cap, keeps only the smaller mips and its views name them
    /// (`MIX_METAL_TEXTURE_LOW_KB`).
    pub(crate) first_mip: u32,
    /// The finest title mip level a handle's texture holds
    /// ([`external_texture_chain`]): its levels come and go in place, so it
    /// holds every level from here down while nothing finer has been uploaded
    /// yet. Views of those levels start here, as a low-detail copy's start at
    /// `first_mip` ([`crate::larp_mips::view_levels`]). `0` for every copy
    /// that is not a handle's, and for a handle's once its finest level has
    /// landed.
    loaded_from: AtomicU32,
    /// What a copy of the whole chain would count against the cap
    /// (`est_bytes` is what this copy holds now): it says when a low-detail
    /// copy may be upgraded.
    full_bytes: u64,
    /// A draw named it (or the title's descriptor mirroring a draw runs did):
    /// not a copy made only because a heap-direct shader might sample it. A
    /// sweep over the cap evicts the other kind first, so what a draw looks at
    /// keeps its copy (`MIX_METAL_TEXTURE_CACHE_MB`).
    needed: AtomicBool,
    /// True while its copy is out of the GPU's residency set
    /// (`MIX_METAL_TEXTURE_CACHE_MB`): the draw that names it puts it back
    /// first ([`note_used`]).
    out: AtomicBool,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = guarded, `2` = untracked, `3` = explicit reports only.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// The frame `min_viewed_mip` last fell in (the frame the copy was made
    /// in until a view names a mip): how long the finest viewed mip has stood
    /// (`mipswap`).
    mip_viewed_frame: AtomicU64,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Original console swizzle of the resource that created this texture
    /// (used to count deduplicated target views that differed only in swizzle).
    orig_swizzle: u32,
    /// Whether this texture has already been counted in `TARGETS_DEDUPED`.
    deduped: AtomicBool,
    /// Console byte span of a target texture (`0` if unknown or non-target),
    /// used to detect overlapping placed render targets for `makeAliasable`.
    console_size: usize,
    /// Set by lazy background SSD cache verification if a stale hit was found,
    /// forcing the immediate retry to bypass the cache and detile fresh.
    skip_texcache: AtomicBool,
    /// Consecutive tracked-dirty checks where zero texel bytes actually changed
    /// (e.g. static texture sharing a 64 KiB page with a hot buffer); backs off
    /// polling to every 16 frames until real bytes change.
    false_dirty_streak: AtomicU8,
    next_dirty_check: AtomicU64,
    /// Backing `MTLBuffer` handle for true zero-copy 2D linear textures (`0` for
    /// private heap textures), kept resident for the lifetime of this texture.
    linear_parent: Handle,
    /// The description a sampled copy was made from: what
    /// `MIX_METAL_TEXTURE_VIEWED_MIPS=1` makes its replacement from
    /// (`viewedmips`). None for what is not made from one.
    made_desc: Option<ResourceDesc>,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        gputrace::ev(self, "destroyed", format_args!("the copy object went"));
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.linear_parent != 0 {
            let mut parents = LINEAR_PARENTS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = parents.as_mut()
                && let std::collections::hash_map::Entry::Occupied(mut e) = map.entry(self.linear_parent)
            {
                if *e.get() <= 1 {
                    e.remove();
                    if map.is_empty() {
                        LINEAR_PARENTS_NONEMPTY.store(false, Ordering::Release);
                    }
                } else {
                    *e.get_mut() -= 1;
                }
            }
        }
        if self.handle != 0 {
            if !self.target {
                super::memory::bury_copy(self.handle, self.est_bytes);
            } else {
                super::memory::bury(self.handle);
            }
        }
    }
}

/// Metal-local key for a title texture at `address`. GPU targets normalize
/// `swizzle` to `0` because Metal never detiles them from console memory, so
/// multiple title resources for the same target memory (e.g. RT vs UAV vs SRV
/// with different automatic console swizzles) share a single Metal texture.
///
/// `epoch` is the owner of that memory ([`crate::tex_epoch`],
/// `MIX_TEX_EPOCH`): the key answers only in the epoch it was made in, so a
/// texture made for the resource the console had there before an aliasing
/// barrier or a placement is not served to the one after. A render target read
/// through a shader-resource view is in the target's own epoch and keeps its
/// texture, which is the case the target-key fallback exists for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TexKey {
    address: u64,
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u32,
    samples: u32,
    swizzle: u32,
    element: (u64, u64),
    depth: bool,
    class: u64,
    epoch: u64,
}

fn desc_swizzle(desc: &ResourceDesc) -> u32 {
    crate::resource::texture_layout(desc).map_or(desc.layout, |t| t.planes[0].layout.desc.swizzle.0)
}

fn tex_key(memory: usize, desc: &ResourceDesc, normalize_target: bool) -> Option<TexKey> {
    if desc.dimension == 1 {
        return None;
    }
    let element = crate::resource::element(desc.format)?;
    let raw = pixel(desc);
    let class = if format::compressed(raw) { format::view_class(raw) } else { 0 };
    let is_target = normalize_target || desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0;
    let depth = desc.flags & DEPTH_FLAG != 0 || format::has_depth(raw);
    Some(TexKey {
        address: memory as u64,
        dimension: desc.dimension,
        width: desc.width,
        height: desc.height,
        depth_or_array: desc.depth_or_array_size,
        mips: crate::resource::mip_count(desc),
        samples: desc.sample_count.max(1),
        swizzle: if is_target { 0 } else { desc_swizzle(desc) },
        element,
        depth,
        class,
        // `MIX_TEX_EPOCH`: the owner this memory has now. Off, one read of
        // the switch and a zero, so every key is the one it was before.
        epoch: crate::tex_epoch::epoch_at(memory),
    })
}

/// Textures by Metal texture key and compressed format class: the title reads
/// one memory in block formats Metal makes no views between.
static TEXTURES: RwLock<Option<HashMap<TexKey, Arc<MetalTexture>>>> = RwLock::new(None);
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction
/// (tracks both sampled copies and GPU targets): [`crate::copy_index`], which
/// also bounds how far back from a range a copy reaching into it can begin, so
/// [`drop_copies_overlapping`] visits the addresses a barrier can overlap and
/// not every copy the cache holds.
static BY_MEMORY: Mutex<Option<CopyIndex<TexKey>>> = Mutex::new(None);
/// Live GPU target console-memory intervals `(start, end, key)` for O(targets)
/// placed-resource overlap detection (`makeAliasable`), always updated while
/// holding `TEXTURES.write()`.
static TARGET_SPANS: Mutex<Vec<(usize, usize, TexKey)>> = Mutex::new(Vec::new());

/// Monotonic counter bumped whenever a GPU target texture is inserted into
/// [`TEXTURES`], used to close the registration race with `DEFERRED_TARGETS`.
static TARGET_EPOCH: AtomicU64 = AtomicU64::new(0);
static REMADE_FREED: AtomicU64 = AtomicU64::new(0);
static TARGETS_DEDUPED: AtomicU64 = AtomicU64::new(0);
static TARGETS_DEFERRED: AtomicU64 = AtomicU64::new(0);
static TARGETS_FORGOTTEN: AtomicU64 = AtomicU64::new(0);
static ALIAS_EVICTS: AtomicU64 = AtomicU64::new(0);
static TARGETS_IDLE_EVICTED: AtomicU64 = AtomicU64::new(0);

/// Caller holds `TEXTURES.write()` so insertion cannot publish a replacement
/// for any of these keys between the two removals.
fn unlink_texture_addresses(removed: &[(usize, TexKey)]) {
    if removed.is_empty() {
        return;
    }
    let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(index) = by.as_mut() else { return };
    for (address, key) in removed {
        index.take_at(*address, |entry| entry == key);
    }
}

/// Whether [`BY_MEMORY`] files a key where a copy could reach
/// `start .. start + size` — the question [`drop_copies_overlapping`] asks
/// before it takes the texture map's write lock.
fn has_copies_near(start: usize, size: usize) -> bool {
    let by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    by.as_ref().is_some_and(|index| index.any_near(start, size))
}

/// Whether overlapping placed render targets alias via `makeAliasable` in
/// `alias_rt_heaps` (`MIX_METAL_RT_ALIAS`, default on).
fn rt_alias_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_METAL_RT_ALIAS").ok().as_deref() {
        Some(v) => v.trim() != "0",
        None => true,
    })
}

/// Frames an unreferenced target (`live_slots == 0`) may sit unused before
/// being evicted and marked aliasable (`MIX_METAL_RT_IDLE_FRAMES`, default
/// 180 on <32 GB Macs, 0 on larger Macs).
fn rt_idle_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| match std::env::var("MIX_METAL_RT_IDLE_FRAMES").ok().as_deref() {
        Some(v) => v.trim().parse::<u64>().unwrap_or(0),
        None => {
            if crate::metal_residency::small_mac() {
                180
            } else {
                0
            }
        }
    })
}

/// Aliasing and idle-eviction counters for the frame summary:
/// `(alias_evicts, targets_idle_evicted)`.
pub(crate) fn alias_stats() -> (u64, u64) {
    (ALIAS_EVICTS.load(Ordering::Relaxed), TARGETS_IDLE_EVICTED.load(Ordering::Relaxed))
}

fn target_console_size(desc: &ResourceDesc) -> usize {
    crate::resource::texture_layout(desc).map_or(0, |t| t.size as usize)
}

/// `MIX_ALIAS_BLAME`: a copy being made in console memory a live render
/// target's range covers, counted (`crate::alias_blame`). Off, one read of the
/// switch and nothing else.
fn note_copy_over_target(memory: usize, desc: &ResourceDesc) {
    if !crate::alias_blame::on() {
        return;
    }
    let size = target_console_size(desc);
    if size == 0 {
        return;
    }
    let spans = TARGET_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(start, end, _)) = spans
        .iter()
        .find(|&&(s, e, _)| crate::alias_blame::overlaps(memory, size, (s, e)))
    {
        crate::alias_blame::note_copy(memory, size, (start, end));
    }
}

/// `MIX_ALIAS_BLAME`: a sampled view that resolved to a render target's own
/// texture at its address (`crate::alias_blame`).
fn note_view_shows_target(desc: &ResourceDesc, t: &MetalTexture) {
    let is_target_desc = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0;
    crate::alias_blame::note_view(
        crate::alias_blame::shows_a_target(is_target_desc, t.target),
        t.memory,
        desc.format,
        t.format,
        t.console_format,
    );
}

/// mac (`MIX_TEX_CACHE_ALIAS`, and `MIX_TEX_EPOCH`): the memory at
/// `memory`, `size` bytes of it, is not the owner's this texture was made for
/// any more — an aliasing barrier named it, or a placed resource was made over
/// it. The copies cached over it are the previous owner's picture and are
/// dropped, which is the cache's correctness and is on unless
/// `MIX_TEX_CACHE_ALIAS=0`. Every page of the range then moves to the next
/// epoch (`MIX_TEX_EPOCH`), so a lookup there makes a texture of its own and
/// the ones the previous owner's were are retired on its first miss.
pub(crate) fn changed_hands(memory: usize, size: usize) {
    if memory == 0 || size == 0 {
        return;
    }
    let (drop_copies, bump_epochs) =
        crate::tex_epoch::changed_hands_plan(crate::tex_epoch::on(), crate::tex_epoch::cache_alias());
    if drop_copies {
        drop_copies_overlapping(memory, size);
    }
    if bump_epochs {
        crate::tex_epoch::bump(memory, size);
    }
}

/// Drops the **copies** whose console spans overlap `start .. start + size`:
/// what they hold is the previous owner's picture, and a copy a render target's
/// description has viewed is `gpu_written`, so it never reads title memory again
/// ([`MetalTexture::take_dirty_inner`]) — the next sample must detile a new one.
/// Render targets are left alone: theirs is the picture being changed. The slots
/// that named a dropped copy are stripped and it is retired, as [`forget_at`]
/// leaves them, so no draw reads a resource id on its way out.
fn drop_copies_overlapping(start: usize, size: usize) {
    // A frame's aliasing barriers are counted in the thousands, and every copy
    // the cache holds used to be looked for on each of them, under the write
    // lock every lookup takes. The copies that can reach this range are the
    // ones filed between its start minus the widest copy's span and its end, so
    // nothing filed where one could reach it means nothing to drop: asked with
    // only `BY_MEMORY` held, since taking it before `TEXTURES` would invert the
    // order every other update keeps.
    if !has_copies_near(start, size) {
        return;
    }
    let mut evicted = Vec::new();
    {
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_mut() else {
            return;
        };
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(index) = by.as_mut() else {
            return;
        };
        // The range scan finds the candidates: `CopyIndex`'s window from the
        // widest copy any address here has covered, and each copy's extent
        // asked as its whole layout, so nothing that could reach the range is
        // skipped. A copy covers its layout's bytes from `memory`; one whose
        // layout is unknown is taken to cover nothing here.
        let candidates = index.overlapping(start, size, |k| {
            m.get(k).map(|t| {
                let end = t
                    .layout
                    .as_ref()
                    .map_or(t.memory, |l| t.memory.saturating_add(l.size as usize));
                (t.memory, end, t.target)
            })
        });
        for k in candidates {
            let Some(t) = m.remove(&k) else { continue };
            index.take_at(t.memory, |x| *x == k);
            gputrace::ev(
                &t,
                "forgotten",
                format_args!("its memory changed hands (MIX_TEX_CACHE_ALIAS)"),
            );
            unreserve(&t);
            evicted.push(t);
        }
    }
    let n = evicted.len() as u64;
    PENDING_COPY_STRIPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(evicted);
    crate::tex_epoch::note_copies_dropped(n);
}

/// Copies whose memory changed hands and whose slots are yet to be stripped.
/// A strip visits every stripe, and a placement is made while the title's
/// placed-view path holds `PLACED_TEXTURES`, so a thread holding a stripe must
/// not take them here: [`drain_copy_strips`] runs in [`cull`], once a frame,
/// where no title lock is held.
static PENDING_COPY_STRIPS: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Strips the slots of the copies [`drop_copies_overlapping`] dropped, so they
/// ask for a texture of the new owner on their next bind, and retires them.
pub(crate) fn drain_copy_strips() {
    let pending = std::mem::take(&mut *PENDING_COPY_STRIPS.lock().unwrap_or_else(|e| e.into_inner()));
    for t in pending {
        crate::descriptor::metal::strip_texture_requeue(&t, true);
        retire_remade(t);
    }
}

/// [`changed_hands`] for the console memory behind `resource`: an aliasing
/// barrier names the resource before and the resource after, and neither need
/// have a texture yet.
pub(crate) fn changed_hands_of(resource: This) {
    if resource.is_null() || !crate::resource::is_resource(resource) {
        return;
    }
    if let Some((memory, size)) = crate::resource::console_range(resource) {
        changed_hands(memory, size);
    }
}

/// [`changed_hands`] for a placed resource made at `memory`: only where a
/// texture is cached already, a placement over untouched memory being no change
/// of hands (and a bump for every placed resource the title makes would churn
/// the epochs of memory nothing shares).
pub(crate) fn placed_over_cached(memory: usize, size: usize) {
    if memory == 0 || size == 0 {
        return;
    }
    let cached = {
        let by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_ref().is_some_and(|index| index.at(memory).is_some_and(|keys| !keys.is_empty()))
    };
    if cached {
        changed_hands(memory, size);
    }
}

fn record_target_span(start: usize, size: usize, key: TexKey) {
    if start == 0 || size == 0 {
        return;
    }
    let end = start.saturating_add(size);
    let mut spans = TARGET_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if !spans.iter().any(|&(_, _, k)| k == key) {
        spans.push((start, end, key));
    }
}

/// The bytes of title memory `t` covers: `0` for a texture that is not a
/// target (its console size is only known for those).
pub(crate) fn console_bytes(t: &MetalTexture) -> usize {
    t.console_size
}

/// How many live Metal textures name the title memory at `memory`, and whether
/// a live GPU target's console span covers it (`MIX_RAY_PROBE`): the two
/// ways a sampled view of one address can be of a resource other than the one
/// its record names, since [`tex_key`] holds an address and a shape and no
/// owner.
pub(crate) fn twins_at(memory: usize) -> (usize, bool) {
    let twins = BY_MEMORY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|by| by.at(memory))
        .map_or(0, |keys| keys.len());
    let span = TARGET_SPANS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(start, end, _)| crate::alias_blame::overlaps(memory, 1, (start, end)));
    (twins, span)
}

/// mac (`MIX_VISHAIR_PROBE`): the first live render target's span that
/// `[memory, memory + len)` overlaps, if one does. A render target is a private
/// texture here, so a write into title memory a target's span covers is a write
/// the target's texture never sees ([`crate::vishair::note_write`]).
pub(crate) fn target_span_overlapping(memory: usize, len: usize) -> Option<(usize, usize)> {
    if memory == 0 || len == 0 {
        return None;
    }
    let spans = TARGET_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans
        .iter()
        .find(|&&(s, e, _)| crate::alias_blame::overlaps(memory, len, (s, e)))
        .map(|&(s, e, _)| (s, e))
}

fn remove_target_span(key: TexKey) {
    let mut spans = TARGET_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans.retain(|&(_, _, k)| k != key);
}

fn take_overlapping_target_keys(start: usize, size: usize, exclude: TexKey) -> Vec<TexKey> {
    if start == 0 || size == 0 {
        return Vec::new();
    }
    let mut spans = TARGET_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    spans.retain(|&(s, e, k)| {
        if k != exclude && crate::alias_blame::overlaps(start, size, (s, e)) {
            out.push(k);
            false
        } else {
            true
        }
    });
    out
}

pub(crate) fn target_epoch() -> u64 {
    TARGET_EPOCH.load(Ordering::Acquire)
}

pub(crate) fn has_target_at(memory: usize) -> bool {
    let by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(keys) = by.as_ref().and_then(|m| m.at(memory)) else {
        return false;
    };
    let keys = keys.clone();
    drop(by);
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|m| keys.iter().any(|k| m.get(k).is_some_and(|t| t.target)))
}

pub(crate) fn note_target_deferred() {
    TARGETS_DEFERRED.fetch_add(1, Ordering::Relaxed);
}

/// Target lifecycle counters for the frame summary:
/// `(remade_freed, targets_deduped, targets_deferred, targets_forgotten)`.
pub(crate) fn target_stats() -> (u64, u64, u64, u64) {
    (
        REMADE_FREED.load(Ordering::Relaxed),
        TARGETS_DEDUPED.load(Ordering::Relaxed),
        TARGETS_DEFERRED.load(Ordering::Relaxed),
        TARGETS_FORGOTTEN.load(Ordering::Relaxed),
    )
}

/// Evicts all `MetalTexture`s (both sampled copies and GPU targets) at `memory`
/// from `TEXTURES` when no live title `Resource` or placed texture remains at
/// that address. Every heap slot naming an evicted texture is stripped and
/// overwritten with a valid null view before retiring it behind the current
/// submission token.
pub(crate) fn forget_at(memory: u64) {
    let mem = memory as usize;
    let mut evicted = Vec::new();
    {
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let keys = {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            by.as_mut().map(|m| m.take_at(mem, |_| true)).filter(|keys| !keys.is_empty())
        };
        if let (Some(m), Some(keys)) = (map.as_mut(), keys) {
            for k in keys {
                if let Some(t) = m.remove(&k) {
                    gputrace::ev(&t, "forgotten", format_args!("its address was freed or written over by the title"));
                    if t.target {
                        remove_target_span(k);
                    }
                    unreserve(&t);
                    evicted.push(t);
                }
            }
        }
    }
    crate::descriptor::metal::forget_deferred_target_memory(mem);
    mipswap::forget_address(mem);
    crate::texcache_stats::evicted(evicted.len() as u64);
    for t in evicted {
        let was_target = t.target;
        crate::descriptor::metal::strip_texture_requeue(&t, false);
        if was_target {
            TARGETS_FORGOTTEN.fetch_add(1, Ordering::Relaxed);
            retire_aliasable(t);
        } else {
            retire_remade(t);
        }
    }
}

/// mac (`MIX_TEX_EPOCH`): the textures made at `exact_key`'s address for
/// the owner the memory had before it changed hands. A lookup there missed
/// (its own epoch's key is not in the cache, the old epoch's is): the caller
/// holds `TEXTURES.write()`, so the older entries go now, and are returned for
/// stripping and retiring once it is released, as `forget_at`'s are. A retired
/// key with the shape asked for was the texture this lookup would have been
/// answered by before the epoch, and is counted as refused.
fn retire_stale(
    map: &mut HashMap<TexKey, Arc<MetalTexture>>,
    exact_key: TexKey,
    target_key: TexKey,
) -> (Vec<Arc<MetalTexture>>, u64) {
    let stale: Vec<TexKey> = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(index) = by.as_mut() else {
            return (Vec::new(), 0);
        };
        let address = exact_key.address as usize;
        index.take_at(address, |k| crate::tex_epoch::stale(k.epoch, exact_key.epoch))
    };
    if stale.is_empty() {
        return (Vec::new(), 0);
    }
    let mut evicted = Vec::new();
    let mut refused = 0u64;
    for k in stale {
        let Some(t) = map.remove(&k) else { continue };
        // The shape, minus the epoch, of a texture the lookup would have been
        // served: its own key's, or a render target's own for a sampled view
        // (`texture_of`'s target-key fallback).
        let answered = TexKey { epoch: 0, ..k } == TexKey { epoch: 0, ..exact_key }
            || (t.target && TexKey { epoch: 0, swizzle: 0, ..k } == TexKey { epoch: 0, ..target_key });
        gputrace::ev(
            &t,
            "forgotten",
            format_args!("the memory changed hands (MIX_TEX_EPOCH)"),
        );
        if t.target {
            remove_target_span(k);
        }
        unreserve(&t);
        evicted.push(t);
        refused += u64::from(answered);
    }
    (evicted, refused)
}

/// Evicts unreferenced GPU targets (`live_slots == 0`) that have gone unused
/// for `MIX_METAL_RT_IDLE_FRAMES` frames, marking them aliasable so their
/// heap space is immediately reclaimed.
pub(crate) fn evict_idle_targets(frame: u64) -> u64 {
    let idle = rt_idle_frames();
    if idle == 0 {
        return 0;
    }
    let cands: Vec<TexKey> = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { return 0 };
        m.iter()
            .filter_map(|(&k, t)| {
                (t.target
                    && t.live_slots.load(Ordering::Acquire) == 0
                    && frame.saturating_sub(t.last_used.load(Ordering::Acquire)) >= idle)
                    .then_some(k)
            })
            .collect()
    };
    if cands.is_empty() {
        return 0;
    }
    let mut evicted = Vec::new();
    {
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            for k in cands {
                let ok = m.get(&k).is_some_and(|t| {
                    t.target
                        && t.live_slots.load(Ordering::Acquire) == 0
                        && frame.saturating_sub(t.last_used.load(Ordering::Acquire)) >= idle
                });
                if ok && let Some(t) = m.remove(&k) {
                    remove_target_span(k);
                    if let Some(index) = by.as_mut() {
                        index.take_at(t.memory, |entry| *entry == k);
                    }
                    evicted.push(t);
                }
            }
        }
    }
    let count = evicted.len() as u64;
    for t in evicted {
        crate::descriptor::metal::strip_texture_requeue(&t, false);
        retire_aliasable(t);
    }
    if count != 0 {
        TARGETS_IDLE_EVICTED.fetch_add(count, Ordering::Relaxed);
    }
    count
}

/// What the copy cache of the title's textures may hold:
/// `MIX_METAL_TEXTURE_CACHE_MB` bytes, and how much of it may be textures
/// no live descriptor slot views ([`copy_pool_watermarks`]). Below 32 GB of
/// memory the cache defaults to 2,304 MiB, where the title's wraps already
/// take much of the device's working set; on a larger Mac it is 3 GiB, as
/// before.
fn cache_limits() -> (u64, u64, u64) {
    static LIMITS: OnceLock<(u64, u64, u64)> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let small = crate::metal_residency::small_mac();
        let total = match std::env::var("MIX_METAL_TEXTURE_CACHE_MB").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().map_or(0, |mb| mb << 20),
            None => {
                if small {
                    2304 << 20
                } else {
                    3 << 30
                }
            }
        };
        let pool_mib = match std::env::var("MIX_METAL_COPY_POOL_MB").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().ok(),
            None => None,
        };
        let (unused_high, unused_low) = copy_pool_watermarks(total, pool_mib);
        tracing::info!(
            total_mib = total >> 20,
            unused_mib = unused_high >> 20,
            small,
            "metal textures: the copy cache's size (MIX_METAL_TEXTURE_CACHE_MB) and the copies no \
             draw views it keeps behind a sweep (MIX_METAL_COPY_POOL_MB)"
        );
        (total, unused_high, unused_low)
    })
}

/// The most of the copy cache may hold copies no live descriptor slot views,
/// and the low-water mark their sweep takes them down to: a quarter of the cap,
/// at most 256 MiB, as before. `override_mib` (`MIX_METAL_COPY_POOL_MB`)
/// says how much an unreferenced copy may hold instead: `0` keeps none of them
/// past a sweep, and a value past the cap is the cap. What it buys back is
/// device memory and room under the cap for copies a draw does sample: an
/// unreferenced copy costs both until it is sampled again.
fn copy_pool_watermarks(total: u64, override_mib: Option<u64>) -> (u64, u64) {
    let high = match override_mib {
        Some(mib) => (mib << 20).min(total),
        None => (total / 4).min(256 << 20),
    };
    (high, high / 4)
}

/// Bytes of sampled copies (not targets) in [`TEXTURES`]: reserved by
/// [`make`] before Metal makes one (then reconciled to Metal's real
/// `allocatedSize`), given back when an entry leaves the map
/// (`MIX_METAL_TEXTURE_CACHE_MB`).
static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes of evicted sampled copies still sitting in `memory::GRAVE` awaiting
/// `m.release(handle)`: still occupy `tex_heaps`, so [`try_reserve`] and
/// [`speculative_room`] count `COPY_BYTES + GRAVE_COPY_BYTES` against the cap.
static GRAVE_COPY_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn add_grave_bytes(bytes: u64) {
    GRAVE_COPY_BYTES.fetch_add(bytes, Ordering::AcqRel);
}

pub(crate) fn sub_grave_bytes(bytes: u64) {
    let _ = GRAVE_COPY_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| Some(c.saturating_sub(bytes)));
    room_opened();
}

pub(crate) fn grave_copy_bytes() -> u64 {
    GRAVE_COPY_BYTES.load(Ordering::Acquire)
}

fn total_copy_bytes() -> u64 {
    COPY_BYTES.load(Ordering::Acquire).saturating_add(GRAVE_COPY_BYTES.load(Ordering::Acquire))
}
/// A copy a draw needed was refused at the cap: the next sweep frees idle
/// copies sooner down to the cap's margin ([`cull`]).
static PRESSURE_NEEDED: AtomicBool = AtomicBool::new(false);
/// A speculative copy hit the low-detail room limit (`7/8` cap): the next
/// sweep frees dead unreferenced copies and stale speculative copies.
static PRESSURE_SPARE_FULL: AtomicBool = AtomicBool::new(false);
/// An oversized speculative copy (e.g. 1-mip > `low_detail_bytes`) did not fit
/// under the three-quarter line while low-detail room remained: the next sweep
/// frees dead unreferenced (`live_slots == 0`) copies so room opens up without
/// thrashing live textures.
static PRESSURE_SPARE: AtomicBool = AtomicBool::new(false);
/// Copies refused at the cap, even at their smallest level (for the frame line
/// and tests), and where they were refused: a copy no draw has been seen to
/// sample filling the spare room, a copy a draw needed, or no mip at all. Run
/// jd-21 counted 275,280 refusals without making one copy: they were all
/// speculative fills at the spare-room line, where the smaller mips were
/// refused too.
static REFUSED: AtomicU64 = AtomicU64::new(0);
static REFUSED_SPARE: AtomicU64 = AtomicU64::new(0);
static REFUSED_NEEDED: AtomicU64 = AtomicU64::new(0);
/// Refusals of textures with one level: no smaller mip exists to stand in, so
/// only freeing room can help (a run where this is most of the count says the
/// cap is short of room, not that the smaller mips were declined).
static REFUSED_ONE_MIP: AtomicU64 = AtomicU64::new(0);
/// The frame a refusal may not be followed by another attempt from: the sweep
/// that frees room is what makes a copy possible, so asking again before it
/// only repeats the work (a refused slot costs nothing for these frames).
static RETRY_AT: AtomicU64 = AtomicU64::new(0);
/// Frames a refused copy is not asked for again (the sweep runs on finished
/// frames, the next of which comes within these).
const REFUSED_FRAMES: u64 = 2;
/// Frames an oversized speculative refusal (one that did not fit `full_mib`
/// while low-detail room still remained) is skipped per texture key so the
/// heap scan moves on to the rest of the heap instead of stalling on one slot.
const REFUSED_COOLOFF: u64 = 30;
static REFUSED_KEYS: Mutex<Option<HashMap<TexKey, u64>>> = Mutex::new(None);
/// Copies given back to the copy budget since the run started: the one thing a
/// miss that made nothing rested on that can lift its refusal, and the token
/// [`crate::tex_neg`] answers by (`resolve_neg`).
static ROOM: AtomicU64 = AtomicU64::new(0);
/// Answers kept for misses that made nothing, and the asks that used them
/// (`crate::tex_neg`, `resolve_neg` on the frame line).
static NEG: Mutex<Option<crate::tex_neg::Neg<(TexKey, u64, u64)>>> = Mutex::new(None);
/// Whether [`NEG`] has nothing in it: a miss pays one load, not a lock, until
/// the first make brings nothing.
static NEG_EMPTY: AtomicBool = AtomicBool::new(true);
/// Misses that asked the kept answers, the ones it answered, and the lookups
/// that went on to make at all (`resolve_miss`, the count the site's ms are
/// read against).
static NEG_ASKED: AtomicU64 = AtomicU64::new(0);
static NEG_ANSWERED: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Records answered without a key, a lock or a make because their descriptor
/// names no texture at all (`resolve_null`).
static NULL_FAST: AtomicU64 = AtomicU64::new(0);
/// Keys the kept answers are held for, past which the lapsed ones go.
const NEG_CAP: usize = 4096;
/// Frames one is kept for when nothing it rested on moves: what no token of
/// ours names (a device allocation that failed under pressure) is asked again
/// after this, and one second at 30 fps is the `REFUSED_COOLOFF` beside it.
const NEG_FRAMES: u64 = 30;

/// [`ROOM`], moved: bytes a copy's departure gives back to the budget, which
/// is what can lift a refusal.
fn room_opened() {
    ROOM.fetch_add(1, Ordering::Relaxed);
}

/// A cheap fingerprint of a key: the bucket its kept answer sits in
/// ([`crate::tex_neg`] compares the key itself, so two keys in one bucket cost
/// a slot, not an answer). Cheap on purpose — the copy cache hashes the same
/// key with the map's own hasher, and a second one of those would cost more
/// than the lock and the make the answer saves.
fn tex_fingerprint(key: &TexKey) -> u64 {
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = key.address;
    for word in [
        u64::from(key.dimension),
        key.width,
        u64::from(key.height),
        u64::from(key.depth_or_array),
        u64::from(key.mips),
        u64::from(key.samples),
        u64::from(key.swizzle),
        key.element.0,
        key.element.1,
        u64::from(key.depth),
        key.class,
        key.epoch,
    ] {
        h = (h.rotate_left(5) ^ word).wrapping_mul(MIX);
    }
    h
}

/// Whether a miss that brought nothing keeps its answer (`MIX_METAL_TEX_NEG`,
/// on unless it reads `0`). Off is the path before it — every ask takes the
/// write lock and makes again — which is what a run compares against.
fn tex_neg_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on_unless_off("MIX_METAL_TEX_NEG");
        if !on {
            tracing::info!("MIX_METAL_TEX_NEG=0: a miss that brought nothing is not remembered");
        }
        on
    })
}

/// What the miss for `key` answered last time, if nothing it rested on has
/// moved: `Some(refused)` is "answer it the same way, without the lock or the
/// make".
fn neg_answered(key: (TexKey, u64, u64)) -> Option<bool> {
    if NEG_EMPTY.load(Ordering::Relaxed) || !tex_neg_on() {
        return None;
    }
    let token = crate::tex_neg::Token { room: ROOM.load(Ordering::Relaxed) };
    let now = crate::frame::current();
    let answers = NEG.lock().unwrap_or_else(|e| e.into_inner());
    let answered = answers
        .as_ref()
        .and_then(|answers| answers.answered(key, tex_fingerprint(&key.0), token, now));
    if answered.is_some() {
        NEG_ANSWERED.fetch_add(1, Ordering::Relaxed);
    }
    answered
}

/// The make for `key` brought nothing, `refused` if it was the copy budget that
/// stopped it: keep that answer for as long as it holds.
fn neg_brought_nothing(key: (TexKey, u64, u64), refused: bool) {
    if !tex_neg_on() {
        return;
    }
    let token = crate::tex_neg::Token { room: ROOM.load(Ordering::Relaxed) };
    let now = crate::frame::current();
    NEG_ASKED.fetch_add(1, Ordering::Relaxed);
    let mut answers = NEG.lock().unwrap_or_else(|e| e.into_inner());
    answers
        .get_or_insert_with(|| crate::tex_neg::Neg::new(NEG_CAP))
        .brought_nothing(key, tex_fingerprint(&key.0), token, refused, now, NEG_FRAMES);
    NEG_EMPTY.store(false, Ordering::Relaxed);
}

/// A make for `key` worked: the answer kept for it is not one any more.
fn neg_answer_stood(key: (TexKey, u64, u64)) {
    if NEG_EMPTY.load(Ordering::Relaxed) {
        return;
    }
    let mut answers = NEG.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(answers) = answers.as_mut() {
        answers.answer_stood(key, tex_fingerprint(&key.0));
    }
}

/// What the kept answers did since the last call: `answered/asked` (a miss
/// answered without the write lock and the make, of the misses that made
/// nothing) and how many keys they hold, for the frame line's `resolve_neg`,
/// and the lookups that went on to make at all (`resolve_miss`).
pub(crate) fn neg_counts() -> (u64, u64, usize, u64) {
    let held = NEG.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |a| a.len());
    (
        NEG_ANSWERED.swap(0, Ordering::Relaxed),
        NEG_ASKED.swap(0, Ordering::Relaxed),
        held,
        MISSES.swap(0, Ordering::Relaxed),
    )
}

/// Records answered without a key, a lock or a make since the last call
/// (`resolve_null`): their descriptor names no texture at all.
pub(crate) fn take_null_fast() -> u64 {
    NULL_FAST.swap(0, Ordering::Relaxed)
}
/// Low-detail copies made, and low-detail copies upgraded to the whole chain.
static LOW_MADE: AtomicU64 = AtomicU64::new(0);
static LOW_UPGRADED: AtomicU64 = AtomicU64::new(0);
/// True zero-copy 2D linear textures backed directly by wrapped title buffers.
static ZERO_COPY_LINEAR: AtomicU64 = AtomicU64::new(0);
static LINEAR_NONEMPTY: AtomicBool = AtomicBool::new(false);
static LINEAR_BY_WRAP: Mutex<Option<HashMap<u64, Vec<usize>>>> = Mutex::new(None);
/// Refcount of live zero-copy 2D linear textures per parent `MTLBuffer` handle
/// so `memory::sweep` never evicts or unnames a buffer backing a live linear texture.
static LINEAR_PARENTS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static LINEAR_PARENTS: Mutex<Option<HashMap<Handle, usize>>> = Mutex::new(None);

fn keep_linear_parents() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = crate::switch::on("MIX_METAL_KEEP_LINEAR_PARENTS");
        if enabled {
            tracing::info!("MIX_METAL_KEEP_LINEAR_PARENTS=1: keep the buffers backing live linear textures resident");
        }
        enabled
    })
}

/// Adds every `MTLBuffer` handle currently backing a live zero-copy 2D linear
/// texture to `out` so residency sweeps keep those parent buffers resident.
pub(crate) fn extend_linear_parent_handles(out: &mut std::collections::HashSet<Handle>) {
    if !LINEAR_PARENTS_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let parents = LINEAR_PARENTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = parents.as_ref() {
        out.extend(map.keys().copied());
    }
}
/// Upload work breakdown since last frame summary: `[new, dirty_tracked, poll_untracked]`.
static UP_NEW: AtomicU64 = AtomicU64::new(0);
static UP_DIRTY: AtomicU64 = AtomicU64::new(0);
static UP_POLL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn zero_copy_linear_count() -> u64 {
    ZERO_COPY_LINEAR.load(Ordering::Relaxed)
}

pub(crate) fn take_upload_counts() -> [u64; 3] {
    [
        UP_NEW.swap(0, Ordering::Relaxed),
        UP_DIRTY.swap(0, Ordering::Relaxed),
        UP_POLL.swap(0, Ordering::Relaxed),
    ]
}

/// Textures that fell back to sampled checksums (no write watch on their
/// memory), counted for the doubling report of [`note_untracked`].
static SAMPLED_PATH: AtomicU64 = AtomicU64::new(0);

/// Whether every texture that falls back to sampled checksums is named in the
/// log with what it holds (`MIX_METAL_UNTRACKED_TRACE=1`).
fn untracked_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_UNTRACKED_TRACE");
        if on {
            tracing::info!(
                "MIX_METAL_UNTRACKED_TRACE=1: name every texture the write watch does not \
                 cover, and every time its sampled checksum changes"
            );
        }
        on
    })
}

fn note_untracked(t: &MetalTexture, start: usize, end: usize) {
    if !untracked_trace() {
        return;
    }
    let count = SAMPLED_PATH.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        count,
        memory = start,
        bytes = end.saturating_sub(start),
        mib = end.saturating_sub(start) >> 20,
        format = t.format,
        console_format = t.console_format,
        width = t.width,
        height = t.height,
        layers = t.depth_or_layers,
        mips = t.mips,
        target = t.target,
        "metal: texture falls back to sampled checksums"
    );
}

fn note_poll_change(t: &MetalTexture, len: usize) {
    if !untracked_trace() {
        return;
    }
    let changes = t.poll_changes.fetch_add(1, Ordering::Relaxed) + 1;
    if changes.is_power_of_two() {
        tracing::info!(
            changes,
            memory = t.memory,
            bytes = len,
            format = t.format,
            console_format = t.console_format,
            width = t.width,
            height = t.height,
            layers = t.depth_or_layers,
            mips = t.mips,
            "metal: sampled texture checksum changed"
        );
    }
}

#[inline]
pub(crate) fn has_linear_zero_copy() -> bool {
    LINEAR_NONEMPTY.load(Ordering::Relaxed)
}

/// Strips and forgets any zero-copy 2D linear textures backed by unmapped wraps.
/// Must be called outside `BUILDING` and `WRAPS` locks.
pub(crate) fn evict_linear_wraps(wrap_ids: &[u64]) {
    if wrap_ids.is_empty() || !LINEAR_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let mut mems: Vec<usize> = Vec::new();
    {
        let mut by = LINEAR_BY_WRAP.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = by.as_mut() {
            for &wid in wrap_ids {
                if let Some(list) = map.remove(&wid) {
                    mems.extend(list);
                }
            }
            if map.is_empty() {
                LINEAR_NONEMPTY.store(false, Ordering::Release);
            }
        }
    }
    if mems.is_empty() {
        return;
    }
    mems.sort_unstable();
    mems.dedup();
    let mut to_forget: Vec<Arc<MetalTexture>> = Vec::new();
    {
        // Insertion and target removal hold TEXTURES before updating BY_MEMORY.
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(bm), Some(tm)) = (by.as_ref(), map.as_ref()) {
            for mem in mems {
                if let Some(keys) = bm.at(mem) {
                    for k in keys {
                        if let Some(t) = tm.get(k)
                            && !t.target
                            && t.est_bytes == 0
                            && t.orig_swizzle == 0
                        {
                            to_forget.push(t.clone());
                        }
                    }
                }
            }
        }
    }
    if !to_forget.is_empty() {
        forget_copies_batch(&to_forget, false);
    }
}
#[cfg(test)]
pub(crate) static TEST_CAP: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Set while making copies no draw has shown it samples (a heap-direct
    /// shader's heap, a table's reach): those fill only spare room.
    static SPECULATIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The last copy this thread asked for was refused at the cap.
    static WAS_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with copies made only into the cache's spare room.
pub(crate) fn speculative<R>(f: impl FnOnce() -> R) -> R {
    let before = SPECULATIVE.with(|c| c.replace(true));
    let r = f();
    SPECULATIVE.with(|c| c.set(before));
    r
}

/// Whether this thread is currently in a speculative heap scan (`make_deferred`
/// / `make_all_deferred`).
pub(crate) fn is_speculative() -> bool {
    SPECULATIVE.with(|c| c.get())
}

/// Whether the last copy this thread asked for was refused at the cap (and
/// clears it): the slot keeps its stand-in and is asked for again.
pub(crate) fn take_refused() -> bool {
    WAS_REFUSED.with(|c| c.replace(false))
}

/// The cap copies are held to: `MIX_METAL_TEXTURE_CACHE_MB` (0: none),
/// and only where copies are culled, so a refused one can be made later.
fn copy_cap() -> u64 {
    #[cfg(test)]
    {
        let t = TEST_CAP.load(Ordering::Acquire);
        if t != 0 {
            return t;
        }
    }
    if !cull_on() {
        return 0;
    }
    cache_limits().0
}

/// Bytes of sampled copies held now.
pub(crate) fn copy_bytes() -> u64 {
    COPY_BYTES.load(Ordering::Acquire)
}

/// Copies refused at the cap so far, even at their smallest level: what no
/// mip of fits under it (`MIX_METAL_TEXTURE_CACHE_MB`), and how many of
/// them were speculative fills and how many a draw needed.
pub(crate) fn refused_copies() -> (u64, u64, u64) {
    (
        REFUSED.load(Ordering::Relaxed),
        REFUSED_SPARE.load(Ordering::Relaxed),
        REFUSED_NEEDED.load(Ordering::Relaxed),
    )
}

/// Refusals of textures with one level (no smaller mip to stand in).
pub(crate) fn refused_one_mip() -> u64 {
    REFUSED_ONE_MIP.load(Ordering::Relaxed)
}

/// Low-detail copies made so far, and those upgraded to the whole chain.
pub(crate) fn low_copies_made() -> (u64, u64) {
    (LOW_MADE.load(Ordering::Relaxed), LOW_UPGRADED.load(Ordering::Relaxed))
}

/// Low-detail copies in the cache now: count and bytes (for the frame line).
pub(crate) fn low_detail() -> (u64, u64) {
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = map.as_ref() else { return (0, 0) };
    let mut count = 0u64;
    let mut bytes = 0u64;
    for t in m.values() {
        if t.first_mip != 0 {
            count += 1;
            bytes += t.est_bytes;
        }
    }
    (count, bytes)
}

/// Render and depth targets (and their writable twins) made here: count and
/// estimated bytes. They are not copies of the title's textures and the copy
/// cache's cap does not count them, so the frame line reports them beside it
/// (the heaps' `heaps_used_mib` is most of them).
pub(crate) fn targets() -> (u64, u64) {
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = map.as_ref() else { return (0, 0) };
    let mut count = 0u64;
    let mut bytes = 0u64;
    for t in m.values() {
        if t.target {
            count += 1;
            bytes += t.est_bytes;
        }
    }
    (count, bytes)
}

/// The most of one texture's smaller mips a low-detail copy holds
/// (`MIX_METAL_TEXTURE_LOW_KB`, KiB; 0: no low-detail copy, the slot keeps
/// its stand-in as before).
fn low_detail_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let default_kib = if crate::metal_residency::small_mac() { 256 } else { 512 };
        let kib = match std::env::var("MIX_METAL_TEXTURE_LOW_KB").ok().as_deref() {
            Some(value) => value.trim().parse::<u64>().unwrap_or(0),
            None => default_kib,
        };
        tracing::info!(
            low_kib = kib,
            "metal textures: the most one texture's smaller mips hold instead of a refused copy \
             (MIX_METAL_TEXTURE_LOW_KB)"
        );
        kib << 10
    })
}

/// Share of the texture cache cap reserved for full-resolution speculative
/// copies (`MIX_METAL_TEXTURE_FULL_PCT`, 0..=85). On <32 GB Macs, keeping
/// full-res speculative copies to 25% of the cap leaves 62.5% of the cap for
/// thousands of crisp low-detail copies and 1-mip LUTs/skin textures so
/// nothing gets purged to black during gameplay.
fn full_speculative_limit(cap: u64) -> u64 {
    #[cfg(test)]
    if TEST_CAP.load(Ordering::Acquire) != 0 {
        return cap - cap / 4;
    }
    static PCT: OnceLock<u64> = OnceLock::new();
    let pct = *PCT.get_or_init(|| {
        let default_pct = if crate::metal_residency::small_mac() { 25 } else { 75 };
        match std::env::var("MIX_METAL_TEXTURE_FULL_PCT").ok().as_deref() {
            Some(v) => v.trim().parse::<u64>().map_or(default_pct, |p| p.min(85)),
            None => default_pct,
        }
    });
    cap.saturating_mul(pct) / 100
}

/// The limit a new copy of `bytes` may take the cache to: the cap for a copy a
/// draw needs, and for one no draw has been seen to sample the spare room —
/// `full_speculative_limit(cap)` for full-res chains, and 7/8 cap for smaller
/// mips and 1-mip textures (which have no smaller mip to fall back to).
fn copy_limit(low: bool) -> u64 {
    let cap = copy_cap();
    if cap == 0 {
        return u64::MAX;
    }
    if !SPECULATIVE.with(|c| c.get()) {
        return cap;
    }
    if low { cap - cap / 8 } else { full_speculative_limit(cap) }
}

/// Whether there is room for a copy a draw has not been seen to sample: the
/// cache's spare room, and nothing at all for [`REFUSED_FRAMES`] after a
/// refusal (the sweep that frees room comes first).
pub(crate) fn speculative_room() -> bool {
    let cap = copy_cap();
    if cap == 0 {
        return true;
    }
    if crate::frame::current() < RETRY_AT.load(Ordering::Acquire) {
        return false;
    }
    total_copy_bytes() < cap - cap / 8
}

/// Whether a refusal is still holding off new copies (`REFUSED_FRAMES`).
pub(crate) fn waiting_after_refusal() -> bool {
    crate::frame::current() < RETRY_AT.load(Ordering::Acquire)
}

/// Clears per-texture speculative refusal cool-offs (e.g. after `cull` frees room).
fn clear_refused_keys() {
    let mut g = REFUSED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = g.as_mut() {
        m.clear();
    }
}

/// Whether `key` recently failed an oversized speculative attempt and is in
/// cool-off until `cull` frees room or `REFUSED_COOLOFF` frames pass.
fn is_speculative_cooled(key: &TexKey) -> bool {
    let now = crate::frame::current();
    let g = REFUSED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().and_then(|m| m.get(key)).is_some_and(|&until| now < until)
}

/// Records a per-texture cool-off after an oversized speculative refusal.
fn cool_speculative(key: TexKey) {
    let now = crate::frame::current();
    let until = now.saturating_add(REFUSED_COOLOFF);
    let mut g = REFUSED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if map.len() >= 2048 {
        map.retain(|_, &mut u| now < u);
    }
    map.insert(key, until);
}

/// Forgets a refusal's hold: a test that wants its own refusal counted asks
/// for this first, since the hold is what makes a refused slot cost nothing.
#[cfg(test)]
pub(crate) fn clear_refusal_hold() {
    RETRY_AT.store(0, Ordering::Release);
    clear_refused_keys();
}

/// Forgets a refusal's hold and every copy in the cache: tests one after the
/// other share both, and nothing else does.
#[cfg(test)]
pub(crate) fn reset_for_test() {
    clear_refusal_hold();
    PRESSURE_NEEDED.store(false, Ordering::Release);
    PRESSURE_SPARE_FULL.store(false, Ordering::Release);
    PRESSURE_SPARE.store(false, Ordering::Release);
    let all: Vec<Arc<MetalTexture>> = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        map.as_ref().map(|m| m.values().filter(|t| !t.target).cloned().collect()).unwrap_or_default()
    };
    for t in all {
        forget_copy(&t);
    }
    GRAVE_COPY_BYTES.store(0, Ordering::Release);
}

/// A draw sampled `t` this frame: its copy is what is on screen, and a sweep
/// over the cap keeps it while the copies no draw sampled go
/// (`MIX_METAL_TEXTURE_CACHE_MB`).
pub(crate) fn note_sampled(t: &MetalTexture) {
    if !t.needed.load(Ordering::Relaxed) {
        t.needed.store(true, Ordering::Relaxed);
    }
    note_used(t);
}

static MATERIAL_POLLS: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
static HAS_MATERIAL_POLLS: AtomicBool = AtomicBool::new(false);

/// Queue a refresh before submission for an actively sampled material texture.
pub(crate) fn poll_material(t: &Arc<MetalTexture>) {
    if t.layout.is_none() || t.gpu_written.load(Ordering::Acquire) {
        return;
    }
    let frame = crate::frame::current();
    if t.material_polled.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |last| {
        (last == u64::MAX || frame.saturating_sub(last) >= 6).then_some(frame)
    }).is_ok() {
        MATERIAL_POLLS.lock().unwrap_or_else(|err| err.into_inner()).push(t.clone());
        HAS_MATERIAL_POLLS.store(true, Ordering::Release);
    }
}

pub(crate) fn has_material_polls() -> bool {
    HAS_MATERIAL_POLLS.load(Ordering::Acquire)
}

pub(crate) fn refresh_materials(stream: &mut Stream) -> Option<Staging> {
    if !HAS_MATERIAL_POLLS.swap(false, Ordering::AcqRel) {
        return None;
    }
    let queued = {
        let mut polls = MATERIAL_POLLS.lock().unwrap_or_else(|err| err.into_inner());
        std::mem::take(&mut *polls)
    };
    let mut commands = Vec::new();
    let mut batch = StagingBatch::default();
    for texture in queued {
        if texture.gpu_written.load(Ordering::Acquire) || texture.uploading.swap(true, Ordering::AcqRel) {
            continue;
        }
        let before = commands.len();
        let sum = texture.sum.load(Ordering::Relaxed);
        // A full detile compares the actual subresources, including sparse
        // holes. Skip the SSD path and the single-sample all-unmapped result.
        texture.detile_dirty_inner(None, false, true, &[], &[], if sum == 1 { 0 } else { sum }, &mut commands, &mut batch);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if before != commands.len() && LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
            tracing::info!(frame = crate::frame::current(), memory = texture.memory,
                uploaded = commands.len() - before, "metal active character material uploaded changed mips");
        }
    }
    for cmd in commands {
        stream.upload(cmd.buf, cmd.offset, cmd.row, cmd.image, cmd.tex, cmd.mip, cmd.slice, cmd.origin, cmd.size);
    }
    batch.finish()
}

/// Reserves `bytes` for a new sampled copy under the limit it may reach
/// (`copy_limit`) if there is room, including copies still pending release in
/// `memory::GRAVE`.
fn try_reserve(bytes: u64, low: bool) -> bool {
    let limit = copy_limit(low);
    let grave = grave_copy_bytes();
    let mut cur = COPY_BYTES.load(Ordering::Acquire);
    loop {
        if cur.saturating_add(grave).saturating_add(bytes) > limit {
            return false;
        }
        match COPY_BYTES.compare_exchange_weak(cur, cur + bytes, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(now) => cur = now,
        }
    }
}

/// Counts a copy refused even at its smallest level, keeps the slot on its
/// stand-in, and asks the next sweep to free room. `hold` is true when the
/// relevant budget (`cap` for a needed copy, `copy_limit(true)` for a
/// speculative copy) is exhausted so scanning further would only repeat the
/// refusal; when a single oversized speculative texture (e.g. 1-mip >
/// `low_detail_bytes`) fails while low-detail room still remains, `hold` is
/// false so the heap scan continues past it to later slots.
fn note_refused(mips: u32, desc: &ResourceDesc, full_bytes: u64, hold: bool) {
    let spec = SPECULATIVE.with(|c| c.get());
    WAS_REFUSED.with(|c| c.set(true));
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if spec {
        REFUSED_SPARE.fetch_add(1, Ordering::Relaxed);
    } else {
        REFUSED_NEEDED.fetch_add(1, Ordering::Relaxed);
    }
    if mips <= 1 {
        REFUSED_ONE_MIP.fetch_add(1, Ordering::Relaxed);
    }
    // The first refusal, and then one every so many, say why: run jd-21's
    // 275,280 came with no low copy made, and the state says which limit
    // they hit.
    if n == 1 || n.is_multiple_of(50_000) {
        tracing::warn!(
            refusals = n,
            speculative = spec,
            mips,
            w = desc.width,
            h = desc.height,
            d = desc.depth_or_array_size,
            fmt = desc.format,
            bytes = full_bytes,
            hold,
            copies_mib = copy_bytes() >> 20,
            cap_mib = copy_cap() >> 20,
            limit_mib = copy_limit(true) >> 20,
            full_mib = copy_limit(false) >> 20,
            low_bytes = low_detail_bytes(),
            "metal textures: a copy was refused, not even the smaller mips fit"
        );
    }
    if !spec {
        PRESSURE_NEEDED.store(true, Ordering::Release);
    } else if hold {
        PRESSURE_SPARE_FULL.store(true, Ordering::Release);
    } else {
        PRESSURE_SPARE.store(true, Ordering::Release);
    }
    if hold {
        // A refused slot costs nothing for a few frames: nothing can be made
        // until a sweep frees room (`MIX_METAL_TEXTURE_CACHE_MB`).
        let at = crate::frame::current().saturating_add(REFUSED_FRAMES);
        RETRY_AT.fetch_max(at, Ordering::AcqRel);
    }
}

/// A refusal answered from the kept answer (`crate::tex_neg`): no make ran, so
/// nothing has noted the room it needed. Counted as the refusal it is, and the
/// sweep that frees room is asked for — a key answered "no" without ever asking
/// for room would never be made (`cull` reads these flags).
fn note_refused_again(spec: bool) {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    if spec {
        REFUSED_SPARE.fetch_add(1, Ordering::Relaxed);
        PRESSURE_SPARE.store(true, Ordering::Release);
    } else {
        REFUSED_NEEDED.fetch_add(1, Ordering::Relaxed);
        PRESSURE_NEEDED.store(true, Ordering::Release);
    }
}

/// Gives back the bytes of a sampled copy leaving [`TEXTURES`].
fn unreserve(t: &MetalTexture) {
    if !t.target {
        let _ = COPY_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| Some(c.saturating_sub(t.est_bytes)));
        room_opened();
    }
}

/// The draw that names `t` came by: it is in use this frame, and if its copy
/// had been taken out of the GPU's residency set it goes back before the
/// submission that names it (`MIX_METAL_TEXTURE_CACHE_MB`).
///
/// Order matters with [`evict_copies`]: the frame is recorded before the copy
/// is asked about, so a copy taken out after this runs is put back by the
/// sweep itself when it sees the frame moved under it.
pub(crate) fn note_used(t: &MetalTexture) {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::SeqCst);
    }
    if t.linear_parent != 0 {
        crate::metal_residency::touch(t.linear_parent);
    }
    if !t.out.load(Ordering::SeqCst) {
        return;
    }
    if let Some(m) = super::metal() {
        m.resident(t.handle, true);
    }
    crate::metal_residency::touch(t.handle);
    t.out.store(false, Ordering::Release);
}

/// Frames a copy must go unused before it may leave the GPU's residency set:
/// more than the GPU runs behind (`memory`'s `GRAVE_FRAMES`), so every
/// submission recorded while it was last drawn has finished.
const COPY_MIN_AGE: u64 = 16;

/// Takes copies out of the GPU's residency set while the cache is over its
/// cap, the least recently drawn first (`MIX_METAL_TEXTURE_CACHE_MB`).
///
/// A copy keeps its texels while it is out (a test checks it), so nothing is
/// detiled again: the draw that names it puts it back first ([`note_used`]).
/// Only a texture that is a buffer of its own can go
/// (`crate::metal_residency::is_managed`): in a pooled heap, residency is the
/// heap's, with every other texture in it.
pub(crate) fn evict_copies(frame: u64, m: &super::Metal) {
    if !crate::metal_residency::texture_evict() {
        return;
    }
    let (total_high, ..) = cache_limits();
    if total_high == 0 {
        return;
    }
    let mut resident = 0u64;
    let mut cands: Vec<(u64, Arc<MetalTexture>)> = Vec::new();
    {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_ref() else { return };
        for t in map.values() {
            if t.target || t.out.load(Ordering::Acquire) {
                continue;
            }
            resident += t.est_bytes;
            let last = t.last_used.load(Ordering::Acquire);
            if frame.saturating_sub(last) >= COPY_MIN_AGE && crate::metal_residency::is_managed(t.handle) {
                cands.push((last, t.clone()));
            }
        }
    }
    if resident <= total_high || cands.is_empty() {
        return;
    }
    cands.sort_unstable_by_key(|&(last, _)| last);
    let mut chosen: Vec<Arc<MetalTexture>> = Vec::new();
    for (_, t) in cands {
        if resident <= total_high {
            break;
        }
        resident = resident.saturating_sub(t.est_bytes);
        chosen.push(t);
    }
    if chosen.is_empty() {
        return;
    }
    let handles: Vec<Handle> = chosen.iter().map(|t| t.handle).collect();
    // Out first, then the residency set: a draw that names one of these from
    // now on sees it out (`note_used`'s read comes after its use was noted).
    for t in &chosen {
        t.out.store(true, Ordering::SeqCst);
    }
    m.residents(&handles, false);
    crate::metal_residency::taken(&handles);
    // A draw may have named one of them between the count and the removal: it
    // noted the frame before asking whether the copy was out, so the frame
    // moving under us says to put it back.
    for t in chosen {
        if frame.saturating_sub(t.last_used.load(Ordering::SeqCst)) < COPY_MIN_AGE {
            m.resident(t.handle, true);
            crate::metal_residency::touch(t.handle);
            t.out.store(false, Ordering::SeqCst);
        }
    }
}

/// The bytes the texture copy cache holds now: those a live slot views, those
/// it does not, and those out of the GPU's residency set, for the frame line.
pub(crate) fn cache_bytes() -> (u64, u64, u64) {
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = map.as_ref() else { return (0, 0, 0) };
    let mut live = 0u64;
    let mut unused = 0u64;
    let mut out = 0u64;
    for t in m.values() {
        if t.target {
            continue;
        }
        if t.out.load(Ordering::Relaxed) {
            out += t.est_bytes;
        } else if t.live_slots.load(Ordering::Acquire) > 0 {
            live += t.est_bytes;
        } else {
            unused += t.est_bytes;
        }
    }
    (live, unused, out)
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
///
/// What the cache may hold is set for the Mac
/// (`MIX_METAL_TEXTURE_CACHE_MB`): the copy of the title's textures is on
/// top of the wraps' memory in the GPU residency set, which on a small Mac is
/// already a large part of the device's working set.
pub(crate) fn evict_unused(frame: u64) {
    drain_remade();
    evict_idle_targets(frame);
    trim_staging_pool();
    const MIN_AGE: u64 = 30;
    let (total_high, unused_high, unused_low) = cache_limits();
    let (live_b, unused_b, mut cands) = {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { return };
        let (mut lb, mut ub) = (0u64, 0u64);
        let mut cands: Vec<(u64, TexKey, usize, u64)> = Vec::new();
        for (&k, t) in m {
            if t.target {
                continue;
            }
            if t.live_slots.load(Ordering::Acquire) > 0 {
                lb += t.est_bytes;
            } else {
                ub += t.est_bytes;
                let lu = t.last_used.load(Ordering::Relaxed);
                if frame.saturating_sub(lu) >= MIN_AGE {
                    cands.push((lu, k, t.memory, t.est_bytes));
                }
            }
        }
        (lb, ub, cands)
    };
    if (unused_b > unused_high || live_b + unused_b > total_high) && !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        {
            let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                let mut removed = Vec::new();
                for (_, k, mem, sz) in cands {
                    if rem_unused <= unused_low && live_b + rem_unused <= total_high {
                        break;
                    }
                    let ok = m.get(&k).is_some_and(|t| {
                        !t.target
                            && t.live_slots.load(Ordering::Acquire) == 0
                            && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= MIN_AGE
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        unreserve(&t);
                        rem_unused = rem_unused.saturating_sub(sz);
                        removed.push((mem, k));
                        evicted.push(t);
                    }
                }
                unlink_texture_addresses(&removed);
            }
        }
        drop(evicted);
    }
}
/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<Arc<MetalTexture>>> = RwLock::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || (t.gpu_written.load(Ordering::Relaxed) && !t.card_partly()) {
        return;
    }
    let lvl = level.min(255) as u8;
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if lvl < prev {
        t.mip_viewed_frame.store(crate::frame::current(), Ordering::Relaxed);
        // `MIX_METAL_TEXTURE_VIEWED_MIPS=1`: a finer mip than the copy
        // holds is named, and the copy is brought up in place.
        if u32::from(lvl) < t.first_mip {
            viewedmips::want(t);
        }
    }
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_add(1, Ordering::Relaxed);
    if !t.target {
        if !t.listed.swap(true, Ordering::Relaxed) {
            VIEWED.write().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        }
        if !t.tried.load(Ordering::Relaxed)
            && (!t.gpu_written.load(Ordering::Relaxed) || t.card_partly())
        {
            UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
            HAS_UNTRIED.store(true, Ordering::Release);
        }
    }
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_sub(1, Ordering::Relaxed);
}

#[derive(Clone, Copy)]
struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

fn zero_mips() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_ZERO_UNINITIALIZED_MIPS"))
}

/// Schedule a zero upload without allocating per-mip staging for the common sizes.
fn zero_upload(mut cmd: UploadCmd, block_h: u32, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) -> bool {
    use super::pages::{MIP_ZERO_BYTES, mip_zeros};
    let bytes = (cmd.image * u64::from(cmd.size[2])) as usize;
    if bytes <= MIP_ZERO_BYTES && let Some(buf) = mip_zeros() {
        cmd.buf = buf;
    } else if cmd.size[2] == 1 && cmd.row != 0 && cmd.row <= MIP_ZERO_BYTES as u64
        && let Some(buf) = mip_zeros()
    {
        let band_rows = (MIP_ZERO_BYTES as u64 / cmd.row) as u32;
        let band_height = band_rows * block_h;
        for y in (0..cmd.size[1]).step_by(band_height as usize) {
            let height = (cmd.size[1] - y).min(band_height);
            cmds.push(UploadCmd {
                buf,
                image: u64::from(height.div_ceil(block_h)) * cmd.row,
                origin: [0, y, 0],
                size: [cmd.size[0], height, 1],
                ..cmd
            });
        }
        return true;
    } else if let Some((buf, offset, ptr, _)) = batch.alloc(bytes) {
        // SAFETY: the staging allocation provides `bytes` writable bytes.
        unsafe { ptr.write_bytes(0, bytes) };
        cmd.buf = buf;
        cmd.offset = offset;
    } else {
        return false;
    }
    cmds.push(cmd);
    true
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 16;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);
const REPORTED_TRACKING: u8 = 3;

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Uploads any newly bound CPU-fed textures queued by mid-frame `sync_heaps`
/// that have not been tried yet in `frame`.
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    refresh_list(todo, frame, stream)
}

/// The uploads `todo`'s copies need that have seen none, or whose views
/// name a mip not uploaded yet.
fn refresh_list(todo: Vec<Arc<MetalTexture>>, frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let mut work: Vec<DirtyWork> = Vec::new();
    for t in todo {
        if (!t.tried.load(Ordering::Relaxed) || t.needs_mip_upload.load(Ordering::Acquire))
            && (!t.gpu_written.load(Ordering::Relaxed) || t.card_partly())
            && let Some(dw) = t.take_dirty(frame)
        {
            work.push(dw);
        }
    }
    if work.is_empty() {
        return Vec::new();
    }
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    }
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    let planning = std::time::Instant::now();
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // Dirty updates, taken up to the frame's budget below
        // (`MIX_METAL_UPLOAD_MB`).
        let mut dirty = Vec::new();
        // Keep trackers attached briefly after `live_slots` hits 0 so textures
        // cycling in and out of the descriptor heap across adjacent frames do
        // not thrash `VirtualProtect` syscalls and `VIEWED.write()` locks.
        const DETACH_AGE: u64 = 30;
        let mut i = 0usize;
        while i < viewed.len() {
            let gpu_w = viewed[i].gpu_written.load(Ordering::Relaxed) && !viewed[i].card_partly();
            let live = viewed[i].live_slots.load(Ordering::Relaxed);
            let dead = gpu_w
                || (live == 0 && frame.saturating_sub(viewed[i].last_used.load(Ordering::Relaxed)) >= DETACH_AGE);
            if dead {
                let t = viewed.swap_remove(i);
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(t);
                    }
                } else if matches!(t.tracked_state.load(Ordering::Relaxed), 1 | REPORTED_TRACKING) {
                    detach.push(t);
                }
                continue;
            }
            if live == 0 {
                i += 1;
                continue;
            }
            let t = &viewed[i];
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            let tracking = t.tracked_state.load(Ordering::Relaxed);
            match tracking {
                0 => out.push(t.clone()),
                1 | REPORTED_TRACKING => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried {
                        out.push(t.clone());
                    } else if !clean && (tracking == REPORTED_TRACKING || frame >= t.next_dirty_check.load(Ordering::Relaxed)) {
                        dirty.push(t.clone());
                    } else if clean && tracking == REPORTED_TRACKING {
                        untracked_indices.push(i);
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            for k in 0..CHECKS_PER_FRAME.min(untracked_indices.len()) {
                dirty.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].clone());
            }
        }
        // Of the dirty ones, what the frame's budget takes
        // (`MIX_METAL_UPLOAD_MB`, `crate::metal_upload`), starting one
        // further along each frame so the ones it turns away are looked at
        // first next frame. A texture turned away was neither taken from its
        // tracker nor hashed, so it comes up again with what it has.
        let mut bytes = 0u64;
        let mut held = 0u64;
        if !dirty.is_empty() {
            let mut budget = crate::metal_upload::Budget::new(crate::metal_upload::budget());
            let at = crate::metal_upload::turn();
            for k in 0..dirty.len() {
                let t = &dirty[(at + k) % dirty.len()];
                let size = t.copy_bytes();
                if budget.take(size) {
                    bytes += size;
                    out.push(t.clone());
                } else {
                    held += 1;
                }
            }
        }
        crate::metal_upload::note(held, bytes);
        (out, detach)
    };
    crate::upload_parts::add(crate::upload_parts::Part::Plan, planning.elapsed());
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // outside all descriptor/VIEWED locks so dead textures leave `GUARDS`.
    for t in to_detach {
        t.detach_tracked();
    }
    let taking = std::time::Instant::now();
    // Phase 1 (single-threaded): attach trackers and take dirty pages without
    // spawning a multi-thread convoy on `watch::PROTECT_SYSCALL`.
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    for t in todo {
        // Its upload names it in this submission: a copy out of the GPU's
        // reach goes back first (`MIX_METAL_TEXTURE_CACHE_MB`).
        note_used(&t);
        if let Some(dw) = t.take_dirty(frame) {
            if !dw.tried {
                UP_NEW.fetch_add(1, Ordering::Relaxed);
            } else if dw.tracked {
                UP_DIRTY.fetch_add(1, Ordering::Relaxed);
            } else {
                UP_POLL.fetch_add(1, Ordering::Relaxed);
            }
            work.push(dw);
        }
    }
    crate::upload_parts::add(crate::upload_parts::Part::Take, taking.elapsed());
    let detiling = std::time::Instant::now();
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let stagings: Vec<Staging> = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated pixel count so large streamed
        // textures balance across workers instead of stacking on one core.
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = u64::from(dw.tex.width.max(1))
                    * u64::from(dw.tex.height.max(1))
                    * u64::from(dw.tex.depth_or_layers.max(1));
                (i, w)
            })
            .collect();
        order.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                for dw in slice {
                    dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
                }
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    crate::upload_parts::add(crate::upload_parts::Part::Detile, detiling.elapsed());
    stagings
}

/// Called by the background `texcache` verifier when a lazy full `blake3`
/// check catches a stale hit (title rewrote bytes between sample points):
/// bypasses the cache on retry and queues immediate fresh CPU detiling.
pub(crate) fn invalidate_stale_texcache(t: &Arc<MetalTexture>) {
    t.skip_texcache.store(true, Ordering::Release);
    {
        let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
        st.hashes.fill(0);
        st.page_hashes.fill(0);
    }
    t.tried.store(false, Ordering::Release);
    t.checked.store(u64::MAX, Ordering::Release);
    t.sum.store(0, Ordering::Release);
    UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
    HAS_UNTRIED.store(true, Ordering::Release);
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
pub(crate) fn pixel_of(desc: &ResourceDesc) -> u64 {
    pixel(desc)
}

fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39..=41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

fn storage_pixel(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    if desc.flags & (RENDER_TARGET | UNORDERED) != 0 {
        format::writable_color(desc.format, raw)
    } else {
        raw
    }
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc)
}

/// The texture already made for title texture `resource`, `None` when none
/// is: a dump holding an `Arc` from an earlier frame asks whether it is still
/// the resource's own, and a make here would allocate on the thread that asks.
/// A texture the title remade has left this map (`retire_aliasable`), so an
/// `Arc` that is no longer its entry has had its space handed back.
/// Only `crate::capture` asks, and only under the diagnostics feature: without
/// it there is no caller and the workspace clippy counts the function dead.
#[cfg(feature = "diagnostics")]
pub(crate) fn texture_if_made(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    if crate::larp_mips::is_handle(memory as u64) {
        return super::larp_textures::texture(memory as u64);
    }
    let is_target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0;
    let key = tex_key(memory as usize, &desc, is_target)?;
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    map.as_ref()?.get(&key).cloned()
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

/// Whether copies are made only for what a draw samples, and freed when no
/// draw has sampled them for a while (`MIX_METAL_TEXTURE_CULL`, on below
/// 32 GB): the title prepares far more textures while loading than any frame
/// draws, and every copy of one is private GPU memory that stays allocated.
pub(crate) fn cull_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("MIX_METAL_TEXTURE_CULL").ok().as_deref() {
            Some(value) => value.trim() != "0",
            None => crate::metal_residency::small_mac(),
        };
        if on {
            tracing::info!(
                "MIX_METAL_TEXTURE_CULL: a texture's copy is made when a draw first samples it, and freed when \
                 no draw has sampled it for the cache's idle frames"
            );
        }
        on
    })
}

/// Frames no draw may have sampled a copy before it is freed: at 30 fps ten
/// seconds of not being drawn, which no camera sees through.
pub(crate) fn cull_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("MIX_METAL_TEXTURE_CULL_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(300)
    })
}

/// The copy of `desc` at `memory` if it exists already: what the slot paths
/// that may not make one ask (`MIX_METAL_TEXTURE_CULL`). A copy made
/// without the usage this resource needs does not answer, as in
/// [`texture_of`].
pub(crate) fn cached(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    crate::texcache_stats::lookup();
    let found = cached_lookup(memory, desc);
    if found.is_none() {
        crate::texcache_stats::miss();
    }
    found
}

fn cached_lookup(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let exact_key = tex_key(memory, desc, false)?;
    let target_key = tex_key(memory, desc, true)?;
    let needed = usage_for(desc);
    let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let m = map.as_ref()?;
    let t = m
        .get(&exact_key)
        .or_else(|| (exact_key != target_key).then(|| m.get(&target_key).filter(|t| t.target)).flatten())?;
    (needed & !t.usage == 0).then(|| {
        note_view_shows_target(desc, t);
        note_used(t);
        t.clone()
    })
}

/// [`texture_as`] without making a copy: the texture of title texture
/// `resource` read in DXGI format `dxgi` if that copy exists.
pub(crate) fn cached_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = cached(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    cached(memory as usize, &desc)
}

/// Handles already allocated at this address for an indirect-light image.
/// The diagnostic reports existing storage without making a new texture.
pub(crate) fn irradiance_backings(memory: usize, desc: &ResourceDesc) -> Vec<(Handle, u32, u32, bool)> {
    let Some(shape) = tex_key(memory, desc, true) else { return Vec::new() };
    let textures = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let by_memory = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(textures) = textures.as_ref() else { return Vec::new() };
    let Some(keys) = by_memory.as_ref().and_then(|entries| entries.at(memory)) else { return Vec::new() };
    keys.iter().filter_map(|key| {
        let normalized = TexKey { mips: shape.mips, swizzle: 0, ..*key };
        if normalized != shape {
            return None;
        }
        let texture = textures.get(key)?;
        (texture.format == mtl::R32_UINT).then_some((texture.handle, texture.console_format, texture.mips, texture.target))
    }).collect()
}

/// Frees the copies no draw has sampled for [`cull_frames`] of finished
/// frames, the least recently sampled first, while the cache is over its cap
/// (`MIX_METAL_TEXTURE_CACHE_MB`): the copy's memory comes back, and the
/// next draw that samples it makes a new one from the wrapped title memory
/// (`MIX_METAL_TEXTURE_CULL`).
///
/// The slots that named a freed copy are emptied and marked for re-resolution
/// before the copy's last `Arc` goes, so no draw can read a resource id that
/// is on its way out; the grave then keeps the object alive for the frames a
/// submission in flight may still name it.
pub(crate) fn cull(frame: u64) {
    use super::memory::trace_reap;

    drain_copy_strips();
    trace_reap(frame, "remade textures", drain_remade);
    trace_reap(frame, "idle targets", || evict_idle_targets(frame));
    trace_reap(frame, "staging textures", trim_staging_pool);
    cull_copies(frame);
}

/// A refused upload can wait for the normal sweep even when old copies can
/// make room. Reclaim copies after a finished frame and give their deferred
/// Metal releases four frames to drain before reclaiming again.
pub(crate) fn cull_after_refusal(frame: u64) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static LAST_CULL: AtomicU64 = AtomicU64::new(0);

    if !*ENABLED.get_or_init(|| crate::switch::on("MIX_METAL_CULL_ON_REFUSAL"))
        || !(PRESSURE_NEEDED.load(Ordering::Acquire) || PRESSURE_SPARE_FULL.load(Ordering::Acquire))
    {
        return;
    }
    let claimed = LAST_CULL.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |last| {
        (last == 0 || frame.saturating_sub(last) >= 4).then_some(frame)
    });
    if claimed.is_ok() {
        super::memory::trace_reap(frame, "texture refusal cull", || cull_copies(frame));
    }
}

fn cull_copies(frame: u64) {
    use super::memory::trace_reap;

    if !cull_on() {
        return;
    }
    let cap = copy_cap();
    let total_high = if cap == 0 { cache_limits().0 } else { cap };
    // A low-detail copy a draw is sampling is made whole again while the cap
    // has room for it (`MIX_METAL_TEXTURE_LOW_KB`).
    // (`MIX_METAL_TEXTURE_MIP_SWAP=1`: up to the finest mip its views
    // name, with room taken from mips no view names, `mipswap`.)
    trace_reap(frame, "low-mip upgrades", || if mipswap::on() { mipswap::sweep(frame) } else { upgrade_low(frame) });
    // A copy was refused: reclaim dead unreferenced copies (`live_slots == 0`)
    // first so loading-screen leftovers do not hold the cache above `full_mib`,
    // then evict live speculative or idle copies down to the relevant margin.
    let pressed_needed = PRESSURE_NEEDED.swap(false, Ordering::AcqRel);
    let pressed_spare_full = PRESSURE_SPARE_FULL.swap(false, Ordering::AcqRel);
    let pressed_spare = PRESSURE_SPARE.swap(false, Ordering::AcqRel);
    let pressed = pressed_needed || pressed_spare_full || pressed_spare;
    let full_limit = full_speculative_limit(total_high);
    let low_limit = total_high - total_high / 8;
    let unused_goal = if pressed { full_limit.saturating_sub(total_high / 16) } else { total_high };
    let (live_goal, idle, only_speculative) = if pressed_needed {
        // A refusal frees just enough room for the copies that were refused (a
        // sixteenth of the cap): freeing a quarter costs the detiles of
        // everything the sweep had to let go, at 1 to 5 frames a second.
        (total_high - total_high / 16, 2, false)
    } else if pressed_spare_full {
        // Speculative low-detail room (`7/8` cap) filled: free a sixteenth of
        // the cap from speculative copies (full-res ones first, so each
        // eviction makes room for many low-detail copies) without touching
        // copies a draw directly named.
        (low_limit.saturating_sub(total_high / 16), 2, true)
    } else {
        (total_high, cull_frames(), false)
    };
    let mut total = 0u64;
    let mut unused_cands: Vec<(u64, Arc<MetalTexture>)> = Vec::new();
    let mut live_cands: Vec<(bool, bool, u64, Arc<MetalTexture>)> = Vec::new();
    let scanned = trace_reap(frame, "texture cull scan", || {
        let map = trace_reap(frame, "texture cull read lock", || {
            TEXTURES.read().unwrap_or_else(|e| e.into_inner())
        });
        let Some(map) = map.as_ref() else { return false };
        for t in map.values() {
            if t.target {
                continue;
            }
            total += t.est_bytes;
            let last = t.last_used.load(Ordering::Acquire);
            let live = t.live_slots.load(Ordering::Acquire) > 0;
            if !live && frame.saturating_sub(last) >= 2 {
                unused_cands.push((last, t.clone()));
                continue;
            }
            // A copy no draw has sampled (one a heap-direct shader's fill
            // made) goes whatever its age: it is a guess, and it is what a
            // ped's skin must not lose its room to. On speculative low-detail
            // pressure (`only_speculative`), evict only full-res (`first_mip == 0`)
            // speculative copies so each eviction makes room for many low-detail
            // copies without thrashing live low-detail textures in an endless
            // evict-and-recreate loop. A copy a draw sampled keeps its place
            // until it has gone unused.
            let needed = t.needed.load(Ordering::Acquire);
            if only_speculative {
                // Only demote speculative full-res copies that haven't been
                // touched in the last 30 frames (never rip textures right off
                // the screen, and never touch 1-mip textures which cannot
                // reload smaller).
                if !needed && t.first_mip == 0 && t.mips > 1 && frame.saturating_sub(last) >= 30 {
                    live_cands.push((needed, false, last, t.clone()));
                }
            } else if !needed || frame.saturating_sub(last) >= idle {
                live_cands.push((needed, t.first_mip != 0, last, t.clone()));
            }
        }
        true
    });
    if !scanned {
        return;
    }
    let grave = grave_copy_bytes();
    let mut freed = 0u64;
    let mut freed_unused = 0u64;
    let mut freed_bytes = 0u64;
    let mut demoted: Vec<Arc<MetalTexture>> = Vec::new();
    // Phase 1: unreferenced copies (`live_slots == 0`) cost zero re-detiles to
    // drop, so reclaim them first whenever under pressure or over the cap.
    let mut to_forget: Vec<Arc<MetalTexture>> = Vec::new();
    if total.saturating_add(grave) > unused_goal && !unused_cands.is_empty() {
        trace_reap(frame, "texture cull unused candidates", || {
            unused_cands.sort_unstable_by_key(|&(last, _)| last);
            for (_, t) in unused_cands.drain(..) {
                if total.saturating_add(grave) <= unused_goal {
                    break;
                }
                total = total.saturating_sub(t.est_bytes);
                freed += 1;
                freed_unused += 1;
                freed_bytes += t.est_bytes;
                to_forget.push(t);
            }
        });
    }
    // Phase 2: live copies when still over the goal. If `GRAVE` already holds
    // a sizable batch of pending texture releases (and no direct draw is
    // blocked), let those finish draining before evicting more live copies.
    let wait_for_grave = !pressed_needed && grave >= total_high / 16;
    if !wait_for_grave && total.saturating_add(grave) > live_goal && !live_cands.is_empty() {
        trace_reap(frame, "texture cull live candidates", || {
            live_cands.sort_unstable_by_key(|&(needed, is_low, last, _)| (needed, is_low, last));
            for (_, _, _, t) in live_cands.drain(..) {
                if total <= live_goal {
                    break;
                }
                total = total.saturating_sub(t.est_bytes);
                freed += 1;
                freed_bytes += t.est_bytes;
                if only_speculative && requeue_demoted() {
                    demoted.push(t);
                } else {
                    to_forget.push(t);
                }
            }
        });
    }
    if !to_forget.is_empty() {
        trace_reap(frame, "discarded texture copies", || forget_copies_batch(&to_forget, false));
    }
    if !demoted.is_empty() {
        trace_reap(frame, "demoted texture copies", || forget_copies_batch(&demoted, true));
    }
    if freed != 0 {
        crate::texcache_stats::evicted(freed);
        trace_reap(frame, "texture cull refusal reset", clear_refused_keys);
        RETRY_AT.store(0, Ordering::Release);
        tracing::debug!(
            freed,
            freed_unused,
            freed_mib = freed_bytes >> 20,
            left_mib = total >> 20,
            cap_mib = total_high >> 20,
            "metal textures: copies freed for the cache's cap"
        );
    }
    trace_reap(frame, "texture cull candidate release", || {
        drop(demoted);
        drop(to_forget);
        drop(live_cands);
        drop(unused_cands);
    });
}

/// `MIX_METAL_UPGRADE_UNSEEN=1`: low-detail copies no draw was seen to
/// sample are made whole too while the speculative share has room
/// ([`upgrade_low`]). Off by default.
fn upgrade_unseen() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_UPGRADE_UNSEEN");
        if on {
            tracing::info!("MIX_METAL_UPGRADE_UNSEEN=1: low-detail copies no draw sampled are made whole while the speculative share has room");
        }
        on
    })
}

pub(crate) fn requeue_demoted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_REQUEUE_DEMOTED"))
}

/// Frames within which a low-detail copy must have been sampled for the sweep
/// to make it whole again: it is what a draw is looking at.
const UPGRADE_AGE: u64 = 120;
/// Low-detail copies upgraded a sweep: a few at a time, so a burst of them
/// does not churn the cache.
const UPGRADES_PER_SWEEP: usize = 8;

/// Whether [`upgrade_low`] may take a copy out to be made whole again: a
/// low-detail copy of a whole chain (`first_mip` 0 is a copy of the whole
/// chain) that the GPU has not written. A copy the GPU wrote holds what a draw
/// or a copy into a retained mip put there, and a fresh one is filled from
/// title memory, which never held those levels, so making it whole would throw
/// them away ([`promote_bake_copy`] keeps such a copy for the same reason).
fn upgradable(target: bool, first_mip: u32, full_bytes: u64, est_bytes: u64, gpu_written: bool) -> bool {
    !target && first_mip != 0 && full_bytes > est_bytes && !gpu_written
}

/// Makes low-detail copies a draw sampled recently whole again while the
/// cache's cap has room for the full copy: the copy is taken out of
/// [`TEXTURES`], its slots emptied, and the next draw that samples one makes
/// it again with its whole chain (`MIX_METAL_TEXTURE_LOW_KB`).
fn upgrade_low(frame: u64) {
    let cap = copy_cap();
    if cap == 0 {
        return;
    }
    let mut room = cap.saturating_sub(total_copy_bytes());
    if room == 0 {
        return;
    }
    let mut cands: Vec<(u64, bool, Arc<MetalTexture>)> = Vec::new();
    {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_ref() else { return };
        for t in map.values() {
            if !upgradable(
                t.target,
                t.first_mip,
                t.full_bytes,
                t.est_bytes,
                t.gpu_written.load(Ordering::Relaxed),
            ) {
                continue;
            }
            // A copy no draw sampled stays coarse: making it whole would fill
            // the cap with the whole chains of what is off screen. With
            // `MIX_METAL_UPGRADE_UNSEEN=1` one that live heap slots still
            // name is a candidate too, after every sampled one and only into
            // the room speculative full copies may take: a shader that picks
            // its textures by heap index is never seen to sample them, so
            // without this they keep their smaller mips for good.
            if !t.needed.load(Ordering::Relaxed) {
                if upgrade_unseen() && t.live_slots.load(Ordering::Acquire) > 0 {
                    cands.push((0, false, t.clone()));
                }
                continue;
            }
            let last = t.last_used.load(Ordering::Acquire);
            if frame.saturating_sub(last) < UPGRADE_AGE {
                cands.push((last, t.needed.load(Ordering::Relaxed), t.clone()));
            }
        }
    }
    if cands.is_empty() {
        return;
    }
    // The copies a draw sampled first, then the most recently sampled, then
    // the smallest: a small one is the likeliest to fit what the cap has
    // spare.
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)).then(a.2.full_bytes.cmp(&b.2.full_bytes)));
    let mut upgraded = 0usize;
    let mut bytes = 0u64;
    let full_limit = full_speculative_limit(cap);
    let mut taken = 0u64;
    for (_, needed, t) in cands {
        let extra = t.full_bytes.saturating_sub(t.est_bytes);
        if extra > room {
            continue;
        }
        // An unseen copy is made again by the speculative heap scan, which
        // gives it its whole chain only under the speculative share: past
        // that it would come back coarse, and be taken out again next sweep.
        if !needed && total_copy_bytes().saturating_add(taken).saturating_add(extra) > full_limit {
            continue;
        }
        room -= extra;
        taken += extra;
        bytes += t.est_bytes;
        forget_copy(&t);
        LOW_UPGRADED.fetch_add(1, Ordering::Relaxed);
        upgraded += 1;
        if upgraded >= UPGRADES_PER_SWEEP {
            break;
        }
    }
    if upgraded != 0 {
        tracing::debug!(
            upgraded,
            low_mib = bytes >> 20,
            cap_mib = cap >> 20,
            "metal textures: low-detail copies made whole again for the cache's cap"
        );
    }
}

/// Takes `t` out of [`TEXTURES`] and [`BY_MEMORY`], giving its bytes back to
/// the cap, so the next draw that samples a slot that named it makes a new
/// copy: the slots are emptied and marked for re-resolution first.
fn forget_copy(t: &Arc<MetalTexture>) {
    forget_copies_batch(std::slice::from_ref(t), false);
}

fn forget_copies_batch(batch: &[Arc<MetalTexture>], demote: bool) {
    if batch.is_empty() {
        return;
    }
    let live_strip: Vec<Arc<MetalTexture>> = batch
        .iter()
        .filter(|t| t.live_slots.load(Ordering::Acquire) > 0)
        .cloned()
        .collect();
    if !live_strip.is_empty() {
        crate::descriptor::metal::strip_textures_batch(&live_strip, demote);
    }
    let ptrs: std::collections::HashSet<usize> = batch.iter().map(|t| Arc::as_ptr(t) as usize).collect();
    static INDEXED: OnceLock<bool> = OnceLock::new();
    if *INDEXED.get_or_init(|| crate::switch::on("MIX_METAL_INDEXED_COPY_CULL")) {
        forget_indexed_copies(batch, &ptrs);
        return;
    }
    forget_scanned_copies(&ptrs);
}

fn forget_scanned_copies(ptrs: &std::collections::HashSet<usize>) {
    let mut textures = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    let Some(map) = textures.as_mut() else { return };
    let keys: Vec<_> = map
        .iter()
        .filter_map(|(&key, t)| ptrs.contains(&(Arc::as_ptr(t) as usize)).then_some(key))
        .collect();
    let mut removed = Vec::new();
    for key in keys {
        if let Some(old) = map.remove(&key) {
            gputrace::ev(&old, "forgotten", format_args!("taken out of the cache (cull, sweep or upgrade)"));
            removed.push((old.memory, key));
            unreserve(&old);
        }
    }
    unlink_texture_addresses(&removed);
}

fn forget_indexed_copies(batch: &[Arc<MetalTexture>], ptrs: &std::collections::HashSet<usize>) {
    let mut textures = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    let Some(textures) = textures.as_mut() else { return };
    let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let mut keys = std::collections::HashSet::new();
    let complete = by.as_ref().is_some_and(|index| {
        batch.iter().all(|t| {
            let Some(known) = index.at(t.memory) else { return false };
            let mut found = false;
            for key in known {
                if textures.get(key).is_some_and(|stored| Arc::ptr_eq(stored, t)) {
                    keys.insert(*key);
                    found = true;
                }
            }
            found
        })
    });
    // A copy may have been replaced or its address index may be stale.
    // Fall back to the existing pointer check in those cases.
    if !complete {
        keys.extend(textures.iter().filter(|(_, t)| ptrs.contains(&(Arc::as_ptr(t) as usize))).map(|(&key, _)| key));
    }
    // Keep both maps locked in insertion order until the keys are removed.
    // Otherwise a replacement of the same key can lose its address entry.
    for key in keys {
        if let Some(old) = textures.remove(&key) {
            gputrace::ev(&old, "forgotten", format_args!("taken out of the cache (cull, sweep or upgrade)"));
            unreserve(&old);
            if let Some(index) = by.as_mut() {
                index.take_at(old.memory, |entry| *entry == key);
            }
        }
    }
}

fn note_target_deduped(t: &MetalTexture, swizzle: u32) {
    if t.target && swizzle != t.orig_swizzle && !t.deduped.swap(true, Ordering::Relaxed) {
        TARGETS_DEDUPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Keep copy indices in title mip coordinates when native mip counts differ.
pub(crate) fn scaled_mip_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MIX_METAL_SCALED_MIP_COPIES"))
}

/// A GPU-compressed texture needs storage for mip 0 before the title writes
/// its chain. A cached copy that already contains GPU work keeps its backing.
pub(crate) fn promote_bake_copy(
    current: &Arc<MetalTexture>,
    desc: &ResourceDesc,
) -> Option<Arc<MetalTexture>> {
    if current.target || current.first_mip == 0 {
        return None;
    }
    let key = tex_key(current.memory, desc, false)?;
    let (new, old) = {
        let mut textures = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let textures = textures.as_mut()?;
        let old = textures.get(&key)?;
        if !Arc::ptr_eq(old, current) {
            return (old.first_mip == 0).then(|| old.clone());
        }
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        if old.gpu_written.load(Ordering::Acquire) {
            if REFUSED.fetch_add(1, Ordering::Relaxed) < 32 {
                tracing::info!(memory = old.memory, first_mip = old.first_mip,
                    "metal GPU compression: retained a reduced destination containing GPU writes");
            }
            return None;
        }
        let Some(made) = make_with_mip_policy(current.memory, desc, current.usage, false, true) else {
            if REFUSED.fetch_add(1, Ordering::Relaxed) < 32 {
                tracing::info!(memory = old.memory, first_mip = old.first_mip,
                    "metal GPU compression: full destination allocation failed");
            }
            return None;
        };
        let new = Arc::new(made);
        let old = textures.insert(key, new.clone()).unwrap();
        unreserve(&old);
        gputrace::mark(&old, "replaced", format_args!("a compression's destination made whole, new obj={:#x}", new.handle));
        gputrace::ev(&new, "created", format_args!("whole, for a compression's destination"));
        (new, old)
    };
    crate::descriptor::metal::strip_texture_requeue(&old, true);
    retire_remade(old);
    static PROMOTED: AtomicU64 = AtomicU64::new(0);
    if PROMOTED.fetch_add(1, Ordering::Relaxed) < 32 {
        tracing::info!(memory = new.memory, width = new.width, height = new.height, mips = new.mips,
            "metal GPU compression: promoted a destination to its full mip chain");
    }
    Some(new)
}

/// mac (`MIX_SAMPLED_OFF`): whether a sampled view of this texture is not
/// served it, so that the slot binds its 1x1 stand-in instead. `alias` and
/// `epoch`'s reports leave three ways a sampled view gets pixels — a copy of
/// title memory, a render target's own texture, a streamed handle's — that no
/// counter separates for one surface (defect 16: a wall clock showing the
/// outdoor sky). Unset, this is one `OnceLock` read and a `false`.
fn refused_sampled(is_target_desc: bool, kind: crate::sampled_off::Kind, t: &MetalTexture) -> bool {
    if is_target_desc {
        return false;
    }
    let texels = crate::sampled_off::texels(t.width, t.height, t.depth_or_layers, t.mips);
    if !crate::sampled_off::refuses(kind, texels) {
        return false;
    }
    crate::sampled_off::note(t.memory, t.width, t.height, t.mips, kind);
    WAS_REFUSED.with(|c| c.set(true));
    true
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    // A recording thread's whole wait on the frame path is here: the texture
    // map, larp's handle state and the slot it rebuilds (stall_watch).
    let _at = crate::stall_watch::enter(crate::stall_watch::Site::Resolve);
    let is_target_desc = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0;
    // mac: a handle of larp's streamed-texture port stands where the title's
    // memory was: its texture, or none until its first change is complete.
    if crate::larp_mips::is_handle(memory as u64) {
        let shown = super::larp_textures::texture(memory as u64);
        super::larp_textures::note_view(memory as u64, desc, shown.as_deref());
        // mac (`MIX_SAMPLED_OFF`): a sampled view of a streamed handle's
        // texture is not served it, so a run says whether a surface's picture
        // comes from a handle (`crate::sampled_off`).
        if let Some(t) = shown.as_deref()
            && refused_sampled(is_target_desc, crate::sampled_off::Kind::Streamed, t)
        {
            return None;
        }
        if shown.is_none() {
            // Not made yet (its reads are landing): the slot keeps its
            // stand-in and a later draw asks again, as for a copy refused at
            // the cap. Without it the slot stayed null for good (hair and a
            // phone's screen missing, 6 December).
            WAS_REFUSED.with(|c| c.set(true));
        }
        return shown;
    }
    crate::texcache_stats::lookup();
    // mac: a record whose descriptor names no texture key at all (a buffer's
    // dimension, an element size Metal does not know) is answered here, before
    // any lock and without a make (`resolve_null`). A null *descriptor* never
    // reaches this function: `texture()` returns at `resource::texture_memory`
    // for it, and the slot records `StandIn::MakeNull` without a lookup.
    let Some(exact_key) = tex_key(memory, desc, false) else {
        NULL_FAST.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let target_key = tex_key(memory, desc, true)?;
    let raw_swizzle = desc_swizzle(desc);
    let needed = usage_for(desc);
    let key = if is_target_desc { target_key } else { exact_key };
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    // mac: the usage a copy under this key already has, which a make widens to
    // (`more`), is read here as well, so the miss path needs no lock of its own
    // to learn it. It is the copy just read when this key is the exact one,
    // which it is for both kinds of descriptor (a target's two keys are one).
    let mut more = 0u64;
    {
        let map = TEXTURES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_ref() {
            let direct = m.get(&exact_key);
            if let Some(t) = direct
                .or_else(|| (exact_key != target_key).then(|| m.get(&target_key).filter(|t| t.target)).flatten())
                && needed & !t.usage == 0
            {
                if is_target_desc {
                    t.gpu_written.store(true, Ordering::Relaxed);
                }
                if refused_sampled(
                    is_target_desc,
                    crate::sampled_off::Kind::of_target(t.target),
                    t,
                ) {
                    return None;
                }
                note_view_shows_target(desc, t);
                note_target_deduped(t, raw_swizzle);
                note_used(t);
                return Some(t.clone());
            }
            more = direct.map_or(0, |t| t.usage);
        }
    }
    let spec = SPECULATIVE.with(|c| c.get());
    if spec && is_speculative_cooled(&key) {
        WAS_REFUSED.with(|c| c.set(true));
        return None;
    }
    let console_size = if is_target_desc { target_console_size(desc) } else { 0 };
    // Phase 1: evict any overlapping placed targets BEFORE allocating so their
    // heap pages can be marked aliasable (`makeAliasable`) and immediately
    // reused by the new target, and retire the copies of an owner this memory
    // has left (`MIX_TEX_EPOCH`).
    //
    // mac: nothing else here changes the map, so a miss with neither of those
    // to do takes no write lock of its own any more — the lock a miss takes is
    // the insert's, in phase 2, which re-checks for a copy another thread made
    // meanwhile.
    let mut alias_pool = false;
    let mut aliased_evicted: Vec<Arc<MetalTexture>> = Vec::new();
    let mut stale_evicted: Vec<Arc<MetalTexture>> = Vec::new();
    let alias_evicts = is_target_desc && !is_speculative() && rt_alias_on() && console_size > 0;
    if crate::tex_epoch::on() || alias_evicts {
        let mut map = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        // mac (`MIX_TEX_EPOCH`): the textures made for the owner this
        // memory had before it changed hands are not this lookup's, and this
        // miss is where they retire.
        if crate::tex_epoch::on() {
            let (evicted, refused) = retire_stale(map, exact_key, target_key);
            stale_evicted = evicted;
            crate::tex_epoch::note_refused(refused);
        }
        if alias_evicts {
            let overlap_keys = take_overlapping_target_keys(memory, console_size, key);
            if !overlap_keys.is_empty() {
                alias_pool = true;
                let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
                for ok in overlap_keys {
                    if let Some(old) = map.remove(&ok) {
                        if let Some(index) = by.as_mut() {
                            index.take_at(old.memory, |entry| *entry == ok);
                        }
                        aliased_evicted.push(old);
                    }
                }
            }
        }
    }
    if !aliased_evicted.is_empty() {
        let n = aliased_evicted.len() as u64;
        for old in aliased_evicted {
            crate::descriptor::metal::strip_texture_requeue(&old, false);
            retire_aliasable(old);
        }
        ALIAS_EVICTS.fetch_add(n, Ordering::Relaxed);
    }
    for old in stale_evicted {
        let was_target = old.target;
        // The picture the older owner left is replaced by one made for the new
        // one: the slots that showed it ask again.
        crate::descriptor::metal::strip_texture_requeue(&old, true);
        if was_target {
            retire_aliasable(old);
        } else {
            retire_remade(old);
        }
    }

    // mac: a miss that brought nothing the same way last time — a format Metal
    // cannot make, a copy refused at the budget — costs a hit instead of a
    // make (`crate::tex_neg`). It is asked here, after phase 1, so the copies
    // of an owner this memory has left (`MIX_TEX_EPOCH`) and a placed
    // target's space still go the frame they would have. The key carries the
    // address, the shape, the class and the owner of the memory, and the usage
    // the make was asked for; the token carries what the make asked that no key
    // holds.
    if let Some(refused) = neg_answered((key, needed, more)) {
        // The slot the caller keeps is the one the last make left it: a
        // refusal is `StandIn::Refused` (deferred, and asked again), anything
        // else `MakeFailed`, and `WAS_REFUSED` is how the caller tells them
        // apart.
        if refused {
            WAS_REFUSED.with(|c| c.set(true));
            // The make that would have noted it did not run, and the sweep
            // that frees the room a refusal waits for is asked for here.
            note_refused_again(spec);
            if spec && !waiting_after_refusal() {
                cool_speculative(key);
            }
        }
        return None;
    }

    // Phase 2: allocate and insert (re-checking under write lock in case a
    // concurrent thread created the same key while we stripped aliased targets).
    let mut replaced: Vec<Arc<MetalTexture>> = Vec::new();
    let t = {
        let mut guard = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        // mac: a copy another thread made while this miss was being decided —
        // or, for a sampled view, the texture of the target it is a view of —
        // answers the miss here, with the same checks and notes phase 1 made
        // while it held a lock of its own.
        if !is_target_desc
            && exact_key != target_key
            && let Some(t) = map.get(&target_key).filter(|t| t.target)
            && needed & !t.usage == 0
        {
            if refused_sampled(
                is_target_desc,
                crate::sampled_off::Kind::of_target(t.target),
                t,
            ) {
                return None;
            }
            note_view_shows_target(desc, t);
            note_target_deduped(t, raw_swizzle);
            note_used(t);
            return Some(t.clone());
        }
        if let Some(t) = map.get(&key) {
            if needed & !t.usage == 0 {
                if is_target_desc {
                    t.gpu_written.store(true, Ordering::Relaxed);
                }
                // mac: a sampled view of a texture `MIX_SAMPLED_OFF` does
                // not serve is refused here as it is in the read-only fast
                // path: this is the answer a copy another thread made gives
                // this thread too, so it takes the same checks.
                if refused_sampled(
                    is_target_desc,
                    crate::sampled_off::Kind::of_target(t.target),
                    t,
                ) {
                    return None;
                }
                note_view_shows_target(desc, t);
                note_target_deduped(t, raw_swizzle);
                note_used(t);
                return Some(t.clone());
            }
            more |= t.usage;
        }
        // If a CPU-fed copy was previously made at `memory` with the exact same
        // shape/element/depth/class (differing only in console swizzle), upgrade
        // and replace it rather than keeping a duplicate target + copy.
        let mut upgraded_keys: Vec<TexKey> = Vec::new();
        if is_target_desc {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = by.as_mut() {
                upgraded_keys = index.take_at(memory, |k| {
                    k.swizzle != 0 && TexKey { swizzle: 0, ..*k } == target_key
                });
            }
        }
        for uk in &upgraded_keys {
            if let Some(old) = map.remove(uk) {
                unreserve(&old);
                more |= old.usage;
                replaced.push(old);
                TARGETS_DEDUPED.fetch_add(1, Ordering::Relaxed);
            }
        }
        crate::texcache_stats::miss();
        MISSES.fetch_add(1, Ordering::Relaxed);
        let Some(made) = make(memory, desc, more, alias_pool) else {
            drop(guard);
            // mac: `WAS_REFUSED` is the thread's and is sticky, so the answer
            // kept below is what this call leaves the caller reading: the
            // slot it keeps is `StandIn::Refused` for a `true` here and
            // `MakeFailed` for a `false`, and replaying it has to leave the
            // same one.
            let refused = WAS_REFUSED.with(|c| c.get());
            if spec && !waiting_after_refusal() && refused {
                cool_speculative(key);
            }
            // mac: the answer, with what it rested on, is kept so the same
            // miss next frame costs a hit (`crate::tex_neg`).
            neg_brought_nothing((key, needed, more), refused);
            return None;
        };
        crate::texcache_stats::made(made.est_bytes);
        if !is_target_desc {
            note_copy_over_target(memory, desc);
        }
        let t = Arc::new(made);
        gputrace::ev(&t, "created", format_args!("by a lookup, view_mip={:?} speculative={spec}", viewedmips::first_for_make().1));
        let inserted_old = map.insert(key, t.clone());
        // mac: a make that worked takes the old no away — the copy can leave
        // the cache again later, and a miss then is a miss.
        neg_answer_stood((key, needed, more));
        if let Some(old) = inserted_old {
            gputrace::ev(&old, "replaced", format_args!("by a lookup that needs more usage, new obj={:#x}", t.handle));
            unreserve(&old);
            static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
            if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
                tracing::warn!(
                    memory = format_args!("{memory:#x}"),
                    old_format = old.format,
                    new_format = t.format,
                    w = t.width,
                    h = t.height,
                    d = t.depth_or_layers,
                    old_samples = old.samples,
                    new_samples = t.samples,
                    old_usage = old.usage,
                    new_usage = t.usage,
                    flags = desc.flags,
                    "metal: texture remade"
                );
            }
            replaced.push(old);
        } else {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            // The span the index keeps its window by: a copy covers its
            // layout's bytes from `memory` ([`drop_copies_overlapping`]). A
            // replacement at a key already filed covers the same ones.
            let span = t.layout.as_ref().map_or(0, |l| l.size as usize);
            by.get_or_insert_with(CopyIndex::new).insert(memory, span, key);
        }
        if t.target {
            record_target_span(memory, t.console_size, key);
            TARGET_EPOCH.fetch_add(1, Ordering::Release);
        }
        t
    };
    // Strip heap slots and retire replaced textures AFTER releasing `TEXTURES`
    // so lock ordering (`slot_locks` -> `TEXTURES`) is never inverted.
    for old in replaced {
        let was_target = old.target;
        crate::descriptor::metal::strip_texture_requeue(&old, true);
        if was_target {
            retire_aliasable(old);
        } else {
            retire_remade(old);
        }
    }
    if t.target {
        crate::descriptor::metal::wake_target_memory(memory);
    }
    Some(t)
}

/// Retired/remade textures awaiting completion of every GPU submission token
/// that may still reference their resource id.
static REMADE: Mutex<VecDeque<(u64, Arc<MetalTexture>, bool)>> = Mutex::new(VecDeque::new());

/// Whether a heap target's space is given back only once the submissions that
/// may still read it have finished (`MIX_METAL_SAFE_RETIRE`, off by
/// default).
///
/// The alias pool of placed targets hands the space of an evicted target to the
/// next allocation in the same frame, while the heaps are
/// `MTLHazardTrackingModeUntracked`: Metal orders nothing here, so a target the
/// previous frame's temporal passes still read (a history image, an alternating
/// indirect target) can hold another target's contents when they reach it. On,
/// [`retire_aliasable`] marks the target aliasable when its token has finished.
fn safe_retire() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MIX_METAL_SAFE_RETIRE").ok().as_deref() {
        Some(v) => v.trim() != "0" && !v.trim().is_empty(),
        None => false,
    })
}

/// Retires `old` once every submission enqueued so far has finished on the GPU
/// (caller must have already stripped all descriptor-heap slots naming `old`).
pub(crate) fn retire_remade(old: Arc<MetalTexture>) {
    retire_remade_at(super::queue::pending_token(), old);
}

fn retire_remade_at(token: u64, old: Arc<MetalTexture>) {
    retire_remade_flagged(token, old, false);
}

/// Retires the heap target `old` like [`retire_remade`], and marks its space
/// aliasable: now, or with [`safe_retire`] only once its token has finished.
pub(crate) fn retire_aliasable(old: Arc<MetalTexture>) {
    retire_remade_flagged(super::queue::pending_token(), old, true);
}

fn retire_remade_flagged(token: u64, old: Arc<MetalTexture>, asked: bool) {
    let finished = super::queue::token_finished(token);
    match release_timing(asked, finished, safe_retire()) {
        Release::Now => {
            if asked {
                release_aliasable(&old);
            }
            drop(old);
            REMADE_FREED.fetch_add(1, Ordering::Relaxed);
        }
        Release::OnCompletion => queue_remade(token, old, true),
        // Not asked to wait, so the space goes back now, as before; and a
        // texture that is no target never gives any back. Either way it is
        // released as soon as its token has finished.
        Release::Never => {
            if finished {
                drop(old);
                REMADE_FREED.fetch_add(1, Ordering::Relaxed);
            } else {
                queue_remade(token, old, false);
            }
        }
    }
}

fn queue_remade(token: u64, old: Arc<MetalTexture>, defer: bool) {
    REMADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((token, old, defer));
}

/// When a retired texture's space is handed back: now, once the submissions
/// that may still read it have finished, or never (it is no heap target).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Release {
    Now,
    OnCompletion,
    Never,
}

fn release_timing(asked: bool, token_finished: bool, safe: bool) -> Release {
    if !asked {
        Release::Never
    } else if !safe || token_finished {
        Release::Now
    } else {
        Release::OnCompletion
    }
}

/// Marks a retired heap target's space reusable by the next allocation.
fn release_aliasable(tex: &MetalTexture) {
    if tex.target
        && let Some(metal) = super::metal()
    {
        metal.make_aliasable(tex.handle);
    }
}

/// Releases every retired/remade texture whose submission token has completed
/// on the GPU. Returns how many were released.
pub(crate) fn drain_remade() -> u64 {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = REMADE.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return 0;
        }
        let mut keep = VecDeque::with_capacity(q.len());
        while let Some((tok, tex, defer)) = q.pop_front() {
            if super::queue::token_finished(tok) {
                if defer {
                    release_aliasable(&tex);
                }
                ready.push(tex);
            } else {
                keep.push_back((tok, tex, defer));
            }
        }
        *q = keep;
    }
    let freed = ready.len() as u64;
    drop(ready);
    if freed != 0 {
        REMADE_FREED.fetch_add(freed, Ordering::Relaxed);
    }
    freed
}

/// Retired/remade textures still waiting for their GPU submission token to
/// complete: count and bytes.
pub(crate) fn remade() -> (u64, u64) {
    let list = REMADE.lock().unwrap_or_else(|e| e.into_inner());
    (list.len() as u64, list.iter().map(|(_, t, _)| t.est_bytes).sum())
}

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = storage_pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64, alias_pool: bool) -> Option<MetalTexture> {
    make_with_mip_policy(memory, desc, more, alias_pool, false)
}

fn make_with_mip_policy(
    memory: usize,
    desc: &ResourceDesc,
    more: u64,
    alias_pool: bool,
    require_full_mips: bool,
) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = storage_pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && (target || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let title_mips = crate::resource::mip_count(desc);
    let mips = if scaled_mip_copies() {
        title_mips.min(crate::resource::full_mip_count(desc))
    } else {
        title_mips
    };
    if mips < title_mips {
        static CLAMPED: AtomicU64 = AtomicU64::new(0);
        if CLAMPED.fetch_add(1, Ordering::Relaxed) < 24 {
            tracing::info!(memory, width = desc.width, height = desc.height, title_mips, mips,
                "metal texture allocation capped at its last distinct mip");
        }
    }
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    // True zero-copy fast path for 2D uncompressed linear (`Swizzle::Linear`)
    // 1-mip non-target textures whose bytes lie in a single contiguous wrapped
    // title MTLBuffer with Metal linear alignment: zero `copy_heap`, zero
    // detiling, zero upload, instant unified-memory CPU->GPU visibility.
    let copy_layout = || crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone());
    let linear_candidate = !target && kind == kind::TWO && mips == 1 && layers == 1 && samples == 1 && usage & 4 == 0;
    let layout = if linear_candidate { copy_layout() } else { None };
    if let Some(l) = layout.as_ref()
        && l.desc.swizzle.0 == 0
        && l.desc.block == 1
        && l.mips.len() == 1
    {
        let row_bytes = u64::from(l.mips[0].pitch).saturating_mul(u64::from(l.desc.element_bytes));
        let tex_h = desc.height.max(1);
        let mip_off = l.mips[0].offset;
        let byte_len = row_bytes.saturating_mul(u64::from(tex_h));
        let total_need = mip_off.saturating_add(byte_len);
        if byte_len != 0
            && let Some(place) = super::memory::translate(memory as u64, total_need)
            && (place.left as u64) >= total_need
            && let Some(made) = m.linear_texture(
                place.handle,
                place.offset.saturating_add(mip_off),
                desc.width,
                u64::from(tex_h),
                row_bytes,
                format,
                usage,
            )
        {
            {
                let mut by = LINEAR_BY_WRAP.lock().unwrap_or_else(|e| e.into_inner());
                by.get_or_insert_with(HashMap::new).entry(place.wrap_id).or_default().push(memory);
                LINEAR_NONEMPTY.store(true, Ordering::Release);
            }
            let linear_parent = if keep_linear_parents() {
                let mut parents = LINEAR_PARENTS.lock().unwrap_or_else(|e| e.into_inner());
                *parents.get_or_insert_with(HashMap::new).entry(place.handle).or_insert(0) += 1;
                LINEAR_PARENTS_NONEMPTY.store(true, Ordering::Release);
                drop(parents);
                crate::metal_residency::touch(place.handle);
                place.handle
            } else {
                0
            };
            ZERO_COPY_LINEAR.fetch_add(1, Ordering::Relaxed);
            return Some(MetalTexture {
                handle: made.handle,
                resource_id: made.resource_id,
                format,
                console_format: desc.format,
                kind,
                width: desc.width as u32,
                height: tex_h,
                depth_or_layers: 1,
                mips: 1,
                samples: 1,
                target: false,
                gpu_written: AtomicBool::new(true),
                card: Mutex::new(crate::card_mips::Writes::default()),
                usage,
                memory,
                layout,
                spans: Vec::new(),
                state: Mutex::new(RefreshState::default()),
                tracked: Mutex::new(None),
                tracked_state: AtomicU8::new(2),
                tracked_bit: AtomicU32::new(u32::MAX),
                tried: AtomicBool::new(true),
                min_viewed_mip: AtomicU8::new(u8::MAX),
                mip_viewed_frame: AtomicU64::new(crate::frame::current()),
                needs_mip_upload: AtomicBool::new(false),
                checked: AtomicU64::new(u64::MAX),
                sum: AtomicU64::new(0),
                poll_changes: AtomicU32::new(0),
                uploading: AtomicBool::new(false),
                listed: AtomicBool::new(false),
                live_slots: AtomicUsize::new(0),
                last_used: AtomicU64::new(crate::frame::current()),
                material_polled: AtomicU64::new(u64::MAX),
                est_bytes: 0,
                first_mip: 0,
                loaded_from: AtomicU32::new(0),
                full_bytes: 0,
                needed: AtomicBool::new(!SPECULATIVE.with(|c| c.get())),
                out: AtomicBool::new(false),
                views: RwLock::new(HashMap::new()),
                twin: OnceLock::new(),
                written: AtomicU64::new(u64::MAX),
                orig_swizzle: 0,
                deduped: AtomicBool::new(false),
                console_size: 0,
                skip_texcache: AtomicBool::new(false),
                false_dirty_streak: AtomicU8::new(0),
                next_dirty_check: AtomicU64::new(0),
                linear_parent,
                made_desc: None,
            });
        }
    }
    // The copy budget applies only after the attempt to make a zero-copy view.
    if !target && total_copy_bytes().saturating_add(4096) > copy_limit(true) {
        WAS_REFUSED.with(|c| c.set(true));
        if !waiting_after_refusal() {
            note_refused(title_mips, desc, 0, true);
        }
        return None;
    }
    let layout = if target { None } else { layout.or_else(copy_layout) };
    let dims_bytes = desc
        .width
        .saturating_mul(u64::from(desc.height.max(1)))
        .saturating_mul(u64::from(depth))
        .saturating_mul(u64::from(layers))
        .saturating_mul(u64::from(samples))
        .saturating_mul(4)
        .max(4096);
    let full_bytes = layout.as_ref().map_or(dims_bytes, |l| copy_bytes_from(l, 0, slices, mips));
    // Over the cap a low-detail copy of the smaller mips is made instead, so
    // nothing a draw names stays a blank stand-in while any of its mips fits
    // (`MIX_METAL_TEXTURE_CACHE_MB`, `MIX_METAL_TEXTURE_LOW_KB`).
    let (mut first_mip, mut est_bytes) = (0u32, full_bytes);
    // `MIX_METAL_TEXTURE_MIP_SWAP=1`: a copy a sweep took out to be made
    // from the finest mip its views name is made from that mip, under the
    // limit a low-detail copy has (mip 0: the whole chain, for a copy whose
    // views named it). Without room for that, as any other copy.
    let mut planned = false;
    // `MIX_METAL_TEXTURE_VIEWED_MIPS=1`: the mip the slot's view starts
    // at (`floor`: no finer mip is held, whatever fits), or the one a copy
    // brought up in place is to start at (`forced`: that or nothing).
    let (forced, viewed) = if target || require_full_mips { (None, None) } else { viewedmips::first_for_make() };
    // Whole where the GPU read or wrote the key's copy before, by level
    // (`viewedmips::whole_for_gpu`).
    let sticky = viewed.is_some_and(|k| k != 0) && viewedmips::gpu_key(memory, desc);
    let viewed = if sticky { Some(0) } else { viewed };
    let mut floor = 0u32;
    if let Some((k, sampled)) = forced {
        let k = k.min(mips.saturating_sub(1));
        let bytes = layout.as_ref().map_or(0, |l| copy_bytes_from(l, k, slices, mips));
        let cap = copy_cap();
        // What no draw sampled grows under the spare room's limit only.
        let fits = sampled || cap == 0 || total_copy_bytes().saturating_add(bytes) <= cap - cap / 8;
        if bytes == 0 || !fits || !try_reserve(bytes, false) {
            return None;
        }
        (first_mip, est_bytes) = (k, bytes);
        planned = true;
    } else if !target
        && !require_full_mips
        && let Some(l) = layout.as_ref()
    {
        // A planned mip is the finest any view of the copy named before it
        // was taken out: the finer of it and this slot's.
        let plan = mipswap::hint(memory, desc).filter(|&k| k < mips);
        let from = match (viewed.map(|k| k.min(mips.saturating_sub(1))), plan) {
            (Some(v), Some(k)) => Some(v.min(k)),
            (v, k) => v.or(k),
        };
        if let Some(k) = from.filter(|&k| k != 0 || plan.is_some()) {
            floor = if viewed.is_some() { k } else { 0 };
            let bytes = copy_bytes_from(l, k, slices, mips);
            // A slot's own copy under the limit any whole copy has, a
            // planned one under a low-detail copy's.
            if bytes != 0 && try_reserve(bytes, viewed.is_none()) {
                (first_mip, est_bytes) = (k, bytes);
                planned = true;
                if plan.is_some() {
                    mipswap::made();
                }
            }
        }
    }
    if !planned && !target && !try_reserve(full_bytes, false) {
        if require_full_mips {
            return None;
        }
        let budget = low_detail_bytes();
        let mut tried_low = false;
        // A small texture whose whole chain already fits the low-detail
        // per-texture budget, or any 1-mip texture up to 8 MiB (e.g.
        // 128x256x8 RGBA8_SRGB skin/LUT arrays which have no smaller mip
        // to drop to and would otherwise stay pitch-black stand-ins), may
        // use the low-detail room directly.
        let one_mip_ok = mips == 1 && full_bytes <= (8 << 20);
        let mut reserved = if floor == 0 && ((budget != 0 && full_bytes <= budget) || one_mip_ok) {
            tried_low = true;
            try_reserve(full_bytes, true)
        } else {
            false
        };
        if !reserved {
            let mut k = floor.max(1);
            while budget != 0 && k < mips {
                let bytes = layout.as_ref().map_or(0, |l| copy_bytes_from(l, k, slices, mips));
                if bytes != 0 && bytes <= budget {
                    tried_low = true;
                    if try_reserve(bytes, true) {
                        (first_mip, est_bytes) = (k, bytes);
                        reserved = true;
                        break;
                    }
                }
                k += 1;
            }
        }
        if !reserved && mips > 1 && !SPECULATIVE.with(|c| c.get()) {
            // For a directly drawn texture whose coarsest mip still exceeds
            // `low_detail_bytes`, fall back to that coarsest mip under `cap`
            // rather than leaving it a blank stand-in.
            let k = mips - 1;
            let bytes = layout.as_ref().map_or(0, |l| copy_bytes_from(l, k, slices, mips));
            if bytes != 0 && try_reserve(bytes, true) {
                (first_mip, est_bytes) = (k, bytes);
                reserved = true;
            }
        }
        if !reserved {
            // Neither the whole chain nor any of its smaller mips fits: the
            // slot keeps its stand-in until idle copies are freed. Hold new
            // copies off only when the relevant budget is actually full
            // (a needed copy at `cap`, or a low-detail candidate rejected
            // by `copy_limit(true)`), not when a single oversized 1-mip
            // texture exceeds `low_detail_bytes` while low-detail room
            // remains for other slots in the heap.
            let spec = SPECULATIVE.with(|c| c.get());
            let oversized_single_mip = mips == 1 && full_bytes > budget;
            let hold = !spec
                || (tried_low && !oversized_single_mip)
                || total_copy_bytes().saturating_add(4096) > copy_limit(true);
            note_refused(mips, desc, full_bytes, hold);
            return None;
        }
        if first_mip != 0 {
            LOW_MADE.fetch_add(1, Ordering::Relaxed);
        }
    }
    let level = |n: u32, k: u32| (n >> k).max(1);
    let (tex_width, tex_height, tex_depth, tex_levels) = if first_mip == 0 {
        (desc.width as u32, desc.height.max(1), depth, mips)
    } else {
        (level(desc.width as u32, first_mip), level(desc.height.max(1), first_mip), level(depth, first_mip), mips - first_mip)
    };
    let pool_flags = if !target && crate::metal_residency::texture_evict() {
        super::TEX_FLAG_EXCLUSIVE
    } else if alias_pool {
        super::TEX_FLAG_ALIAS_POOL
    } else if target {
        super::TEX_FLAG_RT_POOL
    } else if first_mip != 0 && low_mip_pool() {
        super::bridge::TEX_FLAG_LOW_MIP_POOL
    } else {
        0
    };
    let made = m.texture_sized(TextureArgs {
        kind,
        format,
        width: u64::from(tex_width),
        height: u64::from(tex_height),
        depth: u64::from(tex_depth),
        layers: u64::from(layers),
        levels: u64::from(tex_levels),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        // Pool selection: dedicated allocation for evictable sampled copies,
        // `alias_rt_heaps` for overlapping transient targets, `rt_heaps` for
        // all other targets (including UAV-only targets), and sampled-copy
        // heaps that can group reduced-mip copies by their expected lifetime.
        exclusive: pool_flags,
        ..Default::default()
    });
    let Some((made, bytes)) = made else {
        if !target {
            let _ = COPY_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| Some(c.saturating_sub(est_bytes)));
            room_opened();
        }
        return None;
    };
    // Reconcile `COPY_BYTES` to Metal's real `t.allocatedSize` (heap tile/mip
    // alignment on Apple Silicon can be ~1.5-2x larger than raw texel bytes,
    // which previously let `copy_heap_used_mib` exceed the cap by >1 GiB).
    let real_est_bytes = if bytes != 0 {
        if !target {
            if bytes > est_bytes {
                COPY_BYTES.fetch_add(bytes - est_bytes, Ordering::AcqRel);
            } else if est_bytes > bytes {
                let diff = est_bytes - bytes;
                let _ = COPY_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| Some(c.saturating_sub(diff)));
            }
        }
        bytes
    } else {
        est_bytes
    };
    if !target && crate::metal_residency::texture_evict() {
        // A sampled copy: it may leave the GPU's residency set when the cache
        // is over its cap and nothing is drawing it
        // (`MIX_METAL_TEXTURE_CACHE_MB`, `crate::metal_residency`).
        crate::metal_residency::register_texture(made.handle, bytes);
    }
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, first_mip, tex_levels)).unwrap_or_default();
    if !target {
        viewedmips::made(first_mip, forced.is_some() || viewed.is_some());
    }
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: tex_width,
        height: tex_height,
        depth_or_layers: if desc.dimension == TEXTURE_3D { tex_depth } else { layers },
        mips: tex_levels,
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        card: Mutex::new(crate::card_mips::Writes::default()),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        mip_viewed_frame: AtomicU64::new(crate::frame::current()),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        poll_changes: AtomicU32::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        material_polled: AtomicU64::new(u64::MAX),
        est_bytes: real_est_bytes,
        first_mip,
        loaded_from: AtomicU32::new(0),
        full_bytes,
        needed: AtomicBool::new(!SPECULATIVE.with(|c| c.get())),
        out: AtomicBool::new(false),
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        orig_swizzle: desc_swizzle(desc),
        deduped: AtomicBool::new(false),
        console_size: if target { target_console_size(desc) } else { 0 },
        skip_texcache: AtomicBool::new(false),
        false_dirty_streak: AtomicU8::new(0),
        next_dirty_check: AtomicU64::new(0),
        linear_parent: 0,
        made_desc: (!target).then_some(*desc),
    })
}

fn low_mip_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = crate::switch::on("MIX_METAL_LOW_MIP_POOL");
        if enabled {
            tracing::info!("metal textures: reduced-mip sampled copies use separate heaps");
        }
        enabled
    })
}

impl MetalTexture {
    pub(crate) fn expanded_packed_color(&self) -> bool {
        self.console_format == 86 && self.format == mtl::RGBA8_UNORM
    }

    pub(crate) fn packed_color_view(&self, requested: u64) -> u64 {
        if self.expanded_packed_color() && requested == mtl::BGR5A1_UNORM {
            self.format
        } else {
            requested
        }
    }

    /// For the slot audit (`MIX_METAL_TEXTURE_GPU_TRACE`): whether it
    /// was uploaded, whether the GPU wrote it, the frame a draw last used
    /// it, and whether its views have named a finer mip than it holds.
    pub(crate) fn audit_state(&self) -> (bool, bool, u64, bool) {
        let viewed = self.min_viewed_mip.load(Ordering::Relaxed);
        (
            self.tried.load(Ordering::Relaxed),
            self.gpu_written.load(Ordering::Relaxed),
            self.last_used.load(Ordering::Relaxed),
            viewed != u8::MAX && u32::from(viewed) < self.first_mip,
        )
    }

    /// The title mip level that is this copy's level 0 (`0` for a whole chain).
    #[inline]
    pub(crate) fn first_mip(&self) -> u32 {
        self.first_mip
    }

    /// The finest title mip level a handle's whole-chain texture holds (`0`
    /// once its level 0 has landed, and for every other copy).
    #[inline]
    pub(crate) fn loaded_from(&self) -> u32 {
        self.loaded_from.load(Ordering::Acquire)
    }

    /// Records that a change brought levels from `first` on into this
    /// texture: it holds them from the lower of the two numbers on (levels
    /// arrive finest-last, so this only ever moves towards 0).
    pub(crate) fn note_loaded_from(&self, first: u32) {
        let had = self.loaded_from();
        if first < had {
            self.loaded_from.store(first, Ordering::Release);
        }
    }

    /// The title mip level a view of `level` shows first: a level the copy
    /// does not hold starts at the finest one it does.
    #[inline]
    pub(crate) fn view_base(&self, level: u32) -> u32 {
        level.max(self.first_mip).max(self.loaded_from())
    }

    /// Read the current console backing and detile a mip into the Metal
    /// probe's row pitch. Keep this independent of the upload's dirty state.
    pub(crate) fn probe_console_mip(&self, level: u32, row: usize) -> Option<Vec<u8>> {
        let layout = self.layout.as_ref()?;
        let mip = self.first_mip.checked_add(level)?;
        let info = layout.mips.get(mip as usize)?;
        let &(start, end) = self.spans.get(level as usize)?;
        let len = layout.size as usize;
        if len > 8 << 20 || end > len || start >= end || info.depth != 1 {
            return None;
        }
        let mut tiled = vec![0; len];
        crate::host::copy_mapped(
            tiled[start..end].as_mut_ptr(),
            self.memory.checked_add(start)? as *const u8,
            end - start,
            false,
        );
        let image = row.checked_mul(info.height as usize)?;
        let mut linear = vec![0; image];
        layout.detile(&tiled, mip, 0, &mut linear, row, image).ok()?;
        let state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let tracked_hash = state.hashes.get(level as usize).copied();
        let actual_hash = hash_bytes(&tiled[start..end]);
        tracing::info!(memory = self.memory, mip, swizzle = layout.desc.swizzle.0,
            tiled_offset = start, tiled_bytes = end - start, ?tracked_hash, actual_hash,
            tracking = self.tracked_state.load(Ordering::Relaxed),
            checked_frame = self.checked.load(Ordering::Relaxed),
            gpu_written = self.gpu_written.load(Ordering::Relaxed),
            written_frame = self.written.load(Ordering::Relaxed),
            "metal texture console bytes sampled for comparison");
        Some(linear)
    }

    /// Total mip levels of the title texture this copy represents
    /// (`first_mip + mips`), in title mip coordinates.
    #[inline]
    pub(crate) fn title_mips(&self) -> u32 {
        self.first_mip.saturating_add(self.mips)
    }

    /// Estimated bytes of the copy (what the cache's cap counts).
    #[cfg(test)]
    pub(crate) fn est_bytes(&self) -> u64 {
        self.est_bytes
    }

    /// The title mip this copy's level 0 holds, and how many levels it keeps:
    /// `(0, mips)` for a copy of the whole chain.
    #[cfg(test)]
    pub(crate) fn detail(&self) -> (u32, u32) {
        (self.first_mip, self.mips)
    }

    /// Whether a draw sampled it (else a copy made only because a heap-direct
    /// shader might).
    #[cfg(test)]
    pub(crate) fn needed(&self) -> bool {
        self.needed.load(Ordering::Relaxed)
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    trace_phone_surface(t, "unordered-view");
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    trace_phone_surface(t, "render-target");
}

pub(crate) fn phone_display_trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics") && *ON.get_or_init(|| crate::switch::on("MIX_METAL_TRACE_PHONE_DISPLAY"))
}

fn trace_phone_surface(t: &MetalTexture, event: &'static str) {
    if (t.width, t.height) == (736, 1280) && phone_display_trace_on() {
        tracing::info!(frame = crate::frame::current(), event, handle = t.handle,
            memory = t.memory, resource = t.resource_id, target = t.target,
            format = t.format, "metal phone app surface use");
    }
}

/// Standard pooled staging chunk size and maximum chunks retained in the free
/// pool: 4 MiB × 4 on <32 GB Macs (16 MiB peak, trimmed to 1 chunk when idle)
/// and 8 MiB × 8 on larger Macs. Chunks are suballocated from Metal's shared
/// `buf_heaps` (`make_buffer`), avoiding per-upload `VirtualAlloc` churn.
fn chunk_bytes() -> usize {
    if crate::metal_residency::small_mac() { 4 << 20 } else { 8 << 20 }
}

fn max_pooled_chunks() -> usize {
    if crate::metal_residency::small_mac() { 4 } else { 8 }
}

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// Releases excess idle staging chunks on small Macs so unused shared staging
/// heaps can empty out and be pruned.
pub(crate) fn trim_staging_pool() {
    if !crate::metal_residency::small_mac() {
        return;
    }
    let excess: Vec<RawChunk> = {
        let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() <= 1 {
            return;
        }
        pool.drain(1..).collect()
    };
    let m = super::metal();
    for raw in excess {
        if let Some(metal) = m {
            metal.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

/// The staging pool as the stall diagnostic reads it: how many chunks are
/// free, what they hold, and how many the pool keeps, or `None` while a detile
/// holds it (the diagnostic must not wait for a lock to report a stall).
pub(crate) fn staging_pool() -> Option<(usize, usize, usize)> {
    let pool = FREE_CHUNKS.try_lock().ok()?;
    Some((pool.len(), pool.iter().map(|raw| raw.len).sum(), max_pooled_chunks()))
}

/// How many textures wait for a refresh (`VIEWED`), for the stall diagnostic,
/// or `None` while a detile holds the map.
pub(crate) fn viewed_count() -> Option<usize> {
    VIEWED.try_read().ok().map(|viewed| viewed.len())
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        let std_chunk = chunk_bytes();
        let size = if min_bytes <= std_chunk {
            if let Some(raw) = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop()
                && raw.len >= min_bytes
            {
                return Some(Self { raw: Some(raw) });
            }
            std_chunk
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
        let m = super::metal()?;
        if let Some(b) = m.new_buffer(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if raw.len == chunk_bytes() {
            let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max_pooled_chunks() {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take()
            && used > 0
        {
            self.done.push(chunk);
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done })
    }
}

/// mac: bytes of the textures larp's streamed-texture port fills itself
/// ([`external_texture_chain`]), counted apart from [`COPY_BYTES`]: they stand
/// for title memory the title no longer holds, so the copy cap does not
/// refuse them.
pub(crate) static EXTERNAL_BYTES: AtomicU64 = AtomicU64::new(0);

/// mac: a texture of `desc` for larp's streamed-texture port
/// (`crate::larp_mips`), holding title levels `from..` and filled by its own
/// uploads and copies. Made like a sampled copy but never refreshed from title
/// memory: it has no layout ([`MetalTexture::take_dirty_inner`] stops there),
/// and `name` (a handle, not an address) is its memory for the maps. `None`
/// where Metal has no texture of the description.
///
/// Level 0 of the texture is title level `from` — the levels a change brings,
/// and the headroom a cap allows ([`crate::larp_mips::chain_floor`]) — and it
/// holds title levels `loaded_from..` so far: a later change of the handle
/// uploads the levels it brings into this same texture
/// ([`MetalTexture::loaded_from`]) instead of making another one and copying
/// the levels it keeps (`MIX_LARP_MIPS_IN_PLACE`). `from` 0 is the whole
/// chain; `loaded_from` 0 is "nothing uploaded yet", which no view shifts.
pub(crate) fn external_texture_chain(
    name: usize,
    desc: &ResourceDesc,
    from: u32,
    loaded_from: u32,
) -> Option<MetalTexture> {
    external(name, desc, from, loaded_from)
}

/// mac: whether `desc` is a texture the GPU draws or writes into (a render
/// target, or one shaders write): made a target and never refreshed from
/// title memory.
pub(crate) fn gpu_target(desc: &ResourceDesc) -> bool {
    desc.flags & (RENDER_TARGET | UNORDERED) != 0
}

/// mac: a texture of `desc` for larp's streamed-texture port: title levels
/// `from..`, level 0 of the texture being title level `from`, with `first` as
/// the finest level uploaded into it so far.
fn external(name: usize, desc: &ResourceDesc, from: u32, first: u32) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = storage_pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    if samples != 1 || desc.flags & DEPTH_FLAG != 0 {
        return None;
    }
    // A texture the GPU draws or writes into (a phone's screen the title
    // renders its interface to): made a target, which mixVI never refreshes
    // from title memory either. Refused before, it showed black.
    let target = gpu_target(desc);
    let format = raw_format;
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    let mut usage = usage_for(desc) | if target && format::shader_writable(format) { 2 } else { 0 };
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let mips = crate::resource::mip_count(desc);
    if from >= mips {
        return None;
    }
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let level = |n: u32| (n >> from).max(1);
    let (width, height, tex_depth, levels) =
        (level(desc.width as u32), level(desc.height.max(1)), level(depth), mips - from);
    let (made, bytes) = m.texture_sized(TextureArgs {
        kind,
        format,
        width: u64::from(width),
        height: u64::from(height),
        depth: u64::from(tex_depth),
        layers: u64::from(layers),
        levels: u64::from(levels),
        samples: 1,
        usage,
        storage: 2,
        ..Default::default()
    })?;
    EXTERNAL_BYTES.fetch_add(bytes, Ordering::AcqRel);
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width,
        height,
        depth_or_layers: if desc.dimension == TEXTURE_3D { tex_depth } else { layers },
        mips: levels,
        samples: 1,
        target,
        gpu_written: AtomicBool::new(target),
        card: Mutex::new(crate::card_mips::Writes::default()),
        usage,
        memory: name,
        layout: None,
        spans: Vec::new(),
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(true),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        mip_viewed_frame: AtomicU64::new(crate::frame::current()),
        made_desc: None,
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        poll_changes: AtomicU32::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        material_polled: AtomicU64::new(u64::MAX),
        est_bytes: bytes,
        first_mip: from,
        loaded_from: AtomicU32::new(first),
        full_bytes: bytes,
        needed: AtomicBool::new(true),
        out: AtomicBool::new(false),
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        orig_swizzle: desc_swizzle(desc),
        deduped: AtomicBool::new(false),
        console_size: 0,
        skip_texcache: AtomicBool::new(true),
        false_dirty_streak: AtomicU8::new(0),
        next_dirty_check: AtomicU64::new(0),
        linear_parent: 0,
    })
}

impl MetalTexture {
    /// mac: its estimated GPU footprint, as the cache budgets count it.
    pub(crate) fn footprint_bytes(&self) -> u64 {
        self.est_bytes
    }
}

/// mac: what [`upload_externals`] uploads for one texture: `t` (an
/// [`external_texture_chain`] holding title levels `t.first_mip..`), its console
/// `layout`, its title memory `tiled` as laid out from its start (the levels
/// below `t.first_mip` may be absent) and its slices.
pub(crate) struct ExternalUpload<'a> {
    pub(crate) texture: &'a MetalTexture,
    pub(crate) layout: &'a mix_formats::texture::Layout,
    pub(crate) tiled: &'a [u8],
    pub(crate) slices: u32,
    /// The texture's own levels to upload, `[from, to)` (0 is its first).
    pub(crate) levels: (u32, u32),
    /// Where the upload got to: the piece the frames before this one left, and
    /// [`crate::larp_drain::At::default`] for a change not begun.
    pub(crate) at: crate::larp_drain::At,
}

/// mac: how far one texture's upload got: where the frame after this one starts
/// ([`crate::larp_drain::At`]), whether every one of its pieces went, and the
/// bytes detiled.
pub(crate) struct Progress {
    pub(crate) at: crate::larp_drain::At,
    /// The walk ended and needs no further drain.
    pub(crate) complete: bool,
    /// A piece could not be staged or detiled before the walk ended.
    pub(crate) failed: bool,
    pub(crate) bytes: u64,
}

/// One piece of one texture's change, staged and not yet detiled: the slice of
/// the drain's [`StagingBatch`] it took, what `Layout::detile` needs to fill it,
/// the `stream.upload` it asks for, and where the walk stands once it is in.
struct PieceJob {
    /// The [`ExternalUpload`] this piece belongs to, in `items`.
    change: usize,
    handle: Handle,
    offset: u64,
    /// The staged slice itself: `batch` owns it until `finish`.
    dst: usize,
    band_bytes: usize,
    lmip: u32,
    level: u32,
    slice: u32,
    row: u64,
    image: u64,
    /// The rows this piece is, when the level is a 2D subresource of one depth
    /// slice; `None` for a whole level, which `Layout::detile` takes whole.
    rows: Option<std::ops::Range<u32>>,
    origin: [u32; 3],
    size: [u32; 3],
    /// Where [`upload_one`]'s walk stands after it.
    end: crate::larp_drain::At,
}

/// mac: uploads each texture's levels, detiled, through one staging batch (a
/// batch per texture took a chunk per texture: a burst of thousands of small
/// loaded textures asked for tens of GB of staging), and no more than `room`
/// bytes of them (0 is none left): the frame after uploads the rest of the
/// change it stopped in, from the [`crate::larp_drain::At`] this returns.
/// Returns the staging to keep until the GPU has copied from it, how far each
/// texture got, and the bytes it detiled --- the texels staged, which is what
/// this call's time is spent on, for larp's drain line
/// (`larp_textures::drain`).
///
/// Detiling of a drain of more than one piece runs in parallel via `rayon` into
/// disjoint pre-allocated slices of the shared `StagingBatch`, cutting
/// `upload_job_ms` during streaming bursts on Apple Silicon. The walk itself
/// stays sequential, because how far it goes is what the room left and the
/// staging each piece takes decide, and the room is spent in piece order. So
/// this is three passes: stage in piece order, detile in parallel, upload in
/// piece order.
pub(crate) fn upload_externals(
    items: &[ExternalUpload<'_>],
    stream: &mut super::Stream,
    room: u64,
) -> (Option<Staging>, Vec<Progress>, u64) {
    let mut batch = StagingBatch::default();
    let mut jobs: Vec<PieceJob> = Vec::with_capacity(items.len() * 2);
    let mut left = room;
    // The drain's first change takes its piece whatever the room says: a change
    // always moves, and a burst whose room ran out on the frame before cannot
    // stall.
    let mut first = true;
    // How far each change's walk got as staged. A piece that does not detile
    // below pulls its change back to the piece before it, in the pass that
    // uploads.
    let mut staged: Vec<Progress> = Vec::with_capacity(items.len());
    for (change, item) in items.iter().enumerate() {
        let p = upload_one(item, &mut batch, &mut jobs, change, left, first);
        left = left.saturating_sub(p.bytes);
        first &= p.bytes == 0;
        staged.push(p);
    }

    let total_bytes: usize = jobs.iter().map(|job| job.band_bytes).sum();
    let detile = |job: &PieceJob| -> bool {
        let item = &items[job.change];
        // SAFETY: `batch.alloc` gave this job a unique, non-overlapping slice of
        // `band_bytes` that no other job holds and that lives until
        // `batch.finish()`.
        let linear = unsafe { std::slice::from_raw_parts_mut(job.dst as *mut u8, job.band_bytes) };
        let done = match &job.rows {
            Some(rows) => item.layout.detile_rows_band(
                item.tiled,
                job.lmip,
                job.slice,
                linear,
                job.row as usize,
                rows.clone(),
            ),
            None => item.layout.detile(item.tiled, job.lmip, job.slice, linear, job.row as usize, job.image as usize),
        };
        match done {
            Ok(()) => true,
            Err(e) => {
                tracing::debug!(?e, mip = job.lmip, slice = job.slice, "larp mips: a level not detiled");
                false
            }
        }
    };

    // A dedicated pool, isolated from the global one, so that detiling while
    // `larp_textures::STATE` is held can never deadlock against
    // `sync_ranges_parallel` workers on the global pool waiting for `STATE`.
    static EXT_DETILE_POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let outcomes: Vec<bool> = if jobs.len() >= 2 && total_bytes >= 65_536 {
        let pool = EXT_DETILE_POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .thread_name(|i| format!("mix detile {i}"))
                .build()
                .ok()
        });
        match pool.as_ref() {
            Some(pool) => pool.install(|| jobs.par_iter().map(detile).collect()),
            None => jobs.iter().map(detile).collect(),
        }
    } else {
        jobs.iter().map(detile).collect()
    };

    // Upload in piece order, one change at a time. A piece that did not detile
    // ends its change's walk at the piece before it, and the change is installed
    // with the levels that went.
    let mut progress: Vec<Progress> = Vec::with_capacity(items.len());
    let mut detiled = 0u64;
    let mut next = 0usize;
    for (change, item) in items.iter().enumerate() {
        let start = next;
        while next < jobs.len() && jobs[next].change == change {
            next += 1;
        }
        let mine = &jobs[start..next];
        let mut p = Progress { at: item.at, complete: true, failed: staged[change].failed, bytes: 0 };
        let mut last = None;
        let mut failed = false;
        for (job, &done) in mine.iter().zip(&outcomes[start..next]) {
            if !done {
                failed = true;
                break;
            }
            stream.upload(
                job.handle,
                job.offset,
                job.row,
                job.image,
                item.texture.handle,
                job.level,
                job.slice,
                job.origin,
                job.size,
            );
            p.bytes += job.band_bytes as u64;
            last = Some(job.end);
        }
        if failed {
            p.failed = true;
            // What it staged before the piece that did not detile is still
            // uploaded above; the room it took is not handed back, as the walk
            // had already spent it.
            p.at = last.unwrap_or(item.at);
        } else {
            p.at = staged[change].at;
            p.complete = staged[change].complete;
        }
        detiled += p.bytes;
        progress.push(p);
    }
    (batch.finish(), progress, detiled)
}

/// Stages the pieces of one texture's levels [`crate::larp_drain::take_pieces`]
/// lets this drain have, from `item.at` on, as [`PieceJob`]s for
/// [`upload_externals`] to detile and upload; how far it got, and the bytes it
/// staged. A piece is a band of rows of one level of one slice when the level
/// is a 2D subresource of one depth slice, and the whole level otherwise.
fn upload_one(
    item: &ExternalUpload<'_>,
    batch: &mut StagingBatch,
    jobs: &mut Vec<PieceJob>,
    change: usize,
    room: u64,
    first: bool,
) -> Progress {
    let (t, layout) = (item.texture, item.layout);
    let element = u64::from(layout.desc.element_bytes);
    let level = |n: u32, k: u32| (n >> k).max(1);
    let block_h = if format::compressed(t.format) { 4u32 } else { 1u32 };
    let levels = (item.levels.0, item.levels.1.min(t.mips));
    // What the cut needs of one of the texture's own levels.
    let geometry = |own: u32| {
        let lmip = t.first_mip + own;
        match layout.mips.get(lmip as usize) {
            Some(info) => crate::larp_drain::Level {
                rows: info.height,
                row_bytes: u64::from(info.width) * element,
                one_slice: layout.subresource_depth(lmip) == 1,
            },
            None => crate::larp_drain::Level { rows: 0, row_bytes: 0, one_slice: true },
        }
    };
    let pieces = crate::larp_drain::pieces(levels, item.slices, geometry);
    let taken = crate::larp_drain::take_pieces(&pieces, item.at, room, first);
    let mut at = item.at;
    let mut staged = 0u64;
    let mut complete = taken.end == pieces.len();
    let mut failed = false;
    for piece in &pieces[taken] {
        let lmip = t.first_mip + piece.level;
        let Some(info) = layout.mips.get(lmip as usize) else { break };
        let row = u64::from(info.width) * element;
        let depth = layout.subresource_depth(lmip);
        let mip_w = level(t.width, piece.level);
        let mip_h = level(t.height, piece.level);
        // A whole level: a volume's, whose row range `detile_rows_band` does not
        // make, or one whose rows are a piece of their own.
        let whole = piece.rows.start == 0 && piece.rows.end == info.height;
        let (image, size, origin, rows, band_bytes) = if whole {
            let image = row * u64::from(info.height);
            (image, [mip_w, mip_h, depth], [0; 3], None, (image * u64::from(depth)) as usize)
        } else {
            let bytes = piece.rows.len() * row as usize;
            let y_px = piece.rows.start.saturating_mul(block_h);
            let h_px = piece.rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
            if h_px == 0 || bytes == 0 {
                // Nothing of this band: the walk goes on from it, so it cannot be
                // the piece a frame stops at for ever.
                at = crate::larp_drain::At { slice: piece.slice, level: piece.level, row: piece.rows.end };
                continue;
            }
            (bytes as u64, [mip_w, h_px, 1], [0, y_px, 0], Some(piece.rows.clone()), bytes)
        };
        if band_bytes == 0 {
            at = crate::larp_drain::At { slice: piece.slice, level: piece.level, row: piece.rows.end };
            continue;
        }
        // The staging is not handed back where this piece's detile fails: that
        // happens in `upload_externals`' parallel pass, over slices other jobs
        // hold too, so the room stays spent.
        let Some((handle, offset, ptr, _saved)) = batch.alloc(band_bytes) else {
            // No staging for this piece. Finish the attempt and report the
            // failure so the caller can keep the currently displayed texture.
            complete = true;
            failed = true;
            break;
        };
        jobs.push(PieceJob {
            change,
            handle,
            offset,
            dst: ptr as usize,
            band_bytes,
            lmip,
            level: piece.level,
            slice: piece.slice,
            row,
            image,
            rows,
            origin,
            size,
            end: crate::larp_drain::At { slice: piece.slice, level: piece.level, row: piece.rows.end },
        });
        staged += band_bytes as u64;
        at = crate::larp_drain::At { slice: piece.slice, level: piece.level, row: piece.rows.end };
    }
    Progress { at, complete, failed, bytes: staged }
}

/// mac: copies, on the GPU, title levels `[from, mips)` of every slice from
/// `old` into `new` (both [`external_texture_chain`]s of one description): the
/// levels a change of a larp handle keeps.
pub(crate) fn copy_external_levels(old: &MetalTexture, new: &MetalTexture, from: u32, slices: u32, stream: &mut super::Stream) {
    let level = |n: u32, k: u32| (n >> k).max(1);
    let end = old.first_mip + old.mips;
    for title in from.max(old.first_mip).max(new.first_mip)..end.min(new.first_mip + new.mips) {
        let (src, dst) = (title - old.first_mip, title - new.first_mip);
        let depth = if old.kind == kind::THREE { level(old.depth_or_layers, src) } else { 1 };
        for slice in 0..slices {
            stream.copy_texture_region(
                (old.handle, src, slice),
                [0; 3],
                [level(old.width, src), level(old.height, src), depth],
                (new.handle, dst, slice),
                [0; 3],
                false,
            );
        }
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
}

#[cfg(test)]
impl Staging {
    /// The staged bytes as laid out, for tests that compare two detiles of the
    /// same title memory (a copy made again has the same texels).
    fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for c in &self._chunks {
            if let Some(raw) = c.raw.as_ref() {
                // SAFETY: our own staging memory, `raw.len` of it.
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(raw.at, raw.len) });
            }
        }
        out
    }
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Per subresource of `layout` (`mips` per array slice, starting at title mip
/// `first`; 3D textures have 1 slice), the byte span `[from, to)` in tiled
/// memory rounded out to tile alignment.
fn subresource_spans(layout: &mix_formats::texture::Layout, slices: u32, first: u32, mips: u32) -> Vec<(usize, usize)> {
    use mix_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, first + i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// The bytes on the GPU a copy of title mips `[first, ..)` of `layout` takes:
/// each level's padded rows, over `layers` slices (a 3D level holds its depth
/// slabs). Metal allocates each level of its own.
fn copy_bytes_from(layout: &mix_formats::texture::Layout, first: u32, layers: u32, mips: u32) -> u64 {
    use mix_formats::texture::Dimension;
    let element = u64::from(layout.desc.element_bytes.max(1));
    let mut total = 0u64;
    for mip in first..mips {
        let Some(m) = layout.mips.get(mip as usize) else { continue };
        let depth = if layout.desc.dimension == Dimension::Tex3d { u64::from(m.depth.max(1)) } else { 1 };
        total = total.saturating_add(u64::from(m.pitch.max(1)) * u64::from(m.rows.max(1)) * element * depth);
    }
    let slices = if layout.desc.dimension == Dimension::Tex3d { 1 } else { u64::from(layers.max(1)) };
    total.saturating_mul(slices).max(4096)
}

const HASH_PRIME: u64 = 0x0100_0000_01b3;

/// The four-lane mixer behind [`hash_bytes`], fed in pieces so a whole
/// texture is hashed without copying it into one buffer: a word's lane
/// follows its byte offset, so any split into pieces of a multiple of 32
/// bytes hashes as the single call would.
struct ByteHash {
    lanes: [u64; 4],
    nz: u64,
    /// Bytes of the last piece that did not fill a 32-byte block.
    tail: [u8; 32],
    filled: usize,
}

impl ByteHash {
    fn new() -> Self {
        Self {
            lanes: [0xcbf2_9ce4_8422_2325, 0xaf63_dc4c_8601_ec8c, 0x9e37_79b9_7f4a_7c15, 0x517c_c1b7_2722_0a95],
            nz: 0,
            tail: [0; 32],
            filled: 0,
        }
    }

    fn block(&mut self, b: &[u8]) {
        let w = [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
        ];
        self.nz |= w[0] | w[1] | w[2] | w[3];
        for (lane, word) in self.lanes.iter_mut().zip(w) {
            *lane = (*lane ^ word).wrapping_mul(HASH_PRIME);
        }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        if self.filled != 0 {
            let take = (32 - self.filled).min(bytes.len());
            self.tail[self.filled..self.filled + take].copy_from_slice(&bytes[..take]);
            self.filled += take;
            bytes = &bytes[take..];
            if self.filled < 32 {
                return;
            }
            let block = self.tail;
            self.block(&block);
            self.filled = 0;
        }
        let (blocks, rest) = bytes.as_chunks::<32>();
        for b in blocks {
            self.block(b);
        }
        self.tail[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// `1` if every byte fed was 0, else `(hash | 4)`.
    fn finish(self) -> u64 {
        let Self { lanes: [h0, h1, h2, h3], nz, tail, filled } = self;
        let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(HASH_PRIME) ^ h2.rotate_left(31))
            .wrapping_mul(HASH_PRIME)
            ^ h3.rotate_left(47);
        let mut nz = nz;
        let (words, rest) = tail[..filled].as_chunks::<8>();
        for c in words {
            let w = u64::from_le_bytes(*c);
            nz |= w;
            h = (h ^ w).wrapping_mul(HASH_PRIME);
        }
        for &b in rest {
            nz |= u64::from(b);
            h = (h ^ u64::from(b)).wrapping_mul(HASH_PRIME);
        }
        if nz == 0 { 1 } else { h | 4 }
    }
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 4)` (never 0 or 1).
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = ByteHash::new();
    hash.update(bytes);
    hash.finish()
}

/// Opt-in (`MIX_METAL_CLEAN_VERIFY=1`, off by default): fast-path
/// zero-page re-verification during Metal texture upload checks.
fn clean_verify_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_METAL_CLEAN_VERIFY");
        if on {
            tracing::info!("MIX_METAL_CLEAN_VERIFY=1: fast-path zero-page texture verification");
        }
        on
    })
}

#[inline]
fn verify_page_hash(bytes: &[u8], previous: u64, fast: bool) -> u64 {
    static ZERO: [u8; crate::watch::PAGE] = [0; crate::watch::PAGE];
    if fast && previous == 1 && ZERO.get(..bytes.len()) == Some(bytes) {
        return 1;
    }
    hash_bytes(bytes)
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

fn merge_read_spans(spans: &mut Vec<(usize, usize)>) {
    spans.sort_unstable();
    spans.dedup_by(|next, current| {
        if next.0 > current.1 {
            return false;
        }
        current.1 = current.1.max(next.1);
        true
    });
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        crate::host::copy_mapped(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, false);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            crate::host::copy_mapped(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, false);
            cursor = end;
        }
    }
}

/// Whether an untracked texture is a font or UI atlas small enough to hash
/// whole instead of sampling 256 spots. Sampling misses glyphs written between
/// sample offsets, leaving letters permanently missing (issue #37).
fn hash_whole_untracked(format: u64, len: usize) -> bool {
    matches!(format, mtl::A8_UNORM | mtl::R8_UNORM) && len <= (2 << 20)
}

/// Fault-safe full-buffer hash for small untracked font atlases.
/// Always reads through `crate::host::read_into` into a reusable 128 KiB
/// thread-local buffer so concurrent unmaps can never fault while minimizing
/// kernel read syscalls under Wine/Rosetta.
fn full_sum(at: usize, len: usize, sparse: bool) -> u64 {
    if len == 0 {
        return 1;
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0u8; 131_072]);
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        let mut any_read = false;
        let mut offset = 0usize;
        while offset < len {
            let chunk = (len - offset).min(buf.len());
            let readable = crate::host::read_into((at + offset) as *const u8, &mut buf[..chunk]);
            if !readable && !sparse {
                return 1;
            }
            any_read |= readable;
            if readable {
                let mut i = 0usize;
                while i + 8 <= chunk {
                    let word = u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
                    sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
                    i += 8;
                }
                if i < chunk {
                    let mut tail = [0u8; 8];
                    tail[..chunk - i].copy_from_slice(&buf[i..chunk]);
                    let word = u64::from_le_bytes(tail);
                    sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
                }
            } else {
                sum = (sum ^ 0xd1b5_4a32_d192_ed03).wrapping_mul(0x100_0000_01b3).rotate_left(5);
            }
            offset += chunk;
        }
        if any_read { sum | 1 } else { 1 }
    })
}

/// Check selected words of title memory without faulting on unmapped pages.
/// When polling sparse textures, incorporate holes and keep checking later
/// addresses. Use 1 if no sampled address was readable.
fn sampled_sum(at: usize, len: usize, sparse: bool) -> u64 {
    if len < 8 {
        let mut buf = [0u8; 8];
        if len == 0 || !crate::host::read_into(at as *const u8, &mut buf[..len]) {
            return 1;
        }
        return u64::from_le_bytes(buf) | 1;
    }
    // Sample at most 256 8-byte words directly from title memory instead of
    // copying up to 16 MiB into a scratch buffer on every untracked poll.
    let step = (len / 256).clamp(256, 65536);
    let mut sum = 0x9e37_79b9_7f4a_7c15u64;
    let mut word_bytes = [0u8; 8];
    let mut any_read = false;
    let limit = len - 8;
    let mut offset = 0usize;
    while offset <= limit {
        let readable = crate::host::read_into((at + offset) as *const u8, &mut word_bytes);
        if !readable && !sparse {
            return 1;
        }
        any_read |= readable;
        let word = if readable { u64::from_le_bytes(word_bytes) } else { 0xd1b5_4a32_d192_ed03 };
        sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        offset += step;
    }
    if any_read { sum | 1 } else { 1 }
}

/// The most one texture on the sampled checksum path may hold for the whole
/// content to be hashed instead of 256 probes (`MIX_METAL_FULL_SUM_MB`,
/// MiB; 0: probes only, a write between two of them is never uploaded).
fn full_sum_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mib = std::env::var("MIX_METAL_FULL_SUM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        tracing::info!(
            mib,
            "metal textures: untracked textures up to this size are checksummed whole \
             (MIX_METAL_FULL_SUM_MB)"
        );
        mib << 20
    })
}

/// Bytes read and hashed at a time by [`full_content_sum`].
const FULL_SUM_STEP: usize = 64 << 10;

/// Hash of every byte of `[at, at + len)` instead of 256 probes: what a glyph
/// written into a region no probe lands in needs ([`full_sum_bytes`]).
///
/// Pages that cannot be read count as zeros, as they do for an upload, and a
/// range nothing of which can be read is `1` like an all-zero one: a texture
/// whose pages arrive later then changes its sum when they do.
fn full_content_sum(at: usize, len: usize, sparse: bool) -> u64 {
    thread_local! {
        static PIECE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    let mut piece = PIECE.with(|b| b.take());
    if piece.len() < FULL_SUM_STEP.min(len.max(1)) {
        piece.resize(FULL_SUM_STEP.min(len.max(1)), 0);
    }
    let mut hash = ByteHash::new();
    let mut any_read = false;
    let mut off = 0usize;
    while off < len {
        let n = (len - off).min(piece.len());
        let readable = crate::host::read_into((at + off) as *const u8, &mut piece[..n]);
        any_read |= readable;
        if !readable {
            if !sparse {
                PIECE.with(|b| *b.borrow_mut() = piece);
                return 1;
            }
            // The kernel stops at the first page it cannot read, so read the
            // piece page by page and zero the holes it could not fill.
            const PAGE: usize = 4096;
            for (i, part) in piece[..n].chunks_mut(PAGE).enumerate() {
                let start = at + off + i * PAGE;
                if !crate::host::read_into(start as *const u8, part) {
                    part.fill(0);
                }
            }
        }
        hash.update(&piece[..n]);
        off += n;
    }
    PIECE.with(|b| *b.borrow_mut() = piece);
    let sum = hash.finish();
    if any_read { sum } else { 1 }
}

/// The checksum of memory no write watch covers: 256 probes ([`sampled_sum`]),
/// or the whole content when it fits [`full_sum_bytes`] and it is set.
fn untracked_sum(at: usize, len: usize, sparse: bool) -> u64 {
    let limit = full_sum_bytes();
    if limit != 0 && len <= limit {
        full_content_sum(at, len, sparse)
    } else {
        sampled_sum(at, len, sparse)
    }
}

impl MetalTexture {
    /// The levels `[start, start + count)` of a copy that a view of title
    /// levels `[level, level + levels)` shows: the same range for a copy of a
    /// whole chain, else shifted onto the levels it holds — the smaller mips
    /// a low-detail copy keeps (`first_mip`), or the levels uploaded so far
    /// into a handle's whole chain (`loaded_from`).
    fn copy_levels(&self, level: u32, levels: u32) -> (u32, u32) {
        crate::larp_mips::view_levels(level, levels, self.first_mip, self.loaded_from(), self.mips)
    }

    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // A low-detail copy keeps only the smaller mips: its level 0 is title
        // mip `first_mip`, so a view of finer levels starts at the finest one
        // it holds, and LOD 0 reads those texels rather than nothing (as a
        // view whose most detailed mip is that level reads them).
        let (level, levels) = self.copy_levels(level, levels);
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(level),
            levels: u64::from(levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(key, v);
        Some(v)
    }

    /// The texture and subresource range named by a converter heap entry.
    pub(crate) fn probe_view_key(&self, resource_id: u64) -> Option<ViewKey> {
        if resource_id == self.resource_id {
            let slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
            return Some((self.format, self.kind, self.first_mip(), self.mips, 0, slices, 0));
        }
        self.views.read().unwrap_or_else(|e| e.into_inner()).iter()
            .find_map(|(&key, view)| (view.resource_id == resource_id).then_some(key))
    }

    /// Lazily binds this depth/stencil texture to a shared compute-writable twin
    /// (pooled by `(kind, plane formats, width, height, layers, mips)`) so
    /// compute UAV writes of 16-bit/32-bit depth and 8-bit stencil can be
    /// converted cleanly without allocating hundreds of duplicate twins.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let key = SharedTwinKey {
                    kind: self.kind,
                    plane0_fmt: formats[0],
                    plane1_fmt: formats.get(1).copied().unwrap_or(0),
                    width: self.width,
                    height: self.height,
                    layers: self.depth_or_layers.max(1),
                    mips: self.mips.max(1),
                };
                if let Some(shared) = SHARED_DEPTH_TWINS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .and_then(|m| m.get(&key))
                    .and_then(Weak::upgrade)
                {
                    let planes = shared.planes.clone();
                    return Some(DepthTwin { shared, planes, is_u16, newer: AtomicU8::new(DEPTH) });
                }
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let (made, bytes) = m.texture_sized(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        // Route depth twin planes into `rt_heaps`, never `tex_heaps`.
                        exclusive: super::TEX_FLAG_RT_POOL,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        card: Mutex::new(crate::card_mips::Writes::default()),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        mip_viewed_frame: AtomicU64::new(crate::frame::current()),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        poll_changes: AtomicU32::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        material_polled: AtomicU64::new(u64::MAX),
                        est_bytes: bytes,
                        first_mip: 0,
                        loaded_from: AtomicU32::new(0),
                        full_bytes: bytes,
                        needed: AtomicBool::new(true),
                        out: AtomicBool::new(false),
                        views: RwLock::new(HashMap::new()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        orig_swizzle: 0,
                        deduped: AtomicBool::new(false),
                        console_size: 0,
                        skip_texcache: AtomicBool::new(false),
                        false_dirty_streak: AtomicU8::new(0),
                        next_dirty_check: AtomicU64::new(0),
                        linear_parent: 0,
                        made_desc: None,
                    }));
                }
                let shared = {
                    let mut guard = SHARED_DEPTH_TWINS.lock().unwrap_or_else(|e| e.into_inner());
                    let map = guard.get_or_insert_with(HashMap::new);
                    if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
                        existing
                    } else {
                        let s = Arc::new(SharedTwinPlanes { planes: planes.clone(), owner: Mutex::new(None) });
                        map.insert(key, Arc::downgrade(&s));
                        tracing::info!(
                            console = self.console_format,
                            format = self.format,
                            w = self.width,
                            h = self.height,
                            layers = self.depth_or_layers,
                            mips = self.mips,
                            is_u16,
                            planes = s.planes.len(),
                            "metal: created shared writable depth twin"
                        );
                        s
                    }
                };
                let planes = shared.planes.clone();
                Some(DepthTwin { shared, planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    /// Identity pointer of the shared twin plane set, if a twin was created.
    pub(crate) fn depth_twin_shared_ptr(&self) -> Option<usize> {
        self.twin.get().and_then(Option::as_ref).map(|t| Arc::as_ptr(&t.shared) as usize)
    }

    /// Ensures `self` owns its shared twin planes before using them on `TWIN`
    /// in submission order: if another depth texture `prev` currently owns the
    /// shared planes with `newer == TWIN`, flushes `prev` back to its depth
    /// texture first and downgrades `prev.newer` to `DEPTH`; if `self` thought
    /// `BOTH` while another texture held the shared planes, downgrades `self`
    /// to `DEPTH` so `twin_submitted` loads `self` into the shared planes.
    pub(crate) fn prepare_shared_twin(self: &Arc<Self>, claim_twin: bool, stream: &mut Stream) {
        if !claim_twin {
            return;
        }
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return;
        };
        let mut owner = twin.shared.owner.lock().unwrap_or_else(|e| e.into_inner());
        let same = owner.as_ref().and_then(Weak::upgrade).is_some_and(|prev| Arc::ptr_eq(&prev, self));
        if same {
            return;
        }
        if let Some(prev) = owner.as_ref().and_then(Weak::upgrade)
            && let Some(prev_newer) = prev.twin_newer()
        {
            let state = prev_newer.load(Ordering::Relaxed);
            if state == TWIN {
                prev.record_twin_sync(true, stream);
                stream.barrier();
            }
            if state == TWIN || state == BOTH {
                prev_newer.store(DEPTH, Ordering::Relaxed);
            }
        }
        // `shared` did not hold `self`'s contents, so `self` cannot be `BOTH`.
        if twin.newer.load(Ordering::Relaxed) == BOTH {
            twin.newer.store(DEPTH, Ordering::Relaxed);
        }
        *owner = Some(Arc::downgrade(self));
    }

    /// Updates end-of-segment ownership of `shared` to `self` without emitting
    /// a prelude sync (used when `self` took over the shared twin mid-segment).
    pub(crate) fn set_shared_twin_owner(self: &Arc<Self>) {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return;
        };
        let mut owner = twin.shared.owner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = owner.as_ref().and_then(Weak::upgrade)
            && !Arc::ptr_eq(&prev, self)
            && let Some(prev_newer) = prev.twin_newer()
            && prev_newer.load(Ordering::Relaxed) == BOTH
        {
            prev_newer.store(DEPTH, Ordering::Relaxed);
        }
        *owner = Some(Arc::downgrade(self));
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    /// Byte range `[start, end)` in title memory actually read by this copy:
    /// for low-detail copies (`first_mip > 0`), only the kept tail mips rather
    /// than the unused (and often unmapped) top mips.
    fn track_range(&self, len: usize) -> (usize, usize) {
        if self.first_mip != 0 && !self.spans.is_empty() {
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for &(a, b) in &self.spans {
                lo = lo.min(a);
                hi = hi.max(b);
            }
            if lo < hi && hi <= len {
                return (self.memory + lo, self.memory + hi);
            }
        }
        (self.memory, self.memory + len)
    }

    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 | REPORTED_TRACKING => return true,
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let (start, end) = self.track_range(layout.size as usize);
        static REPORTS: OnceLock<bool> = OnceLock::new();
        let reported = *REPORTS.get_or_init(|| {
            let active = crate::switch::on("MIX_METAL_REPORTED_TEXTURE_WRITES") && !crate::watch::fault_tracking();
            if active {
                tracing::info!("MIX_METAL_REPORTED_TEXTURE_WRITES=1: consume streamed texture reports without guarding pages");
            }
            active
        });
        let len = end.saturating_sub(start);
        let made = if reported {
            crate::watch::track_reported_texture(start, len)
        } else {
            crate::watch::track(start, len, true)
        }.filter(|t| t.untracked(start, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return matches!(st, 1 | REPORTED_TRACKING);
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(if reported { REPORTED_TRACKING } else { 1 }, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                note_untracked(self, start, end);
                false
            }
        }
    }

    /// Drops this texture's write-watch tracker (called outside `VIEWED` / descriptor locks).
    fn detach_tracked(&self) {
        let old = {
            let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
            if matches!(self.tracked_state.load(Ordering::Relaxed), 1 | REPORTED_TRACKING) {
                self.tracked_state.store(0, Ordering::Release);
            }
            g.take()
        };
        drop(old);
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        if !self.gpu_written.swap(true, Ordering::Relaxed) {
            gputrace::mark(self, "gpu-written", format_args!("first GPU write, tried before={}", self.tried.load(Ordering::Relaxed)));
        }
        self.tried.store(true, Ordering::Relaxed);
        trace_phone_surface(self, "gpu-copy-destination");
    }

    /// The GPU wrote subresource `level` of array slice `slice` of it (a copy
    /// into it). With `MIX_CARD_MIPS_TRACK` the other subresources are
    /// still title memory's and are uploaded again when that memory changes
    /// ([`crate::card_mips`]); without it this is [`gpu_wrote`] for the whole
    /// texture, as before.
    ///
    /// [`gpu_wrote`]: MetalTexture::gpu_wrote
    pub(crate) fn gpu_wrote_sub(&self, level: u32, slice: u32) {
        let slices = if self.kind == 7 { 1 } else { self.depth_or_layers.max(1) };
        let subresources = self.mips.max(1).saturating_mul(slices);
        let sub = crate::card_mips::subresource(level, slice, self.mips.max(1));
        let (was, partly) = {
            let mut writes = self.card.lock().unwrap_or_else(|e| e.into_inner());
            let was = writes.partly();
            writes.note(sub, subresources);
            (was, writes.partly())
        };
        if partly && !was {
            crate::card_mips::became_partly(|| {
                format!(
                    "{}x{} mips {} slices {} (obj={:#x}, subresource {sub})",
                    self.width, self.height, self.mips, slices, self.handle
                )
            });
        }
        self.gpu_wrote();
    }

    /// Whether the card wrote some of this copy's subresources and not all
    /// (`MIX_CARD_MIPS_TRACK`): the rest is still title memory's.
    fn card_partly(&self) -> bool {
        crate::card_mips::on()
            && self
                .card
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .partly()
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(None, tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], passing the `Arc<MetalTexture>` so lazy SSD cache
    /// verification can trigger an automatic fresh re-detile on mismatch.
    #[cfg(test)]
    pub(crate) fn refresh_arc(self: &Arc<Self>, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(Some(self), tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(None, tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    /// The bytes of title memory this texture's copy covers (0: no layout):
    /// what a frame's upload budget charges for it
    /// (`MIX_METAL_UPLOAD_MB`).
    fn copy_bytes(&self) -> u64 {
        self.layout.as_ref().map_or(0, |layout| layout.size)
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<DirtyTake> {
        // The card wrote it: what it holds is the card's. With
        // `MIX_CARD_MIPS_TRACK` only the subresources it wrote are
        // (`card_partly`), and the rest is still uploaded from title memory.
        if self.target || (self.gpu_written.load(Ordering::Relaxed) && !self.card_partly()) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let len = layout.size as usize;
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == mix_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips;
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let (track_start, track_end) = self.track_range(len);
        let mut watched_work = None;
        if self.ensure_tracked() {
            let reported = self.tracked_state.load(Ordering::Acquire) == REPORTED_TRACKING;
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let t = g.as_ref()?;
            if !tried || mip_needed || !t.clean() {
                let (copy, zero) = t.take_split(track_start, track_end);
                if copy.is_empty() && zero.is_empty() && !mip_needed && (tried || reported) {
                    return None;
                }
                watched_work = Some((copy, zero, 0));
            } else if !reported {
                return None;
            }
        }
        let is_tracked = watched_work.is_some();
        let (copy, zero, sum) = if let Some(work) = watched_work {
            work
        } else {
            static SPARSE: OnceLock<bool> = OnceLock::new();
            let sparse = *SPARSE.get_or_init(|| crate::switch::on("MIX_METAL_SPARSE_TEXTURE_SUM"));
            let track_len = track_end.saturating_sub(track_start);
            let sum = if hash_whole_untracked(self.format, track_len) {
                // Stagger re-hashing of already-uploaded font atlases across 8 frames
                // so newly rasterized glyphs appear promptly with minimal syscall overhead.
                if tried && !mip_needed && (crate::frame::current().wrapping_add(self.memory as u64) & 7) != 0 {
                    return None;
                }
                full_sum(track_start, track_len, sparse)
            } else {
                // 256 sparse probes, unless `MIX_METAL_FULL_SUM_MB` says this texture is
                // small enough to hash whole, so a write that lands between two probes
                // is not missed and gets uploaded.
                untracked_sum(track_start, track_len, sparse)
            };
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            if tried {
                note_poll_change(self, track_end.saturating_sub(track_start));
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        let started = crate::texcache_stats::detile_start();
        self.detile_dirty_inner(Some(&dw.tex), dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch);
        // The title bytes this detile read: its copy spans, which is what the
        // CPU turned from tiled memory into a texture's rows.
        crate::texcache_stats::detiled(started, dw.copy.iter().map(|&(a, b)| (b - a) as u64).sum());
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        tex_arc: Option<&Arc<MetalTexture>>,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == mix_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips;
        let lmips = layout.mips.len() as u32;
        let first = self.first_mip.min(lmips.saturating_sub(1));
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        // The finest mip the plan below took as viewed (tracked memory).
        let mut planned_from = 0u32;
        static CLEAR_UNMAPPED: OnceLock<bool> = OnceLock::new();
        let clear_unmapped = is_tracked && *CLEAR_UNMAPPED.get_or_init(|| {
            crate::switch::on("MIX_METAL_CLEAR_UNMAPPED_MIPS")
        });
        // A checksum of 1 can mean all probes missed, even if some pages are
        // readable. On this path, inspect actual subresource bytes before using
        // the cache or declaring that the GPU already contains zero blocks.
        static CLEAR_UNTRACKED: OnceLock<bool> = OnceLock::new();
        let sparse_untracked = !is_tracked && sum == 1 && !crate::texture::committed(memory as *const u8, len);
        let read_sparse = sparse_untracked && *CLEAR_UNTRACKED.get_or_init(|| {
            crate::switch::on("MIX_METAL_CLEAR_UNTRACKED_MIPS")
        });
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() && (!clear_unmapped || zero.is_empty()) {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let min_mip = {
                let v = self.min_viewed_mip.load(Ordering::Acquire);
                if v == u8::MAX || u32::from(v) >= lmips { 0 } else { u32::from(v) }
            };
            planned_from = min_mip;
            // On re-uploads, hash each touched 64 KiB page slice belonging to this
            // texture first so false-dirty, shared-page and unchanged re-faults
            // skip detiling and GPU blits altogether.
            let real_changed: Vec<(usize, usize)> = if tried {
                let mut dirty_pis: Vec<usize> = Vec::new();
                for &(f, e) in copy.iter().chain(zero) {
                    let lo = f.max(memory) / page;
                    let hi = e.min(memory + len).div_ceil(page);
                    for p in lo..hi {
                        if p >= first_page && p - first_page < num_pages {
                            dirty_pis.push(p - first_page);
                        }
                    }
                }
                dirty_pis.sort_unstable();
                dirty_pis.dedup();
                if !dirty_pis.is_empty() {
                    let fast_verify = clean_verify_on();
                    ensure_tiled(&mut tiled_vec);
                    let tiled = &mut tiled_vec[..len];
                    for pi in dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) {
                            1
                        } else {
                            crate::host::copy_mapped(
                                tiled[off_lo..off_hi].as_mut_ptr(),
                                (memory + off_lo) as *const u8,
                                off_hi - off_lo,
                                false,
                            );
                            verify_page_hash(&tiled[off_lo..off_hi], st.page_hashes[pi], fast_verify)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let lmip = first + mip;
                if lmip < min_mip || lmip >= lmips {
                    // `MIX_METAL_TEXTURE_VIEWED_MIP_FIX=1`: a mip no view
                    // names is skipped, but the pages taken for it count as
                    // seen from here on. One uploaded all the same (a
                    // material poll uploads every mip) would keep its old
                    // texels when a view names it later: no page of it is
                    // changed any more. Forgetting its upload has it staged
                    // whole then.
                    if lmip < lmips && st.hashes[sub] != 0 && verify::viewed_mip_fix() {
                        let (a, b) = span(sub);
                        if overlaps(&real_changed, a, b) {
                            st.hashes[sub] = 0;
                        }
                    }
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        // A newly allocated heap texture can still contain the previous
                        // occupant's bytes. Initialize the GPU mip before recording it
                        // as zero, including when only some mips have arrived.
                        if clear_unmapped {
                            let info = &layout.mips[lmip as usize];
                            let row = u64::from(info.width) * u64::from(layout.desc.element_bytes);
                            let block_h = if format::compressed(self.format) { 4 } else { 1 };
                            let cmd = UploadCmd {
                                buf: 0, offset: 0, row, image: row * u64::from(info.height),
                                tex: self.handle, mip, slice, origin: [0; 3],
                                size: [(self.width >> mip).max(1), (self.height >> mip).max(1), layout.subresource_depth(lmip)],
                            };
                            if !zero_upload(cmd, block_h, cmds, batch) {
                                self.needs_mip_upload.store(true, Ordering::Release);
                                continue;
                            }
                            static CLEARS: AtomicU64 = AtomicU64::new(0);
                            let count = CLEARS.fetch_add(1, Ordering::Relaxed) + 1;
                            if count.is_power_of_two() {
                                tracing::info!(count, "metal: cleared initially unmapped texture mip");
                            }
                        }
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(lmip);
                let info = &layout.mips[lmip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(lmip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sparse_untracked && !read_sparse {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            for sub in 0..sub_count {
                plan.push((sub, None));
            }
        }
        // `MIX_CARD_MIPS_TRACK` (`crate::card_mips`): the subresources the
        // card wrote keep the card's contents, and the ones it did not write are
        // taken from title memory as any title texture's are, so a streamer
        // that copies some mips on the card and writes the others into title
        // memory finds those again instead of the zeros the copy left.
        let card = self.card.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let card_on = crate::card_mips::on() && card.partly();
        let mut card_skipped = 0u64;
        if card_on {
            let title_sub = |sub: usize| {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                crate::card_mips::subresource(first + mip, slice, lmips)
            };
            plan.retain(|&(sub, _)| {
                let take = crate::card_mips::from_memory(true, &card, title_sub(sub));
                card_skipped += u64::from(!take);
                take
            });
            first_upload_subs.retain(|&sub| crate::card_mips::from_memory(true, &card, title_sub(sub)));
            let mut planned: Vec<usize> = plan.iter().map(|&(sub, _)| sub).collect();
            planned.sort_unstable();
            planned.dedup();
            crate::card_mips::uploaded(planned.len() as u64, card_skipped, || {
                format!(
                    "{}x{} mips {} slices {} (obj={:#x}, the card wrote {} subresources)",
                    self.width, self.height, self.mips, slices, self.handle,
                    card.named().len()
                )
            });
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
                if changed_pages.is_empty() {
                    let prev = self.false_dirty_streak.load(Ordering::Relaxed);
                    let next = prev.saturating_add(1).min(8);
                    self.false_dirty_streak.store(next, Ordering::Relaxed);
                    if next >= 2 {
                        self.next_dirty_check.store(crate::frame::current().saturating_add(16), Ordering::Relaxed);
                    }
                } else {
                    self.false_dirty_streak.store(0, Ordering::Relaxed);
                    self.next_dirty_check.store(0, Ordering::Relaxed);
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.viewed_since_plan(planned_from);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            TILED.with(|buf| {
                let mut slot = buf.borrow_mut();
                if tiled_vec.capacity() > slot.capacity() {
                    *slot = tiled_vec;
                }
            });
            return;
        }
        self.false_dirty_streak.store(0, Ordering::Relaxed);
        self.next_dirty_check.store(0, Ordering::Relaxed);
        let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
        trace_phone_surface(self, "cpu-upload-plan");
        // SSD-backed unscrambled texture cache fast path (`MIX_METAL_TEXCACHE`):
        // on first upload of full subresources, compute a cheap sample hash (<1 us)
        // and check the clean-page mmapped on-disk cache before copying tiled memory
        // or running CPU detiling.
        let mut cache_write: Option<(Arc<super::texcache::TexCache>, super::texcache::CacheKey, u64)> = None;
        let full_sub_plan = !tried && plan.iter().all(|(_, b)| b.is_none());
        if full_sub_plan && !read_sparse
            && let Some(tc) = super::texcache::get()
            && len >= tc.min_bytes()
        {
            let bypass = self.skip_texcache.swap(false, Ordering::AcqRel);
            let layout_fp = super::texcache::layout_fingerprint(layout, slices);
            let fast_hash = super::texcache::sample_hash_memory(layout_fp, memory, len, &st.unmapped);
            let key = super::texcache::CacheKey { layout_fp, fast_hash };
            let mut served = false;
            if !bypass && let Some(hit) = tc.lookup(key, len) {
                let inline_ok = if super::texcache::should_verify_inline(len) {
                    let mut vbuf = vec![0u8; len.min(64 << 10)];
                    match super::texcache::full_hash_title_memory(memory, len, &st.unmapped, &mut vbuf) {
                        Some(actual) if actual != hit.full_hash => {
                            tc.remove_stale(key, &hit.path);
                            false
                        }
                        _ => true,
                    }
                } else {
                    true
                };
                if inline_ok {
                    let element = layout.desc.element_bytes;
                    let level = |n: u32, mip: u32| (n >> mip).max(1);
                    // Validate that every planned subresource exists in the mapped file.
                    let mut resolved_subs = Vec::with_capacity(plan.len());
                    let mut all_valid = true;
                    for &(sub, _) in &plan {
                        let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                        let lmip = first + mip;
                        let info = &layout.mips[lmip as usize];
                        let row = u64::from(info.width) * u64::from(element);
                        let image = row * u64::from(info.height);
                        let depth = layout.subresource_depth(lmip);
                        let sub_bytes = (image * u64::from(depth)) as usize;
                        if let Some(se) = hit.find_sub(slice, lmip)
                            && u64::from(se.row_bytes) == row
                            && (se.data_len == 0 || se.data_len == sub_bytes as u64)
                        {
                            resolved_subs.push((sub, slice, mip, row, image, depth, sub_bytes, se));
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid {
                        let mut hit_bytes = 0u64;
                        let mut alloc_ok = true;
                        let cmds_before = cmds.len();
                        for &(sub, slice, mip, row, image, depth, sub_bytes, se) in &resolved_subs {
                            if se.data_len == 0 {
                                if zero_mips()
                                    && !zero_upload(UploadCmd {
                                        buf: 0, offset: 0, row, image, tex: self.handle, mip, slice,
                                        origin: [0; 3], size: [level(self.width, mip), level(self.height, mip), depth],
                                    }, block_h, cmds, batch)
                                {
                                    alloc_ok = false;
                                    break;
                                }
                                st.hashes[sub] = 1;
                                continue;
                            }
                            let Some(src) = hit.sub_bytes(se) else {
                                alloc_ok = false;
                                break;
                            };
                            let Some((handle, offset, ptr, _)) = batch.alloc(sub_bytes) else {
                                alloc_ok = false;
                                break;
                            };
                            // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, sub_bytes) };
                            cmds.push(UploadCmd {
                                buf: handle,
                                offset,
                                row,
                                image,
                                tex: self.handle,
                                mip,
                                slice,
                                origin: [0; 3],
                                size: [level(self.width, mip), level(self.height, mip), depth],
                            });
                            st.hashes[sub] = 2;
                            hit_bytes = hit_bytes.saturating_add(sub_bytes as u64);
                        }
                        if alloc_ok {
                            if !super::texcache::should_verify_inline(len)
                                && let Some(arc) = tex_arc
                            {
                                tc.enqueue_verify(
                                    Arc::downgrade(arc),
                                    key,
                                    hit.path.clone(),
                                    memory,
                                    len,
                                    st.unmapped.clone(),
                                    hit.full_hash,
                                );
                            }
                            tc.note_hit(hit_bytes);
                            #[cfg(test)]
                            if hit_bytes != 0 {
                                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
                            }
                            served = true;
                        } else {
                            cmds.truncate(cmds_before);
                        }
                    }
                }
            }
            if served {
                self.tried.store(true, Ordering::Relaxed);
                self.sum.store(sum, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            if !bypass {
                tc.note_miss();
            }
            cache_write = Some((tc, key, layout_fp));
        }

        ensure_tiled(&mut tiled_vec);
        {
            let tiled = &mut tiled_vec[..len];
            // Read only the tiled bytes actually needed by the plan.
            let spans = plan.iter().filter_map(|(sub, band)| {
                let (a, b) = match band {
                    Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                    None => span(*sub),
                };
                (a < b).then_some((a, b))
            });
            static MERGE_READS: OnceLock<bool> = OnceLock::new();
            let mut read_spans = Vec::new();
            if *MERGE_READS.get_or_init(|| crate::switch::on("MIX_METAL_MERGE_TEXTURE_UPLOAD_READS")) {
                read_spans.extend(spans);
                merge_read_spans(&mut read_spans);
            } else {
                for span in spans {
                    if !read_spans.contains(&span) {
                        read_spans.push(span);
                    }
                }
            }
            for (a, b) in read_spans {
                read_span(tiled, memory, a, b, &st.unmapped);
            }
            let element = layout.desc.element_bytes;
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            // No staging memory for a subresource (or for the ones planned
            // after it, which the loop then leaves).
            let mut staging_failed = false;
            let total_full_subs = slices.saturating_mul(lmips) as usize;
            let collect_for_cache = cache_write.is_some()
                && first == 0
                && full_sub_plan
                && plan.len() == total_full_subs;
            let mut write_subs: Vec<super::texcache::WriteSub> = if collect_for_cache {
                Vec::with_capacity(total_full_subs)
            } else {
                Vec::new()
            };
            let clear_zero = read_sparse || zero_mips();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let lmip = first + mip;
                let info = &layout.mips[lmip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(lmip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            verify::failed(true);
                            staging_failed = true;
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        #[cfg(test)]
                        TEST_DETILES.fetch_add(1, Ordering::Relaxed);
                        if let Err(e) = layout.detile_rows_band(tiled, lmip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip = lmip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            verify::failed(false);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                let hash = hash_bytes(&tiled[a..b]);
                if tried && st.hashes[sub] != 2 && st.hashes[sub] == hash {
                    continue;
                }
                if hash == 1 && (!tried || clear_zero) {
                    // A pooled texture can retain the previous allocation's blocks.
                    if clear_zero {
                        if !zero_upload(UploadCmd {
                            buf: 0, offset: 0, row, image, tex: self.handle, mip, slice,
                            origin: [0; 3], size: [mip_w, mip_h, depth],
                        }, block_h, cmds, batch) {
                            verify::failed(true);
                            failed_subs.push(sub);
                            self.needs_mip_upload.store(true, Ordering::Release);
                            continue;
                        }
                        uploaded_any = true;
                        if read_sparse {
                            static CLEARED: AtomicU64 = AtomicU64::new(0);
                            let count = CLEARED.fetch_add(1, Ordering::Relaxed) + 1;
                            if count.is_power_of_two() {
                                tracing::debug!(target: "mix_gpu::sparse_mips", count, "metal: cleared untracked sparse texture mip");
                            }
                        }
                    }
                    st.hashes[sub] = 1;
                    if collect_for_cache {
                        write_subs.push(super::texcache::WriteSub {
                            slice,
                            lmip,
                            row_bytes: row as u32,
                            linear: Vec::new(),
                        });
                    }
                    continue;
                }
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    verify::failed(true);
                    staging_failed = true;
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                #[cfg(test)]
                TEST_DETILES.fetch_add(1, Ordering::Relaxed);
                let detile_res = if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Split large 2D frames (e.g. 1920x1088 video textures) across rayon workers.
                    let band_rows = (info.height.div_ceil(4) + 1) & !1;
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, lmip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, lmip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip = lmip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    verify::failed(false);
                    failed_subs.push(sub);
                    continue;
                }
                if collect_for_cache {
                    write_subs.push(super::texcache::WriteSub {
                        slice,
                        lmip,
                        row_bytes: row as u32,
                        linear: linear.to_vec(),
                    });
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if failed_subs.is_empty()
                && let Some((tc, _, layout_fp)) = cache_write
            {
                if collect_for_cache && write_subs.len() == total_full_subs && tc.can_queue(len) {
                    let mut full_tiled = vec![0u8; len];
                    read_span(&mut full_tiled, memory, 0, len, &st.unmapped);
                    let fast_hash = super::texcache::sample_hash_slice(layout_fp, &full_tiled);
                    let key = super::texcache::CacheKey { layout_fp, fast_hash };
                    tc.enqueue_write(key, full_tiled, write_subs);
                } else if first > 0 && self.needed.load(Ordering::Relaxed) && tc.can_queue(len) {
                    // Pre-detile full mip chain off-thread so upgrading this
                    // low-detail copy later hits SSD mmap with zero detiling.
                    let mut full_tiled = vec![0u8; len];
                    read_span(&mut full_tiled, memory, 0, len, &st.unmapped);
                    let fast_hash = super::texcache::sample_hash_slice(layout_fp, &full_tiled);
                    tc.enqueue_prewarm(layout.clone(), slices, layout_fp, fast_hash, full_tiled);
                }
            }
            if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                // With the retry, none: the subresources the loop left when
                // staging ran out are not in `failed_subs`, and a page counted
                // as uploaded would not plan them again.
                let retry = staging_failed && verify::retry_failed();
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = retry || failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            // `MIX_METAL_TEXTURE_RETRY_FAILED=1`: the copy is marked tried
            // below and its pages were taken, so without this nothing looks at
            // it again until the title writes its memory once more: a texture
            // streamed in once keeps the mips that found no staging memory
            // unwritten (whatever the pooled Metal texture held) for good.
            // Asked again as a newly viewed mip is, at the next check, with
            // the pages this check took put back.
            if staging_failed && verify::retry_failed() {
                self.needs_mip_upload.store(true, Ordering::Release);
                if is_tracked {
                    let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(t) = g.as_ref() {
                        t.retry(copy);
                        t.retry(zero);
                    }
                }
            }
            if uploaded_any {
                verify::uploaded(self);
                gputrace::ev(self, "cpu-upload", format_args!("title memory uploaded, first upload={} from mip {}", !tried, self.min_viewed_mip.load(Ordering::Relaxed)));
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
        self.tried.store(true, Ordering::Relaxed);
        self.viewed_since_plan(planned_from);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
    }

    /// `MIX_METAL_TEXTURE_VIEWED_MIP_FIX=1`: a view that named a finer mip
    /// while the first upload was being staged asked for nothing
    /// ([`note_viewed_mip`] queues an upload only for a copy already tried),
    /// and the upload had planned from the coarser mip: the finer ones would
    /// stay unwritten until the title writes the memory again. Called once
    /// the copy counts as tried (a view from then on queues its own).
    fn viewed_since_plan(&self, planned_from: u32) {
        if planned_from != 0
            && u32::from(self.min_viewed_mip.load(Ordering::Acquire)) < planned_from
            && verify::viewed_mip_fix()
        {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MIX_METAL_SAFE_RETIRE`: a retired heap target's space goes back
    /// now (the switch off, unchanged), or only once the submission that may
    /// still read it has finished (on). A texture that is no target never
    /// gives any back. No GPU needed: this is the decision alone.
    #[test]
    fn a_retired_targets_space_waits_for_its_submission_only_when_asked() {
        assert_eq!(release_timing(false, true, true), Release::Never);
        assert_eq!(release_timing(false, false, true), Release::Never);
        assert_eq!(release_timing(false, false, false), Release::Never);
        // The switch off: as before, at once, finished or not.
        assert_eq!(release_timing(true, false, false), Release::Now);
        assert_eq!(release_timing(true, true, false), Release::Now);
        // The switch on: at once when nothing can still be reading it.
        assert_eq!(release_timing(true, true, true), Release::Now);
        // The switch on, work in flight: not until that work is done.
        assert_eq!(release_timing(true, false, true), Release::OnCompletion);
    }

    #[test]
    fn low_mip_heap_retires_without_disturbing_a_full_copy() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED low_mip_heap_retires_without_disturbing_a_full_copy: no Metal bridge");
            return;
        };
        const SIDE: u32 = 64;
        const ROW: u64 = SIDE as u64 * 4;
        const BYTES: u64 = ROW * SIDE as u64;
        let make = |pool| m.texture(TextureArgs {
            kind: kind::TWO, format: mtl::RGBA8_UNORM, width: SIDE.into(), height: SIDE.into(),
            usage: 1, storage: 2, exclusive: pool, ..Default::default()
        }).expect("private sampled texture");
        let full = make(0);
        let before = m.residency();
        let low = make(super::super::bridge::TEX_FLAG_LOW_MIP_POOL);
        let after = m.residency();
        assert_eq!(after.heaps, before.heaps + 1, "the copies use separate heaps");
        assert!(after.copy_heap_bytes > before.copy_heap_bytes);
        let buffer = m.new_buffer((3 * BYTES) as usize).unwrap();
        // SAFETY: this test owns the shared buffer and has not submitted any GPU work.
        unsafe { (buffer.cpu as *mut u8).write_bytes(0x6d, BYTES as usize) };
        let size = [SIDE, SIDE, 1];
        let errors = m.errors();
        let mut stream = Stream::default();
        for texture in [full.handle, low.handle] {
            stream.upload(buffer.handle, 0, ROW, BYTES, texture, 0, 0, [0; 3], size);
        }
        stream.barrier();
        stream.download(low.handle, 0, 0, [0; 3], size, buffer.handle, BYTES, ROW, BYTES);
        let serial = m.submit(&mut stream).unwrap();
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        m.release(low.handle);
        let pruned = m.residency();
        assert_eq!(pruned.heaps, before.heaps, "the empty reduced-mip heap was pruned");
        assert_eq!(pruned.copy_heap_bytes, before.copy_heap_bytes);

        let mut stream = Stream::default();
        stream.download(full.handle, 0, 0, [0; 3], size, buffer.handle, 2 * BYTES, ROW, BYTES);
        let serial = m.submit(&mut stream).unwrap();
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        // SAFETY: the GPU has completed both downloads into the shared buffer.
        let pixels = unsafe {
            std::slice::from_raw_parts((buffer.cpu + BYTES as usize) as *const u8, (2 * BYTES) as usize)
        };
        assert!(pixels.iter().all(|&byte| byte == 0x6d));
        m.release(full.handle);
        m.release(buffer.handle);
    }

    #[test]
    fn upload_spans_merge_overlap_and_adjacency_without_reading_gaps() {
        let mut spans = vec![(16, 24), (40, 48), (8, 12), (8, 14), (11, 16), (42, 46), (50, 56)];
        merge_read_spans(&mut spans);
        assert_eq!(spans, vec![(8, 24), (40, 48), (50, 56)]);
    }

    #[test]
    fn the_copy_pool_holds_a_quarter_of_the_cap_up_to_256_mib_unless_told_otherwise() {
        // A small Mac's 2,304 MiB cap and a large one's 3 GiB both take the
        // 256 MiB ceiling; a cap under 1 GiB takes its quarter.
        assert_eq!(copy_pool_watermarks(2304 << 20, None), (256 << 20, 64 << 20));
        assert_eq!(copy_pool_watermarks(3 << 30, None), (256 << 20, 64 << 20));
        assert_eq!(copy_pool_watermarks(512 << 20, None), (128 << 20, 32 << 20));
        // The switch says how much an unreferenced copy may hold, and the sweep
        // takes the pool down to a quarter of it: none, past a sweep, or the
        // whole cache.
        assert_eq!(copy_pool_watermarks(2304 << 20, Some(64)), (64 << 20, 16 << 20));
        assert_eq!(copy_pool_watermarks(2304 << 20, Some(0)), (0, 0));
        assert_eq!(copy_pool_watermarks(2304 << 20, Some(4096)), (2304 << 20, 576 << 20));
    }

    #[test]
    fn copy_cull_preserves_a_replacement_at_the_same_address() {
        if super::super::metal().is_none() {
            println!("SKIPPED copy_cull_preserves_a_replacement_at_the_same_address: no Metal bridge");
            return;
        }
        let resource = crate::resource::test_texture(64, 64, 28, 1);
        let (_, desc) = crate::resource::texture_memory(resource).expect("texture description");
        const LEN: usize = 1 << 16;
        // SAFETY: separate committed pages retained until the test releases both copies.
        let address = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(address, 0);
        let other = address + LEN;
        let retired = texture_of(address, &desc).expect("original copy");
        forget_at(address as u64);
        let replacement = texture_of(address, &desc).expect("replacement");
        let discard = texture_of(other, &desc).expect("other copy");
        assert!(!Arc::ptr_eq(&retired, &replacement));
        let ptrs = [Arc::as_ptr(&discard) as usize].into_iter().collect();
        forget_indexed_copies(std::slice::from_ref(&discard), &ptrs);
        assert!(cached(other, &desc).is_none(), "the indexed fast path removes a live copy");
        drop(discard);
        for indexed in [false, true] {
            let discard = texture_of(other, &desc).expect("other copy after removal");
            let batch = [retired.clone(), discard];
            let ptrs = batch.iter().map(|t| Arc::as_ptr(t) as usize).collect();
            if indexed {
                forget_indexed_copies(&batch, &ptrs);
            } else {
                forget_scanned_copies(&ptrs);
            }
            assert!(cached(other, &desc).is_none());
            assert!(cached(address, &desc).is_some_and(|t| Arc::ptr_eq(&t, &replacement)));
        }
        forget_at(address as u64);
        assert!(cached(address, &desc).is_none(), "the replacement address remains indexed");
        drop(retired);
        drop(replacement);
        // SAFETY: the test owns these pages and no GPU command reads them.
        unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn clean_page_verification_preserves_the_full_hash() {
        let page = crate::watch::PAGE;
        for n in (0..=96).chain([4095, 4096, 4097, page - 1, page, page + 1]) {
            let mut data = vec![0u8; n];
            assert_eq!(verify_page_hash(&data, 1, true), hash_bytes(&data));
            for i in [0, n / 2, n.saturating_sub(1)] {
                if i < n {
                    data[i] = 128;
                    let expected = hash_bytes(&data);
                    assert_ne!(expected, 1);
                    assert_eq!(verify_page_hash(&data, 1, true), expected);
                    assert_eq!(verify_page_hash(&data, expected, true), expected);
                    data[i] = 0;
                }
            }
        }
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len(), false);
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len(), false);
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    /// The sums `sum` and `checked` already hold came from the four-lane mixer
    /// `ByteHash` replaced, so these fixed inputs keep their values: a
    /// different one would differ from every stored sum and re-upload every
    /// texture on its first poll. `1` stays the all-zero marker.
    #[test]
    fn hash_bytes_keeps_the_values_the_replaced_mixer_returned() {
        let ramp: Vec<u8> = (0..77u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
        let last_byte_set = {
            let mut bytes = vec![0u8; 40];
            bytes[39] = 7;
            bytes
        };
        let ramp32: Vec<u8> = (0..32u8).collect();
        let cases: [(&[u8], u64); 6] = [
            (&[], 1),
            (&[0u8; 64], 1),
            (&ramp32, 0x1c22_206d_a818_912e),
            (&ramp, 0x7810_a017_3619_472d),
            (&last_byte_set, 0x0c98_df95_b5bb_fe6c),
            (&[0xffu8; 64], 0x6941_d9da_9706_ecae),
        ];
        for (bytes, expected) in cases {
            assert_eq!(hash_bytes(bytes), expected, "{} bytes", bytes.len());
        }
    }

    /// [`ByteHash`] fed in pieces hashes what one [`hash_bytes`] call does,
    /// whatever the pieces are: `full_content_sum` feeds 64 KiB of a texture
    /// at a time and the last one is almost never a multiple of 32 bytes.
    #[test]
    fn byte_hash_fed_in_pieces_hashes_as_one_call() {
        let bytes: Vec<u8> = (0..4096u32).map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes()[1]).collect();
        let whole = hash_bytes(&bytes);
        for piece in [1usize, 7, 31, 32, 33, 64, 1000, 4095, 4096] {
            let mut hash = ByteHash::new();
            for part in bytes.chunks(piece) {
                hash.update(part);
            }
            assert_eq!(hash.finish(), whole, "pieces of {piece} bytes");
        }
        // Every two-piece split of a short input, uneven ones included.
        for cut in 0..=bytes.len().min(70) {
            let mut hash = ByteHash::new();
            hash.update(&bytes[..cut]);
            hash.update(&bytes[cut..]);
            assert_eq!(hash.finish(), whole, "split at {cut}");
        }
    }

    /// All zeros is the marker an upload compares against to mean "nothing
    /// was written here", fed whole or in pieces.
    #[test]
    fn byte_hash_of_all_zeros_is_the_all_zero_marker() {
        let zeros = vec![0u8; 1000];
        assert_eq!(hash_bytes(&zeros), 1, "one call");
        let mut hash = ByteHash::new();
        for part in zeros.chunks(7) {
            hash.update(part);
        }
        assert_eq!(hash.finish(), 1, "in 7-byte pieces");
        assert_ne!(hash_bytes(&[1u8]), 1);
    }

    /// The defect a missing letter comes from: a glyph written between two
    /// probes leaves the sampled checksum alone, so the write is never
    /// uploaded, while the whole-content hash (`MIX_METAL_FULL_SUM_MB`)
    /// sees it.
    #[test]
    fn a_write_between_two_probes_is_missed_by_the_sampled_sum_and_seen_by_the_whole_one() {
        let mut bytes = vec![0u8; 1 << 20];
        let at = bytes.as_ptr() as usize;
        let len = bytes.len();
        // Probes at 0, 4096, 8192, ... (`step = (len / 256).clamp(256, 65536)`).
        let before_sampled = sampled_sum(at, len, false);
        let before_whole = full_content_sum(at, len, false);
        bytes[256] = 0xff;
        assert_eq!(sampled_sum(at, len, false), before_sampled, "a write between two probes is unseen");
        assert_ne!(full_content_sum(at, len, false), before_whole, "the whole content hash sees it");
    }

    /// What a whole-content checksum of a font-atlas-sized texture costs
    /// against the 256 probes it replaces. Prints its numbers: run it with
    /// `-- --nocapture`.
    #[test]
    fn the_whole_content_checksum_costs_what_reading_every_byte_costs() {
        for mib in [4usize, 16] {
            let mut bytes = vec![0xa5u8; mib << 20];
            let at = bytes.as_ptr() as usize;
            let len = bytes.len();
            let rounds = if mib > 4 { 8 } else { 32 };
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(sampled_sum(at, len, false));
            }
            let probes = start.elapsed() / rounds;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                std::hint::black_box(full_content_sum(at, len, false));
            }
            let whole = start.elapsed() / rounds;
            println!(
                "{mib} MiB: sampled_sum {:.1} us, full_content_sum {:.1} us ({:.2} GiB/s)",
                probes.as_secs_f64() * 1e6,
                whole.as_secs_f64() * 1e6,
                len as f64 / whole.as_secs_f64() / (1u64 << 30) as f64,
            );
            // The pieces are fed in order, so the last byte still lands in the sum.
            let before = full_content_sum(at, len, false);
            bytes[len - 1] ^= 1;
            assert_ne!(full_content_sum(at, len, false), before, "{mib} MiB: the last byte is in the sum");
        }
    }

    #[test]
    fn sparse_texture_poll_sees_changes_after_an_unmapped_page() {
        const PAGE: usize = 1 << 16;
        // SAFETY: reserve four pages and commit only the second one.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        // SAFETY: the middle page is inside the reservation.
        let middle = unsafe { VirtualAlloc(base.byte_add(PAGE), PAGE, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!middle.is_null());
        let empty = sampled_sum(base as usize, 4 * PAGE, true);
        // SAFETY: the first byte of the committed page is writable.
        unsafe { middle.cast::<u8>().write(1) };
        let changed = sampled_sum(base as usize, 4 * PAGE, true);
        let legacy = sampled_sum(base as usize, 4 * PAGE, false);
        // SAFETY: release the test's entire reservation.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        assert_ne!(empty, 1);
        assert_ne!(changed, empty);
        assert_eq!(legacy, 1);
    }

    #[test]
    fn unmapped_first_view_clears_old_bc_blocks_and_accepts_streamed_data() {
        if !crate::switch::on("MIX_METAL_CLEAR_UNMAPPED_MIPS") { return }
        check_sparse_first_view(true);
    }

    #[test]
    fn untracked_first_view_clears_old_bc_blocks_and_accepts_streamed_data() {
        if !crate::switch::on("MIX_METAL_CLEAR_UNTRACKED_MIPS") { return }
        check_sparse_first_view(false);
    }

    fn check_sparse_first_view(tracked: bool) {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let metal = super::super::metal().expect("native Metal bridge");
        const SIZE: u32 = 128;
        const ROW: usize = SIZE as usize / 4 * 8;
        const BYTES: usize = ROW * (SIZE as usize / 4);
        let resource = crate::resource::test_texture(u64::from(SIZE), SIZE, 71, 0);
        let (_, desc) = crate::resource::texture_memory(resource).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap();
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: the committed reservation is ours for the duration of the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let texture = make(at as usize, &desc, 0, false).unwrap();
        let readback = metal.new_buffer(BYTES).unwrap();
        let span = [(at as usize, at as usize + len)];
        let errors = metal.errors();
        for (step, expected) in [0x37u8, 0, 0x6c].into_iter().enumerate() {
            let mut batch = StagingBatch::default();
            let mut commands = Vec::new();
            if step == 1 {
                // A newly assigned pooled texture may still contain the previous
                // user's blocks while no title pages are mapped for its new owner.
                *texture.state.lock().unwrap() = RefreshState::default();
                // SAFETY: the complete reservation belongs to this test.
                assert_ne!(unsafe { VirtualFree(at, len, MEM_DECOMMIT) }, 0);
            } else {
                if step == 2 {
                    // SAFETY: restore the test's own decommitted pages.
                    assert_eq!(unsafe { VirtualAlloc(at, len, MEM_COMMIT, PAGE_READWRITE) }, at);
                }
                // SAFETY: fill the entire committed test allocation.
                unsafe { at.cast::<u8>().write_bytes(expected, len) };
            }
            let sum = if tracked { 0 } else { sampled_sum(at as usize, len, true) };
            texture.detile_dirty_inner(None, tracked, step == 2,
                if step == 1 { &[] } else { &span },
                if step == 1 { &span } else { &[] }, sum, &mut commands, &mut batch);
            let mut stream = Stream::default();
            for c in commands {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            let staging = batch.finish();
            stream.barrier();
            stream.download(texture.handle, 0, 0, [0; 3], [SIZE, SIZE, 1], readback.handle, 0, ROW as u64, BYTES as u64);
            let serial = metal.submit(&mut stream).unwrap();
            assert!(metal.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(metal.errors(), errors);
            // SAFETY: the GPU has completed its bounded write into the shared buffer.
            let pixels = unsafe { std::slice::from_raw_parts(readback.cpu as *const u8, BYTES) };
            assert!(pixels.iter().all(|&v| v == expected), "incorrect BC bytes at step {step}: first {}", pixels[0]);
            drop(staging);
        }
        metal.release(readback.handle);
        drop(texture);
        // SAFETY: the last GPU operation completed and the reservation is ours.
        unsafe { VirtualFree(at, 0, MEM_RELEASE) };
    }

    #[test]
    fn sparse_bc_texture_upload_preserves_the_mapped_blocks() {
        let Some(metal) = super::super::metal() else {
            println!("SKIPPED sparse_bc_texture_upload_preserves_the_mapped_blocks: no Metal bridge");
            return;
        };
        const SIZE: u32 = 1024;
        const ROW: usize = SIZE as usize / 4 * 8;
        const BYTES: usize = ROW * (SIZE as usize / 4);
        let resource = crate::resource::test_texture(u64::from(SIZE), SIZE, 71, 0);
        let (_, desc) = crate::resource::texture_memory(resource).expect("BC texture description");
        let layout = crate::resource::texture_layout(&desc).expect("BC layout");
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        let split = (len / 2).next_multiple_of(1 << 16);
        assert!(split < len);
        // SAFETY: reserve the entire layout and commit only the upper half.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        // SAFETY: committing the reservation above, from its upper half on.
        let mapped = unsafe { VirtualAlloc(base.byte_add(split), len - split, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mapped.is_null());
        // SAFETY: the committed half is ours and writable.
        unsafe { mapped.cast::<u8>().write_bytes(0x2b, len - split) };
        let texture = make(base as usize, &desc, 0, false).expect("native BC texture");
        let sum = sampled_sum(base as usize, len, true);
        assert_ne!(sum, 1);
        let expected = texture.probe_console_mip(0, ROW).expect("read back the partially mapped console mip");
        assert!(expected.contains(&0) && expected.contains(&0x2b));
        let mut commands = Vec::new();
        let mut batch = StagingBatch::default();
        texture.detile_dirty_inner(None, false, false, &[], &[], sum, &mut commands, &mut batch);
        let staging = batch.finish().expect("upload staged despite the unmapped first half");
        let mut stream = Stream::default();
        for copy in commands {
            stream.upload(copy.buf, copy.offset, copy.row, copy.image, copy.tex, copy.mip, copy.slice, copy.origin, copy.size);
        }
        let readback = metal.new_buffer(BYTES).expect("readback buffer");
        stream.barrier();
        stream.download(texture.handle, 0, 0, [0; 3], [SIZE, SIZE, 1], readback.handle, 0, ROW as u64, BYTES as u64);
        let errors = metal.errors();
        let serial = metal.submit(&mut stream).expect("submit sparse BC upload and readback");
        assert!(metal.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(metal.errors(), errors);
        // SAFETY: the readback buffer contains BYTES bytes and the GPU has finished.
        let actual = unsafe { std::slice::from_raw_parts(readback.cpu as *const u8, BYTES) };
        assert!(actual == expected, "Metal must preserve the mapped blocks and zero the missing ones");
        metal.release(readback.handle);
        drop((staging, texture));
        // SAFETY: the reservation is ours and no longer used.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    #[test]
    fn active_material_poll_updates_a_copy_after_the_regular_upload_check() {
        let Some(metal) = super::super::metal() else {
            println!("SKIPPED active_material_poll_updates_a_copy_after_the_regular_upload_check: no Metal bridge");
            return;
        };
        const SIDE: u32 = 64;
        const ROW: u64 = 256;
        const BYTES: u64 = ROW * (SIDE as u64 / 4);
        let resource = crate::resource::test_texture(u64::from(SIDE), SIDE, 71, 0);
        let (_, desc) = crate::resource::texture_memory(resource).expect("BC texture description");
        let layout = crate::resource::texture_layout(&desc).expect("BC layout");
        // SAFETY: allocate committed and writable memory for the entire texture.
        let address = unsafe { VirtualAlloc(std::ptr::null(), layout.size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!address.is_null());
        // SAFETY: the texture reservation is writable and holds the whole layout.
        unsafe { address.cast::<u8>().write_bytes(0x27, layout.size as usize) };
        let texture = Arc::new(make(address as usize, &desc, 0, false).expect("native BC texture"));
        let mut stream = Stream::default();
        let staging = texture.refresh(1, &mut stream).expect("initial upload");
        let serial = metal.submit(&mut stream).expect("submit initial upload");
        assert!(metal.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        drop(staging);

        // The ordinary upload scan has already checked this copy for the frame.
        // SAFETY: the initial upload has finished and the reservation is still writable.
        unsafe { address.cast::<u8>().write_bytes(0x56, layout.size as usize) };
        poll_material(&texture);
        assert!(has_material_polls());
        let mut stream = Stream::default();
        let staging = refresh_materials(&mut stream).expect("active material re-upload");
        assert!(!has_material_polls());
        let readback = metal.new_buffer(BYTES as usize).expect("readback buffer");
        stream.barrier();
        stream.download(texture.handle, 0, 0, [0; 3], [SIDE, SIDE, 1], readback.handle, 0, ROW, BYTES);
        let errors = metal.errors();
        let serial = metal.submit(&mut stream).expect("submit active upload and readback");
        assert!(metal.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(metal.errors(), errors);
        // SAFETY: the GPU has completed the download to the BYTES-byte buffer.
        let actual = unsafe { std::slice::from_raw_parts(readback.cpu as *const u8, BYTES as usize) };
        assert!(actual.as_chunks::<{ ROW as usize }>().0.iter().all(|row| row[..(SIDE as usize * 2)].iter().all(|&b| b == 0x56)));
        metal.release(readback.handle);
        drop((staging, texture));
        // SAFETY: the reservation is ours and the GPU completed both submissions.
        unsafe { VirtualFree(address, 0, MEM_RELEASE) };
    }

    /// A copy made again after one was freed detiles the same texels from the
    /// wrapped title memory: what `MIX_METAL_TEXTURE_CULL` rests on, since
    /// it frees copies no draw has sampled and lets the next draw make one.
    #[test]
    fn a_copy_made_again_after_a_free_has_the_same_texels() {
        let name = "a_copy_made_again_after_a_free_has_the_same_texels";
        let Some(_m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let res = crate::resource::test_texture(64, 64, 87, 0); // B8G8R8A8_UNORM
        let (_, desc) = crate::resource::texture_memory(res).expect("test texture desc");
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: a fresh allocation of ours.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
            }
        }
        let first = make(mem as usize, &desc, 0, false).expect("a copy");
        let mut stream = Stream::default();
        let staged_first = first.refresh(1, &mut stream).expect("the first copy detiled").bytes();
        assert!(!staged_first.iter().all(|&b| b == 0), "the texels are the title's");
        drop(first);
        // A copy made again reads the same memory: the same texels.
        let again = make(mem as usize, &desc, 0, false).expect("a copy made again");
        let mut stream = Stream::default();
        let staged_again = again.refresh(1, &mut stream).expect("the new copy detiled").bytes();
        assert_eq!(staged_again, staged_first, "the copy made again has the same texels");
        drop(again);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// A copy refused at the cache's cap is made of the smaller mips at once
    /// instead of leaving the slot blank, and a sweep with room makes it whole
    /// again (`MIX_METAL_TEXTURE_LOW_KB`). Wine, Metal.
    #[test]
    fn a_copy_refused_at_the_cap_keeps_the_smaller_mips_and_is_made_whole_later() {
        let name = "a_copy_refused_at_the_cap_keeps_the_smaller_mips_and_is_made_whole_later";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        // 512x512 B8G8R8A8: 1 MiB whole, its smaller mips a few KiB.
        let res = crate::resource::test_texture(512, 512, 87, 0);
        let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
        desc.mip_levels = 0;
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let full_mips = layout.mips.len() as u32;
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: a fresh allocation of ours.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
            }
        }
        // A cap with room for 64 KiB only: not for the whole 1 MiB copy.
        let before = copy_bytes();
        let cap = before + (64 << 10);
        TEST_CAP.store(cap, Ordering::Release);
        let low = texture_of(mem as usize, &desc).expect("a low-detail copy in place of a refused one");
        let (first, levels) = low.detail();
        assert!(first > 0, "the copy keeps only the smaller mips (first mip {first})");
        assert_eq!(levels, full_mips - first, "it keeps every level from there");
        assert!(low.est_bytes() <= 64 << 10, "and fits the cap's room ({} bytes)", low.est_bytes());
        assert!(copy_bytes() <= cap, "the cap holds");
        // Its texels are the title's, not a blank stand-in: the smaller mips
        // detile and upload from the same memory.
        let mut stream = Stream::default();
        let staged = low.refresh(1, &mut stream).expect("the smaller mips detiled");
        assert!(!staged.bytes().iter().all(|&b| b == 0), "the copy holds the title's texels");
        // A view of the whole chain names the levels the copy keeps: LOD 0 is
        // the finest mip it has.
        assert!(low.view((low.format, low.kind, 0, full_mips, 0, 1, 0)).is_some(), "a view of the whole chain is made over the levels it keeps");
        assert!(low.view((low.format, low.kind, 0, 1, 0, 1, 0)).is_some(), "a view of the finest level sampled is made too");
        assert_eq!(low.detail(), (first, levels), "the copy is still the low one");
        // A sweep with room for the whole copy takes the low one out, and the
        // next ask makes it whole.
        TEST_CAP.store(copy_bytes() + (4 << 20), Ordering::Release);
        let made_before = low_copies_made().1;
        cull(crate::frame::current().saturating_add(1));
        assert!(cached(mem as usize, &desc).is_none(), "the low copy left the cache");
        assert!(low_copies_made().1 > made_before, "a low-detail copy was upgraded");
        let whole = texture_of(mem as usize, &desc).expect("a copy made again");
        assert_eq!(whole.detail(), (0, full_mips), "made again with its whole chain");
        TEST_CAP.store(0, Ordering::Release);
        drop(whole);
        forget_copy(&low);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// A low-detail copy the GPU has written is not made whole again: a fresh
    /// copy is filled from title memory, which never held the levels the GPU
    /// wrote (hand port of BareMetalVI 109c54b7).
    #[test]
    fn a_gpu_written_low_detail_copy_is_not_made_whole_again() {
        // A copy of a 1 MiB chain that keeps the smaller mips (64 KiB).
        assert!(upgradable(false, 4, 1 << 20, 64 << 10, false));
        assert!(!upgradable(false, 4, 1 << 20, 64 << 10, true), "the GPU wrote it");
        // The rest of what the sweep leaves alone.
        assert!(!upgradable(true, 4, 1 << 20, 64 << 10, false), "a target");
        assert!(!upgradable(false, 0, 1 << 20, 64 << 10, false), "the whole chain");
        assert!(!upgradable(false, 4, 64 << 10, 64 << 10, false), "nothing to gain");
    }

    #[test]
    fn a_linear_view_stays_available_at_the_sampled_copy_cap() {
        if super::super::metal().is_none() {
            println!("SKIPPED a_linear_view_stays_available_at_the_sampled_copy_cap: no Metal bridge");
            return;
        }
        let res = crate::resource::test_texture(64, 64, 28, 1);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        const LEN: usize = 1 << 16;
        // SAFETY: fresh pages retained until the Metal view and wrap are released.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        super::super::memory::wrap(at, LEN);
        let before = copy_bytes();
        let old_cap = TEST_CAP.swap(before.max(1), Ordering::AcqRel);
        let view = texture_of(at, &desc);
        TEST_CAP.store(old_cap, Ordering::Release);
        let cost = view.as_ref().map(|t| t.est_bytes);
        let after = copy_bytes();
        drop(view);
        super::super::memory::unwrap(at, LEN);
        // SAFETY: the allocation is ours and has no pending GPU work.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        assert_eq!(cost, Some(0));
        assert_eq!(after, before);
    }

    #[test]
    fn gpu_bake_promotes_a_reduced_bc3_destination_before_writes() {
        if super::super::metal().is_none() {
            println!("SKIPPED gpu_bake_promotes_a_reduced_bc3_destination_before_writes: no Metal bridge");
            return;
        }
        let resource = crate::resource::test_texture(512, 512, 78, 0);
        let (_, mut desc) = crate::resource::texture_memory(resource).expect("test texture description");
        desc.mip_levels = 0;
        let layout = crate::resource::texture_layout(&desc).expect("BC3 layout");
        let len = (layout.planes[0].layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: address space for the test, writable throughout.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!memory.is_null());

        let before = total_copy_bytes();
        TEST_CAP.store(before + (128 << 10), Ordering::Release);
        let reduced = texture_of(memory as usize, &desc).expect("reduced BC3 copy");
        assert!(reduced.first_mip() > 0);
        assert!(promote_bake_copy(&reduced, &desc).is_none());
        assert!(Arc::ptr_eq(&cached(memory as usize, &desc).unwrap(), &reduced));

        TEST_CAP.store(before + (4 << 20), Ordering::Release);
        let full = promote_bake_copy(&reduced, &desc).expect("complete BC3 chain");
        assert_eq!(full.detail(), (0, crate::resource::mip_count(&desc)));
        assert!(Arc::ptr_eq(&cached(memory as usize, &desc).unwrap(), &full));
        assert_ne!(full.handle, reduced.handle);

        TEST_CAP.store(0, Ordering::Release);
        forget_copy(&full);
        drop(full);
        drop(reduced);
        // SAFETY: the allocation above, released once.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// Run jd-21: heap-direct fills took the cache to the spare-room line of a
    /// 2048 MiB cache (1537 MiB) and then refused 275,280 copies without
    /// making one — the smaller mips were refused at the same line, because a
    /// speculative copy's low-detail copy shared its limit, and the scan tried
    /// every slot again each frame. A copy a draw samples must be made there
    /// (as the smaller mips), and the copies no draw sampled go first when
    /// room has to be freed. Wine, Metal.
    #[test]
    fn a_copy_a_draw_samples_at_the_speculative_line_is_made_of_the_smaller_mips() {
        let name = "a_copy_a_draw_samples_at_the_speculative_line_is_made_of_the_smaller_mips";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        clear_refusal_hold();
        // Three 1024x1024 B8G8R8A8 textures with their whole chains (5.6 MiB
        // each, 349 KiB from the third mip).
        let mut mems = Vec::new();
        let mut descs = Vec::new();
        for _ in 0..3 {
            let res = crate::resource::test_texture(1024, 1024, 87, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = 0;
            let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            mems.push((mem, len));
            descs.push(desc);
        }
        // A heap-direct fill (speculative) fills the cache, then a cap with
        // 96 KiB of spare room: the spare-room line is where jd-21 stopped.
        let filled = speculative(|| texture_of(mems[0].0 as usize, &descs[0])).expect("a speculative copy fills the cache");
        assert_eq!(filled.detail().0, 0, "a whole copy while there is room");
        assert!(!filled.needed(), "no draw sampled it");
        let cap = (copy_bytes() + (96 << 10)) / 3 * 4 + 4;
        TEST_CAP.store(cap, Ordering::Release);
        // A speculative copy past the line still gets its smaller mips (an
        // eighth of the cap is kept beyond the spare room): jd-21 refused
        // them here, 275,280 times, and left the slot blank.
        let spare = speculative(|| texture_of(mems[1].0 as usize, &descs[1])).expect("a speculative copy past the room keeps its smaller mips");
        assert!(spare.detail().0 > 0, "made of the smaller mips, not left blank");
        assert!(!spare.needed(), "still no draw sampled it");
        // A draw samples a texture: its whole copy does not fit, its smaller
        // mips do, and they are made.
        let refusals = refused_copies().0;
        let drawn = texture_of(mems[2].0 as usize, &descs[2]).expect("a draw's copy is made of the smaller mips at the line");
        assert!(drawn.detail().0 > 0, "the draw's copy holds the smaller mips (first mip {})", drawn.detail().0);
        assert!(drawn.needed(), "a draw's copy is not speculative");
        assert_eq!(refused_copies().0, refusals, "nothing a draw asked for was refused");
        assert!(copy_bytes() <= cap, "the cap holds ({})", copy_bytes());
        // Room must be found for what is on screen: the copies no draw
        // sampled go first. A refused copy asks for the sweep, and holds new
        // copies off for a couple of frames.
        let no_mips = crate::resource::test_texture(1024, 1024, 87, 0);
        let (_, one) = crate::resource::texture_memory(no_mips).expect("test texture desc");
        let layout = crate::resource::texture_layout(&one).expect("one layout").planes[0].layout.clone();
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: a fresh allocation of ours.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        assert!(texture_of(mem as usize, &one).is_none(), "a texture with no smaller mip is refused at the line");
        assert!(waiting_after_refusal(), "a refused copy is not asked for again for a few frames");
        assert!(!speculative_room(), "and no speculative fill is made meanwhile");
        // The cap is the cache's size now, so the sweep has room to find.
        TEST_CAP.store(copy_bytes().max(1), Ordering::Release);
        cull(crate::frame::current());
        let gone = cached(mems[0].0 as usize, &descs[0]).is_none() || cached(mems[1].0 as usize, &descs[1]).is_none();
        assert!(gone, "a copy no draw sampled went first");
        assert!(cached(mems[2].0 as usize, &descs[2]).is_some(), "the copy a draw sampled kept its place");
        TEST_CAP.store(0, Ordering::Release);
        for (t, _) in [(filled, mems[0]), (spare, mems[1]), (drawn, mems[2])] {
            forget_copy(&t);
        }
        for (mem, _) in mems {
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        reset_for_test();
    }

    /// Past the three-quarter speculative line, a small 1-mip texture (such as
    /// a LUT or mask <= `MIX_METAL_TEXTURE_LOW_KB`) fits the low-detail
    /// room directly instead of being refused to a blank stand-in. Wine, Metal.
    #[test]
    fn a_small_single_mip_copy_uses_the_low_detail_room() {
        let name = "a_small_single_mip_copy_uses_the_low_detail_room";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        reset_for_test();
        let big_res = crate::resource::test_texture(1024, 1024, 87, 0);
        let (_, mut big_desc) = crate::resource::texture_memory(big_res).expect("big desc");
        big_desc.mip_levels = 0;
        let big_layout = crate::resource::texture_layout(&big_desc).expect("big layout").planes[0].layout.clone();
        let big_len = (big_layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: fresh allocation of ours.
        let big_mem = unsafe { VirtualAlloc(std::ptr::null(), big_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!big_mem.is_null());

        let lut_res = crate::resource::test_texture(64, 64, 87, 0);
        let (_, lut_desc) = crate::resource::texture_memory(lut_res).expect("lut desc");
        assert_eq!(crate::resource::mip_count(&lut_desc), 1, "1-mip LUT texture");
        let lut_layout = crate::resource::texture_layout(&lut_desc).expect("lut layout").planes[0].layout.clone();
        let lut_len = (lut_layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: fresh allocation of ours.
        let lut_mem = unsafe { VirtualAlloc(std::ptr::null(), lut_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!lut_mem.is_null());

        // Fill up to the 3/4 speculative line so full_mib is reached, while
        // limit_mib (7/8 cap) still has plenty of room.
        let filler = speculative(|| texture_of(big_mem as usize, &big_desc)).expect("filler copy");
        let cap = (copy_bytes() + 4096) * 4 / 3;
        TEST_CAP.store(cap, Ordering::Release);
        assert!(copy_bytes() + (16 << 10) > cap - cap / 4, "past the 3/4 full speculative line");
        assert!(copy_bytes() + (16 << 10) <= cap - cap / 8, "still inside the 7/8 low-detail line");

        let refusals_before = refused_copies().0;
        let lut = speculative(|| texture_of(lut_mem as usize, &lut_desc))
            .expect("small 1-mip texture must use the low-detail room instead of staying blank");
        assert_eq!(lut.detail(), (0, 1), "small 1-mip copy keeps its level");
        assert_eq!(refused_copies().0, refusals_before, "small 1-mip copy must not count as refused");

        TEST_CAP.store(0, Ordering::Release);
        forget_copy(&lut);
        forget_copy(&filler);
        reset_for_test();
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(lut_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(big_mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// Speculative pressure below `15/16` cap must still reclaim dead
    /// unreferenced copies (`live_slots == 0`, age >= 2) and, when `7/8` cap
    /// fills, evict full-res speculative copies while keeping draw-sampled
    /// copies intact. Wine, Metal.
    #[test]
    fn speculative_pressure_cull_reclaims_unused_and_full_speculative_copies() {
        let name = "speculative_pressure_cull_reclaims_unused_and_full_speculative_copies";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // SAFETY: set before any test reads the switch in this process.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if !cull_on() {
            println!("SKIPPED {name}: culling was read off before this test");
            return;
        }
        reset_for_test();
        let make_mem = |w: u64, h: u32, mips: u16| {
            let res = crate::resource::test_texture_mips(w, h, 87, 0, mips);
            let (_, desc) = crate::resource::texture_memory(res).expect("desc");
            let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            (mem, desc)
        };
        let (dead_mem, dead_desc) = make_mem(1024, 1024, 1);
        let (live_spec_mem, live_spec_desc) = make_mem(1024, 1024, 2);
        let (needed_mem, needed_desc) = make_mem(512, 512, 2);
        let (oversized_mem, oversized_desc) = make_mem(1024, 1024, 1);

        let dead = speculative(|| texture_of(dead_mem as usize, &dead_desc)).expect("dead copy");
        let live_spec = speculative(|| texture_of(live_spec_mem as usize, &live_spec_desc)).expect("live spec copy");
        assert_eq!(live_spec.detail(), (0, 2), "a full-res chain can be demoted");
        add_slot(&live_spec);
        let drawn = texture_of(needed_mem as usize, &needed_desc).expect("drawn copy");
        add_slot(&drawn);
        note_sampled(&drawn);

        // The refused texture would exceed the three-quarter speculative limit
        // while existing copies are still below the pressure sweep's limit.
        // The sweep weighs the copies' estimated bytes (`cache_bytes`), not the
        // reservation counter `copy_bytes` keeps, and the two differ: a copy is
        // reserved for the chain it asks for and then holds the mips it got. A
        // cap built from the counter lands above what the sweep compares and
        // frees nothing.
        let held = || {
            let (live, unused, out) = cache_bytes();
            live + unused + out
        };
        let cap = (held() + 4096) * 4 / 3;
        TEST_CAP.store(cap, Ordering::Release);
        assert!(speculative(|| texture_of(oversized_mem as usize, &oversized_desc)).is_none(), "oversized 1-mip refused past 3/4 cap");
        // Advance sweep frame by 2 so `dead` (live_slots == 0) is eligible.
        let sweep_frame = crate::frame::current().saturating_add(2);
        cull(sweep_frame);
        assert!(cached(dead_mem as usize, &dead_desc).is_none(), "dead unreferenced copy must be reclaimed under speculative pressure");
        assert!(cached(live_spec_mem as usize, &live_spec_desc).is_some(), "live speculative copy kept when dead reclamation suffices");
        assert!(cached(needed_mem as usize, &needed_desc).is_some(), "draw-sampled copy kept");

        // Simulate filling the 7/8 speculative limit after the live copy has
        // gone unused long enough to be eligible for demotion.
        let tight_cap = held() * 8 / 7 + 4096;
        TEST_CAP.store(tight_cap, Ordering::Release);
        PRESSURE_SPARE_FULL.store(true, Ordering::Release);
        cull(crate::frame::current().saturating_add(30));
        assert!(cached(live_spec_mem as usize, &live_spec_desc).is_none(), "live full-res speculative copy evicted when 7/8 cap fills");
        assert!(cached(needed_mem as usize, &needed_desc).is_some(), "draw-sampled copy must not be evicted by speculative pressure");

        TEST_CAP.store(0, Ordering::Release);
        remove_slot(&live_spec);
        remove_slot(&drawn);
        forget_copy(&dead);
        forget_copy(&live_spec);
        forget_copy(&drawn);
        reset_for_test();
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(dead_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(live_spec_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(needed_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(oversized_mem.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MIX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // Include sub-block tails and a base mip large enough for parallel detiling.
        for &(dxgi, width, height, mips) in &[
            (98u32, 32u64, 32u32, 6u16),
            (71, 20, 12, 5),
            (77, 16, 16, 5),
            (71, 1024, 1024, 11),
        ] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0, false).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let (element, block) = crate::resource::element(dxgi).expect("compressed element");
            let row_bytes = width.div_ceil(block) * element;
            let rows = u64::from(height).div_ceil(block);
            let row = row_bytes.next_multiple_of(256);
            let size = row * rows;
            let readback = m.new_buffer(size as usize).expect("BC readback buffer");
            stream.barrier();
            stream.download(tex.handle, 0, 0, [0; 3], [width as u32, height, 1], readback.handle, 0, row, size);
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            let expected = tex.probe_console_mip(0, row as usize).expect("sequential detile of the base mip");
            // SAFETY: `readback` spans `size` bytes and the submission has finished.
            let actual = unsafe { std::slice::from_raw_parts(readback.cpu as *const u8, size as usize) };
            for (y, (actual, expected)) in actual.chunks_exact(row as usize).zip(expected.chunks_exact(row as usize)).enumerate() {
                assert!(actual[..row_bytes as usize] == expected[..row_bytes as usize],
                    "BC round trip changed row {y}, dxgi={dxgi}, {width}x{height}");
            }
            m.release(readback.handle);
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn zero_mip_upload_replaces_existing_compressed_blocks_in_bands() {
        let Some(metal) = super::super::metal() else {
            println!("SKIPPED zero_mip_upload_replaces_existing_compressed_blocks_in_bands: no Metal bridge");
            return;
        };
        const SIZE: u32 = 2048;
        const ROW: u64 = SIZE as u64 / 4 * 8;
        const BYTES: u64 = ROW * (SIZE as u64 / 4);
        let resource = crate::resource::test_texture(u64::from(SIZE), SIZE, 71, 0);
        let (address, desc) = crate::resource::texture_memory(resource).expect("BC texture description");
        let texture = make(address as usize, &desc, 0, false).expect("native BC texture");
        let prefill = metal.new_buffer(BYTES as usize).expect("buffer with a previous mip's data");
        let readback = metal.new_buffer(BYTES as usize).expect("readback buffer");
        // SAFETY: the two buffers are CPU-accessible and have BYTES writable bytes each.
        unsafe {
            (prefill.cpu as *mut u8).write_bytes(0x2b, BYTES as usize);
            (readback.cpu as *mut u8).write_bytes(0xfe, BYTES as usize);
        }
        let mut stream = Stream::default();
        let size = [SIZE, SIZE, 1];
        stream.upload(prefill.handle, 0, ROW, BYTES, texture.handle, 0, 0, [0; 3], size);
        stream.barrier();
        let mut commands = Vec::new();
        let mut batch = StagingBatch::default();
        assert!(zero_upload(UploadCmd {
            buf: 0, offset: 0, row: ROW, image: BYTES, tex: texture.handle, mip: 0, slice: 0,
            origin: [0; 3], size,
        }, 4, &mut commands, &mut batch));
        assert_eq!(commands.len(), 2);
        assert!(batch.finish().is_none(), "zero uploads must reuse the immutable buffer");
        for cmd in commands {
            stream.upload(cmd.buf, cmd.offset, cmd.row, cmd.image, cmd.tex, cmd.mip, cmd.slice, cmd.origin, cmd.size);
        }
        stream.barrier();
        stream.download(texture.handle, 0, 0, [0; 3], size, readback.handle, 0, ROW, BYTES);
        let errors = metal.errors();
        let serial = metal.submit(&mut stream).expect("submit replacement and readback");
        assert!(metal.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(metal.errors(), errors);
        // SAFETY: the GPU has finished writing the buffer of BYTES bytes.
        let actual = unsafe { std::slice::from_raw_parts(readback.cpu as *const u8, BYTES as usize) };
        assert!(actual.iter().all(|&byte| byte == 0), "both bands must be cleared");
        metal.release(prefill.handle);
        metal.release(readback.handle);
    }

    /// Targets at the same memory with differing console swizzle/flags share
    /// one Metal texture, `forget_at` frees targets, and remaking an existing
    /// texture retires and releases the replaced backing once its submission
    /// token finishes. Wine, Metal.
    #[test]
    fn duplicate_targets_deduplicate_and_forget_at_and_remade_release_them() {
        let name = "duplicate_targets_deduplicate_and_forget_at_and_remade_release_them";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        // Use a unique synthetic address (targets never read CPU memory).
        let mem_a = 0x55a0_1000_0000usize;
        let base_res = crate::resource::test_texture_flags(256, 256, 42, 0, RENDER_TARGET | UNORDERED);
        let (_, rt_uav) = crate::resource::texture_memory(base_res).expect("rt_uav desc");
        let mut srv_diff_swizzle = rt_uav;
        srv_diff_swizzle.format = 67; // R9G9B9E5
        srv_diff_swizzle.flags = 0;
        srv_diff_swizzle.layout = 0;
        let mut rt_explicit_layout = rt_uav;
        rt_explicit_layout.flags = RENDER_TARGET;
        rt_explicit_layout.layout = 0x105;

        let t1 = texture_of(mem_a, &rt_uav).expect("RT+UAV target");
        assert!(t1.target);
        assert!(t1.est_bytes > 0, "target tracks real Metal allocatedSize");
        let dedup_before = target_stats().1;
        let t2 = texture_of(mem_a, &srv_diff_swizzle).expect("SRV view of same target memory");
        let t3 = texture_of(mem_a, &rt_explicit_layout).expect("explicit-layout RT at same memory");
        assert!(Arc::ptr_eq(&t1, &t2), "SRV with different automatic swizzle shares existing target");
        assert!(Arc::ptr_eq(&t1, &t3), "RT with explicit layout shares existing target");
        assert!(target_stats().1 >= dedup_before, "dedup counter updated");

        // Reverse order: non-target copy created first, then RT+UAV created at same memory
        // replaces/upgrades it and releases the old backing once tokens finish.
        let mem_b = 0x55a0_2000_0000usize;
        let mut copy_first = rt_uav;
        copy_first.format = 28;
        copy_first.flags = 0;
        copy_first.layout = 0;
        let mut rt_second = copy_first;
        rt_second.flags = RENDER_TARGET | UNORDERED;
        let old = texture_of(mem_b, &copy_first).expect("copy first");
        let weak_old = Arc::downgrade(&old);
        drop(old);
        let freed_before = target_stats().0;
        let upgraded = texture_of(mem_b, &rt_second).expect("upgraded target");
        assert!(upgraded.target);
        let _ = drain_remade();
        assert!(weak_old.upgrade().is_none(), "replaced texture released after finished token");
        assert!(target_stats().0 > freed_before, "remade_freed incremented");

        // Submission-token deferral: an uncompleted future token holds `old` in REMADE
        // until drained once completed.
        let weak_up = Arc::downgrade(&upgraded);
        let future_tok = super::super::queue::pending_token().saturating_add(10_000);
        let forgotten_before = target_stats().3;
        forget_at(mem_a as u64);
        forget_at(mem_b as u64);
        let _ = drain_remade();
        assert!(cached(mem_a, &rt_uav).is_none(), "forget_at removed target A");
        assert!(cached(mem_b, &rt_second).is_none(), "forget_at removed target B");
        assert!(target_stats().3 >= forgotten_before + 2, "targets_forgotten counted both targets");

        // Hold upgraded explicitly in REMADE behind a future token, verify remade() reports it,
        // then clear it via token 0 retirement.
        retire_remade_at(future_tok, upgraded);
        let (rem_cnt, rem_bytes) = remade();
        assert!(rem_cnt >= 1 && rem_bytes > 0, "in-flight token keeps remade texture alive");
        // Pop our synthetic future token so it doesn't pollute later tests.
        {
            let mut q = REMADE.lock().unwrap_or_else(|e| e.into_inner());
            q.retain(|(tok, ..)| *tok != future_tok);
        }
        assert!(weak_up.upgrade().is_none(), "target dropped cleanly");
        drop((t1, t2, t3));
    }

    /// Depth textures of the same shape/format share one pooled depth twin
    /// (in `rt_heaps`, never `copy_heap`), and switching ownership flushes the
    /// prior owner back to its depth texture so both keep distinct GPU texels.
    /// Wine, Metal.
    #[test]
    fn shared_depth_twins_pool_planes_and_preserve_distinct_gpu_texels() {
        let name = "shared_depth_twins_pool_planes_and_preserve_distinct_gpu_texels";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let res1 = crate::resource::test_texture_flags(64, 64, 55, 1, DEPTH_FLAG | UNORDERED); // D16_UNORM
        let res2 = crate::resource::test_texture_flags(64, 64, 55, 1, DEPTH_FLAG | UNORDERED);
        let (mem1, _) = crate::resource::texture_memory(res1).expect("mem1");
        let (mem2, _) = crate::resource::texture_memory(res2).expect("mem2");
        let d1 = texture(res1).expect("d1");
        let d2 = texture(res2).expect("d2");
        assert!(!Arc::ptr_eq(&d1, &d2));

        let twin1 = d1.depth_twin().expect("twin1");
        let twin2 = d2.depth_twin().expect("twin2");
        assert!(
            Arc::ptr_eq(&twin1.planes[0], &twin2.planes[0]),
            "two D16 depth targets of identical shape must share one twin plane"
        );
        let (twin_cnt, twin_bytes) = depth_twins();
        assert!(twin_cnt >= 1 && twin_bytes > 0, "depth_twins reports pooled twin bytes");

        // Write 0x1234 to d1 via shared twin, hand off ownership to d2 (auto-flushes d1!),
        // write 0x5678 to d2 via the SAME shared twin, flush d2, then read back both!
        let p0 = &twin1.planes[0];
        let v0 = p0.view((p0.format, kind::TWO, 0, 1, 0, 1, 0)).expect("v0");
        let bpr = (64 * 2u64).next_multiple_of(256);
        let out1 = m.new_buffer((bpr * 64).next_multiple_of(65536) as usize).expect("out1");
        let out2 = m.new_buffer((bpr * 64).next_multiple_of(65536) as usize).expect("out2");
        let mut s = Stream::default();
        // Segment 1: d1 claims shared twin and writes 0x1234.
        d1.prepare_shared_twin(true, &mut s);
        s.clear_uav(2, v0.handle, 0, 64 | (64 << 32), 1, [0x1234, 0, 0, 0]);
        twin1.newer.store(TWIN, Ordering::Relaxed);
        s.barrier();
        // Segment 2: d2 claims shared twin -> must flush d1's 0x1234 into d1 first!
        d2.prepare_shared_twin(true, &mut s);
        assert_eq!(twin1.newer.load(Ordering::Relaxed), DEPTH, "d1 flushed to DEPTH on handoff");
        s.clear_uav(2, v0.handle, 0, 64 | (64 << 32), 1, [0x5678, 0, 0, 0]);
        twin2.newer.store(TWIN, Ordering::Relaxed);
        s.barrier();
        // Flush d2 -> depth, then read back d1 and d2 through the shared twin.
        assert!(d2.record_twin_sync(true, &mut s));
        s.barrier();
        assert!(d1.record_twin_sync(false, &mut s));
        s.barrier();
        s.download(p0.handle, 0, 0, [0, 0, 0], [64, 64, 1], out1.handle, 0, bpr, bpr * 64);
        s.barrier();
        assert!(d2.record_twin_sync(false, &mut s));
        s.barrier();
        s.download(p0.handle, 0, 0, [0, 0, 0], [64, 64, 1], out2.handle, 0, bpr, bpr * 64);

        let err_before = m.errors();
        let serial = m.submit(&mut s).expect("submit shared twin test");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), err_before, "shared depth twin sync had no GPU errors");

        // SAFETY: GPU finished; inspect texel (0, 0) of both readbacks.
        let got1 = unsafe { u16::from_le_bytes(*(out1.cpu as *const [u8; 2])) };
        // SAFETY: as above, of the second readback.
        let got2 = unsafe { u16::from_le_bytes(*(out2.cpu as *const [u8; 2])) };
        assert_eq!(got1, 0x1234, "d1 preserved its own texels across shared twin handoff");
        assert_eq!(got2, 0x5678, "d2 wrote and preserved its own texels");

        m.release(out1.handle);
        m.release(out2.handle);
        drop((d1, d2));
        forget_at(mem1 as u64);
        forget_at(mem2 as u64);
        let _ = drain_remade();
    }

    /// Overlapping transient placed render targets alias via `makeAliasable`
    /// inside `alias_rt_heaps` without unbounded heap growth, while preserving
    /// distinct sequential GPU writes; empty heaps prune and commit residency
    /// cleanly, and explicit residency evictions are accounted in `evicted_bytes`.
    /// Wine, Metal.
    #[test]
    fn overlapping_transient_rts_alias_via_make_aliasable_and_heaps_prune() {
        let name = "overlapping_transient_rts_alias_via_make_aliasable_and_heaps_prune";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let mem = 0x55b0_0000_0000usize;
        // Two overlapping transient targets at the SAME console address with
        // different shapes/formats: A = 1024x1024 RGBA8 (4 MiB), B = 512x512 RGBA16F (2 MiB).
        let res_a = crate::resource::test_texture_flags(1024, 1024, 28, 0, RENDER_TARGET | UNORDERED);
        let res_b = crate::resource::test_texture_flags(512, 512, 10, 0, RENDER_TARGET | UNORDERED);
        let (_, desc_a) = crate::resource::texture_memory(res_a).expect("desc_a");
        let (_, desc_b) = crate::resource::texture_memory(res_b).expect("desc_b");
        let out_a = m.new_buffer(65536).expect("out_a");
        let out_b = m.new_buffer(65536).expect("out_b");

        let evicts_before = alias_stats().0;
        let err_before = m.errors();
        for round in 0..8u32 {
            let ta = texture_of(mem, &desc_a).expect("ta");
            let mut sa = Stream::default();
            let va = ta.view((format::mtl::RGBA8_UNORM, kind::TWO, 0, 1, 0, 1, 0)).expect("va");
            sa.clear_uav(2, va.handle, 0, 16 | (16 << 32), 1, [0x3f80_0000, 0, 0, 0x3f80_0000]);
            sa.barrier();
            sa.download(ta.handle, 0, 0, [0, 0, 0], [1, 1, 1], out_a.handle, 0, 256, 256);
            let _ = m.submit(&mut sa).expect("submit A");

            let tb = texture_of(mem, &desc_b).expect("tb");
            assert!(cached(mem, &desc_a).is_none(), "creating overlapping B evicted A");
            let mut sb = Stream::default();
            let vb = tb.view((format::mtl::RGBA16_FLOAT, kind::TWO, 0, 1, 0, 1, 0)).expect("vb");
            sb.clear_uav(2, vb.handle, 0, 16 | (16 << 32), 1, [0, 0x3f80_0000, 0, 0x3f80_0000]);
            sb.barrier();
            sb.download(tb.handle, 0, 0, [0, 0, 0], [1, 1, 1], out_b.handle, 0, 256, 256);
            let last_serial = m.submit(&mut sb).expect("submit B");
            assert!(m.wait(last_serial, std::time::Duration::from_secs(5)) >= last_serial);
            if round == 7 {
                // SAFETY: GPU finished; check first pixel of A (red=255, green=0) and B (red=0, green=1.0 half).
                let pa = unsafe { *(out_a.cpu as *const [u8; 4]) };
                // SAFETY: as above, of B's readback.
                let pb = unsafe { *(out_b.cpu as *const [u16; 4]) };
                assert_eq!(pa[0], 255, "A rendered red");
                assert_eq!(pa[1], 0, "A had zero green");
                assert_eq!(pb[0], 0, "B had zero red");
                assert_eq!(pb[1], 0x3c00, "B rendered 1.0f16 green");
            }
            drop((ta, tb));
        }
        assert_eq!(m.errors(), err_before, "aliased RT ping-pong produced zero GPU errors");
        assert!(alias_stats().0 >= evicts_before + 14, "overlapping targets evicted & marked aliasable");

        // 8 rounds of 4 MiB + 2 MiB = 48 MiB total allocations must fit in a single 32 MiB alias heap!
        let res_now = m.residency();
        assert!(
            res_now.alias_rt_bytes <= 32 << 20,
            "alias_rt_heaps stayed bounded at {} MiB (<= 32 MiB) across 8 ping-pong rounds",
            res_now.alias_rt_bytes >> 20
        );

        // Verify explicit residency eviction accounting (`evicted_bytes`).
        let ex_buf = m.new_buffer_exclusive(2 << 20).expect("exclusive 2 MiB buffer");
        let before_evict = m.residency().evicted_bytes;
        let after_out = m.resident(ex_buf.handle, false);
        assert!(
            after_out.evicted_bytes >= before_evict + (2 << 20),
            "evicted_bytes tracked explicit removal ({} -> {})",
            before_evict,
            after_out.evicted_bytes
        );
        let after_in = m.resident(ex_buf.handle, true);
        assert!(
            after_in.evicted_bytes <= before_evict,
            "evicted_bytes cleared on re-add ({} vs {})",
            after_in.evicted_bytes,
            before_evict
        );

        m.release(ex_buf.handle);
        m.release(out_a.handle);
        m.release(out_b.handle);
        forget_at(mem as u64);
        let _ = drain_remade();
    }

    /// SSD texture cache: hit skips CPU detiling and uploads bit-identical
    /// texels via clean read-only mmap; bytes modified strictly between sample
    /// points are caught by lazy background `blake3` verification (and inline
    /// for <=64 KiB) so stale data is never kept; LRU eviction enforces the
    /// byte cap; low-detail copies prewarm the SSD cache so upgrades hit with
    /// zero CPU detiles. Wine, Metal.
    #[test]
    fn ssd_texcache_hits_without_detile_catches_stale_evicts_lru_and_speeds_upgrades() {
        let name = "ssd_texcache_hits_without_detile_catches_stale_evicts_lru_and_speeds_upgrades";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let dir = tempfile::tempdir().expect("texcache tempdir");
        let tc = super::super::texcache::TexCache::open_at(dir.path().to_path_buf(), 8 << 20, 4096)
            .expect("open test texcache");
        let _guard = super::super::texcache::install_test_cache(tc.clone());

        // 1. 256x256 BGRA8 with full mip chain (~349 KiB > 64 KiB -> lazy verify path).
        let res = crate::resource::test_texture(256, 256, 87, 0);
        let (_, mut desc) = crate::resource::texture_memory(res).expect("desc");
        desc.mip_levels = 0;
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        // SAFETY: fresh allocation of ours.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(29) ^ (i >> 4)) | 1) as u8;
            }
        }

        // First copy: cache miss -> CPU detile -> background SSD write.
        let detiles0 = TEST_DETILES.load(Ordering::Relaxed);
        let t1 = Arc::new(make(mem as usize, &desc, 0, false).expect("t1"));
        let mut s1 = Stream::default();
        let staged1 = t1.refresh_arc(1, &mut s1).expect("t1 staged");
        let bytes1 = staged1.bytes();
        assert!(TEST_DETILES.load(Ordering::Relaxed) > detiles0, "cold miss ran CPU detile");
        tc.flush_workers();
        let st1 = tc.stats();
        assert_eq!(st1.misses, 1, "first upload recorded 1 miss");
        assert_eq!(st1.writes, 1, "background writer wrote 1 file");
        assert!(st1.disk_bytes > 0);
        drop((staged1, t1));

        // Second copy: cache HIT -> ZERO CPU detiles, bit-identical staged bytes!
        let detiles1 = TEST_DETILES.load(Ordering::Relaxed);
        let t2 = Arc::new(make(mem as usize, &desc, 0, false).expect("t2"));
        let mut s2 = Stream::default();
        let staged2 = t2.refresh_arc(2, &mut s2).expect("t2 staged from mmap");
        assert_eq!(TEST_DETILES.load(Ordering::Relaxed), detiles1, "cache hit ran ZERO CPU detiles");
        assert_eq!(staged2.bytes(), bytes1, "mmap hit produced bit-identical linear texels");
        // Submit to real Metal GPU to prove zero GPU errors on mmap-staged upload.
        let err_before = m.errors();
        let serial = m.submit(&mut s2).expect("submit mmap upload");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), err_before, "mmap upload succeeded with zero GPU errors");
        tc.flush_workers();
        let st2 = tc.stats();
        assert_eq!(st2.hits, 1, "recorded 1 cache hit");
        assert_eq!(st2.stale, 0, "lazy full blake3 verified clean");
        drop((staged2, t2));

        // 2. Stale detection (lazy background verify): flip bytes strictly
        // BETWEEN sample points so `sample_hash` stays identical!
        let tlen = layout.size as usize;
        let last_off = tlen - 64;
        let sample0_end = 64usize;
        let sample1_start = (last_off / 15) & !7;
        assert!(sample1_start > sample0_end + 16, "interior gap between sample 0 and sample 1");
        let gap_off = sample0_end + 8;
        // SAFETY: inside `mem`.
        unsafe {
            *mem.add(gap_off) ^= 0xff;
            *mem.add(gap_off + 1) ^= 0xaa;
        }
        let t3 = Arc::new(make(mem as usize, &desc, 0, false).expect("t3"));
        let mut s3 = Stream::default();
        let _staged3 = t3.refresh_arc(3, &mut s3).expect("t3 initial hit before lazy check");
        tc.flush_workers();
        assert_eq!(tc.stats().stale, 1, "lazy verifier caught interior modification and deleted stale entry");
        assert!(has_untried(), "stale texture was automatically re-queued for fresh detile");
        let detiles_before_retry = TEST_DETILES.load(Ordering::Relaxed);
        let mut s_retry = Stream::default();
        let _retry_stagings = refresh_untried(4, &mut s_retry);
        assert!(
            TEST_DETILES.load(Ordering::Relaxed) > detiles_before_retry,
            "automatic retry bypassed stale cache and ran fresh CPU detile"
        );
        tc.flush_workers();
        drop(t3);

        // 3. Low-detail -> full upgrade hits SSD cache prewarmed on background worker!
        // SAFETY: set before cull_on is checked.
        unsafe { std::env::set_var("MIX_METAL_TEXTURE_CULL", "1") };
        if cull_on() {
            let res_hi = crate::resource::test_texture(512, 512, 87, 0);
            let (_, mut desc_hi) = crate::resource::texture_memory(res_hi).expect("desc_hi");
            desc_hi.mip_levels = 0;
            let layout_hi = crate::resource::texture_layout(&desc_hi).expect("layout_hi").planes[0].layout.clone();
            let len_hi = (layout_hi.size as usize).next_multiple_of(1 << 16);
            // SAFETY: fresh allocation of ours.
            let mem_hi = unsafe { VirtualAlloc(std::ptr::null(), len_hi, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem_hi.is_null());
            // SAFETY: inside `mem_hi`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem_hi, layout_hi.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(17) ^ (i >> 3)) | 1) as u8;
                }
            }
            // Room for a low-detail copy and no more: the whole chain (1 MiB
            // at 512²) is refused, and the copy is made of the smaller mips it
            // may hold (`low_detail_bytes`, 256 KiB on a Mac under 32 GiB of
            // memory, 512 KiB above it). What `try_reserve` counts against the
            // cap is `copy_bytes` plus the copies retired and not yet released
            // (`grave_copy_bytes`), so the room is measured over both.
            let cap_low = copy_bytes() + grave_copy_bytes() + super::low_detail_bytes();
            TEST_CAP.store(cap_low, Ordering::Release);
            let low = texture_of(mem_hi as usize, &desc_hi).expect("low-detail copy");
            assert!(low.detail().0 > 0, "made as low-detail copy");
            let mut s_low = Stream::default();
            let _ = low.refresh_arc(5, &mut s_low);
            tc.flush_workers(); // Background worker pre-detiles full mip chain onto SSD!
            TEST_CAP.store(copy_bytes() + (8 << 20), Ordering::Release);
            cull(crate::frame::current().saturating_add(1));
            let whole = texture_of(mem_hi as usize, &desc_hi).expect("upgraded full copy");
            assert_eq!(whole.detail().0, 0, "upgraded to full mip chain");
            let detiles_pre_upgrade = TEST_DETILES.load(Ordering::Relaxed);
            let hits_pre_upgrade = tc.stats().hits;
            let mut s_up = Stream::default();
            let staged_up = whole.refresh_arc(6, &mut s_up).expect("upgraded full upload");
            assert_eq!(
                TEST_DETILES.load(Ordering::Relaxed),
                detiles_pre_upgrade,
                "low-detail -> full upgrade uploaded from prewarmed SSD mmap with ZERO CPU detiles"
            );
            assert_eq!(tc.stats().hits, hits_pre_upgrade + 1, "upgrade counted as SSD cache hit");
            drop((staged_up, whole));
            forget_copy(&low);
            TEST_CAP.store(0, Ordering::Release);
            // SAFETY: ours.
            unsafe { VirtualFree(mem_hi.cast(), 0, MEM_RELEASE) };
        }
        // SAFETY: ours.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        drop(_guard);

        // 4. LRU eviction under a tight byte cap (150 KiB cap with three ~64 KiB files).
        let lru_dir = tempfile::tempdir().expect("lru tempdir");
        let lru_cap = 150u64 << 10;
        let lru_tc = super::super::texcache::TexCache::open_at(lru_dir.path().to_path_buf(), lru_cap, 4096)
            .expect("open lru texcache");
        let _lru_guard = super::super::texcache::install_test_cache(lru_tc.clone());
        let mut lru_mems = Vec::new();
        let res_l = crate::resource::test_texture(128, 128, 87, 0);
        let (_, desc_l) = crate::resource::texture_memory(res_l).expect("desc_l");
        let layout_l = crate::resource::texture_layout(&desc_l).expect("layout_l").planes[0].layout.clone();
        let len_l = (layout_l.size as usize).next_multiple_of(1 << 16);
        for seed in [1u8, 2, 3] {
            // SAFETY: fresh allocation of ours.
            let p = unsafe { VirtualAlloc(std::ptr::null(), len_l, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!p.is_null());
            // SAFETY: inside `p`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(p, layout_l.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(13) as u8).wrapping_add(seed) | 1;
                }
            }
            lru_mems.push(p);
        }
        // Write A, write B, hit A (making B the LRU victim), then write C -> B evicted, A & C stay!
        for (idx, frame) in [(0usize, 10u64), (1, 11), (0, 12), (2, 13)] {
            let t = Arc::new(make(lru_mems[idx] as usize, &desc_l, 0, false).expect("lru tex"));
            let mut s = Stream::default();
            let _ = t.refresh_arc(frame, &mut s);
            lru_tc.flush_workers();
        }
        let lru_st = lru_tc.stats();
        assert!(lru_st.evicts >= 1, "LRU cap evicted oldest entry ({lru_st:?})");
        assert!(lru_st.disk_bytes <= lru_cap, "disk bytes {} stayed under cap {lru_cap}", lru_st.disk_bytes);
        // Verify A is still a hit!
        let hits_before_a = lru_tc.stats().hits;
        let ta_check = Arc::new(make(lru_mems[0] as usize, &desc_l, 0, false).expect("ta_check"));
        let mut s_a = Stream::default();
        let _ = ta_check.refresh_arc(14, &mut s_a);
        assert_eq!(lru_tc.stats().hits, hits_before_a + 1, "recently-used A survived LRU eviction");
        for p in lru_mems {
            // SAFETY: ours.
            unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
        }
        reset_for_test();
    }

    #[test]
    fn an_external_texture_holds_its_levels_from_first_and_is_never_refreshed() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED an_external_texture_holds_its_levels_from_first_and_is_never_refreshed: no Metal bridge");
            return;
        };
        let res = crate::resource::test_texture_mips(64, 64, 28, 1, 4);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        let before = EXTERNAL_BYTES.load(Ordering::Acquire);
        let copies = copy_bytes();
        let name = (crate::larp_mips::HANDLE | 7) as usize;
        let t = external_texture_chain(name, &desc, 1, 0).expect("an external texture");
        assert_eq!((t.width, t.height, t.mips, t.first_mip, t.memory), (32, 32, 3, 1, name));
        assert!(EXTERNAL_BYTES.load(Ordering::Acquire) > before, "counted as external bytes");
        assert_eq!(copy_bytes(), copies, "not charged to the copy cap");
        assert!(t.take_dirty_inner(1, true).is_none(), "never refreshed from title memory");
        assert!(external_texture_chain(name, &desc, 4, 0).is_none(), "no levels from past the last");
        m.release(t.handle);
    }
}
