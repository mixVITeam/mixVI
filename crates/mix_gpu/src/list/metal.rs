//! mac: the title's command lists recorded for Metal (`MIX_GPU=metal`).
//!
//! A list gets its own method table here ([`table`]): the same slots as
//! [`super::list_table`], the commands recorded into plain command streams
//! (`crate::metal::Stream`) instead of a host D3D12 list. A list is cut
//! into segments where it waits for a memory value after commands, as on
//! the D3D12 path; the queues run segments in order once their waits hold
//! (`crate::queue`, `crate::hold`).
//!
//! What each draw or dispatch binds is worked out when it is recorded, from
//! the pipeline's layout (`crate::pipeline::layout`): each stage's root
//! arguments (user data by the D3D12 path's rules, root views as GPU
//! addresses of title memory) and the view and sampler heaps' Metal twins
//! (`crate::descriptor::metal`), whose view heap twin holds the page table
//! and view addresses of shaders reading title memory at addresses they
//! compute (`crate::metal::pages`). Render passes follow the render targets.
//!
//! Not recorded yet, and counted ([`dropped`]): indirect calls of other
//! signatures, texture copies of depth, resolves, unordered-access clears,
//! draws in topologies Metal has not, and what needs a page table where a
//! view heap's twin has none (root views read through the heap, title
//! memory).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{List, list_table};
use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use crate::hold::ValueWait;
use crate::metal::stream::{Attachment, RenderStage};
use crate::metal::texture::MetalTexture;
use crate::metal::{Handle, Stream, format};
use crate::object::This;
use crate::queue::Written;
use mix_shader::emit::root::{ParamKind, Visibility};
use mix_shader::native::RootType;

#[path = "metal_material.rs"]
mod material;
#[path = "metal_bvh.rs"]
mod bvh;
#[path = "metal_probe.rs"]
mod probe;
pub(crate) use probe::gather_store_trace_origin;

/// A render target or depth view: the attachment, its Metal texture, the
/// view's size and level, and the title's format.
type AttachmentView = (Attachment, Arc<MetalTexture>, (u32, u32), u32, u64);

/// A colour attachment's Metal texture, level and format.
type ColorMeta = (Attachment, Arc<MetalTexture>, u32, u64);

/// The rectangle expansion a draw asks for, if it asks for one.
type Expand = Option<(u32, u32, Option<(u64, bool, i32)>)>;

/// Expanded vertex buffer for a rectangle-list draw with an input layout:
/// filled at submission time via `crate::primitive::expand_rects` so updates
/// written by the title between recording and submission are seen.
pub(crate) struct RectExpand {
    src_va: u64,
    src_size: usize,
    dst_ptr: *mut u8,
    rects: usize,
    stride: usize,
    elements: Vec<(u32, u32)>,
    /// Optional `(index_va, wide_32bit, base_vertex)` for indexed rectangle draws.
    indexed: Option<(u64, bool, i32)>,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for RectExpand {}
// SAFETY: as for `Send`: it points into the Metal shared buffer `handle`, owned here.
unsafe impl Sync for RectExpand {}

impl Drop for RectExpand {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A temporary Metal buffer kept alive until its owning segment finishes on the GPU.
struct TempBuffer(Handle);

impl Drop for TempBuffer {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.0);
        }
    }
}

/// CPU-to-GPU staging copy for a `CopyTextureRegion` whose source title buffer
/// lives outside wrapped memory: filled from title memory at submission time.
pub(crate) struct BufferUpload {
    src_va: u64,
    dst_ptr: *mut u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferUpload {}
// SAFETY: as for `Send`: it points into the Metal shared buffer `handle`, owned here.
unsafe impl Sync for BufferUpload {}

impl Drop for BufferUpload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// GPU-to-CPU staging copy for a `CopyTextureRegion` whose destination title
/// buffer lives outside wrapped memory: copied into title memory on completion.
pub(crate) struct BufferDownload {
    dst_va: u64,
    src_ptr: *const u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `src_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferDownload {}
// SAFETY: as for `Send`: it points into the Metal shared buffer `handle`, owned here.
unsafe impl Sync for BufferDownload {}

impl Drop for BufferDownload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A depth texture's use in a segment: which side its first use needs,
/// an optional second side needed before any write in the segment, and
/// which side the segment left newer (`None`: unchanged).
pub(crate) struct TwinUse {
    pub(crate) depth: Arc<MetalTexture>,
    pub(crate) first: u8,
    pub(crate) late: Option<u8>,
    pub(crate) last: Option<u8>,
}

/// Submission-order depth-twin transition (matches `crate::twin::submitted`):
/// returns `(Some(to_depth), after_newer)` when a prelude sync is needed.
pub(crate) fn twin_submitted(first: u8, late: Option<u8>, last: Option<u8>, newer: u8) -> (Option<bool>, u8) {
    use crate::metal::texture::{BOTH, DEPTH, TWIN};
    let copy = if newer == DEPTH && (first == TWIN || late == Some(TWIN)) {
        Some(false)
    } else if newer == TWIN && (first == DEPTH || late == Some(DEPTH)) {
        Some(true)
    } else {
        None
    };
    let start = if copy.is_some() { BOTH } else { newer };
    (copy, last.unwrap_or(start))
}

/// What a list has recorded and keeps until the queue has run it.
#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) stream: Stream,
    /// Identifies a recorded segment in the opt-in pre-skin handoff trace.
    pub(crate) preskin_trace_id: u64,
    /// This segment has recorded packed skinning since its last guest barrier.
    preskin_batch: bool,
    /// The waits at its start.
    pub(crate) waits: Vec<ValueWait>,
    /// Bottom-of-pipe writes and query values, stored once the GPU has run it.
    pub(crate) after: Vec<(u64, Written, usize)>,
    /// Depth/stencil textures used in this segment, synced at submission in order.
    pub(crate) twin_uses: Vec<TwinUse>,
    /// Final owner of each set of shared planes, in recording order.
    pub(crate) twin_owners: std::collections::HashMap<usize, Arc<MetalTexture>>,
    /// What its commands name, kept alive until then.
    pub(crate) keep: Vec<Arc<MetalTexture>>,
    /// Staging memory of the uploads it records (copy sources brought up
    /// to date), kept until then.
    staging: Vec<crate::metal::texture::Staging>,
    /// Rectangle-list vertex expansions to run before submission.
    rect_expands: Vec<RectExpand>,
    /// Unwrapped buffer-to-texture staging uploads populated before submission.
    buffer_uploads: Vec<BufferUpload>,
    /// Unwrapped texture-to-buffer staging downloads copied back on completion.
    buffer_downloads: Vec<BufferDownload>,
    target_dumps: Vec<probe::TargetDump>,
    /// `MIX_TEXTURE_BACK` GPU->CPU texture copy-backs tiled into title memory on completion.
    pub(crate) texbacks: Vec<Arc<crate::texback::MetalBack>>,
    /// mac (`MIX_VISHAIR_PROBE`): the hair's visibility output, downloaded
    /// once a window and counted on completion (never written back).
    pub(crate) snapshots: Vec<Arc<crate::texback::Snapshot>>,
    /// mac (`MIX_STENCIL_PROBE`): the stencil planes copied out once a
    /// window, tallied on completion (never written back).
    stencil_reads: Vec<crate::stencil_probe::Read>,
    /// Title memory ranges written directly on the GPU (`copy_memory`, `t2b`),
    /// notified to `crate::watch` once the segment finishes.
    gpu_writes: Vec<(usize, usize)>,
    /// Temporary GPU buffers (e.g. uncompressed <-> BC texture copies).
    temp_buffers: Vec<TempBuffer>,
    /// List upload allocations (0x4a0) kept alive until this segment finishes on the GPU.
    uploads: Vec<Arc<super::Upload>>,
    /// The wraps and spans its commands name, kept alive while it lives.
    pub(crate) pins: crate::metal::memory::Pins,
    /// `memory::epochs()` captured before the first command in this segment was
    /// recorded (`unmap_epoch == 0`: no commands yet). Checked through
    /// `memory::segment_valid` at submission: only unmapping one of `pins`'
    /// own wraps (or growing one right at a clipped root view) forces
    /// re-resolution, unless `MIX_METAL_FINE_EPOCHS=0` asks for the whole
    /// comparison, where any of either does.
    pub(crate) unmap_epoch: u64,
    pub(crate) grow_epoch: u64,
}

impl Segment {
    /// Expands any recorded rectangle-list input-layout vertex buffers and fills
    /// any unwrapped buffer-to-texture staging uploads from live title memory
    /// before submission.
    pub(crate) fn expand_rects(&self) {
        for r in &self.rect_expands {
            let in_bytes = r.rects.saturating_mul(3).saturating_mul(r.stride);
            let out_bytes = r.rects.saturating_mul(6).saturating_mul(r.stride);
            if in_bytes == 0 || out_bytes == 0 {
                continue;
            }
            let mut src = vec![0u8; in_bytes];
            let ok = if let Some((idx_va, wide, base)) = r.indexed {
                let count = r.rects.saturating_mul(3);
                let idx_stride = if wide { 4 } else { 2 };
                let mut raw_idx = vec![0u8; count.saturating_mul(idx_stride)];
                if crate::host::read_into(idx_va as *const u8, &mut raw_idx) {
                    let max_vtx = r.src_size.checked_div(r.stride).unwrap_or(0);
                    for i in 0..count {
                        let raw = if wide {
                            u32::from_le_bytes(raw_idx[i * 4..i * 4 + 4].try_into().unwrap()) as i64
                        } else {
                            u16::from_le_bytes(raw_idx[i * 2..i * 2 + 2].try_into().unwrap()) as i64
                        };
                        let vtx = raw + i64::from(base);
                        if vtx >= 0 && (max_vtx == 0 || (vtx as usize) < max_vtx) {
                            let va = r.src_va.wrapping_add((vtx as u64).wrapping_mul(r.stride as u64));
                            let dst_slice = &mut src[i * r.stride..(i + 1) * r.stride];
                            let _ = crate::host::read_into(va as *const u8, dst_slice);
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                crate::host::read_into(r.src_va as *const u8, &mut src)
            };
            if ok {
                // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `out_bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(r.dst_ptr, out_bytes) };
                crate::primitive::expand_rects(&src, dst, r.stride, &r.elements);
            }
        }
        for u in &self.buffer_uploads {
            if u.len == 0 {
                continue;
            }
            // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `u.len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(u.dst_ptr, u.len) };
            let _ = crate::host::read_into(u.src_va as *const u8, dst);
        }
    }

    /// Copies any unwrapped texture-to-buffer staging downloads back into title
    /// memory once the GPU has finished running this segment, and notifies
    /// `crate::watch` of any GPU writes into title memory.
    pub(crate) fn finish_downloads(&self) {
        for dump in &self.target_dumps { dump.finish(); }
        // mac (`MIX_STENCIL_PROBE`): what the copied stencil planes hold, as
        // the GPU left them, counted here and nowhere else (`crate::stencil_probe`).
        for read in &self.stencil_reads {
            crate::stencil_probe::note(read.plane());
        }
        for d in &self.buffer_downloads {
            if d.len > 0 {
                let _writing = crate::watch::writing(d.dst_va as usize, d.len);
                crate::host::copy_mapped(d.dst_va as *mut u8, d.src_ptr, d.len, true);
            }
        }
        for &(at, len) in &self.gpu_writes {
            crate::watch::notify_written(at, len);
        }
    }
}

/// Root views a stage's argument bytes hold ([`Recording::arguments`]):
/// resolved again at submission (`metal::stream::Stream::fix_bytes`).
type ArgFixes = Vec<crate::metal::stream::ArgFix>;

// SAFETY: the stream's words and bytes are plain memory; textures are shared.
unsafe impl Send for Segment {}
// SAFETY: as above.
unsafe impl Sync for Segment {}

/// A root argument the title set.
#[derive(Clone, Debug, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64),
}

/// The open render pass: its colour and depth records, and size for targetless passes.
#[derive(Clone, Copy, PartialEq)]
struct PassKey {
    colors: [Option<(usize, [u32; 7])>; 8],
    depth: Option<(usize, [u32; 7])>,
    no_target_size: (u32, u32),
}

/// A full-target `ClearRenderTargetView` / `ClearDepthStencilView` deferred so
/// the next `pass()` targeting the same subresource can merge it into
/// `MTLLoadActionClear` instead of opening an empty store+reload render pass.
struct PendingClear {
    resource: This,
    a: Attachment,
    tex: Arc<MetalTexture>,
    size: (u32, u32),
    slice_count: u32,
    view_format: u64,
    depth: bool,
    flags: u32,
    color: [f32; 4],
    dval: f32,
    sval: u8,
}

// SAFETY: `resource` is only used for pointer identity comparison, never dereferenced.
unsafe impl Send for PendingClear {}

/// One list's recording.
#[derive(Default)]
pub(crate) struct Recording {
    /// Segments closed before the current one (cut at waits), in order.
    done: Vec<Arc<Segment>>,
    current: Segment,
    /// The root views the last [`Recording::arguments`] put in its bytes.
    arg_fixes: ArgFixes,
    pipeline: usize,
    /// Graphics (0) and compute (1) root arguments.
    roots: [Vec<Root>; 2],
    /// The view and sampler heaps.
    heaps: [usize; 2],
    /// Cached `(start, end, step, twin)` for bound `[view, sampler]` heaps.
    heap_spans: [Option<(u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)>; 2],
    /// Reusable scratch buffers for `arguments_into` (avoiding per-draw/dispatch Vec allocs).
    arg_buf: Vec<u8>,
    /// mac (`MIX_TINY_DISPATCH_OPT`): the last `CS_ZeroOperation` this
    /// list recorded, so a repeat of the same write right after it can be
    /// left out (`crate::tiny_dispatch::same_zero_write`).
    tiny_zero: Option<crate::tiny_dispatch::Remembered>,
    /// mac (`MIX_VISHAIR_CLEAR`): the texture the hair's visibility pass
    /// writes through `u10`, as the last `arguments_into` resolved that slot;
    /// taken by the dispatch that zeroes it once a frame.
    vis_out: Option<Arc<MetalTexture>>,
    /// mac (`MIX_UAV_STANDIN_FIX`): an unordered slot the last
    /// `arguments_into` named whose view is the port's stand-in — a stage
    /// that stores through it writes into the dummy — with the heap it is in,
    /// so the dispatch that follows asks once more after the makes this
    /// recording scheduled, and leaves itself out if it is still one
    /// (`crate::uav_standin`).
    uav_dummy: Option<(u32, &'static crate::descriptor::metal::MetalHeap)>,
    /// mac (`MIX_VISHAIR_PROBE`): the target the strand hair's draws
    /// rendered into this window, downloaded at the end of the pass they were
    /// in so its texels can be counted (`crate::vishair::note_strand_snapshot`).
    strand_target: Option<Arc<MetalTexture>>,
    stage_args: Vec<(RenderStage, Vec<u8>, ArgFixes)>,
    colors: Vec<Option<RtvRecord>>,
    depth: Option<RtvRecord>,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[u32; 4]>,
    topology: u32,
    blend: [f32; 4],
    stencil: u32,
    /// `OMSetSampleMaskX`'s quad mask, four bits for the four pixels of a
    /// 2x2 quad (`crate::mask_count::quads`); `None` keeps every pixel, as
    /// at the list's start.
    sample_mask: Option<u8>,
    index: Option<(u64, u32, u32)>,
    pass: Option<PassKey>,
    /// Thread counts of the dispatch being bound (`DispatchX` counted in threads).
    thread_counts: [u32; 3],
    /// The title's vertex buffers by slot (pipelines with input layouts).
    vertex: [Option<VertexView>; 16],
    /// Depth/stencil textures used in the current segment (keyed by `Arc::as_ptr`).
    twin_uses: std::collections::HashMap<usize, TwinUse>,
    /// Depth/stencil table descriptors discovered in `arguments()` for the current call.
    pending_twin_uses: Vec<(Arc<MetalTexture>, bool)>,
    /// `MIX_TEXTURE_BACK` textures written in the current segment, downloaded on segment close.
    texback_targets: Vec<crate::texback::MetalTarget>,
    /// Deferred full-target RTV/DSV clears merged into the next matching render pass.
    pending_clears: Vec<PendingClear>,
    /// mac (`MIX_METAL_DEAD_STORES`): this segment's commands as the rule
    /// needs to see them (`crate::dead_store`) — its render passes with their
    /// attachments and the memories their bindings resolve to — and, beside
    /// them, what the command being bound reads.
    steps: Vec<crate::dead_store::Step>,
    reads: Vec<usize>,
    reads_anything: bool,
    /// The step of the render pass that is open, pushed when it ends.
    pass_step: Option<crate::dead_store::Step>,
    /// Render state already emitted in the open pass (reset when a pass opens/ends).
    pass_rpipe: Option<(Handle, Handle)>,
    pass_probe_shaders: Option<std::collections::BTreeMap<String, u32>>,
    post_probe: Option<probe::PostDraw>,
    sun_probe: Option<probe::SunProbe>,
    hdr_compute_probe: Option<probe::PostDraw>,
    pass_raster: Option<(u64, u64, u64, [u32; 3], u64)>,
    pass_vp_dirty: bool,
    pass_sc_dirty: bool,
    pass_blend_dirty: bool,
    pass_sref_dirty: bool,
    /// Bitmask of vertex buffer slots already emitted in the open render pass.
    pass_vb_valid: u32,
    /// True when a barrier that breaks `K_PASS` indirect-clamp lookahead
    /// (any non-texture-only barrier) was emitted inside the open render pass.
    pass_saw_ind_barrier: bool,
    /// mac (`MIX_METAL_BARRIER_IN_PASS`): a guest barrier named one of the open
    /// pass's targets and left its encoder open, so the first draw into that
    /// pass that reads an attachment ends it (`crate::tile_pass`).
    pass_barrier_holds: bool,
    /// Epoch-validated per-segment wrap & root-view translation caches (cleared
    /// on segment close or `unmap_epoch` change so every hit is already pinned
    /// in `self.current.pins`; a `grow_epoch` change clears only the root-view
    /// entries, whose spans an adjacent wrap can extend).
    cache_unmap_epoch: u64,
    cache_grow_epoch: u64,
    caches: Option<Box<RecordingCaches>>,
}

const REC_WRAP_SETS: usize = 32;
const REC_ROOT_SLOTS: usize = 64;

#[derive(Clone, Copy)]
struct RecWrapEntry {
    stamp: u64,
    start: u64,
    end: u64,
    base: crate::metal::memory::Place,
}

impl RecWrapEntry {
    const EMPTY: Self = Self {
        stamp: 0,
        start: 0,
        end: 0,
        base: crate::metal::memory::Place {
            handle: 0,
            offset: 0,
            wrap_offset: 0,
            gpu: 0,
            left: 0,
            id: None,
            wrap_id: 0,
        },
    };

    #[inline]
    fn lookup(&self, stamp: u64, va: u64, end_need: u64) -> Option<crate::metal::memory::Place> {
        if self.stamp == stamp && va >= self.start && end_need <= self.end {
            let d = va - self.start;
            Some(crate::metal::memory::Place {
                handle: self.base.handle,
                offset: self.base.offset + d,
                wrap_offset: d,
                gpu: self.base.gpu + d,
                left: (self.end - va) as usize,
                id: self.base.id,
                wrap_id: self.base.wrap_id,
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct RecRootEntry {
    stamp: u64,
    va: u64,
    place: crate::metal::memory::Place,
}

impl RecRootEntry {
    const EMPTY: Self = Self {
        stamp: 0,
        va: 0,
        place: RecWrapEntry::EMPTY.base,
    };
}

struct ArgumentOverrides {
    mesh_group_word: Option<u32>,
    shadow_samples: Option<u64>,
}

struct RecordingCaches {
    stamp: u64,
    wrap_mru: RecWrapEntry,
    wrap_sets: [[RecWrapEntry; 2]; REC_WRAP_SETS],
    root_entries: [RecRootEntry; REC_ROOT_SLOTS],
}

impl RecordingCaches {
    fn new() -> Box<Self> {
        Box::new(Self {
            stamp: 1,
            wrap_mru: RecWrapEntry::EMPTY,
            wrap_sets: [[RecWrapEntry::EMPTY; 2]; REC_WRAP_SETS],
            root_entries: [RecRootEntry::EMPTY; REC_ROOT_SLOTS],
        })
    }

    fn clear_roots(&mut self) {
        for entry in &mut self.root_entries {
            entry.stamp = 0;
        }
    }

    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamp = 1;
            self.wrap_mru.stamp = 0;
            for set in &mut self.wrap_sets {
                set[0].stamp = 0;
                set[1].stamp = 0;
            }
            for entry in &mut self.root_entries {
                entry.stamp = 0;
            }
        }
    }
}

/// Root views by what went wrong (no wrap holds the address, its wrap ends
/// before the view's range does, a null view), and the shaders of the
/// first few: what the GPU would fault on (a root view has no bounds).
static ROOT_VIEW_MISSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn root_view_note(hash: &str, why: usize, address: u64, len: u64, left: u64) {
    if ROOT_VIEW_MISSES[why].fetch_add(1, Ordering::Relaxed) < 8 {
        let what = ["no wrap holds it", "its wrap ends first", "null"][why];
        tracing::warn!(hash, address = format_args!("{address:#x}"), len, left, "metal: a root view {what}");
    }
}

fn new_recording() -> Recording {
    Recording {
        blend: [1.0; 4],
        caches: Some(RecordingCaches::new()),
        ..Default::default()
    }
}

/// Runs `f` with list `this`'s recording for state-only methods (never calls
/// `memory::translate`, so skips `collecting_into` and timing overhead).
#[inline]
fn with_state(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(new_recording);
    f(&mut *r);
}

/// Runs `f` with list `this`'s recording for command methods that may resolve
/// title memory, pinning wraps directly into the current segment's `Pins`.
fn with(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(new_recording);
    let (unmap_epoch, grow_epoch) = crate::metal::memory::epochs();
    if r.current.unmap_epoch == 0 {
        r.current.unmap_epoch = unmap_epoch;
        r.current.grow_epoch = grow_epoch;
        r.cache_unmap_epoch = unmap_epoch;
        r.cache_grow_epoch = grow_epoch;
    } else if r.cache_unmap_epoch != unmap_epoch {
        if let Some(c) = r.caches.as_mut() {
            c.clear();
        }
        r.cache_unmap_epoch = unmap_epoch;
        r.cache_grow_epoch = grow_epoch;
    } else if r.cache_grow_epoch != grow_epoch {
        // Only a root view's span can be extended by a wrap arriving next to
        // it; a wrap translation is good for the life of its wrap.
        if let Some(c) = r.caches.as_mut() {
            c.clear_roots();
        }
        r.cache_grow_epoch = grow_epoch;
    }
    // Pin directly into `r.current.pins` so wraps already pinned by this
    // segment never touch `PIN_STATE` again.
    let mut pins = std::mem::take(&mut r.current.pins);
    crate::metal::memory::collecting_into(&mut pins, || f(&mut *r));
    r.current.pins = pins;
}

/// The list's segments to submit: those it closed, in order.
pub(crate) fn segments(this: This) -> Vec<Arc<Segment>> {
    // SAFETY: the queue passes lists the title submits.
    let list = unsafe { &*this.cast::<List>() };
    let r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    r.as_ref().map(|r| r.done.clone()).unwrap_or_default()
}

impl Recording {
    fn reset_pass_state(&mut self) {
        self.pass_rpipe = None;
        self.pass_raster = None;
        self.pass_vp_dirty = true;
        self.pass_sc_dirty = true;
        self.pass_blend_dirty = true;
        self.pass_sref_dirty = true;
        self.pass_vb_valid = 0;
        self.pass_saw_ind_barrier = false;
    }

    /// Closes an open render pass before an indirect draw if a barrier that
    /// blocks `K_PASS` indirect-clamp hoisting ran inside the pass, so the
    /// reopened pass clamps the indirect arguments after the barrier.
    fn prepare_render_indirect(&mut self) {
        if self.pass_saw_ind_barrier {
            self.end_pass();
        }
    }

    #[track_caller]
    fn translate_cached(&mut self, va: u64, len: u64) -> Option<crate::metal::memory::Place> {
        let caches = self.caches.get_or_insert_with(RecordingCaches::new);
        let stamp = caches.stamp;
        let set_idx = ((va >> 16) as usize) & (REC_WRAP_SETS - 1);
        if va != 0
            && let Some(end_need) = va.checked_add(len.max(1))
        {
            if let Some(p) = caches.wrap_mru.lookup(stamp, va, end_need) {
                return Some(p);
            }
            if let Some(p) = caches.wrap_sets[set_idx][0].lookup(stamp, va, end_need) {
                caches.wrap_mru = caches.wrap_sets[set_idx][0];
                return Some(p);
            }
            if let Some(p) = caches.wrap_sets[set_idx][1].lookup(stamp, va, end_need) {
                caches.wrap_sets[set_idx].swap(0, 1);
                caches.wrap_mru = caches.wrap_sets[set_idx][0];
                return Some(p);
            }
        }
        let (p, is_single) = crate::metal::memory::translate_checked(va, len)?;
        if is_single && va != 0 && (p.left as u64) >= len && p.offset >= p.wrap_offset && p.gpu >= p.wrap_offset {
            let start = va - p.wrap_offset;
            let end = va + p.left as u64;
            let entry = RecWrapEntry {
                stamp,
                start,
                end,
                base: crate::metal::memory::Place {
                    handle: p.handle,
                    offset: p.offset - p.wrap_offset,
                    wrap_offset: 0,
                    gpu: p.gpu - p.wrap_offset,
                    left: (end - start) as usize,
                    id: p.id,
                    wrap_id: p.wrap_id,
                },
            };
            if caches.wrap_sets[set_idx][0].stamp == stamp && caches.wrap_sets[set_idx][0].start == start {
                caches.wrap_sets[set_idx][0] = entry;
            } else {
                caches.wrap_sets[set_idx][1] = caches.wrap_sets[set_idx][0];
                caches.wrap_sets[set_idx][0] = entry;
            }
            caches.wrap_mru = entry;
        }
        Some(p)
    }

    /// The place of a title address a draw's buffer slot names:
    /// [`Recording::translate_cached`], and, when no wrap holds it, its page
    /// wrapped from the title's committed memory and the lookup made again
    /// (`crate::slot_miss`). A vertex slot whose address came back with
    /// nothing used to be bound over `metal::pages::zeros` and drawn as a
    /// point; a valid address always reads the title's bytes on D3D12.
    fn translate_slot(&mut self, va: u64, len: u64) -> Option<crate::metal::memory::Place> {
        self.translate_cached(va, len).or_else(|| crate::metal::memory::translate_slot(va, len))
    }

    fn translate_root_view_cached(&mut self, va: u64) -> Option<crate::metal::memory::Place> {
        if va == 0 {
            return None;
        }
        let caches = self.caches.get_or_insert_with(RecordingCaches::new);
        let stamp = caches.stamp;
        let slot = ((va >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize;
        let entry = caches.root_entries[slot];
        if entry.stamp == stamp && entry.va == va {
            return Some(entry.place);
        }
        let p = crate::metal::memory::translate_root_view(va)?;
        caches.root_entries[slot] = RecRootEntry { stamp, va, place: p };
        Some(p)
    }

    fn end_pass(&mut self) {
        if let Some(pass) = self.pass.take() {
            self.current.stream.end_pass();
            // mac (`MIX_METAL_BARRIER_IN_PASS`): the encoder a barrier held
            // open is closed, so no hold outlives it (`crate::tile_pass`).
            self.pass_barrier_holds = false;
            // mac (`MIX_METAL_DEAD_STORES`): the pass is complete, so what
            // its draws read is final (`crate::dead_store`).
            if let Some(step) = self.pass_step.take() {
                self.steps.push(step);
            }
            // mac (`MIX_VISHAIR_PROBE`): the strand hair's target is
            // downloaded now, with the pass that drew it ended - however that
            // pass ended (another pass opening, a compute dispatch between two
            // draws, the segment or the list closing). Left to the next pass to
            // open, the arm went with the recording at the frame's `Reset`
            // (`reset`) whenever the hair's draws were the frame's last render
            // work, which is every frame whose window has no visibility pass
            // dispatch in it.
            if let Some(t) = self.strand_target.take() {
                let recorded = self.snapshot_of(&t, true);
                crate::vishair::land_strand_snapshot(recorded);
            }
            self.probe_post_output();
            self.probe_targets(pass);
            self.pass_probe_shaders = None;
            self.reset_pass_state();
        }
    }

    /// Closes the current segment (its pass ended, its stream sealed) into
    /// `done`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn close(&mut self) {
        self.close_with(Vec::new());
    }

    fn note_texback(&mut self, resource: This) {
        if !crate::texback::wanted(resource)
            || self.texback_targets.iter().any(|t| t.owner() == resource as usize && t.valid())
        {
            return;
        }
        if let Some(target) = crate::texback::MetalTarget::new(resource) {
            self.texback_targets.push(target);
        }
    }

    fn emit_clear(&mut self, c: PendingClear) {
        let mut a = c.a;
        let first = a.slice;
        let layered = c.slice_count > 1 && c.tex.kind != crate::metal::texture::kind::THREE;
        // mac (`MIX_METAL_DEAD_STORES`): a clear-only pass writes the whole
        // plane it clears and nothing at all to the other plane of a combined
        // depth-stencil texture, so the rule can throw that plane's load and
        // its store away whatever the rest of the segment does
        // (`crate::dead_store`).
        let counted = crate::dead_store::on();
        let memory = c.tex.memory;
        let bytes = crate::metal::texture::console_bytes(&c.tex) as u64;
        let level = a.level;
        let mut steps = Vec::new();
        if c.depth {
            let has_stencil = format::has_stencil(c.tex.format);
            let emit = |stream: &mut crate::metal::Stream, base: Attachment, layers: u32, steps: &mut Vec<crate::dead_store::Step>| {
                let d = Attachment { load: if c.flags & 1 != 0 { 1 } else { 0 }, ..base };
                let s = Attachment { load: if c.flags & 2 != 0 { 1 } else { 0 }, ..base };
                let at = stream.pass(&[], Some((d, c.dval)), has_stencil.then_some((s, c.sval)), c.size, 1, layers);
                stream.end_pass();
                if counted {
                    let range = |load, store, untouched| crate::dead_store::Bound {
                        memory,
                        actions: 0,
                        load,
                        store,
                        depth: true,
                        level,
                        slice: base.slice,
                        slices: layers,
                        bytes,
                        untouched,
                    };
                    let mut attachments = vec![crate::dead_store::Bound {
                        actions: crate::dead_store::depth_actions(at),
                        ..range(d.load, d.store, c.flags & 1 == 0)
                    }];
                    if has_stencil {
                        attachments.push(crate::dead_store::Bound {
                            actions: crate::dead_store::stencil_actions(at),
                            ..range(s.load, s.store, c.flags & 2 == 0)
                        });
                    }
                    steps.push(crate::dead_store::Step { at, attachments, ..Default::default() });
                }
            };
            if layered && first == 0 {
                emit(&mut self.current.stream, a, c.slice_count, &mut steps);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit(&mut self.current.stream, a, c.slice_count, &mut steps);
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    emit(&mut self.current.stream, a, 1, &mut steps);
                }
            }
        } else {
            a.load = 1;
            let emit = |stream: &mut crate::metal::Stream, base: Attachment, layers: u32, steps: &mut Vec<crate::dead_store::Step>| {
                let at = stream.pass(&[(base, c.color)], None, None, c.size, 1, layers);
                stream.end_pass();
                if counted {
                    steps.push(crate::dead_store::Step {
                        at,
                        attachments: vec![crate::dead_store::Bound {
                            memory,
                            actions: crate::dead_store::color_actions(at, 0),
                            load: base.load,
                            store: base.store,
                            depth: false,
                            level,
                            slice: base.slice,
                            slices: layers,
                            bytes,
                            untouched: false,
                        }],
                        ..Default::default()
                    });
                }
            };
            if layered && first == 0 {
                emit(&mut self.current.stream, a, c.slice_count, &mut steps);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit(&mut self.current.stream, a, c.slice_count, &mut steps);
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    emit(&mut self.current.stream, a, 1, &mut steps);
                }
            }
        }
        self.steps.append(&mut steps);
        self.current.keep.push(c.tex);
    }

    /// The shape a pending clear can share a render pass in, when it can
    /// (`MIX_METAL_MERGE_CLEARS`, `crate::clear_merge`): a colour clear
    /// that [`Recording::emit_clear`] would express as one attachment — not a
    /// depth or stencil target (a pass has one of each), not a 3D texture, and
    /// not a clear of several layers whose first slice is not 0 (`emit_clear`
    /// emits one pass per slice for those).
    fn entry(c: &PendingClear) -> Option<crate::clear_merge::Entry> {
        Some(crate::clear_merge::Entry {
            shape: crate::clear_merge::shape_of(&crate::clear_merge::ClearShape {
                depth: c.depth,
                three_d: c.tex.kind == crate::metal::texture::kind::THREE,
                size: c.size,
                slice_count: c.slice_count,
                slice: c.a.slice,
                level: c.a.level,
            })?,
            texture: c.tex.handle,
        })
    }

    /// One render pass for a run of colour clears of the same shape: one
    /// attachment each, each with its own clear colour and layer, and one
    /// `EndPass`. Exact — the clears were already back to back with no command
    /// between them, and none of them reads or writes another's memory.
    fn emit_clear_run(&mut self, group: Vec<PendingClear>) {
        let mut group = group.into_iter();
        let Some(first) = group.next() else {
            return;
        };
        let rest: Vec<PendingClear> = group.collect();
        if rest.is_empty() {
            self.emit_clear(first);
            return;
        }
        let (size, layers) = (first.size, first.slice_count);
        let mut colors = Vec::with_capacity(1 + rest.len());
        // mac (`MIX_METAL_DEAD_STORES`): each attachment of the one pass,
        // for the rule that drops the stores nothing reads
        // (`crate::dead_store`).
        let counted = crate::dead_store::on();
        let mut bound = Vec::new();
        for c in std::iter::once(first).chain(rest) {
            let mut a = c.a;
            a.load = 1;
            bound.push((colors.len(), a.load, a.store, crate::metal::texture::console_bytes(&c.tex) as u64, c.tex.memory, a.level, a.slice));
            colors.push((a, c.color));
            self.current.keep.push(c.tex);
        }
        let attachments = colors.len() as u64;
        let at = self.current.stream.pass(&colors, None, None, size, 1, layers);
        self.current.stream.end_pass();
        if counted {
            let attachments = bound
                .drain(..)
                .map(|(i, load, store, bytes, memory, level, slice)| crate::dead_store::Bound {
                    memory,
                    actions: crate::dead_store::color_actions(at, i),
                    load,
                    store,
                    depth: false,
                    level,
                    slice,
                    slices: layers,
                    bytes,
                    untouched: false,
                })
                .collect();
            self.steps.push(crate::dead_store::Step { at, attachments, ..Default::default() });
        }
        crate::clear_merge::note_merged(attachments - 1, attachments);
    }

    fn flush_pending_clears(&mut self) {
        if self.pending_clears.is_empty() {
            return;
        }
        self.end_pass();
        let pending = std::mem::take(&mut self.pending_clears);
        if !crate::clear_merge::on() {
            for c in pending {
                self.emit_clear(c);
            }
            return;
        }
        // mac (`MIX_METAL_MERGE_CLEARS`): clears of one shape that this
        // flush was already emitting back to back go into one render pass.
        let entries: Vec<_> = pending.iter().map(Self::entry).collect();
        let mut clears = pending.into_iter();
        for n in crate::clear_merge::runs(&entries) {
            let group: Vec<PendingClear> = clears.by_ref().take(n).collect();
            self.emit_clear_run(group);
        }
    }

    fn flush_clears_for(&mut self, resource: This) {
        if self.pending_clears.is_empty() {
            return;
        }
        let handle = crate::metal::texture::texture(resource).map(|t| t.handle);
        let matches = |c: &PendingClear| c.resource == resource || handle.is_some_and(|h| c.tex.handle == h);
        if !self.pending_clears.iter().any(&matches) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if matches(&c) {
                self.emit_clear(c);
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    fn flush_clears_for_handle(&mut self, handle: Handle) {
        if self.pending_clears.is_empty() {
            return;
        }
        if !self.pending_clears.iter().any(|c| c.tex.handle == handle) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if c.tex.handle == handle {
                self.emit_clear(c);
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    fn open_pass_uses_handle(&self, handle: Handle) -> bool {
        self.pass.is_some()
            && (self
                .colors
                .iter()
                .flatten()
                .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == handle))
                || self
                    .depth
                    .is_some_and(|d| crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == handle)))
    }

    /// mac (`MIX_METAL_BARRIER_IN_PASS`): the title memories the open pass
    /// binds as attachments. `MetalTexture::memory` is the key
    /// `crate::dead_store` compares a draw's bindings with, so it is what says
    /// whether a draw could read one of them (`crate::tile_pass`).
    fn open_pass_memories(&self) -> Vec<usize> {
        let memory = |res: This| crate::metal::texture::texture(res).map_or(0, |t| t.memory);
        let mut memories: Vec<usize> = self
            .colors
            .iter()
            .flatten()
            .map(|c| memory(c.resource))
            .filter(|&m| m != 0)
            .collect();
        if let Some(d) = self.depth {
            let m = memory(d.resource);
            if m != 0 {
                memories.push(m);
            }
        }
        memories
    }

    /// mac (`MIX_VISHAIR_PROBE`): the hair's visibility output `t`,
    /// downloaded once a window into a shared buffer and counted when the GPU
    /// has run the copy. Nothing is written back: a target's memory holds no
    /// layout the title reads (`texback`), and this only says what the pass
    /// left in the texture.
    fn snapshot_out(&mut self, t: &Arc<MetalTexture>) {
        if !crate::vishair::arm_snapshot() {
            return;
        }
        let recorded = self.snapshot_of(t, false);
        crate::vishair::land_snapshot(recorded);
    }

    /// mac (`MIX_VISHAIR_PROBE`): download `t`'s level 0 into a shared
    /// buffer, counted once the GPU has run the copy - the pass's own output
    /// (`strand` false, `u10`) or the target the strand hair's draws rendered
    /// into (`strand` true). A target's memory holds no layout the title reads
    /// (`texback`), so nothing is written back: this only says what the draws
    /// left in the texture. Returns whether a copy was recorded, for the
    /// window's [`crate::vishair`] state to know whether it is done.
    fn snapshot_of(&mut self, t: &Arc<MetalTexture>, strand: bool) -> bool {
        let Some(snapshot) = crate::texback::record_snapshot(&mut self.current.stream, t, strand) else {
            return false;
        };
        self.current.keep.push(t.clone());
        self.current.snapshots.push(snapshot);
        true
    }

    /// mac (`MIX_STENCIL_PROBE`): copy the stencil plane of the
    /// depth-stencil texture the slot at `index` holds, once a window, for the
    /// window line (`crate::stencil_probe`). The pass reads that texture's depth
    /// plane (its `.g` is a constant 0), so the plane is what says whether
    /// binding the stencil instead would give the shader anything at all.
    /// Nothing is bound differently and nothing is written back.
    ///
    /// Only ever reached for a compute stage (the `ray` line's), where the
    /// compute and blit encoders this records are the ones a dispatch opens and
    /// reopens itself; a render pass would be ended under the commands that
    /// still mean to use it.
    fn stencil_plane(
        &mut self,
        u: &mix_shader::UsedResource,
        index: u32,
        twin: &crate::descriptor::metal::MetalHeap,
    ) {
        if !crate::stencil_probe::probe_on() {
            return;
        }
        let Some(t) = twin.tex_at(index) else { return };
        if !crate::stencil_probe::stencil_plane_at(t.format) {
            return;
        }
        let label = format!(
            "{}{} {} i{index} {}x{} fmt={}/{}",
            crate::standin_by_program::register_space(u.kind),
            u.lower_bound,
            crate::standin_by_program::view_kind(u.kind),
            t.width,
            t.height,
            t.console_format,
            t.format
        );
        if !crate::stencil_probe::copy_wanted(&label) {
            return;
        }
        let Some(read) = crate::stencil_probe::record(&mut self.current.stream, &t, label) else {
            return;
        };
        self.current.keep.push(t);
        self.current.stencil_reads.push(read);
    }

    /// mac (`MIX_VISHAIR_PROBE`): the state the strand hair's draws of this
    /// window get, and - once a window - the target they render into, for the
    /// line's `strand_state` and `strand_snapshot`.
    fn note_strand_draw(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        let mut attached = [0u64; 8];
        let mut size = (0u32, 0u32);
        let mut target = None;
        for (i, record) in self.colors.iter().take(8).enumerate() {
            let Some((_, t, dims, _, view_format)) = record.and_then(|r| attachment(&r, false)) else {
                continue;
            };
            attached[i] = view_format;
            if i == 0 {
                size = dims;
                target = Some(t);
            }
        }
        // The depth the draw's depth test reads against and writes: the pass's
        // own depth attachment, and the program that last wrote it with a depth
        // write on this texture (`crate::vishair::note_depth_writer`).
        let depth_attachment =
            self.depth
                .and_then(|r| attachment(&r, true))
                .map(|(a, t, size, _, format)| crate::vishair::DepthAttachment {
                    handle: a.texture,
                    format,
                    size,
                    samples: t.samples,
                    memory: t.memory,
                });
        let depth_writer =
            self.depth.and_then(|r| crate::vishair::depth_writer(r.resource as usize));
        // The object record the pixel program reads its dither nibble from: the
        // fourth graphics root constant indexes `t71`, the first picks the byte
        // of the record count (as the compute path's `hair work` line reads
        // them).
        let (flag, index) = vis_constants(&self.roots[0]).unwrap_or((0, 0));
        let record = crate::vishair::object_record(index, flag).map(|g| (index, flag, g));
        // The draw's root constants, which is where the vertex program's width
        // seed is: the third of them, its high half as an `f16`
        // (`crate::vishair`, the line's `strand_widths`).
        if let Some(constants) = strand_constants(&self.roots[0]) {
            crate::vishair::note_strand_constants(constants);
        }
        crate::vishair::note_raster(&crate::vishair::RasterState {
            made: p.targets.colors,
            blend: p.targets.blend,
            samples: p.targets.samples,
            alpha_to_coverage: p.targets.alpha_to_coverage,
            depth_compare: p.depth_args.compare,
            depth_write: p.depth_args.write,
            depth_attachment,
            depth_writer,
            attached,
            size,
            sample_mask: self.sample_mask,
            viewport: self.viewports.first().copied(),
            scissor: self.scissors.first().copied(),
            record,
            cull: p.raster.cull,
            winding: p.raster.winding,
            fill: p.raster.fill,
            bias: p.raster.bias,
            clip: p.raster.clip,
            conservative: p.raster.conservative,
        });
        if let Some(t) = target
            && crate::vishair::arm_strand_snapshot()
        {
            self.strand_target = Some(t);
        }
    }

    /// mac (`MIX_CONSERVATIVE_EMULATE`, off by default): the draw `again`
    /// encodes, encoded a second time with its triangles as their edges only -
    /// the pixels the console's conservative rasterization would have covered
    /// and Metal's fill rules do not, since a triangle thinner than a pixel
    /// covers no pixel centre. `MTLTriangleFillModeLines` rasterises every pixel
    /// a triangle's edges cross, so the two passes together cover about what the
    /// console covered; the pixel program, its key, the depth state, the
    /// viewport and the write are the ones the draw already had.
    ///
    /// The title's own fill mode comes back afterwards, so the next draw of the
    /// pass sees the raster state its own pipeline asked for (the stream's
    /// `pass_raster` still names that state, and the bridge sets the fill mode
    /// it is sent).
    ///
    /// It is an approximation, and two things say so. A pipeline that blends
    /// would blend again where its edges lie over its own fill (this path's
    /// blend word is in `p.targets.blend`; the strand hair's target has no
    /// blend at all). And a draw issued from a record table
    /// (`ExecuteIndirect`) is not encoded twice: its command is built once,
    /// with fixups that name the command before them, so the hair probe's
    /// `indirect=` field is what says whether a window's hair came this way.
    fn conservative_lines(&mut self, p: &crate::pipeline::metal::MetalPipeline, again: impl FnOnce(&mut Stream)) {
        // A rectangle list runs the converter's geometry emulation, whatever
        // program it expands through: its fill is not this pass's triangles.
        let triangles = p.targets.topology == 3 && !p.mesh && p.geometry.is_none() && self.topology != RECTANGLE_LIST;
        if !crate::conservative::second_pass(p.raster.conservative, triangles, crate::conservative::emulate()) {
            return;
        }
        let Some((cull, winding, fill, bias, clip)) = self.pass_raster else { return };
        let bias = bias.map(f32::from_bits);
        let s = &mut self.current.stream;
        s.raster(cull, winding, crate::conservative::FILL_LINES, bias, clip);
        again(s);
        s.raster(cull, winding, fill, bias, clip);
        crate::conservative::note_emulated();
    }

    fn close_with(&mut self, uploads: Vec<Arc<super::Upload>>) {
        self.flush_pending_clears();
        self.end_pass();
        if !self.texback_targets.is_empty() {
            self.current.stream.barrier();
            for target in self.texback_targets.drain(..) {
                if let Some((back, tex)) = crate::texback::record_metal(&mut self.current.stream, target) {
                    self.current.texbacks.push(back);
                    self.current.keep.push(tex);
                }
            }
            self.current.stream.barrier();
        }
        if let Some(c) = self.caches.as_mut() {
            c.clear();
        }
        self.cache_unmap_epoch = 0;
        self.cache_grow_epoch = 0;
        // mac (`MIX_TINY_DISPATCH_OPT`): the next segment's stream starts
        // empty, so a position remembered in this one would compare equal to it
        // by accident.
        self.tiny_zero = None;
        // mac (`MIX_METAL_DEAD_STORES`): the segment is complete, so the
        // rule can say which of its attachment stores nothing reads before the
        // plane is cleared or overwritten, and which loads are of a plane the
        // pass never writes — and rewrite those actions before it is sealed
        // (`crate::dead_store`).
        let steps = std::mem::take(&mut self.steps);
        self.reads.clear();
        self.reads_anything = false;
        self.pass_step = None;
        if crate::dead_store::on() {
            let (dropped, _) = crate::dead_store::segment(&steps, self.current.stream.words());
            for (at, actions) in dropped.patches {
                self.current.stream.patch_word(at, actions);
            }
        }
        let mut segment = std::mem::take(&mut self.current);
        segment.twin_uses = self.twin_uses.drain().map(|(_, u)| u).collect();
        segment.uploads = uploads;
        segment.stream.sealed();
        // mac (`MIX_METAL_STATS`): the segment is sealed and its attachment
        // actions are final, so its render encoders can be counted — and the
        // ones that end where the next binds exactly what they stored
        // (`crate::tile_pass`).
        crate::tile_pass::note(segment.stream.words());
        self.done.push(Arc::new(segment));
    }

    /// Tracks a use of depth/stencil texture `t` on `side` (`DEPTH` or `TWIN`),
    /// recording an intra-segment sync when an earlier write in this segment
    /// left the other side newer or when another depth texture sharing the same
    /// writable twin planes takes over `TWIN` mid-segment.
    fn use_depth_twin(&mut self, t: &Arc<MetalTexture>, side: u8, writes: bool) {
        use crate::metal::texture::{BOTH, DEPTH, TWIN};
        if !format::has_depth(t.format) {
            return;
        }
        // If `side == TWIN` and another depth texture sharing the same pooled
        // twin planes already used `TWIN` in this segment, flush the previous
        // owner back to its depth texture and load `t` into the shared twin
        // right here in the segment stream (leaving the prelude for the first
        // owner).
        let mut handed_off = false;
        if side == TWIN
            && let Some(shared_ptr) = t.depth_twin_shared_ptr()
        {
            let prev = self.current.twin_owners.get(&shared_ptr).cloned();
            if let Some(prev) = prev {
                if !Arc::ptr_eq(&prev, t) {
                    let prev_key = Arc::as_ptr(&prev) as usize;
                    let prev_dirty_twin =
                        self.twin_uses.get(&prev_key).is_some_and(|u| u.last == Some(TWIN));
                    if prev_dirty_twin {
                        self.end_pass();
                        self.current.stream.barrier();
                        if prev.record_twin_sync(true, &mut self.current.stream) {
                            self.current.keep.push(prev.clone());
                        }
                        self.current.stream.barrier();
                    }
                    if let Some(pu) = self.twin_uses.get_mut(&prev_key)
                        && matches!(pu.last, Some(TWIN) | Some(BOTH))
                    {
                        pu.last = Some(DEPTH);
                    }
                    // Load `t` into the shared twin planes right here.
                    self.end_pass();
                    self.current.stream.barrier();
                    if t.record_twin_sync(false, &mut self.current.stream) {
                        self.current.keep.push(t.clone());
                    }
                    self.current.stream.barrier();
                    self.current.twin_owners.insert(shared_ptr, t.clone());
                    handed_off = true;
                }
            } else {
                self.current.twin_owners.insert(shared_ptr, t.clone());
            }
        }
        let key = Arc::as_ptr(t) as usize;
        if handed_off {
            match self.twin_uses.entry(key) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    // Prelude treats `t` as `DEPTH` (flushing any old prior-segment
                    // twin write on `t` before the first owner uses the shared twin),
                    // and `t`'s mid-segment sync just loaded `DEPTH -> TWIN`.
                    e.insert(TwinUse {
                        depth: t.clone(),
                        first: DEPTH,
                        late: None,
                        last: Some(if writes { TWIN } else { BOTH }),
                    });
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let u = e.get_mut();
                    u.last = Some(if writes { TWIN } else { BOTH });
                }
            }
            return;
        }
        let copy = match self.twin_uses.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(TwinUse { depth: t.clone(), first: side, late: None, last: writes.then_some(side) });
                None
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let u = e.get_mut();
                let current = match u.last {
                    None => u.first == side,
                    Some(newer) => newer == BOTH || newer == side,
                };
                let mut copy = (!current).then_some(side == DEPTH);
                if copy.is_some() && u.last.is_none() {
                    u.late = u.late.or(Some(side));
                    copy = None;
                }
                if copy.is_some() {
                    u.last = Some(BOTH);
                }
                if writes {
                    u.last = Some(side);
                }
                copy
            }
        };
        if let Some(to_depth) = copy {
            self.end_pass();
            if t.record_twin_sync(to_depth, &mut self.current.stream) {
                self.current.keep.push(t.clone());
            }
        }
    }

    /// Applies depth/stencil descriptor uses collected by `arguments()`.
    fn apply_pending_twin_uses(&mut self) {
        use crate::metal::texture::{DEPTH, TWIN};
        let pending = std::mem::take(&mut self.pending_twin_uses);
        for (t, uav) in pending {
            let side = if uav { TWIN } else { DEPTH };
            self.use_depth_twin(&t, side, uav);
        }
    }

    /// The view and sampler heaps' Metal twins; with no view heap bound,
    /// ours (for title memory).
    #[inline]
    fn heap_handles(&self) -> (Handle, Handle) {
        let views = self.view_twin().map_or(0, |t| t.handle());
        let samplers = self.heap_spans[1]
            .map(|(_, _, _, t)| t.handle())
            .or_else(|| (self.heaps[1] != 0).then(|| crate::descriptor::heap(self.heaps[1] as This).metal().map(|t| t.handle())).flatten())
            .unwrap_or(0);
        (views, samplers)
    }

    /// The bound view heap's Metal twin, else ours.
    #[inline]
    fn view_twin(&self) -> Option<&'static crate::descriptor::metal::MetalHeap> {
        if let Some((_, _, _, t)) = self.heap_spans[0] {
            return Some(t);
        }
        match self.heaps[0] {
            0 => crate::descriptor::metal::own(),
            h => crate::descriptor::heap(h as This).metal(),
        }
    }

    /// The bound heap holding `handle`: its start, and which.
    fn heap_of(&self, handle: u64) -> Option<(u64, usize)> {
        for (i, span) in self.heap_spans.iter().enumerate() {
            if let Some((start, end, _, _)) = *span
                && handle >= start
                && handle < end
            {
                return Some((start, i));
            }
        }
        self.heaps.iter().enumerate().filter(|(_, h)| **h != 0).find_map(|(i, &h)| {
            let heap = crate::descriptor::heap(h as This);
            heap.index(handle).map(|_| (heap.start, i))
        })
    }

    /// Stage `stage`'s root arguments into `out` and `arg_fixes` (cleared and
    /// reused by the caller to avoid per-draw/dispatch heap allocations).
    fn arguments_into(
        &mut self,
        p: &crate::pipeline::metal::MetalPipeline,
        stage: usize,
        compute: bool,
        out: &mut Vec<u8>,
        arg_fixes: &mut ArgFixes,
        overrides: ArgumentOverrides,
    ) -> bool {
        use crate::metal::stream::ArgFix;
        out.clear();
        arg_fixes.clear();
        self.vis_out = None;
        self.uav_dummy = None;
        let (shader, visibility) = &p.stages[stage];
        let Some(translated) = shader.translated() else { return false };
        // mac: the draw's pixel program (or this stage's when it has none),
        // which is the program the frame line names and the dump names
        // (`MIX_STANDIN_DUMP`).
        let named = p
            .stages
            .iter()
            .rev()
            .find(|(_, v)| *v == Visibility::Pixel)
            .map_or(shader, |(s, _)| s);
        // mac: the program whose binds `MIX_KEEP_STALE_STRICT` names, so
        // that a slot it reads takes the stand-in rather than another
        // texture's picture (`crate::keep_stale::strict_now`), held while this
        // stage's slots are made and written below.
        let _strict = crate::keep_stale::strict_scope(&named.hash);
        // mac: the pipeline these binds are for — both its stages, so a note
        // names the draw and not one hash of it — named on the notes
        // `MIX_ALIAS_BLAME` makes while they are made (the switches are
        // off in an ordinary run, and nothing is parsed then).
        let _program = crate::alias_blame::program_scope(
            p.stages.iter().map(|(s, v)| (s.stage, s.hash.as_str(), *v == Visibility::Pixel)),
        );
        if compute {
            self.name_screen_probe_trees(p);
        }
        let t = &translated.host;
        let binding = &p.layout.stages[stage];
        let roots_i = usize::from(compute);
        if out.capacity() < 192 {
            out.reserve(192 - out.len());
        }
        let seen = |v: Visibility| v == *visibility || v == Visibility::All;
        for (index, param) in p.layout.root.params.iter().enumerate() {
            // Each stage's container carries `layout.root.for_stage(*visibility)`,
            // so its top-level argument buffer holds only parameters visible to
            // this stage (or all stages), in order from offset 0.
            if !seen(param.visibility) {
                continue;
            }
            let index = index as u32;
            match param.kind {
                ParamKind::Constants { dwords } => {
                    let base = out.len();
                    let n = dwords as usize;
                    let mut values_stack = [0u32; 64];
                    let mut values_heap = Vec::new();
                    let values: &mut [u32] = if n <= values_stack.len() {
                        &mut values_stack[..n]
                    } else {
                        values_heap.resize(n, 0);
                        &mut values_heap
                    };
                    if binding.user_data.is_some_and(|(at, _)| at == index) {
                        let mut rp_stack = [(0u64, None); 16];
                        let mut rp_len = 0usize;
                        let mut rp_heap: Vec<(u64, Option<crate::metal::memory::Place>)> = Vec::new();
                        for u in &t.user_data {
                            let root_addr = if u.root == RootType::Descriptor
                                && matches!(
                                    u.dword,
                                    mix_shader::emit::ROOT_SRV_VIEW
                                        | mix_shader::emit::ROOT_UAV_VIEW
                                        | mix_shader::emit::ROOT_VIEW_OFFSET
                                )
                                && let Some(Root::View(address)) = self.roots[roots_i].get(usize::from(u.slot))
                                && *address != 0
                            {
                                Some(*address)
                            } else {
                                None
                            };
                            let cached_place = if let Some(address) = root_addr {
                                if let Some(&(_, p)) = rp_stack[..rp_len]
                                    .iter()
                                    .chain(rp_heap.iter())
                                    .find(|&&(a, _)| a == address)
                                {
                                    Some(p)
                                } else {
                                    crate::metal::pages::name_holding(address, 1);
                                    let p = self.translate_root_view_cached(address);
                                    if rp_len < rp_stack.len() {
                                        rp_stack[rp_len] = (address, p);
                                        rp_len += 1;
                                    } else {
                                        rp_heap.push((address, p));
                                    }
                                    Some(p)
                                }
                            } else {
                                None
                            };
                            let value = match (overrides.mesh_group_word, cached_place) {
                                (Some(word), _) if *visibility == Visibility::Mesh
                                    && u.root == RootType::Constants && u.slot == 4 && u.dword == 0 => {
                                    tracing::info!(frame = crate::frame::current(), mesh = %shader.hash,
                                        word = format_args!("{word:#010x}"), "metal bound the direct packed-group selector");
                                    Some(word)
                                }
                                (_, Some(place)) => self.root_view_value(u.dword, place),
                                _ => self.user_value(compute, u.slot, u.root, u.dword),
                            };
                            if let Some(v) = values.get_mut(u.index as usize) {
                                let Some(val) = value else { return false };
                                *v = val;
                                if let Some(address) = root_addr {
                                    let byte = base + u.index as usize * 4;
                                    if u.dword == mix_shader::emit::ROOT_VIEW_OFFSET {
                                        arg_fixes.push(ArgFix::WrapOffset { byte, va: address });
                                    } else if (u.dword == mix_shader::emit::ROOT_SRV_VIEW
                                        || u.dword == mix_shader::emit::ROOT_UAV_VIEW)
                                        && let Some(first) = self.view_twin().and_then(|tw| tw.pair_first())
                                    {
                                        arg_fixes.push(ArgFix::PairIndex {
                                            byte,
                                            va: address,
                                            first,
                                            uav: u.dword == mix_shader::emit::ROOT_UAV_VIEW,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                }
                _ => {
                    let title_slot = binding
                        .root_cbvs
                        .iter()
                        .chain(&binding.root_srvs)
                        .chain(&binding.root_uavs)
                        .find(|(_, at)| *at == index)
                        .map(|(slot, _)| *slot);
                    // The view-stride table (root SRV t255): the view heap
                    // twin's, as the D3D12 path binds its host heap's.
                    let strides = matches!(param.kind, ParamKind::Srv) && title_slot == Some(mix_shader::emit::VIEW_STRIDES);
                    let mut fix = None;
                    let slot_addr = title_slot.map(|s| match self.roots[roots_i].get(usize::from(s)) {
                        Some(Root::View(a)) => Some(*a),
                        _ => None,
                    });
                    let gpu = match slot_addr {
                        _ if matches!(param.kind, ParamKind::Uav)
                            && title_slot == Some(mix_shader::emit::SHADOW_SAMPLE_UAV) => {
                            let Some(gpu) = overrides.shadow_samples else { return false };
                            gpu
                        }
                        _ if strides => self.view_twin().and_then(|t| t.strides()).unwrap_or(0),
                        Some(Some(address)) if address != 0 => {
                            let fallback: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { 1 << 20 };
                            let cap: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { 256 << 20 };
                            let len = crate::shadow::buffer_holding(address, 1)
                                .map_or(fallback, |(start, len)| (start + len - address).clamp(4, cap));
                            crate::metal::pages::name_holding(address, len);
                            // Resolved again at submission (below, `fix`).
                            fix = Some((address, len));
                            match self.translate_cached(address, len) {
                                Some(p) => {
                                    if (p.left as u64) < len {
                                        root_view_note(&shader.hash, 1, address, len, p.left as u64);
                                    }
                                    p.gpu
                                }
                                None => {
                                    root_view_note(&shader.hash, 0, address, len, 0);
                                    crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                                }
                            }
                        }
                        // A null root view (address 0, or never set): ours,
                        // as above, rather than GPU address 0.
                        Some(_) => {
                            root_view_note(&shader.hash, 2, 0, 0, 0);
                            crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                        }
                        // Title memory: the page table, the written-pages
                        // bitmap and the view addresses (`crate::metal::pages`).
                        None => {
                            let memory = self.view_twin().and_then(|t| t.memory());
                            let ours = if binding.memory == Some(index) {
                                memory.map(|(table, _)| table)
                            } else if binding.memory_dirty == Some(index) {
                                crate::metal::pages::bitmap()
                            } else if binding.view_addresses == Some(index) {
                                memory.map(|(_, addresses)| addresses)
                            } else if p.layout.marks.is_some_and(|(marks, _)| marks == index) {
                                self.view_twin().and_then(|t| t.marks())
                            } else if p.layout.marks.is_some_and(|(_, writes)| writes == index) {
                                crate::metal::pages::view_writes()
                            } else {
                                None
                            };
                            ours.unwrap_or(0)
                        }
                    };
                    // 8-byte entries at 8-byte offsets, as the converter
                    // lays them out after an odd count of constants.
                    out.resize(out.len().next_multiple_of(8), 0);
                    if let Some((va, len)) = fix {
                        arg_fixes.push(ArgFix::Gpu { byte: out.len(), va, len, uav: matches!(param.kind, ParamKind::Uav) });
                    }
                    out.extend(gpu.to_le_bytes());
                }
            }
        }
        // The stage's static samplers' table, after its parameters
        // (`descriptor::metal::static_sampler_table`).
        if p.layout.root.samplers.iter().any(|s| seen(s.visibility)) {
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(p.static_samplers.get(stage).copied().unwrap_or(0).to_le_bytes());
        }
        // A shader taking views from the heap itself may sample any slot:
        // refresh any re-queued/woken slots immediately, and make deferred
        // copies (once a frame) into the cache's spare room
        // (`MIX_METAL_TEXTURE_CULL`).
        // mac (`MIX_METAL_DEAD_STORES`): a program that takes its
        // descriptors out of the heap itself may name any slot in it, so the
        // pass may read anything (`crate::dead_store`).
        if t.heap {
            // mac (`MIX_METAL_BARRIER_IN_PASS`): the hold needs the same set,
            // so it is collected for either switch (`crate::tile_pass`).
            self.reads_anything |= crate::tile_pass::reads_wanted();
        }
        if t.heap
            && let Some((start, _, step, twin)) = self.heap_spans[0]
        {
            twin.sync_forgotten(start, step);
            if crate::metal::texture::cull_on() {
                twin.make_all_deferred(crate::frame::current(), start, step);
            }
        }
        // A slot whose copy brought nothing for want of the title texture's
        // memory is woken here, once a frame, when that memory arrives
        // (`MIX_METAL_STANDIN_FIX`, `crate::standin_retry`). Every draw, not
        // only a heap-direct one: `t.heap` is the program that takes its
        // descriptors from the heap itself, and none of this title's does (0
        // reads at `RootType::ResourceHeap` in all 19,097 cached containers), so
        // inside that block the retry that stood here never ran and
        // `standin_retries` stayed `(0, 0, 0, 0)` in every window of runs c6-a/b
        // while the makes that brought nothing ran 25,444 to 269,078 a window.
        if let Some((start, _, step, twin)) = self.heap_spans[0] {
            twin.wake_stand_ins(crate::frame::current(), start, step);
        }
        // Each table the stage reads: batch-mirror any newly written slots
        // (sharing one `BUILDING` read lock, `WrapCacheGuard`, stripe lock,
        // `VIEWS` read lock, and `USES` update) and record depth-twin uses.
        let mut last_slot: Option<(u8, u64, u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)> = None;
        let mut dirty_twin: Option<&'static crate::descriptor::metal::MetalHeap> = None;
        let mut dirty_stack = [(0u32, 0u64); 32];
        let mut dirty_len = 0usize;
        let mut dirty_heap: Vec<(u32, u64)> = Vec::new();
        let dumping = crate::standin_by_program::dumping(&named.hash);
        // mac (`MIX_HEAP_UNTOLD`): whether a slot whose record this stage's
        // table takes clears its told mark as it takes it
        // (`crate::descriptor::reports::untold`), so the sync before the
        // submission is not made to look at a slot the draw already made.
        let untold = crate::mac_switches::heap_untold();
        // mac: whether this window counts the slots a program reads a kept
        // picture through (`MIX_STANDIN_BY_PROGRAM`'s kept-stale line).
        let kept_stale_counted = crate::keep_stale::count_on();
        // mac: whether this draw's stages include the hair's, whose strand
        // records the line reads (`crate::vishair`).
        let hair_program = p.stages.iter().any(|(shader, _)| crate::vishair::draws_hair(&shader.hash));
        // mac (`MIX_VISHAIR_CLEAR`, `MIX_VISHAIR_PROBE`): whether this
        // stage is the hair's visibility pass, whose output slot is `u10`.
        let vis = crate::vishair::counting() && crate::vishair::is_vis(&shader.hash);
        // mac (`MIX_RAY_PROBE`): whether this stage is the screen probes'
        // ray activation's, whose reads the window line prints
        // (`crate::ray_probe`): once a stage, and nothing at all with the
        // switch off.
        let ray = compute && crate::ray_probe::on() && crate::ray_probe::watched(&named.hash);
        if ray {
            crate::ray_probe::note_dispatch();
        }
        let mut dump_reads: Vec<crate::standin_by_program::DumpRead> = Vec::new();
        // mac: the descriptors this stage reads, as the title's converter
        // listed them (`crate::standin_by_program::read_of`): only a slot one
        // of those names can be counted as a stand-in a draw shows. What the
        // program takes out of the heap itself has its index worked out as it
        // runs, so no descriptor can be named for it: it is counted apart
        // (`unbounded` on the line) instead of against a slot.
        let mut unbounded = 0u64;
        // mac (`MIX_METAL_DEAD_STORES`): whether this stage's reads are
        // worth collecting for the rule (`crate::dead_store`) — and for a
        // barrier's hold on an open pass's encoder, which asks the same
        // question (`MIX_METAL_BARRIER_IN_PASS`, `crate::tile_pass`).
        let dead_stores = crate::tile_pass::reads_wanted();
        for u in translated.used.iter() {
            let (slot, word) = match crate::standin_by_program::read_of(u) {
                crate::standin_by_program::Read::Descriptor { slot, word } => (slot, word),
                crate::standin_by_program::Read::Unbounded { .. } => {
                    unbounded += 1;
                    // The index this read names is worked out as the shader
                    // runs, so no descriptor here says which texture it is:
                    // the pass may read any of them.
                    self.reads_anything |= dead_stores;
                    continue;
                }
                crate::standin_by_program::Read::NotADescriptor => continue,
            };
            let resolved = match last_slot {
                Some((s, handle, start, end, step, twin)) if s == slot => Some((handle, start, end, step, twin)),
                _ => {
                    let found = self.roots[roots_i].get(usize::from(slot)).and_then(|r| {
                        let Root::Table(handle) = *r else { return None };
                        for span in self.heap_spans.into_iter().flatten() {
                            if handle >= span.0 && handle < span.1 {
                                return Some((handle, span.0, span.1, span.2, span.3));
                            }
                        }
                        None
                    });
                    if let Some((h, st, en, sp, tw)) = found {
                        last_slot = Some((slot, h, st, en, sp, tw));
                    }
                    found
                }
            };
            if let Some((handle, start, end, step, twin)) = resolved {
                let at = handle + u64::from(word) * 4;
                if at >= start && at < end {
                    let index = ((at - start) / step) as u32;
                    // mac (`MIX_RAY_PROBE`): what the screen probes' ray
                    // activation reads, and what the port put in the slot for
                    // it: its own window line names the input that comes to
                    // the pass as another picture (`crate::ray_probe`).
                    if ray {
                        // mac (`MIX_STENCIL_PROBE`): a depth-stencil slot's
                        // stencil plane copied out once a window, for the line
                        // that says whether the `.g` the pass reads from it
                        // would hold a mask (`crate::stencil_probe`).
                        self.stencil_plane(u, index, twin);
                        crate::ray_probe::note(ray_input(u, at, index, twin));
                    }
                    // mac (`MIX_METAL_DEAD_STORES`): the title memory this
                    // slot's view names, so a render pass that stores it can be
                    // told from a pass that reads it (`crate::dead_store`). The
                    // slot's copy, its depth twin and a view of the resource all
                    // carry the memory they were made from, which is what an
                    // attachment names too.
                    if dead_stores {
                        for t in [twin.tex_at(index), twin.depth_at(index).map(|(t, _)| t)].into_iter().flatten() {
                            if t.memory != 0 {
                                self.reads.push(t.memory);
                            }
                        }
                    }
                    // mac: a writable slot holding the port's stand-in
                    // (`crate::uav_standin`): a formatted store through it goes
                    // into the dummy while whatever reads the buffer next reads
                    // the title's own, so a run counts them (`uav_standins` on
                    // the frame line) and the dispatch that follows may leave
                    // itself out (`MIX_UAV_STANDIN_FIX`).
                    if crate::uav_standin::loses_writes(
                        u.kind,
                        twin.stands_in(index),
                        twin.buffer_by_design(index),
                    ) {
                        crate::uav_standin::note(&named.hash, twin.stand_in_reason(index));
                        self.uav_dummy = Some((index, twin));
                    }
                    // mac: one read of this stage of this draw, for a program
                    // the dump names: whether the slot stands in is what says
                    // whether the program's own input is missing.
                    if dumping {
                        dump_reads.push(crate::standin_by_program::DumpRead::of(
                            u,
                            index,
                            twin.stands_in(index),
                            twin.needs_mirror(index, at),
                            read_picture(twin, index, at),
                        ));
                    }
                    // mac: whether this slot shows a picture its bind kept
                    // because the view it now names is not made yet, and
                    // whether that picture is another texture's: the frame
                    // line's count by program, so one run says whether a
                    // program reads what D3D12's null view would have read as
                    // zeros (`MIX_STANDIN_BY_PROGRAM`, kept-stale line).
                    if kept_stale_counted && let Some(other) = twin.kept_stale(index) {
                        crate::keep_stale::note(&named.hash, other);
                    }
                    // mac (`MIX_VISHAIR_PROBE`): the strand records a hair
                    // draw reads (`t73`), the bytes the vertex program takes
                    // its two half floats out of - the strand's own width and
                    // the ribbon's seed - copied once a window for the frame
                    // line's `strand_widths` (`crate::vishair`).
                    if crate::vishair::wants_strands(hair_program)
                        && u.kind == mix_shader::native::ResourceType::Srv
                        && u.lower_bound == 73
                        && let Some((bytes, len)) = strand_bytes(at)
                    {
                        // SAFETY: a title buffer is wrapped in place and the
                        // bytes are readable at encode time, as the hair probe
                        // reads them.
                        let bytes = unsafe { std::slice::from_raw_parts(bytes, len as usize) };
                        crate::vishair::note_strands(bytes);
                    }
                    // mac (`MIX_VISHAIR_PROBE`): the object records the
                    // strand hair's pixel program dithered through (`t71`'s
                    // `0x8c` nibble), copied once a window so the line can say
                    // whether that nibble leaves any pixel at all - the gate the
                    // raster path kills with before it exports anything.
                    if u.kind == mix_shader::native::ResourceType::Srv
                        && u.lower_bound == 71
                        && crate::vishair::draws_hair(&shader.hash)
                        && crate::vishair::wants_object()
                        && let Some((bytes, len)) = strand_bytes(at)
                    {
                        // SAFETY: a title buffer is wrapped in place and the
                        // bytes are readable at encode time, as the hair probe
                        // reads them.
                        let bytes = unsafe { std::slice::from_raw_parts(bytes, len as usize) };
                        crate::vishair::note_objects(bytes);
                    }
                    // mac (`MIX_VISHAIR_PROBE`): the pass decides its own
                    // work from two slots it reads by address - the object
                    // records (`t71`) and the strand records (`t73`) - so the
                    // first dispatches of a window keep those bytes to say, in
                    // the window's line, whether the work the shader asks for
                    // is the work the dispatch launches (`crate::vishair`).
                    if vis
                        && u.kind == mix_shader::native::ResourceType::Srv
                        && crate::vishair::wants_work()
                        && let Some((bytes, len)) = strand_bytes(at)
                    {
                        // SAFETY: a title buffer is wrapped in place and the
                        // bytes are readable at encode time, as `vishair`'s
                        // other reads are.
                        let bytes = unsafe { std::slice::from_raw_parts(bytes, len as usize) };
                        crate::vishair::note_read(u.lower_bound, bytes);
                    }
                    // mac (`MIX_VISHAIR_CLEAR`): the hair's visibility pass
                    // writes its output through `u10`; the slot's own texture is
                    // what the switch zeroes before the pass runs, and the title
                    // memory the probe matches writes against.
                    if vis
                        && u.kind == mix_shader::native::ResourceType::Uav
                        && crate::vishair::is_out(u.lower_bound)
                        && let Some(out) = twin.tex_at(index)
                    {
                        crate::vishair::note_out(out.memory, crate::metal::texture::console_bytes(&out));
                        self.vis_out = Some(out);
                    }
                    // mac: this draw names this slot, so a stand-in in it is
                    // content missing on screen, not a heap entry no draw
                    // reads (`slots_stood_in_sampled`); whether the make the
                    // mirror below does repairs it says whether the frame goes
                    // on sampling black (`slots_stood_in_sampled_stuck`). A
                    // slot whose record has not changed is never mirrored, so
                    // nothing asks for its picture at all: that stand-in is
                    // the lasting one. A slot whose view is a raw or structured
                    // buffer holds its stand-in by design — the shader reads
                    // the data by address — so it is counted apart
                    // (`buffer_by_design`) rather than as content missing
                    // (`standin_by_program::stand_in_of`).
                    match crate::standin_by_program::stand_in_of(
                        twin.stands_in(index),
                        twin.buffer_by_design(index),
                    ) {
                        crate::standin_by_program::StandInKind::Missing => {
                            crate::descriptor::metal::note_sampled_stand_in();
                            if !twin.needs_mirror(index, at) {
                                crate::descriptor::metal::note_sampled_after_make(twin.stand_in_reason(index));
                                // Which programs that count is made of, so one
                                // run can name what it is missing
                                // (`MIX_STANDIN_BY_PROGRAM`), by the draw's
                                // pixel program: one per draw rather than one
                                // per stage.
                                crate::standin_by_program::note(&named.hash);
                            }
                        }
                        crate::standin_by_program::StandInKind::BufferByDesign => {
                            crate::descriptor::metal::note_buffer_by_design();
                        }
                        crate::standin_by_program::StandInKind::NotAStandIn => {}
                    }
                    // A draw reads this slot now, even where its record has not
                    // changed since it was mirrored: note the copy in use so it
                    // stays in (or goes back into) the GPU's residency set
                    // (`MIX_METAL_TEXTURE_CACHE_MB`).
                    // So too where copies are culled: a copy no draw notes
                    // goes once over the cache's cap (`MIX_METAL_TEXTURE_CULL`).
                    if crate::metal_residency::texture_evict() || crate::metal::texture::cull_on() {
                        twin.note_sampled_at(index);
                    }
                    // The shader may index past this slot at offsets it
                    // computes (a texture array, `tex[i]`): make the deferred
                    // copies a reach beyond it too, else those slots keep
                    // their stand-in (`MIX_METAL_TABLE_REACH`).
                    if crate::metal::texture::cull_on() {
                        let reach = table_reach();
                        if reach > 1 {
                            let last = (index as u64 + u64::from(reach)).min((end - start) / step) as u32;
                            twin.make_deferred(index + 1, last, start, step);
                        }
                    }
                    // mac (`MIX_HEAP_UNTOLD`): this slot's record is read
                    // here, and the slot is made from it below or found made
                    // from it already, so the sync before the submission would
                    // find nothing to make: the slot's told mark goes first,
                    // that a store of the title's landing after this sets it
                    // again for the next sync (`reports::untold`).
                    if untold {
                        crate::descriptor::reports::untold(at);
                    }
                    if twin.needs_mirror(index, at) {
                        if dirty_twin.is_some_and(|dt| !std::ptr::eq(dt, twin)) {
                            let prev = dirty_twin.unwrap();
                            if !dirty_heap.is_empty() {
                                prev.sync_indices(&mut dirty_heap, true);
                                for &(idx, _) in &dirty_heap {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res);
                                    }
                                }
                                dirty_heap.clear();
                            } else {
                                prev.sync_indices(&mut dirty_stack[..dirty_len], true);
                                for &(idx, _) in &dirty_stack[..dirty_len] {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res);
                                    }
                                }
                            }
                            dirty_len = 0;
                        }
                        dirty_twin = Some(twin);
                        if !dirty_heap.is_empty() {
                            dirty_heap.push((index, at));
                        } else if dirty_len < dirty_stack.len() {
                            dirty_stack[dirty_len] = (index, at);
                            dirty_len += 1;
                        } else {
                            dirty_heap.extend_from_slice(&dirty_stack);
                            dirty_heap.push((index, at));
                        }
                    } else {
                        if let Some(dt) = twin.depth_at(index) {
                            self.pending_twin_uses.push(dt);
                        }
                        if let Some(res) = twin.texback_at(index) {
                            self.note_texback(res);
                        }
                    }
                }
            }
        }
        if let Some(twin) = dirty_twin {
            if !dirty_heap.is_empty() {
                twin.sync_indices(&mut dirty_heap, true);
                for &(idx, _) in &dirty_heap {
                    // A raw or structured buffer's stand-in is by design, and
                    // was counted as such above (`stand_in_of`).
                    if twin.stands_in(idx) && !twin.buffer_by_design(idx) {
                        crate::descriptor::metal::note_sampled_after_make(twin.stand_in_reason(idx));
                    }
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res);
                    }
                }
            } else if dirty_len > 0 {
                twin.sync_indices(&mut dirty_stack[..dirty_len], true);
                for &(idx, _) in &dirty_stack[..dirty_len] {
                    if twin.stands_in(idx) && !twin.buffer_by_design(idx) {
                        crate::descriptor::metal::note_sampled_after_make(twin.stand_in_reason(idx));
                    }
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res);
                    }
                }
            }
        }
        if !compute && *visibility == Visibility::Pixel && t.heap {
            self.prepare_material_textures(&shader.hash);
        }
        // mac: what this stage of the draw reads of the heap itself, which no
        // slot can be counted for (`MIX_STANDIN_BY_PROGRAM`'s
        // `unbounded`), and the read dump for a program
        // `MIX_STANDIN_DUMP` names.
        crate::standin_by_program::note_unbounded(unbounded);
        if dumping {
            crate::standin_by_program::dump(&named.hash, shader.stage, &shader.hash, &dump_reads);
        }
        if compute {
            self.histogram_sync(&shader.hash);
            self.probe_compute_writers(shader, &translated.used);
            if shader.hash == PACKED_PRESKIN_SHADER {
                static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                self.current.preskin_batch |= *SYNC.get_or_init(|| {
                    let on = crate::switch::on("MIX_METAL_PRESKIN_BATCH_BOUNDARY");
                    if on {
                        tracing::info!("MIX_METAL_PRESKIN_BATCH_BOUNDARY=1: end the compute encoder at the guest barrier after packed skinning");
                    }
                    on
                });
            }
        }
        true
    }

    /// mac (`MIX_UAV_STANDIN_FIX`): whether the dispatch this stage just
    /// recorded must be left out because an unordered slot it names still
    /// holds the port's stand-in after the makes this recording scheduled
    /// (`crate::uav_standin`). Only where the slot is a **buffer** view with no
    /// address either: then no store through it, formatted or byte-addressed,
    /// could have landed, so leaving the dispatch out loses nothing and
    /// whatever reads those buffers reads the last dispatch that ran. A buffer
    /// stand-in *with* its address still runs (its byte-addressed stores do
    /// land), and so does a **texture** stand-in: every texture slot carries
    /// `gpu` 0 whether its picture is there or not, so a zero there says
    /// nothing about where its stores go, and leaving that dispatch out would
    /// throw away the rest of its work for a store the 1×1 dummy lost already
    /// (`crate::uav_standin::stores_land_nowhere`). Both are counted. Says so,
    /// a bounded number of times a run.
    fn writes_into_a_dummy(&mut self, p: &crate::pipeline::metal::MetalPipeline) -> bool {
        let Some((index, twin)) = self.uav_dummy.take() else { return false };
        if !crate::uav_standin::fix()
            || !twin.stands_in(index)
            || twin.buffer_by_design(index)
            || !crate::uav_standin::stores_land_nowhere(twin.address_at(index), twin.stand_in_reason(index))
        {
            return false;
        }
        if crate::uav_standin::next_left_out_line() {
            tracing::warn!(
                program = p.stages.first().map_or("-", |(shader, _)| shader.hash.as_str()),
                slot = index,
                "MIX_UAV_STANDIN_FIX=1: a dispatch stores through a slot holding the stand-in, so \
                 it is left out and whatever reads those buffers reads the last dispatch that ran"
            );
        }
        true
    }

    fn histogram_sync(&mut self, hash: &str) {
        if crate::exposure_chain::isolated(hash, crate::exposure_chain::sync_on()) {
            self.current.stream.compute_boundary();
        }
    }

    fn root_view_value(&self, dword: u32, place: Option<crate::metal::memory::Place>) -> Option<u32> {
        if dword == mix_shader::emit::ROOT_VIEW_OFFSET {
            return Some(place.map_or(0, |p| p.wrap_offset as u32));
        }
        let uav = u32::from(dword == mix_shader::emit::ROOT_UAV_VIEW);
        Some(self.view_twin().and_then(|t| t.pair_index(place.and_then(|p| p.id))).map_or(0, |index| index + uav))
    }

    /// A user-data dword as the D3D12 path computes it (`draw::State::user_value`).
    fn user_value(&mut self, compute: bool, slot: u8, root: RootType, dword: u32) -> Option<u32> {
        let roots_i = usize::from(compute);
        Some(match (self.roots[roots_i].get(usize::from(slot)), root) {
            (_, RootType::Other(mix_shader::emit::USER_DISPATCH_THREADS)) => {
                self.thread_counts.get(dword as usize).copied().unwrap_or(0)
            }
            // mac: the host's frame time, as f32 bits (`crate::exposure_rate`).
            (_, RootType::Other(mix_shader::emit::USER_FRAME_SECONDS)) => crate::exposure_rate::step_bits(),
            // mac: the draw's quad sample mask, four bits for the pixels of
            // its quad (`MIX_SAMPLE_MASK=1`, `crate::mask_count::quads`).
            (_, RootType::Other(mix_shader::emit::USER_QUAD_SAMPLE_MASK)) => {
                u32::from(self.sample_mask.unwrap_or(0xf))
            }
            // A root view the shader reads through the heap
            // (`mix_shader::emit`, "Root SRVs and root UAVs"): the raw
            // view of the wrap (or contiguous multi-wrap span) holding the
            // root address, which the view heap's twin keeps in its pairs,
            // and the address's offset in it. No wrap holds it: the null pair,
            // which reads 0.
            (Some(Root::View(address)), RootType::Descriptor)
                if dword == mix_shader::emit::ROOT_SRV_VIEW
                    || dword == mix_shader::emit::ROOT_UAV_VIEW
                    || dword == mix_shader::emit::ROOT_VIEW_OFFSET =>
            {
                let address = *address;
                if address != 0 {
                    crate::metal::pages::name_holding(address, 1);
                }
                let place = (address != 0).then(|| self.translate_root_view_cached(address)).flatten();
                return self.root_view_value(dword, place);
            }
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                // The shader reads title memory there through the page table:
                // named, as the D3D12 path makes sure a copy holds it.
                if dword == 0 && *address != 0 {
                    crate::metal::pages::name_holding(*address, 1);
                }
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |(start, _)| (handle - start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => c.get(dword as usize).copied().unwrap_or(0),
            _ => 0,
        })
    }

    /// Opens the render pass the targets need, unless it is open.
    fn pass(&mut self) -> bool {
        let mut no_target_size = (0, 0);
        if self.colors.iter().all(|c| c.is_none()) && self.depth.is_none() {
            no_target_size = self
                .viewports
                .first()
                .map(|v| ((v[0] + v[2]).ceil().clamp(0.0, 16384.0) as u32, (v[1] + v[3]).ceil().clamp(0.0, 16384.0) as u32))
                .filter(|&(w, h)| w > 0 && h > 0)
                .or_else(|| {
                    self.scissors
                        .first()
                        .map(|s| ((s[0] + s[2]).min(16384), (s[1] + s[3]).min(16384)))
                        .filter(|&(w, h)| w > 0 && h > 0)
                })
                .unwrap_or((0, 0));
        }
        let key = PassKey {
            colors: std::array::from_fn(|i| self.colors.get(i).copied().flatten().map(|r| r.key())),
            depth: self.depth.map(|r| r.key()),
            no_target_size,
        };
        if self.pass == Some(key) {
            return true;
        }
        self.end_pass();
        let mut color_meta: Vec<Option<ColorMeta>> = Vec::with_capacity(self.colors.len());
        let mut size = (0, 0);
        let mut layers = u32::MAX;
        let mut back_colors = Vec::new();
        for record in &self.colors {
            match record.and_then(|r| attachment(&r, false).map(|x| (r.resource, x))) {
                Some((res, (a, t, dims, slice_count, view_format))) => {
                    // What every target holds, as D3D12 renders only
                    // there (a store past a smaller target faults).
                    size = smallest(size, dims);
                    let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
                    layers = layers.min(eff_layers);
                    t.written.store(crate::frame::current(), Ordering::Relaxed);
                    crate::metal::texture::note_target(&t);
                    if crate::texback::wanted(res) {
                        back_colors.push(res);
                    }
                    color_meta.push(Some((a, t, slice_count, view_format)));
                }
                None => color_meta.push(None),
            }
        }
        for res in back_colors {
            self.note_texback(res);
        }
        let depth = self.depth.and_then(|r| {
            let (_, words) = r.key();
            let (a, t, dims, slice_count, view_format) = attachment(&r, true)?;
            let has_stencil = format::has_stencil(t.format);
            let read_only = words[0] != 0 && (words[3] & 1 != 0) && (!has_stencil || (words[3] & 2 != 0));
            Some((a, t, dims, slice_count, view_format, has_stencil, !read_only))
        });
        if let Some((_, ref t, _, _, _, _, writes)) = depth {
            self.use_depth_twin(t, crate::metal::texture::DEPTH, writes);
        }
        let mut depth = depth.map(|(a, t, dims, slice_count, view_format, stencil, _)| {
            size = smallest(size, dims);
            let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
            layers = layers.min(eff_layers);
            (a, t, view_format, stencil)
        });
        if layers == u32::MAX || layers == 0 {
            layers = 1;
        }
        // Pre-validate layered slice-offset views so `layers` is finalized
        // before any attachment consumes a pending clear or creates a layered view.
        if layers > 1 {
            let color_ok = color_meta.iter().flatten().all(|(a, t, _, vf)| {
                a.slice == 0 || t.view((*vf, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)).is_some()
            });
            let depth_ok = depth.as_ref().is_none_or(|(a, t, vf, _)| {
                a.slice == 0 || t.view((*vf, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)).is_some()
            });
            if !color_ok || !depth_ok {
                layers = 1;
            }
        }
        // mac (`MIX_METAL_DEAD_STORES`): what this pass is bound to, for
        // the rule that drops the stores nothing reads (`crate::dead_store`).
        // The actions words are only known once the pass is pushed below.
        let mut bound: Vec<(usize, crate::dead_store::Bound)> = Vec::new();
        let mut colors = Vec::with_capacity(color_meta.len());
        for entry in color_meta {
            let index = colors.len();
            let (a, clear_color) = match entry {
                Some((mut a, t, slice_count, view_format)) => {
                    let orig_tex = a.texture;
                    let orig_slice = a.slice;
                    let mut cval = [0.0; 4];
                    if let Some(pos) = self.pending_clears.iter().position(|c| {
                        !c.depth
                            && c.a.texture == orig_tex
                            && c.a.level == a.level
                            && c.a.slice == orig_slice
                            && c.slice_count == slice_count
                            && slice_count == layers
                    }) {
                        let c = self.pending_clears.remove(pos);
                        a.load = 1;
                        cval = c.color;
                    }
                    if layers > 1 && a.slice > 0
                        && let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0))
                    {
                        a.texture = v.handle;
                        a.slice = 0;
                    }
                    bound.push((
                        index,
                        crate::dead_store::Bound {
                            memory: t.memory,
                            actions: 0,
                            load: a.load,
                            store: a.store,
                            depth: false,
                            // The range the pass renders into: the view's own
                            // slices when one slice, the whole run when the
                            // layered view above replaced it.
                            level: a.level,
                            slice: if layers > 1 { orig_slice } else { a.slice },
                            slices: if layers > 1 { layers } else { 1 },
                            bytes: crate::metal::texture::console_bytes(&t) as u64,
                            untouched: false,
                        },
                    ));
                    self.current.keep.push(t);
                    (a, cval)
                }
                None => (Attachment::default(), [0.0; 4]),
            };
            colors.push((a, clear_color));
        }
        let mut bound_depth: Option<(crate::dead_store::Bound, Option<u8>)> = None;
        let depth = depth.take().map(|(mut a, t, view_format, stencil)| {
            let orig_tex = a.texture;
            let orig_slice = a.slice;
            let mut d_load = 0u8;
            let mut s_load = 0u8;
            let mut dval = 1.0f32;
            let mut sval = 0u8;
            if let Some(pos) = self.pending_clears.iter().position(|c| {
                c.depth
                    && c.a.texture == orig_tex
                    && c.a.level == a.level
                    && c.a.slice == orig_slice
                    && c.slice_count == layers
            }) {
                let c = self.pending_clears.remove(pos);
                if c.flags & 1 != 0 {
                    d_load = 1;
                    dval = c.dval;
                }
                if c.flags & 2 != 0 {
                    s_load = 1;
                    sval = c.sval;
                }
            }
            if layers > 1 && a.slice > 0
                && let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
            }
            bound_depth = Some((
                crate::dead_store::Bound {
                    memory: t.memory,
                    actions: 0,
                    load: d_load,
                    store: a.store,
                    depth: true,
                    level: a.level,
                    slice: if layers > 1 { orig_slice } else { a.slice },
                    slices: if layers > 1 { layers } else { 1 },
                    bytes: crate::metal::texture::console_bytes(&t) as u64,
                    untouched: false,
                },
                stencil.then_some(s_load),
            ));
            self.current.keep.push(t);
            let d = Attachment { load: d_load, ..a };
            let s = Attachment { load: s_load, ..a };
            (d, dval, stencil.then_some((s, sval)))
        });
        // Flush any remaining unmatched pending clears before starting this pass.
        if !self.pending_clears.is_empty() {
            let rest = std::mem::take(&mut self.pending_clears);
            for c in rest {
                self.emit_clear(c);
            }
        }
        if colors.iter().all(|(a, _)| a.texture == 0) && depth.is_none() {
            if no_target_size == (0, 0) {
                return false;
            }
            size = no_target_size;
            colors.clear();
            layers = 1;
        }
        let at = self.current.stream.pass(
            &colors,
            depth.as_ref().map(|&(d, dval, _)| (d, dval)),
            depth.as_ref().and_then(|&(_, _, s)| s),
            size,
            1,
            layers,
        );
        // mac (`MIX_METAL_DEAD_STORES`): the pass's attachments, kept until
        // it ends and can be handed to the rule with what its draws read
        // (`crate::dead_store`).
        if crate::dead_store::on() {
            let mut attachments = Vec::with_capacity(bound.len() + 2);
            for (index, b) in bound.drain(..) {
                let actions = crate::dead_store::color_actions(at, index);
                attachments.push(crate::dead_store::Bound { actions, ..b });
            }
            if let Some((b, stencil)) = bound_depth {
                attachments.push(crate::dead_store::Bound { actions: crate::dead_store::depth_actions(at), ..b });
                if let Some(load) = stencil {
                    attachments.push(crate::dead_store::Bound {
                        actions: crate::dead_store::stencil_actions(at),
                        load,
                        ..b
                    });
                }
            }
            self.pass_step = Some(crate::dead_store::Step { at, attachments, ..Default::default() });
        }
        self.pass = Some(key);
        self.reset_pass_state();
        true
    }

    /// mac (`MIX_METAL_DEAD_STORES`): a command that is not a render pass,
    /// with the memories its bindings resolve to (`crate::dead_store`).
    fn push_step(&mut self, at: usize) {
        if !crate::dead_store::on() {
            return;
        }
        let mut step = crate::dead_store::Step {
            at,
            reads: std::mem::take(&mut self.reads),
            reads_anything: self.reads_anything,
            ..Default::default()
        };
        self.reads_anything = false;
        if step.reads.is_empty() && !step.reads_anything {
            return;
        }
        step.reads.shrink_to_fit();
        self.steps.push(step);
    }

    /// Records the draw's state and arguments; false if it cannot draw.
    fn bind_draw(&mut self) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        self.bind_draw_rects(None, None)
    }

    /// Records the draw's state and arguments; when `expand` is `Some((rects, first, indexed))`,
    /// expands per-vertex input-layout rectangle buffers (`p.rect_inputs`) into shared
    /// Metal staging buffers for a triangle-list draw of `rects * 6` vertices from 0.
    fn bind_draw_rects(
        &mut self,
        expand: Expand,
        mesh_group_word: Option<u32>,
    ) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| !p.compute)
        else {
            dropped(self.pipeline as This, crate::dropstat::Why::Pipeline);
            return None;
        };
        // mac: one count per draw of it, by the pixel program where there is
        // one, so a run says whether a program draws at all
        // (`MIX_DRAWS_BY_PROGRAM`). Every graphics draw of this list comes
        // through here, mesh draws included.
        let drawn = p.stages.iter().rev().find(|(_, v)| *v == Visibility::Pixel).or(p.stages.first());
        if let Some((shader, _)) = drawn {
            crate::standin_by_program::note_draw(&shader.hash);
        }
        self.pending_twin_uses.clear();
        let heaps = self.heap_handles();
        let n_stages = p.stages.len();
        let mut stages = std::mem::take(&mut self.stage_args);
        if stages.len() < n_stages {
            stages.resize_with(n_stages, || (RenderStage::Vertex, Vec::new(), Vec::new()));
        }
        let mut ok_stages = true;
        // mac (`MIX_RECT_LIST_FIX`): a rectangle list of a pipeline with no
        // geometry program of its own runs the `rectangle_gs` variant made for
        // it, whose vertex program is the object program of the converter's
        // geometry emulation (`MetalPipeline::rect_geometry`).
        let lazy_rect = (self.topology == RECTANGLE_LIST && p.geometry.is_none() && p.rect_inputs.is_empty())
            .then(|| p.rect_geometry())
            .flatten();
        let use_geo = p.geometry.is_some() || lazy_rect.is_some();
        for (i, stage_arg) in p.stages.iter().enumerate() {
            let stage = match stage_arg.1 {
                Visibility::Pixel => RenderStage::Fragment,
                Visibility::Mesh => RenderStage::Mesh,
                // The converter's geometry emulation runs the vertex
                // program as an object program.
                _ if use_geo => RenderStage::Object,
                _ => RenderStage::Vertex,
            };
            let entry = &mut stages[i];
            entry.0 = stage;
            if !self.arguments_into(p, i, false, &mut entry.1, &mut entry.2, ArgumentOverrides {
                mesh_group_word, shadow_samples: None,
            }) {
                ok_stages = false;
                break;
            }
        }
        if !ok_stages {
            self.stage_args = stages;
            dropped(self.pipeline as This, crate::dropstat::Why::Bind);
            return None;
        }
        self.apply_pending_twin_uses();
        self.name_packed_clothing_pages(p);
        self.probe_material_inputs(p);
        self.probe_skin_lighting(p);
        let post_probe = self.probe_post_inputs(p);
        // mac (`MIX_METAL_DEAD_STORES`): the pass this draw goes in is open
        // now, so what its stages read belongs to it and to no other
        // (`crate::dead_store`).
        let reads = std::mem::take(&mut self.reads);
        let reads_anything = std::mem::take(&mut self.reads_anything);
        // mac (`MIX_METAL_BARRIER_IN_PASS`): a barrier held this pass's
        // encoder open for a draw that reads none of its attachments. This one
        // names one, so the tiles are stored here — the one place the split was
        // ever needed, and the pass reopens below as it always did
        // (`crate::tile_pass`).
        if self.pass_barrier_holds && !crate::tile_pass::keep_open(&reads, reads_anything, &self.open_pass_memories()) {
            self.end_pass();
        }
        if !self.pass() {
            self.stage_args = stages;
            self.reads = reads;
            self.reads_anything = reads_anything;
            return None;
        }
        if let Some(step) = self.pass_step.as_mut() {
            step.reads.extend(reads);
            step.reads_anything |= reads_anything;
        }
        if post_probe.is_some() {
            self.post_probe = post_probe;
        }
        self.probe_pipeline(p);
        // mac (`MIX_VISHAIR_PROBE`): the strand hair's draws render the
        // visibility buffer a later pass classifies, so a window says what the
        // port gave them - the formats, blend, depth state and the quad sample
        // mask - and, once a window, what they left in that target
        // (`crate::vishair`, the frame line's `strand_` fields).
        if crate::vishair::on()
            && p.stages
                .iter()
                .any(|(shader, v)| *v == Visibility::Pixel && crate::vishair::draws_hair(&shader.hash))
        {
            self.note_strand_draw(p);
        }
        // Prepare any expanded rectangle vertex buffers before writing into stream.
        let mut expanded_slots: Vec<(u32, Handle, u32)> = Vec::new();
        if let Some((rects, first, indexed)) = expand {
            let Some(m) = crate::metal::metal() else {
                self.stage_args = stages;
                return None;
            };
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<(u32, u32)> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .map(|&(_, off, fmt)| (off, fmt))
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let stride = v.stride as usize;
                let out_bytes = (rects as usize).saturating_mul(6).saturating_mul(stride);
                if out_bytes == 0 {
                    continue;
                }
                let Some(buf) = m.new_buffer(out_bytes.next_multiple_of(65536)) else {
                    self.stage_args = stages;
                    return None;
                };
                let src_va = if indexed.is_some() {
                    v.address
                } else {
                    v.address + u64::from(first) * u64::from(v.stride)
                };
                self.current.rect_expands.push(RectExpand {
                    src_va,
                    src_size: v.size as usize,
                    dst_ptr: buf.cpu as *mut u8,
                    rects: rects as usize,
                    stride,
                    elements: elems,
                    indexed,
                    handle: buf.handle,
                });
                expanded_slots.push((slot, buf.handle, v.stride));
            }
        }
        let (depth, cull) = self.clothing_probe_raster(p);
        // mac (`MIX_DRAW_DROP_STATS`): a rectangle list `MIX_RECT_LIST_FIX`
        // draws where the port used to drop it - a pipeline with an input layout
        // expanded at submission, or one given the `rectangle_gs` variant above -
        // counted per frame and named by its pipeline.
        if self.topology == RECTANGLE_LIST && p.rect_list_fixed() {
            let pipeline = self.pipeline as This;
            crate::dropstat::note_rect_list_draw(|| crate::pipeline::key_of(pipeline));
        }
        let s = &mut self.current.stream;
        let rpipe = lazy_rect.map_or(p.handle, |(handle, _)| handle);
        if self.pass_rpipe != Some((rpipe, depth)) {
            s.render_pipeline(rpipe, depth);
            self.pass_rpipe = Some((rpipe, depth));
        }
        let r = p.raster;
        let rkey = (cull, r.winding, r.fill, r.bias.map(f32::to_bits), r.clip);
        if self.pass_raster != Some(rkey) {
            s.raster(cull, r.winding, r.fill, r.bias, r.clip);
            self.pass_raster = Some(rkey);
        }
        if self.pass_vp_dirty && !self.viewports.is_empty() {
            s.viewports(&self.viewports);
            self.pass_vp_dirty = false;
        }
        if self.pass_sc_dirty && !self.scissors.is_empty() {
            s.scissors(&self.scissors);
            self.pass_sc_dirty = false;
        }
        if self.pass_blend_dirty {
            s.blend_color(self.blend);
            self.pass_blend_dirty = false;
        }
        if self.pass_sref_dirty {
            s.stencil_ref(self.stencil, self.stencil);
            self.pass_sref_dirty = false;
        }
        // An input layout's slots: the title's buffers in title memory; a
        // slot left unbound reads zeros, as on D3D12. Skip re-emitting when
        // all needed slots were already emitted in this open pass and did not change.
        let need_vb = p.vertex_slots != 0
            && (expand.is_some() || (self.pass_vb_valid & p.vertex_slots) != p.vertex_slots);
        if need_vb {
            let zeros = crate::metal::pages::zeros().unwrap_or(0);
            let mut fixes = [(0usize, 0u64, 0u64); 16];
            let mut n_fixes = 0usize;
            let mut buffers = [(0u32, 0 as Handle, 0u64, 0u32); 16];
            let mut n_bufs = 0usize;
            let pipeline = self.pipeline as This;
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let k = n_bufs;
                buffers[n_bufs] = if let Some(&(_, handle, stride)) = expanded_slots.iter().find(|&&(es, _, _)| es == slot) {
                    (slot, handle, 0, stride)
                } else {
                    let v = self.vertex[slot as usize].filter(|v| v.address != 0);
                    let place = v
                        .inspect(|v| crate::metal::pages::name_holding(v.address, u64::from(v.size)))
                        .and_then(|v| Some((self.translate_slot(v.address, u64::from(v.size))?, v.stride)));
                    match (place, v) {
                        (Some((p, stride)), Some(v)) => {
                            fixes[n_fixes] = (k, v.address, u64::from(v.size));
                            n_fixes += 1;
                            (slot, p.handle, p.offset, stride)
                        }
                        // mac: the slot names title memory and the port has none
                        // to read there - the title freed it, or never committed
                        // it (a miss `crate::slot_miss` could not repair): the
                        // fetch reads zeros and every vertex of this draw is the
                        // origin. The draw is not dropped, it is drawn as nothing,
                        // and `crate::dropstat` counts it (`MIX_DRAW_DROP_STATS=1`).
                        (None, Some(_)) => {
                            let key = || crate::pipeline::key_of(pipeline);
                            crate::dropstat::note_zero_vertex_buffer(key);
                            (slot, zeros, 0, 0)
                        }
                        _ => (slot, zeros, 0, 0),
                    }
                };
                n_bufs += 1;
            }
            let s = &mut self.current.stream;
            s.vertex_buffers(&buffers[..n_bufs]);
            // Per buffer k: its handle and offset, operands 2 + 4k and 3 + 4k.
            for &(k, va, len) in &fixes[..n_fixes] {
                s.fix_place(2 + 4 * k, 3 + 4 * k, va, len);
            }
            if expand.is_some() {
                self.pass_vb_valid &= !p.vertex_slots;
            } else {
                self.pass_vb_valid |= p.vertex_slots;
            }
        }
        let s = &mut self.current.stream;
        // mac (`MIX_METAL_ENCODER_FENCES=deps`): what the heaps these stages
        // bind are to them, so the rule knows whether the draws reach views
        // their operands do not name, and whether they may write them
        // (`crate::encfence`).
        let reach = (crate::encfence::on() && (heaps.0 != 0 || heaps.1 != 0)).then(|| p.heap_reach());
        for (stage, args, fixes) in &stages[..n_stages] {
            s.args(*stage, heaps, args);
            if let Some(reach) = reach {
                s.heap_reach(reach);
            }
            s.fix_bytes(fixes);
        }
        self.stage_args = stages;
        // mac (`MIX_VISHAIR_PROBE`): the program this draw writes depth
        // through, so a strand draw after it says what its own depth test reads
        // (`crate::vishair`, the frame line's `depth_att=`; nothing while the
        // probe is off).
        if crate::vishair::on()
            && p.depth_args.write != 0
            && let Some(d) = self.depth
        {
            crate::vishair::note_depth_writer(d.resource as usize, p.pixel_program);
        }
        if crate::ambient_estimate::on()
            && crate::pipeline::ambient_role(self.pipeline as This) & crate::ambient::DRAWS_SKY != 0
            && let Some(Some(sky)) = self.colors.first()
        {
            crate::ambient_estimate::metal_sky_drawn(sky.resource);
        }
        Some(p)
    }

    /// Runs `MIX_AMBIENT=estimate` passes on Metal right after matching
    /// compute dispatches (matching `draw::State::ambient`).
    fn ambient(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use mix_shader::native::ResourceType;
        if !crate::ambient_estimate::on() {
            return;
        }
        let role = crate::pipeline::ambient_role(self.pipeline as This);
        let estimate = crate::ambient_estimate::roles();
        if role & (crate::ambient::RESOLVES | crate::ambient::ENDS_REFLECTIONS | estimate) == 0 {
            return;
        }
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let image = |kind: ResourceType, (slot, offset): (u8, u32)| -> Option<This> {
            translated.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else {
                return None;
            };
            let pin = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let placed = crate::descriptor::host::placed_texture(&pin);
            let texture = match (placed.as_ref().unwrap_or(&pin), kind) {
                (&View::Unordered(r, ..), ResourceType::Uav) => r,
                (&View::Shader(r, _), ResourceType::Srv) => r,
                _ => 0,
            };
            (texture != 0).then_some(texture as This)
        };
        let s = &mut self.current.stream;
        let k = &mut self.current.keep;
        if role & crate::ambient_estimate::KEEPS != 0 {
            match image(ResourceType::Uav, crate::ambient_estimate::RADIANCE) {
                Some(radiance) => {
                    crate::ambient_estimate::metal_keep(s, k, radiance);
                }
                None => {
                    static MISSING: std::sync::Once = std::sync::Once::new();
                    MISSING.call_once(|| {
                        tracing::warn!(
                            "no ambient estimate: the light visible surfaces send out is not at its place in the \
                             table (metal)"
                        )
                    });
                }
            }
        } else if role & crate::ambient_estimate::LIGHTS_AIR != 0 {
            if let Some(scattered) = image(ResourceType::Uav, crate::ambient_estimate::AIR) {
                crate::ambient_estimate::metal_air(s, k, scattered);
            }
        } else if role & crate::ambient::RESOLVES != 0 {
            match image(ResourceType::Uav, crate::ambient::LIGHT) {
                Some(light) => {
                    let depth = image(ResourceType::Srv, crate::ambient::DEPTH);
                    crate::ambient_estimate::metal_raise(s, k, light, depth);
                }
                None => {
                    static MISSING: std::sync::Once = std::sync::Once::new();
                    MISSING.call_once(|| {
                        tracing::warn!(
                            "no ambient estimate: the resolve's light image is not at its place in the table (metal)"
                        )
                    });
                }
            }
        } else {
            match image(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                Some(reflections) => {
                    crate::ambient_estimate::metal_hold(s, k, reflections);
                }
                None => {
                    static MISSING: std::sync::Once = std::sync::Once::new();
                    MISSING.call_once(|| {
                        tracing::warn!(
                            "no ambient estimate: the reflections image is not at its place in the table (metal)"
                        )
                    });
                }
            }
        }
    }

    /// Clears or scales the 3D ray-traced alpha-light volume right after
    /// `CS_SpatialFilterAlpha` (`MIX_ALPHA_LIGHT`, matching `draw::State::alpha_light`).
    fn alpha_light(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use mix_shader::native::ResourceType;
        if !crate::pipeline::alpha_light(self.pipeline as This) {
            return;
        }
        let Some(mode) = crate::alpha_light::mode() else { return };
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let (slot, offset) = crate::alpha_light::VOLUME;
        let used = translated.used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        });
        if !used {
            return;
        }
        let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else { return };
        let Some(pin) = crate::descriptor::view(table + u64::from(offset) * 4) else { return };
        let placed = crate::descriptor::host::placed_texture(&pin);
        let volume = match placed.as_ref().unwrap_or(&pin) {
            &View::Unordered(r, ..) if r != 0 => r as This,
            _ => return,
        };
        let Some(t) = crate::metal::texture::texture(volume) else { return };
        if t.kind != crate::metal::texture::kind::THREE || !format::shader_writable(t.format) {
            return;
        }
        let (op_mode, values) = match mode {
            crate::alpha_light_set::Mode::Clear => (7u64, [0u32; 4]),
            crate::alpha_light_set::Mode::Scale(s) => (10u64, [s.to_bits(), 0, 0, 0]),
        };
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                mode = ?mode,
                width = t.width,
                height = t.height,
                slices = t.depth_or_layers.max(1),
                format = t.format,
                "MIX_ALPHA_LIGHT: the first volume it clears or scales (metal)"
            )
        });
        self.current.stream.clear_uav(
            op_mode,
            t.handle,
            0,
            u64::from(t.width) | (u64::from(t.height) << 32),
            u64::from(t.depth_or_layers.max(1)),
            values,
        );
        self.current.keep.push(t);
    }
}

/// A render-target or depth record's attachment: its texture (or a view in
/// the record's format), level and slice, with the texture and its level's size.
/// The level, first slice (or 3D depth plane) and slice count a render target
/// view (`depth` false) or depth view description names: `words` as
/// [`RtvRecord::key`] gives them (described flag, then the view).
fn view_subresources(words: &[u32; 7], depth: bool, total_slices: u32) -> (u32, u32, u32) {
    let total = total_slices.max(1);
    if words[0] == 0 {
        return (0, 0, total);
    }
    let count = |raw: u32, first: u32| {
        let avail = total.saturating_sub(first).max(1);
        if raw == 0 || raw == u32::MAX { avail } else { raw.min(avail) }
    };
    if depth {
        // D3D12_DEPTH_STENCIL_VIEW_DESC: format, dimension, flags, then
        // 1D and 2D (mip), 1D and 2D arrays (mip, first slice, slices),
        // 2D multisample (nothing), its array (first slice, slices).
        return match words[2] {
            2 | 4 => (words[4], words[5], count(words[6], words[5])),
            5 => (0, 0, 1),
            6 => (0, words[4], count(words[5], words[4])),
            _ => (words[4], 0, 1),
        };
    }
    // D3D12_RENDER_TARGET_VIEW_DESC: format, dimension, then 1D (mip),
    // 2D (mip, plane), 1D and 2D arrays and 3D (mip, first slice or depth
    // plane, slices), 2D multisample (nothing), its array (first slice, slices).
    match words[2] {
        3 | 5 | 8 => (words[3], words[4], count(words[5], words[4])),
        6 => (0, 0, 1),
        7 => (0, words[3], count(words[4], words[3])),
        _ => (words[3], 0, 1),
    }
}

#[cfg(test)]
fn view_level_and_slice(words: &[u32; 7], depth: bool) -> (u32, u32) {
    let (level, slice, _) = view_subresources(words, depth, 1);
    (level, slice)
}

/// Render target and depth views refused for naming a level or slice their
/// texture has not (a pass with one faults the GPU).
static OUT_OF_RANGE_VIEWS: AtomicU64 = AtomicU64::new(0);

fn attachment(r: &RtvRecord, depth: bool) -> Option<AttachmentView> {
    let (_, words) = r.key();
    attachment_from(r.resource, words, depth)
}

fn attachment_from(resource: This, words: [u32; 7], depth: bool) -> Option<AttachmentView> {
    let t = crate::metal::texture::texture(resource)?;
    let (described, format) = (words[0] != 0, words[1]);
    // Probe level first so 3D depth-plane count uses that mip's depth.
    let (level_probe, _, _) = view_subresources(&words, depth, 1);
    let slices = if t.kind == crate::metal::texture::kind::THREE {
        (t.depth_or_layers >> level_probe).max(1)
    } else {
        t.depth_or_layers.max(1)
    };
    let (level, slice, slice_count) = view_subresources(&words, depth, slices);
    // Metal renders only into textures made to be rendered into.
    if t.usage & 4 == 0 {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, usage = t.usage, "metal: a target view of a texture not made for rendering");
        }
        return None;
    }
    if level >= t.mips.max(1) || slice >= slices {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, mips = t.mips, slices, "metal: a target view past its texture");
        }
        return None;
    }
    let view_format = if described && format != 0 && !format::has_depth(t.format) {
        t.packed_color_view(format::pixel(crate::resource::pc_format(format)))
    } else {
        t.format
    };
    let texture = if view_format == t.format {
        t.handle
    } else {
        let view_slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
        t.view((view_format, t.kind, 0, t.mips, 0, view_slices, 0))?.handle
    };
    let size = ((t.width >> level).max(1), (t.height >> level).max(1));
    Some((Attachment { texture, level: level as u16, slice: slice as u16, load: 0, store: 0 }, t, size, slice_count, view_format))
}

/// The smaller of two sizes in each dimension, (0, 0) taken as none yet.
fn smallest(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    if a == (0, 0) { b } else { (a.0.min(b.0), a.1.min(b.1)) }
}

/// The console's rectangle lists: three corners each, the fourth added by
/// the pipeline's geometry program.
const RECTANGLE_LIST: u32 = 17;

/// `D3D_PRIMITIVE_TOPOLOGY` as `MTLPrimitiveType`. The console's triangle
/// fans, line loops, quads and quad strips are drawn as triangle lists, as
/// the D3D12 path draws them; rectangle lists only through a geometry
/// program, their own or the one `MetalPipeline::rect_geometry` makes for
/// them ([`Recording::geometry_draw`]).
fn primitive(topology: u32) -> Option<u64> {
    match topology {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 | 6 | 18 | 19 | 20 => Some(3),
        5 => Some(4),
        _ => None,
    }
}

fn list_uploads(this: This) -> Vec<Arc<super::Upload>> {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

extern "system" fn close(this: This) -> crate::object::HRESULT {
    let uploads = list_uploads(this);
    with_state(this, |r| r.close_with(uploads));
    crate::object::S_OK
}

extern "system" fn reset(this: This, _allocator: This, pipeline: This) -> crate::object::HRESULT {
    // Drop the list's upload references; any segments already submitted retain
    // their own `Arc<Upload>` clones until the GPU finishes running them.
    // SAFETY: called from the list's own methods.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let old = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    with_state(this, |r| {
        let arg_buf = std::mem::take(&mut r.arg_buf);
        let stage_args = std::mem::take(&mut r.stage_args);
        // mac (`MIX_VISHAIR_PROBE`): a target armed by the list that just
        // ended and never downloaded goes with the recording here, so the
        // window goes on wanting its snapshot rather than having spent it.
        crate::vishair::land_strand_snapshot(false);
        *r = Recording {
            pipeline: pipeline as usize,
            arg_buf,
            stage_args,
            blend: [1.0; 4],
            ..Default::default()
        };
    });
    drop(old);
    crate::object::S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> crate::object::HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    with_state(this, |r| r.pipeline = pipeline as usize);
}

extern "system" fn topology(this: This, topology: u32) {
    with_state(this, |r| r.topology = topology);
}

extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    if viewports.is_null() {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let v = unsafe { std::slice::from_raw_parts(viewports, count.min(16) as usize) };
    with_state(this, |r| {
        r.viewports.clear();
        r.viewports.extend(v.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth]));
        r.pass_vp_dirty = true;
    });
}

extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    if rects.is_null() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let v = unsafe { std::slice::from_raw_parts(rects, count.min(16) as usize) };
    with_state(this, |r| {
        r.scissors.clear();
        r.scissors.extend(v.iter().map(|s| {
            let (left, top) = (s.left.max(0) as u32, s.top.max(0) as u32);
            [left, top, (s.right.max(0) as u32).saturating_sub(left), (s.bottom.max(0) as u32).saturating_sub(top)]
        }));
        r.pass_sc_dirty = true;
    });
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: four floats, or null for ones.
    let f = if factor.is_null() { [1.0; 4] } else { unsafe { *factor } };
    with_state(this, |r| {
        r.blend = f;
        r.pass_blend_dirty = true;
    });
}

extern "system" fn stencil_ref(this: This, reference: u32) {
    with_state(this, |r| {
        r.stencil = reference;
        r.pass_sref_dirty = true;
    });
}

/// `OMSetSampleMaskX` (list method 0x470), for a draw whose pixel program
/// reads the mask (`MIX_SAMPLE_MASK=1`): the four pixels of a quad,
/// from [`crate::mask_count::quads`]. Full again at the list's start and
/// after a reset.
pub(super) fn sample_mask(this: This, mask: u64) {
    if !crate::mac_switches::sample_mask() {
        return;
    }
    with_state(this, |r| r.sample_mask = crate::mask_count::quads(mask));
}

extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    if heaps.is_null() {
        return;
    }
    // SAFETY: the title passes `count` heaps.
    let hs = unsafe { std::slice::from_raw_parts(heaps, count.min(2) as usize) };
    with_state(this, |r| {
        r.heaps = [0; 2];
        r.heap_spans = [None; 2];
        for &h in hs {
            if h.is_null() {
                continue;
            }
            let heap = crate::descriptor::heap(h);
            let i = usize::from(heap.samplers());
            r.heaps[i] = h as usize;
            r.heap_spans[i] = heap.metal_span();
        }
    });
}

fn set_root(this: This, compute: bool, slot: u32, root: Root) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        roots[slot as usize] = root;
    });
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    set_root(this, true, slot, Root::Table(handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    set_root(this, false, slot, Root::Table(handle));
}

fn constants(this: This, compute: bool, slot: u32, values: &[u32], offset: u32) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        let mut c = match std::mem::take(&mut roots[slot as usize]) {
            Root::Constants(c) => c,
            _ => Vec::new(),
        };
        let end = offset as usize + values.len();
        if c.len() < end {
            c.resize(end, 0);
        }
        c[offset as usize..end].copy_from_slice(values);
        roots[slot as usize] = Root::Constants(c);
    });
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, true, slot, &[value], offset);
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, false, slot, &[value], offset);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, true, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, false, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    set_root(this, true, slot, Root::View(address));
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    set_root(this, false, slot, Root::View(address));
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: an index view or null.
    let v = (!view.is_null()).then(|| unsafe { view.read_unaligned() });
    with_state(this, |r| {
        r.index = v.map(|v| (v.address, v.size, v.format));
        // mac: what this draw's index range is missing, named with the
        // pipeline the recording has set (`MIX_METAL_GEOMETRY_PROBE=1`, off
        // by default: `crate::geometry_probe`).
        if crate::geometry_probe::on()
            && let Some(v) = v.filter(|v| v.address != 0 && v.size != 0)
        {
            let program = crate::pipeline::key_of(r.pipeline as This);
            crate::geometry_probe::probe(v.address, u64::from(v.size), program);
        }
    });
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    // Translated vertex programs fetch from memory themselves; pipelines
    // with input layouts read these.
    with_state(this, |r| {
        let probing = crate::geometry_probe::on();
        let mut program = None;
        for i in 0..count {
            let slot = (start + i) as usize;
            if slot < r.vertex.len() {
                // SAFETY: the title passes `count` views, or null to unbind.
                let next = (!views.is_null()).then(|| unsafe { views.add(i as usize).read_unaligned() });
                r.vertex[slot] = next;
                r.pass_vb_valid &= !(1u32 << slot);
                // mac: what this draw's vertex range is missing, the same
                // question `index_buffer` asks (`MIX_METAL_GEOMETRY_PROBE`).
                if probing
                    && let Some(v) = next.filter(|v| v.address != 0 && v.size != 0)
                {
                    let key = program.get_or_insert_with(|| crate::pipeline::key_of(r.pipeline as This));
                    crate::geometry_probe::probe(v.address, u64::from(v.size), key.clone());
                }
            }
        }
    });
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let mut colors = Vec::with_capacity(count.min(8) as usize);
    for i in 0..count.min(8) as usize {
        let handle = if handles.is_null() {
            0
        } else if one_range != 0 {
            // SAFETY: the first handle; the others follow at the RTV step.
            unsafe { *handles + i as u64 * 128 }
        } else {
            // SAFETY: the title passes `count` handles.
            unsafe { *handles.add(i) }
        };
        colors.push(crate::descriptor::rtv_record(handle));
    }
    // SAFETY: a depth handle or null.
    let depth = (!depth.is_null()).then(|| crate::descriptor::dsv_record(unsafe { *depth })).flatten();
    // mac (`MIX_DUMP_TARGETS`): what the frame renders to, noted here
    // with the Metal texture's handle whatever frame is being recorded: the
    // D3D12 note asks for a host texture, which is never made under Metal, and
    // the present decides which of the notes it reads.
    #[cfg(feature = "diagnostics")]
    if crate::capture::dump_on() {
        for record in colors.iter().flatten() {
            if let Some(t) = crate::metal::texture::texture(record.resource) {
                crate::capture::note_metal_target(record.resource, &t);
            }
        }
    }
    with_state(this, |r| {
        r.colors = colors;
        r.depth = depth;
    });
}

impl Recording {
    /// Whether the draw goes through a geometry program (its sizes), the input
    /// being triangles: a rectangle list's, its own or the `rectangle_gs`
    /// variant made for it (`MetalPipeline::rect_geometry`), or a triangle
    /// list's for a pipeline that has one. `None` for other draws; a rectangle
    /// list with neither program is dropped (counted).
    fn geometry_draw(&self) -> Result<Option<crate::metal::stream::GeometrySizes>, ()> {
        let p = crate::pipeline::metal_pipeline(self.pipeline as This);
        if self.topology == RECTANGLE_LIST {
            return match p.and_then(|p| p.rect_geometry()) {
                Some((_, sizes)) => Ok(Some(sizes)),
                None => Err(()),
            };
        }
        let sizes = p.and_then(|p| p.geometry);
        match (self.topology, sizes) {
            (t, Some(s)) if primitive(t) == Some(3) => Ok(Some(s)),
            _ => Ok(None),
        }
    }
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    super::count_draw();
    with(this, |r| {
        if r.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(r.pipeline as This).is_some_and(|p| !p.rect_inputs.is_empty())
        {
            let rects = vertices / 3;
            if rects > 0 && instances > 0 && let Some(p) = r.bind_draw_rects(Some((rects, first, None)), None) {
                hair_draw(p, rects * 6, instances);
                r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
                r.probe_character_draw(None);
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw() else {
            dropped(r.pipeline as This, crate::dropstat::Why::Rects);
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            dropped(r.pipeline as This, crate::dropstat::Why::Primitive);
            return;
        };
        if let Some(p) = r.bind_draw() {
            hair_draw(p, vertices, instances);
            let emit = |s: &mut Stream| match geometry {
                Some(sizes) => s.draw_geometry(sizes, None, vertices, instances, first, 0, first_instance),
                None => s.draw(kind, first, vertices, instances, first_instance),
            };
            emit(&mut r.current.stream);
            // mac (`MIX_CONSERVATIVE_EMULATE`): the same draw again, as its
            // triangles' edges, for a pipeline that asked for conservative
            // rasterization - which Metal has not (`crate::conservative`).
            r.conservative_lines(p, emit);
            r.probe_character_draw(None);
        }
    });
}

extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    super::count_draw();
    with(this, |r| {
        if r.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(r.pipeline as This).is_some_and(|p| !p.rect_inputs.is_empty())
        {
            let rects = indices / 3;
            if let Some((idx_addr, idx_size, idx_fmt)) = r.index
                && rects > 0
                && instances > 0
            {
                let wide = idx_fmt == 42;
                let skip = u64::from(first) * if wide { 4 } else { 2 };
                if skip < u64::from(idx_size)
                    && let Some(p) = r.bind_draw_rects(Some((rects, 0, Some((idx_addr + skip, wide, base)))), None)
                {
                    hair_draw(p, rects * 6, instances);
                    r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
                    r.probe_character_draw(None);
                }
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw() else {
            dropped(r.pipeline as This, crate::dropstat::Why::Rects);
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            dropped(r.pipeline as This, crate::dropstat::Why::Primitive);
            return;
        };
        let Some((address, size, format)) = r.index else {
            dropped(r.pipeline as This, crate::dropstat::Why::Primitive);
            return;
        };
        crate::metal::pages::name_holding(address, u64::from(size));
        // R16_UINT (57) or R32_UINT (42).
        let wide = format == 42;
        let Some(place) = r.translate_slot(address, u64::from(size)) else {
            dropped(r.pipeline as This, crate::dropstat::Why::Place);
            return;
        };
        if let Some(p) = r.bind_draw() {
            hair_draw(p, indices, instances);
            // The draw and the fixups its own start leaves in the stream: what
            // the second pass of `MIX_CONSERVATIVE_EMULATE` repeats, since a
            // fix names the command before it.
            let emit = |s: &mut Stream| match geometry {
                // The converter's emulation reads the indices from their
                // start, at the first index.
                Some(sizes) => {
                    let indices_at = crate::metal::stream::GeometryIndices { wide, address: place.gpu };
                    s.draw_geometry(sizes, Some(indices_at), indices, instances, first, base, first_instance);
                    s.fix_gpu(1, address, u64::from(size), true);
                }
                None => {
                    let skip = u64::from(first) * if wide { 4 } else { 2 };
                    let offset = place.offset + skip;
                    s.draw_indexed(kind, indices, wide, (place.handle, offset), instances, base, first_instance);
                    s.fix_place(3, 4, address + skip, u64::from(size).saturating_sub(skip).max(1));
                }
            };
            emit(&mut r.current.stream);
            // mac (`MIX_CONSERVATIVE_EMULATE`): the same draw again, as its
            // triangles' edges, for a pipeline that asked for conservative
            // rasterization - which Metal has not (`crate::conservative`).
            r.conservative_lines(p, emit);
            r.probe_character_draw(None);
        }
    });
}

extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_draw();
    with(this, |r| {
        if let Some(p) = r.bind_draw().filter(|p| p.mesh) {
            r.current.stream.draw_mesh([x, y, z], p.threads);
            r.probe_packed_depth_draw(p, probe::DepthMeshDispatch::Direct([x, y, z]));
            r.probe_character_draw(Some([x, y, z]));
        }
    });
}

extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, _indirect: u64, _payload: u64) {
    dispatch_mesh(this, x, 1, 1);
}

/// Whether a dispatch with title pipeline `pipeline` is held back, as the
/// D3D12 path holds it (`State::execute_indirect`, `State::dispatch`): the
/// acceleration-structure builder's in a frame it does not run whole
/// (`crate::pipeline::held_back`; partial runs leave garbage bounds in title
/// memory), and ray passes with nothing to trace.
fn held_back(pipeline: This) -> bool {
    crate::pipeline::held_back(pipeline) || crate::pipeline::ray_pass_left_out(pipeline, false)
}

/// mac: counts a draw or dispatch this list dropped for `why` and names the
/// pipeline it needed (`crate::dropstat`). The count the D3D12 path keeps
/// (`crate::draw::note_drop`) is never reached by a Metal draw, so without
/// this a class of meshes that vanishes leaves no trace on the frame line.
fn dropped(pipeline: This, why: crate::dropstat::Why) {
    crate::dropstat::note(why, || crate::pipeline::key_of(pipeline));
}

fn dispatch_with(this: This, asked: [u32; 3], flags: u32) {
    with(this, |r| {
        if held_back(r.pipeline as This) {
            return;
        }
        // mac (`MIX_TINY_DISPATCH_OPT`): a dispatch of no threadgroup
        // launches none, and D3D12 gives it no side effect, so it is left out
        // before anything of it is resolved or recorded.
        if crate::tiny_dispatch::on() && crate::tiny_dispatch::no_work(asked) {
            crate::tiny_dispatch::note_elided();
            return;
        }
        let (mut form, mut groups, mut threads) = (None, asked, [0; 3]);
        // Flag 0x20: counted in threads, not groups (as `draw::State::dispatch_x`).
        if flags & 0x20 != 0 {
            match crate::pipeline::metal_counted(r.pipeline as This) {
                crate::pipeline::MetalCounted::Groups => {}
                crate::pipeline::MetalCounted::Form(p, group) => {
                    form = Some(p);
                    threads = asked;
                    groups = std::array::from_fn(|i| asked[i].div_ceil(group[i]));
                }
                crate::pipeline::MetalCounted::Missing(why) => {
                    crate::pipeline::stop_builder(why);
                    return;
                }
            }
        }
        let Some(p) = crate::metal::metal()
            .and(form.or_else(|| crate::pipeline::metal_pipeline(r.pipeline as This)))
            .filter(|p| p.compute)
        else {
            dropped(r.pipeline as This, crate::dropstat::Why::Pipeline);
            return;
        };
        // mac: the dispatch is counted by its program, so a run says whether a
        // pass ran at all (`MIX_DISPATCHES_BY_PROGRAM`). Past the returns
        // above, so a dispatch held back with the builder, left out by
        // `MIX_RAY_SKIP` or dropped for a missing pipeline is not counted.
        if let Some((shader, _)) = p.stages.first() {
            crate::standin_by_program::note_dispatch(&shader.hash);
        }
        let alternate = p.shadow_comparison().filter(|_| probe::compare_checkerboard_this_frame());
        let shadow_sample = p.shadow_sample_pipeline(probe::compare_checkerboard_this_frame)
            .and_then(|pipeline| probe::checkerboard_sample_capture().map(|dump| (pipeline, dump)));
        let is_shadow_sample = shadow_sample.is_some();
        let sample_capture = shadow_sample.or_else(|| probe::gather_store_capture(p));
        let p = sample_capture.as_ref().map(|(pipeline, _)| *pipeline).or(alternate).unwrap_or(p);
        r.flush_pending_clears();
        r.end_pass();
        r.thread_counts = threads;
        r.pending_twin_uses.clear();
        let heaps = r.heap_handles();
        let mut args = std::mem::take(&mut r.arg_buf);
        let mut arg_fixes = std::mem::take(&mut r.arg_fixes);
        let ok = r.arguments_into(p, 0, true, &mut args, &mut arg_fixes, ArgumentOverrides {
            mesh_group_word: None, shadow_samples: sample_capture.as_ref().map(|(_, dump)| dump.gpu()),
        });
        r.thread_counts = [0; 3];
        if !ok {
            r.arg_buf = args;
            r.arg_fixes = arg_fixes;
            return;
        }
        // mac (`MIX_UAV_STANDIN_FIX`): a stage that stores through a slot
        // holding the stand-in would write into the dummy
        // (`crate::uav_standin`): left out, its consumer reads the last data
        // that landed.
        if r.writes_into_a_dummy(p) {
            r.arg_buf = args;
            r.arg_fixes = arg_fixes;
            return;
        }
        // `XboxBvhBuilder.dll` copy/init kernel `c42a31951201f9a0`: copies 16-byte chunks
        // from `src` (words[16..18]) to `dst` (words[18..20]) and resets the root AABB only
        // when `flag` (words[21]) != 0. When `src == dst && flag == 0` it is a pure self-copy
        // no-op that otherwise burns ~13 ms/frame running the page-table loop.
        if p.stages.len() == 1
            && p.stages[0].0.hash == "c42a31951201f9a0"
            && arg_fixes.is_empty()
            && args.len() >= 88
        {
            let w = |i: usize| u32::from_le_bytes(args[i * 4..i * 4 + 4].try_into().unwrap());
            let src_lo = w(16);
            let src_hi = w(17) & 0xffff;
            let dst_lo = w(18);
            let dst_hi = w(19) & 0xffff;
            let flag = w(21);
            if src_lo == dst_lo && src_hi == dst_hi && flag == 0 {
                r.arg_buf = args;
                r.arg_fixes = arg_fixes;
                return;
            }
        }
        r.apply_pending_twin_uses();
        r.probe_before_dispatch(p);
        if let Some((_, dump)) = &sample_capture {
            r.probe_material_resolve_io(dump, true);
        }
        // mac (`MIX_VISHAIR_CLEAR`): zero the hair's visibility output once a
        // frame, before this frame's first pass writes it. A `umax` onto bytes a
        // previous frame left can never write a lower value, so an output nobody
        // seeded shows what was there instead of what this frame drew.
        let vis_out = r.vis_out.take();
        if let Some(t) = &vis_out {
            crate::vishair::clear_out(&mut r.current.stream, t);
        }
        // mac (`MIX_VISHAIR_FIX`): the hair's visibility pass runs between two
        // compute boundaries, so the 64-bit atomics it makes into its output are
        // complete before anything after it in the command buffer can read them.
        let alone = crate::vishair::alone(
            p.stages.first().map_or("-", |(shader, _)| shader.hash.as_str()),
        );
        if alone {
            r.current.stream.compute_boundary();
        }
        // mac (`MIX_VISHAIR_PROBE`): the threads this dispatch launches
        // against the work the pass's own record and strand bytes say there is
        // (`crate::vishair::note_work`).
        if crate::vishair::wants_work()
            && p.stages
                .first()
                .is_some_and(|(shader, _)| crate::vishair::is_vis(&shader.hash))
        {
            crate::vishair::note_work(Some(groups), p.threads, None, vis_constants(&r.roots[1]));
        }
        // mac (`MIX_TINY_DISPATCH_OPT`): `CS_ZeroOperation`
        // (`crate::tiny_dispatch::ZERO`) is a write-only zero fill of
        // `base * 8 + (group * 64 + lane) * 8` over its group counts, so a
        // second dispatch with the same pipeline, heaps, arguments and groups
        // and nothing recorded between the two leaves the buffer exactly as
        // the first left it.
        let zero_fill = crate::tiny_dispatch::on()
            && p.stages.len() == 1
            && p.stages[0].0.hash == crate::tiny_dispatch::ZERO;
        let at = r.current.stream.words().len();
        if zero_fill {
            let repeated = r.tiny_zero.as_ref().is_some_and(|prev| {
                crate::tiny_dispatch::same_zero_write(prev, p.handle, heaps, groups, &args, at)
            });
            if repeated {
                crate::tiny_dispatch::note_replaced();
                r.arg_buf = args;
                r.arg_fixes = arg_fixes;
                return;
            }
        }
        r.current.stream.dispatch(p.handle, p.threads, heaps, &args, groups);
        // mac (`MIX_METAL_ENCODER_FENCES=deps`): what the heaps this dispatch
        // binds are to its program (`crate::encfence`).
        if crate::encfence::on() && (heaps.0 != 0 || heaps.1 != 0) {
            let reach = p.heap_reach();
            r.current.stream.heap_reach(reach);
        }
        // mac (`MIX_METAL_DEAD_STORES`): what this dispatch's bindings
        // resolve to, for the rule that drops the stores nothing reads
        // (`crate::dead_store`).
        r.push_step(at);
        // mac (`MIX_TINY_DISPATCH_OPT`): where that command ended, for
        // the repeat of it that may follow.
        if zero_fill {
            r.tiny_zero = Some(crate::tiny_dispatch::Remembered {
                pipeline: p.handle,
                heaps,
                groups,
                args: args.clone(),
                end: r.current.stream.words().len(),
            });
        }
        if alone {
            r.current.stream.compute_boundary();
            crate::vishair::note_island();
        }
        // mac (`MIX_VISHAIR_PROBE`): once a window, copy what this dispatch
        // left in the pass's output into a shared buffer and count it when the
        // GPU has run the copy - what no run has been able to say about `u10`.
        if let Some(t) = &vis_out {
            r.snapshot_out(t);
        }
        if alternate.is_some() {
            tracing::info!(frame = crate::frame::current(), ?groups, "metal checkerboard lockstep comparison dispatched");
        }
        if let Some((_, dump)) = sample_capture {
            r.probe_material_resolve_io(&dump, false);
            if is_shadow_sample {
                tracing::info!(frame = crate::frame::current(), ?groups, "metal checkerboard sample trace dispatched");
            }
            r.current.stream.barrier();
            r.current.target_dumps.push(dump);
        }
        r.current.stream.fix_bytes(&arg_fixes);
        r.probe_after_dispatch(p, Some(groups));
        r.arg_buf = args;
        r.arg_fixes = arg_fixes;
        r.ambient(p);
        r.alpha_light(p);
    });
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    super::count_dispatch();
    dispatch_with(this, [x, y, z], 0);
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    super::count_dispatch();
    dispatch_with(this, [x, y, z], flags);
}

const PACKED_PRESKIN_SHADER: &str = "512416d975ace48b";

/// Whether a barrier's resource is a texture and nothing else: a barrier that
/// names textures only orders no buffer, so it cannot be what made an indirect
/// command's argument buffer visible. A handle that is both, or neither, is
/// not texture-only.
fn is_texture_only(res: This) -> bool {
    crate::metal::texture::texture(res).is_some() && crate::resource::buffer_bytes(res).is_none()
}

/// `MIX_DEPTH_TWIN_LAZY=1` (from macbox-gdk `2df13f8`): whether a barrier
/// syncs only the writable twin of a depth texture that is already there,
/// leaving the making of one to the write that first needs it.
///
/// A twin is a pooled writable plane of the texture's own, held for the rest
/// of the run or until it is evicted, and a write-to-read transition of a
/// depth texture named one whether or not a shader ever wrote through it: a
/// depth texture the title only reads held a writable copy of itself of the
/// same size. Off, the barrier makes the twin as before.
fn lazy_depth_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MIX_DEPTH_TWIN_LAZY");
        if on {
            tracing::info!(
                "MIX_DEPTH_TWIN_LAZY: a barrier syncs the writable depth twins that are already \
                 there; a write that needs one makes it"
            );
        }
        on
    })
}

extern "system" fn barrier(this: This, count: u32, barriers: *const super::Barrier) -> u32 {
    let mut syncs: Vec<(Arc<MetalTexture>, bool)> = Vec::new();
    // The slots this barrier names, in the order it names them.
    let mut touched: Vec<This> = Vec::new();
    // Whether what the list names is textures only: such a barrier orders no
    // buffer, so it cannot be the one that made an indirect command's argument
    // buffer visible, and the clamp look-ahead may batch across it
    // (`crate::encode_state::BarrierSides`, macbox-gdk `8dd23d1`).
    let mut sides = crate::encode_state::BarrierSides::new(count, barriers.is_null());
    // What the sides say, so a list of no barriers counts as global here too.
    let mut global_barrier = sides.is_global();
    let mut need_barrier = global_barrier;
    if count > 0 && !barriers.is_null() {
        const BEGIN_ONLY: u32 = 1;
        const UAV: u32 = 0x8;
        // Pure read-only resource states (excluding COMMON=0, write states
        // RENDER_TARGET=0x4, UAV=0x8, DEPTH_WRITE=0x10, STREAM_OUT=0x100,
        // COPY_DEST=0x400, RESOLVE_DEST=0x1000, and raytracing AS).
        const READ_ONLY: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;
        let pure_read = |s: u32| s != 0 && (s & !READ_ONLY) == 0;
        // SAFETY: the title passes `count` barriers.
        let list = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in list {
            if b.flags & BEGIN_ONLY != 0 {
                // mac (`MIX_BARRIER_EVERY_DISPATCH`): the first half of a
                // split barrier is still the guest saying what it will read and
                // write; encode it rather than wait for the second half.
                if !crate::barrier_all::every_dispatch() {
                    continue;
                }
                need_barrier = true;
                if b.first.is_null() {
                    sides.global();
                } else {
                    touched.push(b.first);
                    sides.resource(is_texture_only(b.first));
                }
                continue;
            }
            if b.kind != 0 {
                // Aliasing (1) or UAV (2) barrier.
                need_barrier = true;
                if b.kind == 1 {
                    // mac (`MIX_TEX_EPOCH`): an aliasing barrier is the
                    // console saying this memory changed hands — the resource
                    // it says held it, and the one it says holds it now.
                    crate::metal::texture::changed_hands_of(b.first);
                    crate::metal::texture::changed_hands_of(b.second as This);
                }
                if b.kind == 1 || b.first.is_null() {
                    sides.global();
                    global_barrier = true;
                } else {
                    touched.push(b.first);
                    sides.resource(is_texture_only(b.first));
                }
                continue;
            }
            let before = ((b.second >> 32) as u32) & 0x01ff_ffff;
            let after = (b.last as u32) & 0x01ff_ffff;
            // mac (`MIX_BARRIER_NO_RO_SKIP`): two read-only states order
            // nothing on paper; a resource read while an earlier write to it is
            // still in flight is exactly the flash this localizer exists for.
            if pure_read(before) && pure_read(after) && !crate::barrier_all::no_ro_skip() {
                continue;
            }
            need_barrier = true;
            if b.first.is_null() {
                sides.global();
                global_barrier = true;
                continue;
            }
            touched.push(b.first);
            sides.resource(is_texture_only(b.first));
            let before_uav = before & UAV != 0;
            let after_uav = after & UAV != 0;
            if before_uav != after_uav
                && let Some(t) = crate::metal::texture::texture(b.first)
                && format::has_depth(t.format)
                && (t.twin_newer().is_some() || (!lazy_depth_twins() && t.depth_twin().is_some()))
            {
                let to_depth = before_uav && !after_uav;
                static LOG_TWIN: AtomicU64 = AtomicU64::new(0);
                if LOG_TWIN.fetch_add(1, Ordering::Relaxed) < 12 {
                    tracing::warn!(
                        to_depth,
                        before = format_args!("{before:#x}"),
                        after = format_args!("{after:#x}"),
                        console = t.console_format,
                        fmt = t.format,
                        w = t.width,
                        h = t.height,
                        "metal: depth twin sync"
                    );
                }
                syncs.push((t, to_depth));
                sides.global();
            }
        }
    }
    if !need_barrier && syncs.is_empty() {
        return 0;
    }
    let texture_only = sides.texture_only();
    with_state(this, |r| {
        if global_barrier {
            r.flush_pending_clears();
            r.end_pass();
        } else {
            let hits_target = r.pass.is_some()
                && touched.iter().any(|&res| {
                    let direct = r.colors.iter().flatten().any(|c| c.resource == res)
                        || r.depth.is_some_and(|d| d.resource == res);
                    if direct {
                        return true;
                    }
                    let Some(th) = crate::metal::texture::texture(res).map(|t| t.handle) else {
                        return false;
                    };
                    r.colors
                        .iter()
                        .flatten()
                        .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == th))
                        || r.depth.is_some_and(|d| {
                            crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == th)
                        })
                });
            for &res in &touched {
                r.flush_clears_for(res);
            }
            if hits_target {
                // mac (`MIX_METAL_BARRIER_IN_PASS`): a barrier that names one
                // of the open pass's targets has to store the tiles before
                // something reads them, and a draw into that pass is the only
                // command that can read one inside the encoder writing it. So
                // the encoder stays open — the barrier word below becomes a
                // `memoryBarrierWithScope` on it — and the pass ends at the
                // first draw whose bindings name an attachment
                // (`bind_draw_rects`, `crate::tile_pass`). `pass` is asked
                // again because the flush above ends a pass it had a clear for.
                if crate::tile_pass::barrier_in_pass() && r.pass.is_some() {
                    r.pass_barrier_holds = true;
                    crate::tile_pass::note_held();
                } else {
                    r.end_pass();
                }
            }
        }
        if need_barrier {
            if texture_only {
                r.current.stream.barrier_no_indirect();
            } else {
                r.current.stream.barrier();
            }
            // A barrier that names no buffer blocks the clamp hoist: the pass is
            // closed before the next indirect draw (`prepare_render_indirect`).
            if r.pass.is_some() && !texture_only {
                r.pass_saw_ind_barrier = true;
            }
            if std::mem::take(&mut r.current.preskin_batch) {
                // Keep the guest barrier, including render ordering, and end the
                // compute encoder once the parallel skinning batch reaches it.
                if r.current.preskin_trace_id != 0 {
                    tracing::info!(frame = crate::frame::current(), segment = r.current.preskin_trace_id,
                        word = r.current.stream.words().len(), "metal pre-skin batch boundary");
                }
                r.current.stream.compute_boundary();
            }
        }
        for (t, to_depth) in syncs {
            let side = if to_depth { crate::metal::texture::DEPTH } else { crate::metal::texture::TWIN };
            r.use_depth_twin(&t, side, !to_depth);
        }
    });
    0
}

extern "system" fn barrier_groups(this: This, _count: u32, _groups: *const u8) {
    barrier(this, 0, std::ptr::null());
}

/// The width of each channel of an integer view format, for its clear
/// values; 32 for formats that aren't 8-, 16- or 10:10:10:2-bit integers.
fn integer_channel_bits(view_format: u64) -> [u32; 4] {
    match view_format {
        format::mtl::R8_UINT | format::mtl::RG8_UINT | format::mtl::RGBA8_UINT | format::mtl::R8_SINT
        | format::mtl::RG8_SINT | format::mtl::RGBA8_SINT => [8; 4],
        format::mtl::R16_UINT | format::mtl::RG16_UINT | format::mtl::RGBA16_UINT | format::mtl::R16_SINT
        | format::mtl::RG16_SINT | format::mtl::RGBA16_SINT => [16; 4],
        format::mtl::RGB10A2_UINT => [10, 10, 10, 2],
        _ => [32; 4],
    }
}

/// The words a partial clear writes for `colour` in a view of `view_format`:
/// the float's bits for float and normalized formats (`type_off` 0), and for
/// unsigned (1) and signed (2) integers the closest value in each channel's
/// range (D3D11.3 5.2.3.1, [`crate::int_clear`]).
fn clear_words(view_format: u64, type_off: u64, colour: [f32; 4]) -> [u32; 4] {
    let bits = integer_channel_bits(view_format);
    match type_off {
        1 => std::array::from_fn(|i| crate::int_clear::unsigned(colour[i], bits[i])),
        2 => std::array::from_fn(|i| crate::int_clear::signed(colour[i], bits[i]) as u32),
        _ => colour.map(f32::to_bits),
    }
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::rtv_record(handle) else { return };
    // SAFETY: four floats.
    let colour = if color.is_null() { [0.0; 4] } else { unsafe { *color } };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, false) {
            t.written.store(crate::frame::current(), Ordering::Relaxed);
            crate::metal::texture::note_target(&t);
            r.note_texback(record.resource);
            let full_clear = rects.is_empty()
                || (rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32);
            let first = a.slice;
            let type_off = match view_format {
                format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
                | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
                | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => 1,
                format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
                | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
                | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => 2,
                _ => 0,
            };
            // An integer clear a load action's colour cannot carry exactly
            // (R32_UINT cleared to +inf, which D3D saturates to all
            // ones) is written as integers instead.
            let inexact = type_off != 0 && colour.iter().any(|c| c.is_nan() || c.abs() >= 16_777_216.0);
            if (!full_clear || inexact) && format::shader_writable(view_format) && t.usage & 2 != 0 {
                let rects: &[super::Rect] = if full_clear {
                    &[super::Rect { left: 0, top: 0, right: size.0 as i32, bottom: size.1 as i32 }]
                } else {
                    rects
                };
                r.end_pass();
                r.flush_clears_for_handle(t.handle);
                let kind = if slice_count > 1 && t.kind != crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::TWO_ARRAY
                } else if t.kind == crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::THREE
                } else {
                    crate::metal::texture::kind::TWO
                };
                let (v_slice, v_slices) = if kind == crate::metal::texture::kind::THREE { (0, 1) } else { (u32::from(first), slice_count) };
                if let Some(v) = t.view((view_format, kind, u32::from(a.level), 1, v_slice, v_slices, 0)) {
                    let base = match kind {
                        crate::metal::texture::kind::TWO_ARRAY => 4,
                        crate::metal::texture::kind::THREE => 7,
                        _ => 1,
                    };
                    let vals = clear_words(view_format, type_off, colour);
                    let z_param = if kind == crate::metal::texture::kind::THREE {
                        u64::from(slice_count) | (u64::from(first) << 32)
                    } else {
                        u64::from(slice_count)
                    };
                    for rc in rects {
                        let x0 = rc.left.max(0) as u32;
                        let y0 = rc.top.max(0) as u32;
                        let x1 = (rc.right.max(0) as u32).min(size.0);
                        let y1 = (rc.bottom.max(0) as u32).min(size.1);
                        if x1 > x0 && y1 > y0 {
                            r.current.stream.clear_uav(
                                base + type_off,
                                v.handle,
                                u64::from(x0) | (u64::from(y0) << 32),
                                u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                                z_param,
                                vals,
                            );
                        }
                    }
                    r.current.keep.push(t);
                    return;
                }
            }
            if r.open_pass_uses_handle(t.handle) {
                r.end_pass();
            }
            // Drop identical superseded clears; flush any different overlapping clears
            // on the same texture handle so newer slice clears cannot be inverted.
            let exact = |c: &PendingClear| {
                !c.depth
                    && c.a.texture == a.texture
                    && c.a.level == a.level
                    && c.a.slice == a.slice
                    && c.slice_count == slice_count
            };
            r.pending_clears.retain(|c| !exact(c));
            if r.pending_clears.iter().any(|c| c.tex.handle == t.handle) {
                r.flush_clears_for_handle(t.handle);
            }
            // Defer full-target clear so the next render pass can merge it into MTLLoadActionClear.
            r.pending_clears.push(PendingClear {
                resource: record.resource,
                a,
                tex: t,
                size,
                slice_count,
                view_format,
                depth: false,
                flags: 0,
                color: colour,
                dval: 1.0,
                sval: 0,
            });
        }
    });
}

extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::dsv_record(handle) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, true) {
            t.written.store(crate::frame::current(), Ordering::Relaxed);
            crate::metal::texture::note_target(&t);
            r.note_texback(record.resource);
            if !rects.is_empty()
                && !(rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32)
            {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(count = rects.len(), ?size, "metal: partial-rect clear_dsv cleared whole target"));
            }
            if r.open_pass_uses_handle(t.handle) {
                r.end_pass();
            }
            r.use_depth_twin(&t, crate::metal::texture::DEPTH, true);
            // Merge with an existing pending clear on the exact same DSV subresource
            // (e.g. separate depth clear followed by stencil clear).
            if let Some(prev) = r.pending_clears.iter_mut().find(|c| {
                c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count
            }) {
                prev.flags |= flags;
                if flags & 1 != 0 {
                    prev.dval = depth;
                }
                if flags & 2 != 0 {
                    prev.sval = stencil;
                }
            } else {
                if r.pending_clears.iter().any(|c| c.tex.handle == t.handle) {
                    r.flush_clears_for_handle(t.handle);
                }
                r.pending_clears.push(PendingClear {
                    resource: record.resource,
                    a,
                    tex: t,
                    size,
                    slice_count,
                    view_format,
                    depth: true,
                    flags,
                    color: [0.0; 4],
                    dval: depth,
                    sval: stencil,
                });
            }
        }
    });
}

extern "system" fn copy_buffer_region(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
    let (Some((to, _)), Some((from, _))) = (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) else {
        return;
    };
    copy_memory(this, to as u64 + dst_offset, from as u64 + src_offset, len, 0);
}

extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    if len == 0 {
        return;
    }
    with(this, |r| {
        let (to, from) = (crate::metal::memory::translate(dst, len), crate::metal::memory::translate(src, len));
        let (Some(to), Some(from)) = (to, from) else {
            return;
        };
        let bytes = len.min(to.left as u64).min(from.left as u64);
        if bytes == 0 {
            return;
        }
        r.end_pass();
        // Metal blit encoders execute copies strictly in order and automatically
        // synchronize via the bridge fence when switching to/from compute or render
        // encoders, so consecutive buffer copies coalesce into one blit encoder.
        r.current.stream.copy((from.handle, from.offset), (to.handle, to.offset), bytes);
        r.current.stream.fix_place(0, 1, src, bytes);
        r.current.stream.fix_place(2, 3, dst, bytes);
        r.current.gpu_writes.push((dst as usize, bytes as usize));
        // mac (`MIX_VISHAIR_PROBE`): a buffer copy writes title memory, not
        // a texture: counted when a live render target's span covers it.
        crate::vishair::note_write(crate::vishair::Write::Copy, dst as usize, bytes as usize);
        r.probe_watched_ray_buffer_copy(dst, src, bytes);
    });
}

impl Recording {
    /// `ExecuteIndirect` of a signature of one argument (a draw, an indexed
    /// draw, a dispatch or a mesh dispatch, as the D3D12 path runs them),
    /// its records in title memory, clamped on the GPU before they run
    /// (`metal-bridge.sh`, as `crate::indirect` clamps them). False if it
    /// cannot run (counted as an indirect call dropped): other signatures,
    /// records or a count outside the wraps, geometry pipelines.
    fn indirect(&mut self, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) -> bool {
        use crate::metal::stream::Indirect;
        static WHY_LOG: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let topo = self.topology;
        let why = |idx: usize, msg: &str| -> bool {
            if WHY_LOG[idx].fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::warn!(idx, msg, max, offset, count_null = count.is_null(), topology = topo, "metal: indirect dropped");
            }
            false
        };
        let Some((stride, [[kind, ..]])) = crate::signature::layout(signature) else {
            return why(0, "multi-arg or missing signature");
        };
        // D3D12's kinds: draw 0, indexed 1, dispatch 2 (105, the console's
        // single dispatch), mesh 10.
        let kind = match *kind {
            0 => 0,
            1 => 1,
            2 | 105 => 2,
            10 => 3,
            _ => return why(1, "unknown kind"),
        };
        if max == 0 {
            return true;
        }
        let len = u64::from(stride) * u64::from(max - 1) + [16, 20, 12, 12][kind];
        let address = |resource: This, offset: u64| crate::resource::buffer_bytes(resource).map(|(base, _)| base as u64 + offset);
        let records_va = address(records, offset).unwrap_or(0);
        let Some(at) = (records_va != 0)
            .then(|| self.translate_cached(records_va, len).filter(|p| p.left as u64 >= len).map(|p| (p.handle, p.offset)))
            .flatten()
        else {
            return why(2, "records outside wrap");
        };
        let count_va = (!count.is_null()).then(|| address(count, count_offset)).flatten();
        let counted = match count.is_null() {
            true => None,
            false => match count_va
                .and_then(|va| self.translate_cached(va, 4).filter(|p| p.left >= 4).map(|p| (p.handle, p.offset)))
            {
                Some(c) => Some(c),
                None => return why(3, "count outside wrap"),
            },
        };
        // Resolved again at submission: the records (operands 1 and 2) and
        // the count (5 and 6).
        let fix_indirect = |s: &mut crate::metal::Stream| {
            s.fix_place(1, 2, records_va, len);
            if let Some(va) = count_va {
                s.fix_place(5, 6, va, 4);
            }
        };
        let widest = crate::indirect::widest();
        if kind == 2 && held_back(self.pipeline as This) {
            return true;
        }
        if kind == 2 {
            let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| p.compute) else {
                return true;
            };
            let trace_capture = if max == 1 {
                probe::gather_store_capture(p).or_else(|| p.pppc_trace_pipeline()
                    .and_then(|pipeline| probe::pppc_trace_capture().map(|dump| (pipeline, dump))))
            } else {
                None
            };
            let p = trace_capture.as_ref().map_or(p, |(pipeline, _)| *pipeline);
            self.flush_pending_clears();
            self.end_pass();
            // Group counts come from the records: user data reads 0, every lane.
            self.thread_counts = [0; 3];
            self.pending_twin_uses.clear();
            let heaps = self.heap_handles();
            let mut arguments = std::mem::take(&mut self.arg_buf);
            let mut arg_fixes = std::mem::take(&mut self.arg_fixes);
            if !self.arguments_into(p, 0, true, &mut arguments, &mut arg_fixes, ArgumentOverrides {
                mesh_group_word: None, shadow_samples: trace_capture.as_ref().map(|(_, dump)| dump.gpu()),
            }) {
                self.arg_buf = arguments;
                self.arg_fixes = arg_fixes;
                return true;
            }
            self.apply_pending_twin_uses();
            // mac (`MIX_UAV_STANDIN_FIX`): as the direct dispatch above.
            if self.writes_into_a_dummy(p) {
                self.arg_buf = arguments;
                self.arg_fixes = arg_fixes;
                return true;
            }
            self.probe_before_dispatch(p);
            self.probe_ray_dispatch_indirect(p, records_va, at, stride, max, count_va.zip(counted));
            if let Some((_, dump)) = &trace_capture {
                self.probe_material_resolve_io(dump, true);
            }
            let what = Indirect::Dispatch { pipeline: p.handle, threads: p.threads, heaps, arguments: &arguments };
            // mac (`MIX_VISHAIR_CLEAR`, `MIX_VISHAIR_PROBE`): as the
            // direct dispatch above.
            let vis_out = self.vis_out.take();
            if let Some(t) = &vis_out {
                crate::vishair::clear_out(&mut self.current.stream, t);
            }
            // mac (`MIX_VISHAIR_FIX`): as the direct dispatch above, for the
            // hair's visibility pass issued from a record table.
            let alone = crate::vishair::alone(
                p.stages.first().map_or("-", |(shader, _)| shader.hash.as_str()),
            );
            if alone {
                self.current.stream.compute_boundary();
            }
            // mac (`MIX_VISHAIR_PROBE`): as the direct dispatch above. The
            // record's counts are read here, at encode time, only to say what
            // they held: the dispatch itself takes them on the GPU
            // (`Stream::indirect`), so a record the pass upstream has not
            // written yet is not what is launched.
            if crate::vishair::wants_work()
                && p.stages
                    .first()
                    .is_some_and(|(shader, _)| crate::vishair::is_vis(&shader.hash))
            {
                let mut record = [0u8; 12];
                let args = crate::host::read_into(records_va as *const u8, &mut record).then(|| {
                    std::array::from_fn(|i| {
                        u32::from_le_bytes([record[4 * i], record[4 * i + 1], record[4 * i + 2], record[4 * i + 3]])
                    })
                });
                crate::vishair::note_work(None, p.threads, args, vis_constants(&self.roots[1]));
            }
            let word = self.current.stream.words().len();
            self.current.stream.indirect(what, at, stride, max, counted, widest);
            // mac (`MIX_METAL_DEAD_STORES`): the records this dispatched,
            // as the direct path above (`crate::dead_store`).
            self.push_step(word);
            if alone {
                self.current.stream.compute_boundary();
                crate::vishair::note_island();
            }
            // mac (`MIX_VISHAIR_PROBE`): as the direct dispatch above.
            if let Some(t) = &vis_out {
                self.snapshot_out(t);
            }
            fix_indirect(&mut self.current.stream);
            self.current.stream.fix_bytes(&arg_fixes);
            self.probe_sun_indirect(p, records_va, at, stride, max, count_va.zip(counted));
            self.probe_after_dispatch(p, None);
            if let Some((_, dump)) = trace_capture {
                self.probe_material_resolve_io(&dump, false);
                if p.pppc_trace_pipeline().is_some() {
                    tracing::info!(frame = crate::frame::current(), mode = ?crate::pipeline::metal::pppc_trace(), "metal PPPC trace dispatched");
                }
                self.current.stream.barrier();
                self.current.target_dumps.push(dump);
            }
            self.arg_buf = arguments;
            self.arg_fixes = arg_fixes;
            self.ambient(p);
            self.alpha_light(p);
            return true;
        }
        self.prepare_render_indirect();
        // Indirect RECTANGLE_LIST draws (indexed or non-indexed) with a vertex input layout:
        // expand 3-corner rects into 6-vertex triangles on the GPU before the pass.
        if (kind == 0 || kind == 1)
            && max == 1
            && self.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(self.pipeline as This)
                .is_some_and(|p| !p.compute && p.geometry.is_none() && !p.rect_inputs.is_empty())
        {
            let rect_index = if kind == 1 {
                let Some((address, size, format)) = self.index else {
                    return why(6, "no index buffer");
                };
                let Some(place) = self.translate_slot(address, u64::from(size)) else {
                    return why(5, "index outside wrap");
                };
                let wide = format == 42;
                let avail = u64::from(size).min(place.left as u64);
                let idx_rects = ((avail / if wide { 4 } else { 2 }) / 3).min(u64::from(u32::MAX)) as u32;
                if idx_rects == 0 {
                    return true;
                }
                Some((place.handle, place.offset, wide, idx_rects, address, u64::from(size)))
            } else {
                None
            };
            let Some(p) = self.bind_draw() else { return true };
            hair_indirect(p);
            let mut expands = Vec::new();
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<u64> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .filter_map(|&(_, off, fmt)| {
                        let (n, code) = crate::primitive::rect_element_spec(fmt)?;
                        Some(u64::from(off) | (u64::from(code) << 32) | (u64::from(n) << 40))
                    })
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let Some(place) = self.translate_slot(v.address, u64::from(v.size)) else {
                    return why(4, "rect vertex outside wrap");
                };
                let avail = u64::from(v.size).min(place.left as u64);
                let src_verts = (avail / u64::from(v.stride)).min(u64::from(u32::MAX)) as u32;
                let max_rects = match rect_index {
                    Some((_, _, _, idx_rects, _, _)) => idx_rects,
                    None => src_verts / 3,
                };
                if src_verts == 0 || max_rects == 0 {
                    continue;
                }
                expands.push((slot, place.handle, place.offset, v.stride, src_verts, max_rects, v.address, u64::from(v.size), elems));
            }
            if !expands.is_empty() {
                for (slot, handle, offset, stride_v, src_verts, max_rects, va, vsize, elems) in expands {
                    self.current.stream.expand_rects_indirect(
                        slot,
                        handle,
                        offset,
                        stride_v,
                        src_verts,
                        max_rects,
                        rect_index.map(|(h, o, w, ..)| (h, o, w)),
                        &elems,
                    );
                    self.current.stream.fix_place(1, 2, va, vsize);
                    if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                        self.current.stream.fix_place(6, 7, idx_va, idx_len);
                    }
                    // The pass replaces vertex buffer `slot` with `rect_scratch`,
                    // so subsequent draws in this pass must rebind their real VB.
                    self.pass_vb_valid &= !(1 << slot);
                }
                let what = match rect_index {
                    Some((ih, io, wide, ..)) => Indirect::Indexed { primitive: 3, wide, index: (ih, io) },
                    None => Indirect::Draw { primitive: 3 },
                };
                self.current.stream.indirect(what, at, stride, max, counted, widest);
                fix_indirect(&mut self.current.stream);
                if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                    self.current.stream.fix_place(10, 11, idx_va, idx_len);
                }
                self.probe_character_indirect(records_va, at, stride, max, count_va.zip(counted), false);
                return true;
            }
        }
        let geometry = match kind {
            3 => None,
            _ => match self.geometry_draw() {
                Ok(g) => g,
                Err(()) => return why(4, "geometry draw indirect"),
            },
        };
        let primitive = primitive(self.topology);
        let index = match kind {
            1 => match self.index {
                // R32_UINT (42), else R16_UINT.
                Some((address, size, format)) => match self.translate_slot(address, u64::from(size)) {
                    Some(p) => Some((p.handle, p.offset, p.gpu, format == 42, address, u64::from(size))),
                    None => return why(5, "index outside wrap"),
                },
                None => return why(6, "no index buffer"),
            },
            _ => None,
        };
        let direct_groups = if kind == 3 && stride == 12 && max == 1 && counted.is_none() {
            self.clothing_probe_direct_groups()
        } else {
            None
        };
        let Some(p) = self.bind_draw_rects(None, direct_groups.map(|(_, word)| word)) else { return true };
        hair_indirect(p);
        if let Some((groups, _)) = direct_groups {
            self.current.stream.draw_mesh([groups, 1, 1], p.threads);
            tracing::info!(frame = crate::frame::current(), groups,
                "metal drew all packed clothing groups for the requested comparison");
            self.probe_packed_depth_draw(p, probe::DepthMeshDispatch::Indirect {
                address: records_va, records: at, stride, max, count: None,
            });
            self.probe_character_indirect(records_va, at, stride, max, None, false);
            return true;
        }
        let what = match (kind, geometry, primitive, index) {
            (0, Some(sizes), _, _) => Indirect::Geometry { sizes, indices: None },
            (1, Some(sizes), _, Some((_, _, gpu, wide, _, _))) => {
                Indirect::Geometry { sizes, indices: Some(crate::metal::stream::GeometryIndices { wide, address: gpu }) }
            }
            (0, None, Some(primitive), _) => Indirect::Draw { primitive },
            (1, None, Some(primitive), Some((handle, offset, _, wide, _, _))) => {
                Indirect::Indexed { primitive, wide, index: (handle, offset) }
            }
            (3, _, _, _) if p.mesh => Indirect::Mesh { threads: p.threads },
            _ => return why(7, "topology or non-mesh mismatch"),
        };
        self.current.stream.indirect(what, at, stride, max, counted, widest);
        fix_indirect(&mut self.current.stream);
        // An indexed one's index buffer: operands 10 and 11 (plain) or operand 12 (geometry GPU address).
        if let Some((_, _, _, _, va, len)) = index {
            if geometry.is_some() {
                self.current.stream.fix_gpu(12, va, len, true);
            } else {
                self.current.stream.fix_place(10, 11, va, len);
            }
        }
        let count = count_va.zip(counted);
        if kind == 3 {
            self.probe_packed_depth_draw(p, probe::DepthMeshDispatch::Indirect {
                address: records_va, records: at, stride, max, count,
            });
        }
        self.probe_character_indirect(records_va, at, stride, max, count, kind == 3);
        true
    }
}

extern "system" fn execute_indirect(this: This, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) {
    super::count_draw();
    with(this, |r| {
        let _ = r.indirect(signature, max, records, offset, count, count_offset);
    });
}

// Resolves and unordered clears: dropped for now, counted.

/// A copy location's Metal texture, with the level and slice of
/// subresource `index` and the title's format; none for a stencil plane.
fn texture_at(t: Arc<MetalTexture>, resource: This, index: u32) -> Option<(Arc<MetalTexture>, u32, u32, u32)> {
    let (_, desc) = crate::resource::texture_memory(resource)?;
    if t.first_mip() != 0 {
        // `MIX_METAL_TEXTURE_VIEWED_MIPS=1` (nothing without it): the
        // copy could not be made whole for this, and the level may be one it
        // does not hold (counted and said, `tex_viewed_gpu`).
        let level = index % crate::resource::mip_count(&desc).max(1);
        if level < t.first_mip() || !crate::metal::texture::scaled_mip_copies() {
            crate::metal::texture::viewedmips::gpu_lacks(&t, level);
        }
    }
    if crate::metal::texture::scaled_mip_copies() {
        let layers = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
        let mapped = copy_subresource(index, crate::resource::mip_count(&desc), t.first_mip(), t.mips, layers);
        if let Some((level, slice)) = mapped {
            return Some((t, level, slice, desc.format));
        }
        static MISSES: AtomicU64 = AtomicU64::new(0);
        if MISSES.fetch_add(1, Ordering::Relaxed) < 32 {
            tracing::warn!(index, memory = t.memory, width = t.width, height = t.height,
                format = t.console_format, title_mips = crate::resource::mip_count(&desc),
                first_mip = t.first_mip(), held_mips = t.mips, layers,
                "metal copy: requested subresource is not in the cached mip chain");
        }
        return None;
    }
    let (mips, layers) = (t.mips.max(1), if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) });
    let (level, slice, plane) = (index % mips, index / mips % layers, index / mips / layers);
    (plane == 0).then_some((t, level, slice, desc.format))
}

/// Decode the console's subresource index before mapping into cached mips.
/// Dropping top mips must not change the array-slice stride of that index.
fn copy_subresource(index: u32, title_mips: u32, first: u32, held: u32, layers: u32) -> Option<(u32, u32)> {
    let mips = title_mips.max(1);
    let layers = layers.max(1);
    let (level, slice, plane) = (index % mips, index / mips % layers, index / mips / layers);
    let local = level.checked_sub(first)?;
    (plane == 0 && local < held).then_some((local, slice))
}

/// A level's size in texels (and depth, for a 3D texture).
fn level_size(t: &MetalTexture, level: u32) -> [u32; 3] {
    let depth = if t.kind == 7 { (t.depth_or_layers >> level).max(1) } else { 1 };
    [(t.width >> level).max(1), (t.height >> level).max(1), depth]
}

/// A copy's region: the box's origin and size, else `whole` from 0; cut to
/// what `source` and the destination's `room` from `at` hold.
fn region(source_box: Option<[u32; 6]>, whole: [u32; 3], source: [u32; 3], at: [u32; 3], room: [u32; 3]) -> ([u32; 3], [u32; 3]) {
    let (origin, size) = match source_box {
        Some(b) => ([b[0], b[1], b[2]], [b[3].saturating_sub(b[0]), b[4].saturating_sub(b[1]), b[5].saturating_sub(b[2])]),
        None => ([0; 3], whole),
    };
    let size = std::array::from_fn(|k| size[k].min(source[k].saturating_sub(origin[k])).min(room[k].saturating_sub(at[k])));
    (origin, size)
}

/// Where a footprint's texel `at` is in its buffer, and the bytes a `size`
/// texel region from it spans: (byte offset, bytes, row pitch, image pitch).
fn footprint_span(f: &crate::resource::PlacedFootprint, at: [u32; 3], size: [u32; 3]) -> Option<(u64, u64, u64, u64)> {
    let (element, block) = crate::resource::element(f.format)?;
    let blocks = |t: u32| u64::from(t).div_ceil(block);
    let pitch = u64::from(f.row_pitch);
    let image = pitch * blocks(f.height);
    let offset = f.offset + u64::from(at[2]) * image + u64::from(at[1]) / block * pitch + u64::from(at[0]) / block * element;
    let bytes = u64::from(size[2]).saturating_sub(1) * image + blocks(size[1]).saturating_sub(1) * pitch + blocks(size[0]) * element;
    Some((offset, bytes, pitch, image))
}

impl Recording {
    fn complete_bake_destination(
        dst: &super::CopyLocation,
        at: [u32; 3],
        source: [u32; 3],
        source_box: Option<[u32; 6]>,
        source_format: u32,
    ) -> Option<(Arc<MetalTexture>, u32)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("MIX_METAL_FULL_BAKE_COPIES"))
            || dst.footprint.offset as u32 != 0
        {
            return None;
        }
        let (bytes, 1) = crate::resource::element(source_format)? else { return None };
        let (_, desc) = crate::resource::texture_memory(dst.resource)?;
        let room = [
            (desc.width as u32).saturating_sub(at[0]).div_ceil(4),
            desc.height.saturating_sub(at[1]).div_ceil(4),
            1u32.saturating_sub(at[2]),
        ];
        let (_, size) = region(source_box, source, source, [0; 3], room);
        if crate::resource::element(desc.format) != Some((bytes, 4))
            || size.contains(&0) || desc.depth_or_array_size != 1
        {
            return None;
        }
        let current = crate::metal::texture::texture(dst.resource)?;
        if current.kind != crate::metal::texture::kind::TWO {
            return None;
        }
        let full = crate::metal::texture::promote_bake_copy(&current, &desc)?;
        // `MIX_METAL_TEXTURE_VIEWED_MIPS=1`: its key is made whole from
        // now on (nothing else: it is whole).
        let _ = crate::metal::texture::viewedmips::whole_for_gpu(&full);
        Some((full, desc.format))
    }

    /// The Metal texture a GPU copy reads or writes for `resource`. With
    /// `MIX_METAL_TEXTURE_VIEWED_MIPS=1` (as before without it) one that
    /// holds fewer mips than the title's is made whole first: a copy names
    /// title levels, and what it writes cannot be had again from title
    /// memory when a view later asks for more (`viewedmips::whole_for_gpu`).
    /// The whole copy has the old one's content before the copy recorded
    /// after this: title memory uploaded, or what the GPU wrote into the old
    /// one copied level by level.
    fn copy_texture(&mut self, resource: This) -> Option<Arc<MetalTexture>> {
        let t = crate::metal::texture::texture(resource)?;
        let Some((whole, carry)) = crate::metal::texture::viewedmips::whole_for_gpu(&t) else {
            return Some(t);
        };
        if Arc::ptr_eq(&whole, &t) {
            return Some(t);
        }
        self.end_pass();
        if carry {
            let layers = if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) };
            let s = &mut self.current.stream;
            s.barrier();
            for level in 0..t.mips {
                let to_level = level + t.first_mip();
                if to_level >= whole.mips {
                    break;
                }
                let size = level_size(&t, level);
                for slice in 0..layers {
                    s.copy_texture_region((t.handle, level, slice), [0; 3], size, (whole.handle, to_level, slice), [0; 3], false);
                }
            }
            s.barrier();
            whole.gpu_wrote();
            self.current.keep.extend([t, whole.clone()]);
        } else {
            self.fresh(&whole);
        }
        Some(whole)
    }

    /// `MIX_METAL_TEXTURE_GPU_TRACE`: a texture-to-texture copy's ends.
    fn trace_copy(from: &MetalTexture, level: u32, to: &MetalTexture, to_level: u32, to_slice: u32, how: &str) {
        use crate::metal::texture::gputrace;
        if !gputrace::on() {
            return;
        }
        gputrace::mark(to, "gpu-copy-dst", format_args!("level={to_level} slice={to_slice} {how}, from level={level} of {}", gputrace::state(from)));
        gputrace::mark(from, "gpu-copy-src", format_args!("level={level} {how}, into level={to_level} of {}", gputrace::state(to)));
    }

    /// Brings copy source `t` up to date with what the title wrote into its
    /// memory, as before a draw reads it (bypassing the once-per-frame check
    /// so reused staging textures updated mid-frame are never copied stale).
    fn fresh(&mut self, t: &MetalTexture) {
        if let Some(staging) = t.refresh_now(crate::frame::current(), &mut self.current.stream) {
            self.current.staging.push(staging);
        }
    }

    /// `CopyTextureRegion` on the GPU: texture to texture, buffer rows to a
    /// texture (title memory, read as the GPU runs the copy) and a texture
    /// to buffer rows (written into title memory, which the title reads
    /// after its fence). False if it cannot be (counted): depth and stencil
    /// textures, formats of different texel sizes, regions past a wrap.
    fn copy_region(&mut self, dst: &super::CopyLocation, at: [u32; 3], src: &super::CopyLocation, source_box: Option<[u32; 6]>) -> bool {
        self.copy_region_inner(dst, at, src, source_box, true)
    }

    fn copy_region_inner(
        &mut self,
        dst: &super::CopyLocation,
        at: [u32; 3],
        src: &super::CopyLocation,
        source_box: Option<[u32; 6]>,
        bracket: bool,
    ) -> bool {
        self.flush_clears_for(src.resource);
        self.flush_clears_for(dst.resource);
        const FOOTPRINT: u32 = 1;
        let plain = |t: &MetalTexture| !format::has_depth(t.format) && !format::has_stencil(t.format);
        match (src.kind == FOOTPRINT, dst.kind == FOOTPRINT) {
            (false, false) => {
                let from = self.copy_texture(src.resource).and_then(|t| texture_at(t, src.resource, src.footprint.offset as u32));
                let Some((from, level, slice, from_format)) = from else {
                    return false;
                };
                let promoted = Self::complete_bake_destination(dst, at, level_size(&from, level), source_box, from_format);
                let refresh_promoted = promoted.is_some();
                let dest = match promoted {
                    Some((t, dxgi)) => Some((t, 0, 0, dxgi)),
                    None => self.copy_texture(dst.resource).and_then(|t| texture_at(t, dst.resource, dst.footprint.offset as u32)),
                };
                let Some((to, to_level, to_slice, to_format)) = dest else {
                    return false;
                };
                use format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8};
                let cross_depth = matches!((from.format, to.format),
                    (DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8) | (DEPTH32_FLOAT_STENCIL8, DEPTH32_FLOAT));
                #[cfg(feature = "diagnostics")]
                if tracing::enabled!(target: "mix_gpu::depth_copies", tracing::Level::DEBUG) {
                    static CROSS_DEPTH: AtomicU64 = AtomicU64::new(0);
                    static OTHER: AtomicU64 = AtomicU64::new(0);
                    let count = if cross_depth { &CROSS_DEPTH } else { &OTHER }.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_power_of_two() {
                        tracing::debug!(target: "mix_gpu::depth_copies", count, cross_depth,
                            frame = crate::frame::current(), from_format, to_format, from_mtl = from.format,
                            to_mtl = to.format, "texture copy with resolved endpoints");
                    }
                }
                if from.expanded_packed_color() != to.expanded_packed_color() && from.format != to.format {
                    return Self::unsupported_packed_color_copy();
                }
                let from_elem = crate::resource::element(from_format);
                let to_elem = crate::resource::element(to_format);
                // Block-size-matched uncompressed <-> BC copy (e.g. RGBA32_UINT -> BC3):
                // Metal forbids direct texture-to-texture copy between uncompressed and
                // block-compressed formats, so bounce through a pooled GPU buffer.
                if let (Some((fe, fb)), Some((te, tb))) = (from_elem, to_elem)
                    && fe == te
                    && ((fb == 1 && tb == 4) || (fb == 4 && tb == 1))
                    && plain(&from)
                    && plain(&to)
                {
                    let whole = level_size(&from, level);
                    let to_lvl = level_size(&to, to_level);
                    let (origin, src_size, dst_size, bw, bh) = if fb == 1 && tb == 4 {
                        let to_blocks = [
                            to_lvl[0].saturating_sub(at[0]).div_ceil(4),
                            to_lvl[1].saturating_sub(at[1]).div_ceil(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], to_blocks);
                        let dsz = [
                            (sz[0].saturating_mul(4)).min(to_lvl[0].saturating_sub(at[0])),
                            (sz[1].saturating_mul(4)).min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, sz[0], sz[1])
                    } else {
                        let room_texels = [
                            to_lvl[0].saturating_sub(at[0]).saturating_mul(4),
                            to_lvl[1].saturating_sub(at[1]).saturating_mul(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], room_texels);
                        let (bw, bh) = (sz[0].div_ceil(4), sz[1].div_ceil(4));
                        let dsz = [
                            bw.min(to_lvl[0].saturating_sub(at[0])),
                            bh.min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, bw, bh)
                    };
                    if src_size.contains(&0) || dst_size.contains(&0) {
                        return true;
                    }
                    let row = u64::from(bw) * fe;
                    let image = row * u64::from(bh);
                    let bytes = (image * u64::from(src_size[2])) as usize;
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(bytes.next_multiple_of(1 << 16))) else {
                        return false;
                    };
                    Self::trace_copy(&from, level, &to, to_level, to_slice, "through a buffer (uncompressed and block-compressed)");
                    self.end_pass();
                    self.fresh(&from);
                    if refresh_promoted {
                        self.fresh(&to);
                    }
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, src_size, buf.handle, 0, row, image);
                    s.barrier();
                    s.upload(buf.handle, 0, row, image, to.handle, to_level, to_slice, at, dst_size);
                    s.barrier();
                    // One subresource: the others are still title memory's
                    // (`MIX_CARD_MIPS_TRACK`, `crate::card_mips`).
                    to.gpu_wrote_sub(to_level, to_slice);
                    if fb == 1 && tb == 4 {
                        Self::probe_block_upload(&from, &to, to_level, to_slice, dst_size);
                    }
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(buf.handle));
                    return true;
                }
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, level_size(&to, to_level));
                if size.contains(&0) {
                    return true;
                }
                // Formats that differ but hold texels of one size: through a
                // view of the source in the destination's format.
                static DEPTH_COPIES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let depth_plane = cross_depth && from.samples == 1 && to.samples == 1
                    && *DEPTH_COPIES.get_or_init(|| crate::switch::on("MIX_METAL_DEPTH_PLANE_COPIES"));
                let source = if from.format == to.format || depth_plane {
                    from.handle
                } else {
                    let same = from_elem.is_some() && from_elem == to_elem;
                    let slices = if from.kind == 7 { 1 } else { from.depth_or_layers };
                    if !plain(&from) || !plain(&to) {
                        return false;
                    }
                    let first = if crate::metal::texture::scaled_mip_copies() { from.first_mip() } else { 0 };
                    match same.then(|| from.view((to.format, from.kind, first, from.mips, 0, slices, 0))).flatten() {
                        Some(v) => v.handle,
                        None => {
                            static LOG_C1: AtomicU64 = AtomicU64::new(0);
                            if LOG_C1.fetch_add(1, Ordering::Relaxed) < 5 {
                                tracing::warn!(from_format, to_format, from_mtl = from.format, to_mtl = to.format, from_w = from.width, from_h = from.height, to_w = to.width, to_h = to.height, same, "metal: copy refused (formats)");
                            }
                            return false;
                        }
                    }
                };
                Self::trace_copy(&from, level, &to, to_level, to_slice, "texture to texture");
                self.end_pass();
                self.fresh(&from);
                self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                let s = &mut self.current.stream;
                if bracket {
                    s.barrier();
                }
                s.copy_texture_region((source, level, slice), origin, size, (to.handle, to_level, to_slice), at, depth_plane);
                #[cfg(feature = "diagnostics")]
                if depth_plane && tracing::enabled!(target: "mix_gpu::depth_copies", tracing::Level::DEBUG) {
                    static RECORDED: AtomicU64 = AtomicU64::new(0);
                    let count = RECORDED.fetch_add(1, Ordering::Relaxed) + 1;
                    if count.is_power_of_two() {
                        tracing::debug!(target: "mix_gpu::depth_copies", count, ?size,
                            frame = crate::frame::current(), "recorded Metal depth-plane copy");
                    }
                }
                if bracket {
                    s.barrier();
                }
                to.gpu_wrote_sub(to_level, to_slice);
                self.current.keep.extend([from, to]);
                self.note_texback(dst.resource);
                true
            }
            (true, false) => {
                let to = self.copy_texture(dst.resource).and_then(|t| texture_at(t, dst.resource, dst.footprint.offset as u32));
                let Some((to, level, slice, _)) = to else { return false };
                if to.expanded_packed_color() {
                    return Self::unsupported_packed_color_copy();
                }
                let f = &src.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(src.resource) else { return false };
                let extent = [f.width, f.height, f.depth];
                let (origin, size) = region(source_box, extent, extent, at, level_size(&to, level));
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, origin, size) else { return false };
                if !plain(&to) {
                    return false;
                }
                if crate::metal::texture::gputrace::on() {
                    crate::metal::texture::gputrace::mark(&to, "gpu-copy-dst",
                        format_args!("level={level} slice={slice} at={at:?} size={size:?} from a buffer"));
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(place.handle, place.offset, pitch, image, to.handle, level, slice, at, size);
                    s.fix_place(0, 1, base as u64 + offset, bytes);
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(buf.handle, 0, pitch, image, to.handle, level, slice, at, size);
                    s.barrier();
                    self.current.buffer_uploads.push(BufferUpload {
                        src_va: base as u64 + offset,
                        dst_ptr: buf.cpu as *mut u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                to.gpu_wrote_sub(level, slice);
                self.current.keep.push(to);
                true
            }
            (false, true) => {
                let from = self.copy_texture(src.resource).and_then(|t| texture_at(t, src.resource, src.footprint.offset as u32));
                let Some((from, level, slice, _)) = from else { return false };
                if from.expanded_packed_color() {
                    return Self::unsupported_packed_color_copy();
                }
                let f = &dst.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(dst.resource) else { return false };
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, [f.width, f.height, f.depth]);
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, at, size) else { return false };
                if !plain(&from) {
                    return false;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, place.handle, place.offset, pitch, image);
                    s.fix_place(9, 10, base as u64 + offset, bytes);
                    self.current.gpu_writes.push(((base as u64 + offset) as usize, bytes as usize));
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, buf.handle, 0, pitch, image);
                    s.barrier();
                    self.current.buffer_downloads.push(BufferDownload {
                        dst_va: base as u64 + offset,
                        src_ptr: buf.cpu as *const u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                self.current.keep.push(from);
                true
            }
            (true, true) => false,
        }
    }

    fn unsupported_packed_color_copy() -> bool {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("metal: copy between widened BGR5A1 and a different storage format is unsupported"));
        false
    }

    /// `CopyResource` of two textures: every level and slice the two share.
    fn copy_whole(&mut self, dst: This, src: This) -> bool {
        let (Some(from), Some(to)) = (self.copy_texture(src), self.copy_texture(dst)) else {
            return false;
        };
        let layers = if from.kind == 7 { 1 } else { from.depth_or_layers.min(to.depth_or_layers) };
        let (src_stride, dst_stride, mips) = if crate::metal::texture::scaled_mip_copies() {
            let Some((_, src_desc)) = crate::resource::texture_memory(src) else { return false };
            let Some((_, dst_desc)) = crate::resource::texture_memory(dst) else { return false };
            (
                crate::resource::mip_count(&src_desc),
                crate::resource::mip_count(&dst_desc),
                from.first_mip().max(to.first_mip())..from.title_mips().min(to.title_mips()),
            )
        } else {
            (from.mips, to.mips, 0..from.mips.min(to.mips))
        };
        if mips.is_empty() {
            return false;
        }
        let location = |resource, index| super::CopyLocation {
            resource,
            kind: 0,
            // A subresource index shares the footprint's first dword.
            footprint: crate::resource::PlacedFootprint { offset: u64::from(index), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        self.flush_clears_for(src);
        self.flush_clears_for(dst);
        self.end_pass();
        self.current.stream.barrier();
        let mut all = true;
        for slice in 0..layers {
            for level in mips.clone() {
                let (s, d) = (slice * src_stride + level, slice * dst_stride + level);
                all &= self.copy_region_inner(&location(dst, d), [0; 3], &location(src, s), None, false);
            }
        }
        self.current.stream.barrier();
        all
    }
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null tolerated) and a box or null.
    let (Some(dst), Some(src), b) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { source_box.as_ref() }.copied())
    else {
        return;
    };
    with(this, |r| {
        let _ = r.copy_region(dst, [x, y, z], src, b);
    });
}

extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    match (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) {
        (Some((_, a)), Some((_, b))) => copy_buffer_region(this, dst, 0, src, 0, a.min(b)),
        _ => with(this, |r| {
            let _ = r.copy_whole(dst, src);
        }),
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

extern "system" fn resolve(_: This, _: This, _: u32, _: This, _: u32, _: u32) {}

extern "system" fn clear_unordered_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values, false, count, rects);
}

extern "system" fn clear_unordered_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values.cast(), true, count, rects);
}

fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, count: u32, rects: *const RECT) {
    use crate::vishair::Clear;
    // mac (`MIX_VISHAIR_PROBE`): what the title asked to be cleared, and
    // whether this body carried it out - every `return` below has a name, so a
    // window can say whether the hair's visibility output (`u10`) was asked for
    // and dropped, instead of only what reached the GPU (`clruav`).
    // SAFETY: four 32-bit values (null tolerated).
    let Some(&vals) = (unsafe { values.as_ref() }) else {
        crate::vishair::note_clear(Clear::UnknownView);
        return;
    };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    let Some(view) = crate::descriptor::view(cpu) else {
        crate::vishair::note_clear(Clear::UnknownView);
        return;
    };
    let (buf_target, tex_target) = match &*view {
        crate::descriptor::View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(*res as This) {
            Some((at, len)) => (Some((at as u64, len, *desc)), None),
            None => (None, Some((*res as This, *desc))),
        },
        crate::descriptor::View::Placed(_, res, desc) if res[0] == 1 => {
            let len = u64::from(res[4]) | (u64::from(res[5]) << 32);
            let at = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let words: Option<[u32; 10]> = desc[..10].try_into().ok();
            (Some((at, len, words)), None)
        }
        crate::descriptor::View::Placed(..) => match crate::descriptor::host::placed_texture(&view) {
            Some(crate::descriptor::View::Unordered(res, _, desc)) => (None, Some((res as This, desc))),
            _ => (None, None),
        },
        _ => (None, None),
    };
    with(this, |r| {
        if let Some((at, len, desc)) = buf_target {
            let (offset, size) = desc.as_ref().map_or((0, len), |d| crate::descriptor::metal::buffer_range(d, true, len));
            if size == 0 {
                crate::vishair::note_clear(Clear::EmptyRange);
                return;
            }
            let va = at.saturating_add(offset);
            let Some(place) = r.translate_cached(va, size) else {
                crate::vishair::note_clear(Clear::EmptyRange);
                return;
            };
            let avail = size.min(place.left as u64);
            if avail == 0 {
                crate::vishair::note_clear(Clear::EmptyRange);
                return;
            }
            r.end_pass();
            // mac (`MIX_VISHAIR_PROBE`): a buffer clear writes title memory,
            // not a texture: counted when a live render target's span covers it.
            crate::vishair::note_clear(Clear::Memory);
            crate::vishair::note_write(crate::vishair::Write::Fill, va as usize, avail as usize);
            let channels: u32 = desc.as_ref().map_or(1, |d| {
                if d[1] != 1 || d[8] & 1 != 0 || d[5] != 0 || d[0] == 0 {
                    1
                } else {
                    match crate::resource::element(d[0]).map(|(b, _)| b) {
                        Some(16) => 4,
                        Some(8) => 2,
                        _ => 1,
                    }
                }
            });
            let v0 = vals[0];
            let byte = (v0 & 0xff) as u8;
            let uniform_byte = v0 == u32::from_ne_bytes([byte; 4]);
            if vals == [0; 4] || (channels == 1 && uniform_byte) {
                r.current.stream.fill(place.handle, place.offset, avail, byte);
                r.current.stream.fix_place(0, 1, va, avail);
            } else {
                let dwords = (avail / 4) as u32;
                if dwords > 0 {
                    r.current.stream.clear_uav(
                        0,
                        place.handle,
                        place.offset,
                        u64::from(dwords) | (u64::from(channels) << 32),
                        0,
                        vals,
                    );
                    r.current.stream.fix_place(1, 2, va, avail);
                }
            }
            r.current.gpu_writes.push((va as usize, avail as usize));
            return;
        }
        let Some((resource, desc)) = tex_target else {
            crate::vishair::note_clear(Clear::UnknownView);
            return;
        };
        let t = match desc.map(|d| d[0]) {
            Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi),
            _ => crate::metal::texture::texture(resource),
        };
        let Some(t) = t else {
            crate::vishair::note_clear(Clear::NoTexture);
            return;
        };
        r.flush_clears_for(resource);
        r.end_pass();
        crate::metal::texture::note_unordered(&t);
        r.note_texback(resource);
        let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
        let (dxgi, dim, level, first_slice, slice_count, plane) = match desc {
            Some(d) => {
                let w = &d[2..];
                let pl = match d[1] {
                    4 => w[1] as usize,
                    5 => w[3] as usize,
                    _ => 0,
                };
                let (lvl, sl, sls) = match d[1] {
                    3 | 5 | 8 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                    _ => (w[0], 0, 1),
                };
                (d[0], d[1], lvl, sl, sls, pl)
            }
            None => (0, 4, 0, 0, 1, 0),
        };
        let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
        let (dst_tex, view_format, int_kind) = if format::has_depth(t.format) || format::has_stencil(t.format) {
            let Some(twin) = t.depth_twin() else {
                crate::vishair::note_clear(Clear::NoTwin);
                return;
            };
            let Some(pt) = twin.planes.get(plane) else {
                crate::vishair::note_clear(Clear::NoTwin);
                return;
            };
            r.use_depth_twin(&t, crate::metal::texture::TWIN, true);
            let vf = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                format::mtl::R16_UINT
            } else {
                format::mtl::R32_UINT
            };
            (pt.clone(), vf, Some(false))
        } else {
            if !format::shader_writable(t.format) {
                crate::vishair::note_clear(Clear::NotWritable);
                return;
            }
            let req = if pc == 0 { format::mtl::INVALID } else { format::pixel(pc) };
            let vf = if req != format::mtl::INVALID && format::shader_writable(req) { req } else { t.format };
            let ik = if pc != 0 {
                crate::descriptor::host::integer_format(pc)
            } else {
                match vf {
                    format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
                    | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
                    | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => Some(false),
                    format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
                    | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
                    | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => Some(true),
                    _ => None,
                }
            };
            (t.clone(), vf, ik)
        };
        let level = level.min(dst_tex.mips.saturating_sub(1));
        let is_3d = dst_tex.kind == crate::metal::texture::kind::THREE;
        let max_slices = if is_3d { (dst_tex.depth_or_layers >> level).max(1) } else { dst_tex.depth_or_layers.max(1) };
        let first_slice = first_slice.min(max_slices.saturating_sub(1));
        let avail_slices = max_slices.saturating_sub(first_slice).max(1);
        let view_kind = if is_3d {
            crate::metal::texture::kind::THREE
        } else if matches!(dim, 3 | 5) || slice_count > 1 {
            crate::metal::texture::kind::TWO_ARRAY
        } else {
            crate::metal::texture::kind::TWO
        };
        let view_slices = if view_kind == crate::metal::texture::kind::TWO { 1 } else { slice_count.min(avail_slices).max(1) };
        let (v_sl, v_cnt) = if is_3d { (0, 1) } else { (first_slice, view_slices) };
        let Some(v) = dst_tex.view((view_format, view_kind, level, 1, v_sl, v_cnt, 0)) else {
            crate::vishair::note_clear(Clear::NoView);
            return;
        };
        let mip_w = (dst_tex.width >> level).max(1);
        let mip_h = (dst_tex.height >> level).max(1);
        let base = match view_kind {
            crate::metal::texture::kind::TWO_ARRAY => 4,
            crate::metal::texture::kind::THREE => 7,
            _ => 1,
        };
        let type_off = match int_kind {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        let clear_vals = if !float && int_kind.is_none() {
            let norm = match view_format {
                format::mtl::R8_UNORM | format::mtl::RG8_UNORM | format::mtl::RGBA8_UNORM
                | format::mtl::RGBA8_UNORM_SRGB | format::mtl::BGRA8_UNORM | format::mtl::BGRA8_UNORM_SRGB => Some((255.0f32, false)),
                format::mtl::R8_SNORM | format::mtl::RG8_SNORM | format::mtl::RGBA8_SNORM => Some((127.0f32, true)),
                format::mtl::R16_UNORM | format::mtl::RG16_UNORM | format::mtl::RGBA16_UNORM => Some((65535.0f32, false)),
                format::mtl::R16_SNORM | format::mtl::RG16_SNORM | format::mtl::RGBA16_SNORM => Some((32767.0f32, true)),
                format::mtl::RGB10A2_UNORM => Some((1023.0f32, false)),
                _ => None,
            };
            match norm {
                Some((den, signed)) => vals.map(|u| {
                    let f = if signed { ((u as i32) as f32 / den).clamp(-1.0, 1.0) } else { (u as f32 / den).clamp(0.0, 1.0) };
                    f.to_bits()
                }),
                None => vals.map(|u| (u as f32).to_bits()),
            }
        } else {
            vals
        };
        let z_param = if is_3d {
            u64::from(view_slices) | (u64::from(first_slice) << 32)
        } else {
            u64::from(view_slices)
        };
        if rects.is_empty() {
            r.current.stream.clear_uav(
                base + type_off,
                v.handle,
                0,
                u64::from(mip_w) | (u64::from(mip_h) << 32),
                z_param,
                clear_vals,
            );
        } else {
            for rc in rects {
                let x0 = rc.left.max(0) as u32;
                let y0 = rc.top.max(0) as u32;
                let x1 = (rc.right.max(0) as u32).min(mip_w);
                let y1 = (rc.bottom.max(0) as u32).min(mip_h);
                if x1 > x0 && y1 > y0 {
                    r.current.stream.clear_uav(
                        base + type_off,
                        v.handle,
                        u64::from(x0) | (u64::from(y0) << 32),
                        u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                        z_param,
                        clear_vals,
                    );
                }
            }
        }
        // mac (`MIX_VISHAIR_PROBE`): the clear kernel ran on a texture - the
        // case the hair's visibility output would take - and whether that
        // texture is the pass's own output.
        crate::vishair::note_clear(Clear::Texture);
        crate::vishair::note_clear_out(dst_tex.memory, crate::metal::texture::console_bytes(&dst_tex));
        r.current.keep.push(dst_tex);
        if !Arc::ptr_eq(&t, r.current.keep.last().unwrap()) {
            r.current.keep.push(t);
        }
    });
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    // mac (`MIX_VISHAIR_PROBE`): a value write into title memory, counted
    // when a live render target's span covers it.
    crate::vishair::note_write(crate::vishair::Write::Value, address as usize, bytes);
    with_state(this, |r| r.current.after.push((address, what, bytes)));
}

extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}

extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    let what = super::written_kind(value, flags);
    defer_write(this, address, what, 8);
}

fn wait(this: This, wait: ValueWait) {
    let uploads = list_uploads(this);
    with_state(this, |r| {
        if !r.current.stream.is_empty() || !r.current.after.is_empty() {
            r.close_with(uploads);
        }
        r.current.waits.push(wait);
    });
}

extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    static SYNCS: AtomicU64 = AtomicU64::new(0);
    let n = SYNCS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n == 100 || n == 10_000 {
        tracing::info!(n, "metal: console pipeline sync recorded");
    }
    with_state(this, |r| {
        r.flush_pending_clears();
        r.end_pass();
        r.current.stream.barrier();
    });
}

extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}

extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

extern "system" fn resolve_queries(this: This, _heap: This, kind: u32, _first: u32, count: u32, buffer: This, offset: u64) {
    let Some((at, len)) = crate::resource::buffer_bytes(buffer) else { return };
    // As the D3D12 path: occlusion counts pass (1 << 20), binary ones 1,
    // timestamps the clock, statistics zero.
    let (what, bytes) = super::query_value(kind);
    for i in 0..u64::from(count) {
        let address = at as u64 + offset + i * bytes;
        // Written 8 bytes at a time, as the D3D12 path does.
        for piece in 0..bytes / 8 {
            if address + (piece + 1) * 8 <= at as u64 + len {
                defer_write(this, address + piece * 8, if piece == 0 { what } else { Written::Value(0) }, 8);
            }
        }
    }
}

/// The Metal method table: [`super::list_table`]'s, with these in their slots.
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    const METHODS: [(usize, *const ()); 44] = [
        (9, close as *const ()),
        (10, reset as *const ()),
        (12, draw as *const ()),
        (13, draw_indexed as *const ()),
        (14, dispatch as *const ()),
        (15, copy_buffer_region as *const ()),
        (16, copy_texture_region as *const ()),
        (17, copy_resource as *const ()),
        (19, resolve as *const ()),
        (20, topology as *const ()),
        (21, viewports as *const ()),
        (22, scissors as *const ()),
        (23, blend_factor as *const ()),
        (24, stencil_ref as *const ()),
        (25, set_pipeline as *const ()),
        (26, barrier as *const ()),
        (30, resolve_queries as *const ()),
        (32, heaps as *const ()),
        (35, compute_table as *const ()),
        (36, graphics_table as *const ()),
        (37, compute_constant as *const ()),
        (38, graphics_constant as *const ()),
        (39, compute_constants as *const ()),
        (40, graphics_constants as *const ()),
        (41, compute_view as *const ()),
        (42, graphics_view as *const ()),
        (43, compute_view as *const ()),
        (44, graphics_view as *const ()),
        (45, compute_view as *const ()),
        (46, graphics_view as *const ()),
        (47, index_buffer as *const ()),
        (48, vertex_buffers as *const ()),
        (50, targets as *const ()),
        (51, clear_dsv as *const ()),
        (52, clear_rtv as *const ()),
        (53, clear_unordered_uint as *const ()),
        (54, clear_unordered_float as *const ()),
        (59, execute_indirect as *const ()),
        (60, copy_memory as *const ()),
        (69, write32 as *const ()),
        (70, write64 as *const ()),
        (71, wait32 as *const ()),
        (72, wait64 as *const ()),
        (78, dispatch_x as *const ()),
    ];
    const MORE: [(usize, *const ()); 8] = [
        (83, copy_texture_region_x as *const ()),
        (84, copy_resource_x as *const ()),
        (98, dispatch_mesh_x as *const ()),
        (127, dispatch_mesh as *const ()),
        (129, sync as *const ()),
        (130, sync as *const ()),
        (137, reset_x as *const ()),
        (146, barrier_groups as *const ()),
    ];
    let mut f = list_table(newer);
    let mut i = 0;
    while i < METHODS.len() + MORE.len() {
        let (slot, method) = if i < METHODS.len() { METHODS[i] } else { MORE[i - METHODS.len()] };
        // 146 (enhanced barriers) is a newer list's own slot; the rest move
        // as `newer_slot` says.
        let at = if slot == 146 { slot } else if newer { super::newer_slot(slot) } else { slot };
        if slot != 146 || newer {
            f[at] = method;
        }
        i += 1;
    }
    f
}

/// Slots past each table slot a draw reads whose deferred copies it makes
/// too (`MIX_METAL_TABLE_REACH`, default 16; 0 or 1 makes only the slot
/// itself): a shader indexes a table's texture array at offsets the host
/// cannot see (`MIX_METAL_TEXTURE_CULL`).
fn table_reach() -> u32 {
    static REACH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *REACH.get_or_init(|| {
        std::env::var("MIX_METAL_TABLE_REACH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16)
    })
}

/// mac: one graphics draw's counts for the vis-hair probe, when any of its
/// stages is one of the hair's (`crate::vishair::draws_hair`): the frame
/// line's `strand_counts` compares what a draw launches with the strands its
/// object record says exist.
fn hair_draw(p: &crate::pipeline::metal::MetalPipeline, vertices: u32, instances: u32) {
    if p.stages.iter().any(|(shader, _)| crate::vishair::draws_hair(&shader.hash)) {
        crate::vishair::note_counts(vertices, instances, false);
    }
}

/// mac: one hair draw issued from a record table (`crate::vishair`): the
/// records are title memory, so what they ask for is read without a readback.
fn hair_indirect(p: &crate::pipeline::metal::MetalPipeline) {
    if p.stages.iter().any(|(shader, _)| crate::vishair::draws_hair(&shader.hash)) {
        // mac (`MIX_VISHAIR_PROBE`): counted apart, since these draws'
        // counts are read on the GPU (`crate::vishair::DrawCounts`).
        crate::vishair::note_counts(0, 0, true);
    }
}

/// mac: the compute roots' constants, as the pass reads its own work from them:
/// `s6` (the first dword) picks the byte of `t71`'s record that is a strand's
/// record count, and `s9` (the fourth) is the object record the shader
/// multiplies by 336 bytes. The last constant root is the one the console keeps
/// its 4 immediate dwords in.
/// mac: the four dwords of the draw's first root parameters, when it has as
/// many (the strand hair's vertex program reads its width out of the third).
fn strand_constants(roots: &[Root]) -> Option<[u32; 4]> {
    roots.iter().find_map(|r| match r {
        Root::Constants(c) if c.len() >= 4 => Some([c[0], c[1], c[2], c[3]]),
        _ => None,
    })
}

fn vis_constants(roots: &[Root]) -> Option<(u32, u32)> {
    roots.iter().find_map(|r| match r {
        Root::Constants(c) if c.len() >= 4 => Some((c[0], c[3])),
        _ => None,
    })
}

/// mac: the title memory a strand read names, as the CPU sees it — a buffer's
/// own memory (`buffer_bytes`), or the memory a placed buffer's view points
/// at with its size (`descriptor::metal`'s `entry`, which lays a placed
/// buffer out this way). The bytes the GPU reads are these, since a title
/// buffer is wrapped in place with no copy (`crate::metal::memory`).
fn strand_bytes(at: u64) -> Option<(*const u8, u64)> {
    match &*crate::descriptor::view(at)? {
        crate::descriptor::View::Shader(resource, _) => {
            let (bytes, len) = crate::resource::buffer_bytes(*resource as This)?;
            (!bytes.is_null() && len > 0).then_some((bytes.cast_const(), len))
        }
        crate::descriptor::View::Placed(_, resource, desc) if resource[0] == 1 => {
            let va = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            (va != 0 && len > 0).then_some((va as *const u8, len))
        }
        _ => None,
    }
}

/// mac (`MIX_RAY_PROBE`): the view description a descriptor holds, as the
/// title wrote it — a shader or an unordered view's ten words, or a placed
/// view's first ten. `None` for a view with none (the resource's own
/// description) and for a slot whose record names no view at all.
///
/// A **buffer** view's record comes along too, ten words and all: its first
/// word is the element format and its second the view dimension, which is the
/// only place a run can read what a slot whose texture fields are all zero
/// asked for. (`buf=` decodes that range; a buffer's shape says nothing about
/// width, height, mips or a texture format, so those fields are zero by
/// construction, not because the slot is empty.)
fn view_record(view: Option<&crate::descriptor::View>) -> Option<[u32; 10]> {
    match view? {
        crate::descriptor::View::Shader(_, desc) => *desc,
        crate::descriptor::View::Unordered(_, _, desc) => *desc,
        crate::descriptor::View::Placed(_, resource, desc) if resource[0] != 1 => {
            desc[..10].try_into().ok()
        }
        _ => None,
    }
}

/// mac (`MIX_RAY_PROBE`): the range a buffer view's record names, for a
/// slot whose record is a buffer — the fields `out=` names for a buffer the
/// pass writes, which a shader-resource buffer had no line for until now, so a
/// slot the pass reads as 4-byte words said nothing about them at all.
///
/// `None` for a texture view, for a record that names no view, and for a
/// buffer whose resource has gone.
fn buffer_slot(view: Option<&crate::descriptor::View>) -> Option<crate::ray_probe::Buf> {
    let (d, unordered, len) = match view? {
        crate::descriptor::View::Shader(resource, desc) => {
            (*desc.as_ref()?, false, crate::resource::buffer_bytes(*resource as This)?.1)
        }
        crate::descriptor::View::Unordered(resource, _, desc) => {
            (*desc.as_ref()?, true, crate::resource::buffer_bytes(*resource as This)?.1)
        }
        // A buffer the title placed in memory itself: the record's first ten
        // words, the size its resource description gives, as `entry` reads it.
        crate::descriptor::View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            (desc[..10].try_into().ok()?, *unordered, len)
        }
        _ => return None,
    };
    if d[1] != 1 {
        return None;
    }
    let (offset, size) = crate::descriptor::metal::buffer_range(&d, unordered, len);
    let stride = if unordered { 5 } else { 7 };
    Some(crate::ray_probe::Buf {
        offset,
        size,
        format: d[0],
        stride: d[stride],
        raw: d[8] & 1 != 0,
    })
}

/// mac (`MIX_RAY_PROBE`): one descriptor of the screen probes' ray
/// activation's reads, with what the port bound for it — the Metal texture
/// behind the slot, the alias doors that let it be another resource's picture,
/// and, for a buffer the pass writes, what the words of its own range hold.
fn ray_input(
    u: &mix_shader::UsedResource,
    at: u64,
    index: u32,
    twin: &crate::descriptor::metal::MetalHeap,
) -> crate::ray_probe::Input {
    let texture = twin.tex_at(index);
    let (twins, span) = texture
        .as_ref()
        .map_or((0, false), |t| crate::metal::texture::twins_at(t.memory));
    let out = (u.kind == mix_shader::native::ResourceType::Uav)
        .then(|| buffer_words(at))
        .flatten();
    // The record, and — for a slot holding a depth-stencil texture — the plane
    // that record asks for (`crate::stencil_probe::view_asks_stencil`, the rule
    // `texture_entry` binds with).
    let view = crate::descriptor::view(at);
    let record = view_record(view.as_deref());
    let depth_stencil = texture.as_ref().is_some_and(|t| {
        crate::stencil_probe::stencil_plane_at(t.format)
            || t.format == crate::stencil_probe::X32_STENCIL8
    });
    crate::ray_probe::Input {
        register: format!(
            "{}{}",
            crate::standin_by_program::register_space(u.kind),
            u.lower_bound
        ),
        kind: crate::standin_by_program::view_kind(u.kind),
        slot: u.slot,
        word: u.table_offset_dwords,
        index,
        dwords: u.dwords,
        width: texture.as_ref().map_or(0, |t| t.width),
        height: texture.as_ref().map_or(0, |t| t.height),
        mips: texture.as_ref().map_or(0, |t| t.mips),
        first_mip: texture.as_ref().map_or(0, |t| t.first_mip),
        console_format: texture.as_ref().map_or(0, |t| t.console_format),
        metal_format: texture.as_ref().map_or(0, |t| t.format),
        record,
        plane: depth_stencil.then(|| crate::stencil_probe::view_asks_stencil(record.as_ref())),
        buffer: buffer_slot(view.as_deref()),
        view: twin.bound_view(index),
        addr: twin.address_at(index),
        no_record: twin.no_record(index),
        memory: texture.as_ref().map_or(0, |t| t.memory as u64),
        twins,
        span,
        placed: view
            .as_deref()
            .is_some_and(|v| matches!(v, crate::descriptor::View::Placed(..))),
        target: texture.as_ref().is_some_and(|t| t.target),
        depth: twin.depth_at(index).is_some(),
        stand_in: twin.stands_in(index),
        by_design: twin.buffer_by_design(index),
        kept_stale: twin.kept_stale(index),
        out,
    }
}

/// mac (`MIX_RAY_PROBE`): what a buffer view at `at` holds, for a scan of
/// what a dispatch left in it — the words NaN and Inf read as floats, the
/// range and the record they were read from (`crate::ray_probe::Out`).
///
/// The range is the **view's** own: its first element and element count, from
/// its record (`descriptor::metal::buffer_range`), not the whole allocation
/// from its base. A title buffer is wrapped whole and a view can start
/// anywhere in it, so a scan from the base can read another resource's words
/// and count them as this one's. The record comes along because a NaN count
/// means nothing without it: an integer or raw record's words are not floats.
///
/// None for a texture, for a view of memory without a resource object, and
/// for anything else.
fn buffer_words(at: u64) -> Option<crate::ray_probe::Out> {
    let (resource, desc, unordered) = match &*crate::descriptor::view(at)? {
        crate::descriptor::View::Shader(resource, desc) => (*resource, *desc, false),
        crate::descriptor::View::Unordered(resource, _, desc) => (*resource, *desc, true),
        _ => return None,
    };
    let (bytes, len) = crate::resource::buffer_bytes(resource as This)?;
    if bytes.is_null() || len == 0 {
        return None;
    }
    // The view's own range of it, as its record names it: the same fields
    // `buffer_view` lays the bound view out with.
    let (offset, size) = desc.map_or((0, len), |d| crate::descriptor::metal::buffer_range(&d, unordered, len));
    let (format, stride, raw) = desc.map_or((0, 0, false), |d| {
        let at = if unordered { 5 } else { 7 };
        (d[0], d[at], d[8] & 1 != 0)
    });
    // SAFETY: a title buffer is wrapped in place and readable at encode time,
    // as the stand-in dump and the hair probe read them, and `offset` is
    // inside the range `buffer_range` clamped to it.
    Some(unsafe { crate::ray_probe::scan_view(bytes.wrapping_add(offset as usize).cast_const(), size, format, stride, raw) })
}

/// What a read's record names and the size of its copy, for the dump
/// (`MIX_STANDIN_DUMP`): the slot's copy where one is made, else the
/// title's own description of what the record names, else what kind of a
/// record it is. Nothing is made here: a dump never changes what a run does.
fn read_picture(twin: &crate::descriptor::metal::MetalHeap, index: u32, at: u64) -> String {
    let shown = |t: &MetalTexture| format!("{}x{} m{} f{}", t.width, t.height, t.mips, t.format);
    if let Some(t) = twin.tex_at(index) {
        return shown(&t);
    }
    let Some(view) = crate::descriptor::view(at) else { return "no record".into() };
    match &*view {
        // A texture the title placed in memory itself: the description it
        // wrote, which is what any copy of it would be made from.
        crate::descriptor::View::Placed(_, resource, _) => {
            // SAFETY: the words are a resource description, as the title wrote
            // them (`crate::resource::texture_desc`).
            let d = unsafe {
                resource.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned()
            };
            if d.dimension == 1 {
                format!("placed buffer {}B", d.width)
            } else {
                format!("placed {}x{} m{} f{}", d.width, d.height, d.mip_levels, d.format)
            }
        }
        crate::descriptor::View::Shader(resource, _) => {
            let resource = *resource as This;
            if crate::resource::texture_memory(resource).is_none() {
                return "buffer".into();
            }
            crate::metal::texture::cached_as(resource, 0)
                .map_or_else(|| "texture no copy".to_string(), |t| shown(&t))
        }
        crate::descriptor::View::Unordered(..) => "uav".into(),
        crate::descriptor::View::Constant(_, size) => format!("cbv {size}B"),
        _ => "sampler".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::CopyLocation;
    use crate::resource::{PlacedFootprint, buffer_bytes, test_buffer, test_texture, texture_memory};
    #[test]
    fn partial_clears_of_integer_views_take_the_closest_value_in_each_channel() {
        use super::clear_words;
        use crate::metal::format::mtl;
        assert_eq!(clear_words(mtl::RGBA8_UINT, 1, [300.0, 1.5, -1.0, f32::INFINITY]), [255, 2, 0, 255]);
        assert_eq!(clear_words(mtl::RGBA8_SINT, 2, [-1.0, 200.0, -200.0, 1.5]), [-1i32 as u32, 127, -128i32 as u32, 2]);
        assert_eq!(clear_words(mtl::RGB10A2_UINT, 1, [2000.0, 0.5, 2.5, 7.0]), [1023, 0, 2, 3]);
        assert_eq!(clear_words(mtl::RG16_SINT, 2, [-40000.0, 40000.0, -1.5, 0.0]), [-32768i32 as u32, 32767, -2i32 as u32, 0]);
        assert_eq!(clear_words(mtl::R32_UINT, 1, [f32::INFINITY, f32::NAN, 2.5, 0.0]), [u32::MAX, 0, 2, 0]);
        assert_eq!(
            clear_words(mtl::RGBA32_SINT, 2, [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -2.5]),
            [0, i32::MIN as u32, i32::MAX as u32, -2i32 as u32]
        );
        // Float formats keep the float's bits.
        assert_eq!(clear_words(mtl::RGBA16_FLOAT, 0, [1.0, -0.5, 2.5, 0.0]), [1.0f32, -0.5, 2.5, 0.0].map(f32::to_bits));
        // Every integer view format's channel widths.
        let eight = [mtl::R8_UINT, mtl::RG8_UINT, mtl::RGBA8_UINT, mtl::R8_SINT, mtl::RG8_SINT, mtl::RGBA8_SINT];
        let sixteen = [mtl::R16_UINT, mtl::RG16_UINT, mtl::RGBA16_UINT, mtl::R16_SINT, mtl::RG16_SINT, mtl::RGBA16_SINT];
        let thirty_two = [mtl::R32_UINT, mtl::RG32_UINT, mtl::RGBA32_UINT, mtl::R32_SINT, mtl::RG32_SINT, mtl::RGBA32_SINT];
        for (formats, bits) in [(&eight, 8), (&sixteen, 16), (&thirty_two, 32)] {
            for &f in formats {
                assert_eq!(integer_channel_bits(f), [bits; 4], "format {f}");
            }
        }
        assert_eq!(integer_channel_bits(mtl::RGB10A2_UINT), [10, 10, 10, 2]);
    }


    #[test]
    fn copy_indices_keep_title_array_stride_when_top_mips_are_dropped() {
        // Two array slices, five logical mips; the cache holds levels 2..5.
        assert_eq!(copy_subresource(7, 5, 2, 3, 2), Some((0, 1)));
        assert_eq!(copy_subresource(9, 5, 2, 3, 2), Some((2, 1)));
        assert_eq!(copy_subresource(5, 5, 2, 3, 2), None, "missing top mip");
        assert_eq!(copy_subresource(12, 5, 2, 3, 2), None, "stencil plane");
        assert_eq!(copy_subresource(7, 5, 0, 5, 2), Some((2, 1)));
    }

    /// Texture copies as the recorder records them, run on the GPU (under
    /// Wine with the bridge; else SKIPPED): a box of title texture A into B
    /// at an offset (A brought up to date from its memory first), all of B
    /// into title buffer rows, a box of those rows into texture C at an
    /// offset, and all of C into another buffer; every texel checked.
    #[test]
    fn depth_views_name_their_level_and_slice_after_their_flags() {
        // A read-only (flags 1) 2D depth view of mip 0: level 0, not 1.
        assert_eq!(view_level_and_slice(&[1, 40, 3, 1, 0, 0, 0], true), (0, 0));
        // A 2D array depth view: flags 2, mip 1, first slice 3.
        assert_eq!(view_level_and_slice(&[1, 40, 4, 2, 1, 3, 1], true), (1, 3));
        // Its multisample array: first slice 2.
        assert_eq!(view_level_and_slice(&[1, 40, 6, 0, 2, 1, 0], true), (0, 2));
        // Render target views keep theirs: a 2D array (mip 2, slice 5), 3D (mip 0, plane 7).
        assert_eq!(view_level_and_slice(&[1, 28, 5, 2, 5, 1, 0], false), (2, 5));
        assert_eq!(view_level_and_slice(&[1, 28, 8, 0, 7, 1, 0], false), (0, 7));
        assert_eq!(view_level_and_slice(&[0, 0, 0, 3, 3, 3, 3], true), (0, 0), "no description: the whole");
        assert_eq!(smallest((0, 0), (64, 32)), (64, 32));
        assert_eq!(smallest((1280, 720), (640, 1080)), (640, 720));
    }

    #[test]
    fn texture_copies_run_on_the_gpu_between_textures_and_title_memory() {
        let name = "texture_copies_run_on_the_gpu_between_textures_and_title_memory";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MIX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        let [a, b, c] = [(); 3].map(|_| test_texture(64, 64, RGBA8_UNORM, 1));
        let (memory, _) = texture_memory(a).expect("title memory");
        // SAFETY: A's 64 x 64 x 4 bytes, linear.
        let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
        for (i, t) in texels.iter_mut().enumerate() {
            *t = (i * 7 % 251) as u8 | 1;
        }
        let rows = [(); 2].map(|_| test_buffer(1 << 16));
        for &buffer in &rows {
            let (at, len) = buffer_bytes(buffer).expect("buffer memory");
            assert_eq!(at as usize % (1 << 16), 0, "64 KiB aligned, as the wrap needs");
            crate::metal::memory::wrap(at as usize, len as usize);
        }
        let footprint = PlacedFootprint { offset: 0, format: RGBA8_UNORM, width: 64, height: 64, depth: 1, row_pitch: 256 };
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(b), [16, 0, 0], &CopyLocation::whole(a), Some([8, 8, 0, 40, 40, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[0], footprint), [0; 3], &CopyLocation::whole(b), None));
        assert!(r.copy_region(&CopyLocation::whole(c), [32, 32, 0], &CopyLocation::placed(rows[0], footprint), Some([0, 0, 0, 32, 32, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[1], footprint), [0; 3], &CopyLocation::whole(c), None));
        r.close();
        for segment in &r.done {
            let serial = m.submit_words(segment.stream.words(), crate::asyncq::MAIN, crate::asyncq::NO_EDGE).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let a_at = |x: usize, y: usize| -> [u8; 4] { texels[(y * 64 + x) * 4..][..4].try_into().unwrap() };
        let b_at = |x: usize, y: usize| if (16..48).contains(&x) && y < 32 { a_at(x - 16 + 8, y + 8) } else { [0; 4] };
        let c_at = |x: usize, y: usize| if x >= 32 && y >= 32 { b_at(x - 32, y - 32) } else { [0; 4] };
        for (buffer, want, what) in [(rows[0], &b_at as &dyn Fn(usize, usize) -> [u8; 4], "B"), (rows[1], &c_at, "C")] {
            let (at, _) = buffer_bytes(buffer).unwrap();
            // SAFETY: the buffer's first 64 rows of 256 bytes; the GPU is done.
            let got = unsafe { std::slice::from_raw_parts(at.cast_const(), 64 * 256) };
            let wrong: Vec<(usize, usize)> =
                (0..64 * 64).map(|i| (i % 64, i / 64)).filter(|&(x, y)| got[y * 256 + x * 4..][..4] != want(x, y)).collect();
            assert!(wrong.is_empty(), "{what}: {} texels wrong, the first at {:?}", wrong.len(), wrong.first());
        }
        for &buffer in &rows {
            crate::metal::memory::unwrap(buffer_bytes(buffer).unwrap().0 as usize, 0);
        }
    }

    #[test]
    fn packed_sun_mask_accepts_normalized_writes() {
        // The mask's storage is the expanded one unless the run says `0`
        // (`crate::packed_color`); with the packed storage there is no shader
        // write to test.
        if !crate::packed_color::on() {
            println!("SKIPPED packed_sun_mask_accepts_normalized_writes: MIX_METAL_WRITABLE_SUN_MASK=0");
            return;
        }
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED packed_sun_mask_accepts_normalized_writes: no Metal bridge");
            return;
        };
        let resource = crate::resource::test_texture_flags(16, 16, 86, 1, 4);
        let texture = crate::metal::texture::texture(resource).expect("sun mask");
        assert_eq!(texture.format, format::mtl::RGBA8_UNORM);
        assert_ne!(texture.usage & 2, 0);
        let view_format = texture.packed_color_view(format::mtl::BGR5A1_UNORM);
        assert_eq!(view_format, texture.format);
        let view = texture.view((view_format, texture.kind, 0, 1, 0, 1, 0)).expect("explicit sun-mask view");
        let output = m.new_buffer(65536).expect("readback");
        let mut stream = Stream::default();
        stream.clear_uav(1, view.handle, 0, 16 | (16 << 32), 1, [1.0f32, 0.5, 0.0, 1.0].map(f32::to_bits));
        stream.barrier();
        stream.download(texture.handle, 0, 0, [0; 3], [16, 16, 1], output.handle, 0, 256, 4096);
        let serial = m.submit(&mut stream).expect("submit sun mask");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        // SAFETY: the GPU finished and the readback buffer contains the first texel.
        let [r, g, b, a] = unsafe { (output.cpu as *const [u8; 4]).read() };
        assert_eq!([r, b, a], [255, 0, 255]);
        assert!((127..=128).contains(&g));
        m.release(output.handle);
    }

    #[cfg(mix_dxc_metal)]
    const ROOT_VIEW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-root-view.dxil"));

    /// Root views a shader reads through the heap: the user data the
    /// recorder works out for a root SRV and a root UAV (heap indices of
    /// their wraps' raw views in the view heap twin, and the addresses'
    /// offsets there), given to root-view-test.hlsl, which reads 64 dwords
    /// through one and writes them plus one through the other. A root
    /// address no wrap holds reads 0.
    #[cfg(mix_dxc_metal)]
    #[test]
    fn root_views_read_through_the_heap_find_their_wraps() {
        use mix_shader::emit::root::{Param, ParamKind, RootLayout, with_root_signature};
        use mix_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        let name = "root_views_read_through_the_heap_find_their_wraps";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MIX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(ROOT_VIEW, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("MIX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let [from, to] = [(); 2].map(|_| test_buffer(1 << 16));
        let at = |b: This| buffer_bytes(b).expect("buffer memory");
        for b in [from, to] {
            crate::metal::memory::wrap(at(b).0 as usize, at(b).1 as usize);
        }
        // SAFETY: the source's 64 KiB.
        let source = unsafe { std::slice::from_raw_parts_mut(at(from).0.cast::<u32>(), 1 << 14) };
        for (k, w) in source.iter_mut().enumerate() {
            *w = 5000 + k as u32;
        }
        let run = |read: u64, write: u64| {
            let mut r = Recording::default();
            r.roots[1] = vec![Root::View(read), Root::View(write)];
            let values = [(0, ROOT_SRV_VIEW), (0, ROOT_VIEW_OFFSET), (1, ROOT_UAV_VIEW), (1, ROOT_VIEW_OFFSET)]
                .map(|(slot, dword)| r.user_value(true, slot, RootType::Descriptor, dword).expect("a value"));
            let arguments: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let heaps = r.heap_handles();
            assert_ne!(heaps.0, 0, "our view heap twin");
            let mut s = Stream::default();
            s.dispatch(pipeline.handle, pipeline.threads, heaps, &arguments, [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        };
        let (read, write) = (at(from).0 as u64 + 0x1234 * 4, at(to).0 as u64 + 0x100);
        run(read, write);
        // SAFETY: the target's first 64 KiB; the GPU is done.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        for i in 0..64 {
            assert_eq!(out[0x40 + i], 5000 + 0x1234 + i as u32 + 1, "dword {i} through the root views");
        }
        // A root address in no wrap reads 0 (through the null pair).
        run(0x10, write + 0x400);
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        assert!(out[0x140..0x180].iter().all(|&w| w == 1), "{:?}", &out[0x140..0x148]);
        for b in [from, to] {
            crate::metal::memory::unwrap(at(b).0 as usize, 0);
        }
        m.release(pipeline.handle);
    }

    #[test]
    fn depth_read_then_uav_write_preserves_the_previous_owner() {
        use crate::metal::texture::{DEPTH, TWIN, texture};
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED depth_read_then_uav_write: no Metal bridge");
            return;
        };
        let resource = || crate::resource::test_texture_flags(16, 16, 55, 1, 2 | 4);
        let a = texture(resource()).unwrap();
        let b = texture(resource()).unwrap();
        let shared = &a.depth_twin().unwrap().planes[0];
        assert!(Arc::ptr_eq(shared, &b.depth_twin().unwrap().planes[0]));
        let mut init = Stream::default();
        for (depth, value) in [(&a, 0x1111), (&b, 0x3333)] {
            init.clear_uav(2, shared.handle, 0, 16 | (16 << 32), 1, [value, 0, 0, 0]);
            init.barrier();
            assert!(depth.record_twin_sync(true, &mut init));
            init.barrier();
        }
        init.clear_uav(2, shared.handle, 0, 16 | (16 << 32), 1, [0x4444, 0, 0, 0]);
        init.barrier();
        m.submit(&mut init).unwrap();
        b.set_shared_twin_owner();
        b.twin_newer().unwrap().store(TWIN, Ordering::Relaxed);

        // A depth SRV read followed by a UAV write in the same list. Its
        // first access is to depth, but its submission prelude needs the twin.
        let mut list = Recording::default();
        list.use_depth_twin(&a, DEPTH, false);
        list.use_depth_twin(&a, TWIN, true);
        list.close();
        let mut stream = list.done[0].prepare_depth_twins();
        stream.barrier();
        let out = m.new_buffer(65536).unwrap();
        stream.download(shared.handle, 0, 0, [0, 0, 0], [1, 1, 1], out.handle, 0, 256, 256);
        stream.barrier();
        assert!(b.record_twin_sync(false, &mut stream));
        stream.barrier();
        stream.download(shared.handle, 0, 0, [0, 0, 0], [1, 1, 1], out.handle, 256, 256, 256);
        let serial = m.submit(&mut stream).unwrap();
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: both GPU writes finished in our shared buffer.
        let (current, previous) = unsafe { (*(out.cpu as *const u16), *((out.cpu + 256) as *const u16)) };
        m.release(out.handle);
        assert_eq!(current, 0x1111, "the current texture's depth initializes the UAV");
        assert_eq!(previous, 0x4444, "the previous owner's GPU write survives the handoff");
    }

    /// Verifies blit-based depth-twin sync (twin -> depth/stencil -> twin) for
    /// both `Depth16Unorm` and `Depth32Float_Stencil8`, plus `K_CLEAR_UAV` for
    /// buffers and partial-rect 2D textures on real Apple Silicon Metal hardware.
    #[test]
    fn depth_twin_sync_and_clear_uav_work_on_metal() {
        let name = "depth_twin_sync_and_clear_uav_work_on_metal";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MIX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let test_depth = |dxgi: u32, check_stencil: bool| {
            let res = test_texture(16, 16, dxgi, 1);
            let mt = crate::metal::texture::texture(res).expect("depth metal texture");
            assert_eq!(mt.usage & 2, 0, "depth textures must not request ShaderWrite");
            let twin = mt.depth_twin().expect("depth twin");
            let p0 = &twin.planes[0];
            let (bpp, pattern_u32): (u64, u32) = if twin.is_u16 { (2, 0x7fff) } else { (4, 0.25f32.to_bits()) };
            let bpr = (16 * bpp).next_multiple_of(256);
            let out_d = m.new_buffer((bpr * 16).next_multiple_of(65536) as usize).expect("readback d");
            let out_s = m.new_buffer(65536).expect("readback s");
            let mut s = Stream::default();
            // Fill twin plane 0 (and stencil plane 1) via K_CLEAR_UAV, sync -> depth,
            // zero twin, sync depth -> twin, and download to verify exact round-trip.
            let v0 = p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v0");
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [pattern_u32, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0x5a, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(true, &mut s));
            s.barrier();
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(false, &mut s));
            s.barrier();
            s.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_d.handle, 0, bpr, bpr * 16);
            if check_stencil {
                let p1 = &twin.planes[1];
                s.download(p1.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_s.handle, 0, 256, 256 * 16);
            }
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0, "depth twin sync GPU error for dxgi={dxgi}");
            // SAFETY: GPU finished; read first texel of row 0 and row 15.
            unsafe {
                for row in [0usize, 15] {
                    let row_ptr = (out_d.cpu + row * bpr as usize) as *const u8;
                    if twin.is_u16 {
                        let got = u16::from_le_bytes([*row_ptr, *row_ptr.add(1)]);
                        assert_eq!(got, pattern_u32 as u16, "dxgi={dxgi} row {row}");
                    } else {
                        let got = u32::from_le_bytes([*row_ptr, *row_ptr.add(1), *row_ptr.add(2), *row_ptr.add(3)]);
                        assert_eq!(got, pattern_u32, "dxgi={dxgi} row {row}");
                    }
                    if check_stencil {
                        let sp = (out_s.cpu + row * 256) as *const u8;
                        assert_eq!(*sp, 0x5a, "stencil dxgi={dxgi} row {row}");
                    }
                }
            }
            m.release(out_d.handle);
            m.release(out_s.handle);
        };
        test_depth(55, false); // DXGI_FORMAT_D16_UNORM -> Depth16Unorm
        test_depth(20, true);  // DXGI_FORMAT_D32_FLOAT_S8X24_UINT -> Depth32Float_Stencil8

        // Buffer pattern clear via K_CLEAR_UAV (mode 0, 2-channel pattern).
        let buf = m.new_buffer(65536).expect("clear buf");
        let mut s = Stream::default();
        s.clear_uav(0, buf.handle, 0, 16 | (2 << 32), 0, [0x11223344, 0x55667788, 0, 0]);
        let serial = m.submit(&mut s).expect("submit buf clear");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        // SAFETY: GPU finished; 16 dwords written.
        let words = unsafe { std::slice::from_raw_parts(buf.cpu as *const u32, 16) };
        for (i, word) in words.iter().enumerate().take(16) {
            assert_eq!(*word, if i % 2 == 0 { 0x11223344 } else { 0x55667788 }, "word {i}");
        }
        m.release(buf.handle);
    }
}
