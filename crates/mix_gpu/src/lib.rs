//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

// The frame summary is one `tracing::info!` with a field per count, and its
// `stringify!` expansion is at the default macro recursion limit: one more
// field (`buffer_by_design`) needs more than that on the Windows target.
#![recursion_limit = "256"]
// D3D12 is Windows-only; a native build uses the portable helpers and tests.
#![cfg_attr(not(windows), allow(dead_code))]

// mac: `MIX_AB`, one switch flipped while the game runs; plain std,
// so its tests run everywhere.
mod ab;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod ambient_estimate;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_estimate_set;
// Plain std, so its tests run everywhere: the translator folders a run does
// not read are deleted from under the shader cache.
#[cfg(any(windows, test))]
mod cache_folder;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_set;
#[cfg(windows)]
mod alias;
// mac: `MIX_ALIAS_BLAME`, which way one surface comes to show another
// resource's picture; plain std, so its rules' tests run everywhere.
#[cfg(any(windows, test))]
mod alias_blame;
// mac: D3D12's rule for reading another resource's texels, which is how
// `alias_blame` tells a view's own storage from another resource's; plain std, so
// its rule's tests run everywhere.
#[cfg(any(windows, test))]
mod alias_format;
// mac: `MIX_ALPHA_LIGHT=0|<scale>`, off by default.
#[cfg(windows)]
mod alpha_light;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alpha_light_set;
// mac: stage 2's GPU side (`MIX_ALIAS_PHYSICAL=gpu`).
#[cfg(windows)]
mod alias_physical;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alias_plan;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod batch;
#[cfg(windows)]
mod bindless;
// mac: the order larp's streamed-texture fill takes its locks in
// (`larp_textures::drain`); plain std, so its rule's test runs anywhere.
#[cfg(any(windows, test))]
pub(crate) mod larp_fill;
// mac: how much of a frame the drain may spend, and where its time went;
// plain std, so its tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod larp_drain;
// mac: larp's streamed-texture handles (`MIX_LARP_MIPS`).
pub mod larp_mips;
#[cfg(windows)]
pub mod larp_layer;
// mac: larp's allocator of streamed memory (`MIX_LARP_MIPS=1`).
#[cfg(windows)]
pub mod larp_pager;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(any(windows, test))]
mod caption;
// mac: a texture the card wrote some subresources of keeps those and takes the
// others from title memory again (`MIX_CARD_MIPS_TRACK`, off by default);
// plain std, so its rules' tests run everywhere.
#[cfg(any(windows, test))]
mod card_mips;
#[cfg(any(windows, test))]
mod census_fast;
#[cfg(any(windows, test))]
mod census_maps;
#[cfg(windows)]
mod composite;
// mac: `MIX_DOF_SKIP=1`, off by default.
#[cfg(windows)]
mod dof_skip;
#[cfg(windows)]
mod compute;
pub mod console;
// mac: `MIX_COPY_BACK_RACE_COUNT=1`, a count only; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod copy_back_race;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// mac: `MIX_DEPTH_TOUCH_LOG=1`, log only.
mod depth_touch;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
// mac: what the Metal list dropped instead of drawing, per reason; the D3D12
// path's count (`draw`) never sees a Metal draw. Plain std, so its tests run
// everywhere.
#[cfg(any(windows, test))]
mod dropstat;
// mac: `MIX_RECT_LIST_FIX`, the rectangle lists the title draws through a
// `TRIANGLE` pipeline; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod rect_list;
pub mod dxgi;
// mac: `MIX_MASK_COUNT=1`, log only.
mod mask_count;
// mac: `MIX_RENDER_SIZE_LOG=1`, log only; plain std, so its tests run
// everywhere.
mod render_size;
// mac: `MIX_EXPOSURE_REALTIME`; plain std, so its tests run everywhere.
mod exposure_rate;
// mac: `MIX_METAL_HISTOGRAM_SYNC`'s chain of exposure producers; plain
// std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod exposure_chain;
// mac: `MIX_METAL_WRITABLE_SUN_MASK`, the storage a packed colour target
// needs for a shader write; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod packed_color;
// from Hydra 68ab1499: `MIX_GPU_RO_SKIP`; plain std, so its tests run
// everywhere.
mod gpu_ro;
#[cfg(windows)]
pub mod external;
pub mod fence;
// mac: plain std, so its tests run everywhere.
#[cfg(windows)]
mod heap_worker;
#[cfg(any(windows, test))]
mod flights;
// mac: `MIX_BARRIER_*`, the hazard localizer's switches; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod barrier_all;
// mac: `MIX_FLICKER_WATCH`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod flicker;
// mac: `MIX_PLACED_AT_ONCE=read`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod placed_read;
pub mod frame;
// mac: the GPU's busy time as the union of its command buffers' intervals
// (`MIX_GPU=metal`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod gpu_span;
// mac: which shader programs a frame's GPU time goes to
// (`MIX_GPU_PASS_STATS`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod pass_stats;
// mac: `MIX_TINY_DISPATCH_OPT=1`, the frame's tiny compute idioms
// recorded as fewer commands and barriers; plain std, so its tests run
// everywhere.
mod tiny_dispatch;
// mac: `MIX_METAL_MERGE_CLEARS=1`, a segment's deferred render-target
// clears going into one render pass instead of one each; plain std, so its
// tests run everywhere.
mod clear_merge;
// mac: `MIX_METAL_DEAD_STORES=1`, the attachment stores nothing reads and
// the loads of a plane a pass never writes left out; plain std, so its tests
// run everywhere.
mod dead_store;
// mac: `MIX_METAL_STATS=1`, the frame's render encoders and the ones that end
// where the next binds exactly the attachments they stored; plain std, so its
// tests run everywhere.
mod tile_pass;
// mac: `MIX_METAL_ENCODER_FENCES=deps`, an encoder starting without waiting
// for the one before it where the two share no resource; plain std, so its
// tests run everywhere.
mod encfence;
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
// mac: float clear values for integer render targets (D3D11.3 5.2.3.1);
// plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod int_clear;
// mac: `MIX_GHOST_FIX`, the narrowing of `MIX_METAL_KEEP_STALE`; plain
// std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod keep_stale;
pub mod list;
#[cfg(all(windows, test))]
mod list_bench;
/// mac: what the open render pass's encoder already holds, which barrier the
/// indirect clamp's look-ahead may cross, and whether an indirect dispatch
/// can read the title's own arguments (macbox-gdk `8dd23d1`); plain std, so
/// its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod encode_state;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
pub(crate) mod metal;
/// mac: which of the title's queues a submission came from, and what crossed
/// between them (`MIX_METAL_STATS=1`, `crate::metal`); plain std, so its
/// rules' tests run anywhere.
pub(crate) mod asyncq;
/// mac: how much of the title's memory stays in the GPU's reach
/// (`crate::metal`'s residency set); plain std, so its rules' tests run
/// anywhere.
pub(crate) mod metal_residency;
/// mac: where a present's memory maintenance runs (`MIX_RAMLINE_BESIDE=1`);
/// plain std, so its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod metal_ramline;
/// mac: `MIX_METAL_SPLIT_LAZY_WRAPS`, the cut a refused lazily wrapped
/// chunk gets; plain std, so its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod wrap_split;
/// mac: the negative cache of title addresses that found no wrap
/// (`MIX_METAL_WRAP_MEMO=1`); plain std, so its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod wrap_memo;
/// mac: how one heap sync's changed slots are cut for a parallel sync; plain
/// std, so its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod descriptor_split;
/// mac: how much dirty texture-upload work a frame takes
/// (`MIX_METAL_UPLOAD_MB`); plain std, so its rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod metal_upload;
/// mac: what the texture copy cache did in a window
/// (`MIX_TEXCACHE_STATS`, off by default); plain std, so its tests run
/// anywhere.
#[cfg(any(windows, test))]
pub(crate) mod texcache_stats;
/// mac: which write the GPU has been handed and not paid already reaches the
/// memory a held list's wait reads, by page (`crate::metal::queue`'s pump);
/// plain std, so its rule's tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod pending_writes;
/// mac: which wrap changed under a recorded command segment, so a segment
/// re-resolves only the memory one of its own wraps moved
/// (`crate::metal::memory`'s `UNMAP_EPOCH` and `GROW_EPOCH`); plain std, so its
/// rules' tests run anywhere.
#[cfg(any(windows, test))]
pub(crate) mod epoch_rings;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
mod primitive;
// mac: a sampling profile of the process's threads (`MIX_PROFILE`).
pub mod profile;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod physical_runs;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
// mac: `MIX_RAY_PROBE=1`, the screen probes' ray activation's inputs and
// what the port bound for them; plain std, so its rules' tests run everywhere.
#[cfg(any(windows, test))]
mod ray_probe;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ray_skip;
#[cfg(any(windows, test))]
mod recent;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod release_copies;
// The capture format is plain std: read, and tested, everywhere.
pub mod replay;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
#[cfg(any(windows, test))]
mod copy_back_spans;
#[cfg(any(windows, test))]
mod snapshot_spans;
pub mod signature;
// mac: the serial path's clocks (`notes/serial-path-budget.md`), log only;
// plain std, so its tests run everywhere.
mod serial_clocks;
// mac: the lists' slot steps, counted, and `MIX_SLOT_STEPS` (`notes/slot-steps.md`).
#[cfg(any(windows, test))]
mod slot_steps;
// mac: a draw's buffer slot whose title address no wrap holds: bind the wrap,
// wrap the page the title has memory under, or read nothing; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod slot_miss;
// mac: what a draw's index or vertex range is missing, counted and named so a
// frame that draws a hole says which range went unbound
// (`MIX_METAL_GEOMETRY_PROBE=1`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod geometry_probe;
// from notmytempo: the copies into host copies, counted, and
// `MIX_NMT_COPIES` (`notes/prep-nmt-copies.md`); plain std, so its tests
// run everywhere.
#[cfg(any(windows, test))]
mod nmt_copies;
// from notmytempo: the texture refreshes and the eviction pass, split and
// paced (`MIX_NMT_TEX`, `notes/prep-nmt-tex.md`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_tex;
// from notmytempo: fewer guarded pages, and the title's write faults
// counted by what holds the page (`MIX_NMT_PAGES`,
// `notes/prep-nmt-pages.md`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_pages;
// mac: three cuts of the preparing at the cell (`MIX_PREP_FLUSH`,
// `MIX_PREP_NULLS`, `MIX_PREP_GATHER`, `notes/prep-cut.md`), and
// their line; plain std, so its tests run everywhere.
mod prep_cut;
mod mac_switches;
// mac (prep115): the read and write marks' switches (`MIX_READ_MARKS`,
// `MIX_WRITE_MARKS`) and the read marks the host sets; plain std, so
// its tests run everywhere.
#[cfg(any(windows, test))]
mod marks;
mod memory_kinds;
mod sync_census;
mod switch;
#[cfg(windows)]
mod tdr;
mod wait_probe;
// mac: the title's waits on a fence value, the GPU's idle gap between command
// buffers, and the CPU's present and flush waits (`MIX_METAL_WAIT_STATS`,
// `notes/unmap-deferred.md`); plain std, so its tests run everywhere.
mod waitstats;
// mac: commit a frame's work in pieces as it is encoded, so the GPU starts on
// the first part of a frame while the rest is encoded
// (`MIX_METAL_EARLY_COMMIT`); plain std, so its tests run everywhere.
mod metal_early;
// mac: which console addresses hold a cached copy of a title texture, in
// address order, so an aliasing barrier finds the copies it must drop by
// looking at the range rather than at every copy the cache holds; plain std, so
// its tests run everywhere.
#[cfg(any(windows, test))]
mod copy_index;
// mac: where a frame's dirty textures are detiled -- the submit worker or a
// thread of its own instead of the render thread (`MIX_METAL_ASYNC_UPLOAD`,
// `MIX_DETILE_EARLY`); plain std, so its tests run everywhere.
mod metal_async_upload;
// mac: what a frame's upload job (`w:detile`) spent its time on, by part:
// the walk, taking the dirty pages, detiling them, larp's fill; plain std, so
// its tests run everywhere.
mod upload_parts;
// mac: wait, per slot, for the title texture's memory a failed copy wanted, and
// wake the slot the frame it arrives (`MIX_METAL_STANDIN_FIX`); plain std,
// so its tests run everywhere.
mod standin_retry;
// mac: why a slot was left on a 1x1 stand-in, per slot and counted
// (`slots_stood_in_why`, `stuck_why`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod standin_why;
// mac: which programs' draws named a slot still standing in after the draw's
// make (`MIX_STANDIN_BY_PROGRAM`); plain std, so its tests run everywhere.
mod standin_by_program;
// mac: a dispatch that writes through a slot holding the port's stand-in
// writes into a dummy nothing reads (`MIX_UAV_STANDIN_FIX`, and the frame
// line's `uav_standins`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod uav_standin;
// mac: the conservative rasterization the title's rasterizer state asks for and
// Metal has not - the field, the line naming each pipeline that asks, and the
// switch that draws those triangles as their edges too
// (`MIX_CONSERVATIVE_EMULATE`); plain std, so its tests run everywhere.
mod conservative;
// mac: the lock words of the emulated 64-bit image atomics read back on the
// Metal path, and the hair's visibility pass run in an encoder of its own
// (`MIX_VISHAIR_PROBE`, `MIX_VISHAIR_FIX`); plain std, so its tests run
// everywhere.
mod vishair;
// mac: what the stencil plane of a depth-stencil texture the screen probes' ray
// activation reads holds, and the switch that binds that plane to a format-19
// view (`MIX_STENCIL_PROBE`, `MIX_STENCIL_VIEW`); plain std, so its
// rules' tests run everywhere.
#[cfg(any(windows, test))]
mod stencil_probe;
// mac: the site each thread is in, so a stall names the phase or the lock it
// happened in (`MIX_METAL_STALL_DIAGNOSTICS`); plain std, so its tests run
// everywhere.
mod stall_watch;
mod whole_changed;
mod hot_pages;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod texback;
// mac: the owner of a range of title memory, so a texture made for the owner
// before it is not served to the one after (`MIX_TEX_EPOCH`); plain std, so
// its rules' tests run everywhere.
#[cfg(any(windows, test))]
mod tex_epoch;
// mac: a texture miss that brought nothing the same way last time, answered
// without the write lock and without a second make (`resolve_neg`); plain std,
// so its rules' tests run everywhere.
#[cfg(any(windows, test))]
mod tex_neg;
// mac: which kinds of texture a sampled view is not served, so one run says
// where a surface's pixels come from (`MIX_SAMPLED_OFF`); plain std, so its
// rules' tests run everywhere.
mod sampled_off;
#[cfg(windows)]
mod texture;
// mac: stage 2's tile plan (`MIX_ALIAS_PHYSICAL`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod tile_plan;
#[cfg(windows)]
mod twin;
// mac: stage 2's verify mode (`MIX_ALIAS_PHYSICAL=verify`): the compare
// over the tile plan in plain std, so its tests run everywhere; the hooks on
// Windows.
#[cfg(any(windows, test))]
mod verify_plan;
// mac: title ranges carved out of aliasing for withheld writes
// (`MIX_WITHHELD_COPIES`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod carve_set;
// mac: stage 2's one-range rule (one GPU range per physical page while views
// reach it); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod one_range;
#[cfg(windows)]
mod alias_verify;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod widened;
// Whether the host opens heaps over process memory (ignored by default).
#[cfg(all(windows, test))]
mod inplace_probe;
// mac: whether a reserved buffer tiled from CPU-visible memory is that
// memory, and the nearest alternatives (ignored by default).
#[cfg(all(windows, test))]
mod tile_probe;

/// mac: the title's descriptor stores report the slots they write
/// (`MIX_HEAP_REPORTS`, `descriptor::reports`): what the launcher and
/// the import resolver need of it.
#[cfg(windows)]
pub mod heap_reports {
    pub use crate::descriptor::reports::{MARKS_LEN, Mode, hooked, import, marks_address, mode, wanted};
}

#[cfg(all(windows, feature = "diagnostics"))]
pub use copystat::CountingAlloc;
#[cfg(windows)]
pub use alias::{
    alias_region, committed as alias_committed, enabled as alias_buffers, unalias_region,
    uncommitted as alias_uncommitted,
};
// mac: in every build (`MIX_ALIAS_PHYSICAL=cpu`).
#[cfg(windows)]
pub use alias::{MetalPhysicalHeap, PhysicalHeap, metal_detach_view, metal_physical_heaps, physical_heap};
/// mac: the pages one XMem physical section may hold on Metal, so a section is
/// a Metal buffer the GPU's residency set can hold apart from the others
/// (`MIX_METAL_WRAP_BUDGET_MB`).
#[cfg(windows)]
pub use alias::section_pages as metal_physical_section_pages;

/// Registers a direct-mapped Metal physical-page reservation `[base, base + len)`
/// with the write watch so vetting needs no `VirtualQuery` syscalls.
#[cfg(windows)]
pub fn metal_physical_reserved(base: usize, len: usize) {
    watch::metal_physical_reserved(base, len);
}

/// Removes the direct-mapped Metal physical-page reservation starting at `base`.
#[cfg(windows)]
pub fn metal_physical_released(base: usize) {
    watch::metal_physical_released(base);
}
#[cfg(windows)]
pub use host::{MeshSupport, host_mesh_support, on_failure};
#[cfg(windows)]
pub use physical_runs::{
    mapped as physical_mapped, mapped_metal as physical_mapped_metal, unmapped as physical_unmapped,
};

/// Wraps committed title memory `[at, at + len)` for Metal (`MIX_GPU=metal`).
#[cfg(windows)]
pub fn title_memory_committed(at: usize, len: usize) {
    title_memory_committed_kind(at, len, 0x800, 3);
}

/// Wraps committed title memory `[at, at + len)` for Metal with its console
/// protection (`protect`) and XMem `flags` so CPU-only allocations can stay
/// lazily wrapped until the GPU actually touches them.
#[cfg(windows)]
pub fn title_memory_committed_kind(at: usize, len: usize, protect: u32, flags: u64) {
    if metal::on() && at != 0 {
        if len != 0 {
            watch::title_memory_remapped(at, len);
        }
        metal::memory::wrap_committed(at, len, protect, flags);
    }
}

/// Unwraps title memory `[at, at + len)` before it is freed or unmapped under Metal.
#[cfg(windows)]
pub fn metal_memory_unmapping(at: usize, len: usize) {
    if metal::on() && at != 0 {
        metal::memory::unmap_title_memory(at, len);
    }
}

/// Whether the GPU work queued before `token` (from
/// [`metal_memory_unmapping_physical`]) has finished.
#[cfg(windows)]
pub fn metal_token_finished(token: u64) -> bool {
    metal::queue::token_finished(token)
}

/// Defers the GPU wait when unmapping an XMem view backed by a `MetalPhysicalHeap`.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical(at: usize, len: usize) -> Option<u64> {
    if metal::on() && at != 0 {
        metal::memory::unwrap_deferred(at, len)
    } else {
        None
    }
}

/// Waits until the Metal GPU has finished `serial` (no-op when Metal is off).
#[cfg(windows)]
pub fn metal_wait_serial(serial: u64) {
    if metal::on() && serial != 0 {
        metal::memory::wait_for_serial(serial);
    }
}
// mac: stage 2's counts (`notes/alias-physical-design.md`, I0).
#[cfg(windows)]
pub use physical_runs::{
    counting as physical_counts, mapped_in as physical_mapped_in,
    pages_changed as physical_pages_changed, reserved as physical_reserved,
    section as physical_section, shown_changed as physical_shown_changed,
    shown_delta as physical_shown_delta, tally_call as physical_tally_call,
    view_remap_retried as physical_view_remap_retried,
};
// mac: stage 2's GPU side (`notes/alias-physical-design.md`, I3b).
#[cfg(windows)]
pub use alias_physical::{
    flush_now as alias_physical_flush_now, mapped as alias_physical_mapped,
    reserved as alias_physical_reserved, tile_at as alias_physical_tile_at,
    unmapped as alias_physical_unmapped,
};
#[cfg(windows)]
pub use physical_runs::gpu_mode as physical_gpu_mode;
// mac: `MIX_MEMORY_KINDS`.
pub use memory_kinds::{on as memory_kinds, region as memory_kind_region};
// from Hydra 68ab1499: `MIX_GPU_RO_SKIP`, fed by the title's console GPU
// page protection (`mix_hle::modules::xmem`).
pub use gpu_ro::{title_memory_gpu_freed, title_memory_gpu_readonly, title_memory_gpu_writable};
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, rosetta, stores_need_patching, title_memory_aliased,
    title_memory_remapped, writing as kernel_will_write,
};

/// mac: whether `[at, at + len)` is a read buffer of larp's streamed-texture
/// handles (`MIX_LARP_MIPS=1`): a storage request's destination that is
/// ours, not title memory.
#[cfg(windows)]
pub fn larp_read_buffer(at: usize, len: usize) -> bool {
    metal::larp_textures::is_read_buffer(at, len)
}

/// mac: a storage request into a read buffer of larp's handles has ended
/// (`ok`: it succeeded).
#[cfg(windows)]
pub fn larp_landed(at: usize, len: usize, ok: bool) {
    metal::larp_textures::landed(at, len, ok);
}

/// [`shader_cache::under_wine`], asked once: it looks `wine_get_version` up
/// in ntdll, which takes Wine's loader lock, and draws ask it per descriptor,
/// barrier and heap write. Not in `shader_cache`, whose bytes key the
/// translation caches.
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(shader_cache::under_wine)
}

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata()`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with
/// the lock held, and every other thread then waited on it for good (#50).
/// The shader cache read files this way on the pipeline workers.
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(windows)]
pub use mix_pipeline::make_dir;

/// The Metal bridge's ABI number is in two places, the caller's
/// (`metal::bridge::ABI`) and the library's (`tools/macos/metal-bridge.sh`,
/// `#define ABI`). The library refuses every call when they differ
/// (`init`'s `a->abi != ABI`), so a mismatch leaves the whole Metal port dead
/// and the only symptom is a run that never starts. Nothing can tie the two
/// together at build time, so they are compared here.
#[cfg(test)]
mod abi_tests {
    /// The number after `needle`, the rest of its line ignored.
    fn number_after(text: &str, needle: &str) -> u64 {
        let at = text.find(needle).unwrap_or_else(|| panic!("no `{needle}` in the file"));
        let rest = text[at + needle.len()..].trim_start();
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().unwrap_or_else(|_| panic!("no number after `{needle}`"))
    }

    #[test]
    fn the_bridge_and_its_caller_agree_on_the_abi() {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let caller = std::fs::read_to_string(format!("{manifest}/src/metal/bridge.rs")).unwrap();
        let library =
            std::fs::read_to_string(format!("{manifest}/../../tools/macos/metal-bridge.sh")).unwrap();
        assert_eq!(
            number_after(&caller, "const ABI: u64 ="),
            number_after(&library, "#define ABI"),
            "raise both together: the library fails every call until they agree"
        );
    }
}

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
    }
}
