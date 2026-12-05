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

// mac: `VICTORY_AB`, one switch flipped while the game runs; plain std,
// so its tests run everywhere.
mod ab;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod ambient_estimate;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_estimate_set;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_set;
#[cfg(windows)]
mod alias;
// mac: `VICTORY_ALPHA_LIGHT=0|<scale>`, off by default.
#[cfg(windows)]
mod alpha_light;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alpha_light_set;
// mac: stage 2's GPU side (`VICTORY_ALIAS_PHYSICAL=gpu`).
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
// mac: larp's streamed-texture handles (`VICTORY_LARP_MIPS`).
pub mod larp_mips;
#[cfg(windows)]
pub mod larp_layer;
// mac: larp's allocator of streamed memory (`VICTORY_LARP_MIPS=1`).
#[cfg(windows)]
pub mod larp_pager;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(any(windows, test))]
mod caption;
#[cfg(any(windows, test))]
mod census_fast;
#[cfg(any(windows, test))]
mod census_maps;
#[cfg(windows)]
mod composite;
// mac: `VICTORY_DOF_SKIP=1`, off by default.
#[cfg(windows)]
mod dof_skip;
#[cfg(windows)]
mod compute;
pub mod console;
// mac: `VICTORY_COPY_BACK_RACE_COUNT=1`, a count only; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod copy_back_race;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// mac: `VICTORY_DEPTH_TOUCH_LOG=1`, log only.
mod depth_touch;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
// mac: `VICTORY_MASK_COUNT=1`, log only.
mod mask_count;
// mac: `VICTORY_RENDER_SIZE_LOG=1`, log only; plain std, so its tests run
// everywhere.
mod render_size;
// mac: `VICTORY_EXPOSURE_REALTIME`; plain std, so its tests run everywhere.
mod exposure_rate;
#[cfg(windows)]
pub mod external;
pub mod fence;
// mac: plain std, so its tests run everywhere.
#[cfg(windows)]
mod heap_worker;
#[cfg(any(windows, test))]
mod flights;
// mac: `VICTORY_FLICKER_WATCH`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod flicker;
// mac: `VICTORY_PLACED_AT_ONCE=read`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod placed_read;
pub mod frame;
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
// mac: float clear values for integer render targets (D3D11.3 5.2.3.1);
// plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod int_clear;
pub mod list;
#[cfg(all(windows, test))]
mod list_bench;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
pub(crate) mod metal;
/// mac: how much of the title's memory stays in the GPU's reach
/// (`crate::metal`'s residency set); plain std, so its rules' tests run
/// anywhere.
pub(crate) mod metal_residency;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
mod primitive;
// mac: a sampling profile of the process's threads (`VICTORY_PROFILE`).
pub mod profile;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod physical_runs;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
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
// mac: the lists' slot steps, counted, and `VICTORY_SLOT_STEPS` (`notes/slot-steps.md`).
#[cfg(any(windows, test))]
mod slot_steps;
// from notmytempo: the copies into host copies, counted, and
// `VICTORY_NMT_COPIES` (`notes/prep-nmt-copies.md`); plain std, so its tests
// run everywhere.
#[cfg(any(windows, test))]
mod nmt_copies;
// from notmytempo: the texture refreshes and the eviction pass, split and
// paced (`VICTORY_NMT_TEX`, `notes/prep-nmt-tex.md`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_tex;
// from notmytempo: fewer guarded pages, and the title's write faults
// counted by what holds the page (`VICTORY_NMT_PAGES`,
// `notes/prep-nmt-pages.md`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_pages;
// mac: three cuts of the preparing at the cell (`VICTORY_PREP_FLUSH`,
// `VICTORY_PREP_NULLS`, `VICTORY_PREP_GATHER`, `notes/prep-cut.md`), and
// their line; plain std, so its tests run everywhere.
mod prep_cut;
mod mac_switches;
// mac (prep115): the read and write marks' switches (`VICTORY_READ_MARKS`,
// `VICTORY_WRITE_MARKS`) and the read marks the host sets; plain std, so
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
// buffers, and the CPU's present and flush waits (`VICTORY_METAL_WAIT_STATS`,
// `notes/unmap-deferred.md`); plain std, so its tests run everywhere.
mod waitstats;
mod whole_changed;
mod hot_pages;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod texback;
#[cfg(windows)]
mod texture;
// mac: stage 2's tile plan (`VICTORY_ALIAS_PHYSICAL`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod tile_plan;
#[cfg(windows)]
mod twin;
// mac: stage 2's verify mode (`VICTORY_ALIAS_PHYSICAL=verify`): the compare
// over the tile plan in plain std, so its tests run everywhere; the hooks on
// Windows.
#[cfg(any(windows, test))]
mod verify_plan;
// mac: title ranges carved out of aliasing for withheld writes
// (`VICTORY_WITHHELD_COPIES`); plain std, so its tests run everywhere.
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
/// (`VICTORY_HEAP_REPORTS`, `descriptor::reports`): what the launcher and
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
// mac: in every build (`VICTORY_ALIAS_PHYSICAL=cpu`).
#[cfg(windows)]
pub use alias::{MetalPhysicalHeap, PhysicalHeap, metal_detach_view, metal_physical_heaps, physical_heap};
/// mac: the pages one XMem physical section may hold on Metal, so a section is
/// a Metal buffer the GPU's residency set can hold apart from the others
/// (`VICTORY_METAL_WRAP_BUDGET_MB`).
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

/// Wraps committed title memory `[at, at + len)` for Metal (`VICTORY_GPU=metal`).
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
// mac: `VICTORY_MEMORY_KINDS`.
pub use memory_kinds::{on as memory_kinds, region as memory_kind_region};
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, rosetta, stores_need_patching, title_memory_aliased,
    title_memory_remapped, writing as kernel_will_write,
};

/// mac: whether `[at, at + len)` is a read buffer of larp's streamed-texture
/// handles (`VICTORY_LARP_MIPS=1`): a storage request's destination that is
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
pub use victory_pipeline::make_dir;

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
