//! mac: the native Metal backend, `MIX_GPU=metal`.
//!
//! Mix calls Metal directly through a Wine unix library ([`bridge`]),
//! bypassing D3D12/D3DMetal (`crate::host::host()` is `None`). Translated
//! DXIL shaders carry serialized RTS0 root signatures converted by Apple's
//! Metal shader converter (`libmetalirconverter`), title memory is wrapped
//! zero-copy via `MTLResidencySet` / shared `MTLHeap`s, and command lists
//! stream directly into Metal command buffers and `CAMetalLayer`.

mod bridge;
pub(crate) mod format;
pub(crate) mod memory;
pub(crate) mod pages;
pub(crate) mod queue;
pub(crate) mod stream;
pub(crate) mod texcache;
pub(crate) mod texture;
// mac: larp's streamed-texture handles' textures (`MIX_LARP_MIPS=1`).
pub(crate) mod larp_textures;
#[cfg(test)]
mod tests;

/// The room title memory keeps in the residency set ([`crate::metal_residency`]).
pub(crate) use crate::metal_residency as budget;

use crate::asyncq;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(all(test, mix_dxc_metal))]
use bridge::RegionArgs;
use bridge::{
    AliasableArgs, Bridge, Call, InitArgs, LayerArgs, NewBufferArgs, PipelineArgs, PresentArgs, ReleaseArgs,
    ResidentArgs, SubmitArgs, WaitArgs, WrapArgs,
};
pub(crate) use bridge::{
    DepthArgs, SamplerArgs, TEX_FLAG_ALIAS_POOL, TEX_FLAG_EXCLUSIVE, TEX_FLAG_RT_POOL, TextureArgs, VertexInput,
    ViewArgs, blend_word,
};
pub(crate) use stream::{Handle, Stream};
use crate::waitstats::GpuTotals;

/// Whether `MIX_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MIX_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("MIX_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}

/// The Metal device behind the bridge.
pub(crate) struct Metal {
    bridge: Bridge,
    presenting: Mutex<Presenting>,
}

/// The Metal backend, made on first use; `None` when the bridge or the
/// device is missing (said once, with why).
pub(crate) fn metal() -> Option<&'static Metal> {
    static METAL: OnceLock<Option<Metal>> = OnceLock::new();
    METAL
        .get_or_init(|| match make() {
            Ok(metal) => Some(metal),
            Err(e) => {
                tracing::error!("MIX_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
/// mac: the last serial the title's compute queue finished, when it runs on a
/// command queue of its own (`MIX_METAL_ASYNC_QUEUE=1`, [`crate::asyncq`]): its
/// serials are drawn from the same counter, so neither watermark implies the
/// other.
static COMPLETED_COMPUTE: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);
/// The GPU's idle time between one command buffer's end and the next one's
/// start, summed, and how many gaps that is (ns; the library adds them only
/// when `MIX_METAL_WAIT_STATS` asks, and hands 0 otherwise).
static GPU_GAP_NS: AtomicU64 = AtomicU64::new(0);
static GPU_GAPS: AtomicU64 = AtomicU64::new(0);
/// Those gaps split where the commit happened: the time command buffers were
/// committed after the previous one had drained, and how many; then the time
/// from a commit to the GPU starting it while it was still busy, and how many
/// (ns; the library adds them only when `MIX_METAL_WAIT_STATS` asks).
static GPU_LATE_NS: AtomicU64 = AtomicU64::new(0);
static GPU_LATES: AtomicU64 = AtomicU64::new(0);
static GPU_BUSY_DELAY_NS: AtomicU64 = AtomicU64::new(0);
static GPU_BUSY_DELAYS: AtomicU64 = AtomicU64::new(0);

/// Once a frame, on the present thread: the GPU's idle time since the last
/// call, and its split, go to the wait diagnostic (`crate::waitstats`).
pub(crate) fn wait_stats_frame(frame: u64) {
    static LAST: Mutex<GpuTotals> = Mutex::new(GpuTotals {
        gap_ns: 0,
        gaps: 0,
        late_ns: 0,
        late_count: 0,
        busy_delay_ns: 0,
        busy_count: 0,
    });
    let now = GpuTotals {
        gap_ns: GPU_GAP_NS.load(Ordering::Relaxed),
        gaps: GPU_GAPS.load(Ordering::Relaxed),
        late_ns: GPU_LATE_NS.load(Ordering::Relaxed),
        late_count: GPU_LATES.load(Ordering::Relaxed),
        busy_delay_ns: GPU_BUSY_DELAY_NS.load(Ordering::Relaxed),
        busy_count: GPU_BUSY_DELAYS.load(Ordering::Relaxed),
    };
    let since = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let since = now.since(*last);
        *last = now;
        since
    };
    crate::waitstats::frame(frame, since);
}

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    // Where the library records each command buffer's GPU interval, for the
    // union beside `gpu_ms` in the frame summary.
    let (intervals, interval_count, interval_slots) = crate::gpu_span::pointers();
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        completion_compute: COMPLETED_COMPUTE.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        gap_ns: if crate::waitstats::on() { GPU_GAP_NS.as_ptr() as u64 } else { 0 },
        gaps: if crate::waitstats::on() { GPU_GAPS.as_ptr() as u64 } else { 0 },
        late_ns: if crate::waitstats::on() { GPU_LATE_NS.as_ptr() as u64 } else { 0 },
        late_count: if crate::waitstats::on() { GPU_LATES.as_ptr() as u64 } else { 0 },
        busy_delay_ns: if crate::waitstats::on() { GPU_BUSY_DELAY_NS.as_ptr() as u64 } else { 0 },
        busy_delay_count: if crate::waitstats::on() { GPU_BUSY_DELAYS.as_ptr() as u64 } else { 0 },
        intervals,
        interval_count,
        interval_slots,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        physical_memory: 0,
        // mac: the library samples its encoders' GPU time, and this names the
        // programs it goes to (`MIX_GPU_PASS_STATS`).
        pass_stats: u64::from(crate::pass_stats::on()),
        name: [0; 64],
        err: [0; 128],
    };
    // SAFETY: the entry's struct.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(bridge::text(&init.err));
    }
    // The cost of one call into the library, for the rule of one call per
    // submission, present or batch and never one per draw.
    let calls = 10_000u32;
    let start = Instant::now();
    for _ in 0..calls {
        bridge.nop();
    }
    let call_ns = start.elapsed().as_nanos() as u64 / u64::from(calls);
    tracing::info!(
        device = bridge::text(&init.name),
        max_buffer_gib = init.max_buffer as f64 / f64::from(1u32 << 30),
        working_set_gib = init.working_set as f64 / f64::from(1u32 << 30),
        physical_gib = init.physical_memory as f64 / f64::from(1u32 << 30),
        unified = init.unified != 0,
        argument_buffer_samplers = init.max_samplers,
        call_ns,
        "Metal device ready through the bridge"
    );
    budget::announce(init.physical_memory, init.working_set);
    crate::pipeline::note_skips();
    crate::pipeline::no_depth_write::note();
    crate::ambient::announce();
    crate::ray_skip::announce();
    crate::alpha_light::announce();
    crate::exposure_rate::announce();
    crate::texback::announce();
    Ok(Metal { bridge, presenting: Mutex::new(Presenting::default()) })
}

/// A compute pipeline: its handle and thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputePipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// A render pipeline: its handle and, for a mesh pipeline, its programs'
/// thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderPipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// The programs before a render pipeline's fragment program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Program<'a> {
    Vertex(&'a [u8]),
    Mesh(&'a [u8]),
    /// A vertex program feeding a geometry program (triangles in), through
    /// the shader converter's emulation; the pipeline's `threads` are its
    /// [`stream::GeometrySizes`].
    Geometry { vertex: &'a [u8], geometry: &'a [u8] },
}

/// What a render pipeline is made of besides its programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTargets {
    /// `MTLPixelFormat` per target (0: none), depth and stencil formats.
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: bool,
    /// [`blend_word`] per target.
    pub(crate) blend: [u64; 8],
    /// A vertex pipeline's `MTLPrimitiveTopologyClass`.
    pub(crate) topology: u64,
}

/// Memory wrapped as a Metal buffer: its handle and GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
}

/// A shared, untracked Metal buffer allocated for backing physical pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedBuffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
}

/// What the GPU residency set holds (`MIX_METAL_WRAP_BUDGET_MB`): its
/// bytes and allocations, and the device's allocated bytes and working set.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Residency {
    pub(crate) bytes: u64,
    /// What the set holds, by the library's own count of it.
    pub(crate) members: u64,
    pub(crate) allocations: u64,
    /// Adds the library's allocation cap refused.
    pub(crate) refused: u64,
    /// Removals skipped because the set did not hold the allocation.
    pub(crate) skipped: u64,
    pub(crate) allocated: u64,
    pub(crate) working_set: u64,
    /// What the set holds by kind: heaps and how much of them their textures
    /// use, textures of their own, buffers of their own.
    pub(crate) heap_bytes: u64,
    pub(crate) heap_used: u64,
    pub(crate) heaps: u64,
    pub(crate) tex_bytes: u64,
    pub(crate) textures: u64,
    pub(crate) buf_bytes: u64,
    pub(crate) buffers: u64,
    /// The bytes the per-submission scratch rings hold: buffers of the device
    /// the set does not hold (`MIX_METAL_SCRATCH_MB`).
    pub(crate) scratch_bytes: u64,
    /// The heap pools, allocated and used (staging buffers, streamed copies,
    /// render targets, aliasable transient render targets).
    pub(crate) staging_bytes: u64,
    pub(crate) staging_used: u64,
    pub(crate) copy_heap_bytes: u64,
    pub(crate) copy_heap_used: u64,
    pub(crate) rt_heap_bytes: u64,
    pub(crate) rt_heap_used: u64,
    pub(crate) alias_rt_bytes: u64,
    pub(crate) alias_rt_used: u64,
    /// Live allocations explicitly evicted from the residency set.
    pub(crate) evicted_bytes: u64,
}

impl Residency {
    fn of(a: &bridge::ResidentArgs) -> Residency {
        Residency {
            bytes: a.bytes,
            members: a.members,
            allocations: a.allocations,
            refused: a.refused,
            skipped: a.skipped,
            allocated: a.allocated,
            working_set: a.working_set,
            heap_bytes: a.heap_bytes,
            heap_used: a.heap_used,
            heaps: a.heaps,
            tex_bytes: a.tex_bytes,
            textures: a.textures,
            buf_bytes: a.buf_bytes,
            buffers: a.buffers,
            scratch_bytes: a.scratch_bytes,
            staging_bytes: a.staging_bytes,
            staging_used: a.staging_used,
            copy_heap_bytes: a.copy_heap_bytes,
            copy_heap_used: a.copy_heap_used,
            rt_heap_bytes: a.rt_heap_bytes,
            rt_heap_used: a.rt_heap_used,
            alias_rt_bytes: a.alias_rt_bytes,
            alias_rt_used: a.alias_rt_used,
            evicted_bytes: a.evicted_bytes,
        }
    }
}

/// A texture or sampler: its handle and the resource id heap entries hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
}

impl Metal {
    /// Wraps `len` bytes of our memory at `va` (both page-aligned) as a Metal
    /// buffer, with no copy; resident until released.
    pub(crate) fn wrap(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// Allocates a shared, untracked Metal buffer of `len` zeroed bytes,
    /// resident until released (directly or via its owning heap).
    pub(crate) fn new_buffer(&self, len: usize) -> Option<SharedBuffer> {
        self.buffer(len, false)
    }

    /// [`Metal::new_buffer`] of a buffer of its own, not a suballocation of a
    /// pooled heap: the only kind the GPU's residency set can hold apart from
    /// the others (`crate::metal_residency`).
    pub(crate) fn new_buffer_exclusive(&self, len: usize) -> Option<SharedBuffer> {
        self.buffer(len, true)
    }

    fn buffer(&self, len: usize, exclusive: bool) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, exclusive: u64::from(exclusive), ..Default::default() };
        // SAFETY: the entry's struct.
        let status = unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        if a.ok == 0 || a.cpu == 0 {
            tracing::warn!(len, exclusive, status, ok = a.ok, cpu = a.cpu, "metal: new_buffer failed");
            return None;
        }
        Some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// Keeps the allocations behind `handles` in the GPU residency set (`on`)
    /// or takes them out, reporting the set's bytes and allocations.
    pub(crate) fn residents(&self, handles: &[Handle], on: bool) -> Residency {
        let mut a = ResidentArgs {
            handles: handles.as_ptr() as u64,
            count: handles.len() as u64,
            on: u64::from(on),
            ..Default::default()
        };
        // SAFETY: the entry's struct; the handles are live allocations and
        // the slice outlives the call.
        unsafe { self.bridge.call(Call::Resident, &mut a) };
        Residency::of(&a)
    }

    /// [`Metal::residents`] of one allocation.
    pub(crate) fn resident(&self, handle: Handle, on: bool) -> Residency {
        self.residents(&[handle], on)
    }

    /// The residency set's totals, and the device's, without changing them.
    pub(crate) fn residency(&self) -> Residency {
        let mut a = ResidentArgs::default();
        // SAFETY: the entry reads no addresses.
        unsafe { self.bridge.call(Call::Resident, &mut a) };
        Residency::of(&a)
    }

    /// Releases a handle the library handed out.
    pub(crate) fn release(&self, handle: Handle) {
        let mut a = ReleaseArgs { handle };
        // SAFETY: the entry's struct; the handle is no longer used.
        unsafe { self.bridge.call(Call::Release, &mut a) };
    }

    /// Flushes binary archive entries produced by a standalone pipeline prebuild.
    pub(crate) fn flush_archives(&self) {
        self.bridge.flush_archives();
    }

    /// Marks a heap-backed resource aliasable (`[r makeAliasable]`) so its
    /// heap bytes can be reused immediately by subsequent allocations on the
    /// same `MTLHeap`.
    pub(crate) fn make_aliasable(&self, handle: Handle) -> bool {
        if handle == 0 {
            return false;
        }
        let mut a = AliasableArgs { handle, ok: 0 };
        // SAFETY: the entry's struct; caller ensures no future submission uses `handle`.
        unsafe { self.bridge.call(Call::MakeAliasable, &mut a) };
        a.ok != 0
    }

    /// A compute pipeline from a DXIL container that carries its root
    /// signature.
    pub(crate) fn compute_pipeline(&self, dxil: &[u8]) -> Result<ComputePipeline, String> {
        let mut a = PipelineArgs {
            kind: 0,
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, "metal: compute pipeline");
        Ok(ComputePipeline { handle: a.handle, threads: a.threads })
    }

    /// A render pipeline from a vertex (or, with `mesh`, a mesh) program and
    /// an optional fragment program, each a DXIL container that carries its
    /// own root signature.
    pub(crate) fn render_pipeline(
        &self,
        first: Program<'_>,
        fragment: Option<&[u8]>,
        targets: &RenderTargets,
        inputs: &[VertexInput],
    ) -> Result<RenderPipeline, String> {
        let mut input = [VertexInput::default(); 16];
        for (to, from) in input.iter_mut().zip(inputs) {
            *to = *from;
        }
        let (kind, first, geometry) = match first {
            Program::Vertex(v) => (1, v, None),
            Program::Mesh(m) => (2, m, None),
            Program::Geometry { vertex, geometry } => (3, vertex, Some(geometry)),
        };
        let mesh = kind == 2;
        let mut a = bridge::GraphicsArgs {
            kind,
            first: first.as_ptr() as u64,
            first_len: first.len() as u64,
            geometry: geometry.map_or(0, |g| g.as_ptr() as u64),
            geometry_len: geometry.map_or(0, |g| g.len() as u64),
            fragment: fragment.map_or(0, |f| f.as_ptr() as u64),
            fragment_len: fragment.map_or(0, |f| f.len() as u64),
            colors: targets.colors,
            depth: targets.depth,
            stencil: targets.stencil,
            samples: targets.samples,
            alpha_to_coverage: u64::from(targets.alpha_to_coverage),
            topology: targets.topology,
            blend: targets.blend,
            inputs: inputs.len().min(16) as u64,
            input,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; the containers outlive the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, mesh, "metal: render pipeline");
        Ok(RenderPipeline { handle: a.handle, threads: a.threads })
    }

    /// A depth-stencil state.
    pub(crate) fn depth_state(&self, mut desc: DepthArgs) -> Option<Handle> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Depth, &mut desc) };
        (desc.ok != 0).then_some(desc.handle)
    }

    /// Encodes `stream` into one command buffer and commits it; the serial
    /// [`Metal::completed`] reaches when the GPU has finished it, or the
    /// word where decoding stopped. `queue` is the class of the title queue
    /// the work came from ([`asyncq`]).
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        self.submit_on(stream, asyncq::MAIN, asyncq::NO_EDGE)
    }

    /// [`Metal::submit`] of `queue`'s work (the class of the title queue it
    /// came from, [`asyncq`]): what `MIX_METAL_ASYNC_QUEUE=1` may give a
    /// command queue of its own.
    pub(crate) fn submit_on(&self, stream: &mut Stream, queue: u8, wait: (u8, u64)) -> Result<u64, u64> {
        let words = stream.sealed();
        // Which encoders this buffer may start without waiting for the one
        // before them (`MIX_METAL_ENCODER_FENCES=deps`, `crate::encfence`).
        crate::encfence::annotate(words);
        let mut a = SubmitArgs {
            stream: words.as_ptr() as u64,
            words: words.len() as u64,
            queue: u64::from(queue),
            wait_queue: u64::from(wait.0),
            wait_serial: wait.1,
            ..Default::default()
        };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since. `queue` is the class of the title
    /// queue it came from.
    pub(crate) fn submit_words(&self, words: &[u64], queue: u8, wait: (u8, u64)) -> Result<u64, u64> {
        let mut a = SubmitArgs {
            stream: words.as_ptr() as u64,
            words: words.len() as u64,
            queue: u64::from(queue),
            wait_queue: u64::from(wait.0),
            wait_serial: wait.1,
            ..Default::default()
        };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// Reserves a command buffer slot on the Metal queue in strict FIFO order
    /// (`[cb enqueue]` + `++last_serial`) for parallel lock-free encoding via
    /// [`Metal::submit_words_enqueued`].
    pub(crate) fn begin_submit(&self) -> Option<(u64, u64)> {
        self.begin_submit_on(asyncq::MAIN, asyncq::NO_EDGE)
    }

    /// [`Metal::begin_submit`] of `queue`'s work ([`Metal::submit_on`]).
    pub(crate) fn begin_submit_on(&self, queue: u8, wait: (u8, u64)) -> Option<(u64, u64)> {
        let mut a = bridge::BeginSubmitArgs {
            queue: u64::from(queue),
            wait_queue: u64::from(wait.0),
            wait_serial: wait.1,
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BeginSubmit, &mut a) };
        (a.ok != 0 && a.handle != 0).then_some((a.handle, a.serial))
    }

    /// Encodes `words` into a pre-enqueued command buffer from
    /// [`Metal::begin_submit`] without holding `submit_lock`, and commits it.
    pub(crate) fn submit_words_enqueued(&self, words: &[u64], cb_handle: u64, serial: u64) -> Result<u64, u64> {
        self.submit_words_enqueued_on(words, cb_handle, serial, asyncq::MAIN, asyncq::NO_EDGE)
    }

    /// [`Metal::submit_words_enqueued`] of `queue`'s work
    /// ([`Metal::submit_on`]).
    pub(crate) fn submit_words_enqueued_on(
        &self,
        words: &[u64],
        cb_handle: u64,
        serial: u64,
        queue: u8,
        wait: (u8, u64),
    ) -> Result<u64, u64> {
        let mut a = SubmitArgs {
            stream: words.as_ptr() as u64,
            words: words.len() as u64,
            serial,
            cb_handle,
            queue: u64::from(queue),
            wait_queue: u64::from(wait.0),
            wait_serial: wait.1,
            ..Default::default()
        };
        // SAFETY: the words and the argument bytes they point at outlive the call;
        // `cb_handle` is consumed by `submit`.
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (one atomic load).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire)
    }

    /// What each class of the title's queue finished, by [`crate::asyncq`]'s
    /// classes: the main queue's watermark, then the compute queue's. With the
    /// compute queue on the one command queue both are the same serial
    /// ([`asyncq::settled`]).
    pub(crate) fn finished(&self) -> [u64; crate::asyncq::CLASSES] {
        [COMPLETED.load(Ordering::Acquire), COMPLETED_COMPUTE.load(Ordering::Acquire)]
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` or `timeout` passed; the
    /// last serial finished.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        self.wait_on(serial, asyncq::MAIN, timeout)
    }

    /// [`Metal::wait`] of a serial committed to `queue`'s class: each class has
    /// its own completion event (`crate::asyncq`).
    pub(crate) fn wait_on(&self, serial: u64, queue: u8, timeout: Duration) -> u64 {
        let mut a = WaitArgs {
            serial,
            timeout_ms: timeout.as_millis() as u64,
            done: 0,
            queue: u64::from(queue),
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Wait, &mut a) };
        a.done
    }

    /// A texture, resident until released.
    pub(crate) fn texture(&self, desc: TextureArgs) -> Option<Object> {
        self.texture_sized(desc).map(|(object, _)| object)
    }

    /// [`Metal::texture`], with the allocation's size in bytes.
    pub(crate) fn texture_sized(&self, mut desc: TextureArgs) -> Option<(Object, u64)> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some((Object { handle: desc.handle, resource_id: desc.resource_id }, desc.bytes))
    }

    /// A view of a texture (another format, type, levels, slices or
    /// channel order).
    /// A typed buffer view: `width` texels of Metal pixel format `format`
    /// (`bytes` each) over buffer `buffer` from byte `offset` (16-byte
    /// aligned).
    pub(crate) fn buffer_view(&self, buffer: Handle, offset: u64, width: u64, format: u64, bytes: u64) -> Option<Object> {
        let mut a = bridge::BufferViewArgs { buffer, offset, width, format, bytes_per_texel: bytes, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BufferView, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    /// A zero-copy 2D linear texture backed directly by wrapped buffer `buffer`
    /// at byte `offset` with `row_bytes` stride.
    // Named as the texture's description names them, as the other Metal calls are.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_texture(
        &self,
        buffer: Handle,
        offset: u64,
        width: u64,
        height: u64,
        row_bytes: u64,
        format: u64,
        usage: u64,
    ) -> Option<Object> {
        let mut a = bridge::LinearTextureArgs {
            buffer,
            offset,
            width,
            height,
            row_bytes,
            format,
            usage,
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::LinearTexture, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    pub(crate) fn texture_view(&self, mut desc: ViewArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::View, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A sampler that heaps can hold.
    pub(crate) fn sampler(&self, mut desc: SamplerArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Sampler, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// Copies a 2D region of level 0, slice 0 of a shared texture from
    /// (`upload`) or into `memory`, rows `row_bytes` apart, on the CPU.
    #[cfg(all(test, mix_dxc_metal))]
    pub(crate) fn texture_region(&self, texture: Handle, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        let mut a = RegionArgs {
            texture,
            write: u64::from(upload),
            width: u64::from(size.0),
            height: u64::from(size.1),
            depth: 1,
            memory: memory as u64,
            row_bytes: row_bytes as u64,
            image_bytes: (row_bytes * size.1 as usize) as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `memory` holds the region's rows.
        unsafe { self.bridge.call(Call::Region, &mut a) };
    }
}

pub(crate) fn present_trace_threshold() -> Option<Duration> {
    static TRACE_MS: OnceLock<Option<Duration>> = OnceLock::new();
    *TRACE_MS.get_or_init(|| {
        let ms = std::env::var("MIX_METAL_TRACE_PRESENT_MS").ok()?.parse::<u64>().ok()?;
        (ms != 0).then(|| Duration::from_millis(ms))
    })
}

/// CPU timestamps for one present request, only collected when tracing is on.
pub(super) struct PresentTiming {
    requested: Instant,
    ready: Instant,
    queued: Instant,
    started: Instant,
}

impl PresentTiming {
    fn new(requested: Instant) -> Self {
        let ready = Instant::now();
        Self { requested, ready, queued: ready, started: ready }
    }

    fn queue(&mut self) {
        self.queued = Instant::now();
    }

    fn start(&mut self) {
        self.started = Instant::now();
    }
}

/// The window's layer and what presenting cost.
#[derive(Default)]
struct Presenting {
    /// The window, once it has a layer.
    window: Option<usize>,
    /// When the next try for a layer may come, after a failed one.
    retry: Option<Instant>,
    failures: u32,
    /// Since the last report: frames, CPU in our call, and the first frame's time.
    frames: u64,
    cpu_ns: u64,
    since: Option<Instant>,
    size: (u64, u64),
    /// Intervals between successful Metal present submissions.
    last_present: Option<Instant>,
    /// Rolling HUD per-frame timing deltas (updated every ~4 frames).
    hud_frames: u64,
    hud_gpu_ns: u64,
    hud_phase_ns: [u64; 6],
    hud_cpu_ns: u64,
    hud_us: [u64; 7],
    last_request: Option<Instant>,
    present_gaps: Vec<Duration>,
    queue_phase_ns: [u64; 6],
    gpu_phase_ns: u64,
    /// What the last five-second report cost the present, which `report_ms` on
    /// the frame line prints: the report is the one part of the present path
    /// that no other field measures, so a run of `MIX_RAMLINE_BESIDE` has
    /// to know its size before deciding whether the lines move too.
    last_report_ns: u64,
}

impl Presenting {
    fn trace_gap(
        &mut self, gap: Duration, threshold: Duration, now: Instant, args: &PresentArgs,
        timing: Option<PresentTiming>,
    ) {
        let queue_ns = queue::phase_ns(false);
        let gpu_ns = GPU_NS.load(Ordering::Relaxed);
        if let Some(timing) = timing {
            let previous = self.last_request.replace(timing.requested);
            if gap >= threshold {
                let dt = |end: Instant, start: Instant| end.saturating_duration_since(start).as_secs_f64() * 1e3;
                tracing::info!(frame = args.frame,
                    request_gap_ms = format_args!("{:.2}", previous.map_or(0.0, |start| dt(timing.requested, start))),
                    caller_ms = format_args!("{:.2}", dt(timing.ready, timing.requested)),
                    enqueue_ms = format_args!("{:.2}", dt(timing.queued, timing.ready)),
                    submit_queue_ms = format_args!("{:.2}", dt(timing.started, timing.queued)),
                    worker_ms = format_args!("{:.2}", dt(now, timing.started)),
                    request_to_present_ms = format_args!("{:.2}", dt(now, timing.requested)),
                    drawable_wait_ms = format_args!("{:.2}", args.waited_ns as f64 / 1e6),
                    refit = args.refit != 0, "metal slow present delivery");
            }
        }
        if gap >= threshold {
            let ms = |ns: u64| ns as f64 / 1e6;
            let [upload, complete, sync, pump, encode, reap] =
                std::array::from_fn(|i| queue_ns[i].saturating_sub(self.queue_phase_ns[i]));
            // CPU timer deltas can overlap, and the GPU timer advances on completion.
            tracing::info!(frame = args.frame, gap_ms = format_args!("{:.2}", gap.as_secs_f64() * 1e3),
                upload_ms = format_args!("{:.2}", ms(upload)),
                complete_ms = format_args!("{:.2}", ms(complete)),
                sync_ms = format_args!("{:.2}", ms(sync)),
                pump_ms = format_args!("{:.2}", ms(pump)),
                encode_ms = format_args!("{:.2}", ms(encode)),
                reap_ms = format_args!("{:.2}", ms(reap)),
                completed_gpu_ms = format_args!("{:.2}", ms(gpu_ns.saturating_sub(self.gpu_phase_ns))),
                present_ms = format_args!("{:.2}", ms(args.cpu_ns)), refit = args.refit != 0, "metal slow present interval");
        }
        self.queue_phase_ns = queue_ns;
        self.gpu_phase_ns = gpu_ns;
    }

    fn report_gaps(&mut self, frame: u64) {
        let samples = self.present_gaps.len();
        if samples == 0 {
            return;
        }
        self.present_gaps.sort_unstable();
        let percentile_ms = |percentile: usize| {
            let rank = (samples * percentile).div_ceil(100);
            self.present_gaps[rank - 1].as_secs_f64() * 1e3
        };
        let over_100_ms = samples - self.present_gaps.partition_point(|gap| *gap <= Duration::from_millis(100));
        tracing::info!(frame, samples, over_100_ms,
            p50_ms = format_args!("{:.1}", percentile_ms(50)),
            p95_ms = format_args!("{:.1}", percentile_ms(95)),
            max_ms = format_args!("{:.1}", percentile_ms(100)),
            "metal present intervals");
        self.present_gaps.clear();
    }
}

/// How often the frame line is written.
const REPORT: Duration = Duration::from_secs(5);
/// Frames between checks that the drawable still has the window's size.
pub(crate) const REFIT: u64 = 30;
/// Tries for a layer before presenting stops for the run.
const TRIES: u32 = 20;

/// Every title frame's time (present to present), for the frame line.
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
static HAS_LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAYER_HWND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_WINDOW_RECT: Mutex<Option<[i32; 4]>> = Mutex::new(None);

impl Metal {
    /// Whether the window's Metal layer has already been attached.
    pub(crate) fn has_layer(&self) -> bool {
        HAS_LAYER.load(Ordering::Acquire)
    }

    /// True when the attached window moved or resized since the last refit
    /// (cheap Win32 query; avoids periodic synchronous AppKit `on_main_thread`
    /// stalls every `REFIT` frames when the window is stationary).
    pub(crate) fn window_changed(&self) -> bool {
        let hwnd = LAYER_HWND.load(Ordering::Acquire);
        if hwnd == 0 {
            return true;
        }
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the live window handle recorded in `find_layer`.
        let ok = unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindowRect(
                windows::Win32::Foundation::HWND(hwnd as *mut std::ffi::c_void),
                &mut rect,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        let cur = [rect.left, rect.top, rect.right, rect.bottom];
        let mut last = LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner());
        if *last == Some(cur) {
            false
        } else {
            *last = Some(cur);
            true
        }
    }

    /// Shows title frame `frame`, whose shown plane is `size` (width,
    /// height) when known, in Mix's window.
    pub(super) fn present(
        &self, frame: u64, size: Option<(u32, u32)>, texture: Handle, overlay: Handle, refit: bool,
        timing: Option<PresentTiming>,
    ) {
        let mut p = self.presenting.lock().unwrap_or_else(|e| e.into_inner());
        if p.window.is_none() && !self.find_layer(&mut p, size) {
            return;
        }
        HAS_LAYER.store(true, Ordering::Release);
        if p.frames >= p.hud_frames + 4 || (p.frames > p.hud_frames && p.hud_us[0] == 0) {
            let df = (p.frames - p.hud_frames).max(1);
            let cur_gpu = GPU_NS.load(Ordering::Relaxed);
            let cur_phase = queue::phase_ns(false); // [upload, complete, sync, pump, encode, reap]
            let d_gpu = cur_gpu.saturating_sub(p.hud_gpu_ns) / df / 1000;
            let d_up = cur_phase[0].saturating_sub(p.hud_phase_ns[0]) / df / 1000;
            let d_sync = cur_phase[2].saturating_sub(p.hud_phase_ns[2]) / df / 1000;
            let d_pump = cur_phase[3].saturating_sub(p.hud_phase_ns[3]) / df / 1000;
            let d_enc = cur_phase[4].saturating_sub(p.hud_phase_ns[4]) / df / 1000;
            let d_reap = cur_phase[5].saturating_sub(p.hud_phase_ns[5]) / df / 1000;
            let d_pres = p.cpu_ns.saturating_sub(p.hud_cpu_ns) / df / 1000;
            // Smooth with 65/35 EMA so the HUD numbers are crisp and readable.
            let ema = |old: u64, new: u64| if old == 0 { new } else { (old * 65 + new * 35) / 100 };
            p.hud_us = [
                ema(p.hud_us[0], d_gpu),
                ema(p.hud_us[1], d_enc),
                ema(p.hud_us[2], d_sync),
                ema(p.hud_us[3], d_up),
                ema(p.hud_us[4], d_pump),
                ema(p.hud_us[5], d_reap),
                ema(p.hud_us[6], d_pres),
            ];
            p.hud_frames = p.frames;
            p.hud_gpu_ns = cur_gpu;
            p.hud_phase_ns = cur_phase;
            p.hud_cpu_ns = p.cpu_ns;
        }
        let mut args = PresentArgs {
            frame,
            refit: u64::from(refit),
            texture,
            overlay,
            hud_gpu_us: p.hud_us[0],
            hud_enc_us: p.hud_us[1],
            hud_sync_us: p.hud_us[2],
            hud_up_us: p.hud_us[3],
            hud_pump_us: p.hud_us[4],
            hud_reap_us: p.hud_us[5],
            hud_pres_us: p.hud_us[6],
            hud_budget_mb: budget::settings().map_or(0, |s| s.budget >> 20),
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Present, &mut args) };
        let now = Instant::now();
        let since = *p.since.get_or_insert(now);
        p.frames += 1;
        p.cpu_ns += args.cpu_ns;
        if args.ok != 0 {
            p.size = (args.width, args.height);
            static STATS: OnceLock<bool> = OnceLock::new();
            let stats = *STATS.get_or_init(|| crate::switch::on("MIX_METAL_STATS"));
            let threshold = present_trace_threshold();
            if stats || threshold.is_some() {
                if let Some(last) = p.last_present.replace(now) {
                    let gap = now - last;
                    if stats {
                        p.present_gaps.push(gap);
                    }
                    if let Some(threshold) = threshold {
                        p.trace_gap(gap, threshold, now, &args, timing);
                    }
                } else if threshold.is_some() {
                    p.last_request = timing.map(|t| t.requested);
                    p.queue_phase_ns = queue::phase_ns(false);
                    p.gpu_phase_ns = GPU_NS.load(Ordering::Relaxed);
                }
            }
        }
        let elapsed = now - since;
        if elapsed >= REPORT {
            let report_at = Instant::now();
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            // The same time as the intervals under it: `gpu_ms` is a sum, so
            // buffers that ran at once are in it twice (`crate::gpu_span`).
            let span = crate::gpu_span::drain();
            let [upload_ns, complete_ns, sync_ns, pump_ns, encode_ns, reap_ns] = queue::phase_ns(true);
            let upload_ms = upload_ns as f64 / 1e6 / frames;
            // The detile `MIX_METAL_ASYNC_UPLOAD=1` and
            // `MIX_DETILE_EARLY=1` moved off the render thread:
            // `upload_ms` above plus this is what it used to be.
            let upload_job_ms = queue::upload_job_ns(true) as f64 / 1e6 / frames;
            // What is left of that detile on the submit worker's own path: the
            // wait for the detile thread under `MIX_DETILE_EARLY=1`, the
            // whole detile when the worker makes it itself. It is 0 without
            // either switch, because then the detile never reaches the worker
            // (it is the render thread's, `upload_ms` above).
            let detile_wait_ms = queue::detile_wait_ns(true) as f64 / 1e6 / frames;
            // What that job spent its time on, by part: the walk over the viewed
            // textures, taking their dirty pages, detiling them, and larp's fill
            // (`crate::upload_parts`). `upload_job_ms` less their sum is the
            // rest of it -- the detiling of bytes is the third of the four and
            // is 0.12 ms a frame, so the first two and the fourth are what a
            // change to the job's cost has to be measured against.
            let upload_parts = crate::upload_parts::line(frames);
            p.queue_phase_ns = [0; 6];
            p.gpu_phase_ns = 0;
            let complete_ms = complete_ns as f64 / 1e6 / frames;
            let sync_ms = sync_ns as f64 / 1e6 / frames;
            let pump_ms = pump_ns as f64 / 1e6 / frames;
            let encode_ms = encode_ns as f64 / 1e6 / frames;
            let reap_ms = reap_ns as f64 / 1e6 / frames;
            // Command buffers the submit worker committed, and the segments they
            // encoded: the A/B row for `MIX_METAL_MERGE_BUFFERS`.
            let (buffers, buffer_segments) = queue::buffer_counts(true);
            let buffers_per_frame = buffers as f64 / frames;
            let segments_per_buffer = buffer_segments as f64 / buffers.max(1) as f64;
            // mac: what the wrap table refused and what it could not find,
            // not only what it holds: the list drops a draw whose vertex or
            // index buffer no wrap covers, and this is what it saw.
            // mac: and the pages it wrapped on demand for a draw's buffer slot,
            // where no wrap held the address and the title had the memory
            // there (`crate::slot_miss`).
            let (bytes, wraps, wraps_refused, past_wrap, no_wrap, no_wrap_at_zero, on_demand) = memory::counts();
            let (managed, taken, taken_mib, back_in) = budget::counts();
            let named_kept = budget::slot_kept();
            // mac: the geometry probe's totals (`MIX_METAL_GEOMETRY_PROBE=1`),
            // 0 in a run that is not asking.
            let (geometry_unnamed, geometry_no_wrap) = {
                let (unnamed, no_wrap, _named) = crate::geometry_probe::counts();
                (unnamed, no_wrap)
            };
            let (textures_live, textures_unused, textures_out) = texture::cache_bytes();
            let textures_all = textures_live + textures_unused + textures_out;
            let (refused, refused_spare, refused_needed) = texture::refused_copies();
            let (targets, targets_bytes) = texture::targets();
            let remade = texture::remade();
            let (remade_freed, targets_deduped, targets_deferred, targets_forgotten) = texture::target_stats();
            let (alias_evicts, targets_idle_evicted) = texture::alias_stats();
            let (depth_twins, depth_twins_bytes) = texture::depth_twins();
            let tc = texcache::stats();
            // What the frame's upload budget took, and what it turned away
            // (`MIX_METAL_UPLOAD_MB`).
            let (up_held, up_taken) = crate::metal_upload::take_counts();
            let targets_deferred_slots = crate::descriptor::metal::deferred_target_slots();
            // mac: slots a draw found without a new picture - the one it kept
            // (`MIX_METAL_KEEP_STALE`) or a 1x1 stand-in over zeros, and
            // that count broken up by why the picture could not be made
            // (`slots_stood_in_why`).
            let (slots_kept_stale, slots_stood_in, slots_stood_in_why) =
                crate::descriptor::metal::stale_stats();
            // mac: presents whose maintenance went to `mix-ramline`, and
            // presents that found one still going there and were skipped
            // (`MIX_RAMLINE_BESIDE=1`).
            let ramline = crate::metal_ramline::counts();
            // mac: and of those kept, what the window kept them for
            // (`MIX_GHOST_FIX`): `slots_kept_same` is a slot whose picture
            // is the texture its view now names (the case the keep was written
            // for), `slots_refused_other` a slot rebound to another texture
            // whose picture is therefore not kept — the slots this rule
            // changes.
            let (slots_kept_same, slots_refused_other) = crate::descriptor::metal::kept_stats();
            // mac: of those, the stand-ins a draw actually named, and the ones
            // its make did not repair - what is on screen, where
            // `slots_stood_in` is mostly heap entries no draw reads.
            let (slots_stood_in_sampled, slots_stood_in_sampled_stuck) =
                crate::descriptor::metal::sampled_stand_in_stats();
            // mac: and of those stuck, which reason left the slot on its
            // stand-in (`stuck_why`): a null record (`null`, which D3D12 reads
            // as zeros too) apart from a named texture whose memory was not
            // there (`make_failed`), so what is left is the content the frame
            // is missing.
            let stuck_why = crate::standin_why::stuck_stats();
            // mac: and of the slots those draws named, the ones whose stand-in
            // is by design (a raw or structured buffer view's, whose data the
            // shader reads by address), which are counted here rather than as
            // content missing: `slots_stood_in_sampled + buffer_by_design` is
            // what `slots_stood_in_sampled` counted before this rule.
            let buffer_by_design = crate::descriptor::metal::buffer_by_design_stats();
            // mac: and which programs named those stuck stand-ins, so a run
            // says what the frame is missing and not only how much
            // (`MIX_STANDIN_BY_PROGRAM`): every program the tally keeps,
            // since the ones past the top four are most of the count.
            let stand_in_stuck_by_program =
                crate::standin_by_program::by_program_line(crate::standin_by_program::KEPT);
            // mac: and how many draws each program ran this window, so a run
            // says whether a program draws at all (`MIX_DRAWS_BY_PROGRAM`).
            let draws_by_program = crate::standin_by_program::draws_line(6);
            // mac: and how many dispatches each compute program ran, the passes
            // the draws line cannot name (`MIX_DISPATCHES_BY_PROGRAM`), and
            // the ones the switch named by hash, `0` for one that did not run.
            let dispatches_by_program = crate::standin_by_program::dispatches_line(6);
            let dispatches_named = crate::standin_by_program::dispatches_named_line();
            // mac: and the reads that named a slot holding a picture its bind
            // kept (`MIX_METAL_KEEP_STALE`), by program: `same` when that
            // picture is of the memory the slot's record names, `other` when
            // it is another texture's — what D3D12's null view would have read
            // as zeros. One run then says whether a program reads another
            // texture's picture (`crate::keep_stale`).
            let kept_stale_by_program = crate::keep_stale::by_program_line(crate::keep_stale::KEPT);
            // mac: of the makes that brought nothing, the ones whose record
            // names a title texture at all (the only ones a retry can repair,
            // `MIX_METAL_STANDIN_FIX`), and that retry's ask/landed/dropped
            // counts.
            let make_failed_why = crate::descriptor::metal::make_failed_stats();
            let standin_retries = crate::descriptor::metal::standin_retry_stats();
            // mac: and what the `resolve` site's misses did — the ones a kept
            // answer took (`resolve_neg=<answered>/<asked>`, misses answered
            // without the write lock and the make, of the misses that made
            // nothing), how many answers are held, and the records answered
            // without a key at all (`resolve_null`, whose descriptor names no
            // texture).
            let (neg_answered, neg_asked, neg_held, resolve_miss) = texture::neg_counts();
            let resolve_null = texture::take_null_fast();
            // mac: and what a stage stored through a slot holding the port's
            // stand-in, by program (`crate::uav_standin`): a formatted store
            // through such a slot goes into the dummy, and whatever reads the
            // buffer reads the title's own — a silence, where a sampled
            // stand-in is at least a visible one. Always counted, so a run says
            // whether any program does it, not only the one asked about
            // (`MIX_UAV_STANDIN_FIX` is the fix).
            let (uav_standins, uav_standins_by_program) = crate::uav_standin::take();
            // mac: and which door each one took (`uav_standins_why`), which is
            // what says whether the count is a hole: a slot whose record names
            // no texture (`null`) is one D3D12 drops the stores of too, where a
            // named one whose make brought nothing (`make_failed`) is not.
            let uav_standins_why = crate::uav_standin::doors();
            // mac: and why a writable view could not be made, which says
            // whether a later frame can repair it (`no_memory`) or nothing can
            // without a different rule (`unaligned`, `format`, `block`,
            // `refused`).
            let uav_view_refusals = crate::uav_standin::refusals();
            // mac: and the slots a heap woke because the memory their view
            // needed has arrived (`MIX_METAL_STANDIN_FIX`), which is the
            // wake that replaces a retry that asked nothing.
            let standin_woken = crate::descriptor::metal::standin_woken_stats();
            // mac: and the slots the same fix is waiting for, and the frames it
            // could not ask for them (a refusal or no room in the cache), so a
            // window that woke nothing says which of the three it was: nothing
            // queued, nothing wakeable, or nothing asked.
            let (standin_queued, standin_refused_room) = crate::descriptor::metal::standin_queue_stats();
            let set = self.residency();
            let (shadows, shadows_bytes, shadow_blocks_bytes) = crate::descriptor::metal::shadow_stats();
            let device_budget = budget::settings().map_or(0, |s| s.budget);
            let (page_windows, pages_unnamed) = pages::counts();
            let (wraps_unnamed, wraps_unnamed_bytes, wraps_renamed, residency_candidates) = memory::eviction_counts();
            // What the device holds that is not a wrap (which the budget
            // counts) nor a copy of the title's textures: the scratch rings,
            // the heaps (their whole allocations, however little is used),
            // textures and buffers of their own. `outside_mib` is what the set
            // does not hold at all (broken down into explicitly evicted live
            // allocations, scratch rings, and driver/pipeline/drawable memory).
            let other_mib = set.allocated.saturating_sub(managed).saturating_sub(textures_all) >> 20;
            let outside_mib = set.allocated.saturating_sub(set.bytes) >> 20;
            let evicted_mib = set.evicted_bytes >> 20;
            let outside_other_mib =
                outside_mib.saturating_sub(evicted_mib).saturating_sub(set.scratch_bytes >> 20);
            // Which mips the copies' views can reach (one pass over the
            // copies, as `low_detail` makes).
            let mips = texture::mipswap::census();
            crate::descriptor::reports::log(frames);
            crate::texback::log(frames);
            // mac: which way one surface comes to show another resource's
            // picture (`MIX_ALIAS_BLAME`).
            crate::alias_blame::log(frames);
            // mac: the owner of a range of title memory, and the textures made
            // for the one before it (`MIX_TEX_EPOCH`).
            crate::tex_epoch::log(frames);
            // mac: what the screen probes' ray activation reads, and what the
            // port bound for it, once a window (`MIX_RAY_PROBE`).
            crate::ray_probe::report(frames);
            // mac: and what the stencil plane of a depth-stencil slot it reads
            // holds, once a window (`MIX_STENCIL_PROBE`).
            crate::stencil_probe::report(frames);
            // mac: the indirect light stand-in's passes, when they run here
            // (`MIX_AMBIENT=estimate`, or a plain on value under metal).
            crate::ambient_estimate::log(frames);
            // mac: how much of the window's wall clock a frame spent inside
            // `pipeline::make::wait`, and how many pipelines were still queued
            // (`pipeline_queue`, `pipeline_wait_ms`, `pipeline_wait_frame_ms`):
            // the numbers that say whether a cold cache is waiting for
            // pipelines or for something else.
            let (waited_us, waited_frame_us) = crate::pipeline::wait_times();
            let waited_ms = waited_us as f64 / 1e3 / frames;
            let waited_frame_ms = waited_frame_us as f64 / 1e3;
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                gpu_ms = format_args!("{gpu_ms:.1}"),
                gpu_busy_ms = format_args!("{:.1}", span.busy_ns as f64 / 1e6 / frames),
                gpu_busy_spans = span.spans,
                gpu_longest_ms = format_args!("{:.2}", span.longest_ns as f64 / 1e6),
                gpu_intervals_lost = span.lost,
                upload_ms = format_args!("{upload_ms:.1}"),
                upload_job_ms = format_args!("{upload_job_ms:.1}"),
                detile_wait_ms = format_args!("{detile_wait_ms:.2}"),
                upload_parts_ms = format_args!("[{upload_parts}]"),
                sync_ms = format_args!("{sync_ms:.1}"),
                pump_ms = format_args!("{pump_ms:.1}"),
                encode_ms = format_args!("{encode_ms:.1}"),
                buffers = format_args!("{buffers_per_frame:.1}"),
                segs_per_buffer = format_args!("{segments_per_buffer:.0}"),
                reap_ms = format_args!("{reap_ms:.1}"),
                complete_ms = format_args!("{complete_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
                // mac: how many presents `MIX_RAMLINE_BESIDE=1` handed the
                // maintenance of to `mix-ramline` and how many it skipped,
                // since the run began: what tells whether the switch is
                // dropping presents it cannot keep up with.
                ramline_runs = ramline.0,
                ramline_skips = ramline.1,
                // mac: what the whole of this report, all of its lines and the
                // counters they take, cost the present the last time it ran.
                report_ms = format_args!("{:.2}", p.last_report_ns as f64 / 1e6),
                drawable = format_args!("{}x{}", p.size.0, p.size.1),
                wrapped_mib = bytes >> 20,
                wraps,
                page_windows,
                pages_unnamed_mib = pages_unnamed >> 20,
                residency_candidates,
                wraps_unnamed,
                wraps_unnamed_mib = wraps_unnamed_bytes >> 20,
                wraps_renamed,
                resident_mib = set.bytes >> 20,
                resident_allocs = set.allocations,
                resident_members = set.members,
                refused_adds = set.refused,
                skipped_removals = set.skipped,
                managed_mib = managed >> 20,
                taken_out = taken,
                taken_out_mib = taken_mib >> 20,
                taken_back_in = back_in,
                // mac: how many allocations a sweep kept in the residency set
                // because a live view heap's slot names them
                // (`MIX_METAL_KEEP_NAMED_RESIDENT`): the proof line that the
                // rule is what kept the geometry this run.
                named_kept,
                // mac: the geometry probe's two totals, since the run began
                // (`MIX_METAL_GEOMETRY_PROBE=1`, off): the ranges a draw bound
                // whose pages no page table names, and those no wrap holds.
                // Named, with their program, at most a few a window
                // (`crate::geometry_probe`).
                geometry_unnamed,
                geometry_no_wrap,
                textures_mib = (textures_live + textures_unused + textures_out) >> 20,
                textures_unused_mib = textures_unused >> 20,
                textures_out_mib = textures_out >> 20,
                textures_refused = refused,
                textures_refused_spare = refused_spare,
                textures_refused_needed = refused_needed,
                textures_refused_one_mip = texture::refused_one_mip(),
                textures_low = texture::low_detail().0,
                textures_low_mib = texture::low_detail().1 >> 20,
                textures_low_made = texture::low_copies_made().0,
                textures_upgraded = texture::low_copies_made().1,
                // mac: what the copy cache did in this window, and `None`
                // unless `MIX_TEXCACHE_STATS=1`: `[lookups, misses,
                // copies made, made MiB, copies freed, detiled MiB, detiling
                // ms]`. A lookup that found its copy is `lookups - misses`.
                copy_stats = ?crate::texcache_stats::take(),
                zc_linear = texture::zero_copy_linear_count(),
                up_cnt = ?texture::take_upload_counts(),
                tex_verify = ?texture::verify::counts(),
                tex_upload_fails = ?texture::verify::upload_fails(),
                tex_mip_spare = ?mips.spare,
                tex_mip_wanted = ?mips.wanted,
                tex_low_whole = ?mips.low_whole,
                tex_mip_swap = ?texture::mipswap::counts(),
                tex_viewed_made = ?texture::viewedmips::made_counts(),
                tex_viewed_raise = ?texture::viewedmips::raise_counts(),
                tex_viewed_gpu = ?texture::viewedmips::gpu_counts(),
                tex_viewed_lacking = ?texture::viewedmips::lacking(),
                tex_slot_audit = ?crate::descriptor::metal::audit_textures(),
                up_held,
                up_taken_mib = up_taken >> 20,
                texcache_hits = tc.hits,
                texcache_misses = tc.misses,
                texcache_writes = tc.writes,
                texcache_evicts = tc.evicts,
                texcache_stale = tc.stale,
                texcache_mib = tc.disk_bytes >> 20,
                texcache_hit_mib = tc.hit_bytes >> 20,
                targets = targets,
                targets_mib = targets_bytes >> 20,
                depth_twins,
                depth_twins_mib = depth_twins_bytes >> 20,
                alias_evicts,
                targets_idle_evicted,
                remade = remade.0,
                remade_mib = remade.1 >> 20,
                remade_freed,
                targets_deduped,
                targets_deferred,
                targets_deferred_slots,
                slots_kept_stale,
                slots_kept_same,
                slots_refused_other,
                slots_stood_in,
                slots_stood_in_why = ?slots_stood_in_why,
                slots_stood_in_sampled,
                slots_stood_in_sampled_stuck,
                stuck_why = ?stuck_why,
                buffer_by_design,
                uav_standins,
                uav_standins_by_program = ?uav_standins_by_program,
                uav_standins_why = ?uav_standins_why,
                uav_view_refusals = ?uav_view_refusals,
                make_failed_why = ?make_failed_why,
                standin_retries = ?standin_retries,
                standin_woken,
                standin_queued,
                standin_refused_room,
                resolve_neg = format_args!("{neg_answered}/{neg_asked}"),
                resolve_neg_held = neg_held,
                resolve_miss,
                resolve_null,
                targets_forgotten,
                device_mib = set.allocated >> 20,
                device_budget_mib = device_budget >> 20,
                device_unspent_mib = device_budget.saturating_sub(set.allocated) >> 20,
                working_set_mib = set.working_set >> 20,
                outside_mib,
                evicted_mib,
                outside_other_mib,
                other_mib,
                scratch_mib = set.scratch_bytes >> 20,
                heaps_mib = set.heap_bytes >> 20,
                heaps_used_mib = set.heap_used >> 20,
                heaps = set.heaps,
                staging_heap_mib = set.staging_bytes >> 20,
                staging_heap_used_mib = set.staging_used >> 20,
                copy_heap_mib = set.copy_heap_bytes >> 20,
                copy_heap_used_mib = set.copy_heap_used >> 20,
                rt_heap_mib = set.rt_heap_bytes >> 20,
                rt_heap_used_mib = set.rt_heap_used >> 20,
                alias_rt_heap_mib = set.alias_rt_bytes >> 20,
                alias_rt_heap_used_mib = set.alias_rt_used >> 20,
                own_textures_mib = set.tex_bytes >> 20,
                own_textures = set.textures,
                own_buffers_mib = set.buf_bytes >> 20,
                own_buffers = set.buffers,
                placed_shapes = crate::descriptor::placed_shape_count(),
                shadows,
                shadows_mib = shadows_bytes >> 20,
                shadow_blocks_mib = shadow_blocks_bytes >> 20,
                pipelines = ?crate::pipeline::metal::made(),
                pipeline_queue = crate::pipeline::waiting(),
                pipeline_wait_ms = format_args!("{waited_ms:.1}"),
                pipeline_wait_frame_ms = format_args!("{waited_frame_ms:.1}"),
                gpu_errors = self.errors(),
                completed = self.completed(),
                "metal frame summary"
            );
            // mac: which path made the shadows alive (leak diagnosis).
            let [unwrapped, widened, unaligned] = crate::descriptor::metal::shadow_made();
            let released = crate::descriptor::metal::shadow_released();
            tracing::info!(frame, unwrapped, widened, unaligned, released, "metal shadows made");
            // from Hydra 68ab1499: what `MIX_GPU_RO_SKIP` left out of the
            // shader write declarations and what `MIX_GPU_RO_CHECK` saw.
            match crate::gpu_ro::report(frames).as_str() {
                "" => {}
                gpu_ro => tracing::info!("metal frame summary gpu-ro{gpu_ro}"),
            }
            // mac: the draws and dispatches the list dropped and why, and the
            // title memory the GPU could not be given (`crate::dropstat`).
            match crate::dropstat::report(frames, (wraps_refused, past_wrap, no_wrap, no_wrap_at_zero, on_demand)).as_str() {
                "" => {}
                drops => tracing::info!("metal frame summary{drops}"),
            }
            // mac: which shader programs the window's GPU time went to
            // (`MIX_GPU_PASS_STATS`); one pull of the library's samples.
            if crate::pass_stats::on() {
                self.report_pass_stats(frames);
            }
            // mac: where the window's CPU time went, by the sites each thread
            // is marked in (`MIX_PERF_STATS`): what `stall_watch` totals as
            // the marks drop, per site and per kind of thread.
            crate::stall_watch::report(frames);
            // mac: what the window's command buffers were cut by — which pump
            // gave each piece and what it left held (`queue::Cut`), the census
            // the line above's `buffers=` and the bridge's `cbs=` are read
            // against.
            queue::report_cuts(frame, frames);
            // mac: what each of the title's queues submitted and what crossed
            // between them (`MIX_METAL_STATS=1`, `metal::asyncq`): the numbers
            // a second Metal command queue would be traded against.
            crate::asyncq::report(frame, frames);
            // mac: the programs the window's `slots_stood_in_sampled_stuck`
            // is made of (`MIX_STANDIN_BY_PROGRAM`): a draw named a slot
            // holding a stand-in and its own make did not repair it, so this
            // is the content the frame is missing, by program.
            if crate::standin_by_program::on() {
                tracing::info!(
                    frame,
                    programs = ?stand_in_stuck_by_program,
                    "metal stand-in stuck by program"
                );
            }
            // mac: what the window drew, by program (`MIX_DRAWS_BY_PROGRAM`).
            if crate::standin_by_program::draws_on() {
                tracing::info!(frame, programs = ?draws_by_program, "metal draws by program");
            }
            // mac: what the window dispatched, by program
            // (`MIX_DISPATCHES_BY_PROGRAM`), and the programs the switch
            // named whatever their count.
            if crate::standin_by_program::dispatches_on() {
                if crate::standin_by_program::watched().is_empty() {
                    tracing::info!(frame, programs = ?dispatches_by_program, "metal dispatches by program");
                } else {
                    tracing::info!(
                        frame,
                        programs = ?dispatches_named,
                        "metal dispatches of the programs named"
                    );
                }
            }
            // mac: what the window's reads named a kept picture through, by
            // program (`MIX_STANDIN_BY_PROGRAM`): `<program>:<same>/<other>`
            // from the most reads.
            if crate::keep_stale::count_on() {
                tracing::info!(
                    frame,
                    programs = ?kept_stale_by_program,
                    "metal kept stale by program"
                );
            }
            // mac: the lock words of the emulated 64-bit image atomics as the
            // Metal path's own buffer holds them, and the passes `MIX_VISHAIR_FIX`
            // ran in an encoder of their own (`MIX_VISHAIR_PROBE`).
            crate::vishair::report(frame);
            p.report_gaps(frame);
            p.last_report_ns = report_at.elapsed().as_nanos() as u64;
            (p.frames, p.cpu_ns, p.since) = (0, 0, Some(now));
            p.hud_frames = 0;
            p.hud_gpu_ns = 0;
            p.hud_phase_ns = [0; 6];
            p.hud_cpu_ns = 0;
        }
    }

    /// Pulls the window's GPU time per pipeline handle from the library and
    /// prints the programs it went to (`MIX_GPU_PASS_STATS`).
    fn report_pass_stats(&self, frames: f64) {
        let mut words = vec![0u64; 3 * crate::pass_stats::SLOTS];
        let mut a = bridge::PassStatsArgs {
            buffer: words.as_mut_ptr() as u64,
            capacity: crate::pass_stats::SLOTS as u64,
            count: 0,
            lost: 0,
            unattributed: 0,
            ns_per_tick: 0,
            ok: 0,
            err: [0; 128],
        };
        // SAFETY: the entry's struct, and the words it packs the triples into.
        unsafe { self.bridge.call(Call::PassStats, &mut a) };
        if a.ok == 0 {
            static WARNED: OnceLock<()> = OnceLock::new();
            if WARNED.set(()).is_ok() {
                tracing::warn!(
                    error = bridge::text(&a.err),
                    "MIX_GPU_PASS_STATS: the library has no encoder samples"
                );
            }
            return;
        }
        let count = (a.count as usize).min(crate::pass_stats::SLOTS);
        let mut samples: Vec<[u64; 3]> = Vec::with_capacity(count);
        for triple in words[..3 * count].chunks(3) {
            samples.push([triple[0], triple[1], triple[2]]);
        }
        crate::pass_stats::report(&samples, frames, f64::from_bits(a.ns_per_tick), a.lost, a.unattributed);
    }

    /// Puts a Metal layer on the title's window, or on a window of ours
    /// (the plane's size, else 1280x720). False while there is none yet.
    fn find_layer(&self, p: &mut Presenting, size: Option<(u32, u32)>) -> bool {
        let now = Instant::now();
        if p.failures >= TRIES || p.retry.is_some_and(|at| now < at) {
            return false;
        }
        let (width, height) = size.unwrap_or((1280, 720));
        let hwnd = match crate::host::title_window() {
            Some(hwnd) => hwnd,
            None => match crate::host::window(width, height) {
                Ok(hwnd) => hwnd,
                Err(e) => {
                    p.failures = TRIES;
                    tracing::error!(error = %e, "metal: no window to present to");
                    return false;
                }
            },
        };
        let mut args = LayerArgs { hwnd: hwnd.0 as usize as u64, ok: 0, width: 0, height: 0, err: [0; 128] };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Layer, &mut args) };
        if args.ok == 0 {
            p.failures += 1;
            p.retry = Some(now + Duration::from_millis(250));
            tracing::warn!(tries = p.failures, "metal: no layer on the window yet: {}", bridge::text(&args.err));
            return false;
        }
        tracing::info!(width = args.width, height = args.height, "metal: presenting through the window's Metal layer");
        p.window = Some(hwnd.0 as usize);
        LAYER_HWND.store(hwnd.0 as usize, Ordering::Release);
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the window we just attached to.
        if unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowRect(hwnd, &mut rect) }.is_ok() {
            *LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner()) =
                Some([rect.left, rect.top, rect.right, rect.bottom]);
        }
        true
    }
}
