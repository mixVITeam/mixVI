//! mac: the native Metal backend, `VICTORY_GPU=metal`.
//!
//! VIctory calls Metal directly through a Wine unix library ([`bridge`]),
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
// mac: larp's streamed-texture handles' textures (`VICTORY_LARP_MIPS=1`).
pub(crate) mod larp_textures;
#[cfg(test)]
mod tests;

/// The room title memory keeps in the residency set ([`crate::metal_residency`]).
pub(crate) use crate::metal_residency as budget;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(all(test, victory_dxc_metal))]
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

/// Whether `VICTORY_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("VICTORY_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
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
                tracing::error!("VICTORY_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        physical_memory: 0,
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

/// What the GPU residency set holds (`VICTORY_METAL_WRAP_BUDGET_MB`): its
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
    /// the set does not hold (`VICTORY_METAL_SCRATCH_MB`).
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
    /// word where decoding stopped.
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        let words = stream.sealed();
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since.
    pub(crate) fn submit_words(&self, words: &[u64]) -> Result<u64, u64> {
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (one atomic load).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire)
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` or `timeout` passed; the
    /// last serial finished.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        let mut a = WaitArgs { serial, timeout_ms: timeout.as_millis() as u64, done: 0 };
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
    #[cfg(all(test, victory_dxc_metal))]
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
        let ms = std::env::var("VICTORY_METAL_TRACE_PRESENT_MS").ok()?.parse::<u64>().ok()?;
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
    hud_us: [u64; 6],
    last_request: Option<Instant>,
    present_gaps: Vec<Duration>,
    queue_phase_ns: [u64; 6],
    gpu_phase_ns: u64,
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
    /// height) when known, in VIctory's window.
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
                ema(p.hud_us[4], d_reap),
                ema(p.hud_us[5], d_pres),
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
            hud_reap_us: p.hud_us[4],
            hud_pres_us: p.hud_us[5],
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
            let stats = *STATS.get_or_init(|| crate::switch::on("VICTORY_METAL_STATS"));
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
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            let [upload_ns, complete_ns, sync_ns, pump_ns, encode_ns, reap_ns] = queue::phase_ns(true);
            let upload_ms = upload_ns as f64 / 1e6 / frames;
            p.queue_phase_ns = [0; 6];
            p.gpu_phase_ns = 0;
            let complete_ms = complete_ns as f64 / 1e6 / frames;
            let sync_ms = sync_ns as f64 / 1e6 / frames;
            let pump_ms = pump_ns as f64 / 1e6 / frames;
            let encode_ms = encode_ns as f64 / 1e6 / frames;
            let reap_ms = reap_ns as f64 / 1e6 / frames;
            // Command buffers the submit worker committed, and the segments they
            // encoded: the A/B row for `VICTORY_METAL_MERGE_BUFFERS`.
            let (buffers, buffer_segments) = queue::buffer_counts(true);
            let buffers_per_frame = buffers as f64 / frames;
            let segments_per_buffer = buffer_segments as f64 / buffers.max(1) as f64;
            let (bytes, wraps, ..) = memory::counts();
            let (managed, taken, taken_mib, back_in) = budget::counts();
            let (textures_live, textures_unused, textures_out) = texture::cache_bytes();
            let textures_all = textures_live + textures_unused + textures_out;
            let (refused, refused_spare, refused_needed) = texture::refused_copies();
            let (targets, targets_bytes) = texture::targets();
            let remade = texture::remade();
            let (remade_freed, targets_deduped, targets_deferred, targets_forgotten) = texture::target_stats();
            let (alias_evicts, targets_idle_evicted) = texture::alias_stats();
            let (depth_twins, depth_twins_bytes) = texture::depth_twins();
            let tc = texcache::stats();
            let targets_deferred_slots = crate::descriptor::metal::deferred_target_slots();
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
            // mac: the indirect light stand-in's passes, when they run here
            // (`VICTORY_AMBIENT=estimate`, or a plain on value under metal).
            crate::ambient_estimate::log(frames);
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                gpu_ms = format_args!("{gpu_ms:.1}"),
                upload_ms = format_args!("{upload_ms:.1}"),
                sync_ms = format_args!("{sync_ms:.1}"),
                pump_ms = format_args!("{pump_ms:.1}"),
                encode_ms = format_args!("{encode_ms:.1}"),
                buffers = format_args!("{buffers_per_frame:.1}"),
                segs_per_buffer = format_args!("{segments_per_buffer:.0}"),
                reap_ms = format_args!("{reap_ms:.1}"),
                complete_ms = format_args!("{complete_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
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
                shadows,
                shadows_mib = shadows_bytes >> 20,
                shadow_blocks_mib = shadow_blocks_bytes >> 20,
                pipelines = ?crate::pipeline::metal::made(),
                gpu_errors = self.errors(),
                completed = self.completed(),
                "metal frame summary"
            );
            p.report_gaps(frame);
            (p.frames, p.cpu_ns, p.since) = (0, 0, Some(now));
            p.hud_frames = 0;
            p.hud_gpu_ns = 0;
            p.hud_phase_ns = [0; 6];
            p.hud_cpu_ns = 0;
        }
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
