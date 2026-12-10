//! mac: the calls into `mix_metal.so`, the unix side of the Metal
//! backend (built with the stub DLL by tools/macos/metal-bridge.sh).
//!
//! Wine loads the stub `mix_metal.dll` as a builtin DLL and binds the
//! library to it, when the library's folder is on `WINEDLLPATH`. The stub
//! has to be found first: by its full path in `MIX_METAL_DLL`, else
//! beside mix.exe (Wine does not search `WINEDLLPATH` for a builtin it
//! is asked for by name). `NtQueryVirtualMemory` with class 1000 gives the
//! library's handle, and ntdll's `__wine_unix_call(handle, code, args)`
//! runs entry `code` of its `__wine_unix_call_funcs` with `args`.
//!
//! The argument structs below hold only 64-bit words and byte arrays, so
//! Win64 and SysV lay them out alike. They must match the library's; [`ABI`]
//! is checked at [`Call::Init`].

use std::ffi::c_void;

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

/// The library's version of the entries, structs and stream commands;
/// raised with any change (tools/macos/metal-bridge.sh has the same).
pub(crate) const ABI: u64 = 28;

/// Pool flag bits packed in [`TextureArgs::exclusive`].
pub(crate) const TEX_FLAG_EXCLUSIVE: u64 = 1;
pub(crate) const TEX_FLAG_RT_POOL: u64 = 2;
pub(crate) const TEX_FLAG_ALIAS_POOL: u64 = 4;
pub(crate) const TEX_FLAG_LOW_MIP_POOL: u64 = 8;

/// The library's entries, by their index in `__wine_unix_call_funcs`.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Call {
    Init = 0,
    Nop = 1,
    Layer = 2,
    Present = 3,
    Wrap = 4,
    Release = 5,
    Pipeline = 6,
    Submit = 7,
    Wait = 8,
    Texture = 9,
    Sampler = 10,
    #[cfg(all(test, mix_dxc_metal))]
    Region = 11,
    Graphics = 12,
    Depth = 13,
    View = 14,
    BufferView = 15,
    NewBuffer = 16,
    Resident = 17,
    MakeAliasable = 18,
    LinearTexture = 19,
    FlushArchives = 20,
    /// The window's GPU time per pipeline handle (`MIX_GPU_PASS_STATS`).
    PassStats = 21,
    BeginSubmit = 22,
    /// One frame's MetalFX temporal upscaling, from the title's FidelityFX
    /// dispatch (`MIX_METALFX=temporal`); kept for that frame's
    /// [`Call::Present`], which runs it.
    MetalFxTemporal = 23,
}

/// The allocations behind `count` handles (a slice in this process's memory)
/// in the GPU residency set (`on` 1 keeps them, 0 takes them out until the
/// next 1), and the set's totals: what it holds, its resident bytes and
/// allocations, the device's allocated bytes and its working set. `refused`
/// counts the adds the set's allocation cap would not take; `members` is what
/// the library knows the set holds.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ResidentArgs {
    pub(crate) handles: u64,
    pub(crate) count: u64,
    pub(crate) on: u64,
    pub(crate) ok: u64,
    pub(crate) refused: u64,
    /// Removals the set did not need: an allocation it no longer holds.
    pub(crate) skipped: u64,
    pub(crate) members: u64,
    pub(crate) bytes: u64,
    pub(crate) allocations: u64,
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
    /// the set does not hold and no budget of ours counts
    /// (`MIX_METAL_SCRATCH_MB`).
    pub(crate) scratch_bytes: u64,
    /// The heap pools, allocated and used: staging buffers, streamed copies,
    /// render targets, and aliasable transient render targets.
    pub(crate) staging_bytes: u64,
    pub(crate) staging_used: u64,
    pub(crate) copy_heap_bytes: u64,
    pub(crate) copy_heap_used: u64,
    pub(crate) rt_heap_bytes: u64,
    pub(crate) rt_heap_used: u64,
    pub(crate) alias_rt_bytes: u64,
    pub(crate) alias_rt_used: u64,
    /// Live allocations explicitly evicted from the residency set (`on = 0`).
    pub(crate) evicted_bytes: u64,
}

/// Marks a heap-backed resource aliasable (`makeAliasable`, entry 18).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct AliasableArgs {
    pub(crate) handle: u64,
    pub(crate) ok: u64,
}

/// A shared, untracked Metal buffer (`make_buffer`); `exclusive` keeps it out
/// of the pooled heaps, so it is an allocation of its own in the GPU's
/// residency set.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct NewBufferArgs {
    pub(crate) len: u64,
    pub(crate) exclusive: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) gpu: u64,
    pub(crate) cpu: u64,
}

/// A typed buffer view: a texture buffer over a buffer (`make_buffer_view`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct BufferViewArgs {
    pub(crate) buffer: u64,
    pub(crate) offset: u64,
    pub(crate) width: u64,
    pub(crate) format: u64,
    pub(crate) bytes_per_texel: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

/// A texture view: format, `MTLTextureType`, levels and slices, and a
/// swizzle (`MTLTextureSwizzle` per channel in bytes 0-3; 0: identity).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ViewArgs {
    pub(crate) texture: u64,
    pub(crate) format: u64,
    pub(crate) kind: u64,
    pub(crate) level: u64,
    pub(crate) levels: u64,
    pub(crate) slice: u64,
    pub(crate) slices: u64,
    pub(crate) swizzle: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

#[repr(C)]
pub(crate) struct InitArgs {
    pub(crate) abi: u64,
    pub(crate) ok: u64,
    /// PE words the library writes: the last serial finished, and the count
    /// of command buffers that ended in an error.
    pub(crate) completion: u64,
    pub(crate) errors: u64,
    /// A PE word the library adds each command buffer's GPU time to (ns).
    pub(crate) gpu_ns: u64,
    /// PE words the library adds the GPU's idle time between command buffers
    /// to: the total (ns) and how many gaps. 0: not counted
    /// (`MIX_METAL_WAIT_STATS`).
    pub(crate) gap_ns: u64,
    pub(crate) gaps: u64,
    /// PE words for that gap split where the commit happened: the total (ns)
    /// and count of command buffers committed after the previous one's GPU end
    /// (the GPU had drained), then the total (ns) and count of commits made
    /// while the GPU was busy, timed from the commit to the GPU starting it.
    /// 0: not counted (`MIX_METAL_WAIT_STATS`).
    pub(crate) late_ns: u64,
    pub(crate) late_count: u64,
    pub(crate) busy_delay_ns: u64,
    pub(crate) busy_delay_count: u64,
    /// Where the library records each command buffer's `(start, end)` (ns),
    /// and how many pairs fit: `crate::gpu_span`'s ring.
    pub(crate) intervals: u64,
    pub(crate) interval_count: u64,
    pub(crate) interval_slots: u64,
    pub(crate) max_buffer: u64,
    pub(crate) working_set: u64,
    pub(crate) unified: u64,
    pub(crate) max_samplers: u64,
    /// The Mac's memory (the PE side cannot ask).
    pub(crate) physical_memory: u64,
    /// Nonzero: the library samples its encoders' GPU time for
    /// [`Call::PassStats`] (`MIX_GPU_PASS_STATS`). 0: not sampled.
    pub(crate) pass_stats: u64,
    pub(crate) name: [u8; 64],
    pub(crate) err: [u8; 128],
}

/// [`Call::PassStats`]: where the library packs the window's
/// `(pipeline handle, GPU ticks, invocations)` triples, three words each, and
/// what the window came to. It converts its counter ticks to nanoseconds
/// itself (it has the device's two clocks), so the caller only scales.
#[repr(C)]
pub(crate) struct PassStatsArgs {
    /// The caller's words: `capacity` triples.
    pub(crate) buffer: u64,
    pub(crate) capacity: u64,
    /// How many triples were written.
    pub(crate) count: u64,
    /// The encoders whose sample pair the counter buffer did not have (a
    /// dropped command buffer, a sample the driver refused).
    pub(crate) lost: u64,
    /// The ticks of the encoders that ran no draw or dispatch of a known
    /// pipeline: blits, a pass's own clear.
    pub(crate) unattributed: u64,
    /// Nanoseconds one counter tick is, as float bits.
    pub(crate) ns_per_tick: u64,
    /// 0: this device cannot sample at a stage boundary, or the sampling
    /// never started.
    pub(crate) ok: u64,
    pub(crate) err: [u8; 128],
}

#[repr(C)]
pub(crate) struct LayerArgs {
    pub(crate) hwnd: u64,
    pub(crate) ok: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) err: [u8; 128],
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct PresentArgs {
    pub(crate) frame: u64,
    pub(crate) refit: u64,
    /// A texture handle to show, or 0 for the placeholder clear.
    pub(crate) texture: u64,
    /// A texture blended over it by its alpha, or 0.
    pub(crate) overlay: u64,
    pub(crate) ok: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) cpu_ns: u64,
    pub(crate) waited_ns: u64,
    pub(crate) hud_gpu_us: u64,
    pub(crate) hud_enc_us: u64,
    pub(crate) hud_sync_us: u64,
    pub(crate) hud_up_us: u64,
    pub(crate) hud_pump_us: u64,
    pub(crate) hud_reap_us: u64,
    pub(crate) hud_pres_us: u64,
    pub(crate) hud_budget_mb: u64,
}

/// [`Call::MetalFxTemporal`]: one frame's upscaling, as the title handed it over
/// — its textures at its own render size, and the values the scaler is told.
/// The output is the library's own. Floats travel as their bits.
#[repr(C)]
pub(crate) struct TemporalArgs {
    pub(crate) color: u64,
    pub(crate) depth: u64,
    pub(crate) motion: u64,
    /// 1x1 `R16Float`, or 0 (the scaler's own auto-exposure, when the title has
    /// no exposure texture).
    pub(crate) exposure: u64,
    /// 0 to 1 per pixel, or 0.
    pub(crate) reactive: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) jitter_x: u64,
    pub(crate) jitter_y: u64,
    pub(crate) motion_scale_x: u64,
    pub(crate) motion_scale_y: u64,
    pub(crate) pre_exposure: u64,
    pub(crate) reset: u64,
    pub(crate) depth_reversed: u64,
    /// The present this belongs to. The library runs it only for that frame: one
    /// held across a present that never showed (no drawable) would read targets
    /// the next one is already writing.
    pub(crate) frame: u64,
    /// 0 when the library kept no request: the frame is shown the old way, and
    /// `err` says why.
    pub(crate) ok: u64,
    pub(crate) err: [u8; 128],
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct WrapArgs {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) gpu: u64,
}

#[repr(C)]
pub(crate) struct ReleaseArgs {
    pub(crate) handle: u64,
}

#[repr(C)]
pub(crate) struct PipelineArgs {
    /// 0: compute.
    pub(crate) kind: u64,
    pub(crate) dxil: u64,
    pub(crate) len: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) threads: [u64; 3],
    pub(crate) convert_us: u64,
    pub(crate) build_us: u64,
    pub(crate) err: [u8; 256],
}

/// A render pipeline: `kind` 1, vertex and fragment programs; 2, mesh and
/// fragment. Formats are `MTLPixelFormat` values; each `blend` word packs
/// one target (see [`blend_word`]); `topology` is a vertex pipeline's
/// `MTLPrimitiveTopologyClass`. `threads` returns a mesh program's group size.
/// One vertex input of an input layout (`graphics_args.input`): the
/// converter's name for it (semantic in lower case, then its index),
/// `MTLVertexFormat`, byte offset, the title's slot, per instance, step rate.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexInput {
    pub(crate) name: [u8; 40],
    pub(crate) format: u64,
    pub(crate) offset: u64,
    pub(crate) slot: u64,
    pub(crate) instanced: u64,
    pub(crate) step_rate: u64,
}

impl Default for VertexInput {
    fn default() -> Self {
        VertexInput { name: [0; 40], format: 0, offset: 0, slot: 0, instanced: 0, step_rate: 0 }
    }
}

#[repr(C)]
pub(crate) struct GraphicsArgs {
    pub(crate) kind: u64,
    pub(crate) first: u64,
    pub(crate) first_len: u64,
    pub(crate) geometry: u64,
    pub(crate) geometry_len: u64,
    pub(crate) fragment: u64,
    pub(crate) fragment_len: u64,
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: u64,
    pub(crate) topology: u64,
    pub(crate) blend: [u64; 8],
    pub(crate) inputs: u64,
    pub(crate) input: [VertexInput; 16],
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) threads: [u64; 3],
    pub(crate) convert_us: u64,
    pub(crate) build_us: u64,
    pub(crate) err: [u8; 256],
}

/// One render target's blend state as the library reads it: enabled,
/// source, destination and operation for colour, then for alpha
/// (`MTLBlendFactor`, `MTLBlendOperation`), and the `MTLColorWriteMask`.
pub(crate) fn blend_word(enabled: bool, color: [u64; 3], alpha: [u64; 3], mask: u64) -> u64 {
    u64::from(enabled)
        | color[0] << 1
        | color[1] << 6
        | color[2] << 11
        | alpha[0] << 14
        | alpha[1] << 19
        | alpha[2] << 24
        | (mask & 15) << 27
}

/// A depth-stencil state: `MTLCompareFunction` values; per face (front,
/// back) the `MTLStencilOperation`s for stencil fail, depth fail and pass,
/// and the stencil compare.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct DepthArgs {
    pub(crate) compare: u64,
    pub(crate) write: u64,
    pub(crate) stencil: u64,
    pub(crate) front: [u64; 4],
    pub(crate) back: [u64; 4],
    pub(crate) read_mask: u64,
    pub(crate) write_mask: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct SubmitArgs {
    pub(crate) stream: u64,
    pub(crate) words: u64,
    pub(crate) ok: u64,
    pub(crate) serial: u64,
    pub(crate) bad: u64,
    pub(crate) cb_handle: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct BeginSubmitArgs {
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) serial: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct WaitArgs {
    pub(crate) serial: u64,
    pub(crate) timeout_ms: u64,
    pub(crate) done: u64,
}

/// `MTLTextureType`, `MTLPixelFormat`, `MTLTextureUsage` and `MTLStorageMode`
/// values as the library passes them on.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct TextureArgs {
    pub(crate) kind: u64,
    pub(crate) format: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) depth: u64,
    pub(crate) layers: u64,
    pub(crate) levels: u64,
    pub(crate) samples: u64,
    pub(crate) usage: u64,
    pub(crate) storage: u64,
    /// Out of the pooled heaps: an allocation of its own in the residency set.
    pub(crate) exclusive: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
    /// The allocation's size, as the library reports it.
    pub(crate) bytes: u64,
}

/// `MTLSamplerMinMagFilter`, `MTLSamplerMipFilter`, `MTLSamplerAddressMode`,
/// `MTLCompareFunction` and `MTLSamplerBorderColor` values; the LOD clamps
/// and the bias as float bits.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct SamplerArgs {
    pub(crate) min: u64,
    pub(crate) mag: u64,
    pub(crate) mip: u64,
    pub(crate) u: u64,
    pub(crate) v: u64,
    pub(crate) w: u64,
    pub(crate) compare: u64,
    pub(crate) anisotropy: u64,
    pub(crate) lod_min: u64,
    pub(crate) lod_max: u64,
    pub(crate) border: u64,
    pub(crate) lod_bias: u64,
    pub(crate) normalized: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

#[cfg(all(test, mix_dxc_metal))]
#[repr(C)]
#[derive(Default)]
pub(crate) struct RegionArgs {
    pub(crate) texture: u64,
    /// 1 uploads from `memory`, 0 reads into it.
    pub(crate) write: u64,
    pub(crate) level: u64,
    pub(crate) slice: u64,
    pub(crate) x: u64,
    pub(crate) y: u64,
    pub(crate) z: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) depth: u64,
    pub(crate) memory: u64,
    pub(crate) row_bytes: u64,
    pub(crate) image_bytes: u64,
    pub(crate) ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct LinearTextureArgs {
    pub(crate) buffer: u64,
    pub(crate) offset: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) row_bytes: u64,
    pub(crate) format: u64,
    pub(crate) usage: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

/// A NUL-ended byte array as text.
pub(crate) fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

type UnixCall = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;
type QueryMemory = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;

/// The loaded library.
pub(crate) struct Bridge {
    handle: u64,
    unix_call: UnixCall,
}

/// `NtQueryVirtualMemory`'s class for a module's unix library (Wine's
/// `MemoryWineUnixFuncs`).
const WINE_UNIX_FUNCS: i32 = 1000;

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

impl Bridge {
    /// Loads the stub and finds its unix library.
    pub(crate) fn load() -> Result<Bridge, String> {
        let path = std::env::var("MIX_METAL_DLL").unwrap_or_else(|_| "mix_metal.dll".into());
        // SAFETY: plain loader calls with NUL-ended names; the function
        // pointers have the types of Wine's exports.
        unsafe {
            let module = LoadLibraryW(wide(&path).as_ptr());
            if module.is_null() {
                return Err(format!(
                    "{path} did not load (set MIX_METAL_DLL to the stub's path, and put its folder's parent on WINEDLLPATH)"
                ));
            }
            let ntdll = GetModuleHandleW(wide("ntdll.dll").as_ptr());
            let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast());
            let call = GetProcAddress(ntdll, c"__wine_unix_call".as_ptr().cast());
            let (Some(query), Some(call)) = (query, call) else {
                return Err("ntdll has no __wine_unix_call (not under Wine?)".into());
            };
            let query: QueryMemory = std::mem::transmute(query);
            let mut handle = 0u64;
            // The current process: the pseudo-handle -1.
            let status = query(
                -1isize as *mut c_void,
                module.cast_const(),
                WINE_UNIX_FUNCS,
                (&raw mut handle).cast(),
                size_of::<u64>(),
                std::ptr::null_mut(),
            );
            if status != 0 || handle == 0 {
                return Err(format!(
                    "{path} loaded without its unix library (status {status:#x}): is it the stamped stub, and is \
                     mix_metal.so in x86_64-unix beside its folder on WINEDLLPATH?"
                ));
            }
            Ok(Bridge {
                handle,
                unix_call: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(u64, u32, *mut std::ffi::c_void) -> i32,
                >(call),
            })
        }
    }

    /// Runs entry `call` with `args`; its status (0 when the call ran; the
    /// struct says how it went).
    ///
    /// # Safety
    /// `T` is the struct entry `call` reads and writes, and every address
    /// in it is valid for what the entry does with it.
    pub(crate) unsafe fn call<T>(&self, call: Call, args: &mut T) -> i32 {
        // SAFETY: the caller passes the entry's struct.
        unsafe { (self.unix_call)(self.handle, call as u32, (args as *mut T).cast()) }
    }

    /// Runs [`Call::Nop`]: the cost of a call.
    pub(crate) fn nop(&self) {
        // SAFETY: the entry reads nothing.
        unsafe { (self.unix_call)(self.handle, Call::Nop as u32, std::ptr::null_mut()) };
    }

    /// Flushes pending native Metal binary-archive additions to disk.
    pub(crate) fn flush_archives(&self) {
        // SAFETY: entry 20 takes no arguments and synchronizes its serial save queue.
        unsafe { (self.unix_call)(self.handle, Call::FlushArchives as u32, std::ptr::null_mut()) };
    }
}
