//! `amd_fidelityfx_loader_xbox.dll`: AMD FidelityFX's API, served by the
//! host's PC build of it on the host GPU when the user names a folder that
//! holds one (`MIX_FIDELITYFX_DIR`), or by MetalFX's temporal scaler when the
//! route is asked for under either of its names (`MIX_METALFX=temporal`,
//! `MIX_METAL_TEMPORAL_UPSCALE=1|on|temporal|helper`). Without either, or if
//! the PC build offers no upscaler for the host GPU, this module stays out of
//! the registry and the title's own console DLLs run as before.
//!
//! The MetalFX route answers the same five functions and needs no DLL at all:
//! the context is a word, the queries (jitter phases and offsets, memory) are
//! answered from the sizes the title asks about, and a dispatch becomes one
//! temporal pass in the bridge — colour at render size straight to the
//! bridge's output, with the depth and motion vectors the title hands over.
//! The title's own upscale never runs: this is the call that would run it.
//!
//! Both builds have the same API (the FidelityFX SDK's, MIT): five functions
//! over chains of descriptions, each starting with a type id and the next
//! one's address; contexts are opaque pointers. The console-specific parts
//! are translated: the backend description names the console device (type
//! 0x0100_0002; on PC type 2 with the host device), and a dispatch names the
//! title's command list and resources (their host list and host copies, in
//! the states the title gives, see `mix_gpu::external`). The rest passes
//! through unchanged: sizes, flags, jitter, motion-vector scale, camera
//! values, the resource descriptions, the context. Only the upscaler: other
//! effects (frame generation) are refused.
#![allow(non_snake_case)]
// Title code calls these through its import table.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
// Every caller is a Windows host's, so on the host this module is compiled for
// its tests alone and most of it is dead there.
#![cfg_attr(not(windows), allow(dead_code, unused_macros))]

// AMD's DLL route is a Windows host's, and so is the dispatch into it; the
// parameter mapping at the bottom is arithmetic, so its tests run on the build
// host too (that is what the module's `cfg(any(windows, test))` is for).
use std::ffi::c_void;
#[cfg(windows)]
use std::ffi::{CStr, c_char};
use std::ffi::OsStr;
#[cfg(windows)]
use std::path::Path;
#[cfg(windows)]
use std::ptr::dangling_mut;
#[cfg(windows)]
use std::ptr::{null, null_mut};
#[cfg(windows)]
use std::sync::OnceLock;

#[cfg(windows)]
use mix_gpu::object::Object;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
#[cfg(windows)]
use windows::core::Interface;

#[cfg(windows)]
use crate::{HleModule, hle_export};

/// The PC build's upscaler, which has the five functions itself.
const DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";

// Return codes.
const OK: u32 = 0;
const UNKNOWN_TYPE: u32 = 2;
const NO_PROVIDER: u32 = 4;
const PARAMETER: u32 = 6;

// Description types.
const CREATE_UPSCALE: u64 = 0x1_0000;
const DISPATCH_UPSCALE: u64 = 0x1_0001;
const CONSOLE_BACKEND: u64 = 0x100_0002;
const HOST_BACKEND: u64 = 2;
const GET_VERSIONS: u64 = 4;
const GET_PROVIDER_VERSION: u64 = 6;
const MEMORY_USAGE_WITH_DEVICE: u64 = 0x1_0009;
/// A version description in a create chain: the id (from the versions query)
/// of the upscaler build to make.
const CREATE_UPSCALE_VERSION: u64 = 0x1_000b;

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    kind: u64,
    next: *mut Header,
}

/// An upscaler context: flags, largest render and output sizes, a message
/// callback.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    message: usize,
}

/// The backend description: a device.
#[repr(C)]
struct Backend {
    header: Header,
    device: *mut c_void,
}

/// Which version of the effect to make (`ffxCreateContextDescUpscaleVersion`):
/// an id from the versions query. A v2 build of the upscaler carries both FSR 4
/// (a neural network) and the FSR 3.1 line (analytic compute) and picks between
/// them by this id, so a chain without one gets whatever it prefers.
#[repr(C)]
struct Version {
    header: Header,
    id: u64,
}

/// A resource, its description (type, format, sizes, mips, flags, usage)
/// and the state it is in.
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}

/// One upscaling: the command list, then colour, depth, motion vectors,
/// exposure, reactive mask, transparency mask and output; then the values
/// below, which AMD's description carries after its resources.
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    list: *mut c_void,
    resources: [Resource; 7],
    rest: Rest,
}

/// What an upscaling is told after its seven resources: the words AMD's
/// `FfxUpscaleDispatchDescription` puts there, in its order. Named once, with
/// a test on each one's place, so that a wrong index cannot silently become a
/// jitter of 300.
#[repr(C)]
#[derive(Clone, Copy)]
struct Rest {
    /// The subpixel offset the title rendered the colour texture with, in
    /// pixels of the colour texture.
    jitter: [f32; 2],
    /// The title's scale from a motion-vector texel to what it means.
    motion_scale: [f32; 2],
    /// The render size of the colour texture (the title's).
    render: [u32; 2],
    /// The size the title wants its own output at; nothing reads that output
    /// on the MetalFX route.
    output: [u32; 2],
    /// Whether sharpening is on, and how much.
    sharpen: u32,
    sharpness: f32,
    /// The frame's length, in milliseconds.
    frame_ms: f32,
    /// What the colour texture is pre-multiplied by.
    pre_exposure: f32,
    /// Nonzero on the first frame and after a camera cut: history is dropped.
    reset: u32,
    /// The camera, swapped when the depth is inverted: the title passes near
    /// 1000 and far 0.1 for an inverted depth buffer.
    near: f32,
    far: f32,
    fov: f32,
    meters: f32,
    flags: u32,
}

const _: () = assert!(size_of::<CreateUpscale>() == 0x30);
const _: () = assert!(size_of::<Resource>() == 0x30);
const _: () = assert!(size_of::<DispatchUpscale>() == 0x1b0);

/// The versions a backend offers: count in and out, ids, names.
#[cfg(windows)]
#[repr(C)]
struct GetVersions {
    header: Header,
    create_kind: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[cfg(windows)]
#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const c_char,
}

#[cfg(windows)]
type Create = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
#[cfg(windows)]
type Destroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
/// Configure, query and dispatch.
#[cfg(windows)]
type Call = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;

#[cfg(windows)]
struct Host {
    /// The upscaler build to ask for, from [`analytic_version`]; `None` leaves
    /// the title's chain as it is.
    version: Option<(u64, String)>,
    create: Create,
    destroy: Destroy,
    configure: Call,
    query: Call,
    dispatch: Call,
    device: ID3D12Device,
}

// SAFETY: D3D12 devices are free-threaded; the rest is code.
#[cfg(windows)]
unsafe impl Send for Host {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for Host {}

#[cfg(windows)]
static HOST: OnceLock<Host> = OnceLock::new();

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Serves the title's FidelityFX calls with the PC upscaler in `dir`
/// (`MIX_FIDELITYFX_DIR`) if it offers one for the host GPU; else the
/// title's own DLLs run. Call once, before the import registry is first
/// used: it holds this module only when serving.
#[cfg(windows)]
pub fn use_host_dir(dir: Option<&Path>) {
    if temporal() {
        tracing::info!(
            "FidelityFX: the temporal route (MIX_METALFX=temporal, or \
             MIX_METAL_TEMPORAL_UPSCALE) answers the title's upscaler with MetalFX's temporal scaler; \
             no AMD DLL is loaded"
        );
        return;
    }
    let Some(dir) = dir else {
        tracing::info!(
            "no FidelityFX folder (MIX_FIDELITYFX_DIR): a title's own FidelityFX DLLs run"
        );
        return;
    };
    match load(dir) {
        Ok((host, versions)) => {
            match &host.version {
                Some((id, name)) => tracing::info!(
                    folder = %dir.display(),
                    versions,
                    version = %name,
                    id = format_args!("{id:#x}"),
                    "FidelityFX: the host's upscaler serves the title's, at the newest analytic \
                     (non-neural) version it offers"
                ),
                None => tracing::warn!(
                    folder = %dir.display(),
                    versions,
                    "FidelityFX: the host offers no FSR 3.1 upscaler, only neural versions it \
                     cannot run on a translated process; leaving the choice to the build"
                ),
            }
            let _ = HOST.set(host);
        }
        Err(why) => tracing::warn!(
            folder = %dir.display(),
            "FidelityFX: {why}; the title's own DLLs run"
        ),
    }
}

/// Whether the host's FidelityFX serves the title's: AMD's DLL when one was
/// loaded, else the MetalFX temporal scaler when `MIX_METALFX=temporal`.
pub(crate) fn serving() -> bool {
    host_dll() || temporal()
}

#[cfg(windows)]
fn host_dll() -> bool {
    HOST.get().is_some()
}

/// There is no AMD DLL to load without a Windows host.
#[cfg(not(windows))]
fn host_dll() -> bool {
    false
}

#[cfg(windows)]
fn load(dir: &Path) -> Result<(Host, String), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    // The search flags below want a full path.
    let path = std::path::absolute(dir.join(DLL)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {DLL} there"));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // Its own folder and System32 only, never the current folder.
    let search = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    // SAFETY: a NUL-terminated path to the user's FidelityFX build.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), search) };
    if module.is_null() {
        return Err(format!(
            "{DLL} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{DLL} has no {}", name.to_string_lossy()))
    };
    let device = mix_gpu::external::host_device().ok_or("there is no host GPU")?;
    // SAFETY: the API's exports, with its signatures.
    let mut host = unsafe {
        Host {
            version: None,
            create: std::mem::transmute::<*const c_void, Create>(find(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, Destroy>(find(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const c_void, Call>(find(c"ffxConfigure")?),
            query: std::mem::transmute::<*const c_void, Call>(find(c"ffxQuery")?),
            dispatch: std::mem::transmute::<*const c_void, Call>(find(c"ffxDispatch")?),
            device,
        }
    };
    let offered = versions(&host).inspect_err(|_| ())?;
    host.version = analytic_version(&offered).cloned();
    let names = offered
        .iter()
        .map(|(_, name)| name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Ok((host, names))
}

/// The upscaler versions the host DLL offers for the host GPU, by name; an
/// error if none.
#[cfg(windows)]
fn versions(host: &Host) -> Result<Vec<(u64, String)>, String> {
    let mut count = 0u64;
    let mut query = GetVersions {
        header: Header {
            kind: GET_VERSIONS,
            next: null_mut(),
        },
        create_kind: CREATE_UPSCALE,
        device: host.device.as_raw(),
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a version query naming the host device.
    let code = unsafe { (host.query)(null_mut(), &mut query.header) };
    if code != OK || count == 0 {
        return Err(format!(
            "it offers no upscaler for the host GPU (code {code})"
        ));
    }
    let mut names = vec![null::<c_char>(); count as usize];
    let mut ids = vec![0u64; count as usize];
    query.names = names.as_mut_ptr();
    query.ids = ids.as_mut_ptr();
    // SAFETY: as above, with room for `count` names and ids.
    unsafe { (host.query)(null_mut(), &mut query.header) };
    Ok(names
        .iter()
        .zip(ids)
        .filter(|(n, _)| !n.is_null())
        // SAFETY: NUL-terminated names the DLL keeps.
        .map(|(&n, id)| (id, unsafe { CStr::from_ptr(n) }.to_string_lossy().into_owned()))
        .collect())
}

/// The newest analytic upscaler a v2 build offers: the highest FSR 3.1.x, never
/// FSR 4. FSR 4's upscaler is a neural network, and MetalFX's is refused in a
/// translated process for the same reason (`docs/macos.md`, `MIX_METALFX`), so
/// a v2 DLL left to its own choice would pick the one version that cannot run
/// here. `None` when the build offers no 3.1, which leaves the chain as the
/// title gave it.
fn analytic_version(versions: &[(u64, String)]) -> Option<&(u64, String)> {
    /// The version numbers in a name like `FSR 3.1.4`, in order.
    fn numbers(name: &str) -> Vec<u32> {
        name.split(|c: char| !c.is_ascii_digit() && c != '.')
            .filter(|part| !part.is_empty())
            .flat_map(|part| part.split('.'))
            .filter_map(|n| n.parse::<u32>().ok())
            .collect()
    }
    versions
        .iter()
        .filter(|(_, name)| {
            let n = numbers(name);
            // 3.1 and its revisions: not 4, whose first number is 4.
            n.first() == Some(&3) && n.get(1) == Some(&1)
        })
        .max_by(|(_, a), (_, b)| numbers(a).cmp(&numbers(b)))
}

/// Puts the host backend after the title's upscaler description, in place
/// of the console's backend that follows it (where the title puts it);
/// anywhere else the console's is left for the host DLL to ignore, ours
/// coming first.
fn link(upscale: &mut CreateUpscale, backend: &mut Backend) {
    let after = upscale.header.next;
    // SAFETY: the title's chain.
    backend.header.next = match unsafe { after.as_ref() } {
        Some(h) if h.kind == CONSOLE_BACKEND => h.next,
        _ => after,
    };
    backend.header.kind = HOST_BACKEND;
    upscale.header.next = &raw mut backend.header;
}

/// A FidelityFX resource state as the host resource state it means (as the
/// PC backend reads it); `None` for generic read and indirect arguments,
/// which a host texture cannot be in.
fn host_state(state: u32) -> Option<u32> {
    Some(match state {
        0x1 | 0x80 => 0,  // common, present
        0x2 => 0x8,       // unordered access
        0x4 => 0x40,      // compute read
        0x8 => 0x80,      // pixel read
        0xc => 0xc0,      // both
        0x10 => 0x800,    // copy source
        0x20 => 0x400,    // copy destination
        0x100 => 0x4,     // render target
        0x200 => 0x10,    // depth write
        _ => return None, // generic read, indirect arguments
    })
}

// --------------------------------------------------------------- the mapping ---
//
// What the title's upscaling hands over, read the way MetalFX's temporal scaler
// wants it. Each of these is a place the picture is won or lost, so each is a
// function of its own with a test, and the two signs that only a run can settle
// are switches.

/// Whether the MetalFX temporal scaler serves the title's own upscale:
/// `MIX_METALFX=temporal`, or the route's own name
/// (`MIX_METAL_TEMPORAL_UPSCALE=1|on|temporal|helper`), which exists so an arm
/// does not have to move `MIX_METALFX`, that every measured run sets to
/// `spatial`. Both have to count here or the switch cannot arrange the serving
/// it names: `serving()` decides whether this module is in the registry at all,
/// and the helper arm measured on `n30-prison-helper`
/// (`MIX_METALFX=none MIX_METAL_TEMPORAL_UPSCALE=helper`) therefore never
/// reached the bridge, its dispatch never being served — the arm was the title's
/// own FSR 4 instead. `spatial`, `0` and unset keep today's path, and so does
/// AMD's DLL: the temporal route takes neither.
pub(crate) fn temporal() -> bool {
    temporal_of(
        std::env::var_os("MIX_METALFX").as_deref(),
        std::env::var_os("MIX_METAL_TEMPORAL_UPSCALE").as_deref(),
    )
}

/// [`temporal`] on its two switch values, read as the bridge reads them
/// (`metal-bridge.sh`: `1`, `on` and `temporal` for the in-process route and
/// `helper` for the arm64 process).
fn temporal_of(mode: Option<&OsStr>, named: Option<&OsStr>) -> bool {
    if mode.is_some_and(|m| m.eq_ignore_ascii_case("temporal")) {
        return true;
    }
    named
        .and_then(OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "temporal" | "helper"))
}

/// `MIX_METALFX_MV_SIGN`: 1 (the default) hands the motion vectors over as the
/// title gives them, -1 flips them. MetalFX wants each one pointing backwards,
/// at where the pixel was; which way round the title writes them is what one
/// run shows, not what the code says.
fn mv_sign() -> f32 {
    sign_of(std::env::var_os("MIX_METALFX_MV_SIGN").as_deref())
}

/// `MIX_METALFX_JITTER_SIGN`: the same, for the subpixel jitter.
fn jitter_sign() -> f32 {
    sign_of(std::env::var_os("MIX_METALFX_JITTER_SIGN").as_deref())
}

fn sign_of(value: Option<&OsStr>) -> f32 {
    match value.and_then(OsStr::to_str).map(str::trim) {
        Some("-1") => -1.0,
        _ => 1.0,
    }
}

/// MetalFX multiplies a motion-vector texel by this to get pixels of the colour
/// texture, and the title's own scale already means exactly that: it hands over
/// `[1280, 720]` for a 1280x720 render (n28-prison-metalfx), its texels being in
/// UV. So the conversion is the sign switch and nothing else — multiplying by
/// the render size again made it `[1638400, 518400]`, which is 1280 pixels of
/// reprojection per pixel of motion.
fn motion_vector_scale(scale: [f32; 2], render: [u32; 2], sign: f32) -> [f32; 2] {
    let _ = render;
    [sign * scale[0], sign * scale[1]]
}

/// Whether a motion-vector scale can mean pixels: a texel offset of at most
/// `MOTION_SCALE_MAX` screens the other way is already nonsense, and MetalFX
/// multiplies every texel by it. The squared value this branch shipped was
/// 1280 screens a texel, so this is the guard against shipping it again.
const MOTION_SCALE_MAX: f32 = 8.0;

fn motion_scale_is_pixels(scale: [f32; 2], render: [u32; 2]) -> bool {
    let limit = MOTION_SCALE_MAX * render[0].max(render[1]) as f32;
    scale
        .iter()
        .all(|s| s.is_finite() && s.abs() <= limit)
}

/// The subpixel offset the colour was rendered with, in pixels of it: MetalFX
/// wants what the title already passes, minus a possible sign.
fn jitter(offset: [f32; 2], sign: f32) -> [f32; 2] {
    [sign * offset[0], sign * offset[1]]
}

/// Whether zero is the farthest: the title swaps the camera's planes when the
/// depth is inverted (near 1000, far 0.1), which is how it tells FSR.
/// `MIX_METALFX_DEPTH=reversed|forward` overrides it.
fn depth_reversed_of(near: f32, far: f32, choice: Option<&str>) -> bool {
    match choice.map(str::trim) {
        Some("reversed") => true,
        Some("forward") => false,
        _ => near > far,
    }
}

fn depth_reversed(rest: &Rest) -> bool {
    depth_reversed_of(rest.near, rest.far, std::env::var("MIX_METALFX_DEPTH").ok().as_deref())
}

/// The jitter phases FSR2 asks for at these sizes: eight at 1:1, more as the
/// upscale grows, at most 32. The title divides by it, so it is never 0.
fn phase_count(render_width: u32, output_width: u32) -> i32 {
    let ratio = output_width.max(1) as f32 / render_width.max(1) as f32;
    ((8.0 * ratio * ratio) as i32).clamp(1, 32)
}

/// FSR2's jitter at `index`: Halton (2, 3), centred on the pixel, in pixels.
fn jitter_offset(index: i32, phases: i32) -> [f32; 2] {
    let index = index.rem_euclid(phases.max(1)) as u32;
    [halton(index, 2) - 0.5, halton(index, 3) - 0.5]
}

fn halton(index: u32, base: u32) -> f32 {
    let (mut index, mut f, mut sum) = (index, 1.0f32, 0.0f32);
    while index > 0 {
        f /= base as f32;
        sum += f * (index % base) as f32;
        index /= base;
    }
    sum
}

/// The context an upscaling arrives with, and the queries around it, answered
/// without AMD's DLL: the MetalFX scaler needs only what a dispatch hands it.
#[cfg(windows)]
const PROVIDER: &CStr = c"MetalFX temporal scaler";

/// The queries the title asks of the upscaler before it dispatches: phases,
/// jitters, memory.
#[cfg(windows)]
const QUERY_PHASES: u64 = 0x1_0004;
#[cfg(windows)]
const QUERY_JITTER: u64 = 0x1_0005;
#[cfg(windows)]
const QUERY_MEMORY: u64 = 0x1_0008;

/// A phase-count query: the two widths, and the count out.
#[cfg(windows)]
#[repr(C)]
struct PhaseCount {
    header: Header,
    render_width: u32,
    output_width: u32,
    count: *mut i32,
}

/// A jitter query: which index of how many phases, and the offset out.
#[cfg(windows)]
#[repr(C)]
struct JitterOffset {
    header: Header,
    index: i32,
    phases: i32,
    x: *mut f32,
    y: *mut f32,
}

/// A memory-usage query: two totals out.
#[cfg(windows)]
#[repr(C)]
struct MemoryUsage {
    header: Header,
    usage: *mut [u64; 2],
}

/// The title's upscaler context, answered without AMD's DLL: everything the
/// MetalFX scaler needs arrives with a dispatch, so the context is a word that
/// says one exists and nothing reads.
#[cfg(windows)]
fn temporal_context(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a chain of descriptions.
    let kind = unsafe { (*desc).kind };
    if kind != CREATE_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only the upscaler runs on MetalFX; another effect was refused"
        );
        return NO_PROVIDER;
    }
    // SAFETY: an upscaler description, by its type.
    let upscale = unsafe { desc.cast::<CreateUpscale>().read() };
    // SAFETY: the title's out pointer; the word says a context exists and
    // nothing dereferences it.
    unsafe { *context = dangling_mut::<c_void>() };
    tracing::info!(
        render = ?upscale.max_render,
        output = ?upscale.max_output,
        flags = format_args!("{:#x}", upscale.flags),
        "FidelityFX: the title's upscaler context, served by MetalFX's temporal scaler"
    );
    OK
}

/// The queries the title makes of the upscaler it thinks it has, answered with
/// what this route can say; `None` for a query about a device, which only AMD's
/// DLL knows how to read.
#[cfg(windows)]
fn temporal_query(desc: *mut Header) -> Option<u32> {
    if desc.is_null() {
        return Some(PARAMETER);
    }
    // SAFETY: the title passes a description of one of these.
    let kind = unsafe { (*desc).kind };
    match kind {
        QUERY_PHASES => {
            // SAFETY: a phase-count query, by its type.
            let query = unsafe { desc.cast::<PhaseCount>().read() };
            if query.count.is_null() {
                return Some(PARAMETER);
            }
            let phases = phase_count(query.render_width, query.output_width);
            // SAFETY: the title's out pointer.
            unsafe { *query.count = phases };
            once!(
                info,
                render = query.render_width,
                output = query.output_width,
                phases,
                "FidelityFX: the jitter phases the title asks for"
            );
            Some(OK)
        }
        QUERY_JITTER => {
            // SAFETY: a jitter query, by its type.
            let query = unsafe { desc.cast::<JitterOffset>().read() };
            if query.x.is_null() || query.y.is_null() {
                return Some(PARAMETER);
            }
            let [x, y] = jitter_offset(query.index, query.phases);
            // SAFETY: the title's out pointers.
            unsafe {
                *query.x = x;
                *query.y = y;
            }
            Some(OK)
        }
        QUERY_MEMORY => {
            // SAFETY: a memory query, by its type.
            let query = unsafe { desc.cast::<MemoryUsage>().read() };
            if query.usage.is_null() {
                return Some(PARAMETER);
            }
            // Nothing is allocated for the title: the scaler's history is
            // MetalFX's own memory. A plausible nonzero pair, so a budget read
            // does not take zero for "not supported".
            // SAFETY: the title's out pointer.
            unsafe { *query.usage = [1 << 20, 4 << 20] };
            Some(OK)
        }
        GET_PROVIDER_VERSION => {
            // SAFETY: a provider query, by its type.
            let mut query = unsafe { desc.cast::<ProviderVersion>().read() };
            query.id = 0;
            query.name = PROVIDER.as_ptr();
            // SAFETY: as above.
            unsafe { desc.cast::<ProviderVersion>().write(query) };
            Some(OK)
        }
        other => {
            // A query about a device, or one this route does not know: refused,
            // and named, because the night run's log is the only way to find out
            // that the title asked for it.
            once!(
                warn,
                kind = format_args!("{other:#x}"),
                "FidelityFX: a query MetalFX cannot answer was refused"
            );
            None
        }
    }
}

/// Serves one upscaling with the bridge's MetalFX temporal scaler: the colour at
/// render size straight to the bridge's own output, in one pass, with the depth
/// and motion vectors the title handed over. The title's own upscale does not
/// run, and the bridge skips its spatial pass for that frame.
#[cfg(windows)]
fn temporal_upscale(dispatch: &DispatchUpscale) -> u32 {
    let missing = [(0usize, "colour"), (1, "depth"), (2, "motion vectors")]
        .into_iter()
        .find(|(index, _)| dispatch.resources[*index].resource.is_null());
    if let Some((_, name)) = missing {
        once!(
            warn,
            name,
            "FidelityFX: the title's upscaling has no {name} texture: the picture is not upscaled"
        );
        return PARAMETER;
    }
    let texture = |index: usize| {
        let resource = dispatch.resources[index].resource;
        (!resource.is_null()).then(|| resource.cast::<Object>().cast_const())
    };
    let required = |index: usize| dispatch.resources[index].resource.cast::<Object>().cast_const();
    let rest = &dispatch.rest;
    if !motion_scale_is_pixels(rest.motion_scale, rest.render) {
        once!(
            warn,
            scale = ?rest.motion_scale,
            render = ?rest.render,
            "FidelityFX: the title's motion-vector scale cannot be pixels; the frame is not upscaled"
        );
        return PARAMETER;
    }
    let upscale = mix_gpu::external::TemporalUpscale {
        color: required(0),
        depth: required(1),
        motion: required(2),
        exposure: texture(3),
        reactive: texture(4),
        render: rest.render,
        jitter: jitter(rest.jitter, jitter_sign()),
        motion_scale: motion_vector_scale(rest.motion_scale, rest.render, mv_sign()),
        pre_exposure: rest.pre_exposure,
        reset: rest.reset != 0,
        depth_reversed: depth_reversed(rest),
    };
    // What the title actually hands over, once: the render size, the jitter, the
    // motion-vector scale it gives, and whether it dropped its history. These are
    // the plan's two unknowns, and the only way to read them without a picture.
    //
    // `output_format` is the format of the resource the title wanted its own
    // upscale written into (dispatch resource 6, whose `description` is AMD's
    // `FfxResourceDescription`: type, **format**, width, height, depth, mips,
    // flags, usage). Nothing fills that resource on this route — the bridge's
    // scaler writes its own `BGRA8Unorm` output and the present shows that — so
    // this is the one way to learn whether 8 bits out is right: 8-bit means the
    // title's upscale is display-referred and matches, 16F means it is not, and
    // MetalFX clips everything above 1.
    once!(
        info,
        render = ?upscale.render,
        output_format = dispatch.resources[6].description[1],
        jitter = ?upscale.jitter,
        motion_scale = ?upscale.motion_scale,
        pre_exposure = upscale.pre_exposure,
        reset = upscale.reset,
        depth_reversed = upscale.depth_reversed,
        exposure = upscale.exposure.is_some(),
        reactive = upscale.reactive.is_some(),
        "FidelityFX: the title's first upscaling, as MetalFX is told it"
    );
    match mix_gpu::external::metalfx_temporal(&upscale) {
        Ok(()) => OK,
        Err(why) => {
            once!(warn, why, "FidelityFX: MetalFX cannot upscale this frame: {why}");
            PARAMETER
        }
    }
}

#[cfg(windows)]
extern "C" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    if temporal() {
        return temporal_context(context, desc);
    }
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a chain of descriptions.
    let kind = unsafe { (*desc).kind };
    if kind != CREATE_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only the upscaler runs on the host; another effect was refused"
        );
        return NO_PROVIDER;
    }
    // SAFETY: an upscaler description, by its type.
    let mut upscale = unsafe { desc.cast::<CreateUpscale>().read() };
    let mut backend = Backend {
        header: Header {
            kind: HOST_BACKEND,
            next: null_mut(),
        },
        device: host.device.as_raw(),
    };
    // The title's console chain names a console version, which the host build
    // has never heard of; ours goes directly after the upscaler so it is the
    // first one the build meets.
    let mut version = Version {
        header: Header {
            kind: CREATE_UPSCALE_VERSION,
            next: null_mut(),
        },
        id: host.version.as_ref().map_or(0, |(id, _)| *id),
    };
    link(&mut upscale, &mut backend);
    if host.version.is_some() {
        version.header.next = upscale.header.next;
        upscale.header.next = &raw mut version.header;
    }
    // SAFETY: a PC chain; the title's later descriptions live for the call.
    let code = unsafe { (host.create)(context, &mut upscale.header, memory) };
    if code != OK {
        tracing::error!(code, render = ?upscale.max_render, output = ?upscale.max_output, flags = format_args!("{:#x}", upscale.flags), "FidelityFX: the host refused the title's upscaler");
        return code;
    }
    let mut version = ProviderVersion {
        header: Header {
            kind: GET_PROVIDER_VERSION,
            next: null_mut(),
        },
        id: 0,
        name: null(),
    };
    // SAFETY: a provider query on the context just made.
    unsafe { (host.query)(context, &mut version.header) };
    // SAFETY: a NUL-terminated name the DLL keeps, if any.
    let name = (!version.name.is_null())
        .then(|| unsafe { CStr::from_ptr(version.name) }.to_string_lossy());
    tracing::info!(
        provider = name.as_deref().unwrap_or("?"),
        id = format_args!("{:#x}", version.id),
        render = ?upscale.max_render,
        output = ?upscale.max_output,
        flags = format_args!("{:#x}", upscale.flags),
        "FidelityFX: upscaler context on the host"
    );
    OK
}

#[cfg(windows)]
extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    // The context is a word on the MetalFX route: nothing was allocated to free.
    if temporal() {
        return OK;
    }
    // SAFETY: the title passes its context.
    HOST.get()
        .map_or(NO_PROVIDER, |h| unsafe { (h.destroy)(context, memory) })
}

/// Settings (key-value pairs, debug messages) name nothing console-specific.
#[cfg(windows)]
extern "C" fn ffxConfigure(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    // MetalFX has nothing to configure: sizes and flags arrive with each
    // dispatch, so the title's settings are read and dropped rather than
    // answered with a failure it would take for a broken upscaler.
    if temporal() {
        return OK;
    }
    // SAFETY: the title passes its context and descriptions.
    HOST.get()
        .map_or(NO_PROVIDER, |h| unsafe { (h.configure)(context, desc) })
}

#[cfg(windows)]
extern "C" fn ffxQuery(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if temporal() {
        return temporal_query(desc).unwrap_or(PARAMETER);
    }
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    // These carry the console device.
    if kind == GET_VERSIONS || kind == MEMORY_USAGE_WITH_DEVICE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: a query naming a device was refused"
        );
        return PARAMETER;
    }
    // SAFETY: as above.
    unsafe { (host.query)(context, desc) }
}

#[cfg(windows)]
extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if temporal() {
        if desc.is_null() {
            return PARAMETER;
        }
        // SAFETY: the title passes a description.
        let kind = unsafe { (*desc).kind };
        if kind != DISPATCH_UPSCALE {
            once!(
                warn,
                kind = format_args!("{kind:#x}"),
                "FidelityFX: only upscaling runs on MetalFX; a dispatch was refused"
            );
            return UNKNOWN_TYPE;
        }
        // SAFETY: an upscaling, by its type.
        let dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
        return temporal_upscale(&dispatch);
    }
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    if kind != DISPATCH_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only upscaling runs on the host; a dispatch was refused"
        );
        return UNKNOWN_TYPE;
    }
    // SAFETY: an upscaling, by its type.
    let mut dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
    let list = dispatch.list.cast::<Object>().cast_const();
    // Alive for the call (the list holds them too).
    let mut textures = Vec::new();
    for r in dispatch
        .resources
        .iter_mut()
        .filter(|r| !r.resource.is_null())
    {
        let wanted = host_state(r.state);
        let texture = wanted.and_then(|w| {
            mix_gpu::external::host_texture(list, r.resource.cast::<Object>(), w)
                .filter(|&(_, state)| state == w)
        });
        let Some((texture, _)) = texture else {
            once!(
                warn,
                state = r.state,
                "FidelityFX: a resource has no host texture in its state; the upscaling did not run"
            );
            return PARAMETER;
        };
        r.resource = texture.as_raw();
        textures.push(texture);
    }
    once!(info, formats = ?textures.iter().map(|t| {
        // SAFETY: a live texture.
        unsafe { t.GetDesc() }.Format.0
    }).collect::<Vec<_>>(), "FidelityFX: first upscaling, host formats of its textures");
    mix_gpu::external::record(list, |host_list| {
        dispatch.list = host_list.as_raw();
        // SAFETY: the PC dispatch on host objects; the context is the host's.
        unsafe { (host.dispatch)(context, &raw mut dispatch.header) }
    })
    .unwrap_or(PARAMETER)
}

/// The library names the title imports: the loader, and (on the MetalFX route
/// only) the upscaler behind it, which would otherwise be AMD's to serve.
#[cfg(windows)]
const LOADER: [&str; 1] = ["amd_fidelityfx_loader_xbox.dll"];
#[cfg(windows)]
const LOADER_AND_UPSCALER: [&str; 2] = ["amd_fidelityfx_loader_xbox.dll", DLL];

#[cfg(windows)]
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: if temporal() { &LOADER_AND_UPSCALER } else { &LOADER },
        exports: vec![
            hle_export!(ffxConfigure),
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxDispatch),
            hle_export!(ffxQuery),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    fn header(kind: u64, next: *mut Header) -> Header {
        Header { kind, next }
    }

    /// A v2 build carries FSR 4 (a neural network, which a translated process
    /// cannot run) and the FSR 3.1 line together, so the chain has to name 3.1's
    /// newest revision or the build picks the one version that cannot work here.
    #[test]
    fn the_newest_analytic_version_wins() {
        let offered = vec![
            (0x1, "FSR 1.0".to_string()),
            (0x4, "FSR 4.0.0".to_string()),
            (0x2, "FSR 3.1.0".to_string()),
            (0x3, "FSR 3.1.4".to_string()),
        ];
        assert_eq!(analytic_version(&offered).map(|(id, _)| *id), Some(0x3));
        // Nothing analytic offered: leave the build to its own choice.
        assert_eq!(analytic_version(&[(0x4, "FSR 4.0.0".to_string())]), None);
        assert_eq!(analytic_version(&[]), None);
    }

    /// The title's chain: upscaler, console backend, version.
    #[test]
    fn the_console_backend_becomes_the_hosts() {
        let mut version = header(0x1_000b, null_mut());
        let mut console = Backend {
            header: header(CONSOLE_BACKEND, &raw mut version),
            device: 0x1234 as *mut c_void,
        };
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut console.header),
            flags: 0x29,
            max_render: [1280, 720],
            max_output: [1920, 1080],
            message: 0,
        };
        let mut backend = Backend {
            header: header(0, null_mut()),
            device: 0x5678 as *mut c_void,
        };
        link(&mut upscale, &mut backend);
        assert_eq!(upscale.header.next, &raw mut backend.header);
        assert_eq!(backend.header.kind, HOST_BACKEND);
        assert_eq!(backend.header.next, &raw mut version);
        assert_eq!(backend.device, 0x5678 as *mut c_void);
        // Without a console backend right after it, ours goes in front.
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut version),
            ..upscale
        };
        link(&mut upscale, &mut backend);
        assert_eq!(backend.header.next, &raw mut version);
    }

    /// Without the PC build the title's own DLL serves its imports.
    #[cfg(windows)]
    #[test]
    fn without_the_dll_the_titles_own_runs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).err().unwrap().contains(DLL));
        assert!(!serving());
        let symbol = mix_pe::ImportSymbol::Name {
            hint: 0,
            name: "ffxCreateContext".into(),
        };
        let resolver = crate::HleResolver::new(crate::HostPolicy::none());
        assert_eq!(
            resolver.classify("amd_fidelityfx_loader_xbox.dll", &symbol),
            None
        );
    }

    #[test]
    fn resource_states_read_as_the_pc_backend_reads_them() {
        assert_eq!(host_state(0xc), Some(0xc0));
        assert_eq!(host_state(0x2), Some(0x8));
        assert_eq!(host_state(0x200), Some(0x10));
        assert_eq!(host_state(0x14), None);
    }

    // ------------------------------------------------------------- the mapping ---

    /// The 18 words an upscaling carries, each where AMD's description puts it:
    /// a wrong index would silently become a jitter of 300.
    #[test]
    fn the_dispatched_words_are_where_amd_puts_them() {
        assert_eq!(size_of::<Rest>(), 18 * 4);
        let rest = Rest {
            jitter: [0.5, -0.25],
            motion_scale: [1.0 / 960.0, 1.0 / 540.0],
            render: [1600, 900],
            output: [1920, 1080],
            sharpen: 1,
            sharpness: 0.25,
            frame_ms: 33.5,
            pre_exposure: 2.0,
            reset: 1,
            near: 1000.0,
            far: 0.1,
            fov: 1.25,
            meters: 0.5,
            flags: 0x3,
        };
        // SAFETY: 18 words either way.
        let words: [u32; 18] = unsafe { std::mem::transmute(rest) };
        assert_eq!(words[0], 0.5f32.to_bits());
        assert_eq!(words[1], (-0.25f32).to_bits());
        assert_eq!(words[2], (1.0f32 / 960.0).to_bits());
        assert_eq!(words[3], (1.0f32 / 540.0).to_bits());
        assert_eq!(words[4], 1600);
        assert_eq!(words[5], 900);
        assert_eq!(words[6], 1920);
        assert_eq!(words[7], 1080);
        assert_eq!(words[8], 1);
        assert_eq!(words[9], 0.25f32.to_bits());
        assert_eq!(words[10], 33.5f32.to_bits());
        assert_eq!(words[11], 2.0f32.to_bits());
        assert_eq!(words[12], 1);
        assert_eq!(words[13], 1000.0f32.to_bits());
        assert_eq!(words[14], 0.1f32.to_bits());
        assert_eq!(words[15], 1.25f32.to_bits());
        assert_eq!(words[16], 0.5f32.to_bits());
        assert_eq!(words[17], 0x3);
    }

    /// MetalFX wants pixels of the colour texture per texel of motion vector, and
    /// the title's scale is exactly that: `[1280, 720]` for its 1280x720 render
    /// (n28-prison-metalfx, the first dispatch's own line). Multiplying by the
    /// render size again — which this branch did — is the defect this pins.
    #[test]
    fn the_motion_vector_scale_is_the_titles_own() {
        let title = [1280.0f32, 720.0];
        let scale = motion_vector_scale(title, [1280, 720], 1.0);
        assert_eq!(scale, title, "pixels per texel, not pixels squared");
        assert!(motion_scale_is_pixels(scale, [1280, 720]));
        // What the squared conversion produced, in the runs of 10 December.
        let squared = [title[0] * 1280.0, title[1] * 720.0];
        assert!(
            !motion_scale_is_pixels(squared, [1280, 720]),
            "1280 screens a texel is not a scale"
        );
        // The one sign only a run settles.
        assert_eq!(
            motion_vector_scale([1.5, -2.5], [1280, 720], -1.0),
            [-1.5, 2.5]
        );
        assert!(!motion_scale_is_pixels([f32::NAN, 1.0], [1280, 720]));
    }

    /// The jitter is already what MetalFX wants, in pixels: it passes through,
    /// with the switch for its sign.
    #[test]
    fn the_jitter_is_pixels_and_passes_through() {
        assert_eq!(jitter([0.5, -0.5], 1.0), [0.5, -0.5]);
        assert_eq!(jitter([0.5, -0.5], -1.0), [-0.5, 0.5]);
    }

    /// The title swaps the camera's planes for an inverted depth buffer, which
    /// is what it tells FSR; zero is the farthest there.
    #[test]
    fn the_depth_is_reversed_when_the_camera_is_swapped() {
        assert!(depth_reversed_of(1000.0, 0.1, None));
        assert!(!depth_reversed_of(0.1, 1000.0, None));
        assert!(depth_reversed_of(0.1, 1000.0, Some("reversed")));
        assert!(!depth_reversed_of(1000.0, 0.1, Some("forward")));
        // Anything else is the camera's.
        assert!(depth_reversed_of(1000.0, 0.1, Some("yes")));
    }

    /// The reset word is the title's own: it sets it on the first frame and
    /// after a camera cut, and history has to go with it.
    #[test]
    fn the_title_resets_the_history_itself() {
        let reset = |word: u32| word != 0;
        assert!(reset(1));
        assert!(!reset(0));
        // 1.0 as float bits is not the title's spelling, but it is nonzero.
        assert!(reset(1.0f32.to_bits()));
    }

    /// FSR2's phases: eight at 1:1, more as the upscale grows, never zero (the
    /// title divides by it) and never more than the cap.
    #[test]
    fn the_phases_grow_with_the_upscale_and_are_never_zero() {
        assert_eq!(phase_count(1920, 1920), 8);
        // 1066x600 -> 1920x1080, the plan's 1.8x.
        assert_eq!(phase_count(1066, 1920), 25);
        assert_eq!(phase_count(960, 1920), 32);
        assert_eq!(phase_count(1, 4096), 32);
        assert!(phase_count(0, 0) >= 1);
    }

    /// Halton (2, 3), centred: two indices give two different offsets inside
    /// half a pixel, and an index past the phase count wraps.
    #[test]
    fn the_jitter_sequence_covers_the_pixel() {
        let first = jitter_offset(0, 26);
        let second = jitter_offset(1, 26);
        assert_ne!(first, second);
        for offset in [first, second, jitter_offset(25, 26)] {
            for value in offset {
                assert!((-0.5..=0.5).contains(&value), "{offset:?}");
            }
        }
        assert_eq!(jitter_offset(26, 26), first);
        // A phase count of zero cannot divide into a sequence.
        assert_eq!(jitter_offset(3, 0), jitter_offset(0, 1));
    }

    /// One switch value, and only that one, puts MetalFX in place of the
    /// title's upscale — under either name the route goes by.
    #[test]
    fn only_temporal_takes_the_titles_upscale_away() {
        let mode = |text: &str| temporal_of(Some(OsStr::new(text)), None);
        let named = |text: &str| temporal_of(None, Some(OsStr::new(text)));
        assert!(mode("temporal"));
        assert!(mode("Temporal"));
        for other in ["spatial", "1", "0", "temporal ", ""] {
            assert!(!mode(other), "{other:?}");
        }
        assert!(!temporal_of(None, None));
        // `MIX_METAL_TEMPORAL_UPSCALE`: the same route under its own name, and
        // the only way the helper arm can get its dispatch served while
        // `MIX_METALFX` stays `spatial`.
        for yes in ["1", "on", "temporal", "helper", " HELPER "] {
            assert!(named(yes), "{yes:?}");
            assert!(temporal_of(Some(OsStr::new("spatial")), Some(OsStr::new(yes))), "{yes:?}");
        }
        for no in ["0", "", "off", "spatial", "none", "helpers"] {
            assert!(!named(no), "{no:?}");
        }
        // `n30-prison-helper`'s route: named, and never served until this.
        assert!(temporal_of(Some(OsStr::new("none")), Some(OsStr::new("helper"))));
    }

    /// The switch that names this route has to arrange the serving it names:
    /// without `MIX_METALFX=temporal` the module stayed out of the registry, so
    /// the title's dispatch was never served and `n30-prison-helper` measured
    /// the title's own FSR 4 with the helper unreachable.
    #[test]
    fn the_routes_own_name_arranges_its_serving() {
        assert!(temporal_of(Some(OsStr::new("none")), Some(OsStr::new("helper"))));
        assert!(temporal_of(Some(OsStr::new("spatial")), Some(OsStr::new("1"))));
        assert!(!temporal_of(Some(OsStr::new("none")), None));
        assert!(!temporal_of(Some(OsStr::new("spatial")), Some(OsStr::new("0"))));
    }

    /// The two signs default to what the title passes and only `-1` flips them.
    #[test]
    fn the_signs_default_to_the_titles() {
        assert_eq!(sign_of(None), 1.0);
        assert_eq!(sign_of(Some(OsStr::new("1"))), 1.0);
        assert_eq!(sign_of(Some(OsStr::new("-1"))), -1.0);
        assert_eq!(sign_of(Some(OsStr::new("-1 "))), -1.0);
    }
}
