//! Native material and lighting diagnostics. Readbacks belong in the
//! external folder named by VICTORY_METAL_PROBE_DIR.

use super::{Recording, Root, This};
use crate::metal::format::mtl;
use crate::metal::{SharedBuffer, texture::MetalTexture};
use crate::pipeline::metal::{
    CHECK_PROBE_GEOMETRY, FINAL_GATHER_0, FINAL_GATHER_1, INDIRECT_FRAME_STATISTICS, INDIRECT_SPATIAL_FILTER_STD,
    INJECT_PROBE_RADIANCE, MetalPipeline, PRIMARY_PROBE_WITH_FAR, REFLECTION_RAY_BUDGET, REGISTER_PROBE_REQUESTS,
    RESOLVE_PROBE_RAY_MISS, TAA_RESOLVE, UPDATE_PROBE_GRID, injection_trace_on, probe_allocation_trace_on, probe_geometry_trace_on,
    probe_material_trace, ray_miss_trace_on,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use victory_shader::{
    emit::root::Visibility,
    native::{ResourceType, RootType, UsedResource},
};

const SKIN_ATLAS: (u8, u32) = (0, 968);
const ATLAS_SHAPES: [[u32; 3]; 2] = [[6384, 75, 1], [7680, 90, 1]];
const TILE_LIST_SHAPES: [[u32; 3]; 2] = [[134, 75, 13], [160, 90, 13]];
const SCREEN_PROBE_RESOLVE: &str = "34fb51b8a0312e82";
const INDIRECT_BILATERAL_BLUR: &str = "dce085c07b9414b6";
const INDIRECT_SPATIAL_FILTER: &str = "ff6fdf23ce0b9048";
const ACTIVATE_PROBES: &str = "b538852f58c99307";
const ACTIVATE_RAYS: &str = "39f0e9aeb156a61c";
const FILTER_PROBE_RADIANCE: &str = "8cb27ccf2d50c606";
const PREFILTER_PROBE_RADIANCE: &str = "17e736204a05a105";
const EVALUATE_BINNED_RAYS: &str = "cb6adcc6da2613ff";
const GENERATE_SHADER_BINS: &str = "ffdb43445541c981";
const GENERATE_PRIMARY_SHADER_BINS: &str = "0b66319d2ec8ee68";
const TRACE_MIXED_PROBE_RAYS: &str = "f22a76fcb967ee59";
const DUMMY_RAY_RESOLVE: &str = "a9c43aa1a29e7b32";

fn shape(texture: &MetalTexture) -> [u32; 3] {
    [texture.width, texture.height, texture.depth_or_layers]
}

fn hdr_probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_HDR"))
}

fn trace_hdr(frame: u64) -> bool {
    hdr_probe_on() && settings().is_some_and(|(at, _)| at.frame() == Some(frame))
}

fn taa_guides_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_METAL_TRACE_TAA_GUIDES"))
}

fn sun_probe_on() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_SUN"))
}

fn trace_sun(frame: u64) -> bool {
    sun_probe_on() && settings().and_then(|(at, _)| at.frame())
        .is_some_and(|first| (first..=first.saturating_add(24)).contains(&frame))
}

fn sun_writers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_METAL_TRACE_SUN_WRITERS"))
}

fn trace_sun_writers(frame: u64) -> bool {
    sun_writers_on() && settings().and_then(|(at, _)| at.frame()) == Some(frame)
}

fn is_sun_mask(texture: &MetalTexture) -> bool {
    (texture.format == mtl::BGR5A1_UNORM || texture.expanded_packed_color())
        && matches!(shape(texture), [1066, 600, 1] | [1280, 720, 1])
}

fn directional_probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_DIRECTIONAL"))
}

fn irradiance_probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_IRRADIANCE"))
}

fn light_resolve_probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_LIGHT_RESOLVE"))
}

fn screen_probe_stage(pipeline: &crate::pipeline::metal::MetalPipeline) -> Option<(u64, &'static str)> {
    if !light_resolve_probe_on() {
        return None;
    }
    let frame = crate::frame::current();
    if settings().and_then(|(asked, _)| asked.frame()) != Some(frame) {
        return None;
    }
    let (shader, _) = pipeline.stages.first()?;
    let stage = match shader.hash.as_str() {
        ACTIVATE_RAYS => "activate-rays",
        "aff1236477734c5c" => "evaluate-ray-requests",
        "cb6adcc6da2613ff" => "evaluate-binned-ray-requests",
        "66d8f8f6a74feddb" => "generate-ray-bins",
        "ffdb43445541c981" => "generate-shader-bins",
        "0f9382de73901605" => "trace-shared-bvh",
        "ca91c1392fd098a4" => "trace-shared-bvh-with-far",
        "f76abe011ea678b3" => "trace-mixed-bvh",
        "d5f6125b52723fc9" => "trace-mixed-bvh-with-far",
        "3adb6fc86da11a5b" => "trace-binned-shared-bvh",
        "306e8053bb5c7b83" => "trace-binned-shared-bvh-with-far",
        "9ac4b1d124bf5473" => "trace-binned-mixed-bvh",
        "f22a76fcb967ee59" => "trace-binned-mixed-bvh-with-far",
        "05767b5d544b0c7a" => "trace-voxels",
        "a953d5b93efe8424" => "trace-fallback",
        "342bb35d9dcadea5" => "resolve-voxel-rays",
        "75aa1158d1443760" => "resolve-probe-gbuffer",
        INJECT_PROBE_RADIANCE => "inject-probe-radiance",
        FILTER_PROBE_RADIANCE => "filter-probe-radiance",
        PREFILTER_PROBE_RADIANCE => "prefilter-probe-radiance",
        _ => return None,
    };
    Some((frame, stage))
}

fn packed_light_target(texture: &MetalTexture) -> bool {
    texture.format == mtl::R32_UINT
        && matches!(shape(texture), [1066, 600, 1] | [1280, 720, 1])
}

fn directional_shadow(hash: &str) -> bool {
    matches!(hash,
        "e9c39e7efe3c508d" | "43ce3255529b200a" | "c2d3fdeffa839418"
        | "d50c03da6d935d87" | "881646f629ed5b13" | "b1e1f8b58b12a8bb"
        | "a96bb7e19625fc8d" | "fb515ca95d694c18" | "1250dc0656b3c091"
        | "ffd9788ba9fec033" | "7ec122fc9eedf367" | "534b3645dd344ab2"
        | "813783478ebb80e6"
    )
}

fn packed_clothing_culler(hash: &str) -> bool {
    matches!(hash, "9f017d9011377efa" | "0452fc2d2e2fc4c3")
}

fn is_hdr_scene_target(texture: &MetalTexture) -> bool {
    matches!(
        texture.format,
        mtl::RGBA16_FLOAT | mtl::RG11B10_FLOAT | mtl::RGB9E5_FLOAT
    ) && matches!(
        shape(texture),
        [533, 300, 1] | [640, 360, 1] | [1066, 600, 1] | [1280, 720, 1]
    )
}

fn skin_shader(
    pipeline: &crate::pipeline::metal::MetalPipeline,
) -> Option<&crate::pipeline::Shader> {
    pipeline.stages.iter().find_map(|(shader, stage)| {
        (*stage == Visibility::Pixel
            && matches!(
                shader.hash.as_str(),
                "355dc0e2e6c6be4e" | "ceb1dd7abc4d2de3" | "677ea27c05f1a634" | "5a53c4e2b9144bea"
            ))
        .then_some(shader.as_ref())
    })
}

fn reflected_srv(shader: &crate::pipeline::Shader, (slot, offset): (u8, u32)) -> bool {
    shader.translated().is_some_and(|translated| {
        translated.used.iter().any(|u| {
            u.kind == ResourceType::Srv
                && u.root == RootType::Table
                && (u.slot, u.table_offset_dwords) == (slot, offset)
        })
    })
}

enum ProbeAt {
    Absolute(u64),
    AfterComposite(u64),
    Requested { marker: PathBuf, twice: bool },
}

impl ProbeAt {
    fn frame(&self) -> Option<u64> {
        match self {
            Self::Absolute(frame) => Some(*frame),
            Self::AfterComposite(offset) => post_anchor()?.checked_add(*offset),
            Self::Requested { marker, twice } => requested_frame(marker, *twice).map(|(frame, _)| frame),
        }
    }
}

/// Check the marker once a frame. Two-capture mode consumes the marker when
/// it arms a frame so a later marker can request a second capture.
fn requested_frame(marker: &std::path::Path, twice: bool) -> Option<(u64, u32)> {
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    static CAPTURE: AtomicU64 = AtomicU64::new(0);
    static SECOND: AtomicU64 = AtomicU64::new(0);
    let second = if twice { SECOND.load(Ordering::Acquire) } else { 0 };
    if second != 0 {
        return Some((second, 2));
    }
    let at = CAPTURE.load(Ordering::Acquire);
    let frame = crate::frame::current();
    if at != 0 && (!twice || frame <= at) {
        return Some((at, 1));
    }
    if twice && at != 0
        && (crate::pipeline::metal::shadow_comparison_on() || crate::pipeline::metal::shadow_filter_comparison_on() || sun_writers_on())
    {
        let next = at.saturating_add(1);
        if SECOND.compare_exchange(0, next, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            tracing::info!(frame = next, "metal target probe armed adjacent checkerboard comparison");
        }
        return Some((next, 2));
    }
    if CHECKED.load(Ordering::Relaxed) >= frame
        || CHECKED.fetch_max(frame, Ordering::Relaxed) >= frame
        || !marker.is_file()
    {
        return None;
    }
    if twice && std::fs::remove_file(marker).is_err() {
        return None;
    }
    let next = crate::frame::current().saturating_add(1);
    let (slot, bit) = if at == 0 { (&CAPTURE, 1) } else { (&SECOND, 2) };
    match slot.compare_exchange(0, next, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            tracing::info!(frame = next, "metal target probe armed by capture-next-frame marker");
            Some((next, bit))
        }
        Err(at) => Some((at, bit)),
    }
}

fn arm_emissive_probe(marker: &std::path::Path, twice: bool, frame: u64) {
    static REQUESTED: Mutex<(u64, bool)> = Mutex::new((0, false));
    let mut state = REQUESTED.lock().unwrap_or_else(|error| error.into_inner());
    let (first, done) = *state;
    if done || (first != 0 && (!twice || frame < first.saturating_add(8))) || marker.is_file() {
        return;
    }
    if std::fs::write(marker, []).is_ok() {
        *state = if first == 0 { (frame, false) } else { (first, true) };
        tracing::info!(frame, "metal target probe requested after emissive texture bind");
    }
}

pub(super) fn compare_checkerboard_this_frame() -> bool {
    packed_shadow_detail_on()
        && settings().is_some_and(|(at, _)| match at {
            ProbeAt::Requested { marker, twice: true } => {
                requested_frame(marker, true) == Some((crate::frame::current(), 2))
            }
            _ => false,
        })
}

fn settings() -> Option<&'static (ProbeAt, PathBuf)> {
    static SETTINGS: OnceLock<Option<(ProbeAt, PathBuf)>> = OnceLock::new();
    SETTINGS
        .get_or_init(|| {
            let folder = PathBuf::from(std::env::var_os("VICTORY_METAL_PROBE_DIR")?);
            if !folder.is_absolute() {
                return None;
            }
            let value = std::env::var("VICTORY_METAL_PROBE_FRAME").ok()?;
            let at = if matches!(value.as_str(), "request" | "request:2") {
                ProbeAt::Requested { marker: folder.join("capture-next-frame"), twice: value == "request:2" }
            } else if let Some(offset) = value.strip_prefix('+') {
                ProbeAt::AfterComposite(offset.parse().ok()?)
            } else {
                let frame = value.parse().ok()?;
                if frame == 0 {
                    return None;
                }
                ProbeAt::Absolute(frame)
            };
            Some((at, folder))
        })
        .as_ref()
}

pub(super) struct TargetDump {
    buffer: SharedBuffer,
    len: usize,
    path: PathBuf,
    saved: AtomicBool,
    _texture: Option<Arc<MetalTexture>>,
}

#[derive(Clone, Copy)]
enum DrawSample {
    CharacterRows { sequence: u32, packed_inputs: bool },
    ColorPatch { origin: [u32; 2], buffer: u64, sequence: u32 },
    ScenePatch([u32; 2]),
}

struct ScenePatchSeries {
    first: u64,
    last: u64,
    origin: [u32; 2],
    gather_relative: bool,
}

static SCENE_GATHER_ANCHOR: AtomicU64 = AtomicU64::new(0);
static GATHER_BUFFER_RANGES: Mutex<BTreeMap<(u64, u64), (u8, u32)>> = Mutex::new(BTreeMap::new());
static PROBE_GEOMETRY_RANGES: Mutex<BTreeMap<(u64, u64), &'static str>> = Mutex::new(BTreeMap::new());

impl ScenePatchSeries {
    fn contains(&self, frame: u64) -> bool {
        let frame = if self.gather_relative {
            let anchor = SCENE_GATHER_ANCHOR.load(Ordering::Acquire);
            (anchor > 0).then_some(anchor).and_then(|anchor| frame.checked_sub(anchor))
        } else {
            Some(frame)
        };
        frame.is_some_and(|frame| (self.first..=self.last).contains(&frame))
    }
}

fn scene_patch_series() -> Option<&'static ScenePatchSeries> {
    static SERIES: OnceLock<Option<ScenePatchSeries>> = OnceLock::new();
    SERIES.get_or_init(|| {
        if !cfg!(feature = "diagnostics") {
            return None;
        }
        let value = std::env::var("VICTORY_METAL_SCENE_PATCH_SERIES").ok()?;
        let mut parts = value.split(',').map(str::trim);
        let start = parts.next()?;
        let gather_relative = start.starts_with("gather:");
        let first: u64 = start.strip_prefix("gather:").unwrap_or(start).parse().ok()?;
        let last: u64 = parts.next()?.parse().ok()?;
        let origin = [parts.next()?.parse().ok()?, parts.next()?.parse().ok()?];
        (parts.next().is_none() && (gather_relative || first > 0) && last.checked_sub(first)? < 512)
            .then_some(ScenePatchSeries { first, last, origin, gather_relative })
    }).as_ref()
}

fn scene_patch_producers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_PRODUCERS"))
}

fn scene_patch_producers(frame: u64) -> Option<&'static ScenePatchSeries> {
    if !scene_patch_producers_on() {
        return None;
    }
    scene_patch_series().filter(|s| s.contains(frame))
}

fn scene_gather_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_GATHER"))
}

fn trace_scene_gather(frame: u64) -> bool {
    scene_gather_on() && scene_patch_producers(frame).is_some() && sparse_gather_frame(frame)
}

fn sparse_gather_frame(frame: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_GATHER_SPARSE"))
        || gather_atlas_frame(frame)
}

fn gather_buffer_writers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics")
        && crate::switch::on("VICTORY_METAL_SCENE_PATCH_GATHER_BUFFER_WRITERS"))
}

fn gather_buffer_stages_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics")
        && crate::switch::on("VICTORY_METAL_SCENE_PATCH_GATHER_BUFFER_STAGES"))
}

fn probe_geometry_frame(frame: u64) -> bool {
    probe_geometry_trace_on() && trace_scene_gather(frame) && gather_atlas_frame(frame)
}

fn gather_atlas_frame(frame: u64) -> bool {
    static STRIDE: OnceLock<u64> = OnceLock::new();
    let stride = *STRIDE.get_or_init(|| {
        std::env::var("VICTORY_METAL_SCENE_PATCH_GATHER_ATLAS_STRIDE").ok()
            .and_then(|value| value.parse().ok()).filter(|stride| *stride > 0).unwrap_or(1)
    });
    frame.is_multiple_of(stride)
}

fn ray_dispatch_trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_METAL_SCENE_PATCH_RAY_DISPATCH"))
}

fn scene_gather_stage(pipeline: &crate::pipeline::metal::MetalPipeline) -> Option<(u64, &'static str)> {
    let frame = crate::frame::current();
    if !trace_scene_gather(frame) {
        return None;
    }
    let (shader, _) = pipeline.stages.first()?;
    match shader.hash.as_str() {
        FINAL_GATHER_0 => Some((frame, "gather-0-inputs")),
        FINAL_GATHER_1 => Some((frame, "gather-1-inputs")),
        _ => None,
    }
}

pub(crate) fn gather_store_trace_origin(shader: &str) -> Option<[u32; 2]> {
    if shader == TAA_RESOLVE {
        static ORIGIN: OnceLock<Option<[u32; 2]>> = OnceLock::new();
        return *ORIGIN.get_or_init(|| {
            if !cfg!(feature = "diagnostics") || !hdr_probe_on() {
                return None;
            }
            let value = std::env::var("VICTORY_METAL_TRACE_TAA_TAPS").ok()?;
            let (x, y) = value.split_once(',')?;
            Some([x.trim().parse().ok()?, y.trim().parse().ok()?])
        });
    }
    let series = scene_patch_series()?;
    if shader == INDIRECT_FRAME_STATISTICS {
        static HISTORY: OnceLock<bool> = OnceLock::new();
        return (*HISTORY.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_TEMPORAL_HISTORY"))
            && scene_patch_producers_on()).then_some(series.origin);
    }
    if shader == REFLECTION_RAY_BUDGET {
        static BUDGET: OnceLock<bool> = OnceLock::new();
        return (*BUDGET.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_REFLECTION_BUDGET"))
            && scene_patch_producers_on()).then_some(series.origin);
    }
    if shader == INDIRECT_SPATIAL_FILTER_STD {
        static SPATIAL: OnceLock<bool> = OnceLock::new();
        return (*SPATIAL.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_SPATIAL_TAPS"))
            && scene_patch_producers_on()).then_some(series.origin);
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_GATHER_STORES")) {
        return None;
    }
    (scene_gather_on() && scene_patch_producers_on()).then_some(series.origin)
}

pub(super) struct PostDraw {
    sample: Option<DrawSample>,
    frame: u64,
    stage: &'static str,
    target: Arc<MetalTexture>,
    level: u32,
}

pub(super) struct SunProbe {
    frame: u64,
    stage: &'static str,
    target: Arc<MetalTexture>,
    filtered: Option<Arc<MetalTexture>>,
    with_arguments: bool,
}

#[derive(Clone, Copy)]
pub(super) enum DepthMeshDispatch {
    Direct([u32; 3]),
    Indirect {
        address: u64,
        records: (u64, u64),
        stride: u32,
        max: u32,
        count: Option<(u64, (u64, u64))>,
    },
}

fn post_folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = PathBuf::from(std::env::var_os("VICTORY_METAL_POST_PROBE_DIR")?);
            if !folder.is_absolute() {
                return None;
            }
            if let Err(error) = std::fs::create_dir_all(&folder) {
                tracing::warn!(?folder, %error, "metal could not create the post probe directory");
                return None;
            }
            Some(folder)
        })
        .as_ref()
}

struct PostFrames {
    first: Option<u64>,
    captured: [u32; 6],
}

static POST_FRAMES: Mutex<PostFrames> = Mutex::new(PostFrames {
    first: None,
    captured: [0; 6],
});

fn post_anchor() -> Option<u64> {
    POST_FRAMES.lock().unwrap_or_else(|e| e.into_inner()).first
}

fn post_sample(first: Option<u64>, frame: u64) -> Option<u32> {
    let relative = frame.checked_sub(first?)?;
    (relative <= 256 && relative % 16 == 0).then(|| 1 << (relative / 16))
}

fn post_capture(stage: &'static str, frame: u64) -> bool {
    let mut frames = POST_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let state = match stage {
        "exposure" => 0,
        "composite" => 1,
        "lighting" => 2,
        "luminance-reduce" => 3,
        "histogram-reduce" => 4,
        "histogram-build" => 5,
        _ => return false,
    };
    if stage == "composite" && frames.first.is_none() {
        frames.first = Some(frame);
        tracing::info!(
            frame,
            "metal post probe anchored on first full-size composite"
        );
    }
    let bit = if (hdr_probe_on() || light_resolve_probe_on() || clothing_geometry_on())
        && let Some((at, _)) = settings()
    {
        let requested = match at {
            ProbeAt::Absolute(frame) => Some((*frame, 1)),
            ProbeAt::AfterComposite(offset) => frames.first.and_then(|first| first.checked_add(*offset)).map(|frame| (frame, 1)),
            ProbeAt::Requested { marker, twice } => requested_frame(marker, *twice),
        };
        let Some((requested_frame, bit)) = requested else { return false };
        if requested_frame != frame {
            return false;
        }
        bit
    } else {
        let Some(bit) = post_sample(frames.first, frame) else {
            return false;
        };
        bit
    };
    if frames.captured[state] & bit != 0 {
        return false;
    }
    frames.captured[state] |= bit;
    true
}

fn bake_capture() -> bool {
    static BAKES: AtomicU64 = AtomicU64::new(0);
    BAKES
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            (count < 2).then_some(count + 1)
        })
        .is_ok()
}

impl TargetDump {
    pub(super) fn gpu(&self) -> u64 {
        self.buffer.gpu
    }

    pub(super) fn finish(&self) {
        if self.saved.swap(true, Ordering::AcqRel) {
            return;
        }
        // The segment has completed, and owns the shared buffer until Drop.
        // SAFETY: the buffer is this segment's until it drops, and the slice is used within.
        let bytes = unsafe { std::slice::from_raw_parts(self.buffer.cpu as *const u8, self.len) };
        if let Some(frame) = self.path.file_stem().and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("primary-probe-traversal-frame"))
            .and_then(|frame| frame.parse::<u64>().ok())
        {
            super::bvh::inspect_primary_page_misses(frame, bytes);
        }
        match std::fs::write(&self.path, bytes) {
            Ok(()) => {
                tracing::info!(path = %self.path.display(), bytes = self.len, "metal target probe saved")
            }
            Err(error) => tracing::warn!(%error, "metal target probe write failed"),
        }
    }
}

pub(super) fn checkerboard_sample_capture() -> Option<TargetDump> {
    static CAPTURED: AtomicU64 = AtomicU64::new(0);
    shadow_trace_capture(&CAPTURED, "shadow-comparison-samples")
}

pub(super) fn pppc_trace_capture() -> Option<TargetDump> {
    use victory_shader::emit::PppcTrace;
    static CAPTURED: AtomicU64 = AtomicU64::new(0);
    let name = match crate::pipeline::metal::pppc_trace() {
        PppcTrace::Off => return None,
        PppcTrace::Resampling => "pppc-branch",
        PppcTrace::Mask => "pppc-mask",
    };
    shadow_trace_capture(&CAPTURED, name)
}

pub(super) fn gather_store_capture(pipeline: &MetalPipeline) -> Option<(&'static MetalPipeline, TargetDump)> {
    static CAPTURED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    let trace = pipeline.gather_store_pipeline()?;
    let (shader, _) = pipeline.stages.first()?;
    let frame = crate::frame::current();
    if shader.hash == TAA_RESOLVE && trace_hdr(frame) {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!("taa-history-taps-seq{seq}");
        let dump = compute_trace_dump(post_folder()?, &name, frame, victory_shader::emit::TAA_HISTORY_TRACE_RECORDS)?;
        return Some((trace, dump));
    }
    let sequenced = match shader.hash.as_str() {
        REFLECTION_RAY_BUDGET => Some(("reflection-budget-decisions", victory_shader::emit::REFLECTION_BUDGET_TRACE_RECORDS)),
        INDIRECT_FRAME_STATISTICS => Some(("indirect-temporal-history", victory_shader::emit::TEMPORAL_HISTORY_TRACE_RECORDS)),
        _ => None,
    };
    if let Some((prefix, capacity)) = sequenced {
        scene_patch_producers(frame)?;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!("{prefix}-seq{seq}");
        let dump = compute_trace_dump(post_folder()?, &name, frame, capacity)?;
        return Some((trace, dump));
    }
    if let Some((_, mode)) = probe_material_trace(&shader.hash) {
        if !trace_scene_gather(frame) || !gather_atlas_frame(frame) {
            return None;
        }
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let prefix = if mode == victory_shader::emit::ProbeMaterialTrace::StandardHits {
            "probe-material-hits"
        } else {
            "probe-material"
        };
        let name = format!("{prefix}-{}-seq{seq}", shader.hash);
        let dump = compute_trace_dump(post_folder()?, &name, frame, victory_shader::emit::PROBE_MATERIAL_TRACE_RECORDS)?;
        return Some((trace, dump));
    }
    let (variant, name) = match shader.hash.as_str() {
        INJECT_PROBE_RADIANCE if trace_scene_gather(frame) && gather_atlas_frame(frame) => (2, "probe-inject-samples"),
        RESOLVE_PROBE_RAY_MISS if trace_scene_gather(frame) && gather_atlas_frame(frame) => (3, "probe-ray-miss-samples"),
        REGISTER_PROBE_REQUESTS if trace_scene_gather(frame) && gather_atlas_frame(frame) => (4, "probe-allocation-requests"),
        UPDATE_PROBE_GRID if trace_scene_gather(frame) && gather_atlas_frame(frame) => (5, "probe-grid-update"),
        CHECK_PROBE_GEOMETRY if probe_geometry_frame(frame) => (6, "probe-geometry-stores"),
        PRIMARY_PROBE_WITH_FAR if trace_scene_gather(frame) && gather_atlas_frame(frame) => (7, "primary-probe-traversal"),
        INDIRECT_SPATIAL_FILTER_STD if scene_patch_producers(frame).is_some() => (8, "indirect-spatial-taps"),
        FINAL_GATHER_0 if trace_scene_gather(frame) => (0, "gather-stores-0"),
        FINAL_GATHER_1 if trace_scene_gather(frame) => (1, "gather-stores-1"),
        _ => return None,
    };
    let folder = post_folder()?;
    if CAPTURED[variant].fetch_max(frame, Ordering::AcqRel) >= frame {
        return None;
    }
    let (name, capacity) = match variant {
        2 if crate::pipeline::metal::injection_tile_trace().is_some() => {
            ("probe-inject-tiles", victory_shader::emit::INJECTION_TILE_TRACE_RECORDS)
        }
        3 => {
            let name = if crate::pipeline::metal::ray_miss_taps().is_some() {
                "probe-ray-miss-taps"
            } else {
                name
            };
            (name, victory_shader::emit::SHADOW_SAMPLE_RECORDS)
        }
        7 => (name, victory_shader::emit::PRIMARY_TRAVERSAL_TRACE_RECORDS),
        _ => (name, victory_shader::emit::GATHER_STORE_TRACE_RECORDS),
    };
    let dump = compute_trace_dump(folder, name, frame, capacity)?;
    Some((trace, dump))
}

fn shadow_trace_capture(captured: &AtomicU64, name: &str) -> Option<TargetDump> {
    let frame = crate::frame::current();
    if settings().and_then(|(at, _)| at.frame()) != Some(frame) {
        return None;
    }
    let folder = post_folder()?;
    if captured.fetch_max(frame, Ordering::AcqRel) >= frame {
        return None;
    }
    compute_trace_dump(folder, name, frame, victory_shader::emit::SHADOW_SAMPLE_RECORDS)
}

fn compute_trace_dump(folder: &std::path::Path, name: &str, frame: u64, records: u32) -> Option<TargetDump> {
    use victory_shader::emit::{SHADOW_SAMPLE_HEADER_BYTES, SHADOW_SAMPLE_RECORD_BYTES};
    let len = (SHADOW_SAMPLE_HEADER_BYTES + SHADOW_SAMPLE_RECORD_BYTES * records) as usize;
    let buffer = crate::metal::metal()?.new_buffer(len)?;
    Some(TargetDump {
        buffer,
        len,
        path: folder.join(format!("{name}-frame{frame}.bin")),
        saved: AtomicBool::new(false),
        _texture: None,
    })
}

impl Drop for TargetDump {
    fn drop(&mut self) {
        if let Some(m) = crate::metal::metal() {
            m.release(self.buffer.handle);
        }
    }
}

impl Recording {
    /// Trace GPU-compressed textures by the title address and native object
    /// so their producers can be matched to the later material bindings.
    pub(super) fn probe_block_upload(
        from: &MetalTexture,
        to: &MetalTexture,
        level: u32,
        slice: u32,
        size: [u32; 3],
    ) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_BLOCK_WRITES")) {
            return;
        }
        static SEEN: Mutex<BTreeSet<(usize, crate::metal::Handle, u32, u32)>> = Mutex::new(BTreeSet::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 2048 || !seen.insert((to.memory, to.handle, level, slice)) {
            return;
        }
        tracing::info!(frame = crate::frame::current(), source = from.handle, target = to.handle,
            memory = to.memory, format = to.console_format, ?level, ?slice, ?size,
            width = to.width, height = to.height, mips = to.mips, first_mip = to.first_mip(),
            "metal GPU block-compressed texture write");
    }

    /// Identify the compute stages preparing these inputs by their bound UAVs.
    pub(super) fn probe_compute_writers(
        &mut self,
        shader: &crate::pipeline::Shader,
        used: &[UsedResource],
    ) {
        self.sun_probe = None;
        self.hdr_compute_probe = None;
        let frame = crate::frame::current();
        if frame > 0 && matches!(shader.hash.as_str(), FINAL_GATHER_0 | FINAL_GATHER_1)
            && scene_patch_series().is_some_and(|series| series.gather_relative)
            && SCENE_GATHER_ANCHOR.compare_exchange(0, frame, Ordering::AcqRel, Ordering::Acquire).is_ok()
        {
            tracing::info!(frame, "metal scene patch anchored on first Final Gather");
        }
        self.probe_packed_clothing_cull_writes(frame, shader);
        let directional = directional_probe_on() && directional_shadow(&shader.hash);
        if directional {
            static SEEN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
            if SEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(shader.hash.clone()) {
                tracing::info!(frame, hash = %shader.hash, "metal directional shadow dispatch bound");
            }
        }
        let (skin, post) = (settings(), post_folder());
        if skin.is_none() && post.is_none() {
            return;
        }
        let skin = skin.is_some_and(|(asked, _)| asked.frame() == Some(frame));
        let hdr = trace_hdr(frame);
        let post = post.is_some()
            && (hdr || (!light_resolve_probe_on() && post_sample(post_anchor(), frame).is_some()));
        let sun = trace_sun(frame);
        let irradiance = irradiance_probe_on() && settings().and_then(|(at, _)| at.frame())
            .is_some_and(|first| (first..=first.saturating_add(2)).contains(&frame));
        let scene_producers = scene_patch_producers(frame).is_some();
        let gather = scene_producers && trace_scene_gather(frame);
        if gather && gather_buffer_writers_on() {
            self.probe_gather_buffer_writers(frame, shader, used);
        }
        if !skin && !post && !sun && !irradiance && !scene_producers {
            return;
        }
        let Some((start, end, step, heap)) = self.heap_spans[0] else {
            return;
        };
        if post && shader.hash == "214cae4f6e1ef745" && post_capture("histogram-build", frame) {
            self.probe_histogram_builder(frame);
        }
        for u in used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table)
        {
            let Some(Root::Table(table)) = self.roots[1].get(usize::from(u.slot)) else {
                continue;
            };
            let at = table + u64::from(u.table_offset_dwords) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let Some(texture) = heap.tex_at(((at - start) / step) as u32) else {
                continue;
            };
            if scene_producers && packed_light_target(&texture) {
                tracing::info!(frame, hash = %shader.hash, slot = u.slot, word = u.table_offset_dwords,
                    handle = texture.handle, memory = texture.memory, "metal scene patch packed-light writer");
            }
            let actual = shape(&texture);
            if gather && (scene_gather_tile_target(&texture) || is_hdr_scene_target(&texture)
                || (gather_scene_format(texture.format) && scene_patch_origin([texture.width, texture.height], [0; 2]).is_some()))
            {
                tracing::info!(frame, hash = %shader.hash, slot = u.slot, word = u.table_offset_dwords,
                    handle = texture.handle, memory = texture.memory, format = texture.format,
                    ?actual, "metal Final Gather input candidate writer");
            }
            if skin && is_sun_mask(&texture) && trace_sun_writers(frame) {
                self.probe_sun_binding(frame, "compute", &shader.hash, u.slot, u.table_offset_dwords, &texture);
            }
            if skin && packed_shadow_detail_on() && actual == [2048, 1264, 1]
                && matches!(texture.format, mtl::R8_UINT | mtl::R8_UNORM)
            {
                tracing::info!(frame, hash = %shader.hash, handle = texture.handle, memory = texture.memory,
                    slot = u.slot, offset = u.table_offset_dwords, "metal packed shadow detail writer");
                if self.hdr_compute_probe.as_ref().is_none_or(|p| !p.stage.starts_with("packed-shadow-detail")) {
                    self.probe_packed_shadow_writer(frame, &shader.hash, &texture);
                }
                continue;
            }
            if irradiance && packed_light_target(&texture) {
                tracing::info!(frame, hash = %shader.hash, handle = texture.handle,
                    memory = texture.memory, slot = u.slot, offset = u.table_offset_dwords,
                    "metal packed light candidate compute writer");
                if light_resolve_probe_on() {
                    self.probe_hdr_compute(frame, shader, used, (u.slot, u.table_offset_dwords), &texture);
                }
            }
            if directional && hdr {
                tracing::info!(frame, hash = %shader.hash, ?actual, handle = texture.handle,
                    slot = u.slot, offset = u.table_offset_dwords, format = texture.format,
                    "metal directional shadow UAV");
                self.probe_hdr_compute(frame, shader, used, (u.slot, u.table_offset_dwords), &texture);
            }
            if hdr && is_hdr_scene_target(&texture) {
                tracing::info!(frame, hash = %shader.hash, ?actual, handle = texture.handle,
                    slot = u.slot, offset = u.table_offset_dwords, format = texture.format,
                    "metal HDR scene compute writer");
                self.probe_hdr_compute(frame, shader, used, (u.slot, u.table_offset_dwords), &texture);
            }
            if skin
                && texture.format == mtl::R32_UINT
                && (ATLAS_SHAPES.contains(&actual) || TILE_LIST_SHAPES.contains(&actual))
            {
                tracing::info!(frame, hash = %shader.hash, ?actual, handle = texture.handle,
                    slot = u.slot, offset = u.table_offset_dwords, "metal skin probe producer UAV");
                if hdr && ATLAS_SHAPES.contains(&actual) {
                    self.probe_hdr_compute(frame, shader, used, (u.slot, u.table_offset_dwords), &texture);
                }
            }
            if (skin || post || sun) && u.slot == 0 && u.table_offset_dwords == 496
                && (texture.format == mtl::BGR5A1_UNORM || texture.expanded_packed_color())
            {
                self.probe_sun_mask(frame, shader.hash.as_str(), &texture);
            }
            if texture.usage & 2 == 0
                && matches!(texture.format, mtl::BGR5A1_UNORM | mtl::ABGR4_UNORM)
            {
                static PACKED: Mutex<BTreeSet<(u64, String)>> = Mutex::new(BTreeSet::new());
                let mut seen = PACKED.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 32 && seen.insert((texture.handle, shader.hash.clone())) {
                    tracing::info!(frame, hash = %shader.hash, ?actual, handle = texture.handle,
                        slot = u.slot, offset = u.table_offset_dwords, format = texture.format,
                        "metal packed UAV probe: bound texture lacks shader-write usage");
                }
            }
            if post && texture.format == mtl::RGBA32_FLOAT && matches!(actual, [1 | 5, 1, 1]) {
                tracing::info!(frame, hash = %shader.hash, ?actual, handle = texture.handle,
                    slot = u.slot, offset = u.table_offset_dwords, "metal post probe producer UAV");
                if actual == [5, 1, 1] && shader.hash == "92298455bb30ed0e"
                    && post_capture("luminance-reduce", frame)
                {
                    self.probe_luminance_inputs(frame);
                }
                if actual == [1, 1, 1] && shader.hash == "e622b718b6d9b057"
                    && post_capture("histogram-reduce", frame)
                {
                    self.probe_histogram_inputs(frame);
                }
            }
        }
    }

    fn probe_packed_clothing_cull_writes(&mut self, frame: u64, shader: &crate::pipeline::Shader) {
        if !packed_clothing_culler(&shader.hash) {
            return;
        }
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_CULLING"))
            || !trace_clothing_geometry(frame)
        {
            return;
        }
        let trace = self.preskin_trace_position();
        let Some(Root::Table(table)) = self.roots[1].first() else { return };
        let range = |dword: u64| {
            let view = crate::descriptor::view(table.checked_add(dword * 4)?)?;
            crate::descriptor::host::buffer_range(&view)
        };
        let constants = match self.roots[1].get(1) {
            Some(Root::Constants(words)) => Some(words),
            _ => None,
        };
        tracing::info!(frame, hash = %shader.hash, bounds = ?range(0), culling = ?range(8),
            group_list = ?range(24), arguments = ?range(32), ?constants, ?trace,
            "metal pre-skinned mesh culling bindings");
    }

    fn packed_clothing_cull_capture(
        &self, pipeline: &crate::pipeline::metal::MetalPipeline,
    ) -> Option<(u64, String, (u64, u64))> {
        let (shader, _) = pipeline.stages.first()?;
        static ON: OnceLock<bool> = OnceLock::new();
        let frame = crate::frame::current();
        if !packed_clothing_culler(&shader.hash)
            || !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_CULL_RECORDS"))
            || !trace_clothing_geometry(frame)
        {
            return None;
        }
        let Root::Table(table) = self.roots[1].first()? else { return None };
        let range = |dword: u64| {
            let view = crate::descriptor::view(table.checked_add(dword * 4)?)?;
            crate::descriptor::host::buffer_range(&view)
        };
        let culling = range(8)?;
        let (group_list, _) = range(24)?;
        let stage = format!("cull-{}-{:x}-{group_list:x}", shader.hash, culling.0);
        Some((frame, stage, culling))
    }

    fn probe_packed_clothing_cull_records(
        &mut self, pipeline: &crate::pipeline::metal::MetalPipeline, phase: &str, groups: Option<[u32; 3]>,
    ) {
        let Some((frame, stage, (culling, culling_bytes))) = self.packed_clothing_cull_capture(pipeline) else { return };
        let Some(folder) = post_folder() else { return };
        let stage = format!("{stage}-{phase}");
        let offsets: &[u32] = if phase == "before" { &[8, 24, 32] } else { &[24, 32] };
        for &dword in offsets {
            self.probe_light_buffer(frame, &stage, (0, dword));
        }
        tracing::info!(frame, stage, ?groups, "metal captured packed clothing culling buffers");
        if phase != "before" || culling_bytes < 12 {
            return;
        }
        let Some(Root::Constants(words)) = self.roots[1].get(1) else { return };
        let Some(&slot) = words.get(1) else { return };
        let Some((start, end, step, _)) = self.heap_spans[0] else { return };
        let Some(at) = start.checked_add(u64::from(slot) * step).filter(|at| *at < end) else { return };
        let Some(view) = crate::descriptor::view(at) else { return };
        let Some((address, bytes)) = crate::descriptor::host::buffer_range(&view) else { return };
        let mut header = [0; 12];
        if !crate::host::read_into(culling as *const u8, &mut header) {
            return;
        }
        // The culling constants hold byte offsets for the parameter records
        // and the work items inside the bindless buffer.
        let record_offset = u64::from(u32::from_le_bytes(header[..4].try_into().unwrap()));
        let work_offset = u64::from(u32::from_le_bytes(header[8..12].try_into().unwrap()));
        for (name, offset) in [("records", record_offset), ("work", work_offset)] {
            let len = bytes.saturating_sub(offset).min(64 << 10);
            let path = folder.join(format!("buffer-{stage}-{name}-{offset:x}-frame{frame}.bin"));
            let captured = address.checked_add(offset).is_some_and(|source| self.probe_buffer_snapshot(source, len, path));
            tracing::info!(frame, stage, slot, address, bytes, name, offset, len, captured,
                "metal captured pre-skinned mesh work list");
        }
    }

    /// Snapshot the first use at each binding in the requested frame, before the GPU command.
    fn probe_sun_binding(&mut self, frame: u64, role: &'static str, hash: &str, slot: u8, word: u32,
        texture: &Arc<MetalTexture>) {
        type Binding = (&'static str, String, u8, u32, u64);
        static SEEN: Mutex<(u64, BTreeSet<Binding>)> = Mutex::new((0, BTreeSet::new()));
        let order = {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.0 != frame {
                *seen = (frame, BTreeSet::new());
            }
            if seen.1.len() >= 40 || !seen.1.insert((role, hash.to_owned(), slot, word, texture.handle)) {
                return;
            }
            seen.1.len()
        };
        self.end_pass();
        let name = format!("{order:02}-{role}-{hash}-slot{slot}-word{word}");
        tracing::info!(frame, order, role, hash, slot, word, handle = texture.handle, memory = texture.memory,
            format = texture.format, usage = texture.usage, "metal sun mask binding");
        if role == "lighting" && hash == "677ea27c05f1a634" {
            if let Some((address, bytes)) = self.probe_graphics_buffer_range(1, 32)
                && let Some(folder) = post_folder()
            {
                self.probe_buffer_snapshot(address, bytes.min(2048), folder.join(format!("sun-lighting-camera-frame{frame}.bin")));
            } else {
                self.probe_post_constants(frame, "sun-lighting-camera", 0, (1, 32));
            }
        }
        self.probe_post_image(frame, "sun-writer", &name, texture.clone(), 0);
    }

    fn probe_sun_mask(&mut self, frame: u64, hash: &str, texture: &Arc<MetalTexture>) {
        let with_arguments = sun_probe_on();
        let stage = if with_arguments {
            if !trace_sun(frame) {
                return;
            }
            match hash {
                "191ecaed66eea3b1" => "sun-cascade",
                "be6ce5d849d51127" => "sun-cascade-checkerboard",
                "ab5455fc6abb804f" => "sun-cascade-alpha",
                "922e1d0ee1e19a85" => "sun-cascade-alpha-checkerboard",
                "ce79e9eba7ae0348" => "sun-cascade-pppc",
                "20b78ee12ecdb57d" => "sun-cascade-checkerboard-pppc",
                "d7db57731ada919b" => "sun-cascade-alpha-pppc",
                "f133e35efed2a48a" => "sun-cascade-alpha-checkerboard-pppc",
                "fa0bd10a35bfef3c" => "sun-misc-alpha-pppc",
                _ => return,
            }
        } else if matches!(hash, "f133e35efed2a48a" | "ce79e9eba7ae0348") {
            "sun-mask"
        } else {
            return;
        };
        let pppc_tiles = stage == "sun-cascade-checkerboard-pppc"
            && crate::switch::on("VICTORY_METAL_TRACE_SUN_TILES")
            && post_image_stage_on(stage);
        // An indirect cascade can have zero work. Capture the PPPC tile trace
        // once for each explicit request so the first frame cannot use up both.
        let per_request = pppc_tiles
            && settings().is_some_and(|(at, _)| matches!(at, ProbeAt::Requested { twice: true, .. }));
        if per_request && settings().and_then(|(at, _)| at.frame()) != Some(frame) {
            return;
        }
        static CAPTURED: Mutex<BTreeSet<(&str, u64)>> = Mutex::new(BTreeSet::new());
        let key = (stage, if per_request { frame } else { 0 });
        if post_folder().is_none() || !CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).insert(key) {
            return;
        }
        tracing::info!(frame, stage, hash, handle = texture.handle, format = texture.format,
            usage = texture.usage, "metal sun mask probe before cascade write");
        self.probe_post_image(frame, stage, "before-cascade", texture.clone(), 0);
        let filtered = if pppc_tiles
            || (stage == "sun-cascade-checkerboard" && crate::switch::on("VICTORY_METAL_TRACE_SUN_TILES"))
        {
            self.probe_sun_tiles(frame, stage)
        } else {
            None
        };
        self.sun_probe = Some(SunProbe { frame, stage, target: texture.clone(), filtered, with_arguments });
    }

    fn probe_sun_tiles(&mut self, frame: u64, stage: &str) -> Option<Arc<MetalTexture>> {
        let folder = post_folder()?;
        // A five-bit selector picks an eight-byte offset record. The dispatch
        // adds its group index to that offset to fetch a packed 16x16 tile.
        let tile_inputs = [(1, 48, 4), (1, 8, 32 * 8), (0, 480, 128 << 10)];
        let pppc_inputs: &[(usize, u64, u64)] = if stage == "sun-cascade-checkerboard-pppc" {
            &[(1, 32, 128), (1, 56, 1024), (1, 72, 1024), (0, 80, 1536)]
        } else {
            &[]
        };
        let mask_trace = stage == "sun-cascade-checkerboard-pppc"
            && crate::pipeline::metal::pppc_trace() == victory_shader::emit::PppcTrace::Mask;
        let facing_inputs: &[(usize, u64, u64)] = if mask_trace {
            &[(1, 0, 0x120), (0, 40, 128 << 10)]
        } else {
            &[]
        };
        for &(slot, word, limit) in tile_inputs.iter().chain(pppc_inputs).chain(facing_inputs) {
            let Some(&Root::Table(table)) = self.roots[1].get(slot) else { continue };
            let Some(view) = crate::descriptor::view(table + word * 4) else { continue };
            let range = match *view {
                crate::descriptor::View::Constant(address, size) => Some((address, u64::from(size))),
                _ => crate::descriptor::host::buffer_range(&view),
            };
            let Some((address, size)) = range else { continue };
            let len = size.min(limit);
            let path = folder.join(format!("buffer-{stage}-slot{slot}-dword{word}-frame{frame}.bin"));
            let captured = self.probe_buffer_snapshot(address, len, path);
            tracing::info!(frame, slot, word, size, len, captured, "metal cascade tile input");
        }
        let &Root::Table(table) = self.roots[1].first()? else { return None };
        let (start, end, step, heap) = self.heap_spans[0]?;
        if stage == "sun-cascade-checkerboard-pppc" {
            // Capture the material and both packed normal inputs for the facing test.
            let material: &[u32] = if mask_trace {
                &[200, 240, 288, 464]
            } else {
                &[]
            };
            for word in [272, 296, 336, 344, 416].into_iter().chain(material.iter().copied()) {
                let Some(address) = table.checked_add(u64::from(word) * 4) else { continue };
                if !(start..end).contains(&address) {
                    continue;
                }
                let Some(texture) = heap.tex_at(((address - start) / step) as u32) else { continue };
                let desc = self.probe_srv_record(1, (0, word)).and_then(|(_, desc)| desc);
                let level = desc.map_or(0, |d| d[4]);
                tracing::info!(frame, stage, word, level, extent = ?shape(&texture), format = texture.format,
                    handle = texture.handle, ?desc, "metal cascade receiver input");
                if level >= texture.mips {
                    continue;
                }
                let name = format!("receiver-word{word}");
                if texture.format == mtl::DEPTH32_FLOAT_STENCIL8 {
                    let stencil = desc.is_some_and(|d| {
                        crate::metal::format::pixel(crate::resource::pc_format(d[0])) == mtl::X32_STENCIL8
                            || (d[0] == 0 && d[1] == 4 && d[6] == 1)
                    });
                    let format = if stencil { mtl::X32_STENCIL8 } else { texture.format };
                    if let Some(view) = texture.view((format, texture.kind, level, 1, 0, 1, 0)) {
                        let size = ((texture.width >> level).max(1), (texture.height >> level).max(1));
                        let path = format!("post-{stage}-{name}-frame{frame}");
                        self.probe_depth_view(texture, view.handle, size, folder, &path, stencil);
                    }
                } else {
                    self.probe_post_image(frame, stage, &name, texture, level);
                }
            }
        }
        let address = table.checked_add(504 * 4)?;
        if !(start..end).contains(&address) { return None; }
        let filtered = heap.tex_at(((address - start) / step) as u32)?;
        tracing::info!(frame, extent = ?shape(&filtered), format = filtered.format,
            "metal cascade filtered output");
        self.probe_post_image(frame, stage, "filtered-before", filtered.clone(), 0);
        Some(filtered)
    }

    fn probe_hdr_compute(
        &mut self,
        frame: u64,
        shader: &crate::pipeline::Shader,
        used: &[UsedResource],
        binding: (u8, u32),
        texture: &Arc<MetalTexture>,
    ) {
        if self.hdr_compute_probe.as_ref().is_some_and(|p| p.stage.starts_with("packed-shadow-detail")) {
            return;
        }
        let stage = match (shader.hash.as_str(), binding) {
            ("577248728544d74b", (1, 48)) => "scattering",
            ("731a39171b568298", (1, 96)) => "heat-haze",
            (TAA_RESOLVE, (1, 160)) => "taa-resolve",
            ("348e1e8c414c7eca", (1, 72)) => "sky-main",
            ("0a5ecfee6b79e13b", (1, 112)) => "shadow-atlas-0a5e",
            ("5cf00dc39042edaf", (1, 112)) => "shadow-atlas-5cf0",
            ("559d9f0184e15fe3", (1, 96)) => "shadow-atlas-raytrace",
            ("0ea6fac38d096770", (1, 24)) => "shadow-atlas-0ea6",
            (SCREEN_PROBE_RESOLVE, crate::ambient::LIGHT) if light_resolve_probe_on() => "screen-probe-diffuse",
            (FINAL_GATHER_0, (1, 112)) if light_resolve_probe_on() => "final-gather-0",
            (FINAL_GATHER_1, (1, 112)) if light_resolve_probe_on() => "final-gather-1",
            _ if directional_shadow(&shader.hash) && matches!(shape(texture), [1066, 600, 1] | [533, 300, 1]) => "directional-shadow",
            _ => return,
        };
        // The scene-color passes run at each requested HDR frame. Keep the larger
        // shadow and irradiance captures under their original per-run limit.
        let sample_frame = matches!(stage, "scattering" | "heat-haze" | "taa-resolve" | "sky-main").then_some(frame);
        static CAPTURED: Mutex<BTreeSet<(&str, Option<u64>)>> = Mutex::new(BTreeSet::new());
        if post_folder().is_none() || !CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).insert((stage, sample_frame)) {
            return;
        }
        self.probe_post_image(frame, stage, "before", texture.clone(), 0);
        let taa_guides = stage == "taa-resolve" && taa_guides_on();
        if taa_guides {
            self.probe_post_constants(frame, "taa-guides", 1, (1, 168));
        }
        if matches!(stage, "final-gather-0" | "final-gather-1") {
            for binding in [(1, 0), (1, 8)] {
                self.probe_light_buffer(frame, stage, binding);
            }
            self.probe_post_constants(frame, stage, 1, (1, 144));
        }
        if stage == "final-gather-0" {
            for binding in [(0, 224), (0, 248), (0, 384), (1, 24)] {
                self.probe_light_buffer(frame, stage, binding);
            }
        }
        if matches!(stage, "taa-resolve" | "screen-probe-diffuse" | "final-gather-0" | "final-gather-1") {
            for u in used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
                let binding = (u.slot, u.table_offset_dwords);
                let capture = match stage {
                    "screen-probe-diffuse" => matches!(binding, (0, 448 | 464 | 520 | 688) | (1, 16 | 48 | 120)),
                    "final-gather-0" => matches!(
                        binding,
                        (0, 416 | 448 | 464 | 632 | 688 | 736 | 752 | 800 | 856) | (1, 40 | 48 | 56 | 64 | 72 | 80)
                    ),
                    "final-gather-1" => false,
                    _ => true,
                };
                if !capture {
                    continue;
                }
                let Some((resource, desc)) = self.probe_srv_record(1, binding) else {
                    continue;
                };
                let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
                let Some(input) = crate::metal::texture::texture_as(resource, format) else { continue };
                let taa_guide = taa_guides && matches!(binding, (1, 32 | 40 | 72 | 80 | 88 | 104));
                if level >= input.mips || (stage == "taa-resolve" && !is_hdr_scene_target(&input) && !taa_guide) {
                    continue;
                }
                let readback_stage = if taa_guide { "taa-guides" } else { stage };
                tracing::info!(frame, stage = readback_stage, slot = u.slot, offset = u.table_offset_dwords,
                    handle = input.handle, format = input.format, ?desc, "metal HDR scene compute input");
                let name = format!("input-{}-{}", u.slot, u.table_offset_dwords);
                if crate::metal::format::has_depth(input.format) && (taa_guide || light_resolve_probe_on()) {
                    if input.kind != crate::metal::texture::kind::TWO
                        || input.depth_or_layers != 1
                        || input.samples != 1
                    {
                        continue;
                    }
                    let stencil = desc.is_some_and(|d| {
                        let format = crate::metal::format::pixel(crate::resource::pc_format(d[0]));
                        format == mtl::X32_STENCIL8 || (d[0] == 0 && d[1] == 4 && d[6] == 1)
                    });
                    let (format, plane) = if stencil {
                        (mtl::X32_STENCIL8, "stencil")
                    } else {
                        (input.format, "depth")
                    };
                    if let Some(view) = input.view((format, input.kind, level, 1, 0, 1, 0)) {
                        let size = ((input.width >> level).max(1), (input.height >> level).max(1));
                        let Some(folder) = post_folder() else { continue };
                        let name = format!("post-{readback_stage}-{name}-{plane}-frame{frame}");
                        // Match the dispatch's SRV read if an earlier UAV left the twin newer.
                        self.use_depth_twin(&input, crate::metal::texture::DEPTH, false);
                        self.probe_depth_view(input, view.handle, size, folder, &name, stencil);
                    }
                } else {
                    self.probe_post_image(frame, readback_stage, &name, input, level);
                }
            }
        }
        self.hdr_compute_probe = Some(PostDraw { frame, stage, target: texture.clone(), level: 0, sample: None });
    }

    fn probe_packed_shadow_writer(&mut self, frame: u64, hash: &str, texture: &Arc<MetalTexture>) {
        let stage = match hash {
            "0a5ecfee6b79e13b" => "packed-shadow-detail-generate-hair",
            "5cf00dc39042edaf" => "packed-shadow-detail-generate-checkerboard",
            "559d9f0184e15fe3" => "packed-shadow-detail-trace",
            "0ea6fac38d096770" => "packed-shadow-detail-denoise",
            _ => "packed-shadow-detail-other-writer",
        };
        static CAPTURED: Mutex<BTreeSet<(u64, &str)>> = Mutex::new(BTreeSet::new());
        if !CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).insert((frame, stage)) {
            return;
        }
        self.probe_post_image(frame, stage, "before", texture.clone(), 0);
        static INPUTS: OnceLock<bool> = OnceLock::new();
        if hash == "5cf00dc39042edaf"
            && *INPUTS.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_SHADOW_SOURCES"))
        {
            self.probe_checkerboard_sources(frame);
        }
        self.hdr_compute_probe = Some(PostDraw { frame, stage, target: texture.clone(), level: 0, sample: None });
    }

    fn probe_checkerboard_sources(&mut self, frame: u64) {
        const STAGE: &str = "packed-shadow-detail-checkerboard-sources";
        let Some(folder) = post_folder() else { return };
        let Some(Root::Table(table)) = self.roots[1].first() else { return };
        let table = *table;
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        // The root value points to the table start. The ISA addresses these slots
        // from that base, independently of the used-resource range metadata.
        for offset in [752, 880, 992, 1000, 1168, 1264] {
            let Some(at) = table.checked_add(u64::from(offset) * 4).filter(|at| (start..end).contains(at)) else {
                continue;
            };
            let Some((_, desc)) = self.probe_srv_record(1, (0, offset)) else { continue };
            let index = ((at - start) / step) as u32;
            let Some(input) = heap.tex_at(index).or_else(|| heap.depth_at(index).map(|(texture, _)| texture)) else {
                tracing::info!(frame, offset, index, "metal checkerboard source has no native texture");
                continue;
            };
            let level = desc.map_or(0, |words| words[4]);
            if level >= input.mips {
                continue;
            }
            tracing::info!(frame, offset, index, level, ?desc, extent = ?shape(&input),
                format = input.format, handle = input.handle, memory = input.memory, "metal checkerboard source");
            if crate::metal::format::has_depth(input.format) {
                let (w, h) = ((input.width >> level).max(1), (input.height >> level).max(1));
                if input.kind == crate::metal::texture::kind::TWO
                    && input.depth_or_layers == 1
                    && input.samples == 1
                    && let Some(view) = input.view((input.format, input.kind, level, 1, 0, 1, 0))
                {
                    self.use_depth_twin(&input, crate::metal::texture::DEPTH, false);
                    self.probe_depth_view(input, view.handle, (w, h), folder, &format!("post-{STAGE}-input-0-{offset}-frame{frame}"), false);
                }
            } else {
                self.probe_post_image(frame, STAGE, &format!("input-0-{offset}"), input, level);
            }
        }
        self.probe_light_buffer(frame, STAGE, (0, 192));
        self.probe_post_constants(frame, STAGE, 1, (0, 192));
        // The compare-sample descriptor indices come from per-light records at
        // table dword 0. The visible tile's light list is read from dword 216.
        self.probe_light_buffer(frame, STAGE, (0, 0));
        self.probe_light_buffer(frame, STAGE, (0, 216));
        self.probe_post_constants(frame, "packed-shadow-detail-checkerboard-layout", 1, (0, 1424));
        self.probe_post_constants(frame, "packed-shadow-detail-checkerboard-projection", 1, (1, 32));
        self.probe_post_constants(frame, "packed-shadow-detail-checkerboard-camera", 1, (0, 176));
        self.probe_light_buffer(frame, STAGE, (1, 8));
        self.probe_checkerboard_visibility_inputs(frame, folder);
        self.probe_checkerboard_shadow_maps(frame, folder);
    }

    fn probe_checkerboard_visibility_inputs(&mut self, frame: u64, folder: &std::path::Path) {
        use crate::metal::texture::kind;
        const STAGE: &str = "packed-shadow-detail-checkerboard-visibility";
        let Some(layout) = self.probe_constants_bytes(1, (0, 1424)) else { return };
        let Some(indices) = layout.get(0x218..0x220) else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let indices: BTreeSet<_> = indices.as_chunks::<4>().0.iter()
            .map(|bytes| u32::from_le_bytes(*bytes)).collect();
        for index in indices {
            let Some(address) = start.checked_add(u64::from(index) * step).filter(|at| *at < end) else { continue };
            let title = crate::descriptor::view(address);
            let Some((_, entry)) = heap.probe_entry(index) else { continue };
            let Some(texture) = heap.tex_at(index).or_else(|| heap.depth_at(index).map(|(t, _)| t)) else {
                tracing::info!(frame, index, ?title, ?entry, "metal checkerboard visibility view has no native texture");
                continue;
            };
            let key = texture.probe_view_key(entry.view);
            tracing::info!(frame, index, ?title, ?key, format = texture.format,
                extent = ?shape(&texture), "metal checkerboard visibility view");
            let Some((format, kind::TWO, title_level, _, 0, 1, _)) = key else { continue };
            let level = title_level.saturating_sub(texture.first_mip());
            if level >= texture.mips || texture.samples != 1 || texture.depth_or_layers != 1 {
                continue;
            }
            let label = format!("index{index}");
            if crate::metal::format::has_depth(format) {
                let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
                if let Some(view) = texture.view((format, kind::TWO, title_level, 1, 0, 1, 0)) {
                    self.probe_depth_view(texture, view.handle, (w, h), folder,
                        &format!("post-{STAGE}-{label}-frame{frame}"), false);
                }
            } else {
                self.probe_post_image(frame, STAGE, &label, texture, level);
            }
        }
    }

    fn probe_checkerboard_shadow_maps(&mut self, frame: u64, folder: &std::path::Path) {
        use crate::metal::texture::kind;
        static SETTINGS: OnceLock<(bool, Vec<u32>)> = OnceLock::new();
        let (records, named) = SETTINGS.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_TRACE_SHADOW_MAPS").unwrap_or_default();
            let from_records = value.split(',').any(|part| part.trim() == "records");
            let indices = value.split(',').filter_map(|part| part.trim().parse().ok()).collect();
            (from_records, indices)
        });
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let mut indices = named.clone();
        if *records
            && let Some(Root::Table(table)) = self.roots[1].first()
            && let Some(view) = crate::descriptor::view(*table)
            && let Some((address, bytes)) = crate::descriptor::host::buffer_range(&view)
        {
            const STRIDE: usize = 136;
            let mut data = vec![0; bytes.min(128 << 10) as usize];
            if crate::host::read_into(address as *const u8, &mut data) {
                for (record, words) in data.as_chunks::<STRIDE>().0.iter().enumerate() {
                    let ty = words[0] & 3;
                    let offset = match ty {
                        2 => 4,
                        3 => 100,
                        _ => continue,
                    };
                    let index = u32::from_le_bytes(words[offset..offset + 4].try_into().unwrap());
                    tracing::trace!(frame, record, ty, index, "metal checkerboard shadow record on the CPU");
                    indices.push(index);
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut remaining = 16 << 20;
        for index in indices {
            if !seen.insert(index) {
                continue;
            }
            let Some(address) = start.checked_add(u64::from(index) * step).filter(|at| *at < end) else { continue };
            let title = crate::descriptor::view(address);
            let Some((_, entry)) = heap.probe_entry(index) else { continue };
            let texture = heap.tex_at(index).or_else(|| heap.depth_at(index).map(|(texture, _)| texture));
            let Some(texture) = texture else {
                tracing::info!(frame, index, ?title, ?entry, "metal checkerboard shadow map has no native texture");
                continue;
            };
            let key = texture.probe_view_key(entry.view);
            let submitted = texture.twin_newer().map(|state| state.load(Ordering::Relaxed));
            let pending = self.twin_uses.get(&(Arc::as_ptr(&texture) as usize)).and_then(|use_| use_.last);
            tracing::info!(frame, index, ?title, ?entry, ?key, extent = ?shape(&texture),
                format = texture.format, handle = texture.handle, ?submitted, ?pending, "metal checkerboard shadow map");
            let Some((format, _, level, _, first, slices, _)) = key else { continue };
            if texture.samples != 1 || !crate::metal::format::has_depth(format) {
                continue;
            }
            let mip = level.saturating_sub(texture.first_mip()).min(texture.mips.saturating_sub(1));
            let [w, h] = [texture.width, texture.height].map(|size| (size >> mip).max(1));
            let bytes = (u64::from(w) * 4).next_multiple_of(256) * u64::from(h);
            if bytes > 8 << 20 {
                continue;
            }
            for slice in first..first + slices {
                if bytes > remaining {
                    break;
                }
                if let Some(view) = texture.view((format, kind::TWO, level, 1, slice, 1, 0)) {
                    // Read the sampled backing as it stands, with no twin sync.
                    let name = format!("shadow-map-index{index}-slice{slice}-frame{frame}");
                    self.probe_depth_view(texture.clone(), view.handle, (w, h), folder, &name, false);
                    remaining -= bytes;
                }
            }
        }
    }

    fn probe_light_buffer(&mut self, frame: u64, stage: &str, (slot, offset): (u8, u32)) {
        let Some(folder) = post_folder() else { return };
        let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else { return };
        let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else { return };
        let Some((address, bytes, stride)) = crate::descriptor::host::view_layout(&view) else { return };
        let material_table = (slot, offset) == (0, 16) && stage.starts_with("probe-material-hits-");
        if (gather_buffer_writers_on() || ray_dispatch_trace_on())
            && (material_table || matches!((stage, slot, offset),
                ("gather-1-inputs", 0, 264 | 280) | ("gather-inject-rays", 1, 32 | 40)
                | ("ray-miss-identity" | "ray-miss-grid", 0, 400)
                | ("probe-grid-update-before", 0, 40)))
            && let Some(end) = address.checked_add(bytes)
        {
            GATHER_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert((address, end), (slot, offset));
        }
        let geometry_role = match (stage, slot, offset) {
            ("probe-geometry-before", 1, 40) => Some("id"),
            ("probe-geometry-before", 1, 24) => Some("count"),
            _ => None,
        };
        if let Some(role) = geometry_role
            && let Some(end) = address.checked_add(bytes)
        {
            PROBE_GEOMETRY_RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert((address, end), role);
        }
        let cap = match (stage, slot, offset) {
            // Ray indices can point anywhere in the direction table. Keep
            // both complete in the requested frame so the records can be joined.
            ("trace-binned-mixed-bvh-with-far-before", 0, 56) => 2 << 20,
            ("trace-binned-mixed-bvh-with-far-before", 1, 0) => 4 << 20,
            ("gather-1-inputs", 0, 264 | 280) => 256 << 10,
            ("gather-inject-rays", 0, 56) | ("gather-inject-rays", 1, 32 | 40) => 2 << 20,
            ("ray-dispatch-bin-after", 1, 16) | ("ray-dispatch-miss-before", 1, 88) => 4 << 20,
            ("ray-miss-identity", 0, 64 | 392 | 400) | ("ray-miss-grid", 0, 400) => 2 << 20,
            ("probe-allocation-registered" | "probe-grid-update-before" | "probe-grid-update-after", _, _) => 768 << 10,
            ("probe-geometry-before" | "probe-geometry-after", 1, 48) => 768 << 10,
            (stage, 1, 96) if stage.starts_with("probe-material-") => 2 << 20,
            (stage, 1, 48) | (stage, 0, 16) if stage.starts_with("probe-material-hits-") => 2 << 20,
            (stage, 1, _) if stage.starts_with("ray-dispatch-") => 2 << 20,
            (stage, 1, 16) if stage.starts_with("gather-prefilter-") => 256 << 10,
            _ => 128 << 10,
        };
        let len = bytes.min(cap);
        let path = folder.join(format!("buffer-{stage}-slot{slot}-dword{offset}-frame{frame}.bin"));
        if material_table && gather_buffer_writers_on() {
            let mut data = vec![0; len as usize];
            if crate::host::read_into(address as *const u8, &mut data) {
                let cpu = folder.join(format!("cpu-{stage}-slot{slot}-dword{offset}-frame{frame}.bin"));
                let _ = std::fs::write(cpu, data);
            }
        }
        if self.probe_buffer_snapshot(address, len, path) {
            tracing::info!(frame, stage, slot, offset, address, bytes, stride, "metal light probe buffer");
        }
    }

    fn probe_gather_buffer_writers(&self, frame: u64, shader: &crate::pipeline::Shader, used: &[UsedResource]) {
        let ranges = GATHER_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if ranges.is_empty() {
            return;
        }
        for used in used.iter().filter(|u| u.kind == ResourceType::Uav) {
            let Some((address, bytes)) = self.compute_buffer_binding(used) else { continue };
            // A root UAV has no size. Report it only when its base address
            // lies inside a range already bound to the consumer.
            let end = address.saturating_add(bytes.unwrap_or(1));
            for (&(start, stop), &(gather_slot, gather_word)) in ranges.iter() {
                if address < stop && start < end {
                    tracing::info!(frame, hash = %shader.hash, slot = used.slot,
                        word = used.table_offset_dwords, address, ?bytes, gather_slot, gather_word, gather_address = start,
                        "metal Final Gather buffer candidate writer");
                }
            }
        }
    }

    fn compute_buffer_binding(&self, used: &UsedResource) -> Option<(u64, Option<u64>)> {
        let root = self.roots[1].get(usize::from(used.slot))?;
        match (used.root, root) {
            (RootType::Table, Root::Table(table)) => {
                let at = table + u64::from(used.table_offset_dwords) * 4;
                let view = crate::descriptor::view(at)?;
                let (address, bytes) = crate::descriptor::host::buffer_range(&view)?;
                (bytes != 0).then_some((address, Some(bytes)))
            }
            (RootType::Descriptor, Root::View(address)) => Some((*address, None)),
            _ => None,
        }
    }

    fn preskin_trace_position(&mut self) -> Option<(u64, usize)> {
        if !preskin_handoff_trace_on() {
            return None;
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if self.current.preskin_trace_id == 0 {
            self.current.preskin_trace_id = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        Some((self.current.preskin_trace_id, self.current.stream.words().len()))
    }

    fn probe_compute_buffer_bindings(&mut self, pipeline: &MetalPipeline, groups: Option<[u32; 3]>) {
        static FILTER: OnceLock<(Option<u64>, BTreeSet<String>)> = OnceLock::new();
        let (extent, shaders) = FILTER.get_or_init(|| {
            let extent = std::env::var("VICTORY_METAL_TRACE_COMPUTE_BUFFER_BYTES").ok()
                .and_then(|value| value.parse().ok());
            let hashes = std::env::var("VICTORY_METAL_TRACE_COMPUTE_BUFFER_SHADERS").unwrap_or_default();
            let shaders = hashes.split(',').map(str::trim).filter(|hash| !hash.is_empty())
                .map(str::to_owned).collect();
            (extent, shaders)
        });
        let frame = crate::frame::current();
        if (extent.is_none() && shaders.is_empty()) || !trace_clothing_geometry(frame) {
            return;
        }
        let Some((shader, _)) = pipeline.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let selected = shaders.contains(&shader.hash);
        if selected {
            tracing::info!(frame, hash = %shader.hash, ?groups, "metal selected compute buffer dispatch");
            self.probe_preskin_work(frame, &shader.hash, groups, &translated.used);
        }
        let handoff = preskin_handoff_trace_on();
        for used in translated.used.iter().filter(|used| {
            used.kind == ResourceType::Uav || ((selected || handoff) && used.kind == ResourceType::Srv)
        }) {
            let Some((address, bytes)) = self.compute_buffer_binding(used) else { continue };
            let matches_extent = bytes.is_some_and(|bytes| Some(bytes) == *extent);
            if selected || matches_extent {
                let trace = if matches_extent { self.preskin_trace_position() } else { None };
                tracing::info!(frame, hash = %shader.hash, ?groups, kind = ?used.kind,
                    slot = used.slot, word = used.table_offset_dwords, address, ?bytes, ?trace,
                    "metal reflected compute buffer binding");
            }
        }
    }

    fn probe_preskin_work(&mut self, frame: u64, hash: &str, groups: Option<[u32; 3]>, used: &[UsedResource]) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PRESKIN_WORK")) {
            return;
        }
        let Some(Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some(view) = crate::descriptor::view(table + 64 * 4) else { return };
        let crate::descriptor::View::Constant(address, size) = *view else { return };
        // The standard skinning variants read their output selector and
        // vertex count at bytes 52 and 56 of this control buffer.
        if size < 72 {
            return;
        }
        let mut bytes = [0; 24];
        if !crate::host::read_into(address.saturating_add(48) as *const u8, &mut bytes) {
            return;
        }
        let words: [u32; 6] = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let output_offset = (words[1] & 0x00ff_ffff) << 4;
        tracing::info!(frame, hash, ?groups, output_offset, ?words, "metal sampled pre-skin work constants");

        static VERTICES: OnceLock<Option<u32>> = OnceLock::new();
        let vertices = VERTICES.get_or_init(|| std::env::var("VICTORY_METAL_PROBE_PRESKIN_VERTICES")
            .ok().and_then(|value| value.parse().ok()).filter(|count| (1..=4096).contains(count)));
        // The packed-vertex skinning variant selects its 12-byte position
        // stream in the 50 MiB pool with this combination of format bits.
        if hash != super::PACKED_PRESKIN_SHADER || *vertices != Some(words[2]) || words[1] & 0x2300_0000 != 0x2100_0000 {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let Some(binding) = used.iter().find(|binding| binding.kind == ResourceType::Uav
            && binding.slot == 0 && binding.table_offset_dwords == 200) else { return };
        let Some((base, Some(size))) = self.compute_buffer_binding(binding) else { return };
        crate::metal::cut_views::note_preskin_pool(base, size);
        let bytes = 32 + 12 * u64::from(words[2]);
        let offset = u64::from(output_offset);
        if offset + bytes > size {
            return;
        }
        static BOUNDARY_ONLY: OnceLock<bool> = OnceLock::new();
        if *BOUNDARY_ONLY.get_or_init(|| crate::switch::on("VICTORY_METAL_PROBE_PRESKIN_BOUNDARY")) {
            self.current.stream.compute_boundary();
            tracing::info!(frame, hash, base, offset, "metal pre-skin producer compute boundary");
            return;
        }
        let Some(address) = base.checked_add(offset) else { return };
        let capture = format!("preskin-producer-frame{frame}-pool{base}-offset{offset}");
        let captured = self.probe_buffer_snapshot(address, bytes, folder.join(format!("{capture}-output.bin")));
        self.probe_gpu_compute_constants((1, 64), 0, 72, folder.join(format!("{capture}-constants.bin")));
        tracing::info!(frame, hash, base, offset, bytes, captured, "metal pre-skin producer output sample");
    }

    fn probe_watched_ray_buffer_writes(&mut self, pipeline: &MetalPipeline) {
        let frame = crate::frame::current();
        if !gather_buffer_writers_on() || !trace_scene_gather(frame) || !gather_atlas_frame(frame) {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let Some((shader, _)) = pipeline.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let watched = {
            let ranges = GATHER_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().filter_map(|(&range, &binding)| {
                let kind = match binding {
                    (0, 400) => "ray-miss-grid",
                    (0, 16) => "probe-material-table",
                    _ => return None,
                };
                Some((range, kind))
            }).collect::<Vec<_>>()
        };
        for ((start, end), kind) in watched {
            let overlaps = translated.used.iter().filter(|used| used.kind == ResourceType::Uav)
                .filter_map(|used| self.compute_buffer_binding(used))
                .any(|(address, bytes)| address < end && start < address.saturating_add(bytes.unwrap_or(1)));
            if !overlaps {
                continue;
            }
            static SEQUENCE: AtomicU64 = AtomicU64::new(0);
            let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let len = (end - start).min(2 << 20);
            let name = format!("{kind}-write-{}-seq{seq}-frame{frame}.bin", shader.hash);
            if self.probe_buffer_snapshot(start, len, folder.join(name)) {
                if kind == "ray-miss-grid" {
                    tracing::info!(frame, %shader.hash, address = start, len, seq, "metal ray miss grid candidate writer");
                } else {
                    tracing::info!(frame, %shader.hash, address = start, len, seq, "metal probe material table candidate writer");
                }
            }
        }
    }

    fn probe_allocation_buffers(&mut self, pipeline: &MetalPipeline, before: bool) {
        let frame = crate::frame::current();
        if !probe_allocation_trace_on() || !trace_scene_gather(frame) || !gather_atlas_frame(frame) {
            return;
        }
        let Some((shader, _)) = pipeline.stages.first() else { return };
        let (stage, bindings): (&str, &[(u8, u32)]) = match (shader.hash.as_str(), before) {
            (REGISTER_PROBE_REQUESTS, false) => ("probe-allocation-registered", &[(1, 0), (1, 16)]),
            (UPDATE_PROBE_GRID, true) => ("probe-grid-update-before", &[(0, 40), (1, 24), (1, 120)]),
            (UPDATE_PROBE_GRID, false) => ("probe-grid-update-after", &[(1, 48), (1, 96), (1, 120)]),
            _ => return,
        };
        for &binding in bindings {
            self.probe_light_buffer(frame, stage, binding);
        }
    }

    fn probe_geometry_buffers(&mut self, pipeline: &MetalPipeline, before: bool) {
        let frame = crate::frame::current();
        if !probe_geometry_frame(frame) {
            return;
        }
        let Some((shader, _)) = pipeline.stages.first() else { return };
        match (shader.hash.as_str(), before) {
            (CHECK_PROBE_GEOMETRY, true) => {
                for offset in [0, 8, 24, 40, 48] {
                    self.probe_light_buffer(frame, "probe-geometry-before", (1, offset));
                }
            }
            (CHECK_PROBE_GEOMETRY, false) => {
                self.probe_light_buffer(frame, "probe-geometry-after", (1, 48));
            }
            _ => {}
        }
        if !before {
            self.probe_geometry_writers(frame, shader);
        }
    }

    pub(super) fn probe_material_resolve_io(&mut self, dump: &TargetDump, before: bool) {
        let Some(name) = dump.path.file_stem().and_then(|name| name.to_str()) else { return };
        if name.starts_with("taa-history-taps-") {
            if before && let Some(folder) = post_folder() {
                self.probe_gpu_compute_constants((1, 176), 0, 0xc0, folder.join(format!("parameters-{name}.bin")));
            }
            return;
        }
        if name.starts_with("indirect-temporal-history-") {
            if before && let Some(folder) = post_folder() {
                self.probe_gpu_scene_constant(0x274, folder.join(format!("blend-{name}.bin")));
            }
            return;
        }
        if name.starts_with("reflection-budget-decisions-") {
            if let Some((trace, _)) = name.rsplit_once("-frame") {
                self.probe_reflection_budget_surface(trace, before);
            }
            return;
        }
        if !name.starts_with("probe-material-") {
            return;
        }
        let frame = crate::frame::current();
        if name.starts_with("probe-material-hits-") {
            if before {
                let stage = format!("{name}-before");
                for binding in [(1, 0), (1, 48), (1, 136), (1, 152), (0, 16)] {
                    self.probe_light_buffer(frame, &stage, binding);
                }
            }
            return;
        }
        let (suffix, bindings): (&str, &[u32]) = if before {
            ("before", &[0, 56, 72, 88, 96, 136, 152])
        } else {
            ("after", &[136, 152])
        };
        let stage = format!("{name}-{suffix}");
        for &word in bindings {
            self.probe_light_buffer(frame, &stage, (1, word));
        }
    }

    fn probe_reflection_budget_surface(&mut self, trace: &str, before: bool) {
        let frame = crate::frame::current();
        let Some(series) = scene_patch_producers(frame) else { return };
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let at = table + 72 * 4;
        if !(start..end).contains(&at) {
            return;
        }
        let Some(texture) = heap.tex_at(((at - start) / step) as u32) else { return };
        if texture.format != mtl::R32_UINT {
            return;
        }
        let [w, h, _] = shape(&texture);
        let Some(origin) = scene_patch_origin([w, h], series.origin) else { return };
        let phase = if before { "before" } else { "after" };
        if before {
            self.probe_post_constants(frame, trace, 1, (0, 1032));
            // The game's mapped constants can advance after recording. Copy
            // the phase in the Metal stream at the dispatch's position.
            if let Some(folder) = post_folder() {
                self.probe_gpu_scene_constant(0x180, folder.join(format!("phase-{trace}-frame{frame}.bin")));
            }
        }
        tracing::info!(frame, trace, phase, ?origin, w, h, handle = texture.handle,
            memory = texture.memory, "metal reflection budget surface");
        self.probe_scene_patch(frame, &format!("{trace}-{phase}"), texture, 0, origin);
    }

    fn probe_geometry_writers(&mut self, frame: u64, shader: &crate::pipeline::Shader) {
        let Some(folder) = post_folder() else { return };
        let Some(translated) = shader.translated() else { return };
        let ranges = PROBE_GEOMETRY_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if ranges.is_empty() {
            return;
        }
        let bindings: Vec<_> = translated.used.iter().filter(|used| used.kind == ResourceType::Uav)
            .filter_map(|used| self.compute_buffer_binding(used).map(|range| (used, range)))
            .collect();
        for (&(start, end), &role) in ranges.iter() {
            let Some((used, (address, bytes))) = bindings.iter().find(|(_, (address, bytes))| {
                *address < end && start < address.saturating_add(bytes.unwrap_or(1))
            }) else { continue };
            static SEQUENCE: AtomicU64 = AtomicU64::new(0);
            let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let len = (end - start).min(256 << 10);
            let name = format!("probe-geometry-write-{role}-{}-seq{seq}-frame{frame}.bin", shader.hash);
            if self.probe_buffer_snapshot(start, len, folder.join(name)) {
                tracing::info!(frame, %shader.hash, role, start, len, seq,
                    slot = used.slot, word = used.table_offset_dwords, address, ?bytes,
                    "metal probe geometry candidate writer");
            }
        }
    }

    pub(super) fn probe_watched_ray_buffer_copy(&self, dst: u64, src: u64, bytes: u64) {
        let frame = crate::frame::current();
        if !gather_buffer_writers_on() || !trace_scene_gather(frame) {
            return;
        }
        let ranges = GATHER_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        for (&(start, end), &binding) in ranges.iter() {
            if dst < end && start < dst.saturating_add(bytes) {
                match binding {
                    (0, 40) if probe_allocation_trace_on() => {
                        tracing::info!(frame, dst, src, bytes, grid_address = start, grid_bytes = end - start,
                            "metal previous probe grid copy");
                    }
                    (0, 16) => {
                        tracing::info!(frame, dst, src, bytes, table_address = start, table_bytes = end - start,
                            "metal probe material table copy");
                    }
                    _ => {}
                }
            }
        }
    }

    fn ray_dispatch_stage(&self, pipeline: &MetalPipeline) -> Option<(u64, &'static str)> {
        let frame = crate::frame::current();
        static PRIMARY: OnceLock<bool> = OnceLock::new();
        let primary = *PRIMARY.get_or_init(|| cfg!(feature = "diagnostics")
            && crate::switch::on("VICTORY_METAL_SCENE_PATCH_PRIMARY_COVERAGE"));
        let screen = ray_dispatch_trace_on();
        if !(primary || screen) || !trace_scene_gather(frame) || !gather_atlas_frame(frame) {
            return None;
        }
        let (shader, _) = pipeline.stages.first()?;
        if primary {
            if !super::bvh::primary_probe_roots(&shader.hash).is_empty() {
                return Some((frame, "primary-vbuffer"));
            }
            if shader.hash == GENERATE_PRIMARY_SHADER_BINS {
                return Some((frame, "primary-bins"));
            }
        }
        if !screen {
            return None;
        }
        let stage = match shader.hash.as_str() {
            EVALUATE_BINNED_RAYS => "evaluate",
            TRACE_MIXED_PROBE_RAYS => "traverse",
            GENERATE_SHADER_BINS => "bin",
            DUMMY_RAY_RESOLVE => "dummy",
            RESOLVE_PROBE_RAY_MISS => "miss",
            _ => {
                let used = &shader.translated()?.used;
                let ranges = GATHER_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
                let color = used.iter().filter(|u| u.kind == ResourceType::Uav)
                    .filter_map(|u| self.compute_buffer_binding(u))
                    .any(|(address, bytes)| ranges.iter().any(|(&(start, stop), &binding)| {
                        binding == (1, 32) && address < stop && start < address.saturating_add(bytes.unwrap_or(1))
                    }));
                if !color { return None }
                "material"
            }
        };
        Some((frame, stage))
    }

    pub(super) fn probe_ray_dispatch_indirect(
        &mut self,
        pipeline: &MetalPipeline,
        records_address: u64,
        records: (u64, u64),
        stride: u32,
        max: u32,
        count: Option<(u64, (u64, u64))>,
    ) {
        let Some((frame, stage)) = self.ray_dispatch_stage(pipeline) else { return };
        let hash = &pipeline.stages[0].0.hash;
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let label = format!("ray-dispatch-{stage}-{hash}-{seq}");
        tracing::info!(frame, stage, %hash, seq, records_address, stride, max,
            count = ?count.map(|(va, _)| va), "metal ray resolve indirect binding");
        self.probe_indirect_arguments(frame, &label, records_address, records, stride, max, count);
    }

    fn probe_ray_dispatch_buffers(&mut self, pipeline: &MetalPipeline, before: bool, groups: Option<[u32; 3]>) {
        let Some((frame, stage)) = self.ray_dispatch_stage(pipeline) else { return };
        if let Some(groups) = groups {
            tracing::info!(frame, stage, hash = %pipeline.stages[0].0.hash, ?groups, "metal ray resolve direct groups");
        }
        if stage == "primary-vbuffer" && before {
            self.probe_primary_bvh_roots(frame, &pipeline.stages[0].0.hash);
        }
        let words: &[u32] = match (stage, before) {
            ("evaluate", false) => &[80, 88, 96, 104, 112],
            ("traverse", false) => &[64, 72, 80, 88, 96],
            ("bin", true) => &[0, 8, 24],
            ("bin", false) => &[16, 24],
            ("miss", true) => &[48, 80, 88, 104, 112],
            ("miss", false) => &[104, 112],
            // Match the active list and the three-word hit records at the
            // VBuffer write, bin read, and packed bin output.
            ("primary-vbuffer", true) => &[0],
            ("primary-vbuffer", false) => &[56],
            ("primary-bins", true) => &[0, 16, 32],
            ("primary-bins", false) => &[40, 48],
            _ => return,
        };
        let side = if before { "before" } else { "after" };
        let label = if stage.starts_with("primary-") {
            format!("ray-dispatch-{stage}-{}-{side}", pipeline.stages[0].0.hash)
        } else {
            format!("ray-dispatch-{stage}-{side}")
        };
        for &word in words {
            self.probe_light_buffer(frame, &label, (1, word));
        }
        if stage == "miss" && before {
            if ray_miss_trace_on() {
                self.probe_post_constants(frame, "ray-miss-flags", 1, (1, 144));
            }
            if crate::pipeline::metal::ray_miss_taps().is_some() {
                for word in [64, 392, 400] {
                    self.probe_light_buffer(frame, "ray-miss-identity", (0, word));
                }
                if frame.is_multiple_of(32) {
                    self.probe_gather_atlas_input(frame, "ray-miss-id", "before", (0, 760));
                }
            } else if gather_buffer_writers_on() {
                self.probe_light_buffer(frame, "ray-miss-grid", (0, 400));
            }
        }
    }

    fn probe_primary_bvh_roots(&self, frame: u64, hash: &str) {
        let Some(Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        for &offset in super::bvh::primary_probe_roots(hash) {
            let at = table + u64::from(offset) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let mirrored = heap.probe_view_address(((at - start) / step) as u32);
            let address = crate::descriptor::view(at)
                .and_then(|view| crate::descriptor::metal::bvh_view_address(&view))
                .map(|address| address & !0xff);
            let mut header = [0; 52];
            let bytes = address
                .filter(|&address| {
                    address != 0 && crate::host::read_into(address as *const u8, &mut header)
                })
                .and_then(|_| super::bvh::tree_size(&header));
            let named = address.map(|address| crate::metal::pages::probe_named_pages(address, 16));
            let tail_named = address.zip(bytes)
                .and_then(|(address, bytes)| address.checked_add(bytes - 1))
                .map(|tail| crate::metal::pages::probe_named_pages(tail, 1) != 0);
            tracing::info!(frame, %hash, offset, ?address, ?mirrored, ?bytes, ?named, ?tail_named,
                "metal primary probe BVH root");
        }
    }

    fn probe_buffer_snapshot(&mut self, address: u64, len: u64, path: PathBuf) -> bool {
        if len == 0 {
            return false;
        }
        let Some(place) = self.translate_cached(address, len).filter(|p| p.left as u64 >= len) else { return false };
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else { return false };
        self.current.stream.barrier();
        self.current.stream.copy((place.handle, place.offset), (buffer.handle, 0), len);
        self.current.stream.fix_place(0, 1, address, len);
        self.current.stream.barrier();
        self.current.target_dumps.push(TargetDump { buffer, len: len as usize, path,
            saved: AtomicBool::new(false), _texture: None });
        true
    }

    fn probe_phone_instance_buffer(&mut self, frame: u64, source: u32, folder: &std::path::Path) {
        const STRIDE: u64 = 128;
        const LIMIT: u64 = 4 * 1024 * 1024;
        let Some(&Root::Table(table)) = self.roots[0].get(1) else { return };
        let Some(descriptor) = table.checked_add(24 * 4) else { return };
        let Some(view) = crate::descriptor::view(descriptor) else { return };
        let Some((address, bytes, STRIDE)) = crate::descriptor::host::view_layout(&view) else { return };
        let capture = bytes.min(LIMIT) / STRIDE * STRIDE;
        if capture == 0 {
            return;
        }
        // The exact row index is in the pixel marker, which arrives after the draw.
        let mut data = vec![0; capture as usize];
        let read_title = crate::host::read_into(address as *const u8, &mut data);
        let palette = (read_title && bytes == STRIDE).then(|| {
            // The low 16 bits at byte 116 select the palette for this draw.
            u32::from(u16::from_le_bytes([data[116], data[117]]))
        });
        let saved_title = read_title
            && std::fs::write(folder.join(format!("phone-instance-title-{source}-frame{frame}.bin")), data).is_ok();
        let cpu_len = if saved_title { capture } else { 0 };
        let native = self.probe_heap_buffer_entry(descriptor);
        let place = self.translate_cached(address, capture);
        let copied_gpu = place.map_or(0, |p| (p.left as u64).min(capture) / STRIDE * STRIDE);
        let gpu_address = place.map(|p| p.gpu);
        let gpu_len = if self.probe_buffer_snapshot(
            address, copied_gpu, folder.join(format!("phone-instance-metal-{source}-frame{frame}.bin")),
        ) { copied_gpu } else { 0 };
        tracing::info!(frame, source, address, bytes, cpu_len, gpu_len, ?gpu_address, ?native,
            "metal handset instance buffer readback");
        if let Some(palette) = palette.filter(|&palette| palette < 384) {
            self.probe_phone_palette(frame, source, palette, folder);
        }
    }

    fn probe_phone_palette(&mut self, frame: u64, source: u32, palette: u32, folder: &std::path::Path) {
        let Some(&Root::Table(table)) = self.roots[0].first() else { return };
        let Some(descriptor) = table.checked_add(520 * 4) else { return };
        let Some(view) = crate::descriptor::view(descriptor) else { return };
        let Some((base, bytes, 16)) = crate::descriptor::host::view_layout(&view) else { return };
        let offset = u64::from(palette) * 16;
        let Some(address) = base.checked_add(offset).filter(|_| offset + 16 <= bytes) else { return };
        let mut data = [0; 16];
        let saved_title = crate::host::read_into(address as *const u8, &mut data)
            && std::fs::write(folder.join(format!("phone-palette-title-{source}-frame{frame}.bin")), data).is_ok();
        let native = self.probe_heap_buffer_entry(descriptor);
        let gpu_address = self.translate_cached(address, 16).map(|p| p.gpu);
        let saved_metal = self.probe_buffer_snapshot(
            address, 16, folder.join(format!("phone-palette-metal-{source}-frame{frame}.bin")),
        );
        tracing::info!(frame, source, palette, address, offset, saved_title, saved_metal, ?gpu_address, ?native,
            "metal handset palette readback");
        if bytes <= 384 * 16 {
            let mut table = vec![0; bytes as usize];
            let title_table = crate::host::read_into(base as *const u8, &mut table)
                && std::fs::write(folder.join(format!("phone-palette-table-title-{source}-frame{frame}.bin")), table).is_ok();
            let metal_table = self.probe_buffer_snapshot(
                base, bytes, folder.join(format!("phone-palette-table-metal-{source}-frame{frame}.bin")),
            );
            tracing::info!(frame, source, bytes, title_table, metal_table, "metal handset palette table readback");
        }
    }

    fn probe_heap_buffer_entry(&self, descriptor: u64) -> Option<(u32, crate::descriptor::metal::Entry)> {
        let (start, end, step, heap) = self.heap_spans[0]?;
        if !(start..end).contains(&descriptor) || step == 0 {
            return None;
        }
        let index = ((descriptor - start) / step) as u32;
        heap.probe_entry(index).map(|(_, entry)| (index, entry))
    }

    fn probe_gpu_scene_constant(&mut self, byte_offset: u32, path: PathBuf) {
        self.probe_gpu_compute_constants((0, 1032), byte_offset, 4, path);
    }

    fn probe_gpu_compute_constants(&mut self, (slot, word): (usize, u32), byte_offset: u32, len: u32, path: PathBuf) {
        let Some(&Root::Table(table)) = self.roots[1].get(slot) else { return };
        let Some(view) = crate::descriptor::view(table + u64::from(word) * 4) else { return };
        let crate::descriptor::View::Constant(address, size) = *view else { return };
        if byte_offset.checked_add(len).is_none_or(|end| end > size) {
            return;
        }
        if let Some(address) = address.checked_add(u64::from(byte_offset)) {
            self.probe_buffer_snapshot(address, u64::from(len), path);
        }
    }

    fn probe_srv_record(
        &self,
        roots: usize,
        (slot, offset): (u8, u32),
    ) -> Option<(This, Option<[u32; 10]>)> {
        let Root::Table(table) = self.roots[roots].get(usize::from(slot))? else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
        let placed = crate::descriptor::host::placed_texture(&view);
        let &crate::descriptor::View::Shader(resource, desc) = placed.as_ref().unwrap_or(&view)
        else {
            return None;
        };
        Some((resource as This, desc))
    }

    fn probe_srv(&self, binding: (u8, u32)) -> Option<Arc<MetalTexture>> {
        crate::metal::texture::texture(self.probe_srv_record(0, binding)?.0)
    }

    fn probe_post_constants(
        &self,
        frame: u64,
        stage: &str,
        roots: usize,
        (slot, offset): (u8, u32),
    ) {
        let Some(folder) = post_folder() else { return };
        if let Some(bytes) = self.probe_constants_bytes(roots, (slot, offset)) {
            let _ = std::fs::write(folder.join(format!("constants-{stage}-frame{frame}.bin")), bytes);
        }
    }

    fn probe_constants_bytes(&self, roots: usize, (slot, offset): (u8, u32)) -> Option<Vec<u8>> {
        let Root::Table(table) = self.roots[roots].get(usize::from(slot))? else { return None };
        let pin = crate::descriptor::view(table + u64::from(offset) * 4)?;
        let crate::descriptor::View::Constant(address, size) = *pin else { return None };
        let mut bytes = vec![0; size.min(2048) as usize];
        (!bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes)).then_some(bytes)
    }

    fn probe_luminance_inputs(&mut self, frame: u64) {
        self.probe_post_constants(frame, "luminance-reduce", 1, (1, 80));
        // The final reducer reads per-tile extrema from this descriptor.
        let Some((resource, desc)) = self.probe_srv_record(1, (1, 8)) else {
            return;
        };
        let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
        let Some(texture) = crate::metal::texture::texture_as(resource, format) else {
            return;
        };
        if texture.width <= 128
            && texture.height <= 128
            && level < texture.mips
            && texture.title_mips() == texture.mips
        {
            self.probe_post_image(frame, "luminance-reduce", "input-extrema", texture, level);
        }
    }

    fn probe_histogram_inputs(&mut self, frame: u64) {
        let Some(folder) = post_folder() else { return };
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        self.probe_post_constants(frame, "histogram-reduce", 1, (1, 40));
        // Each thread reads one of the 256 typed buckets in both input buffers.
        for offset in [8, 24] {
            let Some(view) = crate::descriptor::view(table + offset * 4) else { continue };
            let Some((address, len)) = crate::descriptor::host::buffer_range(&view) else { continue };
            tracing::info!(frame, offset, address, len, "metal histogram reducer buffer");
            let len = len.min(1024);
            if len == 0 { continue; }
            let Some(place) = self.translate_cached(address, len) else { continue };
            if (place.left as u64) < len { continue; }
            let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else { continue };
            self.current.stream.barrier();
            self.current.stream.copy((place.handle, place.offset), (buffer.handle, 0), len);
            self.current.stream.barrier();
            self.current.target_dumps.push(TargetDump {
                buffer,
                len: len as usize,
                path: folder.join(format!("histogram-buckets{offset}-frame{frame}.bin")),
                saved: AtomicBool::new(false),
                _texture: None,
            });
        }
    }

    fn probe_histogram_builder(&mut self, frame: u64) {
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        self.probe_post_constants(frame, "histogram-build", 1, (1, 48));
        for offset in [32, 40] {
            let Some(view) = crate::descriptor::view(table + offset * 4) else { continue };
            let Some((address, len)) = crate::descriptor::host::buffer_range(&view) else { continue };
            tracing::info!(frame, offset, address, len, "metal histogram builder buffer");
        }
        static CAPTURE_INPUTS: OnceLock<bool> = OnceLock::new();
        if !*CAPTURE_INPUTS.get_or_init(|| crate::switch::on("VICTORY_METAL_HISTOGRAM_INPUTS")) {
            return;
        }
        for (offset, name) in [(8, "scene"), (16, "depth"), (24, "weights")] {
            let Some((resource, desc)) = self.probe_srv_record(1, (1, offset)) else { continue };
            let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
            let Some(texture) = crate::metal::texture::texture_as(resource, format) else { continue };
            tracing::info!(frame, offset, name, shape = ?shape(&texture), format = texture.format,
                level, handle = texture.handle, "metal histogram source image");
            if level < texture.mips
                && texture.title_mips() == texture.mips
                && (texture.width >> level) <= 320
                && (texture.height >> level) <= 256
            {
                self.probe_post_image(frame, "histogram-build", name, texture, level);
            }
        }
    }

    pub(super) fn probe_sun_indirect(
        &mut self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
        records_address: u64,
        records: (u64, u64),
        stride: u32,
        max: u32,
        count: Option<(u64, (u64, u64))>,
    ) {
        if let Some((frame, stage, _)) = self.packed_clothing_cull_capture(pipeline) {
            self.probe_indirect_arguments(frame, &stage, records_address, records, stride, max, count);
        }
        let capture = self.sun_probe.as_ref().filter(|p| p.with_arguments)
            .map(|p| (p.frame, p.stage))
            .or_else(|| self.hdr_compute_probe.as_ref()
                .filter(|p| p.stage.starts_with("packed-shadow-detail")
                    || matches!(p.stage, "shadow-atlas-raytrace" | "directional-shadow" | "screen-probe-diffuse" | "final-gather-0" | "final-gather-1"))
                .map(|p| (p.frame, p.stage)))
            .or_else(|| screen_probe_stage(pipeline))
            .or_else(|| scene_gather_stage(pipeline));
        let Some((frame, stage)) = capture else { return };
        self.probe_indirect_arguments(frame, stage, records_address, records, stride, max, count);
    }

    // The record and its span are the probe's separate facts.
    #[allow(clippy::too_many_arguments)]
    fn probe_indirect_arguments(
        &mut self,
        frame: u64,
        stage: &str,
        records_address: u64,
        records: (u64, u64),
        stride: u32,
        max: u32,
        count: Option<(u64, (u64, u64))>,
    ) {
        let Some(folder) = post_folder() else { return };
        let n = max.min(4);
        if n == 0 || !(12..=64).contains(&stride) {
            return;
        }
        let record_bytes = u64::from(n - 1) * u64::from(stride) + 12;
        let len = record_bytes + if count.is_some() { 4 } else { 0 };
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else {
            return;
        };
        self.current.stream.copy(records, (buffer.handle, 0), record_bytes);
        self.current.stream.fix_place(0, 1, records_address, record_bytes);
        if let Some((address, source)) = count {
            self.current.stream.copy(source, (buffer.handle, record_bytes), 4);
            self.current.stream.fix_place(0, 1, address, 4);
        }
        let path = folder.join(format!("args-{stage}-frame{frame}-stride{stride}-max{max}.bin"));
        tracing::info!(frame, stage, max, stride, n,
            has_count = count.is_some(), "metal indirect arguments captured");
        self.current.target_dumps.push(TargetDump { buffer, len: len as usize, path,
            saved: AtomicBool::new(false), _texture: None });
    }

    pub(super) fn probe_after_dispatch(
        &mut self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
        groups: Option<[u32; 3]>,
    ) {
        self.probe_ray_dispatch_buffers(pipeline, false, groups);
        self.probe_compute_buffer_bindings(pipeline, groups);
        self.probe_watched_ray_buffer_writes(pipeline);
        self.probe_allocation_buffers(pipeline, false);
        self.probe_geometry_buffers(pipeline, false);
        self.probe_gather_buffer_stage(pipeline, "after");
        self.probe_packed_clothing_cull_records(pipeline, "after", groups);
        self.probe_scene_light_producer(pipeline, false);
        if let Some(groups) = groups
            && let Some((frame, stage)) = scene_gather_stage(pipeline)
        {
            tracing::info!(frame, stage, ?groups, "metal Final Gather direct dispatch groups");
        }
        if let Some((frame, stage)) = screen_probe_stage(pipeline) {
            if let Some(groups) = groups {
                tracing::info!(frame, stage, ?groups, "metal screen probe dispatch groups");
            }
            self.probe_screen_ray_io(frame, stage, "after");
        }
        if let Some(mark) = self.sun_probe.take() {
            self.probe_post_image(mark.frame, mark.stage, "after-cascade", mark.target, 0);
            if let Some(filtered) = mark.filtered {
                self.probe_post_image(mark.frame, mark.stage, "filtered-after", filtered, 0);
            }
        }
        if let Some(mark) = self.hdr_compute_probe.take() {
            if let Some(groups) = groups
                && (mark.stage.starts_with("packed-shadow-detail")
                    || matches!(mark.stage, "screen-probe-diffuse" | "final-gather-0" | "final-gather-1"))
            {
                tracing::info!(frame = mark.frame, stage = mark.stage, ?groups, "metal light dispatch groups");
            }
            self.probe_post_image(mark.frame, mark.stage, "after", mark.target, mark.level);
            if mark.stage == "taa-resolve" && taa_guides_on() {
                self.probe_taa_history_output(mark.frame);
            }
        }
    }

    fn probe_taa_history_output(&mut self, frame: u64) {
        // The shader's dword 136 output becomes its dword 112 input on the
        // next frame. Its fourth channel is separate from the composite target.
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let address = table + 136 * 4;
        if !(start..end).contains(&address) {
            return;
        }
        let index = ((address - start) / step) as u32;
        let Some(texture) = heap.tex_at(index) else { return };
        let Some((_, entry)) = heap.probe_entry(index) else { return };
        let Some((_, _, level, _, slice, _, _)) = texture.probe_view_key(entry.view) else { return };
        if slice != 0 || level >= texture.mips || !is_hdr_scene_target(&texture) {
            return;
        }
        tracing::info!(frame, level, handle = texture.handle, memory = texture.memory, "metal TAA history output");
        self.probe_post_image(frame, "taa-guides", "history-output-1-136", texture, level);
    }

    pub(super) fn probe_before_dispatch(&mut self, pipeline: &crate::pipeline::metal::MetalPipeline) {
        self.probe_allocation_buffers(pipeline, true);
        self.probe_geometry_buffers(pipeline, true);
        self.probe_ray_dispatch_buffers(pipeline, true, None);
        self.probe_gather_buffer_stage(pipeline, "before");
        self.probe_scene_light_producer(pipeline, true);
        if let Some((frame, stage)) = scene_gather_stage(pipeline) {
            self.probe_light_buffer(frame, stage, (1, 0));
            self.probe_light_buffer(frame, stage, (1, 8));
            self.probe_post_constants(frame, stage, 1, (1, 144));
            self.probe_gather_depth_patch(frame, stage);
            self.probe_gather_scene_inputs(frame, stage);
            if stage == "gather-0-inputs" {
                self.probe_gather_radiance(frame);
            } else {
                self.probe_light_buffer(frame, stage, (0, 264));
                if gather_store_trace_origin(FINAL_GATHER_1).is_some() || gather_buffer_writers_on() || gather_buffer_stages_on() {
                    self.probe_light_buffer(frame, stage, (0, 280));
                }
            }
        }
        self.probe_packed_clothing_cull_records(pipeline, "before", None);
        if let Some((frame, stage)) = screen_probe_stage(pipeline) {
            self.probe_screen_ray_io(frame, stage, "before");
        }
    }

    fn probe_gather_buffer_stage(&mut self, pipeline: &MetalPipeline, phase: &str) {
        if !gather_buffer_stages_on() {
            return;
        }
        let Some((shader, _)) = pipeline.stages.first() else { return };
        let frame = crate::frame::current();
        if !trace_scene_gather(frame) {
            return;
        }
        let atlas = gather_atlas_frame(frame);
        if atlas {
            match (shader.hash.as_str(), phase) {
                (INJECT_PROBE_RADIANCE, "before") if injection_trace_on() => {
                    for word in [8, 32, 40, 48, 56, 72] {
                        self.probe_light_buffer(frame, "gather-inject-rays", (1, word));
                    }
                    if crate::pipeline::metal::injection_tile_trace().is_some() {
                        self.probe_light_buffer(frame, "gather-inject-rays", (0, 56));
                    }
                    self.probe_post_constants(frame, "gather-inject-rays", 1, (1, 144));
                }
                (INJECT_PROBE_RADIANCE, "after") => self.probe_screen_ray_io(frame, "inject-probe-radiance", phase),
                (FILTER_PROBE_RADIANCE, "before") => {
                    self.probe_gather_atlas_input(frame, "filter-probe-radiance", "before-dword64", (1, 64));
                }
                (FILTER_PROBE_RADIANCE, "after") => self.probe_screen_ray_io(frame, "filter-probe-radiance", phase),
                _ => {}
            }
        }
        let (stage, output) = match shader.hash.as_str() {
            ACTIVATE_PROBES => ("activate-probes", 40),
            ACTIVATE_RAYS => ("activate-rays", 80),
            PREFILTER_PROBE_RADIANCE => ("prefilter", 16),
            _ => return,
        };
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let label = format!("gather-{stage}-{phase}-{seq}");
        self.probe_light_buffer(frame, &label, (1, output));
        if stage == "prefilter" && phase == "before" {
            self.probe_light_buffer(frame, &label, (0, 280));
            if atlas {
                self.probe_gather_atlas_input(frame, "probe-prefilter-atlas", &label, (1, 8));
            }
        }
    }

    fn probe_gather_atlas_input(&mut self, frame: u64, stage: &str, label: &str, binding: (u8, u32)) {
        let Some((resource, desc)) = self.probe_srv_record(1, binding) else { return };
        let (format, level) = desc.map_or((0, 0), |desc| (desc[0], desc[4]));
        let Some(texture) = crate::metal::texture::texture_as(resource, format) else { return };
        if level >= texture.mips {
            return;
        }
        tracing::info!(frame, stage, label, level, format = texture.format, w = texture.width, h = texture.height,
            handle = texture.handle, memory = texture.memory, "metal screen probe atlas input");
        self.probe_post_image(frame, stage, label, texture, level);
    }

    fn probe_scene_light_producer(&mut self, pipeline: &crate::pipeline::metal::MetalPipeline, before: bool) {
        let frame = crate::frame::current();
        let Some(series) = scene_patch_producers(frame) else { return };
        let Some((shader, _)) = pipeline.stages.first() else { return };
        static TRACE_BLUR_INPUTS: OnceLock<bool> = OnceLock::new();
        if before && shader.hash == INDIRECT_BILATERAL_BLUR
            && *TRACE_BLUR_INPUTS.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_BLUR_INPUTS"))
        {
            self.probe_indirect_blur_inputs(frame, series.origin);
        }
        static TRACE_RESOLVE_INPUTS: OnceLock<bool> = OnceLock::new();
        let resolve_inputs = before && matches!(shader.hash.as_str(), SCREEN_PROBE_RESOLVE | INDIRECT_FRAME_STATISTICS)
            && *TRACE_RESOLVE_INPUTS.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_RESOLVE_INPUTS"));
        if resolve_inputs {
            self.probe_indirect_resolve_inputs(frame, series.origin, shader.hash.as_str());
        }
        static TRACE_RADIANCE: OnceLock<bool> = OnceLock::new();
        let radiance: &[(u32, &str)] = if *TRACE_RADIANCE.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_RADIANCE_WRITES")) {
            if before && !resolve_inputs {
                match shader.hash.as_str() {
                    SCREEN_PROBE_RESOLVE => self.probe_indirect_inputs(frame, "indirect-resolve1-input", series.origin, &[(1, 88)]),
                    INDIRECT_FRAME_STATISTICS => self.probe_indirect_inputs(frame, "indirect-resolve2-input", series.origin, &[(1, 104)]),
                    INDIRECT_SPATIAL_FILTER_STD => {
                        let stage = "indirect-spatial-std-input";
                        if gather_store_trace_origin(INDIRECT_SPATIAL_FILTER_STD).is_some() {
                            self.probe_post_constants(frame, stage, 1, (0, 1032));
                            self.probe_indirect_inputs(frame, stage, series.origin, &[(1, 32), (1, 64)]);
                        } else {
                            self.probe_indirect_inputs(frame, stage, series.origin, &[(1, 64)]);
                        }
                    }
                    INDIRECT_SPATIAL_FILTER => self.probe_indirect_inputs(frame, "indirect-spatial-input", series.origin, &[(1, 64)]),
                    _ => {}
                }
            }
            match (shader.hash.as_str(), before) {
                (FINAL_GATHER_0, true) => &[(96, "radiance-gather-0-before")],
                (FINAL_GATHER_0, false) => &[(96, "radiance-gather-0-after")],
                (FINAL_GATHER_1, true) => &[(96, "radiance-gather-1-before")],
                (FINAL_GATHER_1, false) => &[(96, "radiance-gather-1-after")],
                (SCREEN_PROBE_RESOLVE, true) => &[(192, "radiance-resolve-before")],
                (SCREEN_PROBE_RESOLVE, false) => &[(192, "radiance-resolve-after")],
                (INDIRECT_SPATIAL_FILTER_STD, true) => &[(72, "radiance-spatial-std-before")],
                (INDIRECT_SPATIAL_FILTER_STD, false) => &[(72, "radiance-spatial-std-after")],
                (INDIRECT_SPATIAL_FILTER, true) => &[(72, "radiance-spatial-before")],
                (INDIRECT_SPATIAL_FILTER, false) => &[(72, "radiance-spatial-after")],
                _ => &[],
            }
        } else {
            &[]
        };
        static TRACE_456: OnceLock<bool> = OnceLock::new();
        let extra: &[(u32, &str)] = if *TRACE_456.get_or_init(|| crate::switch::on("VICTORY_METAL_SCENE_PATCH_INDIRECT_456")) {
            // Each pair can point at the same backing. Keep both bindings
            // available so a change of the ping-pong output is captured.
            match (shader.hash.as_str(), before) {
                (SCREEN_PROBE_RESOLVE, true) => &[(152, "indirect-456-resolve-before"), (200, "indirect-456-resolve-before")],
                (SCREEN_PROBE_RESOLVE, false) => &[(152, "indirect-456-resolve-after"), (200, "indirect-456-resolve-after")],
                (INDIRECT_FRAME_STATISTICS, true) => &[(128, "indirect-456-71883e40-before"), (144, "indirect-456-71883e40-before")],
                (INDIRECT_FRAME_STATISTICS, false) => &[(128, "indirect-456-71883e40-after"), (144, "indirect-456-71883e40-after")],
                ("6fad2980c2774c90", true) => &[(40, "indirect-456-6fad2980-before"), (48, "indirect-456-6fad2980-before")],
                ("6fad2980c2774c90", false) => &[(40, "indirect-456-6fad2980-after"), (48, "indirect-456-6fad2980-after")],
                (INDIRECT_BILATERAL_BLUR, true) => &[(40, "indirect-456-dce085c0-before"), (48, "indirect-456-dce085c0-before")],
                (INDIRECT_BILATERAL_BLUR, false) => &[(40, "indirect-456-dce085c0-after"), (48, "indirect-456-dce085c0-after")],
                _ => &[],
            }
        } else {
            &[]
        };
        let bindings: &[(u32, &str)] = match (sparse_gather_frame(frame), shader.hash.as_str(), before) {
            (true, SCREEN_PROBE_RESOLVE, true) => &[(120, "resolve-input-120")],
            (true, SCREEN_PROBE_RESOLVE, false) => &[(160, "resolve-160"), (168, "resolve-168"), (176, "resolve-176")],
            (true, FINAL_GATHER_0, true) if scene_gather_stage(pipeline).is_some() =>
                &[(112, "gather-before-0"), (120, "gather-alt-before-0")],
            (true, FINAL_GATHER_1, true) if scene_gather_stage(pipeline).is_some() =>
                &[(112, "gather-before-1"), (120, "gather-alt-before-1")],
            (true, FINAL_GATHER_0, false) if scene_gather_stage(pipeline).is_some() =>
                &[(112, "gather-0"), (120, "gather-alt-0")],
            (true, FINAL_GATHER_1, false) if scene_gather_stage(pipeline).is_some() =>
                &[(112, "gather-1"), (120, "gather-alt-1")],
            (true, FINAL_GATHER_0, false) => &[(112, "gather-0")],
            (true, FINAL_GATHER_1, false) => &[(112, "gather-1")],
            _ => &[],
        };
        if bindings.is_empty() && extra.is_empty() && radiance.is_empty() {
            return;
        }
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let mut captured = None;
        for &(word, stage) in radiance.iter().chain(extra).chain(bindings) {
            let at = table + u64::from(word) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let Some(texture) = heap.tex_at(((at - start) / step) as u32) else { continue };
            if stage.starts_with("indirect-456-") {
                if captured == Some(texture.handle) {
                    continue;
                }
                captured = Some(texture.handle);
            }
            let supported = if stage.starts_with("radiance-") {
                texture.format == mtl::RG11B10_FLOAT
            } else {
                matches!(texture.format, mtl::RGBA16_FLOAT | mtl::R32_UINT | mtl::RGB9E5_FLOAT)
            };
            if !supported {
                continue;
            }
            let [w, h, _] = shape(&texture);
            let Some(origin) = scene_patch_origin([w, h], series.origin) else { continue };
            let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            tracing::info!(frame, word, stage, sequence, ?origin, w, h,
                handle = texture.handle, memory = texture.memory, "metal scene patch indirect-light producer");
            self.probe_scene_patch(frame, &format!("{stage}-{sequence}"), texture, 0, origin);
        }
    }

    fn probe_indirect_blur_inputs(&mut self, frame: u64, origin: [u32; 2]) {
        let stage = "indirect-blur-input";
        self.probe_light_buffer(frame, stage, (1, 0));
        self.probe_light_buffer(frame, stage, (0, 176));
        self.probe_post_constants(frame, stage, 1, (0, 1032));
        self.probe_post_constants(frame, "indirect-blur-global", 1, (0, 224));
        self.probe_indirect_inputs(frame, stage, origin, &[(0, 688), (1, 8), (1, 16), (1, 24), (1, 32)]);
    }

    fn probe_indirect_resolve_inputs(&mut self, frame: u64, origin: [u32; 2], hash: &str) {
        type Ranges = &'static [(u8, u32)];
        let (stage, bindings, constants, buffers): (_, Ranges, _, Ranges) = match hash {
            SCREEN_PROBE_RESOLVE => ("indirect-resolve1-input", &[
                (0, 448), (0, 464), (0, 640), (0, 688), (1, 32), (1, 40), (1, 56), (1, 72), (1, 88), (1, 112),
            ], (0, 960), &[(0, 304)]),
            INDIRECT_FRAME_STATISTICS => ("indirect-resolve2-input", &[
                (0, 448), (0, 528), (0, 688), (0, 752), (1, 16), (1, 56), (1, 64), (1, 72), (1, 80), (1, 104),
            ], (0, 1032), &[(0, 176), (1, 0), (1, 8)]),
            _ => return,
        };
        for &binding in buffers {
            self.probe_light_buffer(frame, stage, binding);
        }
        self.probe_post_constants(frame, stage, 1, constants);
        self.probe_indirect_inputs(frame, stage, origin, bindings);
        if hash == INDIRECT_FRAME_STATISTICS && gather_store_trace_origin(hash).is_some() {
            self.probe_indirect_inputs(frame, stage, origin, &[(1, 40)]);
        }
    }

    fn probe_indirect_inputs(&mut self, frame: u64, stage: &str, origin: [u32; 2], bindings: &[(u8, u32)]) {
        use crate::metal::texture::kind;
        let Some(folder) = post_folder() else { return };
        let message = match stage {
            "indirect-blur-input" => "metal indirect blur input",
            "indirect-spatial-std-input" | "indirect-spatial-input" => "metal indirect spatial input",
            _ => "metal indirect resolve input",
        };
        for &(slot, word) in bindings {
            let Some((resource, desc)) = self.probe_srv_record(1, (slot, word)) else { continue };
            let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
            let Some(texture) = crate::metal::texture::texture_as(resource, format) else { continue };
            if texture.kind != kind::TWO || texture.samples != 1 || level >= texture.mips {
                continue;
            }
            let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
            let view_format = crate::metal::format::pixel(crate::resource::pc_format(format));
            tracing::info!(frame, word, level, w, h, format = texture.format, handle = texture.handle,
                memory = texture.memory, slot, view_format, stage, ?desc, "{message}");
            let name = format!("{stage}-d{word}");
            if [w, h] == [1, 1] {
                self.probe_post_image(frame, stage, &format!("d{word}"), texture, level);
                continue;
            }
            let Some(at) = scene_patch_origin([w, h], origin) else { continue };
            if texture.format == mtl::DEPTH32_FLOAT_STENCIL8 && view_format == mtl::X32_STENCIL8 {
                let Some(view) = texture.view((view_format, kind::TWO, level, 1, 0, 1, 0)) else { continue };
                let name = format!("scene-patch-{name}-stencil-frame{frame}");
                self.probe_depth_view_region(texture, view.handle, (w, h), folder, &name, true, Some(at));
            } else if crate::metal::format::has_depth(texture.format) && stage != "indirect-blur-input" {
                let Some(view) = texture.view((texture.format, kind::TWO, level, 1, 0, 1, 0)) else { continue };
                let name = format!("scene-patch-{name}-depth-frame{frame}");
                self.probe_depth_view_region(texture, view.handle, (w, h), folder, &name, false, Some(at));
            } else if !crate::metal::format::has_depth(texture.format)
                && let Some((1..=8, 1)) = crate::resource::element(texture.console_format)
            {
                self.probe_scene_patch(frame, &name, texture, level, at);
            }
        }
    }

    fn probe_gather_depth_patch(&mut self, frame: u64, stage: &str) {
        let Some(series) = scene_patch_series() else { return };
        let Some(folder) = post_folder() else { return };
        let Some((resource, desc)) = self.probe_srv_record(1, (0, 688)) else { return };
        let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
        let Some(texture) = crate::metal::texture::texture_as(resource, format) else { return };
        if texture.kind != crate::metal::texture::kind::TWO || texture.samples != 1 || level >= texture.mips {
            return;
        }
        let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
        let name = format!("{stage}-depth");
        tracing::info!(frame, stage, level, w, h, format = texture.format, handle = texture.handle,
            memory = texture.memory, "metal Final Gather depth input");
        match texture.format {
            mtl::R32_FLOAT => self.probe_scene_patch(frame, &name, texture, level, series.origin),
            mtl::DEPTH32_FLOAT | mtl::DEPTH32_FLOAT_STENCIL8 => {
                let Some(view) = texture.view((texture.format, texture.kind, level, 1, 0, 1, 0)) else { return };
                let name = format!("scene-patch-{name}-frame{frame}");
                self.probe_depth_view_region(texture, view.handle, (w, h), folder, &name, false, Some(series.origin));
            }
            _ => {}
        }
    }

    fn probe_gather_scene_inputs(&mut self, frame: u64, stage: &str) {
        let Some(series) = scene_patch_series() else { return };
        if let Some(folder) = post_folder()
            && let Some(&Root::Table(table)) = self.roots[1].first()
        {
            for (word, offset, len, name) in [
                (984, 0x9d8, 8, "tile-flags"),
                (184, 4, 4, "light-scale"),
                (184, 0, 4, "radiance-scale"),
                (224, 0x7e0, 12, "lighting-constant"),
            ] {
                let Some(view) = crate::descriptor::view(table + word * 4) else { continue };
                let range = match *view {
                    crate::descriptor::View::Constant(address, size) => Some((address, u64::from(size))),
                    _ => crate::descriptor::host::buffer_range(&view),
                };
                if let Some((address, size)) = range
                    && offset + len <= size
                    && let Some(start) = address.checked_add(offset)
                {
                    self.probe_buffer_snapshot(start, len, folder.join(format!("gather-{name}-{stage}-frame{frame}.bin")));
                }
            }
        }
        for (slot, word) in [(0, 448), (0, 736), (0, 800), (1, 40)] {
            let Some((resource, desc)) = self.probe_srv_record(1, (slot, word)) else { continue };
            let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
            let Some(texture) = crate::metal::texture::texture_as(resource, format) else { continue };
            if level >= texture.mips {
                continue;
            }
            let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
            tracing::info!(frame, stage, slot, word, level, w, h, format = texture.format,
                handle = texture.handle, memory = texture.memory, first_mip = texture.first_mip(),
                title_mips = texture.title_mips(), ?desc, "metal Final Gather sampled input");
            let name = format!("{stage}-s{slot}-d{word}");
            if w <= 256 && h <= 256 {
                self.probe_post_image(frame, "gather-input", &name, texture, level);
            } else if gather_scene_format(texture.format)
                && let Some(origin) = scene_patch_origin([w, h], series.origin)
            {
                self.probe_scene_patch(frame, &name, texture, level, origin);
            }
        }
    }

    // Evenly spaced atlas rows keep the captured footprint small across a frame series.
    fn probe_gather_radiance(&mut self, frame: u64) {
        use crate::metal::texture::kind;
        let Some(folder) = post_folder() else { return };
        let Some((resource, desc)) = self.probe_srv_record(1, (0, 632)) else { return };
        let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
        let Some(texture) = crate::metal::texture::texture_as(resource, format) else { return };
        if texture.kind != kind::TWO || texture.samples != 1 || level >= texture.mips
            || !matches!(texture.format, mtl::R32_UINT | mtl::RGB9E5_FLOAT)
        {
            return;
        }
        let [width, height] = [texture.width, texture.height].map(|n| (n >> level).max(1));
        let row = (u64::from(width) * 4).next_multiple_of(256);
        let rows = height.min(16);
        let len = (row * u64::from(rows)) as usize;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len)) else { return };
        self.current.stream.barrier();
        for sample in 0..rows {
            let y = (2 * sample + 1) * height / (2 * rows);
            self.current.stream.download(texture.handle, level, 0, [0, y, 0], [width, 1, 1],
                buffer.handle, u64::from(sample) * row, row, row);
        }
        self.current.stream.barrier();
        tracing::info!(frame, level, width, height, handle = texture.handle, memory = texture.memory,
            "metal Final Gather radiance sample");
        let path = folder.join(format!("gather-radiance-frame{frame}-w{width}-h{height}-n{rows}-row{row}.bin"));
        self.current.target_dumps.push(TargetDump { buffer, len, path, saved: AtomicBool::new(false), _texture: Some(texture) });
    }

    fn probe_screen_ray_io(&mut self, frame: u64, stage: &str, phase: &str) {
        let buffers: &[(u8, u32)] = match (stage, phase) {
            ("trace-binned-mixed-bvh-with-far", "before") => &[
                (0, 56), (0, 152), (0, 224), (0, 944), (1, 0), (1, 8), (1, 16), (1, 24), (1, 32),
                (1, 40), (1, 48), (1, 56), (1, 64), (1, 72), (1, 80), (1, 88), (1, 96),
            ],
            ("trace-binned-mixed-bvh-with-far", _) => &[(0, 944), (1, 64), (1, 72), (1, 80), (1, 88), (1, 96)],
            ("inject-probe-radiance", "before") => &[(1, 0), (1, 8), (1, 16), (1, 24), (1, 32), (1, 40), (1, 48), (1, 56)],
            _ => &[],
        };
        let images: &[u32] = match stage {
            "inject-probe-radiance" => &[104, 112, 120],
            "filter-probe-radiance" => &[104, 112],
            "prefilter-probe-radiance" => &[24, 32],
            _ => &[],
        };
        if buffers.is_empty() && images.is_empty() {
            return;
        }
        let label = format!("{stage}-{phase}");
        if stage == "trace-binned-mixed-bvh-with-far" && phase == "before" {
            self.probe_post_constants(frame, &label, 1, (1, 112));
            self.probe_bvh_root_addresses(frame);
        }
        for &binding in buffers {
            self.probe_light_buffer(frame, &label, binding);
        }
        let Some(Root::Table(table)) = self.roots[1].get(1) else { return };
        let table = *table;
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        for &offset in images {
            let at = table + u64::from(offset) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let Some(texture) = heap.tex_at(((at - start) / step) as u32) else { continue };
            let level = match crate::descriptor::view(at).as_deref() {
                Some(crate::descriptor::View::Unordered(_, _, Some(d))) => d[2],
                Some(crate::descriptor::View::Placed(true, _, d)) => d[2],
                _ => 0,
            };
            if level < texture.mips {
                tracing::info!(frame, stage, phase, offset, level, handle = texture.handle,
                    memory = texture.memory, "metal screen probe output image");
                self.probe_post_image(frame, stage, &format!("{phase}-dword{offset}"), texture, level);
            }
        }
    }

    fn probe_bvh_root_addresses(&mut self, frame: u64) {
        let Some(folder) = post_folder() else { return };
        let Some(Root::Table(table)) = self.roots[1].get(1) else { return };
        let table = *table;
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        // The traversal branches read their packed root addresses as scalar
        // data, including when they never use the SRV as a typed view.
        for offset in super::bvh::SCREEN_PROBE_ROOTS {
            let at = table + u64::from(offset) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let index = ((at - start) / step) as u32;
            let mirrored = heap.probe_view_address(index);
            let view = crate::descriptor::view(at);
            tracing::info!(frame, offset, index, ?mirrored, title_view = ?view.as_deref(),
                "metal screen probe BVH root descriptor");
            let Some([lo, hi, ..]) = mirrored else { continue };
            let address = u64::from(hi) << 32 | u64::from(lo & !0xff);
            if address != 0 {
                let path = folder.join(format!("bvh-root-slot1-dword{offset}-frame{frame}.bin"));
                // Some trees place the root far beyond the header. Record
                // the page-table state before requesting the wider readback.
                let named = crate::metal::pages::probe_named_pages(address, 16);
                let first = 0x1_0000 - (address & 0xffff);
                let wider = first + 15 * 0x1_0000;
                let (bytes, captured) = if self.probe_buffer_snapshot(address, wider, path.clone()) {
                    (wider, true)
                } else {
                    (first, self.probe_buffer_snapshot(address, first, path))
                };
                tracing::info!(frame, offset, address, bytes, captured, named = format_args!("{named:#06x}"),
                    "metal screen probe BVH root page");
            }
        }
    }

    pub(super) fn probe_character_indirect(
        &mut self,
        records_address: u64,
        records: (u64, u64),
        stride: u32,
        max: u32,
        count: Option<(u64, (u64, u64))>,
        mesh: bool,
    ) {
        let Some(mark) = self.post_probe.as_ref() else { return };
        let row_stage = match mark.sample {
            Some(DrawSample::CharacterRows { sequence, packed_inputs: true }) if mesh => {
                Some(format!("clothing-row-{sequence}-geometry"))
            }
            _ => None,
        };
        if !character_geometry(mark.stage) && row_stage.is_none() {
            return;
        }
        let (frame, stage) = (mark.frame, row_stage.as_deref().unwrap_or(mark.stage));
        if let Some((segment, words)) = self.preskin_trace_position() {
            tracing::info!(frame, stage, segment, words, records_address, stride, max,
                "metal pre-skin indirect draw binding");
        }
        self.end_pass();
        self.probe_indirect_arguments(frame, stage, records_address, records, stride, max, count);
        static CLAMPED: OnceLock<bool> = OnceLock::new();
        if mesh && *CLAMPED.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_CLAMPED_MESH")) {
            self.probe_clamped_mesh(frame, stage, max);
        }
    }

    pub(super) fn probe_packed_depth_draw(
        &mut self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
        dispatch: DepthMeshDispatch,
    ) {
        static ON: OnceLock<bool> = OnceLock::new();
        let frame = crate::frame::current();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_DEPTH"))
            || !trace_clothing_geometry(frame)
        {
            return;
        }
        let Some((mesh, _)) = pipeline.stages.iter().find(|(_, stage)| *stage == Visibility::Mesh) else { return };
        let hash = mesh.hash.as_str();
        if pipeline.stages.iter().any(|(_, stage)| *stage == Visibility::Pixel)
            && self.colors.iter().any(Option::is_some)
        {
            return;
        }
        let Some(depth) = self.depth.as_ref() else { return };
        let Some((_, texture, (width, height), slices, _)) = super::attachment(depth, true) else { return };
        let Some(shader) = mesh.translated() else { return };
        let Some((index_dword, (indices, index_bytes))) = shader.used.iter()
            .filter(|binding| binding.kind == ResourceType::Srv && binding.root == RootType::Table
                && binding.slot == 1 && matches!(binding.table_offset_dwords, 16 | 24))
            .find_map(|binding| {
                let dword = u64::from(binding.table_offset_dwords);
                self.probe_graphics_buffer_range(1, dword).map(|range| (dword, range))
            }) else { return };
        let (_, _, skin_word) = self.probe_mesh_skin_flags().unwrap_or((0, 0, 0));
        let group_word = match self.roots[0].get(4) {
            Some(Root::Constants(values)) => values.first().copied(),
            _ => None,
        };
        let (direct, records_address, max, stride, has_count) = match dispatch {
            DepthMeshDispatch::Direct(groups) => (Some(groups), 0, 0, 0, false),
            DepthMeshDispatch::Indirect { address, max, stride, count, .. } =>
                (None, address, max, stride, count.is_some()),
        };
        tracing::info!(frame, mesh = hash, depth = texture.handle, width, height, slices,
            index_dword, indices, index_bytes, skin_word = format_args!("{skin_word:#010x}"), ?group_word,
            ?direct, records_address, max, stride, has_count, "metal packed character depth draw");
        if packed_clothing_probe_index_bytes().is_some_and(|bytes| index_bytes != bytes) {
            return;
        }
        if let DepthMeshDispatch::Indirect { address, records, stride, max, count } = dispatch {
            self.end_pass();
            let stage = format!("depth-{hash}-{address:x}");
            self.probe_indirect_arguments(frame, &stage, address, records, stride, max, count);
            if let Some(folder) = post_folder() {
                self.probe_packed_clothing_groups(frame, &stage, folder);
                if (1..=256 * 1024).contains(&index_bytes) {
                    let path = folder.join(format!("packed-{stage}-indices-frame{frame}-n{index_bytes}.bin"));
                    self.probe_buffer_snapshot(indices, index_bytes, path);
                }
                if matches!(hash, "e63c35e6d9301ca8" | "cf9ea039f3cdb04d") && self.probe_packed_clothing_transforms(frame, &stage, folder, 32, 40) {
                    tracing::info!(frame, stage, depth_state = pipeline.depth,
                        cull = pipeline.raster.cull, winding = pipeline.raster.winding,
                        viewports = ?self.viewports, scissors = ?self.scissors, "metal packed clothing depth state");
                    self.probe_depth_snapshot(self.depth.map(|view| view.key()), folder,
                        &format!("post-{stage}-output-frame{frame}"));
                }
            }
        }
    }

    fn probe_clamped_mesh(&mut self, frame: u64, stage: &str, max: u32) {
        let Some(folder) = post_folder() else { return };
        let records = max.min(4);
        if records == 0 {
            return;
        }
        // The bridge returns the shared budget word and five dwords per record.
        let len = 4 + 20 * records as usize;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len)) else { return };
        self.current.stream.probe_clamped_mesh(buffer.handle, records);
        let path = folder.join(format!("clamped-{stage}-frame{frame}-records{records}.bin"));
        self.current.target_dumps.push(TargetDump {
            buffer, len, path, saved: AtomicBool::new(false), _texture: None,
        });
    }

    pub(super) fn probe_character_draw(&mut self, groups: Option<[u32; 3]>) {
        let Some(mark) = self.post_probe.as_ref().filter(|p| character_geometry(p.stage)) else { return };
        if let Some(groups) = groups {
            tracing::info!(frame = mark.frame, stage = mark.stage, ?groups, "metal character mesh groups");
        }
        self.end_pass();
    }

    /// Compare the packed mesh cull list with the full layout for this frame.
    pub(super) fn clothing_probe_direct_groups(&self) -> Option<(u32, u32)> {
        static COLOR: OnceLock<bool> = OnceLock::new();
        static DEPTH: OnceLock<bool> = OnceLock::new();
        let color = *COLOR.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_ALL_GROUPS"));
        let depth = *DEPTH.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_ALL_DEPTH_GROUPS"));
        let frame = crate::frame::current();
        if !(color || depth) || !trace_clothing_geometry(frame) {
            return None;
        }
        static SECOND_ONLY: OnceLock<bool> = OnceLock::new();
        if *SECOND_ONLY.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_GROUPS_SECOND_ONLY"))
            && !settings().is_some_and(|(at, _)| match at {
                ProbeAt::Requested { marker, twice: true } => requested_frame(marker, true) == Some((frame, 2)),
                _ => false,
            })
        {
            return None;
        }
        let pipeline = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| p.mesh)?;
        let (mesh, _) = pipeline.stages.iter().find(|(_, stage)| *stage == Visibility::Mesh)?;
        let (indices, index_bytes) = match mesh.hash.as_str() {
            "093c64546c55554e" | "ef5409053e14aa82" if color => {
                let views = self.packed_clothing_views()?;
                (views.indices, views.index_bytes)
            }
            "e63c35e6d9301ca8" | "cf9ea039f3cdb04d" if depth => self.probe_graphics_buffer_range(1, 16)?,
            _ => return None,
        };
        if packed_clothing_probe_index_bytes().is_some_and(|bytes| bytes != index_bytes) {
            return None;
        }
        let Root::Constants(values) = self.roots[0].get(4)? else { return None };
        let &word = values.first()?;
        if word & (1 << 28) == 0 || index_bytes < 12 {
            return None;
        }
        let mut header = [0; 4];
        if !crate::host::read_into(indices as *const u8, &mut header) {
            return None;
        }
        let groups = u32::from_le_bytes(header) & 0x1_ffff;
        ((1..=128).contains(&groups) && 12 + u64::from(groups) * 16 <= index_bytes)
            .then_some((groups, word & !(1 << 28)))
    }

    pub(super) fn clothing_probe_raster(
        &self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
    ) -> (crate::metal::Handle, u64) {
        let normal = (pipeline.depth, pipeline.raster.cull);
        static MODE: OnceLock<ClothingRasterProbe> = OnceLock::new();
        let mode = MODE.get_or_init(|| {
            match std::env::var("VICTORY_METAL_TRACE_CLOTHING_RASTER").as_deref() {
                Ok("depth") => ClothingRasterProbe::Depth,
                Ok("cull") => ClothingRasterProbe::Cull,
                _ if crate::switch::on("VICTORY_METAL_TRACE_CLOTHING_WITHOUT_DEPTH") => ClothingRasterProbe::SelectedDepth,
                _ => ClothingRasterProbe::Off,
            }
        });
        match mode {
            ClothingRasterProbe::Off => normal,
            ClothingRasterProbe::SelectedDepth => {
                let Some(mark) = self.post_probe.as_ref().filter(|mark| mark.stage.starts_with("clothing-")) else {
                    return normal;
                };
                tracing::info!(frame = mark.frame, stage = mark.stage, depth = pipeline.depth, "metal clothing probe bypassed depth testing");
                (0, pipeline.raster.cull)
            }
            ClothingRasterProbe::Depth | ClothingRasterProbe::Cull => {
                let frame = crate::frame::current();
                if !trace_clothing_geometry(frame) || !pipeline.mesh {
                    return normal;
                }
                let Some((shader, _)) = pipeline.stages.iter().find(|(_, stage)| *stage == Visibility::Pixel) else {
                    return normal;
                };
                if clothing_geometry_names(&shader.hash).is_none() {
                    return normal;
                }
                static REPORTED: AtomicBool = AtomicBool::new(false);
                if !REPORTED.swap(true, Ordering::Relaxed) {
                    tracing::info!(frame, ?mode, "metal clothing raster probe changed matched mesh draws for this frame");
                }
                match mode {
                    ClothingRasterProbe::Depth => (0, pipeline.raster.cull),
                    _ => (pipeline.depth, 0),
                }
            }
        }
    }

    /// Capture the inputs and output of the selected lighting and post passes.
    pub(super) fn probe_post_inputs(
        &mut self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
    ) -> Option<PostDraw> {
        let folder = post_folder()?;
        // End the sampled draw before another draw can write to the same attachment.
        if self.post_probe.as_ref().is_some_and(|mark| mark.sample.is_some()) {
            self.end_pass();
        }
        let (shader, _) = pipeline
            .stages
            .iter()
            .find(|(_, stage)| *stage == Visibility::Pixel)?;
        let frame = crate::frame::current();
        if let Some(series) = scene_patch_series().filter(|series| series.contains(frame))
            && let Some(mark) = self.begin_scene_patch(frame, series.origin, &shader.hash)
        {
            return Some(mark);
        }
        if trace_sun_writers(frame) {
            for slot in 0..self.colors.len() {
                if let Some((_, texture, _, _, _)) = self.colors[slot].as_ref().and_then(|t| super::attachment(t, false))
                    && is_sun_mask(&texture)
                {
                    self.probe_sun_binding(frame, "draw", &shader.hash, slot as u8, 0, &texture);
                }
            }
            if skin_shader(pipeline).is_some()
                && let Some(reflected) = shader.translated()
                && let Some((start, end, step, heap)) = self.heap_spans[0]
            {
                for u in reflected.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
                    let Some(Root::Table(table)) = self.roots[0].get(usize::from(u.slot)) else { continue };
                    let at = table + u64::from(u.table_offset_dwords) * 4;
                    if (start..end).contains(&at)
                        && let Some(texture) = heap.tex_at(((at - start) / step) as u32)
                        && is_sun_mask(&texture)
                    {
                        self.probe_sun_binding(frame, "lighting", &shader.hash, u.slot, u.table_offset_dwords, &texture);
                    }
                }
            }
        }
        static COLOR_PATCH: OnceLock<Option<([u32; 2], usize)>> = OnceLock::new();
        let patch = COLOR_PATCH.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_TRACE_COLOR_PATCH").ok()?;
            let mut parts = value.split(',').map(str::trim);
            let origin = [parts.next()?.parse().ok()?, parts.next()?.parse().ok()?];
            let attachment = parts.next().map_or(Some(0), |part| part.parse().ok())?;
            parts.next().is_none().then_some((origin, attachment))
        });
        if let Some((origin, attachment)) = *patch
            && settings().and_then(|(at, _)| at.frame()) == Some(frame)
            && let Some(mark) = self.begin_color_patch(frame, origin, attachment, &shader.hash, folder)
        {
            return Some(mark);
        }
        static CHARACTER_ROWS: OnceLock<bool> = OnceLock::new();
        if *CHARACTER_ROWS.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_CHARACTER_ROWS"))
            && trace_clothing_geometry(frame)
            && let Some(layout) = super::material::material_layout(&shader.hash)
            && let Some((attachment, target, (width, height), 1, _)) =
                self.colors.first().and_then(Option::as_ref).and_then(|color| super::attachment(color, false))
            && attachment.slice == 0 && attachment.level == 0 && target.samples == 1
            && matches!(target.format, mtl::RGBA8_UNORM | mtl::RGBA8_UNORM_SRGB)
            && (width, height) == (target.width, target.height) && width >= 512 && height >= 256
        {
            static DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));
            let sequence = {
                let mut draws = DRAWS.lock().unwrap_or_else(|error| error.into_inner());
                if draws.0 != frame { *draws = (frame, 0); }
                draws.1 += 1;
                draws.1
            };
            if sequence <= 256 {
                let indices = self.packed_clothing_views().map(|views| (views.indices, views.index_bytes));
                let packed_inputs = pipeline.mesh && indices.is_some_and(|(_, bytes)| character_row_input_size(bytes));
                let mark = PostDraw { frame, stage: "character-rows", target, level: 0,
                    sample: Some(DrawSample::CharacterRows { sequence, packed_inputs }) };
                tracing::info!(frame, sequence, pixel = %shader.hash, kind = layout.kind, ?indices,
                    width, height, "metal sampled character color rows");
                self.end_pass();
                if packed_inputs {
                    let stage = format!("clothing-row-{sequence}-geometry");
                    self.probe_packed_clothing_buffers(pipeline, frame, &stage, folder);
                }
                self.probe_character_rows(&mark, sequence, "before");
                return Some(mark);
            }
        }
        let clothing = trace_clothing_geometry(frame)
            .then(|| clothing_geometry_names(&shader.hash))
            .flatten()
            .filter(|_| packed_clothing_probe_index_bytes().is_none_or(|bytes| {
                self.packed_clothing_views().is_some_and(|views| views.index_bytes == bytes)
            }));
        let (mut stage, inputs): (_, &[(u32, &str)]) = match shader.hash.as_str() {
            crate::exposure_rate::PROGRAM => {
                ("exposure", &[(8, "input-luma"), (16, "input-history")])
            }
            "7c649c422f6208e4" | "21da915f3071c7a5" => {
                ("composite", &[(304, "input-scene"), (32, "input-exposure")])
            }
            "6318f669e4f17d65" | "5970ee6dbc47ec61" => (
                "composite",
                &[
                    (304, "input-scene"),
                    (80, "input-layer"),
                    (32, "input-exposure"),
                ],
            ),
            "c0a7fe77b1862e10" if !light_resolve_probe_on() => ("skin-bake", &[]),
            "813a7ead7f09ebd7" if trace_hdr(frame) => ("scene-blit", &[]),
            "f79e8a2e8c379374" if trace_hdr(frame) => ("hair-copy", &[]),
            "c720c39d47924869" if trace_hdr(frame) => ("alpha-transmission", &[]),
            "456f02b52910aabc" if trace_hdr(frame) => ("optical-composite", &[]),
            "758649b5598455c8" if trace_hdr(frame) => ("sun-scattering", &[]),
            "1af4a50c7fb40c97" if trace_hdr(frame) => ("translucent-material", &[]),
            "6695d7f5e3f6d351" if trace_head_geometry(frame) => ("head-geometry", &[]),
            "b15ba4896d650511" | "a825f7c6be0de95c" if trace_head_geometry(frame) => ("head-packed-geometry", &[]),
            _ if let Some(names) = clothing => (names[0], &[]),
            _ if skin_shader(pipeline).is_some()
                && settings().is_some_and(|(at, _)| at.frame() == Some(frame)) =>
            {
                ("lighting", &[])
            }
            _ => return None,
        };
        let (target, texture, (w, h), count, _) =
            super::attachment(self.colors.first()?.as_ref()?, false)?;
        if count != 1
            || texture.samples != 1
            || target.slice != 0
            || (matches!(stage, "composite" | "lighting") && (w < 512 || h < 256))
            || (stage == "exposure" && (w > 16 || h > 16))
        {
            return None;
        }
        let hdr = matches!(stage, "scene-blit" | "hair-copy" | "alpha-transmission" | "optical-composite"
            | "sun-scattering" | "translucent-material");
        let head = head_geometry(stage);
        if head {
            static HEAD_DRAWS: Mutex<(u64, usize)> = Mutex::new((0, 0));
            const ORDINARY: &[&str] = &["head-geometry", "head-2-geometry", "head-3-geometry", "head-4-geometry"];
            const PACKED: &[&str] = &["head-packed-geometry", "head-packed-2-geometry", "head-packed-3-geometry", "head-packed-4-geometry"];
            let names = if stage == "head-packed-geometry" { PACKED } else { ORDINARY };
            let mut draws = HEAD_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
            if draws.0 != frame {
                *draws = (frame, 0);
            }
            stage = *names.get(draws.1)?;
            draws.1 += 1;
        }
        if let Some(names) = clothing.filter(|names| stage == names[0]) {
            static DRAW_COUNTS: Mutex<(u64, BTreeMap<&str, usize>)> = Mutex::new((0, BTreeMap::new()));
            let mut counts = DRAW_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            if counts.0 != frame {
                *counts = (frame, BTreeMap::new());
            }
            let count = counts.1.entry(names[0]).or_default();
            stage = *names.get(*count)?;
            *count += 1;
        }
        let geometry = character_geometry(stage);
        let capture = if stage == "skin-bake" {
            bake_capture()
        } else if hdr || geometry {
            static CAPTURED: Mutex<(u64, BTreeSet<&str>)> = Mutex::new((0, BTreeSet::new()));
            let mut captured = CAPTURED.lock().unwrap_or_else(|e| e.into_inner());
            if captured.0 != frame {
                *captured = (frame, BTreeSet::new());
            }
            (geometry || is_hdr_scene_target(&texture)) && captured.1.insert(stage)
        } else {
            post_capture(stage, frame)
        };
        if !capture {
            return None;
        }
        let mark = PostDraw {
            sample: None,
            frame,
            stage,
            target: texture.clone(),
            level: u32::from(target.level),
        };
        let exposure_step =
            (stage == "exposure").then(|| f32::from_bits(crate::exposure_rate::step_bits()));
        tracing::info!(frame, stage, hash = %shader.hash, output = texture.handle, w, h, ?exposure_step, "metal post probe draw");
        if geometry {
            tracing::info!(
                frame, stage, mesh = pipeline.mesh, depth_state = pipeline.depth,
                cull = pipeline.raster.cull, winding = pipeline.raster.winding,
                viewports = ?self.viewports, scissors = ?self.scissors,
                "metal character geometry state"
            );
            self.probe_character_mesh_bindings(frame, stage, pipeline);
        }
        if !inputs.is_empty() {
            self.end_pass();
        }
        if hdr || geometry {
            self.end_pass();
            self.probe_post_image(frame, stage, "before", mark.target.clone(), mark.level);
            if geometry {
                self.probe_depth_snapshot(self.depth.map(|view| view.key()), folder,
                    &format!("post-{stage}-depth-before-frame{frame}"));
                self.probe_packed_clothing_buffers(pipeline, frame, stage, folder);
            }
            let offsets: &[(u8, u32)] = match stage {
                "scene-blit" => &[(0, 0)],
                "hair-copy" => &[(0, 16)],
                "optical-composite" => &[(1, 16), (1, 24), (1, 40)],
                _ => &[],
            };
            for &(slot, offset) in offsets {
                let Some((resource, desc)) = self.probe_srv_record(0, (slot, offset)) else { continue };
                let (format, level) = desc.map_or((0, 0), |words| (words[0], words[4]));
                let Some(source) = crate::metal::texture::texture_as(resource, format) else { continue };
                tracing::info!(frame, stage, slot, offset, handle = source.handle, level, format = source.format,
                    "metal HDR scene draw source");
                self.probe_post_image(frame, stage, &format!("input-{slot}-{offset}"), source, level);
            }
        }
        if stage == "lighting" && shader.hash == "677ea27c05f1a634"
            && crate::switch::on("VICTORY_METAL_TRACE_LIGHTING_SURFACES")
        {
            self.probe_lighting_surfaces(frame);
        }
        if stage == "composite" {
            self.probe_post_constants(frame, stage, 0, (1, 336));
        } else if stage == "exposure" {
            self.probe_post_constants(frame, stage, 0, (1, 40));
        }
        for &(offset, name) in inputs {
            if !reflected_srv(shader, (1, offset)) {
                continue;
            }
            let Some((resource, desc)) = self.probe_srv_record(0, (1, offset)) else {
                continue;
            };
            let (format, level) = desc.map_or((0, 0), |d| (d[0], d[4]));
            let Some(input) = crate::metal::texture::texture_as(resource, format) else {
                continue;
            };
            if level >= input.mips
                || input.title_mips() != input.mips
                || input.handle == texture.handle
            {
                continue;
            }
            tracing::info!(
                frame,
                stage,
                name,
                offset,
                handle = input.handle,
                level,
                "metal post probe input"
            );
            self.probe_post_image(frame, stage, name, input, level);
        }
        Some(mark)
    }

    fn probe_lighting_surfaces(&mut self, frame: u64) {
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let Some(&Root::Table(table)) = self.roots[0].first() else { return };
        self.end_pass();
        // Screen-space loads in the tiled lighting program, followed by its sun-mask sample.
        for word in [1168_u32, 1000, 432, 488, 992, 1264, 752, 584, 1312, 664, 32, 808] {
            let address = table + u64::from(word) * 4;
            if !(start..end).contains(&address) {
                continue;
            }
            let Some(input) = heap.tex_at(((address - start) / step) as u32) else { continue };
            let desc = self.probe_srv_record(0, (0, word)).and_then(|(_, desc)| desc);
            let level = desc.map_or(0, |desc| desc[4]);
            tracing::info!(frame, word, level, extent = ?shape(&input), format = input.format,
                handle = input.handle, "metal tiled lighting surface");
            if level >= input.mips {
                continue;
            }
            let name = format!("word{word}");
            if input.format == mtl::DEPTH32_FLOAT_STENCIL8 {
                let stencil = desc.is_some_and(|d| {
                    crate::metal::format::pixel(crate::resource::pc_format(d[0])) == mtl::X32_STENCIL8
                        || (d[0] == 0 && d[1] == 4 && d[6] == 1)
                });
                let format = if stencil { mtl::X32_STENCIL8 } else { input.format };
                if let Some(folder) = post_folder()
                    && let Some(view) = input.view((format, input.kind, level, 1, 0, 1, 0))
                {
                    let size = ((input.width >> level).max(1), (input.height >> level).max(1));
                    let path = format!("post-lighting-surfaces-{name}-frame{frame}");
                    self.probe_depth_view(input, view.handle, size, folder, &path, stencil);
                }
            } else {
                self.probe_post_image(frame, "lighting-surfaces", &name, input, level);
            }
        }
    }

    fn probe_packed_clothing_buffers(
        &mut self,
        pipeline: &crate::pipeline::metal::MetalPipeline,
        frame: u64,
        stage: &str,
        folder: &std::path::Path,
    ) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !stage.starts_with("clothing-")
            || !*ENABLED.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_BUFFERS"))
        {
            return;
        }
        let Some((mesh, _)) = pipeline.stages.iter().find(|(_, stage)| *stage == Visibility::Mesh) else { return };
        let hash = mesh.hash.as_str();
        if !matches!(hash, "093c64546c55554e" | "41b1fbed3ee9b8ff" | "0d9099a35c000feb" | "ef5409053e14aa82") {
            return;
        }
        let Some(views) = self.packed_clothing_views() else { return };
        // Both multi-UV variants use table 1 dwords 24/40/48 for the index,
        // model and projection records and the same pre-skin pool selector.
        let multi_uv = matches!(hash, "093c64546c55554e" | "ef5409053e14aa82");
        let vertex_data = if multi_uv { views.positions_on_root_page() } else { None };
        let captures = [Some(("positions", views.vertex, 128)), Some(("indices", views.indices, views.index_bytes)),
            vertex_data.map(|(address, bytes)| ("vertex-data", address, bytes))];
        for (name, address, bytes) in captures.into_iter().flatten() {
            if !(1..=256 * 1024).contains(&bytes) {
                continue;
            }
            let path = folder.join(format!("packed-{stage}-{name}-frame{frame}-n{bytes}.bin"));
            let captured = self.probe_buffer_snapshot(address, bytes, path);
            tracing::info!(frame, stage, mesh = hash, name, address, bytes, captured, "metal captured packed clothing input");
        }
        if multi_uv {
            self.probe_packed_clothing_groups(frame, stage, folder);
            self.probe_packed_clothing_transforms(frame, stage, folder, 40, 48);
            if let Some((_, bytes)) = vertex_data {
                self.probe_packed_clothing_skin(frame, stage, folder, bytes / 8);
            }
        }
    }

    fn probe_packed_clothing_transforms(
        &mut self, frame: u64, stage: &str, folder: &std::path::Path,
        model_dword: u64, projection_dword: u32,
    ) -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_CLOTHING_TRANSFORMS")) {
            return false;
        }
        // The color variant adds material inputs before the model and projection bindings.
        self.probe_post_constants(frame, stage, 0, (1, projection_dword));
        let Some((address, bytes)) = self.probe_graphics_buffer_range(1, model_dword) else { return false };
        let bytes = bytes.min(128);
        let named = crate::metal::pages::probe_named_pages(address, 2);
        let path = folder.join(format!("packed-{stage}-models-frame{frame}-n{bytes}.bin"));
        let captured = self.probe_buffer_snapshot(address, bytes, path);
        tracing::info!(frame, stage, address, bytes, model_dword, projection_dword, captured,
            named = format_args!("{named:#04x}"), "metal captured packed clothing transforms");
        captured
    }

    fn probe_packed_clothing_groups(&mut self, frame: u64, stage: &str, folder: &std::path::Path) {
        let Some(Root::Constants(values)) = self.roots[0].get(4) else { return };
        let Some(&word) = values.first() else { return };
        let selected = word & (1 << 28) != 0;
        let heap_index = u64::from(word & 0x3ff);
        let first_group = u64::from((word >> 6) & 0x001f_fff0);
        tracing::info!(frame, stage, word = format_args!("{word:#010x}"), selected, heap_index,
            first_group, "metal probed packed clothing group selection");
        if !selected {
            return;
        }
        let Some((start, end, step, _)) = self.heap_spans[0] else { return };
        let Some(descriptor) = start.checked_add(heap_index * step).filter(|at| *at < end) else { return };
        let Some(view) = crate::descriptor::view(descriptor) else { return };
        let Some((base, view_bytes, stride)) = crate::descriptor::host::view_layout(&view) else { return };
        if !(1..=64).contains(&stride) {
            return;
        }
        let offset = first_group * stride;
        let bytes = view_bytes.saturating_sub(offset).min(128 * stride);
        let Some(address) = base.checked_add(offset) else { return };
        let path = folder.join(format!("packed-{stage}-groups-frame{frame}-stride{stride}-n{bytes}.bin"));
        let captured = self.probe_buffer_snapshot(address, bytes, path);
        tracing::info!(frame, stage, address, bytes, stride, captured,
            "metal captured packed clothing group indices");
    }

    fn probe_graphics_buffer_range(&self, slot: usize, dword: u64) -> Option<(u64, u64)> {
        let Root::Table(table) = *self.roots[0].get(slot)? else { return None };
        let view = crate::descriptor::view(table.checked_add(dword * 4)?)?;
        crate::descriptor::host::buffer_range(&view)
    }

    fn probe_mesh_skin_flags(&self) -> Option<(u64, u64, u32)> {
        let (draw, draw_bytes) = self.probe_graphics_buffer_range(1, 0).filter(|&(_, len)| len >= 0x58)?;
        let flags_address = draw.checked_add(0x54)?;
        let mut flags = [0; 4];
        if !crate::host::read_into(flags_address as *const u8, &mut flags) {
            return None;
        }
        Some((draw, draw_bytes, u32::from_le_bytes(flags)))
    }

    fn probe_packed_clothing_skin(&mut self, frame: u64, stage: &str, folder: &std::path::Path, vertices: u64) {
        let Some((draw, draw_bytes, word)) = self.probe_mesh_skin_flags() else { return };
        // This mesh chooses one of two pre-skin data pools. The low 24 bits
        // name a 16-byte block and the high bits select the position format.
        let dword = if word & 0x0300_0000 == 0 { 264 } else { 672 };
        let offset = u64::from(word & 0x00ff_ffff) << 4;
        let stride = if word & (1 << 29) != 0 { 12 } else if word & (1 << 28) != 0 { 4 } else { 8 };
        let source = self.probe_graphics_buffer_range(0, dword);
        let trace = self.preskin_trace_position();
        let draw_bytes = draw_bytes.min(128);
        let path = folder.join(format!("packed-{stage}-skin-draw-frame{frame}-n{draw_bytes}.bin"));
        let header_captured = self.probe_buffer_snapshot(draw, draw_bytes, path);
        tracing::info!(frame, stage, word = format_args!("{word:#010x}"), dword, offset, stride,
            ?source, header_captured, ?trace, "metal probed the packed clothing skin source");
        let Some((base, view_bytes)) = source else { return };
        let bytes = 32 + stride * vertices;
        if offset + bytes > view_bytes {
            return;
        }
        let Some(address) = base.checked_add(offset) else { return };
        let named = crate::metal::pages::probe_named_pages(address, 8);
        let path = folder.join(format!("packed-{stage}-skin-source-frame{frame}-stride{stride}-n{bytes}.bin"));
        let captured = self.probe_buffer_snapshot(address, bytes, path);
        tracing::info!(frame, stage, address, bytes, stride, named = format_args!("{named:#04x}"), captured,
            "metal captured packed clothing skin positions");
    }

    fn probe_character_mesh_bindings(
        &self,
        frame: u64,
        stage: &str,
        pipeline: &crate::pipeline::metal::MetalPipeline,
    ) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_CHARACTER_MESH_BINDINGS")) {
            return;
        }
        let Some((shader, _)) = pipeline.stages.iter().find(|(_, visibility)| *visibility == Visibility::Mesh) else {
            return;
        };
        let Some(translated) = shader.translated() else { return };
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        for binding in translated.used.iter().filter(|binding| binding.kind == ResourceType::Srv) {
            let slot = binding.slot;
            let offset = binding.table_offset_dwords;
            match (&binding.root, self.roots[0].get(usize::from(slot))) {
                (RootType::Table, Some(Root::Table(table))) => {
                    let address = table.saturating_add(u64::from(offset) * 4);
                    let view = crate::descriptor::view(address);
                    let bytes = view.as_deref().and_then(crate::descriptor::host::buffer_range);
                    let entry = if step != 0 && (start..end).contains(&address) {
                        heap.probe_entry(((address - start) / step) as u32)
                    } else {
                        None
                    };
                    tracing::info!(frame, stage, mesh = %shader.hash, slot, offset, stride = binding.stride,
                        title = ?view.as_deref(), ?bytes, native = ?entry,
                        "metal character mesh table binding");
                }
                (RootType::Descriptor, Some(Root::View(address))) => {
                    let (region_end, readable) = crate::host::source_region(*address as usize);
                    let named = crate::metal::pages::probe_named_pages(*address, 16);
                    let readable_bytes = if readable { region_end.saturating_sub(*address as usize) } else { 0 };
                    tracing::info!(frame, stage, mesh = %shader.hash, slot, address, stride = binding.stride,
                        readable_bytes, named = format_args!("{named:#06x}"),
                        "metal character mesh root view");
                }
                _ => {}
            }
        }
    }

    /// Keep both 32x32 samples in one readback until this segment completes.
    fn begin_color_patch(
        &mut self, frame: u64, origin: [u32; 2], slot: usize, pixel: &str, folder: &std::path::Path,
    ) -> Option<PostDraw> {
        let (attachment, target, (w, h), 1, _) = super::attachment(self.colors.get(slot)?.as_ref()?, false)? else {
            return None;
        };
        if attachment.level != 0 || attachment.slice != 0 || target.samples != 1
            || !matches!(target.format, mtl::RGBA8_UNORM | mtl::RGBA8_UNORM_SRGB)
            || w < 512 || h < 256 || origin[0].checked_add(32)? > w || origin[1].checked_add(32)? > h
        {
            return None;
        }
        static DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));
        let sequence = {
            let mut draws = DRAWS.lock().unwrap_or_else(|e| e.into_inner());
            if draws.0 != frame { *draws = (frame, 0); }
            if draws.1 >= 2048 { return None; }
            draws.1 += 1;
            draws.1
        };
        static TRACE_MATERIALS: OnceLock<bool> = OnceLock::new();
        if *TRACE_MATERIALS.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_COLOR_PATCH_MATERIALS"))
            && let Some(layout) = super::material::material_layout(pixel)
            && layout.is_world()
        {
            self.probe_material_sources(frame, pixel, layout, Some(sequence));
        }
        let len = 2 * 32 * 256;
        let buffer = crate::metal::metal()?.new_buffer(len)?;
        let handle = buffer.handle;
        self.end_pass();
        self.copy_texture_patch(&target, 0, origin, handle, 0);
        let path = folder.join(format!("color-patch-{frame}-{sequence}-{pixel}-t{}-w{w}-h{h}.bin", target.handle));
        self.current.target_dumps.push(TargetDump {
            buffer, len, path, saved: AtomicBool::new(false), _texture: Some(target.clone()),
        });
        Some(PostDraw {
            frame, stage: "color-patch", target, level: 0,
            sample: Some(DrawSample::ColorPatch { origin, buffer: handle, sequence }),
        })
    }

    fn copy_texture_patch(&mut self, target: &MetalTexture, level: u32, [x, y]: [u32; 2], buffer: u64, offset: u64) {
        self.current.stream.barrier();
        self.current.stream.download(target.handle, level, 0, [x, y, 0], [32, 32, 1], buffer, offset, 256, 32 * 256);
        self.current.stream.barrier();
    }

    fn begin_scene_patch(&mut self, frame: u64, origin: [u32; 2], pixel: &str) -> Option<PostDraw> {
        static LIGHTING: AtomicU64 = AtomicU64::new(0);
        static COMPOSITE: AtomicU64 = AtomicU64::new(0);
        let (stage, captured, format) = match pixel {
            "677ea27c05f1a634" => ("lighting", &LIGHTING, mtl::RGBA16_FLOAT),
            "7c649c422f6208e4" | "21da915f3071c7a5" | "6318f669e4f17d65" | "5970ee6dbc47ec61" =>
                ("composite", &COMPOSITE, mtl::RGB10A2_UNORM),
            _ => return None,
        };
        let (attachment, target, (w, h), 1, _) = super::attachment(self.colors.first()?.as_ref()?, false)? else {
            return None;
        };
        if target.format != format || target.samples != 1 || attachment.slice != 0
            || w < 512 || h < 256 || origin[0].checked_add(32)? > w || origin[1].checked_add(32)? > h
            || captured.fetch_max(frame, Ordering::Relaxed) >= frame
        {
            return None;
        }

        self.end_pass();
        if stage == "lighting" {
            self.probe_scene_lighting_parameters(frame);
            self.probe_scene_light_tiles(frame, origin);
        } else if let Some((resource, desc)) = self.probe_srv_record(0, (1, 32)) {
            let (format, level) = desc.map_or((0, 0), |words| (words[0], words[4]));
            if let Some(source) = crate::metal::texture::texture_as(resource, format)
                && source.format == mtl::RGBA32_FLOAT && source.width <= 16 && source.height == 1
            {
                self.probe_post_image(frame, "scene-patch", "exposure", source, level);
            }
        }
        if stage == "lighting"
            && let Some((start, end, step, heap)) = self.heap_spans[0]
            && let Some(&Root::Table(table)) = self.roots[0].first()
        {
            for (word, label, format) in [
                (584, "base-color", mtl::RGBA8_UNORM_SRGB),
                (992, "depth", mtl::R32_FLOAT),
                (1000, "surface", mtl::RGBA8_UNORM),
                (1168, "normal", mtl::RGBA8_UNORM),
                (1264, "emissive", mtl::RGBA8_UNORM),
                (808, "sun-mask", mtl::BGR5A1_UNORM),
                (400, "indirect-400", mtl::R32_UINT),
                (456, "indirect-456", mtl::R32_UINT),
                (1008, "indirect-1008", mtl::R32_UINT),
            ] {
                let address = table + u64::from(word) * 4;
                if (start..end).contains(&address)
                    && let Some(input) = heap.tex_at(((address - start) / step) as u32)
                    && input.format == format
                    && let Some((_, desc)) = self.probe_srv_record(0, (0, word))
                {
                    if matches!(word, 400 | 456 | 1008) && scene_patch_producers(frame).is_some() {
                        tracing::info!(frame, word, handle = input.handle, memory = input.memory,
                            "metal scene patch indirect-light consumer");
                    }
                    self.probe_scene_patch(frame, label, input, desc.map_or(0, |d| d[4]), origin);
                }
            }
        }
        Some(PostDraw {
            sample: Some(DrawSample::ScenePatch(origin)),
            frame,
            stage,
            target,
            level: u32::from(attachment.level),
        })
    }

    fn probe_scene_lighting_parameters(&mut self, frame: u64) {
        let Some(folder) = post_folder() else { return };
        // The tiled shader reads the second float at word 168 before its
        // final RGB multiplies. Read the sun vector and indirect-sampling
        // scale at the same draw.
        for (slot, word, offset, bytes, name) in [
            (0, 168, 0, 16, "lighting-scale"),
            (1, 0, 0x110, 48, "lighting-sun"),
            (1, 32, 0x4c, 8, "lighting-indirect-scale"),
            // The first eight 512-byte records cover the light IDs in the
            // diner tiles. The separate tile capture reports the actual IDs.
            (0, 216, 0, 8 * 512, "lighting-local-records-0-7"),
        ] {
            if let Some((address, len)) = self.probe_graphics_buffer_range(slot, word)
                && offset + bytes <= len
                && let Some(start) = address.checked_add(offset)
            {
                self.probe_buffer_snapshot(start, bytes, folder.join(format!("scene-patch-{name}-frame{frame}.bin")));
            }
        }
    }

    fn probe_scene_light_tiles(&mut self, frame: u64, [x, y]: [u32; 2]) {
        use crate::metal::texture::kind;
        let Some(texture) = self.probe_srv((1, 80)) else { return };
        let actual = shape(&texture);
        if !TILE_LIST_SHAPES.contains(&actual) || texture.format != mtl::R32_UINT
            || texture.samples != 1 || !matches!(texture.kind, kind::THREE | kind::TWO_ARRAY)
        {
            return;
        }
        // The pixel shader indexes the list with screen position / 8.
        let tiles = [x / 8, y / 8];
        let [w, h] = [(x + 31) / 8 - tiles[0] + 1, (y + 31) / 8 - tiles[1] + 1];
        if tiles[0] + w > actual[0] || tiles[1] + h > actual[1] {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let layers = actual[2];
        let row = 256;
        let image = row * u64::from(h);
        let len = (image * u64::from(layers)) as usize;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len)) else { return };
        self.current.stream.barrier();
        for layer in 0..layers {
            let (slice, z) = if texture.kind == kind::THREE { (0, layer) } else { (layer, 0) };
            self.current.stream.download(
                texture.handle, 0, slice, [tiles[0], tiles[1], z], [w, h, 1],
                buffer.handle, u64::from(layer) * image, row, image,
            );
        }
        self.current.stream.barrier();
        let path = folder.join(format!(
            "scene-light-tiles-frame{frame}-x{}-y{}-w{w}-h{h}-n{layers}-row{row}.bin", tiles[0], tiles[1],
        ));
        self.current.target_dumps.push(TargetDump { buffer, len, path, saved: AtomicBool::new(false), _texture: Some(texture) });
    }

    fn probe_scene_patch(&mut self, frame: u64, stage: &str, texture: Arc<MetalTexture>, level: u32, origin: [u32; 2]) {
        if level >= texture.mips || texture.samples != 1 || texture.kind != crate::metal::texture::kind::TWO
            || origin[0].saturating_add(32) > (texture.width >> level).max(1)
            || origin[1].saturating_add(32) > (texture.height >> level).max(1)
        {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let len = 32 * 256;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len)) else { return };
        self.copy_texture_patch(&texture, level, origin, buffer.handle, 0);
        let path = folder.join(format!("scene-patch-{stage}-frame{frame}-f{}.bin", texture.format));
        self.current.target_dumps.push(TargetDump { buffer, len, path, saved: AtomicBool::new(false), _texture: Some(texture) });
    }

    /// Sample a character's color writes across the image without retaining a full target per draw.
    fn probe_character_rows(&mut self, mark: &PostDraw, sequence: u32, side: &str) {
        let Some(folder) = post_folder() else { return };
        let texture = &mark.target;
        let row = (u64::from(texture.width) * 4).next_multiple_of(256);
        let len = row * 8;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else { return };
        self.current.stream.barrier();
        for band in 0..8 {
            let y = ((2 * band + 1) * texture.height) / 16;
            self.current.stream.download(texture.handle, 0, 0, [0, y, 0], [texture.width, 1, 1],
                buffer.handle, u64::from(band) * row, row, row);
        }
        self.current.stream.barrier();
        let path = folder.join(format!("character-rows-{}-{sequence}-{side}-w{}-h{}-row{row}.bin",
            mark.frame, texture.width, texture.height));
        self.current.target_dumps.push(TargetDump { buffer, len: len as usize, path,
            saved: AtomicBool::new(false), _texture: Some(texture.clone()) });
    }

    pub(super) fn probe_post_output(&mut self) {
        let Some(mark) = self.post_probe.take() else {
            return;
        };
        match mark.sample {
            Some(DrawSample::CharacterRows { sequence, .. }) => {
                self.probe_character_rows(&mark, sequence, "after");
                return;
            }
            Some(DrawSample::ColorPatch { origin, buffer, sequence }) => {
                self.copy_texture_patch(&mark.target, 0, origin, buffer, 32 * 256);
                tracing::info!(frame = mark.frame, sequence, "metal completed color patch pair");
                return;
            }
            Some(DrawSample::ScenePatch(origin)) => {
                self.probe_scene_patch(mark.frame, mark.stage, mark.target, mark.level, origin);
                return;
            }
            None => {}
        }
        if character_geometry(mark.stage) && let Some(folder) = post_folder() {
            self.probe_depth_snapshot(self.depth.map(|view| view.key()), folder,
                &format!("post-{}-depth-after-frame{}", mark.stage, mark.frame));
        }
        self.probe_post_image(mark.frame, mark.stage, "output", mark.target, mark.level);
    }

    fn probe_post_image(
        &mut self,
        frame: u64,
        stage: &str,
        name: &str,
        texture: Arc<MetalTexture>,
        level: u32,
    ) {
        use crate::metal::texture::kind;
        if !post_image_stage_on(stage) {
            return;
        }
        if texture.samples != 1 || !matches!(texture.kind, kind::ONE | kind::TWO) {
            return;
        }
        let sun_checkerboard = matches!(stage, "sun-cascade-checkerboard" | "sun-cascade-checkerboard-pppc");
        let (element, block) = match texture.format {
            mtl::R8_UINT | mtl::R8_UNORM if stage == "gather-input" => (1, 1),
            mtl::R16_UNORM | mtl::R16_UINT if stage == "gather-input" => (2, 1),
            mtl::R8_UINT | mtl::R8_UNORM if stage.starts_with("packed-shadow-detail") => (1, 1),
            mtl::R16_UNORM if stage == "packed-shadow-detail-checkerboard-visibility" => (2, 1),
            mtl::R8_UNORM | mtl::R8_UINT if sun_checkerboard => (1, 1),
            mtl::R16_UNORM if sun_checkerboard => (2, 1),
            mtl::R8_UINT | mtl::R8_UNORM if stage == "lighting-surfaces" => (1, 1),
            mtl::RG8_UNORM | mtl::R16_UNORM if stage == "lighting-surfaces" => (2, 1),
            mtl::RGBA8_SNORM | mtl::RGBA8_UINT | mtl::RG16_UNORM | mtl::RGB10A2_UINT if stage == "lighting-surfaces" => (4, 1),
            mtl::R8_UINT | mtl::R8_UNORM if stage == "taa-guides" => (1, 1),
            mtl::R16_UINT | mtl::R16_UNORM if stage == "taa-guides" => (2, 1),
            mtl::RG16_UNORM | mtl::RG16_SNORM | mtl::RG16_UINT | mtl::RG16_SINT if stage == "taa-guides" => (4, 1),
            mtl::R16_FLOAT | mtl::BGR5A1_UNORM => (2, 1),
            mtl::R32_FLOAT
            | mtl::R32_UINT
            | mtl::RG16_FLOAT
            | mtl::RG11B10_FLOAT
            | mtl::RGB9E5_FLOAT
            | mtl::RGBA8_UNORM
            | mtl::RGBA8_UNORM_SRGB
            | mtl::BGRA8_UNORM
            | mtl::BGRA8_UNORM_SRGB
            | mtl::RGB10A2_UNORM => (4, 1),
            mtl::RG32_FLOAT | mtl::RGBA16_FLOAT | mtl::RGBA16_UNORM => (8, 1),
            mtl::RGBA32_FLOAT => (16, 1),
            format if crate::metal::format::compressed(format) => {
                let Some(element) = crate::resource::element(texture.console_format) else { return };
                element
            }
            _ => return,
        };
        let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
        let row = (u64::from(w).div_ceil(block) * element).next_multiple_of(256);
        let len = row * u64::from(h).div_ceil(block);
        static BYTES: AtomicU64 = AtomicU64::new(0);
        if len > 8 << 20
            || BYTES
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    (used.saturating_add(len) <= 160 << 20).then_some(used + len)
                })
                .is_err()
        {
            return;
        }
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else {
            return;
        };
        let Some(folder) = post_folder() else { return };
        self.current.stream.barrier();
        self.current.stream.download(
            texture.handle,
            level,
            0,
            [0; 3],
            [w, h, 1],
            buffer.handle,
            0,
            row,
            len,
        );
        self.current.stream.barrier();
        let path = folder.join(format!(
            "post-{stage}-{name}-frame{frame}-w{w}-h{h}-f{}-row{row}.bin",
            texture.format
        ));
        self.current.target_dumps.push(TargetDump {
            buffer,
            len: len as usize,
            path,
            saved: AtomicBool::new(false),
            _texture: Some(texture),
        });
    }

    /// Read material inputs before the deferred draw that samples them.
    pub(super) fn probe_material_inputs(&mut self, pipeline: &crate::pipeline::metal::MetalPipeline) {
        static HEADS: OnceLock<bool> = OnceLock::new();
        static MATERIALS: OnceLock<BTreeSet<String>> = OnceLock::new();
        static EMISSIVE_EXTENT: OnceLock<Option<[u32; 2]>> = OnceLock::new();
        let heads = *HEADS.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_HEAD_TEXTURES"));
        let materials = MATERIALS.get_or_init(|| {
            std::env::var("VICTORY_METAL_TRACE_MATERIAL_TEXTURES").unwrap_or_default()
                .split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned).collect()
        });
        if !heads && materials.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        let Some((at, _)) = settings() else { return };
        let capture = at.frame();
        let extent = EMISSIVE_EXTENT.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_ARM_EMISSIVE_EXTENT").ok()?;
            let (w, h) = value.split_once(',')?;
            Some([w.trim().parse().ok()?, h.trim().parse().ok()?])
        });
        if capture != Some(frame) && extent.is_none() {
            return;
        }
        let Some((shader, layout)) = pipeline.stages.iter().find_map(|(shader, stage)| {
            if *stage != Visibility::Pixel {
                return None;
            }
            let layout = super::material::material_layout(&shader.hash)?;
            (materials.contains(layout.kind) || materials.contains(&shader.hash)
                || (heads && matches!(layout.kind, "head" | "head-packed")))
                .then_some((shader, layout))
        }) else { return };
        let Some(material) = self.material_textures(layout) else { return };
        let Some((_, _, _, heap)) = self.heap_spans[0] else { return };
        if capture != Some(frame) {
            if let Some([width, height]) = *extent
                && layout.kind == "emissive-layer"
                && let ProbeAt::Requested { marker, twice } = at
                && let Some(word) = layout.words.iter().position(|&word| word == 6)
                && let Some(texture) = heap.tex_at(material.indices[word])
                && (texture.width, texture.height) == (width, height)
            {
                arm_emissive_probe(marker, *twice, frame);
            }
            return;
        }
        static EMISSIVE_SOURCE: OnceLock<bool> = OnceLock::new();
        if layout.kind == "emissive-layer"
            && *EMISSIVE_SOURCE.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_EMISSIVE_SOURCE"))
        {
            // Word 6 can name the rendered display. The first material word is
            // usually a baked surface and cannot show whether the display was rendered.
            let Some(word) = layout.words.iter().position(|&word| word == 6) else { return };
            let index = material.indices[word];
            let Some(texture) = heap.tex_at(index) else { return };
            if !matches!(texture.format, mtl::RGBA8_UNORM_SRGB | mtl::RGBA8_UNORM) {
                return;
            }
            static SOURCES: Mutex<(u64, BTreeSet<crate::metal::Handle>)> = Mutex::new((0, BTreeSet::new()));
            let mut sources = SOURCES.lock().unwrap_or_else(|error| error.into_inner());
            if sources.0 != frame {
                *sources = (frame, BTreeSet::new());
            }
            if sources.1.len() == 4 || !sources.1.insert(texture.handle) {
                return;
            }
            drop(sources);
            self.end_pass();
            let phone_probe = crate::shader_cache::phone_emissive_probe_for(&shader.hash);
            if phone_probe.writes_base_color()
                && let Some((_, _, _, _, format)) = self.colors.first().and_then(Option::as_ref)
                    .and_then(|target| super::attachment(target, false))
            {
                tracing::info!(frame, format, "metal handset probe base-color target format");
            }
            let view = heap.probe_entry(index).and_then(|(_, entry)| texture.probe_view_key(entry.view));
            tracing::info!(frame, index, material_offset = material.offset, handle = texture.handle,
                memory = texture.memory, resource_id = texture.resource_id, ?view,
                extent = ?shape(&texture), "metal deferred emissive source readback");
            let stage = "emissive-layer-source";
            self.probe_material_binding(frame, stage, &material, layout, heap, index);
            self.probe_post_constants(frame, &format!("{stage}-uv-{index}"), 0, (2, 0));
            if let Some(folder) = post_folder() {
                if phone_probe.records_instance()
                    && (texture.width, texture.height) == (736, 1280)
                {
                    self.probe_phone_instance_buffer(frame, index, folder);
                }
                // The display sample uses a scene blend factor and the
                // packed export uses a separate brightness scale.
                for (word, offset, bytes, name) in [
                    (328, 0, 8, "scale"),
                    (440, 0x628, 4, "blend"),
                ] {
                    if let Some((address, len)) = self.probe_graphics_buffer_range(0, word)
                        && offset + bytes <= len
                        && let Some(start) = address.checked_add(offset)
                    {
                        self.probe_buffer_snapshot(start, bytes, folder.join(format!("buffer-{stage}-{name}-{index}-frame{frame}.bin")));
                    }
                }
            }
            self.probe_post_image(frame, "emissive-layer-source", &index.to_string(), texture, 0);
            return;
        }
        static SEEN: Mutex<BTreeSet<(&'static str, crate::metal::Handle)>> = Mutex::new(BTreeSet::new());
        let kind = if matches!(layout.kind, "head" | "head-packed") { "head" } else { layout.kind };
        let (texture_count, limit): (usize, usize) = match kind {
            "eye" | "eye-decal" => (layout.words.len(), 10),
            "head" if trace_head_geometry(frame) => (layout.words.len(), 14),
            _ if materials.is_empty() => (1, 12),
            _ => (1, 5),
        };
        let textures: Vec<_> = {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let available = limit.saturating_sub(seen.iter().filter(|(name, _)| *name == kind).count())
                .min(24usize.saturating_sub(seen.len()));
            material.indices[..texture_count].iter().copied()
                .filter_map(|index| heap.tex_at(index).map(|texture| (index, texture)))
                .filter(|(_, texture)| seen.insert((kind, texture.handle)))
                .take(available)
                .collect()
        };
        if textures.is_empty() {
            return;
        }
        self.end_pass();
        let stage = format!("{kind}-material");
        static BINDINGS: Mutex<BTreeSet<(&str, u32)>> = Mutex::new(BTreeSet::new());
        let first_binding = BINDINGS.lock().unwrap_or_else(|e| e.into_inner()).insert((kind, material.indices[0]));
        if first_binding {
            self.probe_material_binding(frame, &stage, &material, layout, heap, material.indices[0]);
        }
        for (index, texture) in textures {
            tracing::info!(frame, shader = %shader.hash, kind, index, material_offset = material.offset,
                handle = texture.handle, memory = texture.memory, first_mip = texture.first_mip(),
                "metal deferred material texture readback");
            for level in 0..texture.mips.min(2) {
                let name = format!("{index}-mip{level}");
                self.probe_post_image(frame, &stage, &name, texture.clone(), level);
                if !crate::metal::format::compressed(texture.format) {
                    continue;
                }
                let Some((element, block)) = crate::resource::element(texture.console_format) else { continue };
                let [w, h] = [texture.width, texture.height].map(|n| (n >> level).max(1));
                let row = (u64::from(w).div_ceil(block) * element).next_multiple_of(256);
                if let (Some(folder), Some(bytes)) = (post_folder(), texture.probe_console_mip(level, row as usize)) {
                    let path = folder.join(format!(
                        "post-{stage}-{name}-console-frame{frame}-w{w}-h{h}-f{}-row{row}.bin",
                        texture.format,
                    ));
                    if let Err(error) = std::fs::write(path, bytes) {
                        tracing::warn!(%error, "metal material console capture failed");
                    }
                }
            }
        }
    }

    fn probe_material_binding(
        &mut self,
        frame: u64,
        stage: &str,
        material: &super::material::MaterialTextures,
        layout: super::material::MaterialLayout,
        heap: &crate::descriptor::metal::MetalHeap,
        index: u32,
    ) {
        use crate::descriptor::metal::Entry;
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_MATERIAL_BINDINGS")) {
            return;
        }
        let words = layout.words;
        let Some((offset, entry)) = heap.probe_entry(index) else { return };
        let Some(&last_word) = words.last() else { return };
        let Some(address) = material.buffer.checked_add(u64::from(material.offset)) else { return };
        let record_len = (u64::from(last_word) + 1) * 4;
        let Some(place) = self.translate_cached(address, record_len) else { return };
        if (place.left as u64) < record_len {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let entry_len = size_of::<Entry>() as u64;
        let len = record_len + entry_len;
        let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize)) else { return };
        self.current.stream.barrier();
        self.current.stream.copy((place.handle, place.offset), (buffer.handle, 0), record_len);
        self.current.stream.fix_place(0, 1, address, record_len);
        self.current.stream.copy((heap.handle(), offset), (buffer.handle, record_len), entry_len);
        self.current.stream.barrier();
        tracing::info!(frame, stage, index, address, ?words, indices = ?&material.indices[..words.len()],
            record_len, ?entry, "metal material bindings recorded for comparison");
        self.current.target_dumps.push(TargetDump {
            buffer,
            len: len as usize,
            path: folder.join(format!("bindings-{stage}-{index}-frame{frame}.bin")),
            saved: AtomicBool::new(false),
            _texture: None,
        });
    }

    /// Reads the shadow atlas and tile list before the draw that samples them. Capture only
    /// the exact tiled subsurface-lighting variants and the Series S resources.
    pub(super) fn probe_skin_lighting(&mut self, pipeline: &crate::pipeline::metal::MetalPipeline) {
        let Some((first_frame, folder)) = settings() else {
            return;
        };
        let Some(first_frame) = first_frame.frame() else {
            return;
        };
        let frame = crate::frame::current();
        if frame < first_frame || frame > first_frame.saturating_add(64) {
            return;
        }
        let Some(shader) = skin_shader(pipeline) else {
            return;
        };
        if irradiance_probe_on() {
            static LAST_IRRADIANCE_REQUEST: AtomicU64 = AtomicU64::new(0);
            if LAST_IRRADIANCE_REQUEST.fetch_max(first_frame, Ordering::AcqRel) < first_frame {
                self.probe_irradiance(frame, shader);
            }
        }
        let packed_shadow = packed_shadow_detail_on();
        let capture_key = if packed_shadow { first_frame } else { 1 };
        static CAPTURED: AtomicU64 = AtomicU64::new(0);
        if CAPTURED.fetch_max(capture_key, Ordering::AcqRel) >= capture_key {
            return;
        }
        if packed_shadow {
            self.probe_packed_shadow_detail(frame, shader);
        }
        let inputs = [
            ("atlas", SKIN_ATLAS, ATLAS_SHAPES),
            ("layers", (1, 80), TILE_LIST_SHAPES),
        ];
        for (name, binding @ (slot, offset), shapes) in inputs {
            if !reflected_srv(shader, binding) {
                tracing::info!(frame, hash = %shader.hash, name, slot, offset, "metal skin probe binding missing from reflection");
                continue;
            }
            let Some(texture) = self.probe_srv(binding) else {
                tracing::info!(frame, hash = %shader.hash, name, slot, offset, "metal skin probe has no native texture");
                continue;
            };
            let actual = shape(&texture);
            tracing::info!(frame, hash = %shader.hash, name, ?actual, kind = texture.kind,
                format = texture.format, usage = texture.usage, handle = texture.handle,
                "metal skin probe input");
            use crate::metal::texture::kind;
            let kind_ok = if actual[2] == 1 {
                texture.kind == kind::TWO
            } else {
                matches!(texture.kind, kind::TWO_ARRAY | kind::THREE)
            };
            if !shapes.contains(&actual)
                || texture.format != mtl::R32_UINT
                || texture.samples != 1
                || !kind_ok
            {
                continue;
            }
            if std::fs::create_dir_all(folder).is_err() {
                return;
            }
            self.end_pass();
            let [width, height, layers] = actual;
            let row = (u64::from(width) * 4).next_multiple_of(256);
            let image = row * u64::from(height);
            let len = image * u64::from(layers);
            let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize))
            else {
                continue;
            };
            self.current.stream.barrier();
            for layer in 0..layers {
                let (slice, z) = if texture.kind == kind::THREE {
                    (0, layer)
                } else {
                    (layer, 0)
                };
                self.current.stream.download(
                    texture.handle,
                    0,
                    slice,
                    [0, 0, z],
                    [width, height, 1],
                    buffer.handle,
                    u64::from(layer) * image,
                    row,
                    image,
                );
            }
            self.current.stream.barrier();
            let path = folder.join(format!(
                "skin-{name}-frame{frame}-w{width}-h{height}-n{layers}-row{row}.bin"
            ));
            self.current.target_dumps.push(TargetDump {
                buffer,
                len: len as usize,
                path,
                saved: AtomicBool::new(false),
                _texture: Some(texture),
            });
        }
    }

    fn probe_packed_shadow_detail(&mut self, frame: u64, shader: &crate::pipeline::Shader) {
        const DETAIL_ATLAS: (u8, u32) = (0, 1160);
        const ORIGINS: (u8, u32) = (1, 24);
        const LAYOUT: (u8, u32) = (0, 1424);
        let stage = "packed-shadow-detail";
        if !reflected_srv(shader, DETAIL_ATLAS) || !reflected_srv(shader, ORIGINS) {
            return;
        }
        let Some(folder) = post_folder() else { return };
        self.end_pass();
        self.probe_post_constants(frame, stage, 0, LAYOUT);
        if let Some(texture) = self.probe_srv(DETAIL_ATLAS) {
            tracing::info!(frame, hash = %shader.hash, extent = ?shape(&texture), format = texture.format,
                handle = texture.handle, "metal packed shadow detail atlas input");
            self.probe_post_image(frame, stage, "atlas", texture, 0);
        }
        let Some(Root::Table(table)) = self.roots[0].get(usize::from(ORIGINS.0)) else { return };
        let Some(view) = table.checked_add(u64::from(ORIGINS.1) * 4).and_then(crate::descriptor::view) else { return };
        let Some((address, size)) = crate::descriptor::host::buffer_range(&view) else { return };
        // The nine-bit light record picks up to 511 pairs of signed pixel origins.
        let len = size.min(511 * 8);
        let path = folder.join(format!("buffer-{stage}-origins-frame{frame}.bin"));
        if self.probe_buffer_snapshot(address, len, path) {
            tracing::info!(frame, address, len, "metal packed shadow origins input");
        }
    }

    /// Reads the actual native heap entry for packed indirect lighting and
    /// reports other compatible extents built over the same title memory.
    fn probe_irradiance(&mut self, frame: u64, shader: &crate::pipeline::Shader) {
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        let Some(reflected) = shader.translated() else { return };
        for u in reflected.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
            let binding = (u.slot, u.table_offset_dwords);
            let expected = matches!(binding, (0, 400) | (0, 456) | (0, 1008));
            let Some((resource, view)) = self.probe_srv_record(0, binding) else {
                if expected {
                    tracing::info!(frame, hash = %shader.hash, ?binding,
                        "metal tiled lighting found no title descriptor at an indirect light binding");
                }
                continue;
            };
            let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
                if expected {
                    tracing::info!(frame, hash = %shader.hash, ?binding,
                        "metal tiled lighting indirect light descriptor has no texture");
                }
                continue;
            };
            let format = view.map(|words| words[0]).filter(|&id| id != 0).unwrap_or(desc.format);
            if crate::resource::pc_format(format) != 67 && !expected {
                continue;
            }
            let Some(Root::Table(table)) = self.roots[0].get(usize::from(u.slot)) else { continue };
            let at = table + u64::from(u.table_offset_dwords) * 4;
            if !(start..end).contains(&at) {
                continue;
            }
            let index = ((at - start) / step) as u32;
            let held = heap.tex_at(index);
            let sampled_view = heap.probe_entry(index).and_then(|(_, entry)| {
                held.as_ref()?.probe_view_key(entry.view)
            });
            let backings = crate::metal::texture::irradiance_backings(memory as usize, &desc);
            tracing::info!(frame, hash = %shader.hash, ?binding, memory = memory as usize, w = desc.width, h = desc.height,
                title_mips = crate::resource::mip_count(&desc), title_format = format, ?sampled_view,
                bound = ?held.as_ref().map(|t| (t.handle, t.mips, t.target)), ?backings,
                "metal tiled lighting packed indirect light binding");
            let level = view.map_or(0, |words| words[4]);
            if let Some(t) = held.filter(|t| level < t.mips && t.format == mtl::R32_UINT) {
                self.end_pass();
                self.probe_post_image(frame, "irradiance", &format!("slot{}-dword{}", u.slot, u.table_offset_dwords), t, level);
            }
        }
    }

    pub(super) fn probe_pipeline(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        let Some((asked, _)) = settings() else { return };
        let Some(asked) = asked.frame() else { return };
        let frame = crate::frame::current();
        if frame < asked || frame > asked.saturating_add(1) {
            return;
        }
        if let Some((shader, _)) = p.stages.iter().find(|(_, stage)| *stage == Visibility::Pixel) {
            if frame == asked {
                self.probe_material_draw(frame, shader, p);
                if trace_hdr(frame) {
                    for target in self.colors.iter().flatten() {
                        let Some((target, texture, (w, h), _, format)) = super::attachment(target, false) else {
                            continue;
                        };
                        if is_hdr_scene_target(&texture) {
                            tracing::info!(frame, hash = %shader.hash, handle = texture.handle,
                                level = target.level, slice = target.slice, w, h, format,
                                "metal HDR scene draw writer");
                        } else if irradiance_probe_on() && packed_light_target(&texture) {
                            tracing::info!(frame, hash = %shader.hash, handle = texture.handle,
                                memory = texture.memory, level = target.level, slice = target.slice,
                                "metal packed light candidate draw writer");
                        }
                    }
                }
            }
            let counts = self.pass_probe_shaders.get_or_insert_with(Default::default);
            if let Some(count) = counts.get_mut(shader.hash.as_str()) {
                *count += 1;
            } else if counts.len() < 512 {
                counts.insert(shader.hash.clone(), 1);
            }
        }
    }

    fn probe_material_draw(
        &self,
        frame: u64,
        shader: &crate::pipeline::Shader,
        pipeline: &crate::pipeline::metal::MetalPipeline,
    ) {
        if let Some(layout) = super::material::material_layout(&shader.hash)
            && !layout.is_world()
        {
            self.probe_material_sources(frame, &shader.hash, layout, None);
        }
        let Some(target) = self.colors.first().and_then(Option::as_ref) else {
            return;
        };
        let Some((_, texture, (width, height), _, format)) = super::attachment(target, false) else {
            return;
        };
        let colors = self.colors.iter().flatten().count();
        if width < 512 || height < 256 || colors < 3
            || !matches!(format, mtl::RGBA8_UNORM | mtl::RGBA8_UNORM_SRGB)
        {
            return;
        }
        static SEEN: Mutex<BTreeSet<(u64, u64)>> = Mutex::new(BTreeSet::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 1024 || !seen.insert((texture.handle, pipeline.handle)) {
            return;
        }
        let stages = pipeline.stages.iter().map(|(program, stage)| (stage, program.hash.as_str())).collect::<Vec<_>>();
        tracing::info!(frame, target = texture.handle, colors, view_format = format,
            backing_format = texture.format, hash = %shader.hash,
            ?stages, mesh = pipeline.mesh, cull = pipeline.raster.cull, winding = pipeline.raster.winding,
            depth_state = pipeline.depth,
            deferred_material_table = reflected_srv(shader, (0, 688)), "metal material probe draw");
    }

    fn probe_material_sources(
        &self, frame: u64, hash: &str, layout: super::material::MaterialLayout, sequence: Option<u32>,
    ) {
        let Some(material) = self.material_textures(layout) else {
            if let Some(sequence) = sequence {
                tracing::info!(frame, sequence, hash = %hash, "metal color patch material record unavailable");
            }
            return;
        };
        let kind = layout.kind;
        let Some((start, end, step, heap)) = self.heap_spans[0] else { return };
        static SEEN: Mutex<BTreeSet<(&str, u64, u32)>> = Mutex::new(BTreeSet::new());
        if sequence.is_none() {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() >= 192 || !seen.insert((kind, material.buffer, material.offset)) {
                return;
            }
        }
        let sources = material.indices[..layout.words.len()].iter().map(|&index| {
            let handle = start.saturating_add(u64::from(index).saturating_mul(step));
            let declared_memory = (handle < end).then(|| {
                let (region_end, readable) = crate::host::source_region(handle as usize);
                (readable && handle as usize + 12 <= region_end).then(|| crate::descriptor::view(handle)).flatten()
            }).flatten()
                .and_then(|view| {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    let &crate::descriptor::View::Shader(resource, _) = placed.as_ref().unwrap_or(&view) else { return None };
                    crate::resource::texture_memory(resource as This).map(|(memory, _)| memory as usize)
                });
            let native = (handle < end).then(|| heap.tex_at(index)).flatten().map(|texture| {
                (texture.memory, texture.handle, texture.format, shape(&texture), texture.first_mip())
            });
            (index, declared_memory, native)
        }).collect::<Vec<_>>();
        if let Some(sequence) = sequence {
            let pending: Vec<_> = sources.iter().filter_map(|(index, declared, native)| {
                if declared.is_none() || native.is_some() {
                    return None;
                }
                let handle = start.checked_add(u64::from(*index).checked_mul(step)?)?;
                // The source query observed a readable record. Check again before
                // passing its address to the raw descriptor-key comparison.
                if handle >= end {
                    return None;
                }
                let (region_end, readable) = crate::host::source_region(handle as usize);
                (readable && handle as usize + 12 <= region_end)
                    .then(|| (*index, heap.deferred_at(*index), heap.needs_mirror(*index, handle)))
            }).collect();
            tracing::info!(frame, sequence, kind, material_offset = material.offset, hash = %hash, ?sources, ?pending,
                "metal color patch material source bindings");
        } else {
            tracing::info!(frame, kind, material_offset = material.offset, hash = %hash, ?sources,
                "metal character material source bindings");
        }
    }

    pub(super) fn probe_targets(&mut self, pass: super::PassKey) {
        self.probe_pppc_stencil_pass(pass.depth);
        if light_resolve_probe_on() || clothing_geometry_on() {
            return;
        }
        let Some((asked, folder)) = settings() else {
            return;
        };
        let Some(asked) = asked.frame() else { return };
        let frame = crate::frame::current();
        if frame < asked
            || frame > asked.saturating_add(1)
            || pass.colors.iter().flatten().count() < 3
        {
            return;
        }
        let targets: Vec<_> = pass
            .colors
            .iter()
            .enumerate()
            .filter_map(|(slot, r)| {
                let (resource, words) = (*r)?;
                let (a, t, (w, h), _, _) = super::attachment_from(resource as This, words, false)?;
                let element = match t.format {
                    10 | 12..=14 => 1,
                    20..=25 | 30..=34 => 2,
                    53..=55 | 60..=65 | 70..=74 | 80..=81 | 90..=93 => 4,
                    103..=105 | 110..=115 => 8,
                    123..=125 => 16,
                    _ => return None,
                };
                (w >= 512 && h >= 256 && t.samples == 1).then_some((slot, a, t, w, h, element))
            })
            .collect();
        if targets.is_empty() {
            return;
        }
        let depth = pass.depth;
        static PASSES: AtomicU64 = AtomicU64::new(0);
        let pass = PASSES.fetch_add(1, Ordering::Relaxed);
        if pass >= 4 {
            return;
        }
        if std::fs::create_dir_all(folder).is_err() {
            return;
        }
        let mut shaders = format!("frame={frame}\n");
        if let Some(counts) = &self.pass_probe_shaders {
            for (hash, count) in counts {
                use std::fmt::Write;
                let _ = writeln!(shaders, "{hash} {count}");
            }
        }
        let _ = std::fs::write(
            folder.join(format!("pass-{pass}-shaders.txt")),
            shaders,
        );
        let identity = targets
            .iter()
            .map(|(slot, a, t, w, h, _)| {
                format!(
                    "rt={slot} handle={} format={} level={} slice={} width={w} height={h}\n",
                    t.handle, t.format, a.level, a.slice
                )
            })
            .collect::<String>();
        let _ = std::fs::write(folder.join(format!("pass-{pass}-targets.txt")), identity);
        self.probe_material_depth(depth, pass, folder);
        static BYTES: AtomicU64 = AtomicU64::new(0);
        for (slot, a, t, w, h, element) in targets {
            let row = (u64::from(w) * element).next_multiple_of(256);
            let len = row * u64::from(h);
            if len > 8 << 20 {
                continue;
            }
            if BYTES
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    (used.saturating_add(len) <= 64 << 20).then_some(used + len)
                })
                .is_err()
            {
                continue;
            }
            let Some(buffer) = crate::metal::metal().and_then(|m| m.new_buffer(len as usize))
            else {
                continue;
            };
            self.current.stream.barrier();
            self.current.stream.download(
                t.handle,
                u32::from(a.level),
                u32::from(a.slice),
                [0; 3],
                [w, h, 1],
                buffer.handle,
                0,
                row,
                len,
            );
            self.current.stream.barrier();
            let path = folder.join(format!(
                "pass-{pass}-rt-{slot}-w{w}-h{h}-f{}-row{row}.bin",
                t.format
            ));
            self.current.target_dumps.push(TargetDump {
                buffer,
                len: len as usize,
                path,
                saved: AtomicBool::new(false),
                _texture: Some(t),
            });
        }
    }

    fn probe_material_depth(&mut self, depth: Option<(usize, [u32; 7])>, pass: u64, folder: &std::path::Path) {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_MATERIAL_DEPTH")) {
            self.probe_depth_snapshot(depth, folder, &format!("pass-{pass}-rt-depth"));
        }
    }

    fn probe_pppc_stencil_pass(&mut self, depth: Option<(usize, [u32; 7])>) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PPPC_STENCIL_WRITERS")) {
            return;
        }
        let frame = crate::frame::current();
        let Some((asked, _)) = settings() else { return };
        if asked.frame() != Some(frame) {
            return;
        }
        let Some(folder) = post_folder() else { return };
        let Some((resource, words)) = depth else { return };
        let Some((attachment, texture, (w, h), slices, _)) = super::attachment_from(resource as This, words, true) else { return };
        if texture.format != mtl::DEPTH32_FLOAT_STENCIL8 || texture.samples != 1
            || texture.kind != crate::metal::texture::kind::TWO || slices != 1
            || attachment.slice != 0 || w < 512 || h < 256
        {
            return;
        }
        let level = u32::from(attachment.level);
        let Some(view) = texture.view((mtl::X32_STENCIL8, texture.kind, level, 1, 0, 1, 0)) else { return };
        static PASSES: AtomicU64 = AtomicU64::new(0);
        let Ok(pass) = PASSES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < 32).then_some(n + 1)) else { return };
        tracing::info!(frame, pass, handle = texture.handle, w, h, level,
            shaders = ?self.pass_probe_shaders, "metal PPPC stencil render pass");
        let name = format!("pppc-stencil-pass{pass}-handle{}-frame{frame}", texture.handle);
        self.probe_depth_view(texture, view.handle, (w, h), folder, &name, true);
    }

    fn probe_depth_snapshot(&mut self, depth: Option<(usize, [u32; 7])>, folder: &std::path::Path, name: &str) {
        let Some((resource, words)) = depth else { return };
        let Some((view, texture, (w, h), slices, _)) = super::attachment_from(resource as This, words, true) else { return };
        if texture.kind != crate::metal::texture::kind::TWO || texture.samples != 1 || slices != 1 || view.level != 0 || view.slice != 0 {
            return;
        }
        self.probe_depth_view(texture, view.texture, (w, h), folder, name, false);
    }

    fn probe_depth_view(
        &mut self,
        texture: Arc<MetalTexture>,
        view: crate::metal::Handle,
        (w, h): (u32, u32),
        folder: &std::path::Path,
        name: &str,
        stencil: bool,
    ) {
        self.probe_depth_view_region(texture, view, (w, h), folder, name, stencil, None);
    }

    // The view and where it is read are the probe's separate facts.
    #[allow(clippy::too_many_arguments)]
    fn probe_depth_view_region(
        &mut self,
        texture: Arc<MetalTexture>,
        view: crate::metal::Handle,
        (w, h): (u32, u32),
        folder: &std::path::Path,
        name: &str,
        stencil: bool,
        patch_origin: Option<[u32; 2]>,
    ) {
        use crate::metal::{TextureArgs, texture::kind};
        let (format, bytes, mode) = if stencil { (mtl::R8_UINT, 1, 5) } else { (mtl::R32_UINT, 4, 3) };
        let ([x, y], [width, height]) = patch_origin.map_or(([0; 2], [w, h]), |origin| (origin, [32; 2]));
        let row = (u64::from(width) * bytes).next_multiple_of(256);
        let len = row * u64::from(height);
        if x.saturating_add(width) > w || y.saturating_add(height) > h || len > 8 << 20 {
            return;
        }
        let Some(metal) = crate::metal::metal() else { return };
        let Some(mirror) = metal.texture(TextureArgs {
            kind: kind::TWO, format, width: u64::from(w), height: u64::from(h),
            usage: 1 | 2, storage: 2, ..Default::default()
        }) else { return };
        self.current.temp_buffers.push(super::TempBuffer(mirror.handle));
        let Some(buffer) = metal.new_buffer(len as usize) else { return };
        self.current.stream.barrier();
        self.current.stream.sync_depth(mode, view, mirror.handle, w, h);
        self.current.stream.barrier();
        self.current.stream.download(mirror.handle, 0, 0, [x, y, 0], [width, height, 1], buffer.handle, 0, row, len);
        self.current.stream.barrier();
        self.current.target_dumps.push(TargetDump {
            buffer, len: len as usize,
            path: folder.join(format!("{name}-w{width}-h{height}-f{format}-row{row}.bin")),
            saved: AtomicBool::new(false), _texture: Some(texture),
        });
    }
}

fn scene_gather_tile_target(texture: &MetalTexture) -> bool {
    texture.kind == crate::metal::texture::kind::TWO && texture.samples == 1
        && (16..=256).contains(&texture.width) && (16..=256).contains(&texture.height)
}

fn gather_scene_format(format: u64) -> bool {
    matches!(format, mtl::RGBA16_FLOAT | mtl::RG11B10_FLOAT | mtl::RGB9E5_FLOAT
        | mtl::R32_UINT | mtl::RGB10A2_UNORM | mtl::RGBA8_UNORM)
}

fn scene_patch_origin(size: [u32; 2], origin: [u32; 2]) -> Option<[u32; 2]> {
    match size {
        [1066, 600] | [1280, 720] => Some(origin),
        [533, 300] | [640, 360] => Some(origin.map(|coordinate| coordinate / 2)),
        _ => None,
    }
}

fn post_image_stage_on(stage: &str) -> bool {
    // Reserve the bounded readback budget for the stages requested by the caller.
    static STAGES: OnceLock<Vec<String>> = OnceLock::new();
    let stages = STAGES.get_or_init(|| {
        std::env::var("VICTORY_METAL_PROBE_IMAGE_STAGES").unwrap_or_default()
            .split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
    });
    stages.is_empty() || stages.iter().any(|s| s == stage)
}

fn head_geometry(stage: &str) -> bool {
    stage.starts_with("head") && stage.ends_with("-geometry")
}

fn character_geometry(stage: &str) -> bool {
    head_geometry(stage) || (stage.starts_with("clothing-") && stage.ends_with("-geometry"))
}

#[derive(Debug)]
enum ClothingRasterProbe {
    Off,
    SelectedDepth,
    Depth,
    Cull,
}

fn clothing_geometry_names(hash: &str) -> Option<&'static [&'static str]> {
    let layout = super::material::material_layout(hash)?;
    Some(match layout.kind {
        "multi-uv" => &["clothing-multi-uv-geometry", "clothing-multi-uv-2-geometry"],
        "multi-uv-variant" => &["clothing-multi-uv-variant-geometry", "clothing-multi-uv-variant-2-geometry"],
        "standard" => &["clothing-standard-geometry", "clothing-standard-2-geometry"],
        "standard-variant" => &["clothing-standard-variant-geometry", "clothing-standard-variant-2-geometry"],
        "cutout" => &["clothing-cutout-geometry", "clothing-cutout-2-geometry"],
        _ => return None,
    })
}

fn packed_clothing_probe_index_bytes() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_PACKED_CLOTHING_INDEX_BYTES").ok()?.parse().ok())
}

fn character_row_input_size(bytes: u64) -> bool {
    static SIZES: OnceLock<Vec<u64>> = OnceLock::new();
    SIZES.get_or_init(|| {
        std::env::var("VICTORY_METAL_TRACE_CHARACTER_ROW_INPUTS_BYTES").unwrap_or_default()
            .split(',').filter_map(|size| size.trim().parse().ok()).collect()
    }).contains(&bytes)
}

fn clothing_geometry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_CLOTHING_GEOMETRY"))
}

fn preskin_handoff_trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics") && *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PRESKIN_HANDOFF"))
}

fn packed_shadow_detail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_PACKED_SHADOW_DETAIL"))
}

pub(super) fn trace_clothing_geometry(frame: u64) -> bool {
    clothing_geometry_on()
        && settings().is_some_and(|(asked, _)| asked.frame() == Some(frame))
}

fn trace_head_geometry(frame: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TRACE_HEAD_GEOMETRY"))
        && settings().is_some_and(|(asked, _)| asked.frame() == Some(frame))
}
