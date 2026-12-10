//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself. Or, for MetalFX's temporal scaler, the title's own
//! textures, run at the frame's present (`metalfx_temporal`).

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// A title texture's host copy, moved to the host resource `state` in the
/// title list `list`, and the state it is in: `state` without the bits the
/// host copy cannot take (see `host::legal_state`). What the list records
/// next finds it there and must leave it there. The list holds the texture
/// until it is reset. `None` for a buffer, or without a host list.
pub fn host_texture(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(
    list: *const Object,
    f: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
) -> Option<R> {
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}

/// A title's FidelityFX upscaling, as MetalFX's temporal scaler needs it: the
/// title's textures at its own render size, and the values the scaler is told.
/// The output is the bridge's own texture: the title's is never written on this
/// route and nothing reads it.
pub struct TemporalUpscale {
    pub color: *const Object,
    pub depth: *const Object,
    pub motion: *const Object,
    pub exposure: Option<*const Object>,
    pub reactive: Option<*const Object>,
    /// The render size of the colour texture, in pixels.
    pub render: [u32; 2],
    /// The subpixel offset the colour was rendered with, in pixels of it.
    pub jitter: [f32; 2],
    /// MetalFX's scale: pixels of the colour texture per unit of motion vector.
    pub motion_scale: [f32; 2],
    pub pre_exposure: f32,
    /// The title's own reset: its first frame, and every camera cut.
    pub reset: bool,
    /// Whether zero is the farthest depth.
    pub depth_reversed: bool,
}

/// Hands one frame's upscaling to the bridge's MetalFX temporal scaler, which
/// runs it at that frame's present — after everything the frame submitted, so
/// the colour, depth and motion vectors it reads are final — into its own
/// output texture, which the present then shows. `Err` says what the request
/// cannot have: no Metal backend, or a resource that is not a texture.
pub fn metalfx_temporal(upscale: &TemporalUpscale) -> Result<(), String> {
    if !crate::metal::on() {
        return Err("the Metal backend is not on".into());
    }
    let texture = |resource: *const Object, role: &str| {
        crate::metal::texture::texture(resource)
            .ok_or_else(|| format!("its {role} resource is not a texture"))
    };
    let optional = |resource: Option<*const Object>, role: &str| match resource {
        Some(resource) => texture(resource, role).map(Some),
        None => Ok(None),
    };
    let request = crate::metal::metalfx::Upscale {
        frame: crate::queue::presented() + 1,
        color: texture(upscale.color, "colour")?,
        depth: texture(upscale.depth, "depth")?,
        motion: texture(upscale.motion, "motion vectors")?,
        exposure: optional(upscale.exposure, "exposure")?,
        reactive: optional(upscale.reactive, "reactive mask")?,
        render: upscale.render,
        jitter: upscale.jitter,
        motion_scale: upscale.motion_scale,
        pre_exposure: upscale.pre_exposure,
        reset: upscale.reset,
        depth_reversed: upscale.depth_reversed,
    };
    crate::metal::metalfx::note(request);
    Ok(())
}
