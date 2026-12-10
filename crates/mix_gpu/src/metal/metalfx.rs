//! mac: one frame's MetalFX temporal upscaling (`MIX_METALFX=temporal`).
//!
//! The title computes everything a temporal scaler needs and hands it to
//! whoever serves its FidelityFX upscale call — colour at its own render size,
//! depth, motion vectors, exposure, a reactive mask, jitter, motion-vector
//! scale, pre-exposure, reset (`mix_hle`'s `fidelityfx` module). This is where
//! that becomes a request for the bridge's scaler: the title's textures are
//! resolved here, on the thread that dispatched, and held until the frame's
//! present runs the pass.
//!
//! At the present on purpose: the dispatch happens while the title is still
//! recording, so its inputs are not written yet, and the present is the first
//! point where the frame's submits are all behind the pass that reads them.
//! The cost is that the textures have to survive from the dispatch to the
//! present, which they do (the title keeps them for the frame it is drawing);
//! a pass after the dispatch that rewrote one of them would be read instead,
//! and that is what the shots in the night run are for.
//!
//! A request is stamped with the present it belongs to (`crate::queue`'s frame
//! counter, + 1: the frame being recorded) and dropped if a different present
//! asks for it. One frame old would read targets the next frame has already
//! begun to overwrite, which is tearing rather than a stale picture.

use std::sync::{Arc, Mutex};

use super::texture::MetalTexture;

/// One frame's upscaling: the title's textures, and what the scaler is told.
pub(crate) struct Upscale {
    /// The present this belongs to (`crate::queue`'s frame counter).
    pub(crate) frame: u64,
    pub(crate) color: Arc<MetalTexture>,
    pub(crate) depth: Arc<MetalTexture>,
    pub(crate) motion: Arc<MetalTexture>,
    pub(crate) exposure: Option<Arc<MetalTexture>>,
    pub(crate) reactive: Option<Arc<MetalTexture>>,
    pub(crate) render: [u32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) motion_scale: [f32; 2],
    pub(crate) pre_exposure: f32,
    pub(crate) reset: bool,
    pub(crate) depth_reversed: bool,
}

/// The frame waiting to be presented, at most one: a dispatch that comes before
/// the present of the frame it belongs to replaces nothing, and a second
/// dispatch for the same frame (a second upscale) replaces the first, which
/// keeps the last word, as the title's own upscale would.
static PENDING: Mutex<Option<Upscale>> = Mutex::new(None);

fn lock() -> std::sync::MutexGuard<'static, Option<Upscale>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Notes frame `upscale.frame`'s upscaling; the first one of a frame that is
/// still waiting is dropped with a line, since two upscales in one frame is not
/// something the title does and one of them would be lost silently.
pub(crate) fn note(upscale: Upscale) {
    let Some(previous) = lock().replace(upscale) else {
        return;
    };
    tracing::warn!(
        frame = previous.frame,
        "MetalFX temporal: a second upscaling for one frame replaced the first"
    );
}

/// Takes the upscaling that belongs to the present of `frame`; `None` when the
/// title dispatched none for it. A request for another frame is dropped, said
/// once: it would read textures the frame being shown is already writing.
pub(crate) fn take(frame: u64) -> Option<Upscale> {
    let upscale = lock().take()?;
    if upscale.frame == frame {
        return Some(upscale);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            upscaling = upscale.frame,
            present = frame,
            "MetalFX temporal: an upscaling made for another frame was dropped rather than \
             shown a frame late"
        );
    });
    None
}
