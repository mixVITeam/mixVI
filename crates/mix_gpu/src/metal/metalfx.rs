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

/// Notes a frame's upscaling, replacing one still waiting. That is not a fault:
/// the presents run on their own thread and the title records a frame ahead, so
/// a request can arrive before the one before it was shown, and the stamp below
/// is what keeps each one with its own frame. Said once, because it happens
/// whenever the two run out of step and the line is not worth a frame.
pub(crate) fn note(upscale: Upscale) {
    let replaced = lock().replace(upscale);
    if replaced.is_some() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "MetalFX temporal: the title is recording ahead of the presents; an upscaling \
                 that was never shown was replaced"
            );
        });
    }
}

/// Takes the upscaling that belongs to the present of `frame`, and only that
/// one: `None` when the title dispatched none for it. A request for an older
/// frame is dropped — one frame late would read textures the frame being shown
/// has already begun to overwrite, which is tearing that follows the motion —
/// and one for a newer frame is left waiting for its own present.
pub(crate) fn take(frame: u64) -> Option<Upscale> {
    let mut pending = lock();
    match pending.as_ref() {
        Some(upscale) if upscale.frame == frame => pending.take(),
        Some(upscale) if upscale.frame < frame => {
            let stale = pending.take();
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    upscaling = stale.as_ref().map_or(0, |u| u.frame),
                    present = frame,
                    "MetalFX temporal: an upscaling the presents passed by was dropped rather \
                     than shown a frame late"
                );
            });
            None
        }
        _ => None,
    }
}
