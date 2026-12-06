//! mac: `VICTORY_MASK_COUNT=1` (off by default), log only.
//!
//! Newer lists' method 0x470 `(u64)` is the title's per-draw sample mask:
//! 16 bits for each pixel of a 2x2 quad (pixel i = bits 16i..16i+15), full =
//! all ones; the title uses 25/50/75 % masks in complementary pairs for its
//! dithered level-of-detail crossfades (`notes/borrow-sweep.md`, "Method
//! 0x470 mask count"). The host applies it with `VICTORY_SAMPLE_MASK=1`
//! ([`quads`], `crate::mac_switches::sample_mask`); by default it is ignored.
//! With the switch on, each
//! list's current mask is tracked (full again at its creation and each
//! reset; the title's state flush sets it, and nothing says it carries over
//! from one list to the next), and each draw recorded is counted under it.
//! At each frame line (every 5 s) one line says, per presented frame: the
//! 0x470 calls and their values, the draws under each value, the draws under
//! non-full masks and the pipelines (pixel and vertex or mesh shader hashes)
//! with the most of those. Draws a list records before its first 0x470 are
//! counted as full and also on their own, in case the title's mask does carry
//! over. Nothing else changes; off, each hook is one cached load.
//!
//! Draws are what the title records: direct, indexed and mesh draws, and an
//! indirect execution of a draw or mesh signature as one.

// Draws reach it from the host build's lists only.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::object::This;

const NAME: &str = "VICTORY_MASK_COUNT";

/// The mask that keeps every sample.
pub(crate) const FULL: u64 = u64::MAX;

/// Pipelines named in a line.
const TOP: usize = 10;

/// Whether the switch is on, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on(NAME);
        if on {
            tracing::info!(
                "{NAME}=1: list method 0x470 (the sample mask) and the draws under each mask are counted \
                 and logged at each frame line; nothing else changes"
            );
        }
        on
    })
}

/// A list as the counter sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Track {
    /// The last 0x470 value since the list's start; `None` before its first.
    mask: Option<u64>,
    /// The title pipeline bound (its address).
    pipeline: usize,
}

/// The counts since the last line.
#[derive(Default, Debug)]
struct Window {
    /// Per mask value: the 0x470 calls with it and the draws recorded under
    /// it (a list's draws before its first 0x470 under [`FULL`]).
    masks: HashMap<u64, [u64; 2]>,
    /// All draws recorded.
    draws: u64,
    /// Draws before their list's first 0x470.
    unset: u64,
    /// Draws under a non-full mask.
    masked: u64,
    /// Per (pixel, vertex or mesh) shader hash, 0 for none: draws under a
    /// non-full mask.
    pipelines: HashMap<(u64, u64), u64>,
}

impl Window {
    fn call(&mut self, mask: u64) {
        self.masks.entry(mask).or_default()[0] += 1;
    }

    /// A draw under `mask`; `shaders` names its pipeline, asked only when
    /// the mask is not full.
    fn draw(&mut self, mask: Option<u64>, shaders: impl FnOnce() -> (u64, u64)) {
        self.draws += 1;
        if mask.is_none() {
            self.unset += 1;
        }
        let mask = mask.unwrap_or(FULL);
        self.masks.entry(mask).or_default()[1] += 1;
        if mask != FULL {
            self.masked += 1;
            *self.pipelines.entry(shaders()).or_default() += 1;
        }
    }

    /// The line's text, with every count per frame over `frames` frames.
    fn line(&self, frames: f64) -> String {
        let frames = frames.max(1.0);
        let per = |n: u64| n as f64 / frames;
        let calls: u64 = self.masks.values().map(|[c, _]| c).sum();
        let called = self.masks.values().filter(|[c, _]| *c > 0).count();
        // Most calls first, then most draws, then by value: a stable order.
        let mut masks: Vec<(&u64, &[u64; 2])> = self.masks.iter().collect();
        masks.sort_unstable_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let masks = masks
            .iter()
            .map(|(m, [c, d])| format!("{m:#018x} {:.1} calls {:.1} draws", per(*c), per(*d)))
            .collect::<Vec<_>>()
            .join("; ");
        let mut pipelines: Vec<(&(u64, u64), &u64)> = self.pipelines.iter().collect();
        pipelines.sort_unstable_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let hash = |h: u64| {
            if h == 0 {
                "-".to_owned()
            } else {
                format!("{h:016x}")
            }
        };
        let top = pipelines
            .iter()
            .take(TOP)
            .map(|((ps, vs), n)| format!("{}/{} {:.1}", hash(*ps), hash(*vs), per(**n)))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{NAME}: 0x470 {:.1} calls/frame, {called} values ({masks}); {:.1} of {:.1} draws/frame \
             under non-full masks, {:.1} before their list's first 0x470; {} pipelines, top PS/VS by \
             draws/frame under non-full masks: {top}",
            per(calls),
            per(self.masked),
            per(self.draws),
            per(self.unset),
            self.pipelines.len(),
        )
    }
}

#[derive(Default)]
struct Counter {
    lists: HashMap<usize, Track>,
    window: Window,
}

fn with(f: impl FnOnce(&mut Counter)) {
    static COUNTER: Mutex<Option<Counter>> = Mutex::new(None);
    let mut counter = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    f(counter.get_or_insert_with(Counter::default));
}

impl Counter {
    fn reset(&mut self, list: usize, pipeline: usize) {
        self.lists.insert(
            list,
            Track {
                mask: None,
                pipeline,
            },
        );
    }

    fn pipeline(&mut self, list: usize, pipeline: usize) {
        self.lists.entry(list).or_default().pipeline = pipeline;
    }

    fn mask(&mut self, list: usize, mask: u64) {
        self.lists.entry(list).or_default().mask = Some(mask);
        self.window.call(mask);
    }

    /// A draw into `list`; `shaders` names a pipeline (by address).
    fn draw(&mut self, list: usize, shaders: impl FnOnce(usize) -> (u64, u64)) {
        let track = self.lists.get(&list).copied().unwrap_or_default();
        self.window.draw(track.mask, || shaders(track.pipeline));
    }
}

/// A list created or reset with `pipeline`: its mask is full again.
pub(crate) fn reset(list: This, pipeline: This) {
    with(|c| c.reset(list as usize, pipeline as usize));
}

/// `SetPipelineState`.
pub(crate) fn pipeline(list: This, pipeline: This) {
    with(|c| c.pipeline(list as usize, pipeline as usize));
}

/// Method 0x470.
pub(crate) fn mask(list: This, mask: u64) {
    with(|c| c.mask(list as usize, mask));
}

/// A draw recorded into `list`.
pub(crate) fn draw(list: This) {
    with(|c| c.draw(list as usize, shaders));
}

/// The four bits of the quad a console mask leaves on, one a pixel
/// (`VICTORY_SAMPLE_MASK=1`): pixel 0 is the first 16-bit group and the
/// groups run row-major, so bit 0 is the top left pixel. A pixel is on when
/// any sample of its group is: the host's target has one sample a pixel,
/// which stands for the pixel whole, so a pixel the console covers some
/// samples of is drawn here rather than dropped -- the console's dither is
/// the one thing a one-sample target cannot show, and it is no reason to
/// lose the surface. A group with no sample at all is a pixel the console
/// writes nothing for. `None` keeps every pixel (`0xf`), where a translated
/// program discards nothing.
///
/// The title's dithered transparency sets 25, 50 and 75 % masks in
/// complementary pairs. Asked about sample 0 alone, a mask that covers a
/// pixel at samples 1 to 3 while leaving sample 0 clear dropped every pixel
/// of the layer it stipples -- the cell window's frosted glass and the phone
/// screen of PR #67 went that way -- so a group is asked about as a whole,
/// and both halves of a crossfade's pair then draw, as they do with the
/// pattern off.
pub(crate) fn quads(mask: u64) -> Option<u8> {
    let pixels = (0..4).fold(0u8, |bits, pixel| {
        let group = (mask >> (16 * pixel)) & 0xffff;
        bits | (((group != 0) as u8) << pixel)
    });
    (pixels != 0xf).then_some(pixels)
}

/// A pipeline's (pixel, vertex or mesh) shader hashes, 0 for none.
fn shaders(pipeline: usize) -> (u64, u64) {
    let hash = |stages: &[&str]| {
        stages
            .iter()
            .find_map(|stage| crate::pipeline::stage_hash(pipeline as This, stage))
            .unwrap_or(0)
    };
    (hash(&["pixel"]), hash(&["vertex", "mesh"]))
}

/// At the frame line: logs the window's line over `frames` presented frames
/// and starts the next; nothing while the switch is off.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let mut window = Window::default();
    with(|c| std::mem::swap(&mut c.window, &mut window));
    tracing::info!("{}", window.line(frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: u64 = 0xffff_0000_0000_ffff;
    const QUARTER: u64 = 0xffff;

    /// Any sample of a pixel's 16-bit group keeps that pixel, row-major in
    /// the quad; only a group with no sample at all drops it, and a full mask
    /// is nothing to discard.
    #[test]
    fn a_console_mask_keeps_a_pixel_it_covers_a_sample_of() {
        // A 50 % checkerboard's two halves: the left column, then the right.
        assert_eq!(quads(0x0000_ffff_0000_ffff), Some(0b0101));
        assert_eq!(quads(0xffff_0000_ffff_0000), Some(0b1010));
        // 25 and 75 %: the top left pixel, then the other three.
        assert_eq!(quads(0x0000_0000_0000_ffff), Some(0b0001));
        assert_eq!(quads(0xffff_ffff_ffff_0000), Some(0b1110));
        // Sample 0 of the last pixel alone, and a sample of it that is not 0:
        // both cover the pixel of a one-sample host target.
        assert_eq!(quads(1 << 48), Some(0b1000));
        assert_eq!(quads(1 << 49), Some(0b1000));
        // Sample 3 of the top row's two pixels.
        assert_eq!(quads(0x0000_0000_0008_0008), Some(0b0011));
        // A 4x target's complementary pair that never sets sample 0 (samples
        // 1 and 2, then 3): every pixel is covered, so neither half drops the
        // layer it draws.
        assert_eq!(quads(0x0006_0006_0006_0006), None);
        assert_eq!(quads(0x0008_0008_0008_0008), None);
        assert_eq!(quads(0), Some(0));
        assert_eq!(quads(u64::MAX), None);
    }

    /// One group at a time: sample 0 keeps the pixel like any other sample,
    /// and only a group of no samples at all drops it.
    #[test]
    fn a_group_keeps_its_pixel_when_any_of_its_samples_is_set() {
        assert_eq!(quads(0x1), Some(0b0001), "sample 0");
        assert_eq!(quads(0x6), Some(0b0001), "samples 1 and 2, sample 0 clear");
        assert_eq!(quads(0x8), Some(0b0001), "sample 3, sample 0 clear");
        assert_eq!(quads(0xf), Some(0b0001), "every sample");
        assert_eq!(quads(0), Some(0), "no sample writes nothing");
        // Mixed: the top row covers a sample, the bottom left does not.
        assert_eq!(quads(0x000f_0000_0006_0001), Some(0b1011));
        // And one zero group between covered ones.
        assert_eq!(quads(0x000f_0000_0000_000f), Some(0b1001));
    }

    #[test]
    fn draws_count_under_the_mask_set() {
        let mut w = Window::default();
        let mut asked = 0;
        w.draw(None, || {
            asked += 1;
            (1, 2)
        });
        w.call(HALF);
        w.draw(Some(HALF), || (0xa, 0xb));
        w.draw(Some(HALF), || (0xa, 0xb));
        w.draw(Some(QUARTER), || (0xc, 0));
        w.call(FULL);
        w.draw(Some(FULL), || {
            asked += 1;
            (1, 2)
        });
        assert_eq!(asked, 0, "full masks never name the pipeline");
        assert_eq!(w.draws, 5);
        assert_eq!(w.unset, 1);
        assert_eq!(w.masked, 3);
        assert_eq!(w.masks[&FULL], [1, 2]);
        assert_eq!(w.masks[&HALF], [1, 2]);
        assert_eq!(w.masks[&QUARTER], [0, 1]);
        assert_eq!(w.pipelines[&(0xa, 0xb)], 2);
        assert_eq!(w.pipelines[&(0xc, 0)], 1);
    }

    #[test]
    fn the_line_is_per_frame_and_ordered() {
        let mut w = Window::default();
        for _ in 0..4 {
            w.call(FULL);
        }
        w.call(HALF);
        w.call(HALF);
        for _ in 0..6 {
            w.draw(Some(HALF), || (0xedc1cad8ffb79bc9, 0x58d926085fca4999));
        }
        w.draw(Some(HALF), || (0x12, 0));
        w.draw(Some(FULL), || unreachable!());
        assert_eq!(
            w.line(2.0),
            "VICTORY_MASK_COUNT: 0x470 3.0 calls/frame, 2 values (0xffffffffffffffff 2.0 calls 0.5 draws; \
             0xffff00000000ffff 1.0 calls 3.5 draws); 3.5 of 4.0 draws/frame under non-full masks, 0.0 \
             before their list's first 0x470; 2 pipelines, top PS/VS by draws/frame under non-full masks: \
             edc1cad8ffb79bc9/58d926085fca4999 3.0, 0000000000000012/- 0.5"
        );
    }

    #[test]
    fn at_most_ten_pipelines_and_ties_by_hash() {
        let mut w = Window::default();
        for ps in 1..=12u64 {
            w.draw(Some(HALF), || (ps, 0));
        }
        w.draw(Some(HALF), || (7, 0));
        let line = w.line(1.0);
        let top = line.split("masks: ").nth(1).unwrap();
        let named: Vec<&str> = top.split(", ").collect();
        assert_eq!(named.len(), TOP);
        assert_eq!(named[0], "0000000000000007/- 2.0");
        assert_eq!(named[1], "0000000000000001/- 1.0");
        assert!(line.contains("12 pipelines"));
    }

    #[test]
    fn an_empty_window_still_says_so() {
        assert_eq!(
            Window::default().line(0.0),
            "VICTORY_MASK_COUNT: 0x470 0.0 calls/frame, 0 values (); 0.0 of 0.0 draws/frame under \
             non-full masks, 0.0 before their list's first 0x470; 0 pipelines, top PS/VS by draws/frame \
             under non-full masks: "
        );
    }

    #[test]
    fn masks_are_per_list_and_full_again_after_a_reset() {
        let mut c = Counter::default();
        let (a, b) = (0x1000, 0x2000);
        let named = |p: usize| (p as u64, 0u64);
        c.reset(a, 5);
        c.reset(b, 6);
        c.mask(a, HALF);
        c.draw(a, named);
        c.draw(b, named);
        c.pipeline(a, 7);
        c.draw(a, named);
        assert_eq!(c.window.masked, 2, "only list a's draws are masked");
        assert_eq!(c.window.unset, 1, "list b has no 0x470 yet");
        assert_eq!(c.window.pipelines[&(5, 0)], 1);
        assert_eq!(c.window.pipelines[&(7, 0)], 1);
        c.reset(a, 8);
        c.draw(a, named);
        assert_eq!(c.window.masked, 2, "a reset list is full again");
        assert_eq!(c.window.unset, 2);
        // A list never seen (made before the counter): full, its pipeline unknown.
        c.mask(0x3000, QUARTER);
        c.draw(0x3000, named);
        assert_eq!(c.window.pipelines[&(0, 0)], 1);
    }
}
