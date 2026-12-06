//! The console's quad sample mask (`OMSetSampleMaskX`, list method 0x470):
//! a pixel program drops the pixels of a 2×2 quad whose bit of the draw's
//! mask is clear (`emit::Options::quad_sample_mask`, `VICTORY_SAMPLE_MASK=1`).
//!
//! The console's mask is four 16-bit groups, one a pixel of the quad, and
//! the title sets it through `OMSetSampleMaskX` for dithered, stippled
//! transparency: a 25, 50 or 75 % mask of complementary pairs. The host's
//! target has one sample a pixel, so a pixel the console covers any sample
//! of is a pixel the host draws whole, and only a pixel the console drops
//! every sample of is dropped: the bit the host makes of its group
//! (`victory_gpu`'s `mask_count::quads`, which sets it for a group with any
//! sample), and a `discard`. Reading the group's sample 0 alone took whole
//! translucent layers away: a mask that covers a pixel at samples 1 to 3 and
//! leaves sample 0 clear dropped every pixel of the layer it stipples, where
//! with the pattern off that layer draws. Asked about the group as a whole,
//! both halves of a crossfade's pair draw, as they do with the pattern off,
//! which is the safe way round: the console's dither is what a one-sample
//! target cannot show, not a reason to lose a surface.
//!
//! The draw's quad mask arrives in user data
//! ([`super::super::USER_QUAD_SAMPLE_MASK`]); the quad position is
//! `SV_Position`'s low bits. From BareMetalVI 41f52b2d (PR #688), where the
//! pattern feeds the temporal upscaler.

use super::*;

/// Discards written for a draw's quad sample mask, for the tests (only a
/// translation with the setting adds one).
#[cfg(test)]
static QUAD_DISCARDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`QUAD_DISCARDS`].
#[cfg(test)]
pub(crate) fn quad_discards() -> usize {
    QUAD_DISCARDS.load(std::sync::atomic::Ordering::Relaxed)
}

impl Lower<'_> {
    /// A pixel's bit of the quad is set when the draw's mask covers any
    /// sample of it, row-major: its bit clear, the program discards. Pixel
    /// programs only, and only with [`Options::quad_sample_mask`]
    /// (`super::super::Options`).
    pub(super) fn apply_quad_sample_mask(&mut self) -> Result<(), Stop> {
        if !self.x.mac.quad_sample_mask || !self.s.pixel {
            return Ok(());
        }
        self.quad_sample_mask().map_err(|what| unsupported(0, what))
    }

    /// [`Lower::apply_quad_sample_mask`]'s translation.
    fn quad_sample_mask(&mut self) -> Result<(), Why> {
        // A row of its own, past the inputs the program reads.
        let row = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .max()
            .map_or(0, |r| r + 1);
        let position = self.s.inputs.iter().position(|e| e.kind == 3);
        let id = if let Some(id) = position {
            // The position's x and y, which a row of one or two components
            // need not hold next to each other (`usage` is relative to
            // `col`).
            let e = &mut self.s.inputs[id];
            if e.col != 0 || e.cols < 2 || e.row.is_none() {
                e.row = Some(row);
                e.cols = (e.col + e.cols).max(2);
                e.usage <<= e.col;
                e.col = 0;
            }
            id
        } else {
            self.s.inputs.push(SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
            self.s.inputs.len() - 1
        };
        let (Val::I32(x), Val::I32(y)) = (self.load_input(id, 0), self.load_input(id, 1)) else {
            return Err("SV_Position for the quad sample mask");
        };
        let (entry, i32t, f32t) = (self.s.entry, self.s.t.i32, self.s.t.f32);
        // Coordinates truncate to the pixel they fall in; no two pixels of a
        // quad share the low bits of x and y.
        let x = self.s.m.cast(entry, Cast::Bitcast, x, f32t);
        let y = self.s.m.cast(entry, Cast::Bitcast, y, f32t);
        let x = self.s.m.cast(entry, Cast::FpToUi, x, i32t);
        let y = self.s.m.cast(entry, Cast::FpToUi, y, i32t);
        let one = self.s.m.i32(1);
        let x = self.s.m.bin(entry, Bin::And, x, one);
        let y = self.s.m.bin(entry, Bin::And, y, one);
        let y = self.s.m.bin(entry, Bin::Shl, y, one);
        let lane = self.s.m.bin(entry, Bin::Or, x, y);
        // Past every dword the console's program has, the dispatch's three
        // thread counts and the frame time.
        let free = self
            .x
            .native
            .layout
            .iter()
            .map(|rp| u32::from(rp.user_data) + rp.sgprs)
            .max()
            .unwrap_or(0);
        let mask = self.user_at(UserData {
            index: free + 4,
            slot: 0,
            root: RootType::Other(super::super::USER_QUAD_SAMPLE_MASK),
            dword: 0,
        });
        let bit = self.s.m.bin(entry, Bin::LShr, mask, lane);
        let bit = self.s.m.bin(entry, Bin::And, bit, one);
        let zero = self.s.m.i32(0);
        let kill = self.s.m.cmp(entry, pred::EQ, bit, zero);
        self.s
            .op(entry, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        // A shader that discards cannot claim the early depth-stencil flag
        // (`Lower::run`).
        self.has_discard = true;
        #[cfg(test)]
        QUAD_DISCARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}
