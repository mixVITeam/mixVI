//! A lane mask's ballot as data, and the bit of one lane in it
//! ([`Lower::exec_ballot`], [`Lower::exec_half_ballot`],
//! [`Lower::lane_bit_of`]). A ballot is taken in the block that writes the
//! mask, never inside a structurised branch: the Metal IR converter folds an
//! in-branch `waveActiveBallot` to `true`, which counts lanes the branch
//! never entered, even of a condition that only they fail.
//!
//! In halves ([`super::halves`]) the host wave is one half of the console
//! wave, and an operation that only reads within its own half (`dpp`,
//! `ds_swizzle_b32`, `ds_bpermute_b32`) needs just that host wave's own 32
//! bits: [`Lower::exec_half_ballot`] takes them, without an exchange across
//! the halves (hand port of 0xjohnnydev/macbox-gdk d3681595).

use super::*;

impl Lower<'_> {
    /// `inst`'s `EXEC` as both dwords of a ballot taken in the block that
    /// writes it (see [`MaskData`]), where every lane of the wave still runs.
    pub(super) fn exec_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = self.mask_dword(inst.read(Reg::S(EXEC))?).ok()?;
        let hi = match inst.read(Reg::S(EXEC + 1)) {
            Some(h) => self.mask_dword(h).ok()?,
            None => self.s.m.i32(0),
        };
        Some((lo, hi))
    }

    /// `inst`'s `EXEC` as the current 32-lane host wave's ballot taken in the
    /// block that writes it (for `self.halves`, where `dpp`, `ds_swizzle_b32`
    /// and `ds_bpermute_b32` only ever index host lanes `0..31` within the
    /// same half and need no exchange across the halves).
    pub(super) fn exec_half_ballot(&mut self, inst: &Inst) -> Option<(V, V)> {
        let lo = inst.read(Reg::S(EXEC))?;
        if let Some(&word) = self.half_ballots.get(&lo) {
            return Some((word, self.s.m.i32(0)));
        }
        let &m = self.x.st.masks.get(&lo)?;
        let word = if !self.x.st.active.contains(&lo) {
            // A mask read as data: its numbers, this lane's own half of them.
            let (x, y) = self.mask_number(lo).ok()?;
            let lane = self.console_lane();
            let half = self.s.m.i32(32);
            let upper = self.s.m.cmp(self.cur, pred::IUGE, lane, half);
            self.s.m.select(self.cur, upper, y, x)
        } else {
            let def = self.def_block.get(&lo).copied();
            let at = match def {
                None => self.s.entry,
                Some(b) if b == self.cur_ir => self.cur,
                Some(b) => self.tail[b]?,
            };
            if !self.balloting.insert(lo) {
                return None;
            }
            let bit = self.boolean(m, at);
            self.balloting.remove(&lo);
            let bit = bit.ok()?;
            let i32t = self.s.t.i32;
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let r = self
                .s
                .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
            self.s.flags |= flags::WAVE_OPS;
            let word = self.s.m.extract(at, r, 0);
            self.half_ballots.insert(lo, word);
            word
        };
        Some((word, self.s.m.i32(0)))
    }

    /// The bit of lane `lane` in the mask `lo`, `hi`.
    pub(super) fn lane_bit_of(&mut self, at: usize, lane: V, lo: V, hi: V) -> V {
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let low = self.s.m.cmp(at, pred::IULT, lane, k32);
        let word = self.s.m.select(at, low, lo, hi);
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }
}
