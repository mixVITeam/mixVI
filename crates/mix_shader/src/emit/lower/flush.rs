//! The console's float flush, and the minimum, maximum and median built on
//! it: with IEEE mode off a 32-bit denormal reads as a zero of its sign, and
//! RDNA2's `v_max_f32` orders -0 below +0 where DXIL's `FMax` takes either.
//! In a file of its own so that `lower.rs` stays under the asset policy's
//! file size limit.
//!
//! Also the NaN-safe forms (`MIX_NAN_SAFE_MINMAX`): DXIL's `FMin`, `FMax`
//! and `fSaturate` answer the operand that is no NaN, and 0 for a NaN, as
//! D3D12 does. The host's fast versions need not, so [`Lower::nan_or_number`]
//! and [`Lower::saturate`] say it in code where the switch asks.

use super::Lower;
use crate::emit::bitcode::{Bin, V, pred};
use crate::structure::Map;

impl Lower<'_> {
    /// A 32-bit denormal as the console's float mode reads it: a zero of its
    /// sign, decided on the bits (the host's own denormal mode varies).
    ///
    /// Four instructions: the exponent field, whether it is clear, the sign
    /// bit, and the choice between the two. The flush is a pure function of
    /// the value's bits, so a block that made it for one instruction has the
    /// answer for every later one, and a value the lowering knows to be no
    /// denormal needs none at all ([`Lower::ftz_known`]).
    pub(super) fn ftz(&mut self, f: V) -> V {
        if let Some(r) = self.ftz_known(f) {
            return r;
        }
        if let Some(&r) = self.flushes.get(&(self.cur, f)) {
            return r;
        }
        let c = self.cur;
        let x = self.as_int(f);
        // A host that reads denormals as zeros answers with one compare
        // ([`Self::daz`], Apple GPUs): the exponent test is for the hosts that
        // do not.
        let den = if self.daz(&[f]) {
            let zero = self.s.m.f32(0);
            self.s.m.cmp(c, pred::OEQ, f, zero)
        } else {
            let (exp, zero) = (self.s.m.i32(0x7F80_0000), self.s.m.i32(0));
            let e = self.s.m.bin(c, Bin::And, x, exp);
            self.s.m.cmp(c, pred::EQ, e, zero)
        };
        let sign = self.s.m.i32(0x8000_0000);
        let s = self.s.m.bin(c, Bin::And, x, sign);
        let r = self.s.m.select(c, den, s, x);
        let r = self.as_float(r);
        self.note_flushed(r);
        self.flushes.insert((c, f), r);
        r
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but of the operands with denormals read as zeros and with
    /// -0 ordered below +0 (RDNA2 ISA, `v_max_f32`), where the compare and
    /// select DXIL specifies gives either zero.
    pub(super) fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let r = match self.max_min_known(max, a, b) {
            Some(r) => r,
            // Equal operands are the host's equal ones, denormals among them
            // ([`Self::daz`]).
            None if self.daz(&[a, b]) => {
                let r = self.max_min_flushed(max, a, b);
                self.ftz(r)
            }
            None => {
                let (a, b) = (self.ftz(a), self.ftz(b));
                self.max_min_flushed(max, a, b)
            }
        };
        self.note_flushed(r);
        r
    }

    /// [`Self::max_min`] of operands without denormals.
    fn max_min_flushed(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let r = if self.x.mac.nan_safe_minmax {
            self.nan_or_number(a, b, r)
        } else {
            r
        };
        // An operand that holds no zero and no denormal cannot be one of the
        // two zeros the fix-up decides, so the host's answer stands.
        if self.known_no_zero(a) || self.known_no_zero(b) {
            return r;
        }
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither
        // (min). Both are zeros when the two operands' bits hold nothing but
        // sign bits, which one shift of their or finds: every other bit is
        // off exactly when the sign bit drops off the end.
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let one = self.s.m.i32(1);
        let rest = self.s.m.bin(c, Bin::Shl, either, one);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, rest, zero);
        // The zeros' answer, and for a minimum the tested value itself.
        let sign = if max {
            self.s.m.bin(c, Bin::And, ia, ib)
        } else {
            either
        };
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    /// `r`, the host's maximum or minimum of `a` and `b`, with the operand
    /// that is no NaN answered wherever one of them is, as DXIL's `FMin` and
    /// `FMax` and D3D12 do. The converter lowers both to its fast ones
    /// (`air.fast_fmin`, `air.fast_fmax`; `tools/macos/metal-bridge.sh`),
    /// which need not, and this switch's whole point is to see which answer a
    /// picture took.
    fn nan_or_number(&mut self, a: V, b: V, r: V) -> V {
        let c = self.cur;
        let nan_a = self.s.m.cmp(c, pred::UNO, a, a);
        let nan_b = self.s.m.cmp(c, pred::UNO, b, b);
        let r = self.s.m.select(c, nan_b, a, r);
        self.s.m.select(c, nan_a, b, r)
    }

    /// The output modifier `clamp`, DXIL's `fSaturate`: the value in [0, 1],
    /// and 0 for a NaN, as D3D12's Saturate defines it. With
    /// `MIX_NAN_SAFE_MINMAX` the NaN is answered here, where the converter's
    /// `air.fast_saturate` need not.
    pub(super) fn saturate(&mut self, f: V) -> V {
        let r = self.unary(7, f);
        if !self.x.mac.nan_safe_minmax {
            return r;
        }
        let c = self.cur;
        let nan = self.s.m.cmp(c, pred::UNO, f, f);
        let zero = self.s.m.f32(0);
        self.s.m.select(c, nan, zero, r)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let (a, b, third) = (self.ftz(a), self.ftz(b), self.ftz(third));
        let lo = self.max_min_flushed(false, a, b);
        let hi = self.max_min_flushed(true, a, b);
        let t = self.max_min_flushed(false, hi, third);
        let median = self.max_min_flushed(true, lo, t);
        let least = self.max_min_flushed(false, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        let r = self.s.m.select(c, nan, least, median);
        self.note_flushed(r);
        r
    }
}

/// Per DXIL block, the value [`Lower::ftz`] made for each value it flushed:
/// one flush answers for every later use of it in the block.
pub(super) type Flushes = Map<(usize, V), V>;
