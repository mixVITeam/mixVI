//! What a known operand leaves out of the float lowering. After
//! notmytempo's `FAST_MATH` (ryriiiigh,
//! `fork/mix_shader-speed.patch`: `max_min` and `legacy_mul`), adapted
//! to this line's float mode.
//!
//! The console runs with IEEE mode off and reads 32-bit denormals as zeros.
//! The host does neither, so [`Lower::max_min`] flushes both operands and
//! orders -0 below +0 (a compare and a select on the bits), and
//! [`Lower::legacy_mul`] tests both operands' exponent bits for a zero
//! (`0 × anything = +0`). Where an operand is known, part of that cannot
//! change the result, and is left out:
//!
//! * the same value twice ([`Lower::same_sources`]: both sources the same
//!   operand with the same modifiers, the title's `v_max_f32 x, x clamp`
//!   saturate): a minimum or maximum then sees two zeros of one sign, so
//!   the fix-up for zeros of opposite signs gives what the host's
//!   operation gives; a legacy square is the plain square, which is +0
//!   wherever the operand's exponent bits are 0 (the square of a zero, or
//!   of a denormal, at most 2^-252, rounds to +0 in any denormal mode);
//! * a minimum or maximum with a constant whose exponent bits are not all 0
//!   (a normal number, an infinity, a NaN): no zero after the flush, so the
//!   fix-up never applies. Where that constant beats every denormal (a
//!   maximum with a positive one, a minimum with a negative one), the other
//!   operand's flush is left out too: a denormal and the zero it flushes to
//!   both give the constant, and so does a NaN;
//! * a legacy multiply with a constant whose exponent bits are 0: +0;
//! * a legacy multiply of a positive normal constant and a value converted
//!   from an integer ([`Known::from_int`]: +0, or finite and at least 1 in
//!   size, never -0): the plain product is +0 exactly where the integer is
//!   0, and the legacy test says the same;
//! * a legacy multiply with a constant whose exponent bits are not all 0 —
//!   a normal, an infinity or a NaN: that operand is no zero and no
//!   denormal, so the rule cannot fire on it, and its own exponent test and
//!   the `or` that would have combined the two are left out
//!   ([`Lower::known_no_zero`]). With two such constants no test is left and
//!   the product is the answer: `0 × inf` is +0 and `0 × NaN` is +0 in D3D9,
//!   and a zero constant of either sign took the +0 branch above.
//!
//! Constants are known as the lowering makes float operands of literals and
//! inline constants: an integer constant cast to a float
//! ([`Lower::as_float`]). Nothing else is assumed of the host: its
//! minimum, maximum and product are used as before, on the same operands
//! wherever the result could differ.
//!
//! notmytempo's form compares with a float compare and so treats a
//! denormal constant as no zero; here a constant's exponent bits decide, as
//! the lowering's own tests do.
//!
//! Each rule is exact — the same bits as the console's instruction on every
//! input, in either denormal mode and whichever of two equal operands the
//! host's minimum or maximum returns (`emit/fast_math_tests.rs` checks each
//! of them against the hardware's over every constant it fires on) — so
//! there is no switch, as there is none for the facts below.
//!
//! # Values known flushed
//!
//! The flush ([`Lower::ftz`]: four instructions on the bits) is the
//! identity on a value that is no denormal, and some values the lowering
//! makes cannot be one ([`Known::flushed`], [`Known::from_int`],
//! [`Known::consts`]):
//!
//! * what the flush itself gives;
//! * a minimum or maximum ([`Lower::max_min`], with or without the
//!   shortcuts above) and a median ([`Lower::med3`]): the host's operation
//!   gives one of its operands, which are flushed, or a NaN, or the
//!   fix-up's zero; where a shortcut keeps an operand unflushed, the
//!   constant beats it and a denormal gives the constant;
//! * a result after the output modifier, which flushes ([`Lower::write_f`]),
//!   and a clamp to [0, 1] of a flushed value (it gives the value, 0 or 1);
//! * a value converted from an integer: +0, or finite and at least 1 in
//!   size;
//! * a constant: its flush is the constant itself, or the zero of its sign
//!   where its exponent bits are all 0.
//!
//! So `v_max3_f32` flushes its first result no more, nor does a minimum of
//! a maximum (`min(max(x, 0), 1)` written as two instructions) or a
//! median of a clamp, and a constant is never flushed.

use super::*;

/// 32-bit float exponent bits.
const EXP: u32 = 0x7F80_0000;

/// What the lowering knows of float values it made.
#[derive(Default)]
pub(super) struct Known {
    /// Float casts of integer constants, by their bits.
    pub consts: Map<V, u32>,
    /// Values converted from integers (`v_cvt_f32_*`): +0, or finite and at
    /// least 1 in size.
    pub from_int: Set<V>,
    /// Values that are no denormal (the module notes, "Values known
    /// flushed").
    pub flushed: Set<V>,
    /// Values known to hold no zero and no denormal: their exponent bits are
    /// not all zeros (the module notes, the same section). The legacy
    /// multiply's rule cannot fire on one, and neither can a minimum's or a
    /// maximum's `-0`/`+0` fix-up.
    pub no_zero: Set<V>,
}

impl Lower<'_> {
    /// Notes that `f`, a float cast of `x`, is a constant where `x` is one.
    pub(super) fn note_float_const(&mut self, x: V, f: V) {
        if let Some(k) = self.s.m.int_value(x) {
            let k = k as u32;
            self.known.consts.insert(f, k);
            if k & EXP != 0 {
                self.known.no_zero.insert(f);
            }
        }
    }

    /// Notes that `f` is a value converted from an integer (`v_cvt_f32_*`).
    pub(super) fn note_from_int(&mut self, f: V) {
        self.known.from_int.insert(f);
    }

    /// Notes that `f` is no denormal (the module notes, "Values known
    /// flushed").
    pub(super) fn note_flushed(&mut self, f: V) {
        self.known.flushed.insert(f);
    }

    /// [`Lower::ftz`] of a value known: itself, or a constant's flush as a
    /// constant; `None` otherwise.
    pub(super) fn ftz_known(&mut self, f: V) -> Option<V> {
        if self.known.flushed.contains(&f) || self.known.no_zero.contains(&f) {
            return Some(f);
        }
        if self.known.from_int.contains(&f) {
            return Some(f);
        }
        let k = *self.known.consts.get(&f)?;
        if k & EXP != 0 {
            self.known.flushed.insert(f);
            return Some(f);
        }
        let zero = self.s.m.i32(k & 0x8000_0000);
        let r = self.as_float(zero);
        self.known.flushed.insert(r);
        Some(r)
    }

    /// The output modifier `clamp` (DXIL `saturate`) of `f`: no denormal
    /// where `f` is none.
    pub(super) fn saturate_known(&mut self, f: V) -> V {
        let r = self.saturate(f);
        if self.known.flushed.contains(&f) || self.known.from_int.contains(&f) {
            self.note_flushed(r);
        }
        r
    }

    /// The bits of a float constant operand.
    fn known_bits(&self, v: V) -> Option<u32> {
        self.known.consts.get(&v).copied()
    }

    /// Whether `v` holds no zero and no denormal: its exponent bits are not
    /// all zeros (a normal, an infinity or a NaN), so the legacy multiply's
    /// rule and a minimum's or maximum's fix-up cannot fire on it.
    pub(super) fn known_no_zero(&self, v: V) -> bool {
        self.known.no_zero.contains(&v)
    }

    /// Whether sources 0 and 1 of `inst` are one value: the same operand
    /// with the same modifiers, no DPP or SDWA.
    pub(super) fn same_sources(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let bit = |m: u8, k: u8| m >> k & 1;
        self.src0.is_none()
            && v.dpp.is_none()
            && v.sdwa.is_none()
            && v.src.len() >= 2
            && v.src[0] == v.src[1]
            && bit(v.abs, 0) == bit(v.abs, 1)
            && bit(v.neg, 0) == bit(v.neg, 1)
    }

    /// [`Lower::max_min`] where an operand makes part of it unnecessary (the
    /// module notes); `None`: as before.
    pub(super) fn max_min_known(&mut self, max: bool, a: V, b: V) -> Option<V> {
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            return Some(self.binary(op, f, f));
        }
        // A constant that beats every denormal: positive for a maximum,
        // negative for a minimum (infinities included, NaNs not).
        let beats = |k: u32| {
            let size = k & 0x7FFF_FFFF;
            (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max
        };
        // The operands keep their order (a NaN's payload is the host's choice).
        for constant_second in [true, false] {
            let (constant, other) = if constant_second { (b, a) } else { (a, b) };
            // A maximum with +0 (minimum with -0): the other where it is a
            // number past the zero's denormals, else the zero.
            if self.known_bits(constant) == Some(if max { 0 } else { 0x8000_0000 }) {
                let c = self.cur;
                let edge = self.s.m.f32(if max { 0x0080_0000 } else { 0x8080_0000 });
                let past = self.s.m.cmp(c, if max { pred::OGE } else { pred::OLE }, other, edge);
                return Some(self.s.m.select(c, past, other, constant));
            }
            let Some(k) = self.known_bits(constant).filter(|k| k & EXP != 0) else {
                continue;
            };
            let other = if beats(k) { other } else { self.ftz(other) };
            let (x, y) = if constant_second {
                (other, constant)
            } else {
                (constant, other)
            };
            let r = self.binary(op, x, y);
            // The answer is at least that constant in size, so it holds no
            // zero and no denormal either.
            if beats(k) {
                self.known.no_zero.insert(r);
            }
            return Some(r);
        }
        None
    }

    /// [`Lower::legacy_mul`] where an operand decides it (the module notes);
    /// `None`: as before.
    pub(super) fn legacy_mul_known(&mut self, a: V, b: V) -> Option<V> {
        let zero_exp = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| k & EXP == 0);
        if zero_exp(self, a) || zero_exp(self, b) {
            return Some(self.s.m.f32(0));
        }
        let positive_normal = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| (0x0080_0000..EXP).contains(&k));
        let int = |l: &Self, v: V| l.known.from_int.contains(&v);
        if a == b || positive_normal(self, a) && int(self, b) || positive_normal(self, b) && int(self, a) {
            return Some(self.s.m.bin(self.cur, Bin::Mul, a, b));
        }
        None
    }

    /// Whether the host compares and adds `operands` with denormals read as
    /// zeros where it may (Apple GPUs, [`super::Mac::fast_flush`]): none is a
    /// constant, which its compiler would fold as IEEE numbers.
    pub(super) fn daz(&self, operands: &[V]) -> bool {
        self.x.mac.fast_flush && !operands.iter().any(|&v| self.s.m.maybe_constant(v))
    }

}
