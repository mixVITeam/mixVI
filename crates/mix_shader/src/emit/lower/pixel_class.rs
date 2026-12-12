//! In raw f32 bit order the ten RDNA classes occupy twelve intervals.
//! Both signs share the two NaN classes. Test adjacent selected intervals
//! together without doing any floating-point arithmetic on the operand.
use super::{Bin, Module, V, pred};

const CLASSES: [(u32, u32); 12] = [
    (0, 6),
    (1, 7),
    (0x0080_0000, 8),
    (0x7f80_0000, 9),
    (0x7f80_0001, 0),
    (0x7fc0_0000, 1),
    (0x8000_0000, 5),
    (0x8000_0001, 4),
    (0x8080_0000, 3),
    (0xff80_0000, 2),
    (0xff80_0001, 0),
    (0xffc0_0000, 1),
];

pub(super) fn emit(m: &mut Module, c: usize, x: V, mask: u32) -> Option<V> {
    let mask = mask & 0x3ff;
    if mask == 0 || mask == 0x3ff {
        return Some(m.bool(mask != 0));
    }
    let selected = |bit| mask & (1u32 << bit) != 0;
    let symmetric = (2u32..=5).all(|i| selected(i) == selected(11 - i));
    let (classes, last) = if symmetric {
        (&CLASSES[..6], 0x7fff_ffff)
    } else {
        (&CLASSES[..], u32::MAX)
    };
    // Decide before emitting. Scattered masks keep the general lowering.
    let mut ranges = [(0, 0); 2];
    let mut n = 0;
    let mut start = None;
    for &(lo, bit) in classes {
        if selected(bit) {
            start.get_or_insert(lo);
        } else if let Some(first) = start.take() {
            *ranges.get_mut(n)? = (first, lo - 1);
            n += 1;
        }
    }
    if let Some(first) = start {
        *ranges.get_mut(n)? = (first, last);
        n += 1;
    }
    let x = if symmetric {
        let mag = m.i32(last);
        m.bin(c, Bin::And, x, mag)
    } else {
        x
    };
    let mut test = |(lo, hi)| {
        let base = m.i32(lo);
        if lo == hi {
            return m.cmp(c, pred::EQ, x, base);
        }
        if hi == last {
            return m.cmp(c, pred::IUGE, x, base);
        }
        // Unsigned subtraction wraps below lo, outside the range.
        let delta = if lo == 0 {
            x
        } else {
            m.bin(c, Bin::Sub, x, base)
        };
        let width = m.i32(hi - lo);
        m.cmp(c, pred::IULE, delta, width)
    };
    let a = test(ranges[0]);
    Some(if n == 1 {
        a
    } else {
        let b = test(ranges[1]);
        m.bin(c, Bin::Or, a, b)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_predicates_match_every_mask_at_all_class_boundaries() {
        for mask in 0..1024 {
            for sign in [0, 1u32 << 31] {
                for (lo, hi, bit) in [
                    (0, 0, 6),
                    (1, 0x007f_ffff, 7),
                    (0x0080_0000, 0x7f7f_ffff, 8),
                    (0x7f80_0000, 0x7f80_0000, 9),
                    (0x7f80_0001, 0x7fbf_ffff, 0),
                    (0x7fc0_0000, 0x7fff_ffff, 1),
                ] {
                    let bit = if sign != 0 && bit >= 6 { 11 - bit } else { bit };
                    for bits in [lo, hi] {
                        let mut m = Module::default();
                        let c = m.new_block();
                        let x = m.i32(sign | bits);
                        if let Some(v) = emit(&mut m, c, x, mask | 0xffff_fc00) {
                            assert_eq!(m.constant_value(v), Some((mask >> bit) & 1));
                        } else {
                            assert!(!matches!(mask, 0 | 3 | 0x204 | 0x207 | 0x3ff));
                        }
                    }
                }
            }
        }
    }
}
