//! Synthetic GFX10 programs, nodes and CPU reference for native backend tests.

use super::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

pub(super) const INVALID: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub(super) struct Ray {
    pub(super) extent: f32,
    pub(super) origin: [f32; 3],
    pub(super) dir: [f32; 3],
    pub(super) inv: [f32; 3],
}

impl Ray {
    pub(super) fn new(origin: [f32; 3], dir: [f32; 3], extent: f32) -> Self {
        Ray {
            extent,
            origin,
            dir,
            inv: dir.map(|d| 1.0 / d),
        }
    }
}

// ---- the reference, in the lowering's order of operations ----

/// The instruction's four result dwords for the node `w` (its dwords, 28 for
/// a box32 node, 16 otherwise) behind a pointer of type `ty`.
pub(super) fn intersect(w: &[u32], ty: u32, ray: &Ray) -> [u32; 4] {
    match ty & 7 {
        0..=3 => triangle(w, ty & 7, ray),
        4 => boxes(w, true, ray),
        5 => boxes(w, false, ray),
        _ => [INVALID; 4],
    }
}

fn half(bits: u32) -> f32 {
    let bits = bits & 0xFFFF;
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = ((bits >> 10) & 0x1F, bits & 0x3FF);
    sign * match e {
        0 => m as f32 * 2f32.powi(-24),
        0x1F if m == 0 => f32::INFINITY,
        0x1F => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    }
}

pub(super) fn boxes(w: &[u32], box16: bool, ray: &Ray) -> [u32; 4] {
    let mut child = [INVALID; 4];
    let mut key = [0f32; 4];
    for i in 0..4 {
        let b: [f32; 6] = std::array::from_fn(|j| {
            if box16 {
                half(w[4 + 3 * i + j / 2] >> (16 * (j % 2)))
            } else {
                f32::from_bits(w[4 + 6 * i + j])
            }
        });
        let (mut nan, mut near, mut far) = (false, 0f32, f32::INFINITY);
        for a in 0..3 {
            let (dlo, dhi) = (b[a] - ray.origin[a], b[3 + a] - ray.origin[a]);
            let (tlo, thi) = (dlo * ray.inv[a], dhi * ray.inv[a]);
            let pos = ray.inv[a] >= 0.0;
            let (mut n, mut x) = if pos { (tlo, thi) } else { (thi, tlo) };
            let (dn, dx) = if pos { (dlo, dhi) } else { (dhi, dlo) };
            if dn == 0.0 && n.is_nan() {
                n = f32::NEG_INFINITY;
            }
            if dx == 0.0 && x.is_nan() {
                x = f32::INFINITY;
            }
            nan |= n.is_nan() || x.is_nan();
            if n > near {
                near = n;
            }
            if x < far {
                far = x;
            }
        }
        if ray.extent < far {
            far = ray.extent;
        }
        if !nan && near <= far {
            child[i] = w[i];
        }
        key[i] = near;
    }
    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        if child[b] != INVALID && key[b] < key[a] || child[a] == INVALID {
            child.swap(a, b);
            key.swap(a, b);
        }
    }
    child
}

pub(super) fn triangle(w: &[u32], ty: u32, ray: &Ray) -> [u32; 4] {
    let vertex = |k: usize| -> [f32; 3] { std::array::from_fn(|j| f32::from_bits(w[3 * k + j])) };
    let [p0, p1, p2] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][ty as usize].map(vertex);
    let ad = ray.dir.map(f32::abs);
    let x_ge_y = ad[0] >= ad[1];
    let z0 = x_ge_y && ad[0] >= ad[2];
    let z1 = !x_ge_y && ad[1] >= ad[2];
    let by = |v: [f32; 3], k: [usize; 3]| {
        if z0 {
            v[k[0]]
        } else if z1 {
            v[k[1]]
        } else {
            v[k[2]]
        }
    };
    let neg = by(ray.dir, [0, 1, 2]) < 0.0;
    let perm = |v: [f32; 3]| {
        let (x, y, z) = (by(v, [1, 2, 0]), by(v, [2, 0, 1]), by(v, [0, 1, 2]));
        if neg { [y, x, z] } else { [x, y, z] }
    };
    let d = perm(ray.dir);
    let sz = 1.0 / d[2];
    let (sx, sy) = (d[0] * sz, d[1] * sz);
    let sheared = |p: [f32; 3]| {
        let r = perm(std::array::from_fn(|k| p[k] - ray.origin[k]));
        [r[0] - sx * r[2], r[1] - sy * r[2], sz * r[2]]
    };
    let (a, b, c) = (sheared(p0), sheared(p1), sheared(p2));
    let edge = |p: [f32; 3], q: [f32; 3]| p[0] * q[1] - p[1] * q[0];
    let (u, v, ww) = (edge(c, b), edge(a, c), edge(b, a));
    let inside = u >= 0.0 && v >= 0.0 && ww >= 0.0 || u <= 0.0 && v <= 0.0 && ww <= 0.0;
    let det = u + (v + ww);
    let t = (u * a[2] + v * b[2]) + ww * c[2];
    let ahead = det > 0.0 && t >= 0.0 || det < 0.0 && t <= 0.0;
    if !(inside && ahead) {
        return [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0];
    }
    let id = w[15] >> (8 * ty);
    let bary = |s: u32| [u, v, ww].get(s as usize & 3).map_or(0, |x| x.to_bits());
    [t.to_bits(), det.to_bits(), bary(id), bary(id >> 2)]
}

pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// In [0, 1).
    #[allow(dead_code)]
    pub(super) fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// A multiple of 1/64 in [-range, range].
    fn grid(&mut self, range: f32) -> f32 {
        let n = (range * 64.0) as u32;
        (self.below(2 * n + 1) as f32 - n as f32) / 64.0
    }
}

/// SOP1 `s_mov_b32 sdst, src0`.
fn s_mov(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | u32::from(sdst) << 16 | 0x03 << 8 | u32::from(src0)
}

/// SOP2 `op sdst, src0, src1`.
fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | op << 23 | u32::from(sdst) << 16 | u32::from(src1) << 8 | u32::from(src0)
}

const LITERAL: u8 = 255;

/// A synthetic wave32 program of 256 threads: lane n reads its ray from the
/// root SRV at s[0:1] (16 dwords at byte 64n: pointer, extent, origin,
/// direction, inverse direction, pointer high), intersects it with a
/// descriptor based at that SRV, and stores the four dwords to the raw UAV
/// at table entry 0 (s2), at byte 16n.
fn program(wide: bool) -> Vec<u32> {
    let global_load_x4 =
        |vdst: u32, offset: u32| [0x37 << 26 | 0x0E << 18 | 2 << 14 | offset, 1 | vdst << 24];
    let mut w = vec![
        s_mov(3, 0x80),
        // s_load_dwordx4 s[8:11], s[2:3], 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2 >> 1,
        125 << 25,
        // v_lshlrev_b32 v1, 6, v0
        0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 6),
    ];
    for (k, v) in [2, 6, 10].into_iter().enumerate() {
        w.extend(global_load_x4(v, 16 * k as u32));
    }
    w.extend([
        sop2(0x21, 12, 0, 128 + 8),  // s_lshr_b64 s[12:13], s[0:1], 8
        sop2(0x10, 13, 13, LITERAL), // s_or_b32 s13, s13, 0x80000000
        0x8000_0000,
        s_mov(14, 193), // -1
        // Type 8, barycentrics, the page-size hint, no bound.
        s_mov(15, LITERAL),
        8 << 28 | 1 << 24 | 1 << 27 | 0x3FF,
    ]);
    // Result v[20:23], descriptor s[12:15].
    let rest = 20 << 8 | (12 >> 2) << 16;
    if wide {
        // NSA: pointer low, high, then the ray from v3.
        let regs = [2u32, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        w.extend([0xF19C_9F07, rest | regs[0]]);
        for k in 0..3 {
            let reg = |j: usize| regs.get(1 + 4 * k + j).map_or(0, |r| r << (8 * j));
            w.push((0..4).map(reg).fold(0, |a, b| a | b));
        }
    } else {
        w.extend([0xF198_9F01, rest | 2]);
    }
    w.extend([
        // v_lshlrev_b32 v1, 4, v0
        0x1A << 25 | 1 << 17 | 256 << 9 | (128 + 4),
        // buffer_store_dwordx4 v[20:23], v1, s[8:11], 0 offen
        0x38 << 26 | 0x1E << 18 | 1 << 12,
        0x80 << 24 | (8 >> 2) << 16 | 20 << 8 | 1,
        0xBF81_0000, // s_endpgm
    ]);
    w
}

pub(super) const LANES: usize = 256;

/// f16 bits of a multiple of 1/16 in [-64, 64] (exact).
fn to_half(x: f32) -> u32 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    let e = (bits >> 23 & 0xFF) as i32 - 127 + 15;
    (bits >> 16 & 0x8000) | (e as u32) << 10 | (bits >> 13 & 0x3FF)
}

/// One random case: the node's dwords (32), its pointer type, the ray.
pub(super) fn case(rng: &mut Rng) -> (Vec<u32>, u32, Ray) {
    // The dominant direction component a power of two (exact shear), the
    // others smaller; now and then 0 (inverse +-inf).
    let kz = rng.below(3) as usize;
    let big =
        [0.5f32, 1.0, 2.0][rng.below(3) as usize] * if rng.below(2) == 0 { 1.0 } else { -1.0 };
    let dir: [f32; 3] = std::array::from_fn(|k| match k {
        _ if k == kz => big,
        _ if rng.below(6) == 0 => [0.0, -0.0][rng.below(2) as usize],
        _ => rng.grid(big.abs()),
    });
    let origin: [f32; 3] = std::array::from_fn(|_| rng.grid(8.0));
    let extent = [f32::INFINITY, 5.0, 40.0, rng.grid(64.0).abs()][rng.below(4) as usize];
    let ray = Ray::new(origin, dir, extent);
    let near = |rng: &mut Rng| -> [f32; 3] {
        let t = rng.grid(24.0);
        std::array::from_fn(|k| ((origin[k] + t * dir[k]) * 16.0).round() / 16.0 + rng.grid(1.0))
    };
    let mut w: Vec<u32> = (0..28).map(|_| rng.next()).collect();
    let ty = match rng.below(20) {
        0 => 6 + rng.below(2),
        1..=7 => 5,
        8..=11 => 4,
        _ => rng.below(4),
    };
    match ty {
        4 | 5 => {
            for i in 0..4 {
                let c = near(rng);
                let mut b: [f32; 6] = std::array::from_fn(|j| {
                    let s = rng.grid(2.0);
                    if j < 3 {
                        c[j] - s.abs()
                    } else {
                        c[j - 3] + s.abs()
                    }
                });
                match rng.below(8) {
                    // Inverted: empty.
                    0 => b.swap(0, 3),
                    // A plane through the origin (rays with a zero direction
                    // component lie in it).
                    1 => b[rng.below(6) as usize] = origin[rng.below(3) as usize],
                    _ => {}
                }
                if ty == 4 {
                    let h = b.map(|x| to_half((x * 16.0).round() / 16.0));
                    w[4 + 3 * i] = h[0] | h[1] << 16;
                    w[5 + 3 * i] = h[2] | h[3] << 16;
                    w[6 + 3 * i] = h[4] | h[5] << 16;
                } else {
                    for (j, x) in b.iter().enumerate() {
                        w[4 + 6 * i + j] = x.to_bits();
                    }
                }
            }
        }
        0..=3 => {
            let c = near(rng);
            let mut v: [[f32; 3]; 5] = std::array::from_fn(|_| c.map(|x| x + rng.grid(3.0)));
            if rng.below(2) == 0 {
                // The tested triangle's centroid on the ray: a hit unless behind.
                let [p, q, r] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][ty as usize];
                v[r] = std::array::from_fn(|k| 3.0 * c[k] - v[p][k] - v[q][k]);
            }
            for (k, x) in v.iter().flatten().enumerate() {
                w[k] = x.to_bits();
            }
            if rng.below(10) == 0 {
                // A zero-area triangle.
                w.copy_within(0..3, 3);
            }
        }
        _ => {}
    }
    (w, ty, ray)
}

/// Builds the common shader for the D3D12 and Metal backends.
pub(super) fn native_program(wide: bool, memory: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: if memory {
                    RootType::Constants
                } else {
                    RootType::Descriptor
                },
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [256, 1, 1],
        }),
        code: program(wide).iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}
