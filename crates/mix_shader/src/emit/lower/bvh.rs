//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` emulated
//! (decision 0005): one ray against one node of a BVH the console wrote, the
//! result in the hardware's encoding, so the program's own traversal runs
//! unchanged. Sources: the RDNA2 ISA guide ("Ray Tracing": operands, the
//! descriptor, return modes), AMD's GPURT (`IntersectCommon.hlsl`, its
//! software form of the instruction; node layouts in `BoxNode1_0.hlsli`,
//! `TriangleNode1_0.hlsli`, `Common.hlsl`) and Mesa RADV (`bvh.h`,
//! `radv_rt_common.c`: node structures, software box and triangle tests).
//!
//! * Address VGPRs, f32 unless named: node pointer (two dwords, low first, in
//!   the 64-bit form), ray extent, origin xyz, direction xyz, inverse
//!   direction xyz. (`a16` packs both directions as f16: refused.)
//! * Descriptor, 128 bits: base address over 256 in bits 0-39, box growth in
//!   ULPs 55-62, box sorting 63, node count minus 1 (a bound) 64-105, the
//!   triangle return mode 120 (1: barycentrics, 0: triangle id and hit
//!   status), a page-size hint 123, type 8 in 124-127. Programs build it in
//!   code; `resource` accepts box sorting, no growth, no bound and
//!   barycentrics (the page-size hint either way), what is emulated here.
//! * The node is at `base * 256 + (pointer & !7) * 8`; the pointer's low
//!   three bits are its type: 0-3 triangle, 4 box16, 5 box32, 6 instance, 7
//!   procedural. Instance and procedural nodes return four `0xffffffff`.
//! * Box nodes: child pointers in dwords 0-3, then four boxes, as f32 min xyz
//!   and max xyz (box32, 128 bytes) or f16 pairs `minx|miny, minz|maxx,
//!   maxy|maxz` (box16, 64 bytes). Per box and axis the planes give
//!   `(plane - origin) * inverse`; the near one (the min plane where the
//!   inverse is >= 0) bounds tmin, the far one tmax; `tmin = max(nears, 0)`,
//!   `tmax = min(fars, extent)`, a hit when `tmin <= tmax`. Hits keep their
//!   pointer, misses (and a NaN bound) give `0xffffffff`; the four are
//!   sorted by tmin with GPURT's network ((0,2), (1,3), (0,1), (2,3),
//!   (1,2)), misses last, equal distances in network order. Conservative
//!   where the sources differ: a ray lying in a plane (direction 0, origin on
//!   the plane: `0 * inf`) is not bounded by it, and the extent is inclusive.
//! * Triangle nodes, 64 bytes: vertices V0-V4 of three f32 from byte 0 (V4 at
//!   48, over the id fields of a node with fewer), the triangle id at 60.
//!   Type t tests (V0 V1 V2), (V1 V3 V2), (V2 V3 V4) or (V2 V4 V0) (GPURT's
//!   vertex table; its own builder writes types 0 and 1 only). Result: t's
//!   numerator and denominator, then the barycentric numerators that bits
//!   `8t..8t+1` (I) and `8t+2..8t+3` (J) of the triangle id pick (0 the first
//!   vertex's weight, 1 the second's, 2 the third's; 3, undefined, reads 0);
//!   RADV's nodes hold 9 there, the plain order. A positive denominator is a
//!   front face: the ray meets `(V1 - V0) x (V2 - V0)` head on. The test is
//!   watertight (Woop, Benthin and Wald, JCGT 2013, as RADV's): edges and
//!   vertices count as inside, a zero-area triangle and anything NaN miss,
//!   and a miss is `(+inf, 1, 0, 0)`. No extent test: programs compare t.
//!
//! The numerators' scale is the emulation's own (the hardware's is not
//! public); programs use the ratios and the denominator's sign.

use super::{Lower, Why};
use crate::emit::bitcode::{Bin, Cast, Module, Term, V, pred};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::resource::Source;

const INVALID: u32 = u32::MAX;

/// A triangle node's result for a miss: t `+inf` over 1, barycentrics 0.
const TRIANGLE_MISS: [u32; 4] = [0x7F80_0000, 0x3F80_0000, 0, 0];

/// Where a site reads its nodes.
enum Nodes {
    /// A raw buffer and the node's byte offset in it.
    Buffer(V, V),
    /// The node's 64-bit GPU address.
    Raw(V),
}

/// A title-memory lookup of a node's byte: the raw buffer, the byte's
/// offset in it, its address's low dword.
#[derive(Clone, Copy)]
struct Lookup {
    h: V,
    view: V,
    at: V,
    lo: V,
    miss: V,
}

/// A ray: extent, origin, direction, inverse direction (f32).
struct Ray {
    extent: V,
    origin: [V; 3],
    dir: [V; 3],
    inv: [V; 3],
}

impl Lower<'_> {
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            a16,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 {
            return Err("a BVH intersection with 16-bit directions");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = regs
                .get(k)
                .and_then(|&r| inst.read(Reg::V(r)))
                .ok_or("a BVH intersection operand")?;
            l.i32_of(v)
        };
        let node = word(self, 0)?;
        let node_hi = if wide { Some(word(self, 1)?) } else { None };
        let first = 1 + usize::from(wide);
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let w = word(self, first + k)?;
            *x = self.as_float(w);
        }
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            dir: [f[4], f[5], f[6]],
            inv: [f[7], f[8], f[9]],
        };
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH intersection result");
        };
        let guard = self.guard(b, i)?;
        // Mac (`Mac::bvh_miss`, after trustno1-coder 24a479d3): no node is
        // read; by the pointer's type, a triangle node gives the triangle
        // miss `(+inf, 1, 0, 0)` and any other node four `0xffffffff` (a box
        // without children, as instance and procedural nodes), so a walk
        // ends at its first node.
        if self.x.mac.bvh_miss {
            let c = self.cur;
            let seven = self.s.m.i32(7);
            let ty = self.s.m.bin(c, Bin::And, node, seven);
            let four = self.s.m.i32(4);
            let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);
            let none = self.s.m.i32(INVALID);
            for (k, miss) in TRIANGLE_MISS.into_iter().enumerate() {
                let m = self.s.m.i32(miss);
                let x = self.s.m.select(c, is_tri, m, none);
                self.write(inst, Reg::V(out + k as u8), x, guard);
            }
            return Ok(());
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        // The node's byte offset from the BVH's base: (pointer & !7) * 8.
        let not7 = self.s.m.i32(!7);
        let lo = self.s.m.bin(c, Bin::And, node, not7);
        let nodes = match self.descriptors.get(&((b, i), false)).copied() {
            Some(src) if matches!(src, Source::Built { .. }) => {
                // shortcut: the root address is taken to be 256-byte aligned
                // (the descriptor drops its low byte, not known here).
                let (k, dynamic) = self.built_offset(src)?;
                let three = self.s.m.i32(3);
                let mut at = self.s.m.bin(c, Bin::Shl, lo, three);
                let k = self.s.m.i32(k);
                at = self.s.m.bin(c, Bin::Add, at, k);
                if let Some(d) = dynamic {
                    at = self.s.m.bin(c, Bin::Add, at, d);
                }
                // A root view is title memory there (bounds-checked).
                match self.root_address(src) {
                    Some((root_lo, root_hi)) => {
                        self.s.flags |= super::flags::INT64;
                        let base = wide64(self, root_lo, root_hi);
                        let zero = self.s.m.i32(0);
                        let at = wide64(self, at, zero);
                        Nodes::Raw(self.s.m.bin(c, Bin::Add, base, at))
                    }
                    None => Nodes::Buffer(self.handle((b, i), src, false, (11, 0))?, at),
                }
            }
            Some(_) => return Err("a BVH descriptor"),
            None => {
                // base = (dword 0 | dword 1 bits 0-7 << 32) << 8.
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a BVH descriptor");
                };
                let mut d = Vec::new();
                for k in 0..2 {
                    let v = inst.read(Reg::S(code + k)).ok_or("a BVH descriptor")?;
                    d.push(self.i32_of(v)?);
                }
                self.s.flags |= super::flags::INT64;
                let ff = self.s.m.i32(0xFF);
                let hi = self.s.m.bin(c, Bin::And, d[1], ff);
                let base = wide64(self, d[0], hi);
                let k8 = self.s.m.int_const(i64t, 8);
                let base = self.s.m.bin(c, Bin::Shl, base, k8);
                let zero = self.s.m.i32(0);
                let ptr = wide64(self, lo, node_hi.unwrap_or(zero));
                let k3 = self.s.m.int_const(i64t, 3);
                let off = self.s.m.bin(c, Bin::Shl, ptr, k3);
                Nodes::Raw(self.s.m.bin(c, Bin::Add, base, off))
            }
        };
        // Inactive lanes may hold any pointer: they read nothing.
        let at = self.begin_guarded(guard);
        let r = self.bvh_lanes(inst.machine.offset, &nodes, node, &ray);
        let r = match r {
            Ok(r) => r,
            Err(why) => {
                self.end_guarded(at, &[]);
                return Err(why);
            }
        };
        let zero = self.s.m.i32(0);
        let r = self.end_guarded(at, &r.map(|x| (x, zero)));
        for (k, &x) in r.iter().enumerate() {
            self.write(inst, Reg::V(out + k as u8), x, guard);
        }
        Ok(())
    }

    /// The four result dwords of `ray` against the node `node` points to.
    fn bvh_lanes(&mut self, site: usize, nodes: &Nodes, node: V, ray: &Ray) -> Result<[V; 4], Why> {
        let (w, head) = self.node_dwords(nodes, 0, 16, None)?;
        let c = self.cur;
        let seven = self.s.m.i32(7);
        let ty = self.s.m.bin(c, Bin::And, node, seven);
        // The rest of a box32 node, read only for one.
        let five = self.s.m.i32(5);
        let is32 = self.s.m.cmp(c, pred::EQ, ty, five);
        let at = self.begin_guarded(Some(is32));
        let tail = match self.node_dwords(nodes, 16, 12, head) {
            Ok((t, _)) => t,
            Err(why) => {
                self.end_guarded(at, &[]);
                return Err(why);
            }
        };
        let zero = self.s.m.i32(0);
        let pairs: Vec<(V, V)> = tail.iter().map(|&t| (t, zero)).collect();
        let tail = self.end_guarded(at, &pairs);
        let w: Vec<V> = w.into_iter().chain(tail).collect();
        let straight_line = (!self.x.mac.bvh_branch_types)
            .then(|| (self.bvh_box(&w, ty, ray), self.bvh_triangle(&w, ty, ray)));
        let c = self.cur;
        let four = self.s.m.i32(4);
        let six = self.s.m.i32(6);
        let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);
        let t6 = self.s.m.bin(c, Bin::And, ty, six);
        let is_box = self.s.m.cmp(c, pred::EQ, t6, four);
        let none = self.s.m.i32(INVALID);
        let result = if let Some((boxes, triangles)) = straight_line {
            std::array::from_fn(|k| {
                let box_or_miss = self.s.m.select(c, is_box, boxes[k], none);
                self.s.m.select(c, is_tri, triangles[k], box_or_miss)
            })
        } else {
            self.bvh_intersect_by_type(&w, ty, ray, is_tri, is_box, none)
        };
        use crate::emit::GatherStoreTrace::{PrimaryTraversal, PrimaryWinding};
        if let (Nodes::Raw(address), Some(head)) = (nodes, head) {
            match self.x.mac.gather_store_trace {
                Some(PrimaryTraversal(cell)) => {
                    let location = self.bvh_trace_location(*address, head, ty);
                    let extent = self.as_int(ray.extent);
                    self.trace_primary_probe_node(cell, site, location, result, [w[0], w[1], extent]);
                }
                // The auxiliary distance handler at 0x160c consumes this first
                // intersection. Capture triangle leaves in that walk only.
                Some(PrimaryWinding(cell)) if site == 0x10c8 => {
                    if let Some((index, selected)) = self.primary_probe_walk(cell, true) {
                        let location = self.bvh_trace_location(*address, head, ty);
                        let selected = self.s.m.bin(self.cur, Bin::And, selected, is_tri);
                        self.trace_primary_winding(site, index, selected, location, ray, result, &w);
                    }
                }
                _ => {}
            }
        }
        Ok(result)
    }

    /// Run only the intersection for the lane's node type. Instance and
    /// procedural nodes take the miss edge without either calculation.
    fn bvh_intersect_by_type(
        &mut self, words: &[V], ty: V, ray: &Ray, is_tri: V, is_box: V, miss: V,
    ) -> [V; 4] {
        let triangle = self.s.m.new_block();
        let other = self.s.m.new_block();
        let box_node = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s.m.terminate(self.cur, Term::CondBr(is_tri, triangle, other));
        self.s.m.terminate(other, Term::CondBr(is_box, box_node, join));

        self.cur = triangle;
        let triangles = self.bvh_triangle(words, ty, ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));

        self.cur = box_node;
        let boxes = self.bvh_box(words, ty, ray);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));

        self.cur = join;
        std::array::from_fn(|k| {
            let result = self.s.m.phi(join, self.s.t.i32);
            self.s.m.set_phi(result, vec![(triangles[k], triangle_end), (boxes[k], box_end), (miss, other)]);
            result
        })
    }

    fn bvh_trace_location(&mut self, address: V, head: Lookup, ty: V) -> [V; 3] {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let shift = self.s.m.int_const(i64t, 32);
        let high = self.s.m.bin(c, Bin::LShr, address, shift);
        let high = self.s.m.cast(c, Cast::Trunc, high, self.s.t.i32);
        let zero = self.s.m.i32(0);
        let eight = self.s.m.i32(8);
        let miss = self.s.m.select(c, head.miss, eight, zero);
        let kind = self.s.m.bin(c, Bin::Or, ty, miss);
        [head.lo, high, kind]
    }

    // The trace's per-lane inputs arrive as separate vectors.
    #[allow(clippy::too_many_arguments)]
    fn trace_primary_winding(
        &mut self, site: usize, index: V, selected: V, [lo, hi, kind]: [V; 3],
        ray: &Ray, [t_num, t_denom, bary_i, bary_j]: [V; 4], words: &[V],
    ) {
        let [ox, oy, oz] = ray.origin.map(|f| self.as_int(f));
        let [dx, dy, dz] = ray.dir.map(|f| self.as_int(f));
        let extent = self.as_int(ray.extent);
        let records = [
            [lo, hi, kind, t_num, t_denom],
            [ox, oy, oz, dx, dy],
            [dz, extent, bary_i, bary_j, words[15]],
            words[0..5].try_into().expect("triangle vertices"),
            words[5..10].try_into().expect("triangle vertices"),
            words[10..15].try_into().expect("triangle vertices"),
        ];
        for (part, record) in records.into_iter().enumerate() {
            self.trace_shadow_words(site + part, index, record, Some(selected));
        }
    }

    /// `n` dwords of the node from dword `from`, and in title memory the
    /// lookup they were read through, which reads past the first 64 bytes
    /// may reuse (`head`, [`Self::raw_load_past`]).
    fn node_dwords(
        &mut self,
        nodes: &Nodes,
        from: u32,
        n: u32,
        head: Option<Lookup>,
    ) -> Result<(Vec<V>, Option<Lookup>), Why> {
        let (h, at) = match (nodes, head) {
            (&Nodes::Buffer(h, at), _) => (h, at),
            (&Nodes::Raw(address), None) => {
                let (out, lookup) = self.raw_load(address, 4 * from, n);
                return Ok((out, Some(lookup)));
            }
            (&Nodes::Raw(address), Some(head)) => {
                return Ok((self.raw_load_past(address, head, 4 * from, n), None));
            }
        };
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..n).step_by(4) {
            let m = (n - k).min(4);
            let off = self.s.m.i32(4 * (from + k));
            let off = self.s.m.bin(c, Bin::Add, at, off);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.raw_buffer_load(c, &[h, off, u, mask, align]);
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        Ok((out, None))
    }

    /// `dwords` dwords at byte `offset` past `address`, a 64-bit GPU address
    /// (`i64`), from title memory ([`Lower::memory`]), and the lookup they
    /// were read through.
    fn raw_load(&mut self, address: V, offset: u32, dwords: u32) -> (Vec<V>, Lookup) {
        let lookup = self.raw_lookup(address, offset, dwords);
        (self.raw_dwords(lookup.h, lookup.at, 0, dwords), lookup)
    }

    fn raw_lookup(&mut self, address: V, offset: u32, dwords: u32) -> Lookup {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let off = self.s.m.int_const(i64t, i64::from(offset));
        let a = self.s.m.bin(c, Bin::Add, address, off);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, a, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, a, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        // Address bits 32-47, as the hardware takes them.
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(c, Bin::And, hi, mask);
        // A node (64 bytes, 64-byte aligned) lies in one 64 KiB page.
        self.pages.one_page = true;
        let entry = self.memory_access(lo, hi, 4 * dwords, false, false, None);
        self.pages.one_page = false;
        Lookup { h: entry.handle, view: entry.view, at: entry.offset, lo, miss: entry.miss }
    }

    /// [`Self::raw_load`] at byte `offset` past `address`, whose first byte
    /// `head` looked up. Where byte `offset` lies in the head's 64 KiB page
    /// the dwords are read through its lookup (the same view, its offset
    /// plus `offset`; a miss there is marked already): only lanes whose node
    /// crosses into the next page look up again.
    fn raw_load_past(&mut self, address: V, head: Lookup, offset: u32, dwords: u32) -> Vec<V> {
        let c = self.cur;
        let (page, last) = (self.s.m.i32(0xFFFF), self.s.m.i32(0x1_0000 - offset));
        let x = self.s.m.bin(c, Bin::And, head.lo, page);
        let crosses = self.s.m.cmp(c, pred::IUGE, x, last);
        if self.x.mac.bvh_single_tail_load {
            let delta = self.s.m.i32(offset);
            let same_page = self.s.m.bin(c, Bin::Add, head.at, delta);
            let at = self.begin_guarded(Some(crosses));
            let next = self.raw_lookup(address, offset, dwords);
            // Join the view index and byte offset before issuing the read.
            // A crossing lane never reads the tail through the first page's view.
            let address = self.end_guarded(at, &[(next.view, head.view), (next.at, same_page)]);
            let handle = self.s.heap_handle(self.cur, address[0], false, true, (11, 0));
            self.s.view_index.remove(&handle);
            return self.raw_dwords(handle, address[1], 0, dwords);
        }
        let reused = self.raw_dwords(head.h, head.at, offset, dwords);
        let at = self.begin_guarded(Some(crosses));
        let (own, _) = self.raw_load(address, offset, dwords);
        let pairs: Vec<(V, V)> = own.into_iter().zip(reused).collect();
        self.end_guarded(at, &pairs)
    }

    /// `dwords` dwords at byte `offset` past a lookup's byte.
    fn raw_dwords(&mut self, handle: V, base: V, offset: u32, dwords: u32) -> Vec<V> {
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..dwords).step_by(4) {
            let m = (dwords - k).min(4);
            let o = self.s.m.i32(offset + 4 * k);
            let o = self.s.m.bin(c, Bin::Add, base, o);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.raw_buffer_load(c, &[handle, o, u, mask, align]);
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        out
    }

    /// The child pointers of a box node (`w`: its 28 dwords, past 16 zero
    /// unless box32), sorted by distance.
    fn bvh_box(&mut self, w: &[V], ty: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let is16 = self.s.m.cmp(c, pred::EQ, ty, four);
        let zero = self.s.m.f32(0);
        let (inf, ninf) = (
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(f32::NEG_INFINITY.to_bits()),
        );
        let none = self.s.m.i32(INVALID);
        let mut child = [none; 4];
        let mut key = [zero; 4];
        for i in 0..4 {
            // min xyz, max xyz.
            let mut b = [zero; 6];
            for (j, x) in b.iter_mut().enumerate() {
                let wide = self.as_float(w[4 + 6 * i + j]);
                // f16 pairs: minx|miny, minz|maxx, maxy|maxz.
                let half = w[4 + 3 * i + j / 2];
                let half = if j % 2 == 1 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, half, k16)
                } else {
                    half
                };
                let half = self.f16_to_f32(c, half);
                *x = self.s.m.select(c, is16, half, wide);
            }
            let mut nan = self.s.m.bool(false);
            let (mut near, mut far) = (zero, inf);
            for a in 0..3 {
                let dlo = self.s.m.bin(c, Bin::Sub, b[a], ray.origin[a]);
                let dhi = self.s.m.bin(c, Bin::Sub, b[3 + a], ray.origin[a]);
                let inv = ray.inv[a];
                let (mut n, mut x, pos, ordered) = if self.x.mac.bvh_order_box_slabs {
                    let pos = self.s.m.cmp(c, pred::OGE, inv, zero);
                    let dn = self.s.m.select(c, pos, dlo, dhi);
                    let dx = self.s.m.select(c, pos, dhi, dlo);
                    let n = self.s.m.bin(c, Bin::Mul, dn, inv);
                    let x = self.s.m.bin(c, Bin::Mul, dx, inv);
                    (n, x, pos, Some([dn, dx]))
                } else {
                    let tlo = self.s.m.bin(c, Bin::Mul, dlo, inv);
                    let thi = self.s.m.bin(c, Bin::Mul, dhi, inv);
                    let pos = self.s.m.cmp(c, pred::OGE, inv, zero);
                    let n = self.s.m.select(c, pos, tlo, thi);
                    let x = self.s.m.select(c, pos, thi, tlo);
                    (n, x, pos, None)
                };
                // A ray in the plane (0 * inf) is not bounded by it.
                let slabs = [(&mut n, [dlo, dhi], ninf), (&mut x, [dhi, dlo], inf)];
                for (i, (t, d, open)) in slabs.into_iter().enumerate() {
                    let d = ordered.map_or_else(|| self.s.m.select(c, pos, d[0], d[1]), |values| values[i]);
                    let on = self.s.m.cmp(c, pred::OEQ, d, zero);
                    let undefined = self.s.m.cmp(c, pred::UNO, *t, *t);
                    let both = self.s.m.bin(c, Bin::And, on, undefined);
                    *t = self.s.m.select(c, both, open, *t);
                }
                for t in [n, x] {
                    let undefined = self.s.m.cmp(c, pred::UNO, t, t);
                    nan = self.s.m.bin(c, Bin::Or, nan, undefined);
                }
                let more = self.s.m.cmp(c, pred::OGT, n, near);
                near = self.s.m.select(c, more, n, near);
                let less = self.s.m.cmp(c, pred::OLT, x, far);
                far = self.s.m.select(c, less, x, far);
            }
            // A NaN extent bounds nothing.
            let less = self.s.m.cmp(c, pred::OLT, ray.extent, far);
            far = self.s.m.select(c, less, ray.extent, far);
            let within = self.s.m.cmp(c, pred::OLE, near, far);
            let t = self.s.m.bool(true);
            let not_nan = self.s.m.bin(c, Bin::Xor, nan, t);
            let hit = self.s.m.bin(c, Bin::And, within, not_nan);
            child[i] = self.s.m.select(c, hit, w[i], none);
            key[i] = near;
        }
        sort_children(&mut self.s.m, c, child, key, self.x.mac.bvh_sort_keys)
    }

    /// The triangle result of a triangle node (`w`: its 16 dwords).
    fn bvh_triangle(&mut self, w: &[V], ty: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        // The vertices type 0, 1, 2 or 3 tests.
        let is = |l: &mut Self, t: u32| {
            let k = l.s.m.i32(t);
            l.s.m.cmp(c, pred::EQ, ty, k)
        };
        let (t1, t2, t3) = (is(self, 1), is(self, 2), is(self, 3));
        let vertex = |l: &mut Self, v: usize| -> [V; 3] {
            std::array::from_fn(|k| l.as_float(w[3 * v + k]))
        };
        let pick = |l: &mut Self, of: [usize; 4]| -> [V; 3] {
            let vs = of.map(|v| vertex(l, v));
            std::array::from_fn(|k| {
                let x = l.s.m.select(c, t1, vs[1][k], vs[0][k]);
                let x = l.s.m.select(c, t2, vs[2][k], x);
                l.s.m.select(c, t3, vs[3][k], x)
            })
        };
        let p = [
            pick(self, [0, 1, 2, 2]),
            pick(self, [1, 3, 3, 4]),
            pick(self, [2, 2, 4, 0]),
        ];
        // kz: the axis of the largest |direction| (ties to the lower axis),
        // kx and ky the next ones, swapped where the direction along kz is
        // negative (which keeps the winding).
        let abs = |l: &mut Self, x: V| {
            let i = l.as_int(x);
            let m = l.s.m.i32(0x7FFF_FFFF);
            let i = l.s.m.bin(c, Bin::And, i, m);
            l.as_float(i)
        };
        let ad = ray.dir.map(|d| abs(self, d));
        let x_ge_y = self.s.m.cmp(c, pred::OGE, ad[0], ad[1]);
        let x_ge_z = self.s.m.cmp(c, pred::OGE, ad[0], ad[2]);
        let y_ge_z = self.s.m.cmp(c, pred::OGE, ad[1], ad[2]);
        let z0 = self.s.m.bin(c, Bin::And, x_ge_y, x_ge_z);
        let t = self.s.m.bool(true);
        let y_gt_x = self.s.m.bin(c, Bin::Xor, x_ge_y, t);
        let z1 = self.s.m.bin(c, Bin::And, y_gt_x, y_ge_z);
        let by = |l: &mut Self, v: [V; 3], k: [usize; 3]| {
            let x = l.s.m.select(c, z1, v[k[1]], v[k[2]]);
            l.s.m.select(c, z0, v[k[0]], x)
        };
        let dz = by(self, ray.dir, [0, 1, 2]);
        let neg = self.s.m.cmp(c, pred::OLT, dz, zero);
        // (x, y, z) components in the sheared frame's axis order.
        let perm = |l: &mut Self, v: [V; 3]| -> [V; 3] {
            let x = by(l, v, [1, 2, 0]);
            let y = by(l, v, [2, 0, 1]);
            let z = by(l, v, [0, 1, 2]);
            [l.s.m.select(c, neg, y, x), l.s.m.select(c, neg, x, y), z]
        };
        let d = perm(self, ray.dir);
        let one = self.s.m.f32(1.0f32.to_bits());
        let sz = self.s.m.bin(c, Bin::SDiv, one, d[2]);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let sheared = |l: &mut Self, v: [V; 3]| -> [V; 3] {
            let rel: [V; 3] = std::array::from_fn(|k| l.s.m.bin(c, Bin::Sub, v[k], ray.origin[k]));
            let r = perm(l, rel);
            let tx = l.s.m.bin(c, Bin::Mul, sx, r[2]);
            let ty = l.s.m.bin(c, Bin::Mul, sy, r[2]);
            [
                l.s.m.bin(c, Bin::Sub, r[0], tx),
                l.s.m.bin(c, Bin::Sub, r[1], ty),
                l.s.m.bin(c, Bin::Mul, sz, r[2]),
            ]
        };
        let [a, b, cc] = p.map(|v| sheared(self, v));
        let edge = |l: &mut Self, p: [V; 3], q: [V; 3]| {
            let m = l.s.m.bin(c, Bin::Mul, p[0], q[1]);
            let n = l.s.m.bin(c, Bin::Mul, p[1], q[0]);
            l.s.m.bin(c, Bin::Sub, m, n)
        };
        let u = edge(self, cc, b);
        let v = edge(self, a, cc);
        let ww = edge(self, b, a);
        let all = |l: &mut Self, p: u8| {
            let x = l.s.m.cmp(c, p, u, zero);
            let y = l.s.m.cmp(c, p, v, zero);
            let z = l.s.m.cmp(c, p, ww, zero);
            let xy = l.s.m.bin(c, Bin::And, x, y);
            l.s.m.bin(c, Bin::And, xy, z)
        };
        let (ge, le) = (all(self, pred::OGE), all(self, pred::OLE));
        let inside = self.s.m.bin(c, Bin::Or, ge, le);
        let vw = self.s.m.bin(c, Bin::Add, v, ww);
        let det = self.s.m.bin(c, Bin::Add, u, vw);
        let ua = self.s.m.bin(c, Bin::Mul, u, a[2]);
        let vb = self.s.m.bin(c, Bin::Mul, v, b[2]);
        let wc = self.s.m.bin(c, Bin::Mul, ww, cc[2]);
        let uv = self.s.m.bin(c, Bin::Add, ua, vb);
        let tnum = self.s.m.bin(c, Bin::Add, uv, wc);
        // t >= 0: the numerator has the denominator's sign (0 misses).
        let side = |l: &mut Self, p: u8, q: u8| {
            let x = l.s.m.cmp(c, p, det, zero);
            let y = l.s.m.cmp(c, q, tnum, zero);
            l.s.m.bin(c, Bin::And, x, y)
        };
        let (front, back) = (
            side(self, pred::OGT, pred::OGE),
            side(self, pred::OLT, pred::OLE),
        );
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        // Barycentrics as the triangle id's bits for this type pick them.
        let three = self.s.m.i32(3);
        let t3b = self.s.m.bin(c, Bin::And, ty, three);
        let sh = self.s.m.bin(c, Bin::Shl, t3b, three);
        let id = self.s.m.bin(c, Bin::LShr, w[15], sh);
        let bary = [u, v, ww].map(|x| self.as_int(x));
        let nil = self.s.m.i32(0);
        let pickb = |l: &mut Self, at: u32| {
            let k = l.s.m.i32(at);
            let s = l.s.m.bin(c, Bin::LShr, id, k);
            let s = l.s.m.bin(c, Bin::And, s, three);
            let mut x = nil;
            for (j, &bj) in bary.iter().enumerate() {
                let jk = l.s.m.i32(j as u32);
                let is = l.s.m.cmp(c, pred::EQ, s, jk);
                x = l.s.m.select(c, is, bj, x);
            }
            l.s.m.select(c, hit, x, nil)
        };
        let (bi, bj) = (pickb(self, 0), pickb(self, 2));
        let inf = self.s.m.i32(f32::INFINITY.to_bits());
        let onei = self.s.m.i32(1.0f32.to_bits());
        let tn = self.as_int(tnum);
        let dn = self.as_int(det);
        [
            self.s.m.select(c, hit, tn, inf),
            self.s.m.select(c, hit, dn, onei),
            bi,
            bj,
        ]
    }
}

/// `lo | hi << 32` as an `i64`.
fn wide64(l: &mut Lower<'_>, lo: V, hi: V) -> V {
    let c = l.cur;
    let i64t = l.s.m.int(64);
    let lo = l.s.m.cast(c, Cast::ZExt, lo, i64t);
    let hi = l.s.m.cast(c, Cast::ZExt, hi, i64t);
    let k32 = l.s.m.int_const(i64t, 32);
    let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
    l.s.m.bin(c, Bin::Or, lo, hi)
}

fn sort_children(m: &mut Module, c: usize, mut child: [V; 4], mut key: [V; 4], packed: bool) -> [V; 4] {
    let none = m.i32(INVALID);
    if packed {
        // Near starts at +0 and only increases on ordered greater-than.
        // Its bits therefore sort as unsigned, including +infinity. A
        // missing pointer stays last even when its box passed the slab test.
        let word = m.int(32);
        for i in 0..4 {
            let bits = m.cast(c, Cast::Bitcast, key[i], word);
            let miss = m.cmp(c, pred::EQ, child[i], none);
            key[i] = m.select(c, miss, none, bits);
        }
    }
    // Keep the network and strict comparisons for ties. Two misses have
    // identical keys and pointers, so their relative order is unobservable.
    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        let swap = if packed {
            m.cmp(c, pred::IULT, key[b], key[a])
        } else {
            let valid_b = m.cmp(c, pred::NE, child[b], none);
            let closer = m.cmp(c, pred::OLT, key[b], key[a]);
            let move_b = m.bin(c, Bin::And, valid_b, closer);
            let invalid_a = m.cmp(c, pred::EQ, child[a], none);
            m.bin(c, Bin::Or, move_b, invalid_a)
        };
        let (ca, cb) = (child[a], child[b]);
        child[a] = m.select(c, swap, cb, ca);
        child[b] = m.select(c, swap, ca, cb);
        let (ka, kb) = (key[a], key[b]);
        key[a] = m.select(c, swap, kb, ka);
        key[b] = m.select(c, swap, ka, kb);
    }
    child
}

#[test]
fn unsigned_box_keys_preserve_the_reference_network() {
    // Each child can miss or hit at any of five distances. Keep distinct
    // pointers so equal-distance permutations remain observable.
    let distances = [0, 1, 0x0080_0000, 1f32.to_bits(), f32::INFINITY.to_bits()];
    for mut case in 0..6usize.pow(4) {
        let mut expected = [INVALID; 4];
        let mut keys = [0.0; 4];
        for i in 0..4 {
            if let Some(&bits) = distances.get(case % 6) {
                expected[i] = i as u32;
                keys[i] = f32::from_bits(bits);
            }
            case /= 6;
        }
        let mut m = Module::default();
        let c = m.new_block();
        let children = expected.map(|x| m.i32(x));
        let near = keys.map(|x| m.f32(x.to_bits()));
        let actual = sort_children(&mut m, c, children, near, true);
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            if expected[a] == INVALID || (expected[b] != INVALID && keys[b] < keys[a]) {
                expected.swap(a, b);
                keys.swap(a, b);
            }
        }
        assert_eq!(actual.map(|x| m.constant_value(x).unwrap()), expected);
    }
}
