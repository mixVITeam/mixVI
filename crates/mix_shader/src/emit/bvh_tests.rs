//! The BVH intersection emulation (`lower::bvh`): a CPU reference of the
//! box and triangle tests with their edge cases, and synthetic GFX10
//! programs running `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`
//! over random nodes and rays on the host GPU and WARP, compared with the
//! reference word for word. The nodes come from a root SRV whose address
//! the program shifts into the descriptor, or from a pointer in root
//! constants; both are title memory (`Lower::memory`) in such a program.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{self, HwStage, RootType};
use crate::{io, ir, resource, structure};

#[path = "../../../../tests/fixtures/bvh.rs"]
mod fixture;
use fixture::{INVALID, LANES, Ray, Rng, boxes, case, intersect, triangle};

// ---- reference tests ----

/// A box32 node of four boxes (min xyz, max xyz) with children 1..=4.
fn box32(boxes: [[f32; 6]; 4]) -> Vec<u32> {
    let mut w = vec![1, 2, 3, 4];
    w.extend(boxes.iter().flatten().map(|x| x.to_bits()));
    w
}

fn unit(at: f32) -> [f32; 6] {
    [at, -1.0, -1.0, at + 1.0, 1.0, 1.0]
}

/// A box nothing hits (min above max).
const EMPTY: [f32; 6] = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0];

fn along_x() -> Ray {
    Ray::new([0.0; 3], [1.0, 0.0, 0.0], 100.0)
}

#[test]
fn boxes_come_sorted_by_distance_misses_last() {
    let w = box32([unit(30.0), EMPTY, unit(10.0), unit(-5.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [3, 1, INVALID, INVALID]);
    let w = box32([unit(3.0), unit(2.0), unit(1.0), unit(0.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [4, 3, 2, 1]);
}

#[test]
fn equal_distances_keep_the_networks_order() {
    let w = box32([unit(5.0); 4]);
    assert_eq!(boxes(&w, false, &along_x()), [1, 2, 3, 4]);
    // An invalid first child moves, which reorders equal ones.
    let w = box32([EMPTY, unit(5.0), unit(5.0), unit(5.0)]);
    assert_eq!(boxes(&w, false, &along_x()), [3, 2, 4, INVALID]);
    // A box around the origin is at distance 0, as one that starts there.
    let w = box32([unit(0.0), unit(-0.5), EMPTY, EMPTY]);
    assert_eq!(boxes(&w, false, &along_x()), [1, 2, INVALID, INVALID]);
}

#[test]
fn a_ray_parallel_to_a_slab_hits_only_between_its_planes() {
    // Direction 0 along y and z: inverses +-inf.
    for dir in [[1.0, 0.0, 0.0], [1.0, -0.0, -0.0]] {
        let ray = Ray::new([0.0; 3], dir, 100.0);
        let inside = [2.0, -1.0, -1.0, 3.0, 1.0, 1.0];
        let outside = [2.0, 0.5, -1.0, 3.0, 1.0, 1.0];
        // The origin on a plane (0 * inf): conservatively inside.
        let on_min = [2.0, 0.0, -1.0, 3.0, 1.0, 1.0];
        let on_max = [2.0, -1.0, -1.0, 3.0, 1.0, 0.0];
        let w = box32([inside, outside, on_min, on_max]);
        assert_eq!(boxes(&w, false, &ray), [1, 4, 3, INVALID], "{dir:?}");
    }
}

#[test]
fn extent_and_origin_bound_the_interval_inclusively() {
    let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], 10.0);
    let w = box32([unit(10.0), unit(10.5), unit(-1.0), unit(-2.0)]);
    // At the extent: a hit; behind the origin, touching it: a hit at 0.
    assert_eq!(boxes(&w, false, &ray), [3, 1, INVALID, INVALID]);
    let w = box32([unit(-3.0), [0.0; 6], EMPTY, EMPTY]);
    // Entirely behind; a point box at the origin.
    assert_eq!(boxes(&w, false, &ray), [2, INVALID, INVALID, INVALID]);
    // A NaN extent bounds nothing.
    let ray = Ray::new([0.0; 3], [1.0, 0.0, 0.0], f32::NAN);
    let w = box32([unit(1e30), EMPTY, EMPTY, EMPTY]);
    assert_eq!(boxes(&w, false, &ray), [1, INVALID, INVALID, INVALID]);
}

#[test]
fn nan_bounds_miss() {
    let mut nan_min = unit(1.0);
    nan_min[0] = f32::NAN;
    let mut nan_max = unit(2.0);
    nan_max[5] = f32::NAN;
    let w = box32([nan_min, nan_max, unit(3.0), EMPTY]);
    assert_eq!(boxes(&w, false, &along_x()), [3, INVALID, INVALID, INVALID]);
    let mut ray = along_x();
    ray.origin[1] = f32::NAN;
    assert_eq!(boxes(&w, false, &ray), [INVALID; 4]);
}

#[test]
fn box16_holds_halves_in_pairs() {
    // minx|miny, minz|maxx, maxy|maxz; 2.0 = 0x4000, 3.0 = 0x4200,
    // -1.0 = 0xBC00, 1.0 = 0x3C00.
    let b = [0xBC00_4000, 0x4200_BC00, 0x3C00_3C00];
    let mut w = vec![7, 8, 9, 10];
    for k in 0..4 {
        w.extend(if k == 1 { b } else { [0x3C00_3C00, 0x3C00, 0] });
    }
    assert_eq!(intersect(&w, 4, &along_x()), [8, INVALID, INVALID, INVALID]);
}

/// A triangle node of `v` as vertices V0..V2 (type 0), triangle id 9.
fn tri0(v: [[f32; 3]; 3]) -> Vec<u32> {
    let mut w: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
    w.resize(15, 0);
    w.push(9);
    w
}

fn ratio(r: [u32; 4]) -> (f32, f32, f32, f32) {
    let f = r.map(f32::from_bits);
    (f[0] / f[1], f[2] / f[1], f[3] / f[1], f[1])
}

#[test]
fn a_triangle_returns_t_and_barycentrics_over_one_denominator() {
    let ray = Ray::new([0.25, 0.25, -1.0], [0.0, 0.0, 1.0], 100.0);
    let v = [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]];
    let (t, i, j, det) = ratio(triangle(&tri0(v), 0, &ray));
    assert_eq!((t, i, j), (3.0, 0.25, 0.25));
    // The ray runs along (V1 - V0) x (V2 - V0): a back face.
    assert!(det < 0.0);
    let (_, _, _, det) = ratio(triangle(&tri0([v[0], v[2], v[1]]), 0, &ray));
    assert!(det > 0.0);
    // Behind the origin: a miss; no extent test.
    let mut back = ray;
    back.origin[2] = 3.0;
    assert_eq!(
        triangle(&tri0(v), 0, &back),
        [0x7F80_0000, 0x3F80_0000, 0, 0]
    );
    let mut short = ray;
    short.extent = 1.0;
    assert_eq!(ratio(triangle(&tri0(v), 0, &short)).0, 3.0);
}

#[test]
fn parallel_rays_zero_area_and_nan_miss() {
    let miss = [0x7F80_0000, 0x3F80_0000, 0, 0];
    let v = [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]];
    // In the triangle's plane, through it.
    let ray = Ray::new([-1.0, 0.25, 2.0], [1.0, 0.0, 0.0], 100.0);
    assert_eq!(triangle(&tri0(v), 0, &ray), miss);
    let ray = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    // A degenerate triangle whose segment the ray crosses.
    let line = [[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.0, 2.0]];
    assert_eq!(triangle(&tri0(line), 0, &ray), miss);
    let point = [[0.0, 0.0, 2.0]; 3];
    assert_eq!(triangle(&tri0(point), 0, &ray), miss);
    let mut nan = v;
    nan[1][0] = f32::NAN;
    assert_eq!(triangle(&tri0(nan), 0, &ray), miss);
}

#[test]
fn shared_edges_and_vertices_leave_no_gap() {
    // A fan of triangles around the origin's projection: a ray through the
    // shared vertex or along a shared edge hits on both sides of it.
    let ray = Ray::new([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 100.0);
    let hub = [0.0, 0.0, 1.0];
    let rim: Vec<[f32; 3]> = (0..6)
        .map(|k| {
            let a = k as f32 * std::f32::consts::FRAC_PI_3;
            [a.cos(), a.sin(), 1.0]
        })
        .collect();
    let mut hits = 0;
    for k in 0..6 {
        let r = triangle(&tri0([hub, rim[k], rim[(k + 1) % 6]]), 0, &ray);
        hits += usize::from(f32::from_bits(r[0]).is_finite());
    }
    assert_eq!(hits, 6);
    // Random points on the shared diagonal of a quad hit at least one half,
    // and the halves agree where both hit.
    let (p, q) = ([0.3f32, -0.7, 1.0], [-0.9f32, 0.6, 1.3]);
    let (s, t) = ([1.1f32, 0.9, 0.7], [-1.2f32, -0.8, 1.1]);
    let mut rng = Rng(0x1234_5678);
    for _ in 0..10_000 {
        let k = rng.unit();
        let at: [f32; 3] = std::array::from_fn(|i| p[i] + k * (q[i] - p[i]));
        let o = [rng.unit() - 0.5, rng.unit() - 0.5, -2.0];
        let d: [f32; 3] = std::array::from_fn(|i| at[i] - o[i]);
        let ray = Ray::new(o, d, 100.0);
        let one = triangle(&tri0([p, q, s]), 0, &ray);
        let two = triangle(&tri0([q, p, t]), 0, &ray);
        let hit = |r: [u32; 4]| f32::from_bits(r[0]).is_finite();
        assert!(hit(one) || hit(two), "{ray:?}");
    }
}

#[test]
fn the_triangle_id_names_vertices_and_barycentrics() {
    let ray = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    // V0..V4: V1, V3, V2 (type 1) and V2, V4, V0 (type 3) cover the origin.
    let v: [[f32; 3]; 5] = [
        [-1.0, 3.0, 1.0],
        [-1.0, -1.0, 1.0],
        [3.0, -1.0, 1.0],
        [1.0, 3.0, 1.0],
        [-4.0, -4.0, 1.0],
    ];
    let mut w: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
    // Type 1: I from 2, J from 1; type 3: I from 0, J from 3 (undefined).
    w.push((2 | 1 << 2) << 8 | (3 << 2) << 24);
    let r = triangle(&w, 1, &ray);
    let (b1, b2) = (f32::from_bits(r[2]), f32::from_bits(r[3]));
    let plain = {
        let mut p = w.clone();
        p[15] = 9 << 8;
        triangle(&p, 1, &ray)
    };
    assert_eq!((r[0], r[1]), (plain[0], plain[1]));
    assert_eq!((b1.to_bits(), b2.to_bits()), (plain[3], plain[2]));
    let r = triangle(&w, 3, &ray);
    assert!(f32::from_bits(r[0]).is_finite());
    assert_eq!(r[3], 0);
    // Weights sum to the denominator: the first vertex's from source 0.
    let f = r.map(f32::from_bits);
    let i = triangle(
        &{
            let mut p = w.clone();
            p[15] = (1 | 2 << 2) << 24;
            p
        },
        3,
        &ray,
    )
    .map(f32::from_bits);
    assert!((f[2] + i[2] + i[3] - f[1]).abs() <= 1e-5 * f[1].abs());
    // Types 2 and 3 read V4 from byte 48; types 6 and 7 return nothing.
    assert_eq!(intersect(&w, 6, &ray), [INVALID; 4]);
    assert_eq!(intersect(&w, 7, &ray), [INVALID; 4]);
}

#[test]
fn the_denominators_sign_and_ratios_match_moller_trumbore() {
    let mut rng = Rng(42);
    let mut hits = 0;
    for _ in 0..20_000 {
        let v: [[f32; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.unit() * 4.0 - 2.0));
        let o: [f32; 3] = std::array::from_fn(|_| rng.unit() * 4.0 - 2.0);
        let d: [f32; 3] = std::array::from_fn(|_| rng.unit() * 2.0 - 1.0);
        let ray = Ray::new(o, d, 100.0);
        let r = triangle(&tri0(v), 0, &ray);
        // Moller-Trumbore in f64: det = (d x e2) . e1, the hardware's sign.
        let f = |a: [f32; 3]| a.map(f64::from);
        let (v0, v1, v2, o, d) = (f(v[0]), f(v[1]), f(v[2]), f(o), f(d));
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (e1, e2, e3) = (sub(v1, v0), sub(v2, v0), sub(o, v0));
        let (s1, s2) = (cross(d, e2), cross(e3, e1));
        let det = dot(s1, e1);
        let (t, i, j) = (dot(e2, s2) / det, dot(e3, s1) / det, dot(d, s2) / det);
        let inside = i > 1e-4 && j > 1e-4 && i + j < 1.0 - 1e-4 && t > 1e-4 && det.abs() > 1e-3;
        let outside = i < -1e-4 || j < -1e-4 || i + j > 1.0 + 1e-4 || t < -1e-4;
        let ours = ratio(r);
        if inside {
            hits += 1;
            assert!(ours.0.is_finite(), "{v:?} {ray:?}");
            assert_eq!(ours.3 > 0.0, det > 0.0);
            for (a, b) in [(ours.0, t), (ours.1, i), (ours.2, j)] {
                assert!((f64::from(a) - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} {b}");
            }
        } else if outside {
            assert!(!ours.0.is_finite(), "{v:?} {ray:?}");
        }
    }
    assert!(hits > 500, "{hits}");
}

/// xorshift64*.
// ---- the lowering on the GPU ----

fn build(wide: bool, memory: bool) -> HostShader {
    build_with(wide, memory, Default::default())
}

/// [`build`] with the Mac line's settings `mac`.
fn build_with(wide: bool, memory: bool, mac: lower::Mac) -> HostShader {
    let native = fixture::native_program(wide, memory);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    assert_eq!(
        res.descriptors
            .iter()
            .any(|d| matches!(d.source, resource::Source::Built { .. })),
        !memory,
        "the BVH's base traced to the root SRV, or read from the operand"
    );
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        view_marks: lowered.view_marks,
        host_reads: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

fn run_cases(wide: bool, batches: usize, memory: bool) {
    run_cases_with(wide, batches, memory, lower::Mac::default());
}

/// Run the same per-lane node and ray cases with the selected lowering.
fn run_cases_with(wide: bool, batches: usize, memory: bool, mac: lower::Mac) {
    let miss = mac.bvh_miss;
    let shader = build_with(wide, memory, mac);
    // A program with the BVH instruction reads its root SRV as title
    // memory too.
    assert!(shader.memory);
    let mut rng = Rng(if wide { 77 } else { 7 });
    let batches: Vec<Vec<(Vec<u32>, u32, Ray)>> = (0..batches)
        .map(|_| (0..LANES).map(|_| case(&mut rng)).collect())
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Table, 1) => 0,
                (RootType::Constants, 0) if memory => (TITLE >> (32 * u.dword)) as u32,
                (RootType::Descriptor, 0) if !memory => (TITLE >> (32 * u.dword)) as u32,
                _ => panic!("{u:?}"),
            };
        }
        let (mut hits, mut tris) = (0, 0);
        for cases in &batches {
            // Rays, then the nodes, 128 bytes each.
            let nodes = (LANES * 64) as u32;
            let mut data = vec![0u32; LANES * 16 + LANES * 32];
            for (n, (w, ty, ray)) in cases.iter().enumerate() {
                let ptr = (nodes + 128 * n as u32) >> 3 | ty;
                let r = &mut data[16 * n..16 * n + 12];
                r[0] = ptr;
                r[1] = ray.extent.to_bits();
                for k in 0..3 {
                    r[2 + k] = ray.origin[k].to_bits();
                    r[5 + k] = ray.dir[k].to_bits();
                    r[8 + k] = ray.inv[k].to_bits();
                }
                let at = LANES * 16 + 32 * n;
                data[at..at + 28].copy_from_slice(w);
            }
            let roots = vec![
                (0, Root::Constants(ud.clone())),
                (1, Root::View { srv: true, data: page_table(1, 3) }),
                (2, Root::Uav(2 * 4096 / 32)),
            ];
            let views = [
                View::RawUav((LANES * 4) as u32),
                View::Memory(&data),
                View::Pair,
                View::NullPair,
                View::Pair,
            ];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for (n, (w, ty, ray)) in cases.iter().enumerate() {
                let want = if miss { missed(*ty) } else { intersect(w, *ty, ray) };
                let got = &out[0][4 * n..4 * n + 4];
                assert_eq!(got, want, "{label}: type {ty}, {ray:?}, node {w:08x?}");
                match ty {
                    0..=3 => tris += usize::from(f32::from_bits(want[0]).is_finite()),
                    4 | 5 => hits += want.iter().filter(|&&c| c != INVALID).count(),
                    _ => {}
                }
            }
        }
        eprintln!("{label}: equal ({hits} boxes and {tris} triangles hit)");
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

/// What `lower::Mac::bvh_miss` gives for a node behind a pointer of type
/// `ty`: a triangle's miss, else no child.
fn missed(ty: u32) -> [u32; 4] {
    match ty & 7 {
        0..=3 => [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0],
        _ => [INVALID; 4],
    }
}

/// With `Mac::bvh_miss` (`MIX_BVH_MISS`) every node misses, whatever
/// it holds, in both pointer widths and from title memory.
#[test]
fn with_bvh_miss_every_node_misses_on_the_gpu() {
    let miss = || lower::Mac { bvh_miss: true, ..Default::default() };
    run_cases_with(false, 2, false, miss());
    run_cases_with(true, 2, false, miss());
    run_cases_with(false, 2, true, miss());
}

#[test]
fn branching_by_node_type_preserves_intersection_words() {
    let branch = || lower::Mac { bvh_branch_types: true, ..Default::default() };
    run_cases_with(false, 4, false, branch());
    run_cases_with(true, 4, true, branch());
}

#[test]
fn intersections_on_the_gpu_equal_the_reference() {
    run_cases(false, 16, false);
}

#[test]
fn intersections_with_64_bit_pointers_on_the_gpu_equal_the_reference() {
    run_cases(true, 8, false);
}

/// The title address of the rays and nodes in the title-memory runs.
const TITLE: u64 = 0x12_3450_0000;

/// The page table (`emit` "Title memory") for one copy of title memory at
/// [`TITLE`] (under 64 KiB) with its views at heap index `view`, the null
/// pair at `null`.
fn page_table(view: u32, null: u32) -> Vec<u32> {
    let (hi, lo) = ((TITLE >> 32) as u32, TITLE as u32);
    let mut t = vec![0u32; 4096];
    t[(hi << 4 | lo >> 28) as usize] = 1;
    for _ in 0..2 * 4096 {
        t.extend([null, 0]);
    }
    let entry = 4096 + 2 * (4096 + (lo >> 16 & 0xFFF) as usize);
    t[entry..entry + 2].copy_from_slice(&[view, lo]);
    t
}

/// The BVH at a pointer the program has in root constants: nodes (and
/// rays) read through title memory.
#[test]
fn intersections_on_nodes_in_title_memory_equal_the_reference() {
    run_cases(false, 4, true);
    run_cases(true, 4, true);
}

/// A box32 node in the last 64 bytes of a 64 KiB page has its last 48
/// bytes in the next page, here another copy's: lanes whose node crosses
/// look its tail up again (`Lower::raw_load_past`), the others read theirs
/// through their node's first lookup; both equal the reference.
#[test]
fn box32_nodes_across_a_page_boundary_equal_the_reference() {
    let shader = build(false, true);
    let mut rng = Rng(17);
    let cases: Vec<(Vec<u32>, u32, Ray)> = std::iter::repeat_with(|| case(&mut rng))
        .filter(|c| c.1 == 5)
        .take(LANES)
        .collect();
    // Copy A holds the page at TITLE: the rays, the even lanes' nodes, and
    // in its last 64 bytes the odd lanes' one node (lane 1's), whose tail
    // copy B holds, the next page.
    let (nodes, across) = (LANES * 64, 0x1_0000 - 64);
    let shared = &cases[1].0;
    let mut a = vec![0u32; 0x1_0000 / 4];
    a[across / 4..].copy_from_slice(&shared[..16]);
    let b = shared[16..28].to_vec();
    for (n, (w, _, ray)) in cases.iter().enumerate() {
        let node = if n % 2 == 1 { across } else { nodes + 128 * n };
        let r = &mut a[16 * n..16 * n + 12];
        r[0] = (node >> 3 | 5) as u32;
        r[1] = ray.extent.to_bits();
        for k in 0..3 {
            r[2 + k] = ray.origin[k].to_bits();
            r[5 + k] = ray.dir[k].to_bits();
            r[8 + k] = ray.inv[k].to_bits();
        }
        if n % 2 == 0 {
            a[node / 4..node / 4 + 28].copy_from_slice(w);
        }
    }
    // The next page's entry names copy B's views (heap index 5).
    let mut table = page_table(1, 3);
    let next = TITLE as u32 + 0x1_0000;
    let entry = 4096 + 2 * (4096 + (next >> 16 & 0xFFF) as usize);
    table[entry..entry + 2].copy_from_slice(&[5, next]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match (u.root, u.slot) {
                (RootType::Table, 1) => 0,
                (RootType::Constants, 0) => (TITLE >> (32 * u.dword)) as u32,
                _ => panic!("{u:?}"),
            };
        }
        let views = [
            View::RawUav((LANES * 4) as u32),
            View::Memory(&a),
            View::Pair,
            View::NullPair,
            View::Pair,
            View::Memory(&b),
            View::Pair,
        ];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(ud)),
                        (
                            1,
                            Root::View {
                                srv: true,
                                data: table.clone(),
                            },
                        ),
                        (2, Root::Uav(2 * 4096 / 32)),
                    ],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        for (n, (w, _, ray)) in cases.iter().enumerate() {
            let node = if n % 2 == 1 { shared } else { w };
            let want = intersect(node, 5, ray);
            let got = &out[0][4 * n..4 * n + 4];
            assert_eq!(got, want, "{label}: lane {n}, {ray:?}, node {node:08x?}");
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}
