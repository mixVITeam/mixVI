//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (MIX_METAL_DLL, WINEDLLPATH, MIX_MSC_LIB; the Wine test runner sets
//! them when the bridge is built). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use mix_shader::native;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

#[path = "../../../../tests/fixtures/bvh.rs"]
mod bvh_fixture;

fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (MIX_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// `MIX_METAL_MERGE_CLEARS`: the clears a segment defers become one render
/// pass, so one pass has to carry several colour attachments, each with its own
/// layer, load/store actions and clear colour. This is the word layout that
/// merge emits, and it needs no bridge.
#[test]
fn one_render_pass_carries_a_clear_per_colour_attachment() {
    let clear = |texture: u64, slice: u16, colour: [f32; 4]| {
        (stream::Attachment { texture, level: 0, slice, load: 1, store: 0 }, colour)
    };
    let colours = [[1.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 1.0], [0.0, 0.0, 3.0, 0.5]];
    let attachments: Vec<_> = colours
        .iter()
        .enumerate()
        .map(|(i, &c)| clear(100 + i as u64, i as u16, c))
        .collect();
    let mut s = Stream::default();
    s.pass(&attachments, None, None, (1920, 1080), 1, 1);
    s.end_pass();
    let words = s.words();
    const HEADER: usize = 1;
    const PER_ATTACHMENT: usize = 5;
    assert_eq!(words[0] & 0xffff, 5, "one Pass command, the clear-only kind");
    assert_eq!((words[0] >> 16) as usize, HEADER + 52, "its 52 operands");
    assert_eq!(words.len(), 1 + 52 + 1, "one Pass and one EndPass for three clears");
    for (i, &colour) in colours.iter().enumerate() {
        let a = &words[HEADER + PER_ATTACHMENT * i..][..PER_ATTACHMENT];
        assert_eq!(a[0], 100 + i as u64, "attachment {i}'s own texture");
        // `Attachment::place`: the level in the low half, the slice in the high
        // one, which is how the bridge decodes it (`metal-bridge.sh`, `c[1] >>
        // 16 & 0xffff`).
        assert_eq!(a[1] & 0xffff, 0, "attachment {i}'s own level");
        assert_eq!(a[1] >> 16 & 0xffff, i as u64, "its own slice");
        assert_eq!(a[2], 1, "clear, and store: what the flush asked for");
        let pair = |x: f32, y: f32| u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32;
        assert_eq!(a[3], pair(colour[0], colour[1]), "attachment {i}'s own colour");
        assert_eq!(a[4], pair(colour[2], colour[3]));
    }
    assert_eq!(words[1 + 52] & 0xffff, 6, "then the EndPass");
    // The last attachment is not one of the clear's: the record stops there.
    let fourth = HEADER + PER_ATTACHMENT * 3;
    assert_eq!(words[fourth], 0, "a pass with three attachments names no fourth");
}

/// `MIX_METAL_DEAD_STORES`: the rule rewrites an attachment's actions by
/// word index before the stream is sealed, so the index it computes has to be
/// the word `Stream::pass` wrote that attachment's actions into. This is that
/// layout, and it needs no bridge.
#[test]
fn the_dead_store_rule_names_the_word_each_attachment_actions_are_in() {
    use crate::dead_store::{color_actions, depth_actions, stencil_actions, NO_STORE, STORE};
    let colour = |texture: u64, load: u8| (stream::Attachment { texture, level: 0, slice: 0, load, store: STORE }, [0.0; 4]);
    let colours = [colour(200, 0), colour(201, 1)];
    let depth = stream::Attachment { texture: 300, level: 0, slice: 0, load: 1, store: STORE };
    let stencil = stream::Attachment { texture: 300, level: 0, slice: 0, load: 0, store: STORE };
    let mut s = Stream::default();
    let at = s.pass(&colours, Some((depth, 0.25)), Some((stencil, 0x5a)), (64, 64), 1, 1);
    assert_eq!(at, 0, "the first command of a fresh stream");
    s.end_pass();
    let words = s.words();
    // What the bridge reads (`tools/macos/metal-bridge.sh`, `loads[3]` and
    // `stores[2]`) is the low byte and the second byte of each of these.
    for (i, (a, _)) in colours.iter().enumerate() {
        let actions = words[color_actions(at, i)];
        assert_eq!(actions & 0xff, u64::from(a.load), "colour attachment {i}'s load action");
        assert_eq!(actions >> 8 & 0xff, u64::from(a.store), "and its store action");
    }
    assert_eq!(words[depth_actions(at)] & 0xff, 1, "the depth attachment's clear");
    assert_eq!(words[depth_actions(at)] >> 8 & 0xff, u64::from(depth.store));
    assert_eq!(words[stencil_actions(at)] & 0xff, 0, "the stencil attachment's load");
    assert_eq!(words[stencil_actions(at)] >> 8 & 0xff, u64::from(stencil.store));
    // A rewrite is a rewrite of that attachment's actions and nothing else.
    let before = words.to_vec();
    s.patch_word(color_actions(at, 1), 1u64 | u64::from(NO_STORE) << 8);
    let after = s.words();
    let changed: Vec<usize> = (0..before.len()).filter(|&i| before[i] != after[i]).collect();
    assert_eq!(changed, vec![color_actions(at, 1)], "one word, the second colour attachment's");
    assert_eq!(after[color_actions(at, 1)] >> 8 & 0xff, u64::from(NO_STORE));
    assert_eq!(after[color_actions(at, 0)], before[color_actions(at, 0)]);
    assert_eq!(after[depth_actions(at)], before[depth_actions(at)]);
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
struct Memory {
    at: *mut u8,
    len: usize,
}

impl Memory {
    fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    // The pages are the GPU's: its writes and the test's reads never
    // overlap in time, so one shape serves both.
    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

/// Both lowerings run mixed triangle, box and miss lanes through the
/// production Metal converter and title-memory page table.
#[test]
fn bvh_node_type_branches_match_the_cpu_reference_on_metal() {
    use bvh_fixture::{LANES, Rng, case, intersect, native_program};
    use mix_shader::Container;
    use mix_shader::emit::{self, Options, root::{ParamKind, Visibility, with_root_signature}};
    use native::RootType;

    let Some(m) = bridge("bvh_node_type_branches_match_the_cpu_reference_on_metal") else { return };
    let _pages = pages::pages_held();
    let timing = crate::switch::on("MIX_BVH_FIXTURE_TIMING");
    let boxes_only = timing && crate::switch::on("MIX_BVH_FIXTURE_BOXES");
    let triangles_only = timing && crate::switch::on("MIX_BVH_FIXTURE_TRIANGLES");
    assert!(!(boxes_only && triangles_only));
    let groups = if timing { 256u32 } else { 1 };
    let rays = groups as usize * LANES;
    let page = 1 << 16;
    let head_bytes = (rays * (16 + 32) * 4).next_multiple_of(page) + page;
    let input = Memory::new(head_bytes + page);
    let output = Memory::new((rays * 16).next_multiple_of(1 << 16));
    let base = input.at as usize;
    let ranges = [(base, head_bytes), (base + head_bytes, page), (output.at as usize, output.len)];
    for (address, bytes) in ranges {
        pages::name_buffer(address as u64, bytes as u64);
        memory::wrap(address, bytes);
    }
    let src = memory::translate(input.at as u64, head_bytes as u64).expect("ray memory");
    let tail = memory::translate((base + head_bytes) as u64, page as u64).expect("box tail page");
    let dst = memory::translate(output.at as u64, output.len as u64).expect("output memory");
    assert!(src.id.is_some() && dst.id.is_some(), "both wraps must be in the page table");
    assert!(tail.id.is_some() && src.id != tail.id, "the box tail must use a separate page view");
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("view heap");
    let (table, addresses) = heap.memory().expect("page table");
    let uav = (heap.pair_index(dst.id).unwrap() + 1) * 32;
    let base = input.at as u64;
    for (wide, memory_operand) in [(false, false), (true, true)] {
        let mut native = native_program(wide, memory_operand);
        if timing {
            let native::StageIo::Cs(io) = &mut native.io else { unreachable!() };
            io.rsrc2 |= 1 << 7; // Group X follows the three user SGPRs, in s3.
            let global_thread = [
                0x7e30_0203u32, // v_mov_b32 v24, s3
                0x3430_3088,    // v_lshlrev_b32 v24, 8, v24
                0x4a00_0118,    // v_add_nc_u32 v0, v24, v0
            ];
            native.code.splice(..0, global_thread.into_iter().flat_map(u32::to_le_bytes));
        }
        let program = mix_shader::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let structured = mix_shader::structure::structure(&program).unwrap();
        let resources = mix_shader::resource::track(&program, &native.layout, native.stage, Some(&structured)).unwrap();
        let io = mix_shader::io::raise(&program, &native).unwrap();
        if timing {
            assert!(io.inputs.iter().any(|(_, input)| matches!(input, mix_shader::io::Input::GroupId(0))));
        }
        let mut rng = Rng(if wide { 77 } else { 7 });
        let mut expected = Vec::with_capacity(rays);
        let mut types = [false; 8];
        let mut crossed = false;
        let cases = std::iter::repeat_with(|| case(&mut rng)).filter(|(_, ty, _)| {
            (!boxes_only || matches!(ty, 4 | 5)) && (!triangles_only || *ty < 4)
        });
        for (lane, (node, ty, ray)) in cases.take(rays).enumerate() {
            let at = if ty == 5 && !crossed {
                crossed = true;
                (head_bytes - 64) / 4
            } else {
                rays * 16 + 32 * lane
            };
            let data = input.words();
            let ray_words = &mut data[lane * 16..lane * 16 + 13];
            ray_words[0] = ((at * 4) as u32 >> 3) | ty;
            ray_words[1] = ray.extent.to_bits();
            for (words, values) in ray_words[2..11].as_chunks_mut::<3>().0.iter_mut().zip([ray.origin, ray.dir, ray.inv]) {
                words.copy_from_slice(&values.map(f32::to_bits));
            }
            ray_words[11..13].fill(0); // high pointer word and padding
            data[at..at + node.len()].copy_from_slice(&node);
            expected.push(intersect(&node, ty, &ray));
            types[ty as usize] = true;
        }
        let expected_types = if boxes_only {
            [false, false, false, false, true, true, false, false]
        } else if triangles_only {
            [true, true, true, true, false, false, false, false]
        } else {
            [true; 8]
        };
        assert_eq!(types, expected_types);
        assert_eq!(crossed, !triangles_only);
        let mut baseline_dxil = Vec::new();
        let mut timed_pipelines = Vec::new();
        let variants = [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, false, false),
            (true, true, false, false),
            (false, false, true, false),
            (false, false, false, true),
        ];
        for (bvh_branch_types, bvh_order_box_slabs, bvh_single_tail_load, bvh_sort_keys) in variants {
            let shader = emit::emit_with(
                &Container { parts: Vec::new() }, &native, &program, &structured, &io, &resources,
                Options { host_wave32: true, bvh_branch_types, bvh_order_box_slabs, bvh_single_tail_load, bvh_sort_keys, ..Options::default() },
            ).expect("translate BVH ray program");
            if bvh_branch_types || bvh_order_box_slabs || bvh_single_tail_load || bvh_sort_keys {
                assert_ne!(shader.dxil, baseline_dxil, "the variant must change the translated shader");
            } else {
                baseline_dxil.clone_from(&shader.dxil);
            }
            let layout = crate::pipeline::layout::layout(&[(&shader, Visibility::All)], true, true);
            let bindings = &layout.stages[0];
            assert!(shader.memory);
            let mut values = vec![0; shader.user_data_dwords() as usize];
            for u in &shader.user_data {
                values[u.index as usize] = match (u.root, u.slot, u.dword) {
                    (RootType::Table, 1, 0) => uav,
                    (RootType::Constants | RootType::Descriptor, 0, 0 | 1) => (base >> (32 * u.dword)) as u32,
                    (RootType::Descriptor, 0, emit::ROOT_SRV_VIEW) => heap.pair_index(src.id).unwrap(),
                    (RootType::Descriptor, 0, emit::ROOT_VIEW_OFFSET) => src.wrap_offset as u32,
                    _ => panic!("unexpected binding {u:?}"),
                };
            }
            let mut arguments = Vec::new();
            for (i, param) in layout.root.params.iter().enumerate() {
                let index = Some(i as u32);
                match param.kind {
                    ParamKind::Constants { dwords } => {
                        assert_eq!(dwords as usize, values.len());
                        arguments.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                    }
                    _ => {
                        let gpu = if index == bindings.memory {
                            table
                        } else if index == bindings.memory_dirty {
                            pages::bitmap().expect("page bitmap")
                        } else if index == bindings.view_addresses {
                            addresses
                        } else if bindings.root_srvs.contains(&(0, i as u32)) {
                            src.gpu
                        } else {
                            panic!("unexpected root parameter {param:?}");
                        };
                        arguments.resize(arguments.len().next_multiple_of(8), 0);
                        arguments.extend(gpu.to_le_bytes());
                    }
                }
            }
            let container = with_root_signature(&shader.dxil, &layout.root.serialize()).unwrap();
            let pipeline = m.compute_pipeline(&container).expect("convert BVH ray program");
            assert_eq!(pipeline.threads, [LANES as u64, 1, 1]);
            let words = &mut output.words()[..4 * rays];
            words.fill(0xdeadbeef);
            let mut stream = Stream::default();
            stream.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [groups, 1, 1]);
            let serial = m.submit(&mut stream).expect("submit BVH ray program");
            assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0);
            for (lane, (got, want)) in words.as_chunks::<4>().0.iter().zip(&expected).enumerate() {
                assert_eq!(got, want, "wide={wide} branches={bvh_branch_types} ordered_slabs={bvh_order_box_slabs} single_tail_load={bvh_single_tail_load} sort_keys={bvh_sort_keys} lane={lane}");
            }
            if timing {
                wait_for_bvh_timing(m, serial);
                timed_pipelines.push(((bvh_branch_types, bvh_order_box_slabs, bvh_single_tail_load, bvh_sort_keys), pipeline, arguments));
            } else {
                m.release(pipeline.handle);
            }
        }
        if timing {
            println!("BVH timing workload: wide={wide} boxes_only={boxes_only} rays={rays} triangles_only={triangles_only}");
            time_bvh_dispatches(m, heap.handle(), groups, timed_pipelines);
        }
    }
    drop(heap);
    for (address, bytes) in ranges {
        memory::unwrap(address, bytes);
        pages::buffer_released(address as u64, bytes as u64);
    }
}

type TimedBvhPipeline = ((bool, bool, bool, bool), ComputePipeline, Vec<u8>);

/// Timing mode runs each verified shader in every position of the sampling
/// order. The completion callback records GPU time before publishing its serial.
fn time_bvh_dispatches(
    m: &Metal,
    heap: Handle,
    groups: u32,
    pipelines: Vec<TimedBvhPipeline>,
) {
    const ROUNDS: usize = 16;
    const DISPATCHES: u64 = 16;
    let mut samples = vec![Vec::with_capacity(ROUNDS); pipelines.len()];
    let errors = m.errors();
    for round in 0..ROUNDS {
        for offset in 0..pipelines.len() {
            let i = (round + offset) % pipelines.len();
            let (_, pipeline, arguments) = &pipelines[i];
            let mut stream = Stream::default();
            for dispatch in 0..DISPATCHES {
                if dispatch != 0 {
                    stream.barrier(); // These dispatches write the same UAV range.
                }
                stream.dispatch(pipeline.handle, pipeline.threads, (heap, 0), arguments, [groups, 1, 1]);
            }
            let initial = GPU_NS.load(Ordering::Relaxed);
            let serial = m.submit(&mut stream).expect("submit BVH timing dispatch");
            assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
            wait_for_bvh_timing(m, serial);
            let elapsed = GPU_NS.load(Ordering::Relaxed) - initial;
            assert_ne!(elapsed, 0, "expected a GPU timestamp for the dispatch");
            samples[i].push(elapsed / DISPATCHES);
        }
    }
    assert_eq!(m.errors(), errors);
    for (((branches, slabs, single_tail, sort_keys), pipeline, _), mut values) in pipelines.into_iter().zip(samples) {
        values.sort_unstable();
        let median = (values[ROUNDS / 2 - 1] + values[ROUNDS / 2]) / 2;
        println!("BVH timing result: branches={branches} ordered_slabs={slabs} single_tail_load={single_tail} sort_keys={sort_keys} dispatches_per_batch={DISPATCHES} median_ns={median} samples={values:?}");
        m.release(pipeline.handle);
    }
}

fn wait_for_bvh_timing(m: &Metal, serial: u64) {
    let started = Instant::now();
    while m.completed() < serial {
        assert!(started.elapsed() < Duration::from_secs(5), "GPU timing callback did not complete");
        std::thread::yield_now();
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// A sweep's eviction (`memory::evict_idle`) takes a wrap nothing has reached
/// for its age out of the page tables and the GPU's residency set, and the
/// next submission that reaches it names its pages and puts it back first. A
/// wrap whose pages a registered title buffer or a live window still names is
/// never unnamed: the table says a shader can read those pages at any moment.
#[test]
fn a_wrap_nothing_reaches_is_unnamed_by_a_sweep_and_named_again_by_the_next_submit() {
    let name = "a_wrap_nothing_reaches_is_unnamed_by_a_sweep_and_named_again_by_the_next_submit";
    let Some(m) = bridge(name) else { return };
    let _held = memory::counting_tests();
    let memory = Memory::new(1 << 16);
    let (at, len) = (memory.at as usize, memory.len as u64);
    pages::name_buffer(at as u64, len);
    memory::wrap(at, memory.len);
    let place = memory::translate(at as u64, 4).expect("wrapped");
    assert!(pages::named_at(at as u64 + 0x100), "a title buffer names its pages");
    // A recorded segment or a submission in flight names it: it stays.
    let pinned: std::collections::HashSet<Handle> = [place.handle].into_iter().collect();
    memory::evict_idle(1_000, m, 100, &pinned);
    assert!(pages::named_at(at as u64 + 0x100), "pinned: never unnamed");
    // A registered title buffer still names its pages, so the sweep leaves it
    // named however idle it looks: a shader may compute an address there, and
    // nothing names an evicted wrap again while its buffer stays registered.
    let (_, _, renamed, _) = memory::eviction_counts();
    let (wraps, bytes) = memory::evict_idle(1_000, m, 100, &pinned_except(place.handle));
    assert_eq!((wraps, bytes), (0, 0), "a page a registered buffer names is never unnamed");
    assert!(pages::named_at(at as u64 + 0x100), "still named: the buffer keeps its pages");
    // Once the buffer is released, nothing covers it: the wrap goes. Every
    // other backing is pinned: it is the process's, and other tests use it.
    pages::buffer_released(at as u64, len);
    let (wraps, bytes) = memory::evict_idle(1_000, m, 100, &pinned_except(place.handle));
    assert!(wraps >= 1 && bytes >= len, "the wrap went: {wraps} wraps, {bytes} bytes");
    assert!(!pages::named_at(at as u64 + 0x100), "unnamed: its pages read missing");
    // Reached again: named again, and back in the residency set, before the
    // submission that reaches it.
    let back_in = crate::metal_residency::counts().3;
    let again = memory::translate(at as u64, 4).expect("still wrapped");
    assert_eq!(again.wrap_id, place.wrap_id, "the same wrap");
    assert!(again.id.is_some(), "a fresh pair id");
    assert!(memory::eviction_counts().2 > renamed, "counted as named again");
    assert!(crate::metal_residency::counts().3 > back_in, "and put back in the residency set");
    // The GPU still reads the wrap the tables name again.
    let mut s = Stream::default();
    s.fill(again.handle, 0, 0x100, 0x3c);
    s.barrier();
    s.copy((again.handle, 0), (again.handle, 0x2000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert!(memory.bytes()[0x2000..0x2100].iter().all(|&x| x == 0x3c), "the wrap named again is the GPU's");
    assert_eq!(m.errors(), 0, "no command buffer failed");
    pages::buffer_released(at as u64, len);
    memory::unwrap(at, 0);
}

/// A wrap a live page window still names is never unnamed by a sweep: the
/// window keeps the pages covered, and `name_holding`'s covered-page fast path
/// never names an evicted wrap again. Once the window ages out the pages are
/// uncovered and the wrap is the sweep's on the next pass.
#[test]
fn a_wrap_a_live_page_window_names_is_never_unnamed_until_the_window_ages_out() {
    let name = "a_wrap_a_live_page_window_names_is_never_unnamed_until_the_window_ages_out";
    let Some(m) = bridge(name) else { return };
    let _held = memory::counting_tests();
    let _pages = pages::pages_held();
    let memory = Memory::new(1 << 16);
    let (at, len) = (memory.at as usize, memory.len as u64);
    // A root address outside every registered buffer makes a window over its
    // page, the way a mirrored descriptor does.
    pages::name_holding(at as u64 + 0x100, 4);
    memory::wrap(at, memory.len);
    let place = memory::translate(at as u64, 4).expect("wrapped");
    assert!(pages::named_at(at as u64 + 0x100), "the window names the page");
    // Idle for a hundred frames: the window is live, so the wrap stays named
    // however old it looks. Every other backing is pinned.
    let (wraps, bytes) = memory::evict_idle(1_000, m, 100, &pinned_except(place.handle));
    assert_eq!((wraps, bytes), (0, 0), "a page a live window names is never unnamed");
    assert!(pages::named_at(at as u64 + 0x100), "still named: the window keeps its page");
    // Once nothing has named the address in the window for its age, the
    // window goes, and with it the page's cover: the wrap is the sweep's now.
    assert!(pages::age(2_000, 100) >= 1, "the window aged out");
    let (wraps, bytes) = memory::evict_idle(2_000, m, 100, &pinned_except(place.handle));
    assert!(wraps >= 1 && bytes >= len, "the wrap went once the window did");
    assert!(!pages::named_at(at as u64 + 0x100), "unnamed: its pages read missing");
    memory::unwrap(at, 0);
}

/// Every backing but `mine` pinned: a test's sweep looks at its own wrap only,
/// never the ones other tests are using in the same process.
fn pinned_except(mine: Handle) -> std::collections::HashSet<Handle> {
    budget::candidates(&|_| false).into_iter().map(|c| c.handle).filter(|&h| h != mine).collect()
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

#[test]
fn a_rejected_render_command_does_not_drop_later_work() {
    let Some(m) = bridge("a_rejected_render_command_does_not_drop_later_work") else { return };
    let draw_outside_pass = [super::stream::Kind::Draw as u64 | (6 << 16), 3, 0, 3, 1, 0];
    assert_eq!(m.submit_words(&draw_outside_pass), Err(0));
    let memory = Memory::new(1 << 16);
    let wrap = m.wrap(memory.at, memory.len).unwrap();
    let mut stream = Stream::default();
    stream.fill(wrap.handle, 0, 64, 0x4c);
    let serial = m.submit(&mut stream).expect("the next stream should still submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(&memory.bytes()[..64], &[0x4c; 64]);
    m.release(wrap.handle);
}

/// binding-test.hlsl: Mix's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(mix_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

fn lane_fixture_program(words: &[u32], wave64: bool, threads: [u32; 3]) -> mix_shader::NativeProgram {
    use mix_shader::native::{ComputeIo, StageIo};
    use mix_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0,
            lower_bound: 0, stride: 0, dwords: 4, user_data: 0, slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: (1 << 1) | (1 << 11), threads }),
        code: words.iter().copied().flat_map(u32::to_le_bytes).collect(),
    }
}

#[test]
fn nan_safe_float_extrema_survive_the_metal_converter() {
    use mix_shader::Container;
    use mix_shader::emit::{self, Options, root::{Visibility, with_root_signature}};

    let Some(m) = bridge("nan_safe_float_extrema_survive_the_metal_converter") else { return };
    let extrema = [
        0xd50f0004, 0x00020501, // v4 = min(a, b)
        0xd5100005, 0x00020501, // v5 = max(a, b)
        0xd5038006, 0x00010101, // v6 = clamp(a + 0)
        0xd5570007, 0x040e0501, // v7 = med3(a, b, third)
    ];
    let words = [
        0xbe840300, 0xbe850380, 0xf4080202, 0xfa000000, // raw UAV descriptor in s[8:11]
        0x34200086, // v16 = local_x * 64
        0xe0381000, 0x80020110, 0xbf8c3f70, // a, b, third, padding -> v1..v4
    ].into_iter().chain(extrema).chain([
        0xe0781010, 0x80020410, // store the results at offset 16
        0x10020701, // a = a * third, producing NaN from zero times infinity
        0xe0701030, 0x80020110, // store the product's bits at offset 48
    ]).chain(extrema).chain([
        0xe0781020, 0x80020410, 0xbf810000, // store the second set of results at offset 32
    ]).collect::<Vec<_>>();
    let native = lane_fixture_program(&words, false, [10, 1, 1]);
    let program = mix_shader::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let structured = mix_shader::structure::structure(&program).unwrap();
    let resources = mix_shader::resource::track(&program, &native.layout, native.stage, Some(&structured)).unwrap();
    let io = mix_shader::io::raise(&program, &native).unwrap();
    let heap = Memory::new(1 << 16);
    let data = Memory::new(1 << 16);
    let wh = m.wrap(heap.at, heap.len).unwrap();
    let wd = m.wrap(data.at, data.len).unwrap();
    // SAFETY: the heap slot points to the live, wrapped input and output buffer.
    unsafe { heap.at.cast::<Entry>().write(Entry { gpu: wd.gpu, view: 0, metadata: 640 }) };
    let negative_nan = f32::from_bits(0xffc0_0001);
    let signaling_nan = f32::from_bits(0x7f80_0001);
    let cases = [
        ([f32::NAN, 0.75, 0.25], [0.75, 0.75, 0.0, 0.25]),
        ([0.75, negative_nan, 0.25], [0.75, 0.75, 0.75, 0.25]),
        ([0.75, 0.25, signaling_nan], [0.25, 0.75, 0.75, 0.25]),
        ([signaling_nan, negative_nan, 0.25], [f32::NAN, f32::NAN, 0.0, 0.25]),
        ([f32::INFINITY, 0.25, 0.75], [0.25, f32::INFINITY, 1.0, 0.75]),
        ([f32::NEG_INFINITY, 0.25, 0.75], [f32::NEG_INFINITY, 0.25, 0.0, 0.25]),
        ([-0.0, 0.0, 0.75], [-0.0, 0.0, 0.0, 0.0]),
        ([1.25, -0.25, 0.75], [-0.25, 1.25, 1.0, 0.75]),
        ([f32::INFINITY, 0.25, 0.0], [0.25, f32::INFINITY, 1.0, 0.25]),
        ([0.0, 0.75, f32::NEG_INFINITY], [0.0, 0.75, 0.0, 0.0]),
    ];
    let mut baseline = Vec::new();
    for nan_safe_minmax in [false, true] {
        let shader = emit::emit_with(
            &Container { parts: Vec::new() }, &native, &program, &structured, &io, &resources,
            Options { host_wave32: true, nan_safe_minmax, ..Options::default() },
        ).expect("translate float extrema");
        if nan_safe_minmax {
            assert_ne!(shader.dxil, baseline, "the switch must alter this translation");
        } else {
            baseline.clone_from(&shader.dxil);
        }
        let layout = crate::pipeline::layout::layout(&[(&shader, Visibility::All)], true, true);
        let container = with_root_signature(&shader.dxil, &layout.root.serialize()).unwrap();
        let pipeline = m.compute_pipeline(&container).expect("convert float extrema");
        assert_eq!(pipeline.threads, [10, 1, 1]);
        for (lane, (inputs, _)) in cases.iter().enumerate() {
            let row = &mut data.words()[lane * 16..][..16];
            row[..3].copy_from_slice(&inputs.map(f32::to_bits));
            row[3..].fill(0xdead_beef);
        }
        let mut stream = Stream::default();
        stream.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &[0; 16], [1, 1, 1]);
        let errors = m.errors();
        let serial = m.submit(&mut stream).expect("submit float extrema");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        m.release(pipeline.handle);
        let check = |lane: usize, actual: &[u32], expected: [f32; 4], produced: bool| {
            let matches = actual.iter().zip(expected).all(|(&bits, value)| {
                if value.is_nan() { f32::from_bits(bits).is_nan() } else { bits == value.to_bits() }
            });
            if !matches {
                println!("nan_safe_minmax={nan_safe_minmax} lane={lane} produced={produced}: actual={actual:08x?}, expected={:08x?}", expected.map(f32::to_bits));
            }
            if nan_safe_minmax || (!produced && lane >= 4) {
                assert!(matches, "unexpected float extrema in lane {lane}");
            }
        };
        for (lane, (_, expected)) in cases.iter().enumerate() {
            check(lane, &data.words()[lane * 16 + 4..][..4], *expected, false);
        }
        for (lane, expected) in [(8, [0.25, 0.25, 0.0, 0.0]), (9, [0.75, 0.75, 0.0, f32::NEG_INFINITY])] {
            let data = &data.words()[lane * 16..][..16];
            assert!(f32::from_bits(data[12]).is_nan(), "zero times infinity in lane {lane}");
            check(lane, &data[8..12], expected, true);
        }
    }
    m.flush_archives();
    for handle in [wh.handle, wd.handle] {
        m.release(handle);
    }
}

/// Wave32 byte-addressed neighbor reads and a cross-row read after EXEC
/// widens, compiled by the recompiler and run by the Metal bridge.
#[test]
fn wave32_shadow_neighbor_reads_on_metal() {
    use mix_shader::emit::{self, Options, root::{Visibility, with_root_signature}};
    use mix_shader::Container;

    let Some(m) = bridge("wave32_shadow_neighbor_reads_on_metal") else { return };
    let words: [u32; 41] = [
        0xbe840300, 0xbe850380, 0xf4080a02, 0xfa000000, // load the raw output descriptor
        0xd7460000, 0x04010501, // v0 = (local_y << 2) + local_x
        0x4a0400ff, 0x00003000, // v2 = 0x3000 + lane
        0x4a0600ff, 0xbeef0000, 0x4a0800ff, 0xcafe0000, // v3/v4 = distinct sentinels
        0x4a020088, 0x34020282, 0x4a0202ff, 0x00000103, // byte selector: (lane + 8) * 4 + 0x103
        0x7d880090, 0xbe943c6a, 0xbf880003, // restrict EXEC to lanes 0..15
        0xdacc0000, 0x03000201, 0xbf8cc07f, 0xbefe0314, // ds_bpermute_b32 v3, v1, v2; restore
        0xbe8603ff, 0x76543210, 0xbe8703ff, 0xfedcba98, // preserve the index within each row
        0x7d880090, 0xbe943c6a, 0xbf880006, // narrow EXEC again and take the branch
        0xbe8e037e, 0xbefe03c1, // save and reopen EXEC inside the branch
        0xd7780005, 0x001c0d02, // v_permlanex16_b32 v5, v2, s6, s7 (read the other row)
        0xbefe030e, 0x7e080305, 0xbefe0314, // v4 keeps the result for lanes 0..15 only
        0x34200083, 0xe0741000, 0x800a0310, 0xbf810000, // store both results for every lane
    ];
    let native = lane_fixture_program(&words, false, [4, 8, 1]);
    let p = mix_shader::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = mix_shader::structure::structure(&p).unwrap();
    let res = mix_shader::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = mix_shader::io::raise(&p, &native).unwrap();
    let heap = Memory::new(1 << 16);
    let data = Memory::new(1 << 16);
    let wh = m.wrap(heap.at, heap.len).unwrap();
    let wd = m.wrap(data.at, data.len).unwrap();
    // SAFETY: heap contains a writable entry at index zero, and both wraps outlive the submits.
    unsafe { heap.at.cast::<Entry>().write(Entry { gpu: wd.gpu, view: 0, metadata: 256 }) };
    let mut baseline_dxil = Vec::new();
    for wave32_lockstep in [false, true] {
        let shader = emit::emit_with(
            &Container { parts: Vec::new() }, &native, &p, &st, &io, &res,
            Options { host_wave32: true, wave32_mask_joins: true, wave32_lockstep, ..Options::default() },
        ).expect("translate the lane fixture");
        if wave32_lockstep {
            assert_ne!(shader.dxil, baseline_dxil, "lockstep fell back to the baseline translation");
        } else {
            baseline_dxil.clone_from(&shader.dxil);
        }
        let layout = crate::pipeline::layout::layout(&[(&shader, Visibility::All)], true, true);
        let container = with_root_signature(&shader.dxil, &layout.root.serialize()).unwrap();
        let pipeline = m.compute_pipeline(&container).expect("convert the lane fixture");
        assert_eq!(pipeline.threads, [4, 8, 1]);
        data.words()[..64].fill(0xdeadbeef);
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &[0; 16], [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        for (lane, values) in data.words()[..64].as_chunks::<2>().0.iter().enumerate() {
            let lane = lane as u32;
            let nearest = match lane {
                0..8 => 0x3008 + lane,
                8..16 => 0,
                _ => 0xbeef0000 + lane,
            };
            let opposite = if lane < 16 { 0x3010 + lane } else { 0xcafe0000 + lane };
            assert_eq!(*values, [nearest, opposite], "lockstep={wave32_lockstep} lane={lane}");
        }
        m.release(pipeline.handle);
    }
    for h in [wh.handle, wd.handle] {
        m.release(h);
    }
}

/// Two console waves each elect one lane to calculate a tile origin. Restoring EXEC
/// must broadcast that origin through both host SIMD groups, including image rows 4–7.
#[test]
fn wave64_tile_origin_reaches_both_halves() {
    use mix_shader::emit::{self, Options, root::{Visibility, with_root_signature}};
    use mix_shader::Container;

    let Some(m) = bridge("wave64_tile_origin_reaches_both_halves") else { return };
    let words: [u32; 25] = [
        0xbe840300, 0xbe850380, 0xf4080a02, 0xfa000000, // output descriptor
        0xd7460010, 0x04010701, 0xd7650005, 0x020100c1, // flat thread index and low lane count
        0xd7660007, 0x02020ac1, 0xbe87147e, 0xbe96047e, // high lane count, first active lane, saved EXEC
        0x7e080280, 0x7d240e07, 0xbf880003, 0x4a0820b1, // elected lane computes its index + 0x31
        0x7e0e0504, 0x7e080207, 0xbefe0416, 0x7e100504, // restore EXEC and broadcast the elected lane
        0x7e040208, 0x34202082, 0xe0701000, 0x800a0210,
        0xbf810000,
    ];
    let native = lane_fixture_program(&words, true, [8, 16, 1]);
    let p = mix_shader::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = mix_shader::structure::structure(&p).unwrap();
    let res = mix_shader::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = mix_shader::io::raise(&p, &native).unwrap();
    let heap = Memory::new(1 << 16);
    let data = Memory::new(1 << 16);
    let wh = m.wrap(heap.at, heap.len).unwrap();
    let wd = m.wrap(data.at, data.len).unwrap();
    // SAFETY: both wraps live until the command writing these 512 bytes finishes.
    unsafe { heap.at.cast::<Entry>().write(Entry { gpu: wd.gpu, view: 0, metadata: 512 }) };
    let options = Options {
        host_wave32: true, halves_local: true, halves_exchange: true, halves_walk: true,
        halves_whole_wave: true, halves_whole_wave_no_lds: true, ..Options::default()
    };
    let shader = emit::emit_with(&Container { parts: Vec::new() }, &native, &p, &st, &io, &res, options)
        .expect("translate the wave64 broadcast");
    let layout = crate::pipeline::layout::layout(&[(&shader, Visibility::All)], true, true);
    let container = with_root_signature(&shader.dxil, &layout.root.serialize()).unwrap();
    let pipeline = m.compute_pipeline(&container).expect("convert the wave64 broadcast");
    assert_eq!(pipeline.threads, [8, 16, 1]);
    data.words()[..128].fill(0xdeadbeef);
    let mut stream = Stream::default();
    stream.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &[0; 16], [1, 1, 1]);
    let serial = m.submit(&mut stream).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    for (lane, &value) in data.words()[..128].iter().enumerate() {
        assert_eq!(value, 0x31 + (lane as u32 & !63), "flat thread {lane}");
    }
    m.release(pipeline.handle);
    for h in [wh.handle, wd.handle] {
        m.release(h);
    }
}

/// A masked DPP8 reduction behind a divergent branch must combine both SIMD
/// groups of each console wave without mixing the two waves in an 8×16 group.
#[test]
fn wave64_checkerboard_depth_extrema_reach_both_halves() {
    use mix_shader::emit::{self, Options, root::{Visibility, with_root_signature}};
    use mix_shader::Container;

    let Some(m) = bridge("wave64_checkerboard_depth_extrema_reach_both_halves") else { return };
    let words = [
        0xbe840300, 0xbe850380, 0xf4080202, 0xfa000000, // output descriptor
        0xd7460010, 0x04010701, 0x3a3220a0, 0x7e320d19, // value = float(flat thread id ^ 32)
        0x36062081, 0xd4c2006a, 0x02020681, 0xbe8c246a, // select odd lanes
        0xbf880031, // branch around the reductions and stores when EXEC is empty
        // Minimum with +infinity for inactive lanes, then restore EXEC.
        0xbe8025c1, 0x7e0402ff, 0x7f800000, 0xd5010002,
        0x00023302, 0x1e0404e9, 0xde54c102, 0x1e0404e9,
        0x93601202, 0x1e0404e9, 0x00092402, 0x1e0404fa,
        0xff094002, 0xd7780003, 0x02010102, 0x1e040503,
        0xd7600002, 0x02014102, 0x1e040402, 0xd7600002,
        0x02010102, 0xbefe0400,
        // Maximum with -infinity for inactive lanes.
        0xbe8025c1, 0x7e0402ff,
        0xff800000, 0xd5010002, 0x00023302, 0x200404e9,
        0xde54c102, 0x200404e9, 0x93601202, 0x200404e9,
        0x00092402, 0x200404fa, 0xff094002, 0xd7780003,
        0x02010102, 0x20040503, 0xd7600003, 0x02014102,
        0x20040403, 0xd7600003, 0x02010102, 0xbefe0400,
        0x7e040202, 0x7e060203, 0x34202083, 0xe0741000, // store both extrema in the active lanes
        0x80020210, 0xbefe040c, 0xbf810000,
    ];
    let native = lane_fixture_program(&words, true, [8, 16, 1]);
    let p = mix_shader::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = mix_shader::structure::structure(&p).unwrap();
    let res = mix_shader::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = mix_shader::io::raise(&p, &native).unwrap();
    let heap = Memory::new(1 << 16);
    let data = Memory::new(1 << 16);
    let wh = m.wrap(heap.at, heap.len).unwrap();
    let wd = m.wrap(data.at, data.len).unwrap();
    // SAFETY: both wraps live until the command writing these 1024 bytes finishes.
    unsafe { heap.at.cast::<Entry>().write(Entry { gpu: wd.gpu, view: 0, metadata: 1024 }) };
    let options = Options {
        host_wave32: true, halves_local: true, halves_exchange: true, halves_walk: true,
        halves_whole_wave: true, halves_whole_wave_no_lds: true, ..Options::default()
    };
    let shader = emit::emit_with(&Container { parts: Vec::new() }, &native, &p, &st, &io, &res, options)
        .expect("translate the checkerboard extrema");
    let layout = crate::pipeline::layout::layout(&[(&shader, Visibility::All)], true, true);
    let container = with_root_signature(&shader.dxil, &layout.root.serialize()).unwrap();
    let pipeline = m.compute_pipeline(&container).expect("convert the checkerboard extrema");
    assert_eq!(pipeline.threads, [8, 16, 1]);
    data.words()[..256].fill(0xdeadbeef);
    let mut stream = Stream::default();
    stream.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &[0; 16], [1, 1, 1]);
    let serial = m.submit(&mut stream).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    for (lane, pair) in data.words()[..256].as_chunks::<2>().0.iter().enumerate() {
        let wave = (lane & !63) as f32;
        let expected = if lane % 2 == 1 {
            [(wave + 1.0).to_bits(), (wave + 63.0).to_bits()]
        } else {
            [0xdeadbeef; 2]
        };
        assert_eq!(*pair, expected, "flat thread {lane}");
    }
    m.release(pipeline.handle);
    for h in [wh.handle, wd.handle] {
        m.release(h);
    }
}

#[cfg(mix_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

/// The same shader built with no root signature, given one by
/// `mix_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(mix_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let linear = mix_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![RootSampler { sampler: linear, filter: 0x15, register: 0, space: 0, visibility: Visibility::All }],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

#[cfg(mix_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(mix_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // A 4x4 texture of 1.5 everywhere: any filter gives 1.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, then each root view's GPU address.
    let mut arguments = [0u8; 128];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 7 * i + 10 + 100 + 1000, "output {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(mix_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(mix_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(mix_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 RGBA8 target, from its
/// vertex program or (with `mesh`) its mesh program, with each stage given
/// its root signature as the backend gives it, and checks every pixel took
/// the pixel program's colour from its user data.
#[cfg(mix_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool) {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Shader read, render target; shared, so the CPU reads it back.
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    const TRIANGLE: u64 = 3;
    if mesh {
        s.draw_mesh([1, 1, 1], pipeline.threads);
    } else {
        s.draw(TRIANGLE, 0, 3, 1, 0);
    }
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(mix_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false);
}

#[cfg(mix_dxc_metal)]
#[test]
fn packed_fp16_color_exports_preserve_the_channels_and_rounding_on_metal() {
    use mix_shader::{Container, emit, io, ir, resource, structure};
    use mix_shader::emit::root::{RootLayout, Visibility, with_root_signature};

    let name = "packed_fp16_color_exports_preserve_the_channels_and_rounding_on_metal";
    let Some(m) = bridge(name) else { return };
    let mut words = vec![
        0x7e00_02ff, (1.0f32 / 3.0).to_bits(), // v_mov_b32 v0, 1/3
        0x7e02_02ff, 0.5f32.to_bits(),          // v_mov_b32 v1, 0.5
        0x7e04_02ff, (-0.5f32).to_bits(),       // v_mov_b32 v2, -0.5
        0x7e06_02ff, 1.25f32.to_bits(),         // v_mov_b32 v3, 1.25
        0x5e08_0300, 0x5e0a_0702,              // v_cvt_pkrtz_f16_f32 v4, v0, v1; v5, v2, v3
        0xf800_1c0f, 0x0000_0504,              // exp mrt0, v4, v5 compr done vm
        0xbf81_0000,                          // s_endpgm
    ];
    let signature = Container::parse(DRAW_PS).unwrap();
    let translate = |words: &[u32], packed_fp16_export_mask| {
        let native = native::NativeProgram {
            stage: native::HwStage::Ps,
            wave64: false,
            vgprs: 6,
            layout: vec![],
            used: vec![],
            io: native::StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
            code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let resources = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let options = emit::Options { host_wave32: true, packed_fp16_export_mask, ..Default::default() };
        emit::emit_with(&signature, &native, &p, &st, &io, &resources, options)
    };
    let refuses = |result| matches!(result, Err(mix_shader::ShaderError::Unsupported { what: "a compressed export", .. }));
    assert!(refuses(translate(&words, 0)), "off by default");
    assert!(refuses(translate(&words, 2)), "format specified for another MRT");
    let pixel = translate(&words, 1).expect("translate the FP16 export");
    words[8] = 0x7e08_0300; // v_mov_b32 v4, v0 does not establish an FP16 pair.
    assert!(refuses(translate(&words, 1)), "unknown packing remains unsupported");

    let root = RootLayout { params: Vec::new(), samplers: Vec::new(), flags: RootLayout::flags_for(false) };
    let vertex = with_root_signature(DRAW_VS, &root.for_stage(Visibility::Vertex).serialize()).unwrap();
    let fragment = with_root_signature(&pixel.dxil, &root.for_stage(Visibility::Pixel).serialize()).unwrap();
    let format = format::mtl::RGBA32_FLOAT;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = format;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&fragment), &targets, &[])
        .expect("native Metal packed color pipeline");
    let target = m.texture(TextureArgs { kind: 2, format, width: 16, height: 16, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("readback target");
    let mut stream = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    stream.pass(&[(attachment, [0.0; 4])], None, None, (16, 16), 1, 1);
    stream.render_pipeline(pipeline.handle, 0);
    stream.raster(0, 0, 0, [0.0; 3], 0);
    stream.viewports(&[[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]);
    stream.scissors(&[[0, 0, 16, 16]]);
    stream.draw(3, 0, 3, 1, 0);
    stream.end_pass();
    let serial = m.submit(&mut stream).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let mut pixels = vec![0u8; 16 * 16 * 16];
    m.texture_region(target.handle, false, (16, 16), pixels.as_mut_ptr(), 256);
    let expected = [0.333251953125f32, 0.5, -0.5, 1.25].map(f32::to_le_bytes).concat();
    assert!(pixels.chunks_exact(16).all(|pixel| pixel == expected), "first pixel {:?}", &pixels[..16]);
    m.release(target.handle);
    m.release(pipeline.handle);
}

/// Run with an empty archive and then with the same archive in a new process.
/// The bridge counters verify that both color-write variants were saved and hit.
#[cfg(mix_dxc_metal)]
#[test]
fn shared_shaders_with_distinct_color_writes_flush_to_binary_archives() {
    shared_color_writes_in_archive("shared_shaders_with_distinct_color_writes_flush_to_binary_archives", false);
}

#[cfg(mix_dxc_metal)]
#[test]
fn shared_mesh_shaders_with_distinct_color_writes_flush_to_binary_archives() {
    shared_color_writes_in_archive("shared_mesh_shaders_with_distinct_color_writes_flush_to_binary_archives", true);
}

#[cfg(mix_dxc_metal)]
fn shared_color_writes_in_archive(name: &str, mesh: bool) {
    use format::mtl::{DEPTH32_FLOAT, RGBA8_UNORM};
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { depth: DEPTH32_FLOAT, samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let no_writes = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("no-color-write pipeline: {e}"),
    };
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let color = m.render_pipeline(program, Some(&pixel), &targets, &[]).expect("color pipeline");
    if mesh {
        assert_eq!(no_writes.threads, [1, 1, 1]);
        assert_eq!(color.threads, [1, 1, 1]);
    }
    m.flush_archives();
    m.release(no_writes.handle);
    m.release(color.handle);
}

#[cfg(mix_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true);
}

#[cfg(mix_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(mix_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(mix_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer with a stride of 12.
/// The title address remaps after recording. The unchanged second bind is
/// omitted, and the draw still fills the target's left half.
#[cfg(mix_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let original = m.new_buffer(1 << 16).expect("the buffer seen during recording");
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    let binding = crate::encode_state::VertexBinding {
        handle: original.handle,
        stride: 12,
        title_range: Some((0x1000, 72)),
        ..Default::default()
    };
    s.vertex_buffers(&[binding]);
    s.render_pipeline(pipeline.handle, 0);
    s.vertex_buffers(&[binding]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let (words, arguments) = s.resolved(|va, len, _| {
        assert_eq!((va, len), (0x1000, 72));
        (w.handle, 0, 0, w.gpu, None)
    }).expect("the vertex buffer was remapped");
    let serial = m.submit_words(&words).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    drop(arguments);
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(original.handle);
    m.release(pipeline.handle);
}

#[cfg(mix_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(mix_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = mix_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(mix_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped. A retained BVH page stays readable after
/// its neighboring window expires and becomes unreadable at its own expiry.
#[cfg(mix_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let _pages = pages::pages_held();
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(2 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    uncovered.words()[0x4000..].fill(91);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    // Put an ordinary window and a retained BVH window in the same wrap.
    // The shader reads across the boundary in one dispatch.
    let from = uncovered.at as u64 + 0x1_0000 - 0x80;
    let to = written.at as u64 + 0x400;
    pages::name_holding(uncovered.at as u64, 1);
    assert_eq!(
        pages::repair_sampled_bvh_page(uncovered.at as u64 + 0x1_0000),
        pages::SampledBvhPage::Published,
    );
    run(from, to);
    assert_eq!(&written.words()[0x100..0x120], &[78; 32]);
    assert_eq!(&written.words()[0x120..0x140], &[92; 32]);
    let frame = crate::frame::current();
    pages::age(frame + 36, 32);
    run(from, to);
    assert_eq!(&written.words()[0x100..0x120], &[0xdead; 32]);
    assert_eq!(&written.words()[0x120..0x140], &[92; 32]);
    pages::age(frame + 96, 32);
    run(from, to);
    assert_eq!(&written.words()[0x100..0x140], &[0xdead; 64]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

#[cfg(mix_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. count-test.hlsl counts the groups that ran.
#[cfg(mix_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    // The ordinary dispatch warms the argument slab. The following one-record
    // indirect dispatch uses the same slab without needing clamp storage.
    if crate::switch::on_unless_off("MIX_METAL_DIRECT_INDIRECT_COMPUTE") {
        let counter_offset = 0x200;
        let counter = (w.gpu + counter_offset).to_le_bytes();
        let mut stream = Stream::default();
        stream.dispatch(pipeline.handle, pipeline.threads, (0, 0), &counter, [1, 1, 1]);
        let serial = m.submit(&mut stream).expect("ordinary dispatch");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        let warm_bytes = m.residency().scratch_bytes;
        assert!(warm_bytes > 0, "the ordinary dispatch allocated an argument slab");

        let mut stream = Stream::default();
        let what = stream::Indirect::Dispatch {
            pipeline: pipeline.handle,
            threads: pipeline.threads,
            heaps: (0, 0),
            arguments: &counter,
        };
        stream.indirect(what, (w.handle, 0), 16, 1, None, 1 << 20);
        let serial = m.submit(&mut stream).expect("one uncounted indirect dispatch");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        assert_eq!(memory.words()[counter_offset as usize / 4], 4);

        let indirect_bytes = m.residency().scratch_bytes;
        let expects_clamp = !crate::switch::on("MIX_METAL_SKIP_UNUSED_CLAMP_SCRATCH");
        assert_eq!(indirect_bytes, warm_bytes + if expects_clamp { 1 << 20 } else { 0 });
        println!("Scratch bytes after ordinary and uncounted indirect dispatches: {warm_bytes} → {indirect_bytes}");
    }

    let run = |count: Option<u32>| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), 1 << 20);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    assert_eq!(run(Some(3)), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0)), 0, "a count of 0 runs none");

    // The direct dispatch reads a record written by another dispatch in the
    // same encoder. This also exercises the buffers-only argument barrier
    // when MIX_METAL_NARROW_DIRECT_BARRIER=1.
    let words = memory.words();
    words[0x300 / 4..0x300 / 4 + 3].copy_from_slice(&[0, 1, 1]);
    words[0x400 / 4] = 0;
    let record = (w.gpu + 0x300).to_le_bytes();
    let counter = (w.gpu + 0x400).to_le_bytes();
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (0, 0), &record, [4, 1, 1]);
    let what = stream::Indirect::Dispatch {
        pipeline: pipeline.handle,
        threads: pipeline.threads,
        heaps: (0, 0),
        arguments: &counter,
    };
    s.indirect(what, (w.handle, 0x300), 12, 1, None, 1 << 20);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    assert_eq!(memory.words()[0x400 / 4], 4, "the direct dispatch reads the GPU-written count");

    // The argument slab is shared by ordinary and indirect dispatches.
    // An indirect bind between two identical direct binds must change the
    // cache entry, even when the preceding clamp ran for an earlier command.
    let direct_counter = (w.gpu + 0x440).to_le_bytes();
    let indirect_counter = (w.gpu + 0x444).to_le_bytes();
    let mixed = |count: Option<(Handle, u64)>| {
        memory.words()[0x440 / 4..0x448 / 4].fill(0);
        memory.words()[0x100 / 4] = 1;
        let mut stream = Stream::default();
        let direct = |stream: &mut Stream| {
            stream.dispatch(pipeline.handle, pipeline.threads, (0, 0), &direct_counter, [1, 1, 1]);
        };
        let indirect = |stream: &mut Stream| {
            let what = stream::Indirect::Dispatch {
                pipeline: pipeline.handle,
                threads: pipeline.threads,
                heaps: (0, 0),
                arguments: &indirect_counter,
            };
            stream.indirect(what, (w.handle, 0), 16, 1, count, 1 << 20);
        };
        if count.is_some() {
            // The first counted dispatch clamps both indirect records. The
            // second runs without restarting or resetting the compute encoder.
            indirect(&mut stream);
        }
        direct(&mut stream);
        indirect(&mut stream);
        direct(&mut stream);
        let serial = m.submit(&mut stream).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        let counters = memory.words();
        [counters[0x440 / 4], counters[0x444 / 4]]
    };
    assert_eq!(
        [mixed(None), mixed(Some((w.handle, 0x100)))],
        [[2, 3], [2, 6]],
        "direct, uncounted and clamped dispatches must each use their own root arguments",
    );

    // Each worker opens multiple compute encoders with the same methods and
    // a separate counter. Use the native reservation path for parallel encodes.
    const WORKERS: usize = 4;
    const DISPATCHES: u32 = 192;
    const PARALLEL_COUNTERS: usize = 0x500;
    memory.words()[PARALLEL_COUNTERS / 4..][..WORKERS].fill(0);
    let work: Vec<_> = (0..WORKERS).map(|worker| {
        let counter = (w.gpu + (PARALLEL_COUNTERS + 4 * worker) as u64).to_le_bytes();
        let mut stream = Stream::default();
        for _ in 0..DISPATCHES / 2 {
            stream.dispatch(pipeline.handle, pipeline.threads, (0, 0), &counter, [1, 1, 1]);
            stream.dispatch(pipeline.handle, pipeline.threads, (0, 0), &counter, [1, 1, 1]);
            stream.compute_boundary();
        }
        let what = stream::Indirect::Dispatch {
            pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter,
        };
        stream.indirect(what, (w.handle, 0), 16, 1, None, 1 << 20);
        (m.begin_submit().expect("reserve an ordered command buffer"), stream)
    }).collect();
    let &((_, last_serial), _) = work.last().expect("four reserved command buffers");
    let start = std::sync::Barrier::new(WORKERS);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = work.into_iter().map(|((handle, serial), mut stream)| {
            let start = &start;
            scope.spawn(move || {
                let words = stream.sealed();
                start.wait();
                assert_eq!(m.submit_words_enqueued(words, handle, serial), Ok(serial));
            })
        }).collect();
        for job in jobs {
            job.join().unwrap();
        }
    });
    assert!(m.wait(last_serial, Duration::from_secs(5)) >= last_serial);
    assert_eq!(m.errors(), 0);
    assert_eq!(memory.words()[PARALLEL_COUNTERS / 4..][..WORKERS], [DISPATCHES + 3; WORKERS]);
    println!("Parallel Metal encode: {WORKERS} streams, {} groups completed in each", DISPATCHES + 3);

    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(mix_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use mix_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MIX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

/// A sampled texture's private copy taken out of the GPU's residency set keeps
/// its texels, and reads them again once it is put back: what the copy cache's
/// eviction rests on (`MIX_METAL_TEXTURE_CACHE_MB`,
/// `crate::metal_residency`). Without this, a copy could only be evicted by
/// throwing it away and detiling it again.
#[test]
fn a_texture_out_of_the_residency_set_keeps_its_texels() {
    let name = "a_texture_out_of_the_residency_set_keeps_its_texels";
    let Some(m) = bridge(name) else { return };
    const RGBA8_UNORM: u64 = 70;
    // 64x16 texels of RGBA8: 256 bytes a row, 4096 in all.
    let (w, h, bytes) = (64u64, 16u64, 4096usize);
    let tex = m
        .texture_sized(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: w,
            height: h,
            levels: 1,
            usage: 1 | 0x10,
            // Private, as the copies of the title's textures are; and a buffer
            // of its own, as a small Mac's are.
            storage: 2,
            exclusive: 1,
            ..Default::default()
        })
        .expect("a private texture");
    assert!(tex.1 >= (w * h * 4), "the library reports the allocation's size");
    // A known pattern in a buffer of ours, and a destination for the readback.
    let src = m.new_buffer_exclusive(bytes).expect("src");
    let dst = m.new_buffer_exclusive(bytes).expect("dst");
    // SAFETY: our own buffer, `bytes` of it.
    let pixels = unsafe { std::slice::from_raw_parts_mut(src.cpu as *mut u8, bytes) };
    for (i, p) in pixels.iter_mut().enumerate() {
        *p = (i % 251) as u8;
    }
    let mut s = Stream::default();
    s.upload(src.handle, 0, w * 4, w * h * 4, tex.0.handle, 0, 0, [0, 0, 0], [w as u32, h as u32, 1]);
    let serial = m.submit(&mut s).expect("upload");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the upload");
    // Out of the set, then back in: the copy is untouched all along.
    m.resident(tex.0.handle, false);
    m.resident(tex.0.handle, true);
    let mut s = Stream::default();
    s.download(tex.0.handle, 0, 0, [0, 0, 0], [w as u32, h as u32, 1], dst.handle, 0, w * 4, w * h * 4);
    let serial = m.submit(&mut s).expect("download");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the download");
    // SAFETY: our own buffer, and the GPU is done with both.
    let back = unsafe { std::slice::from_raw_parts(dst.cpu as *const u8, bytes) };
    assert_eq!(back, pixels, "the texels survived being taken out of the residency set");
    assert_eq!(m.errors(), 0, "no command buffer failed");
    m.release(tex.0.handle);
    m.release(src.handle);
    m.release(dst.handle);
}

/// Taking an allocation out of the residency set, putting it back and taking
/// it out again is safe, and one the set does not hold is never removed from
/// it again: asking Metal to remove an allocation it does not have panicked
/// the kernel (`Memory object not found in fMemoryCountedSet or
/// fPendingMemorySet`, IOGPUGroupMemory.cpp), which is what a texture copy
/// evicted from the set and freed later did.
#[test]
fn an_allocation_the_set_does_not_hold_is_never_removed_again() {
    let name = "an_allocation_the_set_does_not_hold_is_never_removed_again";
    let Some(m) = bridge(name) else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let before = m.residency();
    // Out, out again, in, out, in: no change may be made twice, and none may
    // be made while the other is pending.
    m.resident(w.handle, false);
    m.resident(w.handle, false);
    m.resident(w.handle, true);
    m.resident(w.handle, false);
    m.resident(w.handle, true);
    // Freed while out of the set: the release must not ask Metal to remove an
    // allocation it does not hold.
    m.resident(w.handle, false);
    memory::unwrap(memory.at as usize, 0);
    let frame = crate::frame::current();
    memory::reap(frame + 1, 0);
    memory::reap(frame + 16, 0);
    let after = m.residency();
    assert!(
        after.skipped > before.skipped,
        "the library must have skipped removing an allocation the set did not hold"
    );
    assert_eq!(m.errors(), 0, "no command buffer failed");
    // And a wrap put back still reads and writes through the GPU.
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    m.resident(w.handle, false);
    m.resident(w.handle, true);
    let mut s = Stream::default();
    s.fill(w.handle, 0, 0x100, 0x3c);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    // SAFETY: inside our pages, and the GPU is done.
    let bytes = unsafe { std::slice::from_raw_parts(memory.at, 0x100) };
    assert!(bytes.iter().all(|&b| b == 0x3c), "the wrap works after coming back");
    memory::unwrap(memory.at as usize, 0);
}

// ---------------------------------------------------------------------------
// MIX_AMBIENT=estimate: its passes, recorded through the Metal stream.
// ---------------------------------------------------------------------------

/// A 2D texture of `format` with `usage`, private, filled through `s` from
/// `words` (4 bytes a texel) once the test submits.
fn ambient_texture(
    m: &Metal,
    format: u64,
    size: [u32; 2],
    usage: u64,
    words: &[u32],
    s: &mut Stream,
    keep: &mut Vec<Handle>,
) -> Object {
    let (tex, _) = m
        .texture_sized(TextureArgs {
            kind: 2,
            format,
            width: u64::from(size[0]),
            height: u64::from(size[1]),
            levels: 1,
            usage,
            storage: 2,
            exclusive: 1,
            ..Default::default()
        })
        .expect("an ambient texture");
    let bytes = words.len() * 4;
    let src = m.new_buffer_exclusive(bytes).expect("src");
    // SAFETY: our own buffer, `bytes` of it.
    let framed = unsafe { std::slice::from_raw_parts_mut(src.cpu as *mut u8, bytes) };
    for (i, w) in words.iter().enumerate() {
        framed[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let row = size[0] * 4;
    s.upload(src.handle, 0, u64::from(row), u64::from(row * size[1]), tex.handle, 0, 0, [0; 3], [size[0], size[1], 1]);
    keep.push(src.handle);
    keep.push(tex.handle);
    tex
}

/// The estimate's constants for one pass.
fn ambient_constants(size: [u32; 2], flat: bool) -> Vec<u8> {
    let given = crate::ambient_estimate_set::Pass {
        level: 1.0,
        shade: [0.0, 0.0, 0.1, 0.6],
        follow: 0.0,
        most: 0.0,
        size,
        flat,
        air: 0.0,
        slices: 0,
        jump: 0.0,
        fresh: 0.0,
        dt: 0.0,
        held: 0.5,
        mix: crate::ambient_estimate_set::MIX,
        sky: [0.0, 0.0, 1.0],
        floor: [0.05, 0.05, 0.06],
        sky_size: [0, 0],
        reflect_least: 0.0,
    };
    crate::ambient_estimate_set::constants(&given).into_iter().flat_map(u32::to_le_bytes).collect()
}

/// The 9995 packing the estimate writes, unpacked: the same test-local
/// arithmetic as the passes.
fn unpack9995(v: u32) -> [f32; 3] {
    let scale = f32::powi(2.0, ((v >> 27) as i32) - 24);
    [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * scale)
}

#[test]
fn the_ambient_estimate_lights_an_image_through_its_metal_passes() {
    let name = "the_ambient_estimate_lights_an_image_through_its_metal_passes";
    let Some(m) = bridge(name) else { return };
    const RG11B10_FLOAT: u64 = 92;
    const R32_UINT: u64 = 53;
    use crate::ambient_estimate_set as set;
    let size = [64u32, 36u32];
    // A wall lit at 0.5 in green, as the title's radiance image would hold.
    let lit = 0x001c_0000u32; // R11G11B10 of (0, 0.5, 0)
    let mut s = Stream::default();
    let mut keep = Vec::new();
    let radiance = ambient_texture(m, RG11B10_FLOAT, size, 1 | 0x10, &vec![lit; 64 * 36], &mut s, &mut keep);
    let light = ambient_texture(m, R32_UINT, size, 1 | 0x10 | 2, &vec![0u32; 64 * 36], &mut s, &mut keep);
    // The keep, the mean, then the raise with no depth: the slow mean alone.
    let bytes = ambient_constants(size, true);
    s.ambient(0, 0, radiance.handle, 0, [set::CX / 8, set::CY / 4, 1], &bytes);
    s.ambient(1, 0, 0, 0, [1, 1, 1], &bytes);
    s.ambient(4, light.handle, 0, 0, [size[0].div_ceil(8), size[1].div_ceil(8), 1], &bytes);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let dst = m.new_buffer_exclusive(64 * 36 * 4).expect("dst");
    let mut s = Stream::default();
    s.download(light.handle, 0, 0, [0; 3], [size[0], size[1], 1], dst.handle, 0, 64 * 4, 64 * 36 * 4);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    // SAFETY: our own buffer, and the GPU is done with it.
    let words = unsafe { std::slice::from_raw_parts(dst.cpu as *const u32, 64 * 36) };
    let rgb = unpack9995(words[0]);
    assert!(rgb[1] > 0.4 && rgb[1] < 0.6, "the estimate lit the image at the kept light's level: {rgb:?}");
    // The floor is under every texel (`MIX_AMBIENT_FLOOR`'s light).
    assert!((rgb[0] - 0.05).abs() < 0.01 && (rgb[2] - 0.06).abs() < 0.01, "the floor is under it: {rgb:?}");
    assert_eq!(m.errors(), 0, "no command buffer failed");
    for h in keep {
        m.release(h);
    }
    m.release(dst.handle);
}

/// One NaN or infinite texel in the radiance image (a sun glint, a bad
/// texel the title writes) must not reach the running mean: under Metal's
/// fast math the keep's sanity tests were folded away, the mean went NaN and
/// every texel the raise wrote with it (the black frame of jd-10).
#[test]
fn the_ambient_estimate_keeps_a_nan_texel_out_of_its_light_on_metal() {
    let name = "the_ambient_estimate_keeps_a_nan_texel_out_of_its_light_on_metal";
    let Some(m) = bridge(name) else { return };
    const RG11B10_FLOAT: u64 = 92;
    const R32_UINT: u64 = 53;
    use crate::ambient_estimate_set as set;
    let size = [64u32, 36u32];
    let lit = 0x001c_0000u32; // (0, 0.5, 0)
    let mut texels = vec![lit; 64 * 36];
    texels[5] = 0x003f_0000; // green NaN
    texels[77] = 0x003e_0000; // green +inf
    let mut s = Stream::default();
    let mut keep = Vec::new();
    let radiance = ambient_texture(m, RG11B10_FLOAT, size, 1 | 0x10, &texels, &mut s, &mut keep);
    let light = ambient_texture(m, R32_UINT, size, 1 | 0x10 | 2, &vec![0u32; 64 * 36], &mut s, &mut keep);
    let bytes = ambient_constants(size, true);
    s.ambient(0, 0, radiance.handle, 0, [set::CX / 8, set::CY / 4, 1], &bytes);
    s.ambient(1, 0, 0, 0, [1, 1, 1], &bytes);
    s.ambient(4, light.handle, 0, 0, [size[0].div_ceil(8), size[1].div_ceil(8), 1], &bytes);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let dst = m.new_buffer_exclusive(64 * 36 * 4).expect("dst");
    let mut s = Stream::default();
    s.download(light.handle, 0, 0, [0; 3], [size[0], size[1], 1], dst.handle, 0, 64 * 4, 64 * 36 * 4);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    // SAFETY: our own buffer, and the GPU is done with it.
    let words = unsafe { std::slice::from_raw_parts(dst.cpu as *const u32, 64 * 36) };
    for (i, w) in words.iter().enumerate() {
        let rgb = unpack9995(*w);
        assert!(rgb.iter().all(|c| c.is_finite()), "texel {i} is not finite: {rgb:?}");
        assert!(rgb[1] > 0.3, "texel {i} is lit, not black: {rgb:?}");
    }
    assert_eq!(m.errors(), 0, "no command buffer failed");
    for h in keep {
        m.release(h);
    }
    m.release(dst.handle);
}

/// The raising with a depth image: the cells are placed by the scene's
/// depth (read as texels in Metal, from the title's D32S8 image), the
/// 160x90 points are gathered, and the light image is written. The depth is
/// read, not just bound: a texel beside a step in it is shaded darker
/// (the creases' occlusion, `shade`'s strength and radius), where the same
/// raising with no depth writes the light around.
#[test]
fn the_ambient_estimate_reads_the_depth_image_on_metal() {
    let name = "the_ambient_estimate_reads_the_depth_image_on_metal";
    let Some(m) = bridge(name) else { return };
    const RG11B10_FLOAT: u64 = 92;
    const R32_UINT: u64 = 53;
    const DEPTH32_FLOAT_STENCIL8: u64 = 260;
    use crate::ambient_estimate_set as set;
    let size = [64u32, 36u32];
    let lit = 0x001c_0000u32; // R11G11B10 of (0, 0.5, 0)
    let mut s = Stream::default();
    let mut keep = Vec::new();
    let radiance = ambient_texture(m, RG11B10_FLOAT, size, 1 | 0x10, &vec![lit; 64 * 36], &mut s, &mut keep);
    let flat = ambient_texture(m, R32_UINT, size, 1 | 0x10 | 2, &vec![0u32; 64 * 36], &mut s, &mut keep);
    let shaded = ambient_texture(m, R32_UINT, size, 1 | 0x10 | 2, &vec![0u32; 64 * 36], &mut s, &mut keep);
    // A depth image of the light's size, half way to the near plane, with a
    // step much nearer down its middle: a corner where less light reaches.
    let (near, far) = (0.5f32.to_bits(), 0.02f32.to_bits());
    let wall: Vec<u32> = (0..64 * 36).map(|i| if i % 64 < 32 { near } else { far }).collect();
    let depth = ambient_texture(m, DEPTH32_FLOAT_STENCIL8, size, 1 | 0x10 | 4, &wall, &mut s, &mut keep);
    let flat_bytes = ambient_constants(size, true);
    s.ambient(0, 0, radiance.handle, 0, [set::CX / 8, set::CY / 4, 1], &flat_bytes);
    s.ambient(1, 0, 0, 0, [1, 1, 1], &flat_bytes);
    s.ambient(4, flat.handle, 0, 0, [size[0].div_ceil(8), size[1].div_ceil(8), 1], &flat_bytes);
    // The same, with the depth: place, gather, raise.
    let mut given = ambient_constants(size, false);
    // `shade`: strength, radius, near plane, tangent of the field of view.
    for (i, f) in [0.9f32, 1.0f32, 0.1f32, 0.6f32].iter().enumerate() {
        given[(4 + i) * 4..(5 + i) * 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
    s.ambient(2, 0, depth.handle, 0, [set::CX / 8, set::CY / 4, 1], &given);
    s.ambient(3, 0, depth.handle, 0, [set::PX.div_ceil(8), set::PY.div_ceil(4), 1], &given);
    s.ambient(4, shaded.handle, depth.handle, 0, [size[0].div_ceil(8), size[1].div_ceil(8), 1], &given);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let read = |tex: Object| -> Vec<u32> {
        let dst = m.new_buffer_exclusive(64 * 36 * 4).expect("dst");
        let mut s = Stream::default();
        s.download(tex.handle, 0, 0, [0; 3], [size[0], size[1], 1], dst.handle, 0, 64 * 4, 64 * 36 * 4);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        // SAFETY: our own buffer, and the GPU is done with it.
        let words = unsafe { std::slice::from_raw_parts(dst.cpu as *const u32, 64 * 36) }.to_vec();
        m.release(dst.handle);
        words
    };
    let (flat_words, shaded_words) = (read(flat), read(shaded));
    let flat_rgb = unpack9995(flat_words[0]);
    let shaded_rgb = unpack9995(shaded_words[0]);
    assert!(flat_rgb[1] > 0.4, "the light around reached the texel with no depth: {flat_rgb:?}");
    assert!(
        shaded_rgb[1] < flat_rgb[1] * 0.9,
        "the texel beside the step is shaded darker by the depth it read: {shaded_rgb:?} against {flat_rgb:?}"
    );
    assert_eq!(m.errors(), 0, "the depth image was readable by the passes");
    for h in keep {
        m.release(h);
    }
}

/// `MIX_ALPHA_LIGHT`'s passes on the title's 32x16x64 volume: one clear
/// (mode 7, `clear_tex3d_f`) and one scale (mode 10, `scale_tex3d_f`), the
/// two `list::metal::alpha_light` records for `0` and `<scale>`.
#[test]
fn the_alpha_light_volume_clears_and_scales_on_metal() {
    let name = "the_alpha_light_volume_clears_and_scales_on_metal";
    let Some(m) = bridge(name) else { return };
    const RG11B10_FLOAT: u64 = 92;
    let size = [8u32, 4u32, 4u32];
    let volume = m
        .texture(TextureArgs {
            kind: 7,
            format: RG11B10_FLOAT,
            width: u64::from(size[0]),
            height: u64::from(size[1]),
            depth: u64::from(size[2]),
            levels: 1,
            usage: 1 | 0x10 | 2,
            storage: 2,
            exclusive: 1,
            ..Default::default()
        })
        .expect("a 3D volume");
    // Every texel (0.5, 0.5, 0.5), as the alpha light volume holds light.
    let texels = size[0] * size[1] * size[2];
    let half = r11g11b10(0.5);
    let src = m.new_buffer_exclusive(texels as usize * 4).expect("src");
    // SAFETY: our own buffer, `texels` words of it.
    let words = unsafe { std::slice::from_raw_parts_mut(src.cpu as *mut u32, texels as usize) };
    words.fill(half);
    let mut s = Stream::default();
    s.upload(src.handle, 0, u64::from(size[0] * 4), u64::from(size[0] * size[1] * 4), volume.handle, 0, 0, [0; 3], size);
    let serial = m.submit(&mut s).expect("upload");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the upload");
    let read = || -> Vec<u32> {
        let dst = m.new_buffer_exclusive(texels as usize * 4).expect("dst");
        let mut s = Stream::default();
        s.download(volume.handle, 0, 0, [0; 3], size, dst.handle, 0, u64::from(size[0] * 4), u64::from(size[0] * size[1] * 4));
        let serial = m.submit(&mut s).expect("download");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the download");
        // SAFETY: our own buffer, and the GPU is done with it.
        let out = unsafe { std::slice::from_raw_parts(dst.cpu as *const u32, texels as usize) }.to_vec();
        m.release(dst.handle);
        out
    };
    assert!(read().iter().all(|&w| w == half), "the volume holds the light it was given");
    // `<scale>`: every texel multiplied.
    let mut s = Stream::default();
    s.clear_uav(10, volume.handle, 0, u64::from(size[0]) | (u64::from(size[1]) << 32), u64::from(size[2]), [0.5f32.to_bits(), 0, 0, 0]);
    let serial = m.submit(&mut s).expect("scale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the scale");
    let scaled = read();
    assert!(
        scaled.iter().all(|&w| {
            let rgb = unpack_r11g11b10(w);
            rgb.iter().all(|c| (c - 0.25).abs() < 0.01)
        }),
        "every texel was halved: {:?}",
        &scaled[..2]
    );
    // `0`: cleared.
    let mut s = Stream::default();
    s.clear_uav(7, volume.handle, 0, u64::from(size[0]) | (u64::from(size[1]) << 32), u64::from(size[2]), [0; 4]);
    let serial = m.submit(&mut s).expect("clear");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish the clear");
    assert!(read().iter().all(|&w| w == 0), "the volume was cleared");
    assert_eq!(m.errors(), 0, "no command buffer failed");
    m.release(volume.handle);
    m.release(src.handle);
}

/// R11G11B10_FLOAT's packing of one colour, and back; exact for the values
/// the tests use.
fn r11g11b10(v: f32) -> u32 {
    let small = |value: f32, bits: u32| -> u32 {
        if value <= 0.0 {
            return 0;
        }
        let e = value.log2().floor() as i32;
        let mantissa = ((value / 2f32.powi(e) - 1.0) * (1 << bits) as f32).round() as u32;
        ((e + 15) as u32) << bits | mantissa
    };
    small(v, 6) | small(v, 6) << 11 | small(v, 5) << 22
}

fn unpack_r11g11b10(w: u32) -> [f32; 3] {
    let part = |bits: u32, exponent_at: u32, mantissa_bits: u32| -> f32 {
        let raw = (w >> (exponent_at)) & ((1 << bits) - 1);
        let e = (raw >> mantissa_bits) as i32;
        let m = (raw & ((1 << mantissa_bits) - 1)) as f32 / (1 << mantissa_bits) as f32;
        if e == 0 { 0.0 } else { (1.0 + m) * 2f32.powi(e - 15) }
    };
    [part(11, 0, 6), part(11, 11, 6), part(10, 22, 5)]
}

#[test]
fn mixed_depth_plane_round_trip_preserves_stencil_and_clipped_region() {
    use format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8, R8_UINT, X32_STENCIL8};
    let Some(m) = bridge("mixed_depth_plane_round_trip") else { return };
    let (w, h) = (64u32, 32u32);
    let texture = |format, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format, width: w.into(), height: h.into(),
        usage, storage: 2, ..Default::default()
    }).expect("test texture");
    let ds = texture(DEPTH32_FLOAT_STENCIL8, 1 | 4 | 16);
    let depth = texture(DEPTH32_FLOAT, 1 | 4);
    let stencil_copy = texture(R8_UINT, 1 | 2);
    let stencil = m.texture_view(ViewArgs {
        texture: ds.handle, format: X32_STENCIL8, kind: texture::kind::TWO,
        levels: 1, slices: 1, ..Default::default()
    }).expect("stencil plane view");
    let memory = Memory::new(1 << 16);
    let out = m.wrap(memory.at, memory.len).unwrap();
    let attachment = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    let combined = (ds.handle, 0, 0);
    let plain = (depth.handle, 0, 0);
    let whole = [w, h, 1];
    let errors = m.errors();
    let mut s = Stream::default();
    s.pass(&[], Some((attachment(ds.handle), 0.75)), Some((attachment(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.copy_texture_region(combined, [0; 3], whole, plain, [0; 3], true);
    s.pass(&[], Some((attachment(ds.handle), 0.25)), Some((attachment(ds.handle), 0x37)), (w, h), 1, 1);
    s.end_pass();
    s.copy_texture_region(plain, [5, 2, 0], [17, 9, 1], combined, [7, 11, 0], true);
    s.copy_texture_region(combined, [0; 3], whole, plain, [0; 3], true);
    s.download(depth.handle, 0, 0, [0; 3], whole, out.handle, 0, 256, 256 * u64::from(h));
    s.sync_depth(5, stencil.handle, stencil_copy.handle, w, h);
    s.barrier();
    s.download(stencil_copy.handle, 0, 0, [0; 3], whole, out.handle, 16384, 256, 256 * u64::from(h));
    let serial = m.submit(&mut s).expect("submitted depth copies");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), errors);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let expected: f32 = if (7..24).contains(&x) && (11..20).contains(&y) { 0.75 } else { 0.25 };
            assert_eq!(memory.words()[y * w as usize + x], expected.to_bits(), "depth at ({x},{y})");
            assert_eq!(memory.bytes()[16384 + y * 256 + x], 0x37, "stencil at ({x},{y})");
        }
    }
    for object in [ds.handle, depth.handle, stencil.handle, stencil_copy.handle, out.handle] {
        m.release(object);
    }
}

/// D3D11.3 functional spec 5.2.3.1: a render target of a UINT or SINT format
/// cleared with floating point values takes "the closest value" (round to
/// nearest even, as 3.2.2 says for integer targets, clamped to the format's
/// range); NaN clears to 0, as 5.2.3.3 states for `ClearView`. This covers the
/// full-target clear, which the bridge makes with the pass's load action.
#[test]
fn integer_render_targets_clear_to_the_closest_value() {
    let Some(m) = bridge("integer_render_targets_clear_to_the_closest_value") else { return };
    let cases: [(u64, [f32; 4], [u32; 4]); 6] = [
        (format::mtl::RGBA32_UINT, [f32::INFINITY, f32::NAN, -1.0, 2.5], [u32::MAX, 0, 0, 2]),
        (
            format::mtl::RGBA32_SINT,
            [f32::NEG_INFINITY, f32::INFINITY, -2.5, f32::NAN],
            [i32::MIN as u32, i32::MAX as u32, -2i32 as u32, 0],
        ),
        (format::mtl::RGBA8_UINT, [300.0, 1.5, 0.5, 254.5], [255, 2, 0, 254]),
        (format::mtl::RGBA8_SINT, [-1.0, 200.0, -200.0, 1.5], [-1i32 as u32, 127, -128i32 as u32, 2]),
        (format::mtl::RGBA16_SINT, [-40000.0, 40000.0, -1.5, f32::NAN], [-32768i32 as u32, 32767, -2i32 as u32, 0]),
        (format::mtl::RGB10A2_UINT, [2000.0, 0.5, 2.5, 7.0], [1023, 0, 2, 3]),
    ];
    let memory = Memory::new(1 << 16);
    let out = m.wrap(memory.at, memory.len).expect("wrap");
    let mut wrong = Vec::new();
    for (fmt, colour, want) in cases {
        let target = m
            .texture(TextureArgs { kind: 2, format: fmt, width: 1, height: 1, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("integer target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, colour)], None, None, (1, 1), 1, 1);
        s.end_pass();
        // One texel, a row of the format's own width.
        let row = match fmt {
            format::mtl::RGBA8_UINT | format::mtl::RGBA8_SINT | format::mtl::RGB10A2_UINT => 4,
            format::mtl::RGBA16_SINT => 8,
            _ => 16,
        };
        s.download(target.handle, 0, 0, [0; 3], [1, 1, 1], out.handle, 0, row, row);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        // Each channel as a 32-bit word, signed channels sign-extended.
        let got: [u32; 4] = match fmt {
            format::mtl::RGBA8_UINT | format::mtl::RGBA8_SINT => {
                let b = memory.bytes();
                if fmt == format::mtl::RGBA8_SINT {
                    std::array::from_fn(|i| i32::from(b[i] as i8) as u32)
                } else {
                    std::array::from_fn(|i| u32::from(b[i]))
                }
            }
            format::mtl::RGBA16_SINT => {
                let b = memory.bytes();
                std::array::from_fn(|i| i32::from(i16::from_le_bytes([b[2 * i], b[2 * i + 1]])) as u32)
            }
            format::mtl::RGB10A2_UINT => {
                let b = memory.bytes();
                let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                [w & 0x3ff, w >> 10 & 0x3ff, w >> 20 & 0x3ff, w >> 30]
            }
            _ => {
                let b = memory.bytes();
                std::array::from_fn(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]))
            }
        };
        m.release(target.handle);
        if got != want {
            wrong.push(format!("format {fmt} cleared with {colour:?}: got {got:x?}, want {want:x?}"));
        }
    }
    m.release(out.handle);
    assert!(wrong.is_empty(), "{}", wrong.join("; "));
}

// From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola Shuliak): a
// segment held behind a wait, run once the wait is met.
fn held_segment(
    waits: Vec<crate::hold::ValueWait>,
    done: u64,
    value: u64,
) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

/// Waits for the held work's bottom-of-pipe write to land in `at`.
fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion
    // thread or the submit worker once the GPU has run the segment.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    // From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola
    // Shuliak): the title's `Fence::Signal` runs what the queue holds behind a
    // wait for that fence before it returns, not at the next poll tick (50 ms
    // before, 1 ms now): the assert below is made the instant it returns.
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
        S_OK
    );
    let queue = memory.at as usize + 0x100;
    crate::metal::queue::wait(queue as This, fence, 1);
    crate::metal::queue::hold(queue as This, held_segment(Vec::new(), done, 7));
    assert!(crate::metal::queue::holds(queue as This), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!crate::metal::queue::holds(queue as This), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    // From macbox-gdk 73e1d67 (GPL-3.0-or-later; (c) 0xjohnny, Mykola
    // Shuliak): a store the title makes from the CPU meets a held head's wait
    // with no call of ours, so the completion thread tests held work on its
    // own: 1 ms while work is held instead of the 50 ms idle tick.
    use crate::object::This;
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait {
            address: flag,
            bytes: 8,
            comparison: 7,
            reference: round,
            mask: u64::MAX,
        };
        crate::metal::queue::hold(queue as This, held_segment(vec![wait], done, round));
        assert!(crate::metal::queue::holds(queue as This), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while crate::metal::queue::holds(queue as This) {
            assert!(
                start.elapsed() < Duration::from_millis(20),
                "round {round}: the work was held {:?} after the store",
                start.elapsed()
            );
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}
