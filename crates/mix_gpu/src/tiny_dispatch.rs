//! mac: `MIX_TINY_DISPATCH_OPT=1` (off by default): the frame's tiny
//! compute idioms, recorded as fewer commands and fewer barriers.
//!
//! A frame dispatches the same three small compute programs hundreds of
//! times (`gpupass-a`'s `MIX_GPU_PASS_STATS` window: `CS_ZeroOperation`
//! 211 calls a frame for 0.56 ms of GPU time, `CS_ComputeImposterTransform`
//! 115 for 0.60, `CS_BatchCullInitArgs` 51 for 0.38 — more calls than any
//! real pass) and the bridge's own `stats/frame` line puts a frame's encode
//! at 12-16 ms for ~2,400 dispatches and ~500 compute barriers. What the
//! encode spends per call is not the GPU work (a call is a fraction of a
//! millisecond) but the record: root arguments rebuilt and copied
//! (`list::metal::Recording::arguments_into`), a 12-word command and its
//! argument unit, a fixup pass at submission, then in the bridge a pipeline
//! set, a buffer set and a `dispatchThreadgroups`.
//!
//! Two of those calls provably change nothing, and this module is the rule
//! that says so:
//!
//! - **A dispatch that runs no threadgroup.** `Dispatch(0, y, z)` and its
//!   kin launch nothing (`MTLComputeCommandEncoder` with a zero dimension
//!   runs no thread). D3D12 gives such a dispatch no side effect, so
//!   dropping it drops no work.
//! - **A repeat of the zeroing idiom.** [`crate::tiny_dispatch::ZERO`] is
//!   `CS_ZeroOperation`, decoded from the container the title hands over
//!   (`6a04b371a8e26853`): 17 instructions, wave64, one 8-byte store of zero
//!   (`buffer_store_format_d16_xyzw` of `v[0:1]`, both zeroed) per thread at
//!   `base * 8 + (group * 64 + lane) * 8`, guarded by a bound on the lane
//!   count, and no read of the buffer it writes (the only load is its
//!   descriptor). It is a write-only, idempotent fill, so a second dispatch
//!   whose pipeline, heaps, arguments and group counts are byte-identical —
//!   with nothing recorded between the two — writes exactly what the first
//!   wrote and can be left out.
//!
//! The barrier half is [`state_only`]: the port records a title barrier as
//! `Kind::Barrier`, which the bridge turns into one
//! `memoryBarrierWithScope` when the compute encoder has run anything since
//! the last one. Which commands are work is the same answer on both sides,
//! so a barrier with only pipeline, root-argument and viewport commands
//! between it and the barrier before it orders nothing, and the stream
//! leaves it out instead of encoding a word the bridge would then skip.
//!
//! The rules are plain std and take the wire kinds and the argument bytes,
//! so their tests run everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const NAME: &str = "MIX_TINY_DISPATCH_OPT";

/// The switch one timing run sets: the line is printed under it too, so an
/// A/B reads both sides the same way.
const PERF: &str = "MIX_PERF_STATS";

/// `CS_ZeroOperation`: the program whose repeat [`same_zero_write`] drops.
pub(crate) const ZERO: &str = "6a04b371a8e26853";

/// Whether the reduction is on, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on(NAME);
        if on {
            tracing::info!(
                "{NAME}=1: a dispatch that runs no threadgroup and a repeat of {ZERO} \
                 (CS_ZeroOperation, a write-only zero fill) are left out, as is a barrier with \
                 only state commands recorded since the one before it; the frame line counts \
                 what went"
            );
        }
        on
    })
}

/// Dispatches whose group count runs no threadgroup, since the last report.
static ELIDED: AtomicU64 = AtomicU64::new(0);
/// Dispatches left out as a repeat of the zeroing idiom, since the last report.
static REPLACED: AtomicU64 = AtomicU64::new(0);
/// Barriers left out as ordering nothing, since the last report.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_elided() {
    ELIDED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_replaced() {
    REPLACED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_barrier_skipped() {
    SKIPPED.fetch_add(1, Ordering::Relaxed);
}

/// Whether a dispatch of `groups` threadgroups runs any thread. A dimension
/// of zero launches none, which D3D12 gives no side effect.
pub(crate) fn no_work(groups: [u32; 3]) -> bool {
    groups.contains(&0)
}

/// Only direct counts reach this check. Indirect mesh records can encode a
/// one-dimensional launch as (x, 0, 0), unlike the direct Metal grid.
pub(crate) fn skip_empty_draw(counts: [u32; 3]) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    no_work(counts) && *ON.get_or_init(|| crate::switch::on("MIX_METAL_SKIP_EMPTY_DRAWS"))
}

/// What a dispatch of the zeroing idiom left behind, for [`same_zero_write`]:
/// the pipeline it ran, the heaps and arguments it was given, the
/// threadgroups it launched, and where in the stream its command ended.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Remembered {
    pub(crate) pipeline: u64,
    pub(crate) heaps: (u64, u64),
    pub(crate) groups: [u32; 3],
    pub(crate) args: Vec<u8>,
    /// The stream's word count after the command was recorded.
    pub(crate) end: usize,
}

/// Whether a dispatch of the zeroing idiom at word `at` of the stream writes
/// exactly what `prev` wrote, so that recording it would change nothing:
/// nothing was recorded since `prev` (`at == prev.end`), and every input the
/// program reads is the same — its pipeline, its heaps, its argument bytes
/// and its threadgroups.
pub(crate) fn same_zero_write(
    prev: &Remembered,
    pipeline: u64,
    heaps: (u64, u64),
    groups: [u32; 3],
    args: &[u8],
    at: usize,
) -> bool {
    at == prev.end
        && pipeline == prev.pipeline
        && heaps == prev.heaps
        && groups == prev.groups
        && args == prev.args.as_slice()
}

/// Whether a stream command of wire `kind` can write memory, so that a
/// barrier recorded after it still orders something. The state commands —
/// a render pass's pipeline, a stage's root arguments, raster state,
/// viewports, scissors, blend colour, stencil reference, the title's vertex
/// buffers, and a pass ending — set what later work runs with and write
/// nothing themselves. Barrier (2) is the other side of the rule: it is the
/// order itself.
pub(crate) fn state_only(kind: u16) -> bool {
    // The numbers are the bridge's (`tools/macos/metal-bridge.sh`, the kind
    // enum): 2 barrier, 6 end pass, 7 render pipeline, 8 raster, 9
    // viewports, 10 scissors, 11 blend colour, 12 stencil reference, 13 root
    // arguments, 22 vertex buffers.
    matches!(kind, 2 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 22)
}

/// The counts since the last call, and cleared: (elided, replaced, skipped).
pub(crate) fn counts() -> (u64, u64, u64) {
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
    (take(&ELIDED), take(&REPLACED), take(&SKIPPED))
}

/// A line with what the rules left out since the last one, for the frame
/// line's cadence. Printed under `MIX_PERF_STATS` as well as under the
/// switch, so an A/B reads both sides the same way.
pub(crate) fn report(frame: u64) {
    if !on() && !crate::switch::on(PERF) {
        return;
    }
    let (elided, replaced, skipped) = counts();
    if !on() && elided == 0 && replaced == 0 && skipped == 0 {
        return;
    }
    tracing::info!(
        frame,
        elided,
        replaced,
        skipped,
        on = on(),
        "tiny dispatch opt: dispatches with no threadgroup and repeats of the zeroing idiom left \
         out, and barriers with only state commands since the one before them"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remembered(groups: [u32; 3], args: &[u8], end: usize) -> Remembered {
        Remembered {
            pipeline: 7,
            heaps: (11, 13),
            groups,
            args: args.to_vec(),
            end,
        }
    }

    #[test]
    fn a_dispatch_with_no_threadgroup_runs_nothing() {
        assert!(no_work([0, 1, 1]));
        assert!(no_work([4, 0, 1]));
        assert!(no_work([4, 1, 0]));
        assert!(!no_work([1, 1, 1]));
        assert!(!no_work([207, 3, 1]));
    }

    #[test]
    fn a_short_primitive_can_still_run_vertex_shaders() {
        for count in [1, 2, u32::MAX] {
            assert!(!skip_empty_draw([count, 1, 1]));
            assert!(!skip_empty_draw([1, count, 1]));
        }
    }

    /// The rule the dispatch path asks before it leaves a repeat out: same
    /// pipeline, heaps, groups and argument bytes, and the command before it
    /// still the last thing recorded.
    #[test]
    fn a_byte_identical_repeat_right_after_the_first_is_left_out() {
        let prev = remembered([4, 1, 1], &[1, 2, 3, 4], 12);
        assert!(same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3, 4], 12));
    }

    #[test]
    fn a_repeat_of_a_different_write_is_not() {
        let prev = remembered([4, 1, 1], &[1, 2, 3, 4], 12);
        // Another range of the same buffer (different arguments).
        assert!(!same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3, 5], 12));
        // Another size of the same range.
        assert!(!same_zero_write(&prev, 7, (11, 13), [5, 1, 1], &[1, 2, 3, 4], 12));
        // Another buffer behind the same arguments (a different heap).
        assert!(!same_zero_write(&prev, 7, (12, 13), [4, 1, 1], &[1, 2, 3, 4], 12));
        // Another pipeline.
        assert!(!same_zero_write(&prev, 8, (11, 13), [4, 1, 1], &[1, 2, 3, 4], 12));
    }

    /// Anything recorded between the two could have written the range, so the
    /// second dispatch is not a repeat of the first (the test that keeps a
    /// draw between two zeros from losing the second).
    #[test]
    fn a_repeat_with_a_command_between_the_two_is_not_left_out() {
        let prev = remembered([4, 1, 1], &[1, 2, 3, 4], 12);
        assert!(!same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3, 4], 13));
        assert!(!same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3, 4], 15));
    }

    /// Losing one argument byte is losing the range: a longer or shorter
    /// argument block is another write too.
    #[test]
    fn a_repeat_of_another_length_is_not() {
        let prev = remembered([4, 1, 1], &[1, 2, 3, 4], 12);
        assert!(!same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3], 12));
        assert!(!same_zero_write(&prev, 7, (11, 13), [4, 1, 1], &[1, 2, 3, 4, 5], 12));
    }

    /// The barrier rule: only a command that can write makes a later barrier
    /// order anything.
    #[test]
    fn a_barrier_after_state_commands_only_orders_nothing() {
        for kind in [2u16, 6, 7, 8, 9, 10, 11, 12, 13, 22] {
            assert!(state_only(kind), "kind {kind} sets state");
        }
        // The commands that write: dispatch, copy, fill, pass (its loads and
        // clears), draws, indirect, uploads and downloads.
        for kind in [1u16, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 23] {
            assert!(!state_only(kind), "kind {kind} writes");
        }
    }
}
